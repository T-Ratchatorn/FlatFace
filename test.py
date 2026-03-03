import torch
import torchvision.transforms as transforms
import torch.nn.functional as F
import matplotlib.pyplot as plt
plt.switch_backend('agg')
import numpy as np
np.bool = np.bool_
np.float = np.float64
import argparse
from PIL import Image
import os
import io
from sklearn.model_selection import KFold


from utils import l2_norm, ccrop_batch
from models.irse import IR_50, IR_100

def get_val_pair_from_bin(path, name):
    """ read data for bin files
    """
    import pickle
    import cv2
    path = os.path.join(path, name)
    bins, issame_list = pickle.load(open(path, 'rb'), encoding='bytes')
    images = []
    for i in range(len(issame_list)*2):
        _bin = bins[i]
        image = np.frombuffer(_bin, dtype=np.uint8)
        image = cv2.imdecode(image, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img = np.transpose(image, axes=(2, 0, 1))
        img = img.astype(np.float32)
        img = (img / 255. - 0.5) / 0.5
        images.append(img)
    issame_list = np.array(issame_list)
    # print(len(images))
    return images, issame_list


def get_val_data_from_bin(data_path):
    lfw, lfw_issame = get_val_pair_from_bin(data_path, 'lfw.bin')
    cfp_fp, cfp_fp_issame = get_val_pair_from_bin(data_path, 'cfp_fp.bin')
    agedb_30, agedb_30_issame = get_val_pair_from_bin(data_path, 'agedb_30.bin')
    cplfw, cplfw_issame = get_val_pair_from_bin(data_path, 'cplfw.bin')
    calfw, calfw_issame = get_val_pair_from_bin(data_path, 'calfw.bin')
    return (lfw, cfp_fp, agedb_30, cplfw, calfw, lfw_issame, cfp_fp_issame, agedb_30_issame, cplfw_issame, calfw_issame)


def calculate_accuracy(threshold, dist, actual_issame):
    predict_issame = np.less(dist, threshold)
    tp = np.sum(np.logical_and(predict_issame, actual_issame))
    fp = np.sum(np.logical_and(predict_issame, np.logical_not(actual_issame)))
    tn = np.sum(np.logical_and(np.logical_not(predict_issame), np.logical_not(actual_issame)))
    fn = np.sum(np.logical_and(np.logical_not(predict_issame), actual_issame))

    tpr = 0 if (tp + fn == 0) else float(tp) / float(tp + fn)
    fpr = 0 if (fp + tn == 0) else float(fp) / float(fp + tn)
    acc = float(tp + tn) / dist.size
    return tpr, fpr, acc


def gen_plot(fpr, tpr):
    """Create a pyplot plot and save to buffer."""
    plt.figure()
    plt.xlabel("FPR", fontsize = 14)
    plt.ylabel("TPR", fontsize = 14)
    plt.title("ROC Curve", fontsize = 14)
    plot = plt.plot(fpr, tpr, linewidth = 2)
    buf = io.BytesIO()
    plt.savefig(buf, format = 'jpeg')
    buf.seek(0)
    plt.close()

    return buf


def calculate_roc(thresholds, embeddings1, embeddings2, actual_issame, nrof_folds = 10, pca = 0):
    assert (embeddings1.shape[0] == embeddings2.shape[0])
    assert (embeddings1.shape[1] == embeddings2.shape[1])
    nrof_pairs = min(len(actual_issame), embeddings1.shape[0])
    k_fold = KFold(n_splits = nrof_folds, shuffle = False)

    tprs = np.zeros((nrof_folds, len(thresholds)))
    fprs = np.zeros((nrof_folds, len(thresholds)))
    
    accuracy = np.zeros((nrof_folds))
    best_thresholds = np.zeros((nrof_folds))
    indices = np.arange(nrof_pairs)
    
    if pca == 0:
        diff = np.subtract(embeddings1, embeddings2)
        dist = np.sum(np.square(diff), 1)

    for fold_idx, (train_set, test_set) in enumerate(k_fold.split(indices)):
        if pca > 0:
            print("doing pca on", fold_idx)
            embed1_train = embeddings1[train_set]
            embed2_train = embeddings2[train_set]
            _embed_train = np.concatenate((embed1_train, embed2_train), axis = 0)
            pca_model = PCA(n_components = pca)
            pca_model.fit(_embed_train)
            embed1 = pca_model.transform(embeddings1)
            embed2 = pca_model.transform(embeddings2)
            embed1 = sklearn.preprocessing.normalize(embed1)
            embed2 = sklearn.preprocessing.normalize(embed2)
            diff = np.subtract(embed1, embed2)
            dist = np.sum(np.square(diff), 1)

        # Find the best threshold for the fold
        acc_train = np.zeros((len(thresholds)))
        for threshold_idx, threshold in enumerate(thresholds):
            _, _, acc_train[threshold_idx] = calculate_accuracy(threshold, dist[train_set], actual_issame[train_set])
        best_threshold_index = np.argmax(acc_train)
        best_thresholds[fold_idx] = thresholds[best_threshold_index]
        
        for threshold_idx, threshold in enumerate(thresholds):
            tprs[fold_idx, threshold_idx], fprs[fold_idx, threshold_idx], _ = calculate_accuracy(threshold,
                                                                                                 dist[test_set],
                                                                                                 actual_issame[
                                                                                                     test_set])
        _, _, accuracy[fold_idx] = calculate_accuracy(thresholds[best_threshold_index], dist[test_set], actual_issame[test_set])

    tpr = np.mean(tprs, 0)
    fpr = np.mean(fprs, 0)
    return tpr, fpr, accuracy, best_thresholds


def evaluate(embeddings, actual_issame, nrof_folds = 10, pca = 0):
    thresholds = np.arange(0, 4, 0.01)
    embeddings1 = embeddings[0::2]
    embeddings2 = embeddings[1::2]
    tpr, fpr, accuracy, best_thresholds = calculate_roc(thresholds, embeddings1, embeddings2, np.asarray(actual_issame), nrof_folds = nrof_folds, pca = pca)

    return tpr, fpr, accuracy, best_thresholds


def perform_val_bin(embedding_size, batch_size, model, carray, issame, device, nrof_folds=10, tta=True):
    model.eval()
    idx = 0

    # Convert the entire carray list to a single NumPy array once:
    all_data = np.array(carray)  # carray is presumably a list of shape [N, H, W, C] or [N, 3, H, W]
    all_data_torch = torch.from_numpy(all_data)
    
    embeddings = np.zeros([len(carray), embedding_size])
    with torch.no_grad():
        while idx + batch_size <= len(carray):
            batch = all_data_torch[idx:idx + batch_size].to(device)
            if tta:
                # ccropped = ccrop_batch(batch)
                ccropped = batch
                fliped = torch.flip(ccropped, dims=[3])
                emb_batch = model(ccropped).cpu() + model(fliped).cpu()
                embeddings[idx:idx + batch_size] = l2_norm(emb_batch)
            else:
                ccropped = batch
                embeddings[idx:idx + batch_size] = l2_norm(model(ccropped)).cpu()
            idx += batch_size
        if idx < len(carray):
            batch = all_data_torch[idx:].to(device)
            if tta:
                # ccropped = ccrop_batch(batch)
                ccropped = batch
                fliped = torch.flip(ccropped, dims=[3])
                emb_batch = model(ccropped).cpu() + model(fliped).cpu()
                embeddings[idx:] = l2_norm(emb_batch)
            else:
                ccropped = batch
                embeddings[idx:] = l2_norm(model(ccropped)).cpu()

    tpr, fpr, accuracy, best_thresholds = evaluate(embeddings, issame, nrof_folds)
    buf = gen_plot(fpr, tpr)
    roc_curve = Image.open(buf)
    roc_curve_tensor = transforms.ToTensor()(roc_curve)

    return accuracy.mean(), best_thresholds.mean(), roc_curve_tensor


def test(val_data_dir, model, device):

    lfw, cfp_fp, agedb, cplfw, calfw, lfw_issame, cfp_fp_issame, agedb_issame, cplfw_issame, calfw_issame = get_val_data_from_bin(val_data_dir)

    accuracy_lfw, best_threshold_lfw, roc_curve_lfw = perform_val_bin(512, 512, model, lfw, lfw_issame, device)
    accuracy_cfp_fp, best_threshold_cfp_fp, roc_curve_cfp_fp = perform_val_bin(512, 512, model, cfp_fp, cfp_fp_issame, device)
    accuracy_agedb, best_threshold_agedb, roc_curve_agedb = perform_val_bin(512, 512, model, agedb, agedb_issame, device)
    accuracy_cplfw, best_threshold_cplfw, roc_curve_cplfw = perform_val_bin(512, 512, model, cplfw, cplfw_issame, device)
    accuracy_calfw, best_threshold_calfw, roc_curve_calfw = perform_val_bin(512, 512, model, calfw, calfw_issame, device)
    
    return accuracy_lfw, accuracy_cfp_fp, accuracy_agedb, accuracy_cplfw, accuracy_calfw

if __name__ == '__main__':
    
    parser = argparse.ArgumentParser(description='for face verification')
    parser.add_argument("--model_path", help="path of the model to be tested", type=str)
    parser.add_argument("--gpu", help="gpu_id", default=0, type=int)
    parser.add_argument("--val_data_dir", help="val_data_dir", type=str)
    parser.add_argument("--model_arch", help="model_architecture", type=str)
    args = parser.parse_args()

    if args.model_arch == "IR_50":
      model = IR_50([112, 112])
    elif args.model_arch == "IR_100":
      model = IR_100([112, 112])
        
    device = args.gpu
    
    try:
        model.load_state_dict(torch.load(args.model_path, map_location=f"cuda:{device}")['model_state_dict'])
    except KeyError:
        model.load_state_dict(torch.load(args.model_path, map_location=f"cuda:{device}"))

    model.to(device)
    model.eval()

    accuracy_lfw, accuracy_cfp_fp, accuracy_agedb, accuracy_cplfw, accuracy_calfw = test(args.val_data_dir, model, device)
    print("Evaluation: LFW Acc: {}, CFP_FP Acc: {}, AgeDB Acc: {}, CPLFW Acc: {} CALFW Acc: {}".format(accuracy_lfw, accuracy_cfp_fp, accuracy_agedb, accuracy_cplfw, accuracy_calfw))