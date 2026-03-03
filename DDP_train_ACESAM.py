import torchvision
import torchvision.transforms as transforms
import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import importlib
import os
from tqdm import tqdm
import csv
from statistics import mean
import socket

import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler

from utils import AverageMeter, accuracy, enable_running_stats, disable_running_stats
from models.focal_loss import FocalLoss
from models.irse import IR_50, IR_100
from models.heads import ArcFace, AdaFace
from models.step_lr import StepLR
from test_verification_noBcolz import test

from models.sam_adv import SAM_ADV
from models.adversarial_cross_entropy import AdaptiveAdversrialCrossEntropy


def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        return s.getsockname()[1]


def ddp_setup(rank: int, world_size: int, master_port: str):
    """
    Args:
      rank: Unique identifier of each process
     world_size: Total number of processes
    """
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = master_port
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)


def load_checkpoint(filepath, model, head, optimizer, scheduler, device):
    checkpoint = torch.load(filepath, map_location=f"cuda:{device}")
    model.module.load_state_dict(checkpoint['model_state_dict'])
    head.module.load_state_dict(checkpoint['head_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    epoch = checkpoint['epoch']
    return model, head, optimizer, scheduler, epoch


def train(rank, world_size, port, config_path):
    config_module = importlib.import_module(config_path)
    cfg = config_module.Config()
    
    ddp_setup(rank, world_size, port)
    device = rank

    # File name for the configuration and log files
    save_cfg_path = os.path.join(cfg.output_dir, "config_log.txt")
    csv_path = os.path.join(cfg.output_dir, "training_log.csv")

    SEED = cfg.seed # random seed for reproduce results
    torch.manual_seed(SEED)
    dist.barrier()

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean = cfg.mean,
                             std = cfg.std),
    ])

    train_dataset = torchvision.datasets.ImageFolder(cfg.train_imgs_dir, train_transform)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size = cfg.batch_size, shuffle = False, pin_memory = cfg.pin_memory, num_workers = cfg.num_workers, drop_last = cfg.drop_last, sampler=DistributedSampler(train_dataset))

    num_classes = len(train_loader.dataset.classes)
    if device == 0: print("Training Classes: {}".format(num_classes))

    model_type = cfg.model
    if model_type == "IR_50":
        model = IR_50([112, 112])
    elif model_type == "IR_100":
        model = IR_100([112, 112])
    if device == 0: print("===========================MODEL===========================")
    if device == 0: print(model)

    head_type = cfg.head
    if head_type == "ArcFace":
        head = ArcFace(in_features = 512, out_features = num_classes)
    elif head_type == "AdaFace":
        head = AdaFace(in_features = 512, out_features = num_classes)
    if device == 0: print("===========================HEAD===========================")
    if device == 0: print(head)

    loss_type = cfg.loss
    if loss_type == "FocalLoss":
        perturb_loss_function = AACE_FocalLoss()
        loss_function = FocalLoss()
    elif loss_type == "SoftMax":
        perturb_loss_function = AdaptiveAdversrialCrossEntropy()
        loss_function = nn.CrossEntropyLoss()
    if device == 0: print("===========================LOSS===========================")
    if device == 0: print(loss_function)

    base_optimizer = optim.SGD
    optimizer = SAM_ADV([{'params': model.parameters()}, {'params': head.parameters()}], base_optimizer, rho=cfg.rho, lr = cfg.initial_lr, momentum = cfg.momentum, weight_decay=cfg.weight_decay)

    if device == 0: print("===========================OPTIMIZER===========================")
    if device == 0: print(optimizer)

    scheduler = StepLR(optimizer, init_lr = cfg.initial_lr, milestones = cfg.lr_milestones, gamma = cfg.scheduler_gamma)

    file_name = "ACESAM_" + cfg.train_imgs_set + "_" + head_type + "_rho_" + str(cfg.rho)

    model.to(device)
    head.to(device)

    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = DDP(model, device_ids=[device])
    head = DDP(head, device_ids=[device])
    
    start_epoch = 1
    if cfg.resume_checkpoint:
        model, head, optimizer, scheduler, loaded_epoch = load_checkpoint(cfg.resume_checkpoint, model, head, optimizer, scheduler, device)
        start_epoch = loaded_epoch + 1

    # Write out the configuration
    if device == 0 and start_epoch == 1:
        with open(save_cfg_path, "a") as f:
            for key, value in vars(config_module.Config).items():
                if not key.startswith("__"):  # Exclude special attributes like __module__, __doc__
                    f.write(f"{key}: {value}\n")
        header = ["epoch", "lr", "avg_perturb_loss", "avg_grad_norm", "avg_perturbation", "train_loss", "train_prec@1", "train_prec@5", "lfw", "cfp_fp", "agedb_30", "cplfw", "calfw", "val_AVG"]
        with open(csv_path, 'a') as file:
            writer = csv.writer(file)
            writer.writerow(header)
    
    for epoch in range(start_epoch, cfg.epochs+1):
        
        scheduler(epoch)
        current_lr = [param_group["lr"] for param_group in optimizer.param_groups]
        if device == 0: print('Epoch {} lr {}'.format(epoch, current_lr))
        
        model.train()
        head.train()

        train_loader.sampler.set_epoch(epoch)

        losses = AverageMeter()
        top1 = AverageMeter()
        top5 = AverageMeter()

        result_list = []
        
        grad_norm_list = []
        ew_norm_list = []
        sum_perturb_loss = 0
        sum_loss_num = 0
        
        for inputs, labels in tqdm(iter(train_loader), disable = not device == 0):
    
            inputs = inputs.to(device)
            labels = labels.to(device).long()

            # first forward-backward step
            enable_running_stats(model)
            features = model(inputs)
            outputs, original_logits = head(features, labels)
            perturb_loss = perturb_loss_function(outputs, labels)
            perturb_loss.mean().backward()
            grad_norm, ew_norm = optimizer.first_step(use_grad_norm=False, is_aace=True, zero_grad=True)

            sum_perturb_loss += perturb_loss.item()
            sum_loss_num += 1
            ew_norm_list.append(ew_norm)
            grad_norm_list.append(grad_norm)

            # second forward-backward step
            disable_running_stats(model)
            features = model(inputs)
            outputs, original_logits = head(features, labels)
            loss = loss_function(outputs, labels)
            loss.mean().backward()
            optimizer.second_step(zero_grad=True)

            # measure accuracy and record loss
            prec1, prec5 = accuracy(original_logits.data, labels, topk = (1, 5))
            losses.update(loss.data.item(), inputs.size(0))
            top1.update(prec1.data.item(), inputs.size(0))
            top5.update(prec5.data.item(), inputs.size(0))

        avg_perturb_loss = sum_perturb_loss/sum_loss_num
        avg_grad_norm = mean(grad_norm_list)
        avg_ew_norm = mean(ew_norm_list)
        
        # training statistics per epoch (buffer for visualization)
        print("=============================================================")
        print('Epoch: {}/{}\t'
              'Training Loss {loss.val:.4f} ({loss.avg:.4f})\t'
              'Training Prec@1 {top1.val:.4f} ({top1.avg:.4f})\t'
              'Training Prec@5 {top5.val:.4f} ({top5.avg:.4f})'.format(
            epoch, cfg.epochs, loss = losses, top1 = top1, top5 = top5))

        if cfg.eval_every_epoch:
            # model.eval() #not need since this will be call "perform_val" function (which is in "test" function)
            accuracy_lfw, accuracy_cfp_fp, accuracy_agedb, accuracy_cplfw, accuracy_calfw = test(cfg.val_data_dir, model, device)
            val_avg = sum([accuracy_lfw, accuracy_cfp_fp, accuracy_agedb, accuracy_cplfw, accuracy_calfw]) / 5
        else:
            accuracy_lfw, accuracy_cfp_fp, accuracy_agedb, accuracy_cplfw, accuracy_calfw = "skipped", "skipped", "skipped", "skipped", "skipped"
            val_avg = "N/A"
        
        result_list.extend([epoch, current_lr[0], avg_perturb_loss, avg_grad_norm, avg_ew_norm, losses.avg, top1.avg, top5.avg, accuracy_lfw, accuracy_cfp_fp, accuracy_agedb, accuracy_cplfw, accuracy_calfw, val_avg])
        
        local_result_tensor = torch.tensor(result_list, dtype=torch.float32).cuda()
        dist.all_reduce(local_result_tensor, op=dist.ReduceOp.SUM)
        result_list_average = (local_result_tensor / world_size).tolist()
        
        if device == 0:
            with open(csv_path, 'a') as file:
                writer = csv.writer(file)
                writer.writerow(result_list_average)
    
            if cfg.save_epoch != 0 and epoch % cfg.save_epoch == 0:
                checkpoint = {
                        'epoch': epoch,
                        'model_state_dict': model.module.state_dict(),
                        'head_state_dict': head.module.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict()
                }
                torch.save(checkpoint, f"{cfg.output_dir}/{file_name}_{epoch}.pth")
    if device == 0:
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.module.state_dict(),
            'head_state_dict': head.module.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict()
        }
        torch.save(checkpoint, f"{cfg.output_dir}/{file_name}_Final.pth")

    dist.destroy_process_group()
        

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", help="path config file", type=str)   
    args = parser.parse_args()

    world_size = torch.cuda.device_count()
    port = str(find_free_port())
    mp.spawn(train, 
             args=(world_size, port, args.config_path),
             nprocs=world_size)
    