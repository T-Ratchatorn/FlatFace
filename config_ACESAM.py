class Config(object):    
    resume_checkpoint = "output/MS1MV2_DDP_3/AdaFace_MS1MV2_ACESAM/ACESAM_MS1MV2_AdaFace_23.pth"
    # gpu = 0
    num_workers = 4 #num_workers is PER PROCESS (PER GPU)
    train_imgs_dir = "/local/2429099/MS1MV2/imgs"
    train_imgs_set = "MS1MV2"
    val_data_dir = "/local/2429099/verification/faces_emore"
    model = "IR_100" #"IR_100", "IR_50"
    output_dir = "output/MS1MV2_DDP_3/AdaFace_MS1MV2_ACESAM"
    head = "AdaFace" #"ArcFace", "AdaFace"
    rho = 0.2
    
    # epochs = 50
    # lr_milestones = [28, 38, 46]
    epochs = 24
    lr_milestones = [10, 18, 22]
    scheduler_gamma = 0.1

    batch_size = 512 #batch_size is PER PROCESS (PER GPU)
    initial_lr = 0.1
    weight_decay = 5e-4
    momentum = 0.9
    
    save_epoch = 1
    eval_every_epoch = 1
    
    pin_memory = True
    drop_last = False
    seed = 42
    
    mean = [0.5, 0.5, 0.5]
    std = [0.5, 0.5, 0.5]
    loss = "SoftMax" #"FocalLoss", "SoftMax"