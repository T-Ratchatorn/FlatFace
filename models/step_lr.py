class StepLR:
    def __init__(self, optimizer, init_lr: float, milestones: list, gamma: float):
        self.optimizer = optimizer
        self.milestones = milestones
        self.init_lr = init_lr
        self.gamma = gamma
        self.current_epoch = 0
        self.name = "StepLR"

    def __call__(self, epoch):
        self.current_epoch = epoch
        if self.current_epoch < self.milestones[0]:
            self.current_lr = self.init_lr
        elif self.current_epoch < self.milestones[1]:
            self.current_lr = self.init_lr * self.gamma
        elif self.current_epoch < self.milestones[2]:
            self.current_lr = self.init_lr * (self.gamma ** 2)
        else:
            self.current_lr = self.init_lr * (self.gamma ** 3)
        
        for param_group in self.optimizer.param_groups:
            param_group["lr"] =  self.current_lr

    def lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"], self.optimizer.param_groups[1]["lr"]

    def state_dict(self):
        return {
            'init_lr': self.init_lr,
            'milestones': self.milestones,
            'current_epoch': self.current_epoch,
            'current_lr': self.current_lr
        }

    def load_state_dict(self, state_dict):
        self.init_lr = state_dict['init_lr']
        self.milestones = state_dict['milestones']
        self.current_epoch = state_dict['current_epoch']
        self.current_lr = state_dict['current_lr']
        # Ensure the optimizer has the correct learning rate
        self(self.current_epoch)