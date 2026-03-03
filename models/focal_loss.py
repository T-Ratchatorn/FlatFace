import torch
import torch.nn as nn
from .adversarial_cross_entropy import AdaptiveAdversrialCrossEntropy

class FocalLoss(nn.Module):
    def __init__(self, gamma = 2, eps = 1e-7):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.eps = eps
        self.ce = nn.CrossEntropyLoss()

    def forward(self, input, target):
        logp = self.ce(input, target)
        p = torch.exp(-logp)
        loss = (1 - p) ** self.gamma * logp
        return loss.mean()


class AACE_FocalLoss(nn.Module):
    def __init__(self, gamma = 2, eps = 1e-7):
        super(AACE_FocalLoss, self).__init__()
        self.gamma = gamma
        self.eps = eps
        self.ce = AdaptiveAdversrialCrossEntropy()

    def forward(self, input, target):
        logp = self.ce(input, target)
        p = torch.exp(-logp)
        loss = (1 - p) ** self.gamma * logp
        return loss.mean()