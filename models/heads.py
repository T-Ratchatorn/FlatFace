from __future__ import print_function
from __future__ import division
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
import math
from torch.nn import Linear, Conv2d, BatchNorm1d, BatchNorm2d, PReLU, ReLU, Sigmoid, Dropout, MaxPool2d, \
    AdaptiveAvgPool2d, Sequential, Module


def l2_norm(input, axis = 1):
    norm = torch.norm(input, 2, axis, True)
    output = torch.div(input, norm)

    return output


class AdaFace(Module):
    def __init__(self, in_features, out_features, m=0.4, h=0.333, s=64., t_alpha=0.01):
        super(AdaFace, self).__init__()
        self.m = m 
        self.eps = 1e-3
        self.h = h
        self.s = s
        
        # Store the size of input features (e.g., embedding dimension) and number of classes (out_features)
        self.in_features = in_features
        self.out_features = out_features

        # initial kernel
        self.kernel = Parameter(torch.Tensor(in_features, out_features))
        self.kernel.data.uniform_(-1, 1).renorm_(2,1,1e-5).mul_(1e5)

        # ema prep
        self.t_alpha = t_alpha
        self.register_buffer('t', torch.zeros(1))
        self.register_buffer('batch_mean', torch.ones(1)*(20))
        self.register_buffer('batch_std', torch.ones(1)*100)

    def forward(self, embeddings, label):
        # Compute norms of the raw embeddings before normalization
        raw_norms = torch.norm(embeddings, p=2, dim=1)
        raw_norms = raw_norms.unsqueeze(1)

        # L2-normalize embeddings and kernel
        embeddings = l2_norm(embeddings, axis=1)
        kernel_norm = l2_norm(self.kernel,axis=0)

        # Compute cosine similarity
        cosine = torch.mm(embeddings,kernel_norm)
        cosine = cosine.clamp(-1+self.eps, 1-self.eps) # for stability

        # Save original cosine for returning later
        origin_cos = cosine.clone().detach()

        safe_norms = torch.clip(raw_norms, min=0.001, max=100) # for stability
        safe_norms = safe_norms.clone().detach()

        # update batchmean batchstd
        with torch.no_grad():
            mean = safe_norms.mean().detach()
            std = safe_norms.std().detach()
            self.batch_mean = mean * self.t_alpha + (1 - self.t_alpha) * self.batch_mean
            self.batch_std =  std * self.t_alpha + (1 - self.t_alpha) * self.batch_std

        #calculate ||z_i||^ , [eq.16]
        margin_scaler = (safe_norms - self.batch_mean) / (self.batch_std+self.eps) # 66% between -1, 1 //
        margin_scaler = margin_scaler * self.h # 68% between -0.333 ,0.333 when h:0.333
        margin_scaler = torch.clip(margin_scaler, -1, 1)
        # ex: m=0.5, h:0.333
        # range
        #       (66% range)
        #   -1 -0.333  0.333   1  (margin_scaler)
        # -0.5 -0.166  0.166 0.5  (m * margin_scaler)

        # g_angular
        m_arc = torch.zeros(label.size()[0], cosine.size()[1], device=cosine.device) #create zero mask for m_arcface
        m_arc.scatter_(1, label.reshape(-1, 1), 1.0)  #scattering 1 into the target class column.
        g_angular = self.m * margin_scaler * -1 #eq.19
        m_arc = m_arc * g_angular #assign g_angular to target class
        theta = cosine.acos() #calculate original theta
        theta_m = torch.clip(theta + m_arc, min=self.eps, max=math.pi-self.eps) #add g_angular to theta
        cosine = theta_m.cos() #calculate the cosine part in eq.18; cos(theta_j + g_angle)

        # g_additive
        m_cos = torch.zeros(label.size()[0], cosine.size()[1], device=cosine.device) #create zero mask for m_cosface
        m_cos.scatter_(1, label.reshape(-1, 1), 1.0) #scattering 1 into the target class column.
        g_add = self.m + (self.m * margin_scaler) #eq.19
        m_cos = m_cos * g_add #assign g_add to target class
        cosine = cosine - m_cos #calculate the (cos(theta_j + g_angle) - g_add) in eq.18

        # scale
        output = cosine * self.s #calculate the s(cos(theta_j + g_angle) - g_add) in eq.18
        
        return output, origin_cos * self.s


class ArcFace(nn.Module):
    r"""Implement of ArcFace (https://arxiv.org/pdf/1801.07698v1.pdf):
        Args:
            in_features: size of each input sample
            out_features: size of each output sample
            device_id: the ID of GPU where the model will be trained by model parallel. 
                       if device_id=None, it will be trained on CPU without model parallel.
            s: norm of input feature
            m: margin
            cos(theta+m)
        """
    def __init__(self, in_features, out_features, s = 64.0, m = 0.50, easy_margin = False):
        super(ArcFace, self).__init__()
        
        # Store the size of input features (e.g., embedding dimension) and number of classes (out_features)
        self.in_features = in_features
        self.out_features = out_features

        # s is a scaling factor for the logits; m is the angular margin
        self.s = s
        self.m = m

        ## The weight (kernel) that acts as class centers. It's shaped [in_features, out_features].
        # Each column of self.kernel can be thought of as a "class weight vector".
        self.kernel = Parameter(torch.FloatTensor(in_features, out_features))

        # Initialize the kernel. Here it's initialized with a normal distribution with std=0.01.
        #nn.init.xavier_uniform_(self.kernel)
        nn.init.normal_(self.kernel, std=0.01)

        self.easy_margin = easy_margin

        # Precompute values used for adding the margin:
        # cos(m), sin(m), threshold = cos(pi - m), and mm = sin(pi - m)*m.
        # These are constants that don't change during training.
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, embeddings, label):
        # First, L2-normalize the embeddings so they lie on a unit sphere.
        # This ensures that we only care about angles, not vector magnitude
        embeddings = l2_norm(embeddings, axis = 1)

        # Also L2-normalize the kernel (class weight vectors) along the columns,
        # so each class weight vector is of unit length.
        kernel_norm = l2_norm(self.kernel, axis = 0)

        # Compute the cosine of the angle between embeddings and class weight vectors:
        # cos_theta[i, j] = cosine similarity between embedding i and class j
        cos_theta = torch.mm(embeddings, kernel_norm)
        cos_theta = cos_theta.clamp(-1, 1)  # Clamp cos_theta to the range [-1,1] for numerical stability.

        # Make a copy of the original cosines for reference (origin_cos).
        with torch.no_grad():
            origin_cos = cos_theta.clone()

        # Extract the cosine values corresponding to the true class for each sample.
        # target_logit is the cos(theta) for the correct class of each embedding.
        target_logit = cos_theta[torch.arange(0, embeddings.size(0)), label].view(-1, 1)

        # Compute sin(theta) using sin(theta) = sqrt(1 - cos^2(theta)) for the target class angles.
        sin_theta = torch.sqrt(1.0 - torch.pow(target_logit, 2))

        # Compute cos(theta+m) using the trigonometric formula:
        # cos(a+b) = cos(a)*cos(b) - sin(a)*sin(b)
        # Here, a = theta (angle for target class), b = margin m.
        cos_theta_m = target_logit * self.cos_m - sin_theta * self.sin_m #cos(target+margin)

        # If using easy_margin, when target_logit > 0, use cos(theta+m); otherwise, use target_logit itself.
        # Otherwise, use the threshold logic:
        # If cos(theta) > cos(pi-m), use cos(theta+m), else use cos(theta)-sin(pi-m)*m.
        # This ensures smoothness and avoids angles going too far into negative territory.
        if self.easy_margin:
            final_target_logit = torch.where(target_logit > 0, cos_theta_m, target_loit)
        else:
            final_target_logit = torch.where(target_logit > self.th, cos_theta_m, target_logit - self.mm)

        # Replace the original target class cosine values in cos_theta with the modified values (final_target_logit).
        cos_theta.scatter_(1, label.view(-1, 1).long(), final_target_logit)

        # Finally, scale the output by s, a fixed factor that helps training stability and improves discrimination.
        output = cos_theta * self.s
        
        return output, origin_cos * self.s

# class CurricularFace(nn.Module):
#     def __init__(self, in_features, out_features, m = 0.5, s = 64.):
#         super(CurricularFace, self).__init__()
#         self.in_features = in_features
#         self.out_features = out_features
#         self.m = m
#         self.s = s
#         self.cos_m = math.cos(m)
#         self.sin_m = math.sin(m)
#         self.threshold = math.cos(math.pi - m)
#         self.mm = math.sin(math.pi - m) * m
#         self.kernel = Parameter(torch.Tensor(in_features, out_features))
#         self.register_buffer('t', torch.zeros(1))
#         nn.init.normal_(self.kernel, std=0.01)

#     def forward(self, embeddings, label):
#         embeddings = l2_norm(embeddings, axis = 1)
#         kernel_norm = l2_norm(self.kernel, axis = 0)
#         cos_theta = torch.mm(embeddings, kernel_norm)
#         cos_theta = cos_theta.clamp(-1, 1)  # for numerical stability
#         with torch.no_grad():
#             origin_cos = cos_theta.clone()
#         target_logit = cos_theta[torch.arange(0, embeddings.size(0)), label].view(-1, 1)

#         sin_theta = torch.sqrt(1.0 - torch.pow(target_logit, 2))
#         cos_theta_m = target_logit * self.cos_m - sin_theta * self.sin_m #cos(target+margin)
#         mask = cos_theta > cos_theta_m
#         final_target_logit = torch.where(target_logit > self.threshold, cos_theta_m, target_logit - self.mm)

#         hard_example = cos_theta[mask]
#         with torch.no_grad():
#             self.t = target_logit.mean() * 0.01 + (1 - 0.01) * self.t
#         cos_theta[mask] = hard_example * (self.t + hard_example)
#         cos_theta.scatter_(1, label.view(-1, 1).long(), final_target_logit)
#         output = cos_theta * self.s
#         return output, origin_cos * self.s
