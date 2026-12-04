"""ViT-B/16 and ResNet-34 components used by DETT."""
import os
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from .ResNet_2D import resnet34


def _load_vit_model(img_size, pretrain, pretrained_dir):
    if img_size != 224:
        raise ValueError('DETT expects 224-pixel inputs')
    return timm.create_model(model_name='vit_base_patch16_224', pretrained=pretrain, img_size=img_size)


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        m.weight.data.normal_(0.0, 0.1)
    elif classname.find('Linear') != -1:
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif classname.find('BatchNorm') != -1:
        if m.weight is not None:
            m.weight.data.normal_(1.0, 0.1)
        if m.bias is not None:
            m.bias.data.fill_(0)

class Predictor_deep(nn.Module):

    def __init__(self, num_class=64, inc=4096, temp=0.05, dropout_rate=0.3, classwise_uncertainty=False):
        super(Predictor_deep, self).__init__()
        self.fc1 = nn.Linear(inc, 512)
        self.fc2 = nn.Linear(512, num_class, bias=False)
        self.fc_aleatoric = nn.Linear(inc, num_class if classwise_uncertainty else 1)
        self.dropout = nn.Dropout(dropout_rate)
        self.num_class = num_class
        self.temp = temp

    def forward(self, x, return_uncertainty=False):
        x1 = self.dropout(self.fc1(x))
        x2 = F.normalize(x1)
        x_out = self.fc2(x2) / self.temp
        if return_uncertainty:
            log_var = self.fc_aleatoric(x)
            return (x_out, log_var)
        return x_out

def load_pretrain(model, pretrain_path, device='cpu', init_weight=True):
    if pretrain_path:
        print('Loading:', pretrain_path)
        model.load_state_dict(torch.load(pretrain_path, map_location=device), strict=True)
        print(f'Pretrain weights {model.__class__.__name__} loaded.')
    elif init_weight:
        print(f'Weight Init: {model.__class__.__name__}')
        weights_init(model)
    else:
        print(f'Loading pretrain ImageNet: {model.__class__.__name__}')
    return model

def build_model(backbone_name_1, backbone_name_2, class_num_1, class_num_2, DEVICE, pretrain_path_1=None, pretrain_path_2=None, pretrain_F1=None, pretrain_F2=None, pretrain_F3=None, pretrain=True, img_size=224, pretrained_dir=None):
    if (backbone_name_1, backbone_name_2) != ('vit', 'resnet34'):
        raise ValueError('DETT requires the ViT-B/16 and ResNet-34 branches')
    if pretrained_dir is not None:
        os.environ['TORCH_HOME'] = pretrained_dir
    G1 = _load_vit_model(img_size, pretrain, pretrained_dir).to(DEVICE)
    G2 = resnet34(pretrained=pretrain, inc=1000).to(DEVICE)
    F1 = Predictor_deep(num_class=class_num_1, inc=1000, classwise_uncertainty=True).to(DEVICE)
    F2 = Predictor_deep(num_class=class_num_1, inc=1000, classwise_uncertainty=True).to(DEVICE)
    F3 = Predictor_deep(num_class=class_num_2, inc=1000).to(DEVICE)
    if pretrain:
        G1 = load_pretrain(G1, pretrain_path_1, device=DEVICE, init_weight=False)
        G2 = load_pretrain(G2, pretrain_path_2, device=DEVICE, init_weight=False)
        F1 = load_pretrain(F1, pretrain_F1, device=DEVICE)
        F2 = load_pretrain(F2, pretrain_F2, device=DEVICE)
        F3 = load_pretrain(F3, pretrain_F3, device=DEVICE)
    return G1, G2, F1, F2, F3
