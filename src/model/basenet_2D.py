import copy
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import AlexNet_Weights, VGG16_Weights, ResNet101_Weights
import os
try:
    from .my_clip import CustomCLIPModel
    from .ResNet_2D import resnet34, resnet50
except ImportError:
    from my_clip import CustomCLIPModel
    from ResNet_2D import resnet34, resnet50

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

class AlexNetBase(nn.Module):

    def __init__(self, pret=True):
        super(AlexNetBase, self).__init__()
        weights = AlexNet_Weights.DEFAULT if pret else None
        model_alexnet = models.alexnet(weights=weights)
        self.features = nn.Sequential(*list(model_alexnet.features._modules.values())[:])
        self.classifier = nn.Sequential()
        for i in range(7):
            self.classifier.add_module('classifier' + str(i), model_alexnet.classifier[i])
        self.__in_features = model_alexnet.classifier[6].in_features

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), 256 * 6 * 6)
        x = self.classifier(x)
        return x

    def output_num(self):
        return self.__in_features

class VGGBase(nn.Module):

    def __init__(self, pret=True, no_pool=False):
        super(VGGBase, self).__init__()
        weights = VGG16_Weights.DEFAULT if pret else None
        vgg16 = models.vgg16(weights=weights)
        self.classifier = nn.Sequential(*list(vgg16.classifier._modules.values())[:-1])
        self.features = nn.Sequential(*list(vgg16.features._modules.values())[:])
        self.s = nn.Parameter(torch.FloatTensor([10]))

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), 7 * 7 * 512)
        x = self.classifier(x)
        return x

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
    if pretrained_dir is not None:
        os.environ['TORCH_HOME'] = pretrained_dir
    inc_1 = inc_2 = 1000
    if backbone_name_1 == 'vit':
        G1 = _load_vit_model(img_size, pretrain, pretrained_dir)
        if img_size > 224 and G1.head.out_features != inc_1:
            G1.head = nn.Linear(G1.head.in_features, inc_1)
    elif backbone_name_1 == 'swin':
        if img_size >= 384:
            G1 = timm.create_model(model_name='swin_base_patch4_window12_384.ms_in22k_ft_in1k', pretrained=pretrain, img_size=img_size)
        else:
            G1 = timm.create_model(model_name='swin_base_patch4_window7_224.ms_in1k', pretrained=pretrain, img_size=img_size)
    elif backbone_name_1 == 'coatnet-0':
        G1 = timm.create_model(model_name='coatnet_0_rw_224.sw_in1k', pretrained=True)
    elif backbone_name_1 == 'coatnet-2':
        G1 = timm.create_model(model_name='coatnet_rmlp_2_rw_224.sw_in1k', pretrained=True)
    elif backbone_name_1 == 'swinv2':
        G1 = timm.create_model(model_name='swinv2_base_window16_256.ms_in1k', pretrained=True)
    elif backbone_name_1 == 'clip':
        G1 = timm.create_model(model_name='timm/vit_base_patch32_clip_224.openai', pretrained=True)
        inc_1 = 512
    elif backbone_name_1 == 'resnet34':
        G1 = resnet34(pretrained=pretrain, inc=inc_1)
    elif backbone_name_1 == 'resnet50':
        G1 = resnet50(pretrained=pretrain, inc=inc_1)
    elif backbone_name_1 == 'resnet101':
        G1 = models.resnet101(weights=ResNet101_Weights.DEFAULT)
    elif backbone_name_1 == 'alexnet':
        G1 = AlexNetBase()
        inc_1 = 1000
    elif backbone_name_1 == 'vgg':
        G1 = VGGBase()
        inc_1 = 4096
    else:
        raise ValueError(f'Model {backbone_name_1} cannot be recognized.')
    G1 = G1.to(DEVICE)
    if backbone_name_2 == 'vit':
        G2 = _load_vit_model(img_size, pretrain, pretrained_dir)
    elif backbone_name_2 == 'swin':
        if img_size >= 384:
            G1 = timm.create_model(model_name='swin_base_patch4_window12_384.ms_in22k_ft_in1k', pretrained=pretrain, img_size=img_size)
        else:
            G1 = timm.create_model(model_name='swin_base_patch4_window7_224.ms_in1k', pretrained=pretrain, img_size=img_size)
    elif backbone_name_2 == 'coatnet-0':
        G2 = timm.create_model(model_name='coatnet_0_rw_224.sw_in1k', pretrained=pretrain)
    elif backbone_name_2 == 'coatnet-2':
        G2 = timm.create_model(model_name='coatnet_rmlp_2_rw_224.sw_in1k', pretrained=pretrain)
    elif backbone_name_2 == 'swinv2':
        G2 = timm.create_model(model_name='swinv2_base_window16_256.ms_in1k', pretrained=pretrain)
    elif backbone_name_2 == 'clip':
        G2 = timm.create_model(model_name='timm/vit_base_patch32_clip_224.openai', pretrained=pretrain)
        inc_2 = 512
    elif backbone_name_2 == 'resnet34':
        G2 = resnet34(pretrained=pretrain, inc=inc_2)
    elif backbone_name_2 == 'resnet50':
        G2 = resnet50(pretrained=pretrain, inc=inc_2)
        inc_2 = 1000
    elif backbone_name_2 == 'resnet101':
        G2 = timm.create_model('resnet101.a1_in1k', pretrained=pretrain)
        inc_2 = 1000
    elif backbone_name_2 == 'alexnet':
        G2 = AlexNetBase()
        inc_2 = 1000
    elif backbone_name_2 == 'vgg':
        G2 = VGGBase()
        inc_2 = 4096
    else:
        raise ValueError(f'Model {backbone_name_2} cannot be recognized.')
    G2 = G2.to(DEVICE)
    F1 = Predictor_deep(num_class=class_num_1, inc=inc_1, classwise_uncertainty=True).to(DEVICE)
    F2 = Predictor_deep(num_class=class_num_1, inc=inc_2, classwise_uncertainty=True).to(DEVICE)
    F3 = Predictor_deep(num_class=class_num_2, inc=inc_1).to(DEVICE)
    if pretrain:
        G1 = load_pretrain(G1, pretrain_path_1, device=DEVICE, init_weight=False)
        G2 = load_pretrain(G2, pretrain_path_2, device=DEVICE, init_weight=False)
        F1 = load_pretrain(F1, pretrain_F1, device=DEVICE)
        F2 = load_pretrain(F2, pretrain_F2, device=DEVICE)
        F3 = load_pretrain(F3, pretrain_F3, device=DEVICE)
    return (G1, G2, F1, F2, F3)
import copy
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import AlexNet_Weights, VGG16_Weights, ResNet101_Weights
import os

def _load_vit_model(img_size, pretrain, pretrained_dir):
    if img_size <= 224:
        return timm.create_model(model_name='vit_base_patch16_224', pretrained=pretrain, img_size=img_size)
    else:
        model = timm.create_model(model_name='vit_base_patch32_384', pretrained=False, img_size=img_size)
        if pretrain and pretrained_dir:
            local_weight = os.path.join(pretrained_dir, 'vit_base_patch32_384.safetensors')
            if os.path.exists(local_weight):
                try:
                    from safetensors.torch import load_file
                    print(f'Loading local ViT weights: {local_weight}')
                    state_dict = load_file(local_weight)
                    if 'pos_embed' in state_dict:
                        pos_embed_checkpoint = state_dict['pos_embed']
                        embedding_size = pos_embed_checkpoint.shape[-1]
                        num_patches = model.patch_embed.num_patches
                        num_extra_tokens = model.pos_embed.shape[-2] - num_patches
                        orig_size = int((pos_embed_checkpoint.shape[-2] - num_extra_tokens) ** 0.5)
                        new_size = int(num_patches ** 0.5)
                        if orig_size != new_size:
                            extra_tokens = pos_embed_checkpoint[:, :num_extra_tokens]
                            pos_tokens = pos_embed_checkpoint[:, num_extra_tokens:]
                            pos_tokens = pos_tokens.reshape(-1, orig_size, orig_size, embedding_size).permute(0, 3, 1, 2)
                            pos_tokens = torch.nn.functional.interpolate(pos_tokens, size=(new_size, new_size), mode='bicubic', align_corners=False)
                            pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2)
                            new_pos_embed = torch.cat((extra_tokens, pos_tokens), dim=1)
                            state_dict['pos_embed'] = new_pos_embed
                    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
                    if missing_keys:
                        print(f'Missing keys: {missing_keys[:3]}...' if len(missing_keys) > 3 else f'Missing keys: {missing_keys}')
                    if unexpected_keys:
                        print(f'Unexpected keys: {unexpected_keys[:3]}...' if len(unexpected_keys) > 3 else f'Unexpected keys: {unexpected_keys}')
                except Exception as e:
                    print(f'Failed to load local weights: {e}')
                    print('Model will use random initialization!')
            else:
                print(f'Local weight not found: {local_weight}')
                print('Model will use random initialization!')
        return model
