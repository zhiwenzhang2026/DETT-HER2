import os
import math
from dataclasses import dataclass, field
import torch


@dataclass
class Config:
    seed: int = 3400
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    model_G1_name: str = 'vit'
    model_G2_name: str = 'resnet34'
    class_num_1: int = 2
    class_num_2: int = 3
    pretrained: bool = True
    auxiliary_variant: str = field(default='full', init=False)
    transfer_branch: str = field(default='vit', init=False)
    num_workers: int = 0
    pretrain_steps: int = 100
    precision_steps: int = 100
    alignment_steps: int = 100
    adapt_iters_binary: int = 100
    adapt_iters: int = 1000
    batch_size: int = 16
    image_size: int = 224
    use_augmentation: bool = False
    val_interval: int = 2
    val_all: bool = True
    lr_s1: float = 0.001
    lr_s2: float = 0.001
    lr_vit: float | None = None
    lr_cnn: float | None = None
    momentum: float = 0.9
    weight_decay: float = 1e-05
    nesterov: bool = True
    mc_samples: int = 5
    reliable_threshold: float = 0.3
    data_root: str = '.'
    source_train_dir: str = 'dataset/Source.txt'
    target_train_unlabeled_dir: str = 'dataset/Target_unlabeled.txt'
    target_train_labeled_dir: str = 'dataset/Target_labeled.txt'
    target_val_dir: str = 'dataset/Target_val.txt'
    her2_train_dir: str | None = None
    her2_val_dir: str | None = None
    her2_test_dir: str | None = None
    output_dir: str | None = None
    checkpoint_dir: str | None = None
    pretrained_dir: str = './pretrained_models'

    def __post_init__(self):
        if (self.model_G1_name, self.model_G2_name, self.image_size) != ('vit', 'resnet34', 224):
            raise ValueError('DETT uses ViT-B/16 and ResNet-34 with 224-pixel inputs')
        self.lr_vit = self.lr_s1 if self.lr_vit is None else self.lr_vit
        self.lr_cnn = self.lr_s1 if self.lr_cnn is None else self.lr_cnn
        if any(not math.isfinite(rate) or rate <= 0
               for rate in (self.lr_s1, self.lr_s2, self.lr_vit, self.lr_cnn)):
            raise ValueError('Learning rates must be finite and positive')
        if any(value < 1 for value in (self.pretrain_steps, self.precision_steps,
                                      self.alignment_steps, self.adapt_iters_binary,
                                      self.adapt_iters, self.batch_size, self.val_interval)):
            raise ValueError('Stage budgets, batch size and validation interval must be positive')
        if self.class_num_2 not in (2, 3):
            raise ValueError('HER2 class count must be 2 or 3')
        if self.mc_samples < 2 or not 0 <= self.reliable_threshold <= 1:
            raise ValueError('Invalid MC sample count or normalized uncertainty threshold')
        suffix = '_2class' if self.class_num_2 == 2 else ''
        for field, split in [('her2_train_dir', 'train'), ('her2_val_dir', 'val'), ('her2_test_dir', 'test')]:
            if getattr(self, field) is None:
                setattr(self, field, f'dataset/her2_{split}{suffix}.txt')
        task = 'binary' if self.class_num_2 == 2 else 'three_class'
        if self.output_dir is None:
            self.output_dir = f'./results/results_{task}/logs'
        if self.checkpoint_dir is None:
            self.checkpoint_dir = f'./results/results_{task}/checkpoints'
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
