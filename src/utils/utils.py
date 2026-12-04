import os
import random
import numpy as np
import torch
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc
import sys

def set_seed(seed=1024):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    try:
        torch.use_deterministic_algorithms(True)
    except AttributeError:
        pass

class AverageMeter:

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count != 0 else 0

def inv_lr_scheduler(param_lr, optimizer, iter_num, gamma=0.0001, power=0.75, init_lr=0.001):
    lr = init_lr * (1 + gamma * iter_num) ** (-power)
    i = 0
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr * param_lr[i]
        i += 1
    return optimizer

class Logger:

    def __init__(self, log_file):
        self.terminal = sys.stdout
        self.log = open(log_file, 'a', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()

def compute_auc_roc(labels, probs):
    n_classes = probs.shape[1]
    labels_onehot = np.eye(n_classes)[labels]
    auc_scores = {}
    roc_data = {}
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(labels_onehot[:, i], probs[:, i])
        roc_auc = auc(fpr, tpr)
        auc_scores[i] = roc_auc
        roc_data[i] = {'fpr': fpr, 'tpr': tpr}
    fpr_micro, tpr_micro, _ = roc_curve(labels_onehot.ravel(), probs.ravel())
    auc_scores['micro'] = auc(fpr_micro, tpr_micro)
    roc_data['micro'] = {'fpr': fpr_micro, 'tpr': tpr_micro}
    auc_scores['macro'] = np.mean([auc_scores[i] for i in range(n_classes)])
    return (auc_scores, roc_data)
