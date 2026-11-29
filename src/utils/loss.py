import torch
import torch.nn.functional as F

def ce_loss(logits, targets, reduction='none'):
    if logits.shape == targets.shape:
        log_pred = F.log_softmax(logits, dim=-1)
        nll_loss = torch.sum(-targets * log_pred, dim=1)
        if reduction == 'none':
            return nll_loss
        else:
            return nll_loss.mean()
    else:
        log_pred = F.log_softmax(logits, dim=-1)
        return F.nll_loss(log_pred, targets, reduction=reduction)

def consistency_loss(logits_u_str, logits_u_w, threshold=0.6):
    pseudo_label = torch.softmax(logits_u_w, dim=1)
    max_probs, targets_u = torch.max(pseudo_label, dim=-1)
    mask = max_probs.ge(threshold).float()
    loss = (ce_loss(logits_u_str, targets_u, reduction='none') * mask).mean()
    return loss
