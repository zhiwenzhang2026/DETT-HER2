"""Auxiliary objectives and stochastic prediction used by AUDH and EUTT."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def precision_log_probabilities(logits, log_variance):
    if logits.shape != log_variance.shape:
        raise ValueError('Aleatoric reliability must have one output per class')
    # Normalized p*q, where p=softmax(logits) and q=exp(-log_variance).
    return F.log_softmax(logits - log_variance.clamp(-10, 10), dim=1)


def precision_supervision(logits, log_variance, targets):
    return F.nll_loss(precision_log_probabilities(logits, log_variance), targets)


def symmetric_alignment(first_logits, first_variance, second_logits, second_variance):
    first = precision_log_probabilities(first_logits, first_variance)
    second = precision_log_probabilities(second_logits, second_variance)
    return ((first.exp() - second.exp()) * (first - second)).sum(dim=1).mean()


def module_modes(*networks):
    return {module: module.training for network in networks for module in network.modules()}


def restore_modes(modes):
    # Assigning the flag directly preserves mixed parent/child modes exactly.
    for module, training in modes.items():
        module.training = training


def estimate_epistemic_uncertainty(encoder, head, images, n_samples=5):
    if n_samples < 2:
        raise ValueError('MC dispersion requires at least two samples')
    modes = module_modes(encoder, head)
    try:
        encoder.eval()
        head.eval()
        dropout_types = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d,
                         nn.AlphaDropout, nn.FeatureAlphaDropout)
        stochastic_modules = [m for m in modes if isinstance(m, dropout_types) and m.p > 0]
        if not stochastic_modules:
            raise ValueError('MC sampling requires an active dropout module')
        for module in stochastic_modules:
            module.train()
        with torch.no_grad():
            probabilities = torch.stack([
                F.softmax(head(encoder(images)), dim=1) for _ in range(n_samples)
            ])
        dispersion = 4 * probabilities.var(dim=0, unbiased=False).mean(dim=1)
        return dispersion, probabilities.mean(dim=0)
    finally:
        restore_modes(modes)


def mutual_losses(vit_logits, cnn_logits, vit_teacher, cnn_teacher,
                  vit_dispersion, cnn_dispersion, threshold):
    """The teacher's stable set selects the opposite native student branch."""
    cnn_stable = cnn_dispersion < threshold
    vit_stable = vit_dispersion < threshold
    cnn_to_vit = vit_logits.sum() * 0
    vit_to_cnn = cnn_logits.sum() * 0
    if cnn_stable.any():
        cnn_to_vit = F.cross_entropy(
            vit_logits[cnn_stable], cnn_teacher[cnn_stable].detach().argmax(dim=1)
        )
    if vit_stable.any():
        vit_to_cnn = F.cross_entropy(
            cnn_logits[vit_stable], vit_teacher[vit_stable].detach().argmax(dim=1)
        )
    return cnn_to_vit, vit_to_cnn
