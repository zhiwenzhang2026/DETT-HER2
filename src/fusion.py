"""Class-aware consensus distillation. No model-backbone or image imports.

The three frozen CE teachers are trained before this stage. Their training-case
probabilities are aggregated; no held-out prediction file is accepted as input.
"""
from pathlib import Path
import hashlib
import json

import torch
from torch import nn
from torch.nn import functional as F

PROTOCOL_FIELDS = (
    'auxiliary_variant', 'transfer_branch', 'lr_vit', 'lr_cnn', 'lr_s2',
    'reliable_threshold', 'mc_samples', 'pretrain_steps', 'precision_steps',
    'alignment_steps', 'adapt_iters_binary', 'adapt_iters', 'batch_size',
    'image_size', 'pretrained', 'momentum', 'weight_decay', 'nesterov', 'val_interval',
    'model_G1_name', 'model_G2_name',
)


def training_protocol(config):
    """Shared teacher settings; exclude seed, device and artifact paths."""
    return {name: getattr(config, name) for name in PROTOCOL_FIELDS}


def build_transfer_pair(classes, device):
    """Construct only the deployed encoder/head, with no pretrained download."""
    from model.basenet_2D import _load_vit_model, Predictor_deep
    encoder = _load_vit_model(224, False, None)
    return encoder.to(device), Predictor_deep(num_class=classes, inc=1000).to(device)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(path, root):
    path = Path(path)
    if not path.is_absolute():
        path = Path(root) / path
    return str(path.resolve()).casefold()


def class_weights(labels, classes):
    """w_c=n_c^(-1/2)/(sum_c n_c*n_c^(-1/2)/N), from train only."""
    labels = torch.as_tensor(labels, dtype=torch.long)
    if classes not in (2, 3) or labels.ndim != 1 or not labels.numel():
        raise ValueError('Expected nonempty 1-D training labels and 2/3 classes')
    if (labels < 0).any() or (labels >= classes).any():
        raise ValueError('Training label out of range')
    counts = torch.bincount(labels, minlength=classes).to(torch.float32)
    if (counts == 0).any():
        raise ValueError('Every configured class must occur in HER2 training')
    raw = counts.rsqrt()
    return raw / ((raw * counts).sum() / counts.sum())


def median_consensus(probabilities):
    """Coordinate median across exactly three teachers, then class normalization."""
    if probabilities.ndim != 3 or probabilities.shape[0] != 3:
        raise ValueError('Expected three teacher probability matrices')
    q = probabilities.detach()
    if not torch.isfinite(q).all() or (q < 0).any():
        raise ValueError('Teacher probabilities must be finite and nonnegative')
    if not torch.allclose(q.sum(-1), torch.ones_like(q.sum(-1)), atol=1e-5):
        raise ValueError('Teacher rows must sum to one')
    q = q.median(dim=0).values
    if (q.sum(-1) <= 0).any():
        raise ValueError('Zero consensus row')
    return q / q.sum(-1, keepdim=True)


def fusion_loss(logits, labels, q, weights, kd_weight=0.5):
    if kd_weight < 0:
        raise ValueError('Negative distillation weight')
    if logits.ndim != 2 or weights.shape != (logits.shape[1],):
        raise ValueError('Class dimension mismatch')
    ce_i = F.cross_entropy(logits, labels, reduction='none')
    ce = (ce_i * weights[labels]).mean()
    if q.shape != logits.shape:
        raise ValueError('Student/teacher output dimensions differ')
    q = q.detach()
    if not torch.isfinite(q).all() or (q < 0).any() or not torch.allclose(q.sum(1), torch.ones_like(q[:, 0]), atol=1e-5):
        raise ValueError('Invalid consensus probability targets')
    kd = F.kl_div(F.log_softmax(logits, dim=1), q, reduction='batchmean')
    return ce + kd_weight * kd, {'ce': ce.detach(), 'kl': kd.detach()}


class FrozenTeacherBank(nn.Module):
    def __init__(self, encoders, heads, student_index):
        super().__init__()
        if len(encoders) != 3 or len(heads) != 3 or student_index not in range(3):
            raise ValueError('Exactly three teachers and an explicit index 0/1/2 required')
        self.encoders = nn.ModuleList(encoders)
        self.heads = nn.ModuleList(heads)
        self.student_index = student_index
        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, images):
        self.eval()
        features = [encoder(images) for encoder in self.encoders]
        prob = torch.stack([head(feature).softmax(1) for head, feature in zip(self.heads, features)])
        return features[self.student_index].detach(), median_consensus(prob)


def split_hashes(config):
    fields = ['source_train_dir', 'target_train_labeled_dir', 'target_train_unlabeled_dir',
              'target_val_dir', 'her2_train_dir', 'her2_val_dir', 'her2_test_dir']
    return {name: sha256(Path(config.data_root) / getattr(config, name)) for name in fields}


def read_teacher_provenance(directories, classes, expected_split_hashes):
    """Fail closed on incompatible task, split, checkpoint, or recursive teachers."""
    directories = [Path(p).resolve() for p in directories]
    if classes not in (2, 3) or len(directories) != 3 or len(set(directories)) != 3:
        raise ValueError('Require exactly three different checkpoint directories for 2/3-class task')
    records = []
    for directory in directories:
        meta_path = directory / 'teacher-provenance.json'
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        if meta.get('classes') != classes or meta.get('her2_loss') != 'ce':
            raise ValueError('Teachers must be original CE models for the same task')
        if meta.get('split_hashes') != expected_split_hashes:
            raise ValueError('Teacher split manifest differs from student split manifest')
        protocol = meta.get('training_protocol')
        if not isinstance(protocol, dict) or set(protocol) != set(PROTOCOL_FIELDS):
            raise ValueError('Teacher requires complete variant/branch/budget provenance')
        if protocol['auxiliary_variant'] != 'full' or protocol['transfer_branch'] != 'vit':
            raise ValueError('Teacher must use the complete DETT pipeline and ViT transfer encoder')
        for name in ('auxiliary_variant', 'transfer_branch', 'lr_vit', 'lr_cnn', 'reliable_threshold'):
            if meta.get(name) != protocol[name]:
                raise ValueError(f'Teacher provenance disagrees on {name}')
        encoder_name = 'vit_base_patch16_224'
        if (meta.get('encoder') != encoder_name or protocol['image_size'] != 224
                or protocol['model_G1_name'] != 'vit' or protocol['model_G2_name'] != 'resnet34'):
            raise ValueError('Teacher encoder graph differs from the supported deployed graph')
        if records and protocol != records[0]['provenance']['training_protocol']:
            raise ValueError('Teacher variant, branch, learning rates, threshold or budgets differ within bank')
        expected = meta.get('checkpoint_sha256', {})
        for name in ('G_her2_best.pth', 'F3_best.pth'):
            if sha256(directory / name) != expected.get(name):
                raise ValueError(f'Teacher checkpoint hash mismatch: {name}')
        log = directory / meta['training_log_relative']
        if sha256(log) != meta.get('training_log_sha256'):
            raise ValueError('Teacher training log hash mismatch')
        records.append(dict(directory=str(directory), provenance=meta,
                            provenance_sha256=sha256(meta_path)))
    if len({r['provenance']['seed'] for r in records}) != 3:
        raise ValueError('Teachers must have three different original run seeds')
    return records


def validate_training_cache(paths, labels, targets, train_members, forbidden_members, root, classes,
                            expected_labels=None):
    """Identity gate before a generated cache can enter optimization."""
    ids = [identity(p, root) for p in paths]
    if len(ids) != len(set(ids)) or set(ids) != set(train_members):
        raise ValueError('Cache must contain each HER2 training case exactly once')
    if set(ids) & set(forbidden_members):
        raise ValueError('Validation/test cases cannot enter the training target cache')
    if labels.shape != (len(ids),) or targets.shape != (len(ids), classes):
        raise ValueError('Cache shapes do not match task and train list')
    if expected_labels is not None:
        if any(int(label) != expected_labels[image] for image, label in zip(ids, labels)):
            raise ValueError('Cache label differs from HER2 training-list label')
    if not torch.isfinite(targets).all() or (targets < 0).any() or not torch.allclose(targets.sum(1), torch.ones(len(ids), device=targets.device), atol=1e-5):
        raise ValueError('Cache has invalid teacher targets')
    class_weights(labels, classes)
    return ids
