"""Train the final HER2 head from three frozen original DETT teachers.

--help has no heavyweight runtime imports. No test images or output CSV enter
training; held-out lists are read only for split-overlap/provenance checks.
"""
from pathlib import Path
import argparse
import json
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
SPLIT_OPTIONS = {
    'source_list': 'source_train_dir', 'target_labeled_list': 'target_train_labeled_dir',
    'target_unlabeled_list': 'target_train_unlabeled_dir', 'aux_val_list': 'target_val_dir',
    'her2_train_list': 'her2_train_dir', 'her2_val_list': 'her2_val_dir',
    'her2_test_list': 'her2_test_dir',
}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--classes', type=int, choices=(2, 3), required=True)
    p.add_argument('--teachers', nargs=3, type=Path, required=True, metavar='CHECKPOINT_DIR')
    p.add_argument('--student-encoder-index', type=int, choices=(0, 1, 2), required=True,
                   help='Fix before test evaluation; default experiment uses index 0 (seed 3401).')
    p.add_argument('--seed', type=int, default=3401, help='Student-head initialization and shuffle seed, distinct identity from teacher seed')
    p.add_argument('--kd-weight', type=float, default=0.5)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--lr-s2', type=float, default=None, help='Default: inherit HER2 learning rate from the teacher protocol.')
    p.add_argument('--data-root', type=Path, default=ROOT)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default=None)
    for option in SPLIT_OPTIONS:
        p.add_argument('--' + option.replace('_', '-'), type=Path, default=None)
    return p


def build_pair(classes, device):
    # Match the selected deployed graph without allocating the other branch or
    # downloading ImageNet parameters; complete checkpoint states are required.
    from fusion import build_transfer_pair
    return build_transfer_pair(classes, device)


def run(args):
    if args.steps < 1 or args.kd_weight < 0:
        raise ValueError('Positive update count and nonnegative KL weight required')
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Output must be empty: existing run will not be overwritten')
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from config import Config
    from split_contract import read_ids, validate_split_lists
    from fusion import (FrozenTeacherBank, class_weights, fusion_loss, read_teacher_provenance,
                        sha256, split_hashes, validate_training_cache)
    from utils.dataloader2D import build_dataloader
    from utils.utils import set_seed

    args.output.mkdir(parents=True, exist_ok=True)
    checkpoints = args.output / 'checkpoints'
    options = dict(class_num_2=args.classes, seed=args.seed, data_root=str(args.data_root.resolve()),
                   adapt_iters=args.steps, checkpoint_dir=str(checkpoints),
                   output_dir=str(args.output / 'logs'))
    for option, field in SPLIT_OPTIONS.items():
        value = getattr(args, option)
        if value is not None:
            options[field] = str(value)
    cfg = Config(**options)
    if args.device:
        cfg.device = args.device
    device = torch.device(cfg.device)
    set_seed(args.seed)
    split_counts = validate_split_lists(cfg)
    split_sha = split_hashes(cfg)
    provenance = read_teacher_provenance(args.teachers, args.classes, split_sha)
    teacher_protocol = provenance[0]['provenance']['training_protocol']
    # Preserve the auxiliary experiment identity in the student record. The
    # final-head budget may be set independently through --steps.
    for field, value in teacher_protocol.items():
        if field != 'adapt_iters':
            setattr(cfg, field, value)
    if args.lr_s2 is not None:
        import math
        if not math.isfinite(args.lr_s2) or args.lr_s2 <= 0:
            raise ValueError('HER2-head learning rate must be finite and positive')
        cfg.lr_s2 = args.lr_s2
    pairs = [build_pair(args.classes, device) for _ in range(3)]
    for (encoder, head), rec in zip(pairs, provenance):
        directory = Path(rec['directory'])
        encoder.load_state_dict(torch.load(directory / 'G_her2_best.pth', map_location=device, weights_only=True), strict=True)
        head.load_state_dict(torch.load(directory / 'F3_best.pth', map_location=device, weights_only=True), strict=True)
    bank = FrozenTeacherBank([p[0] for p in pairs], [p[1] for p in pairs], args.student_encoder_index)
    student_encoder = bank.encoders[args.student_encoder_index]
    # Keep the student initialization independent of teacher graph construction.
    set_seed(args.seed)
    from model.basenet_2D import Predictor_deep
    student_head = Predictor_deep(num_class=args.classes, inc=1000).to(device)
    dataset, train_images = build_dataloader(cfg.data_root, str(Path(cfg.data_root) / cfg.her2_train_dir),
                                            cfg.batch_size, shuffle=False, image_size=cfg.image_size)
    _, val_images = build_dataloader(cfg.data_root, str(Path(cfg.data_root) / cfg.her2_val_dir),
                                     cfg.batch_size, shuffle=False, image_size=cfg.image_size)
    train_labels = {}
    train_members = read_ids(cfg, 'her2_train_dir', True, train_labels)
    forbidden_members = read_ids(cfg, 'her2_val_dir', True) | read_ids(cfg, 'her2_test_dir', True)
    start = time.perf_counter()
    feature_batches, target_batches, label_batches, paths = [], [], [], []
    for batch in train_images:
        features, q = bank(batch['img_1'].to(device))
        feature_batches.append(features.cpu())
        target_batches.append(q.cpu())
        label_batches.append(batch['target'].cpu())
        paths.extend(batch['path'])
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    features = torch.cat(feature_batches)
    targets = torch.cat(target_batches)
    labels = torch.cat(label_batches)
    ids = validate_training_cache(paths, labels, targets, train_members, forbidden_members,
                                  cfg.data_root, args.classes, train_labels)
    weights = class_weights(labels, args.classes).to(device)
    cache_path = args.output / 'train-consensus-cache.pt'
    torch.save(dict(features=features, labels=labels, targets=targets, train_ids=ids,
                    split_sha256=split_sha, teacher_records=provenance), cache_path)
    precompute_seconds = time.perf_counter() - start
    # Only the selected frozen encoder is retained; the three-teacher bank is
    # unnecessary after train-only target/feature precomputation.
    del bank, pairs, encoder, head
    train_cache = DataLoader(TensorDataset(features, labels, targets), batch_size=cfg.batch_size,
                            shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    optimizer = torch.optim.SGD(student_head.parameters(), lr=cfg.lr_s2, momentum=cfg.momentum,
                                weight_decay=cfg.weight_decay, nesterov=cfg.nesterov)
    best_acc, best_step = -1.0, None
    history = []
    start = time.perf_counter()
    stream = iter(train_cache)
    for step in range(args.steps):
        try:
            feature, label, q = next(stream)
        except StopIteration:
            stream = iter(train_cache)
            feature, label, q = next(stream)
        student_head.train()
        logits = student_head(feature.to(device))
        loss, terms = fusion_loss(logits, label.to(device), q.to(device), weights, args.kd_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % cfg.val_interval == 0 or step + 1 == args.steps:
            student_head.eval()
            correct, n = 0, 0
            with torch.no_grad():
                for batch in val_images:
                    val_logits = student_head(student_encoder(batch['img_1'].to(device)))
                    correct += (val_logits.argmax(1).cpu() == batch['target']).sum().item()
                    n += len(batch['target'])
            acc = correct / n
            history.append(dict(step=step + 1, ce=terms['ce'].item(), kl=terms['kl'].item(),
                                loss=loss.item(), validation_accuracy=acc))
            if acc > best_acc:
                best_acc, best_step = acc, step + 1
                torch.save(student_encoder.state_dict(), checkpoints / 'G_her2_best.pth')
                torch.save(student_head.state_dict(), checkpoints / 'F3_best.pth')
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    student_seconds = time.perf_counter() - start
    record = dict(format='DETT-class-aware-consensus-v1', classes=args.classes,
                  student_seed=args.seed, mode='full', kd_weight=args.kd_weight,
                  auxiliary_variant=cfg.auxiliary_variant, transfer_branch=cfg.transfer_branch,
                  lr_vit=cfg.lr_vit, lr_cnn=cfg.lr_cnn, reliable_threshold=cfg.reliable_threshold,
                  teacher_training_protocol=teacher_protocol,
                  student_encoder_index=args.student_encoder_index, teacher_records=provenance,
                  student_encoder_frozen=True, train_updates=args.steps,
                  train_counts=torch.bincount(labels, minlength=args.classes).tolist(),
                  class_weights=weights.cpu().tolist(), split_counts=split_counts, split_sha256=split_sha,
                  cache_sha256=sha256(cache_path), cache_scope='HER2 training cases only',
                  test_images_loaded=False, best_step=best_step, validation_accuracy=best_acc,
                  checkpoint_sha256={n: sha256(checkpoints / n) for n in ('G_her2_best.pth', 'F3_best.pth')},
                  timing=dict(precompute_seconds=precompute_seconds, student_stage_seconds=student_seconds,
                              includes_teacher_training=False, teacher_training_runs=3,
                              additional_auxiliary_training_runs=0),
                  config={k: v for k, v in vars(cfg).items()}, history=history)
    (checkpoints / 'fusion-provenance.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps({'best_step': best_step, 'validation_accuracy': best_acc,
                      'test_images_loaded': False, 'output': str(args.output)}, indent=2))
    return record


if __name__ == '__main__':
    run(parser().parse_args())
