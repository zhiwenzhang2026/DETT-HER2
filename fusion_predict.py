"""Single-encoder raw-score inference from CE or refined checkpoints."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--classes', type=int, choices=(2, 3), required=True)
    p.add_argument('--checkpoint-dir', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--list', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    return p


def run(args):
    if args.output.exists():
        raise FileExistsError('Prediction output already exists')
    import torch
    from fusion import sha256
    from fusion_run import build_pair
    from utils.dataloader2D import build_dataloader
    metadata = args.checkpoint_dir / 'fusion-provenance.json'
    if not metadata.exists():
        metadata = args.checkpoint_dir / 'teacher-provenance.json'
    provenance = json.loads(metadata.read_text(encoding='utf-8'))
    if provenance['classes'] != args.classes:
        raise ValueError('Inference task differs from trained student task')
    for name in ('G_her2_best.pth', 'F3_best.pth'):
        if sha256(args.checkpoint_dir / name) != provenance['checkpoint_sha256'][name]:
            raise ValueError('Student checkpoint hash mismatch')
    branch = provenance.get('transfer_branch')
    if branch != 'vit' or provenance.get('auxiliary_variant') != 'full':
        raise ValueError('Checkpoint must use the complete DETT pipeline and ViT encoder')
    encoder, head = build_pair(args.classes, args.device)
    for model, name in ((encoder, 'G_her2_best.pth'), (head, 'F3_best.pth')):
        model.load_state_dict(torch.load(args.checkpoint_dir / name, map_location=args.device, weights_only=True))
        model.requires_grad_(False)
        model.eval()
    _, loader = build_dataloader(str(args.data_root), str(args.list), batch_size=16, shuffle=False)
    rows = []
    with torch.no_grad():
        for batch in loader:
            p = head(encoder(batch['img_1'].to(args.device))).softmax(1).cpu()
            for i, path in enumerate(batch['path']):
                rows.append(dict(filename=path, label=int(batch['target'][i]),
                                 predicted_label=int(p[i].argmax()),
                                 **{f'prob_class_{c}': float(p[i, c]) for c in range(args.classes)}))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == '__main__':
    run(parser().parse_args())
