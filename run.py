"""Train one DETT transfer model and its HER2 reference classifier."""
import argparse
import hashlib
import sys
from pathlib import Path

HER2_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(HER2_ROOT / 'src'))
from config import Config

SPLIT_OPTIONS = {
    'source_list': 'source_train_dir',
    'target_labeled_list': 'target_train_labeled_dir',
    'target_unlabeled_list': 'target_train_unlabeled_dir',
    'aux_val_list': 'target_val_dir',
    'her2_train_list': 'her2_train_dir',
    'her2_val_list': 'her2_val_dir',
    'her2_test_list': 'her2_test_dir',
}


def lr_to_name(value):
    return f'{value:g}'.replace('+', '').replace('-', 'm')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lr', type=float, default=None, help='Alias for --lr-s2.')
    parser.add_argument('--lr-s1', type=float, default=0.001,
                        help='Shared fallback for auxiliary branch learning rates.')
    parser.add_argument('--lr-s2', type=float, default=None,
                        help='HER2-head learning rate; overrides --lr. Default 0.001.')
    parser.add_argument('--lr-vit', type=float, default=None)
    parser.add_argument('--lr-cnn', type=float, default=None)
    parser.add_argument('--tau', type=float, default=0.3)
    parser.add_argument('--mc-samples', type=int, default=5)
    parser.add_argument('--pretrain-steps', type=int, default=100)
    parser.add_argument('--precision-steps', type=int, default=100)
    parser.add_argument('--alignment-steps', type=int, default=100)
    parser.add_argument('--mutual-steps', type=int, default=100)
    parser.add_argument('--her2-steps', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--val-interval', type=int, default=2)
    parser.add_argument('--device', default=None)
    parser.add_argument('--no-pretrained', action='store_true')
    parser.add_argument('--data-root', type=Path, default=HER2_ROOT)
    parser.add_argument('--pretrained-dir', type=Path, default=HER2_ROOT / 'pretrained_models')
    for option in SPLIT_OPTIONS:
        parser.add_argument('--' + option.replace('_', '-'), type=Path, default=None)
    parser.add_argument('--output', type=Path, default=None, help='Run root containing logs/ and checkpoints/.')
    parser.add_argument('--tag', default=None)
    parser.add_argument('--classes', type=int, choices=(2, 3), default=3)
    parser.add_argument('--seed', type=int, default=3400)
    return parser.parse_args(argv)


def build_config(args):
    lr_her2 = args.lr_s2 if args.lr_s2 is not None else (args.lr if args.lr is not None else 0.001)
    lr_vit = args.lr_s1 if args.lr_vit is None else args.lr_vit
    lr_cnn = args.lr_s1 if args.lr_cnn is None else args.lr_cnn
    # Keep checkpoint paths short on Windows while retaining every setting in
    # the default run identity and in the saved provenance.
    identity = repr(sorted((key, str(value)) for key, value in vars(args).items()
                           if key not in ('output', 'tag')))
    run_name = f'c{args.classes}_s{args.seed}_' + hashlib.sha256(identity.encode('utf-8')).hexdigest()[:12]
    if args.tag:
        run_name += '_' + args.tag
    run_root = (args.output if args.output is not None else HER2_ROOT / 'results' / run_name).resolve()
    if run_root.exists() and any(run_root.iterdir()):
        raise FileExistsError('Output must be empty: existing teacher artifacts will not be overwritten')
    data_root = args.data_root.resolve()
    options = dict(class_num_2=args.classes, seed=args.seed,
                   lr_s1=args.lr_s1, lr_s2=lr_her2, lr_vit=lr_vit, lr_cnn=lr_cnn,
                   reliable_threshold=args.tau, mc_samples=args.mc_samples,
                   pretrain_steps=args.pretrain_steps, precision_steps=args.precision_steps,
                   alignment_steps=args.alignment_steps, adapt_iters_binary=args.mutual_steps,
                   adapt_iters=args.her2_steps, batch_size=args.batch_size,
                   val_interval=args.val_interval, pretrained=not args.no_pretrained,
                   data_root=str(data_root), pretrained_dir=str(args.pretrained_dir.resolve()),
                   output_dir=str(run_root / 'logs'), checkpoint_dir=str(run_root / 'checkpoints'))
    if args.device is not None:
        options['device'] = args.device
    for option, field in SPLIT_OPTIONS.items():
        value = getattr(args, option)
        if value is not None:
            options[field] = str(value if value.is_absolute() else data_root / value)
    config = Config(**options)
    for field in SPLIT_OPTIONS.values():
        path = Path(getattr(config, field))
        if not path.is_absolute():
            setattr(config, field, str(data_root / path))
    return config, run_root


def main():
    args = parse_args()
    config, run_root = build_config(args)
    from train import PipelineTrainer
    from utils.utils import set_seed
    from core_provenance import write_core_provenance
    print(f'lr_vit={config.lr_vit:g}; lr_cnn={config.lr_cnn:g}; tau={config.reliable_threshold:g}')
    print(f'Output folder: {run_root}')
    set_seed(config.seed)
    result = PipelineTrainer(config).run()
    write_core_provenance(config)
    return result


if __name__ == '__main__':
    main()
