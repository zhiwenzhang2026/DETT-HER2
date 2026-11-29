import argparse
import os
import sys
from pathlib import Path
HER2_ROOT = Path(__file__).resolve().parent
SRC_DIR = HER2_ROOT / 'src'
sys.path.insert(0, str(SRC_DIR))
from config import Config
from train import PipelineTrainer
from utils.utils import set_seed

def lr_to_name(value):
    text = f'{value:g}'
    return text.replace('+', '').replace('-', 'm')

def parse_args():
    parser = argparse.ArgumentParser(description='Run Her2 src/train.py with a custom learning rate.')
    parser.add_argument('--lr', type=float, default=None, help='Set the Her2 stage learning rate lr_s2. Example: --lr 0.001')
    parser.add_argument('--lr-s1', type=float, default=None, help='Optional: set stage-1 learning rate lr_s1.')
    parser.add_argument('--lr-s2', type=float, default=None, help='Optional: set Her2 stage learning rate lr_s2. Overrides --lr.')
    parser.add_argument('--tag', type=str, default=None, help='Optional extra name appended to the output folder.')
    parser.add_argument('--classes', type=int, choices=[2, 3], default=3)
    parser.add_argument('--seed', type=int, default=3400)
    return parser.parse_args()

def build_config(args):
    config = Config(class_num_2=getattr(args, 'classes', 3), seed=getattr(args, 'seed', 3400))
    config.data_root = str(HER2_ROOT)
    config.pretrained_dir = str(HER2_ROOT / 'pretrained_models')
    if args.lr_s1 is not None:
        config.lr_s1 = args.lr_s1
    if args.lr_s2 is not None:
        config.lr_s2 = args.lr_s2
    elif args.lr is not None:
        config.lr_s2 = args.lr
    lr_parts = [f'lr_s2_{lr_to_name(config.lr_s2)}']
    if args.lr_s1 is not None:
        lr_parts.insert(0, f'lr_s1_{lr_to_name(config.lr_s1)}')
    if args.tag:
        lr_parts.append(args.tag)
    run_name = f'class_{config.class_num_2}_seed_{config.seed}_' + '_'.join(lr_parts)
    for field in ['source_train_dir', 'target_train_labeled_dir', 'target_train_unlabeled_dir', 'target_val_dir', 'her2_train_dir', 'her2_val_dir', 'her2_test_dir']:
        path = Path(getattr(config, field))
        if not path.is_absolute():
            setattr(config, field, str(HER2_ROOT / path))
    run_root = HER2_ROOT / 'results' / run_name
    config.output_dir = str(run_root / 'logs')
    config.checkpoint_dir = str(run_root / 'checkpoints')
    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    return (config, run_root)

def main():
    args = parse_args()
    config, run_root = build_config(args)
    print(f'Running Her2/src/train.py with lr_s1={config.lr_s1:g}, lr_s2={config.lr_s2:g}')
    print(f'Output folder: {run_root}')
    config.reliable_threshold = 0.3
    set_seed(config.seed)
    pipeline = PipelineTrainer(config)
    result = pipeline.run()
    from core_provenance import write_core_provenance
    write_core_provenance(config)
    return result
if __name__ == '__main__':
    main()
