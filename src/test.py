import argparse
import csv
from pathlib import Path

import torch

from config import Config
from model.basenet_2D import build_model
from utils.dataloader2D import build_dataloader


class TesterHer2:
    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.device)

    def get_dataloader(self):
        _, loader = build_dataloader(
            data_root=self.config.data_root, data_path=self.config.her2_test_dir,
            batch_size=self.config.batch_size, load_labels=True, shuffle=False,
            image_size=self.config.image_size)
        return loader

    def test(self, G1=None, F3=None, g1_checkpoint_path=None, f3_checkpoint_path=None):
        if (G1 is None) != (F3 is None):
            raise ValueError('Provide both encoder and classifier, or neither')
        if G1 is None:
            G1, _, _, _, F3 = build_model(
                backbone_name_1=self.config.model_G1_name,
                backbone_name_2=self.config.model_G2_name,
                class_num_1=self.config.class_num_1, class_num_2=self.config.class_num_2,
                DEVICE=self.device, pretrain=False, img_size=self.config.image_size)
            directory = Path(self.config.checkpoint_dir)
            encoder_path = g1_checkpoint_path or directory / 'G_her2_best.pth'
            head_path = f3_checkpoint_path or directory / 'F3_best.pth'
            G1.load_state_dict(torch.load(encoder_path, map_location=self.device, weights_only=True))
            F3.load_state_dict(torch.load(head_path, map_location=self.device, weights_only=True))
        G1.to(self.device).eval()
        F3.to(self.device).eval()
        rows = []
        with torch.inference_mode():
            for batch in self.get_dataloader():
                probabilities = F3(G1(batch['img_1'].to(self.device))).softmax(1).cpu().tolist()
                labels = batch['target'].tolist()
                for path, label, scores in zip(batch['path'], labels, probabilities, strict=True):
                    rows.append({
                        'filename': str(path), 'label': int(label),
                        'predicted_label': max(range(len(scores)), key=scores.__getitem__),
                        **{f'prob_class_{i}': float(score) for i, score in enumerate(scores)}})
        if not rows:
            raise ValueError('Test split is empty')
        output = Path(self.config.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        with (output / 'predictions.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        accuracy = sum(row['label'] == row['predicted_label'] for row in rows) / len(rows)
        print(f'Test accuracy: {accuracy:.4f}')
        return {'accuracy': accuracy, 'predictions': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run HER2 test inference.')
    parser.add_argument('--classes', type=int, choices=[2, 3], default=3)
    parser.add_argument('--checkpoint-dir', required=True)
    parser.add_argument('--test-list', required=True)
    parser.add_argument('--data-root', default='.')
    parser.add_argument('--output-dir', default='./results/inference')
    args = parser.parse_args()
    config = Config(class_num_2=args.classes, data_root=args.data_root,
                    her2_test_dir=args.test_list, checkpoint_dir=args.checkpoint_dir,
                    output_dir=args.output_dir)
    TesterHer2(config).test()
