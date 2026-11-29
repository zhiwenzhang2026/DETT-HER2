import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from model.basenet_2D import build_model
from utils.dataloader2D import build_dataloader
from utils.utils import set_seed
from config import Config
from test import TesterHer2
from staged import Trainer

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


class PipelineTrainer:

    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.device)
        log_file = os.path.join(config.output_dir, f'training_log.txt')
        self.logger = Logger(log_file)
        sys.stdout = self.logger
        sys.stderr = self.logger

    def run(self):
        try:
            from split_contract import validate_split_lists
            validate_split_lists(self.config)
            trainer = Trainer(self.config)
            G1, G2, F1, F2, F3 = trainer.train()
            her2_trainer = TrainerHer2(self.config)
            G1, F3 = her2_trainer.train(G=G1)
            her2_tester = TesterHer2(self.config)
            results = her2_tester.test(G1, F3)
            return results
        finally:
            sys.stdout = self.logger.terminal
            sys.stderr = sys.__stderr__
            self.logger.close()


class TrainerHer2:

    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.device)

    def get_dataloader(self):
        _, her2_train_dataloader = build_dataloader(data_root=self.config.data_root, data_path=self.config.her2_train_dir, batch_size=self.config.batch_size, load_labels=True, shuffle=True, image_size=self.config.image_size)
        return her2_train_dataloader

    def get_val_dataloader(self):
        _, her2_val_dataloader = build_dataloader(data_root=self.config.data_root, data_path=self.config.her2_val_dir, batch_size=self.config.batch_size, load_labels=True, shuffle=False, image_size=self.config.image_size)
        return her2_val_dataloader

    def _validate(self, G1, F3, dataloader):
        G1.eval()
        F3.eval()
        correct = total = 0
        with torch.no_grad():
            for batch in dataloader:
                images = batch['img_1'].to(self.device)
                labels = batch['target'].to(self.device)
                predictions = F3(G1(images)).argmax(1)
                correct += (predictions == labels).sum().item()
                total += labels.numel()
        if not total:
            raise ValueError('Validation split is empty')
        return {'accuracy': correct / total}

    def train(self, G=None, F=None):
        her2_train_dataloader = self.get_dataloader()
        her2_val_dataloader = self.get_val_dataloader()
        G1, _, _, _, F3 = build_model(backbone_name_1=self.config.model_G1_name, backbone_name_2=self.config.model_G2_name, class_num_1=self.config.class_num_1, class_num_2=self.config.class_num_2, DEVICE=self.device, pretrain=self.config.pretrained, img_size=self.config.image_size, pretrained_dir=self.config.pretrained_dir)
        if G is not None:
            G1.load_state_dict(G.state_dict())
        if F is not None:
            F3.load_state_dict(F.state_dict())
        G1 = G1.to(self.device)
        F3 = F3.to(self.device)
        G1.requires_grad_(False)
        G1.eval()
        F3.train()
        optimizer_f3 = optim.SGD(F3.parameters(), lr=self.config.lr_s2, momentum=self.config.momentum, weight_decay=self.config.weight_decay, nesterov=self.config.nesterov)
        ce_criterion = nn.CrossEntropyLoss().to(self.device)
        len_her2 = len(her2_train_dataloader)
        best_val_acc = -1.0
        pbar = tqdm(range(self.config.adapt_iters), desc='Training')
        for step in pbar:
            lr_g1 = optimizer_f3.param_groups[0]['lr']
            if step % len_her2 == 0:
                iter_her2 = iter(her2_train_dataloader)
            batch = next(iter_her2)
            images = batch['img_1'].to(self.device)
            labels = batch['target'].to(self.device)
            F3.train()
            with torch.no_grad():
                features = G1(images)
            logits = F3(features)
            loss = ce_criterion(logits, labels)
            optimizer_f3.zero_grad()
            loss.backward()
            optimizer_f3.step()
            with torch.no_grad():
                _, preds = torch.max(logits, 1)
                train_acc = (preds == labels).sum().item() / labels.size(0)
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'train_acc': f'{train_acc:.2%}', 'lr': f'{lr_g1:.6f}'})
            if (step + 1) % self.config.val_interval == 0 or step == self.config.adapt_iters - 1:
                G1.eval()
                F3.eval()
                val_metrics = self._validate(G1, F3, her2_val_dataloader)
                val_acc = val_metrics['accuracy']
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    torch.save(G1.state_dict(), os.path.join(self.config.checkpoint_dir, 'G_her2_best.pth'))
                    torch.save(F3.state_dict(), os.path.join(self.config.checkpoint_dir, 'F3_best.pth'))
                    print(f'\n[Step {step}] Val acc improved: {val_acc:.2%}, saved!')
                G1.eval()
                F3.train()
        G1.load_state_dict(torch.load(os.path.join(self.config.checkpoint_dir, 'G_her2_best.pth')))
        F3.load_state_dict(torch.load(os.path.join(self.config.checkpoint_dir, 'F3_best.pth')))
        return (G1, F3)


if __name__ == '__main__':
    config = Config()
    set_seed(config.seed)
    PipelineTrainer(config).run()
