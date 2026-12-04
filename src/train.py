import os
import sys
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from model.basenet_2D import build_model
from utils.dataloader2D import build_dataloader
from utils.utils import set_seed
from config import Config
from test import TesterHer2
from staged import Trainer
from auxiliary import estimate_epistemic_uncertainty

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
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.metrics_excel_path = os.path.join(self.config.checkpoint_dir, f'training_metrics_{timestamp}.xlsx')

    def get_dataloader(self):
        _, her2_train_dataloader = build_dataloader(data_root=self.config.data_root, data_path=self.config.her2_train_dir, batch_size=self.config.batch_size, load_labels=True, shuffle=True, image_size=self.config.image_size)
        return her2_train_dataloader

    def get_val_dataloader(self):
        _, her2_val_dataloader = build_dataloader(data_root=self.config.data_root, data_path=self.config.her2_val_dir, batch_size=self.config.batch_size, load_labels=True, shuffle=False, image_size=self.config.image_size)
        return her2_val_dataloader

    def _validate(self, G1, F3, dataloader):
        G1.eval()
        F3.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        all_paths = []
        with torch.no_grad():
            for batch in dataloader:
                images = batch['img_1'].to(self.device)
                labels = batch['target'].to(self.device)
                paths = batch['path']
                logits = F3(G1(images))
                probs = F.softmax(logits, dim=1)
                _, preds = torch.max(logits, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_paths.extend(paths)
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        acc = accuracy_score(all_labels, all_preds)
        precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
        recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
        f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        cm = confusion_matrix(all_labels, all_preds, labels=list(range(self.config.class_num_2)))
        return {'accuracy': acc, 'precision': precision, 'recall': recall, 'f1_score': f1, 'confusion_matrix': cm, 'predictions': all_preds, 'labels': all_labels, 'probabilities': all_probs, 'paths': all_paths}

    def _save_predictions_to_excel(self, val_metrics, step):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'prediction_probabilities_{timestamp}.xlsx'
        filepath = os.path.join(self.config.checkpoint_dir, filename)
        image_names = [os.path.basename(path) for path in val_metrics['paths']]
        data = {'image_name': image_names, 'true_label': val_metrics['labels']}
        num_classes = val_metrics['probabilities'].shape[1]
        for i in range(num_classes):
            data[f'probability_of_{i}'] = val_metrics['probabilities'][:, i]
        data['predicted_label'] = val_metrics['predictions']
        df = pd.DataFrame(data)
        df.to_excel(filepath, index=False, engine='openpyxl')
        print(f'Prediction probabilities saved to: {filepath}')

    def _save_metrics_to_excel(self, metrics_record):
        if os.path.exists(self.metrics_excel_path):
            df_existing = pd.read_excel(self.metrics_excel_path, engine='openpyxl')
            df_new = pd.DataFrame([metrics_record])
            df = pd.concat([df_existing, df_new], ignore_index=True)
        else:
            df = pd.DataFrame([metrics_record])
        df.to_excel(self.metrics_excel_path, index=False, engine='openpyxl')

    def _extract_confusion_matrix_metrics(self, cm, num_classes=3):
        metrics = {}
        for i in range(num_classes):
            tp = cm[i, i]
            fp = cm[:, i].sum() - tp
            fn = cm[i, :].sum() - tp
            tn = cm.sum() - tp - fp - fn
            metrics[f'Class{i}_TP'] = int(tp)
            metrics[f'Class{i}_FP'] = int(fp)
            metrics[f'Class{i}_FN'] = int(fn)
            metrics[f'Class{i}_TN'] = int(tn)
        return metrics

    def train(self, G=None, F=None):
        her2_train_dataloader = self.get_dataloader()
        her2_val_dataloader = self.get_val_dataloader()
        G1, G2, _, _, F3 = build_model(backbone_name_1=self.config.model_G1_name, backbone_name_2=self.config.model_G2_name, class_num_1=self.config.class_num_1, class_num_2=self.config.class_num_2, DEVICE=self.device, pretrain=self.config.pretrained, img_size=self.config.image_size, pretrained_dir=self.config.pretrained_dir)
        del G2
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
                val_acc, val_pre, val_rec, val_f1 = (val_metrics['accuracy'], val_metrics['precision'], val_metrics['recall'], val_metrics['f1_score'])
                cm = val_metrics['confusion_matrix']
                cm_metrics = self._extract_confusion_matrix_metrics(cm, num_classes=self.config.class_num_2)
                metrics_record = {'Epoch': step, 'Accuracy': round(val_acc, 5), 'Precision': round(val_pre, 5), 'Recall': round(val_rec, 5), 'F1_Score': round(val_f1, 5)}
                metrics_record.update(cm_metrics)
                self._save_metrics_to_excel(metrics_record)
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    torch.save(G1.state_dict(), os.path.join(self.config.checkpoint_dir, 'G_her2_best.pth'))
                    torch.save(F3.state_dict(), os.path.join(self.config.checkpoint_dir, 'F3_best.pth'))
                    print(f'\n[Step {step}] Val acc improved: {val_acc:.2%}, saved!')
                    print(f'[Step {step}] Val metrics - Acc: {val_acc:.2%}, Prec: {val_pre:.2%}, Rec: {val_rec:.2%}, F1: {val_f1:.2%}')
                    print(f'\nConfusion Matrix:\n{cm}\n')
                    print(f'Metrics saved to: {self.metrics_excel_path}')
                G1.eval()
                F3.train()
        print(f'\nTraining completed. All metrics saved to: {self.metrics_excel_path}')
        G1.load_state_dict(torch.load(os.path.join(self.config.checkpoint_dir, 'G_her2_best.pth')))
        F3.load_state_dict(torch.load(os.path.join(self.config.checkpoint_dir, 'F3_best.pth')))
        return (G1, F3)


if __name__ == '__main__':
    config = Config()
    set_seed(config.seed)
    PipelineTrainer(config).run()
