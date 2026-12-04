import os
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import precision_recall_curve, average_precision_score, roc_auc_score
from sklearn.metrics import brier_score_loss
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import sys
from datetime import datetime
from sklearn.utils import resample
from model.basenet_2D import build_model
from utils.dataloader2D import build_dataloader
from config import Config
from utils.utils import Logger, compute_auc_roc

def calculate_auc_ci(y_true, y_score, n_bootstraps=1000, ci=95):
    from sklearn.metrics import roc_auc_score
    auc_value = roc_auc_score(y_true, y_score, multi_class='ovr', average='macro')
    auc_scores = []
    n_samples = len(y_true)
    rng = np.random.RandomState(42)
    for _ in range(n_bootstraps):
        indices = resample(np.arange(n_samples), n_samples=n_samples, random_state=rng)
        if len(np.unique(y_true[indices])) < 2:
            continue
        auc_boot = roc_auc_score(y_true[indices], y_score[indices], multi_class='ovr', average='macro')
        auc_scores.append(auc_boot)
    alpha = (100 - ci) / 2
    ci_lower = np.percentile(auc_scores, alpha)
    ci_upper = np.percentile(auc_scores, 100 - alpha)
    return (auc_value, ci_lower, ci_upper)

def calculate_roc_ci_band(y_true, y_score, n_bootstraps=1000, ci=95):
    from sklearn.metrics import roc_curve
    n_samples = len(y_true)
    mean_fpr = np.linspace(0, 1, 1000)
    tprs = []
    rng = np.random.RandomState(42)
    for _ in range(n_bootstraps):
        indices = resample(np.arange(n_samples), n_samples=n_samples, random_state=rng)
        if len(np.unique(y_true[indices])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true[indices], y_score[indices])
        tpr_interp = np.interp(mean_fpr, fpr, tpr)
        tpr_interp[0] = 0.0
        tprs.append(tpr_interp)
    tprs = np.array(tprs)
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    alpha = (100 - ci) / 2
    tpr_lower = np.percentile(tprs, alpha, axis=0)
    tpr_upper = np.percentile(tprs, 100 - alpha, axis=0)
    return (mean_fpr, mean_tpr, tpr_lower, tpr_upper)

def calculate_pr_ci_band(y_true, y_score, n_bootstraps=1000, ci=95):
    n_samples = len(y_true)
    mean_recall = np.linspace(0, 1, 1000)
    precisions = []
    ap_scores = []
    rng = np.random.RandomState(42)
    for _ in range(n_bootstraps):
        indices = resample(np.arange(n_samples), n_samples=n_samples, random_state=rng)
        if len(np.unique(y_true[indices])) < 2:
            continue
        prec, rec, _ = precision_recall_curve(y_true[indices], y_score[indices])
        prec_interp = np.interp(mean_recall, rec[::-1], prec[::-1])
        precisions.append(prec_interp)
        ap_scores.append(average_precision_score(y_true[indices], y_score[indices]))
    precisions = np.array(precisions)
    mean_precision = np.mean(precisions, axis=0)
    alpha = (100 - ci) / 2
    prec_lower = np.percentile(precisions, alpha, axis=0)
    prec_upper = np.percentile(precisions, 100 - alpha, axis=0)
    mean_ap = np.mean(ap_scores)
    ap_lower = np.percentile(ap_scores, alpha)
    ap_upper = np.percentile(ap_scores, 100 - alpha)
    return (mean_recall, mean_precision, prec_lower, prec_upper, mean_ap, ap_lower, ap_upper)

def calculate_avg_roc_ci_band(y_true, y_probs, n_bootstraps=1000, ci=95):
    n_samples = len(y_true)
    n_classes = y_probs.shape[1]
    mean_fpr = np.linspace(0, 1, 1000)
    avg_tprs = []
    rng = np.random.RandomState(42)
    for _ in range(n_bootstraps):
        indices = resample(np.arange(n_samples), n_samples=n_samples, random_state=rng)
        class_tprs = []
        for cls in range(n_classes):
            y_true_binary = (y_true[indices] == cls).astype(int)
            if len(np.unique(y_true_binary)) < 2:
                continue
            fpr, tpr, _ = roc_curve(y_true_binary, y_probs[indices, cls])
            tpr_interp = np.interp(mean_fpr, fpr, tpr)
            tpr_interp[0] = 0.0
            class_tprs.append(tpr_interp)
        if len(class_tprs) == n_classes:
            avg_tpr = np.mean(class_tprs, axis=0)
            avg_tprs.append(avg_tpr)
    avg_tprs = np.array(avg_tprs)
    alpha = (100 - ci) / 2
    tpr_mean = np.mean(avg_tprs, axis=0)
    tpr_mean[-1] = 1.0
    tpr_lower = np.percentile(avg_tprs, alpha, axis=0)
    tpr_upper = np.percentile(avg_tprs, 100 - alpha, axis=0)
    return (mean_fpr, tpr_mean, tpr_lower, tpr_upper)

def calculate_avg_pr_ci_band(y_true, y_probs, n_bootstraps=1000, ci=95):
    n_samples = len(y_true)
    n_classes = y_probs.shape[1]
    mean_recall = np.linspace(0, 1, 1000)
    avg_precisions = []
    avg_aps = []
    rng = np.random.RandomState(42)
    for _ in range(n_bootstraps):
        indices = resample(np.arange(n_samples), n_samples=n_samples, random_state=rng)
        class_precisions = []
        class_aps = []
        for cls in range(n_classes):
            y_true_binary = (y_true[indices] == cls).astype(int)
            if len(np.unique(y_true_binary)) < 2:
                continue
            prec, rec, _ = precision_recall_curve(y_true_binary, y_probs[indices, cls])
            prec_interp = np.interp(mean_recall, rec[::-1], prec[::-1])
            class_precisions.append(prec_interp)
            ap = average_precision_score(y_true_binary, y_probs[indices, cls])
            class_aps.append(ap)
        if len(class_precisions) == n_classes:
            avg_prec = np.mean(class_precisions, axis=0)
            avg_precisions.append(avg_prec)
            avg_aps.append(np.mean(class_aps))
    avg_precisions = np.array(avg_precisions)
    alpha = (100 - ci) / 2
    prec_mean = np.mean(avg_precisions, axis=0)
    prec_lower = np.percentile(avg_precisions, alpha, axis=0)
    prec_upper = np.percentile(avg_precisions, 100 - alpha, axis=0)
    mean_ap = np.mean(avg_aps)
    ap_lower = np.percentile(avg_aps, alpha)
    ap_upper = np.percentile(avg_aps, 100 - alpha)
    return (mean_recall, prec_mean, prec_lower, prec_upper, mean_ap, ap_lower, ap_upper)

def calculate_brier_ci(y_true, y_score, n_bootstraps=1000, ci=95):
    n_samples = len(y_true)
    brier_scores = []
    rng = np.random.RandomState(42)
    for _ in range(n_bootstraps):
        indices = resample(np.arange(n_samples), n_samples=n_samples, random_state=rng)
        if len(np.unique(y_true[indices])) < 2:
            continue
        score = brier_score_loss(y_true[indices], y_score[indices])
        brier_scores.append(score)
    alpha = (100 - ci) / 2
    ci_lower = np.percentile(brier_scores, alpha)
    ci_upper = np.percentile(brier_scores, 100 - alpha)
    return (ci_lower, ci_upper)

def calculate_calibration_ci_band(y_true, y_score, n_bins=5, n_bootstraps=1000, ci=95):
    n_samples = len(y_true)
    rng = np.random.RandomState(42)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    boot_prob_trues = []
    for _ in range(n_bootstraps):
        indices = resample(np.arange(n_samples), random_state=rng)
        y_t = y_true[indices]
        y_s = y_score[indices]
        binids = np.digitize(y_s, bins) - 1
        binids[binids == n_bins] = n_bins - 1
        prob_true = np.zeros(n_bins)
        for i in range(n_bins):
            mask = binids == i
            if np.sum(mask) > 0:
                prob_true[i] = np.mean(y_t[mask])
            else:
                prob_true[i] = np.nan
        boot_prob_trues.append(prob_true)
    boot_prob_trues = np.array(boot_prob_trues)
    alpha = (100 - ci) / 2
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        ci_lower = np.nanpercentile(boot_prob_trues, alpha, axis=0)
        ci_upper = np.nanpercentile(boot_prob_trues, 100 - alpha, axis=0)
    return (ci_lower, ci_upper)

def calculate_avg_calibration_ci_band(y_true, y_probs, n_bins=5, n_bootstraps=1000, ci=95):
    n_samples = len(y_true)
    n_classes = y_probs.shape[1]
    rng = np.random.RandomState(42)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    boot_avg_prob_trues = []
    for _ in range(n_bootstraps):
        indices = resample(np.arange(n_samples), random_state=rng)
        class_prob_trues = []
        for cls in range(n_classes):
            y_t = (y_true[indices] == cls).astype(int)
            y_s = y_probs[indices, cls]
            binids = np.digitize(y_s, bins) - 1
            binids[binids == n_bins] = n_bins - 1
            prob_true = np.zeros(n_bins)
            for i in range(n_bins):
                mask = binids == i
                if np.sum(mask) > 0:
                    prob_true[i] = np.mean(y_t[mask])
                else:
                    prob_true[i] = np.nan
            class_prob_trues.append(prob_true)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            avg_prob_true = np.nanmean(class_prob_trues, axis=0)
        boot_avg_prob_trues.append(avg_prob_true)
    boot_avg_prob_trues = np.array(boot_avg_prob_trues)
    alpha = (100 - ci) / 2
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        ci_lower = np.nanpercentile(boot_avg_prob_trues, alpha, axis=0)
        ci_upper = np.nanpercentile(boot_avg_prob_trues, 100 - alpha, axis=0)
    return (ci_lower, ci_upper)

class TesterHer2:

    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.device)
        self.logger = None

    def get_dataloader(self):
        _, her2_val_dataloader = build_dataloader(data_root=self.config.data_root, data_path=self.config.her2_test_dir, batch_size=self.config.batch_size, load_labels=True, shuffle=False, image_size=self.config.image_size)
        return her2_val_dataloader

    def _save_plot_data(self, labels, probs, all_paths):
        print('\nSaving plot raw data...')
        unique_labels = np.unique(labels)
        n_classes = len(unique_labels)
        class_label_map = ({0: 'HER2-negative', 1: 'HER2-positive'} if self.config.class_num_2 == 2
                           else {0: 'HER2-0', 1: 'HER2-low', 2: 'HER2-positive'})
        roc_data = {}
        for cls in sorted(unique_labels):
            y_true_binary = (labels == cls).astype(int)
            y_score = probs[:, cls]
            fpr, tpr, thresholds = roc_curve(y_true_binary, y_score)
            auc_val = roc_auc_score(y_true_binary, y_score)
            roc_data[f'Class_{cls}_FPR'] = fpr
            roc_data[f'Class_{cls}_TPR'] = tpr
            roc_data[f'Class_{cls}_Threshold'] = thresholds
            roc_data[f'Class_{cls}_AUC'] = [auc_val] * len(fpr)
        max_len = max((len(v) for v in roc_data.values()))
        for key in roc_data:
            if len(roc_data[key]) < max_len:
                roc_data[key] = np.pad(roc_data[key], (0, max_len - len(roc_data[key])), constant_values=np.nan)
        df_roc = pd.DataFrame(roc_data)
        pr_data = {}
        for cls in sorted(unique_labels):
            y_true_binary = (labels == cls).astype(int)
            y_score = probs[:, cls]
            prec, rec, thresholds = precision_recall_curve(y_true_binary, y_score)
            ap_val = average_precision_score(y_true_binary, y_score)
            pr_data[f'Class_{cls}_Recall'] = rec
            pr_data[f'Class_{cls}_Precision'] = prec
            pr_data[f'Class_{cls}_Threshold'] = np.pad(thresholds, (0, 1), constant_values=np.nan)
            pr_data[f'Class_{cls}_AP'] = [ap_val] * len(rec)
        max_len = max((len(v) for v in pr_data.values()))
        for key in pr_data:
            if len(pr_data[key]) < max_len:
                pr_data[key] = np.pad(pr_data[key], (0, max_len - len(pr_data[key])), constant_values=np.nan)
        df_pr = pd.DataFrame(pr_data)
        n_bins = 5
        calib_data = {}
        for cls in sorted(unique_labels):
            y_true_binary = (labels == cls).astype(int)
            y_score = probs[:, cls]
            fraction_of_positives, mean_predicted_value = calibration_curve(y_true_binary, y_score, n_bins=n_bins, strategy='uniform')
            brier = brier_score_loss(y_true_binary, y_score)
            calib_data[f'Class_{cls}_Mean_Predicted'] = np.pad(mean_predicted_value, (0, n_bins - len(mean_predicted_value)), constant_values=np.nan)
            calib_data[f'Class_{cls}_Fraction_Positive'] = np.pad(fraction_of_positives, (0, n_bins - len(fraction_of_positives)), constant_values=np.nan)
            calib_data[f'Class_{cls}_Brier_Score'] = [brier] * n_bins
        df_calib = pd.DataFrame(calib_data)
        all_preds = np.argmax(probs, axis=1)
        cm = confusion_matrix(labels, all_preds)
        cm_labels = [class_label_map.get(i, f'Class {i}') for i in sorted(unique_labels)]
        df_cm = pd.DataFrame(cm, index=cm_labels, columns=cm_labels)
        df_cm.index.name = 'True Label'
        df_cm.columns.name = 'Predicted Label'
        acc = accuracy_score(labels, all_preds)
        precision = precision_score(labels, all_preds, average='macro')
        recall = recall_score(labels, all_preds, average='macro')
        f1 = f1_score(labels, all_preds, average='macro')
        metrics_data = {'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'], 'Value': [acc, precision, recall, f1]}
        df_metrics = pd.DataFrame(metrics_data)
        excel_path = os.path.join(self.config.output_dir, 'plot_raw_data.xlsx')
        try:
            with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
                df_roc.to_excel(writer, sheet_name='ROC_Data', index=False)
                df_pr.to_excel(writer, sheet_name='PR_Data', index=False)
                df_calib.to_excel(writer, sheet_name='Calibration_Data', index=False)
                df_cm.to_excel(writer, sheet_name='Confusion_Matrix')
                df_metrics.to_excel(writer, sheet_name='Metrics', index=False)
            print(f'Plot raw data saved to {excel_path}')
        except Exception as e:
            csv_dir = os.path.join(self.config.output_dir, 'plot_raw_data_csv')
            os.makedirs(csv_dir, exist_ok=True)
            df_roc.to_csv(os.path.join(csv_dir, 'roc_data.csv'), index=False)
            df_pr.to_csv(os.path.join(csv_dir, 'pr_data.csv'), index=False)
            df_calib.to_csv(os.path.join(csv_dir, 'calibration_data.csv'), index=False)
            df_cm.to_csv(os.path.join(csv_dir, 'confusion_matrix.csv'))
            df_metrics.to_csv(os.path.join(csv_dir, 'metrics.csv'), index=False)
            print(f'⚠️ Excel save failed ({e}). CSV files saved to {csv_dir}')

    def test(self, G1=None, F3=None, g1_checkpoint_path=None, f3_checkpoint_path=None):
        os.makedirs(self.config.output_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = os.path.join(self.config.output_dir, f'test_log.txt')
        self.logger = Logger(log_file)
        original_stdout = sys.stdout
        sys.stdout = self.logger
        try:
            print(f"\n{'=' * 60}")
            print(f"Test started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f'Log file: {log_file}')
            print(f"{'=' * 60}\n")
            her2_val_dataloader = self.get_dataloader()
            if G1 is None or F3 is None:
                G1, G2, _, _, F3 = build_model(backbone_name_1=self.config.model_G1_name, backbone_name_2=self.config.model_G2_name, class_num_1=self.config.class_num_1, class_num_2=self.config.class_num_2, DEVICE=self.device, pretrain=False, img_size=self.config.image_size)
                del G2
                if g1_checkpoint_path is None:
                    g1_path = os.path.join(self.config.checkpoint_dir, 'G_her2_best.pth')
                else:
                    g1_path = g1_checkpoint_path
                if f3_checkpoint_path is None:
                    f3_path = os.path.join(self.config.checkpoint_dir, 'F3_best.pth')
                else:
                    f3_path = f3_checkpoint_path
                if not os.path.exists(g1_path):
                    raise FileNotFoundError(f'G1 checkpoint not found: {g1_path}')
                if not os.path.exists(f3_path):
                    raise FileNotFoundError(f'F3 checkpoint not found: {f3_path}')
                G1.load_state_dict(torch.load(g1_path, map_location=self.device))
                F3.load_state_dict(torch.load(f3_path, map_location=self.device))
                print(f'Loaded G1 from: {g1_path}')
                print(f'Loaded F3 from: {f3_path}')
            G1.eval()
            F3.eval()
            all_preds = []
            all_labels = []
            all_probs = []
            all_features = []
            all_paths = []
            print('\nStarting Her2 validation...')
            with torch.no_grad():
                for batch in tqdm(her2_val_dataloader, desc='Validating', file=sys.stdout):
                    images = batch['img_1'].to(self.device)
                    labels = batch['target'].to(self.device)
                    batch_paths = batch.get('path', None)
                    if batch_paths is None:
                        raise KeyError('Missing path field in batch; check dataloader2D.py output.')
                    all_paths.extend(list(batch_paths))
                    features = G1(images)
                    logits = F3(features)
                    probs = F.softmax(logits, dim=1)
                    _, preds = torch.max(logits, 1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                    all_probs.extend(probs.cpu().numpy())
                    all_features.extend(features.cpu().numpy())
            all_preds = np.array(all_preds)
            all_labels = np.array(all_labels)
            all_probs = np.array(all_probs)
            all_features = np.array(all_features)
            filenames = [os.path.basename(p) for p in all_paths]
            n_classes = all_probs.shape[1]
            prob_cols = [f'prob_class_{i}' for i in range(n_classes)]
            df_probs = pd.DataFrame(all_probs, columns=prob_cols)
            df_out = pd.concat([pd.DataFrame({'filename': filenames, 'label': all_labels.astype(int)}), df_probs], axis=1)
            prob_save_xlsx = os.path.join(self.config.output_dir, f'per_file_probabilities.xlsx')
            prob_save_csv = os.path.join(self.config.output_dir, f'per_file_probabilities.csv')
            try:
                df_out.to_excel(prob_save_xlsx, index=False)
                print(f'Per-file probabilities saved to {prob_save_xlsx}')
            except Exception as e:
                df_out.to_csv(prob_save_csv, index=False, encoding='utf-8-sig')
                print(f'⚠️ Failed to save xlsx ({e}). Saved CSV instead: {prob_save_csv}')
            acc = accuracy_score(all_labels, all_preds)
            precision = precision_score(all_labels, all_preds, average='macro')
            recall = recall_score(all_labels, all_preds, average='macro')
            f1 = f1_score(all_labels, all_preds, average='macro')
            cm = confusion_matrix(all_labels, all_preds)
            auc_scores, roc_data = compute_auc_roc(all_labels, all_probs)
            print('\n' + '=' * 50)
            print(f'HER2 {n_classes}-Class Classification Results')
            print('=' * 50)
            print(f'Accuracy:  {acc:.4f}')
            print(f'Precision: {precision:.4f}')
            print(f'Recall:    {recall:.4f}')
            print(f'F1-Score:  {f1:.4f}')
            print('\nAUC Scores:')
            for class_idx, auc_val in auc_scores.items():
                if class_idx == 'macro':
                    print(f'  Macro AUC:   {auc_val:.4f}')
                elif class_idx == 'micro':
                    print(f'  Micro AUC:   {auc_val:.4f}')
                else:
                    print(f'  Class {class_idx} AUC: {auc_val:.4f}')
            print('\nConfusion Matrix:')
            print(cm)
            print('=' * 50)
            results = {'accuracy': acc, 'precision': precision, 'recall': recall, 'f1_score': f1, 'auc_scores': auc_scores, 'confusion_matrix': cm.tolist(), 'predictions': all_preds.tolist(), 'labels': all_labels.tolist(), 'probabilities': all_probs.tolist(), 'features': all_features.tolist(), 'paths': all_paths}
            unique_labels = np.unique(all_labels)
            class_names = [f'Class {i}' for i in unique_labels]
            self._plot_confusion_matrix(cm, class_names)
            self._save_plot_data(all_labels, all_probs, all_paths)
            separate_plots = True
            plot_ci_band = True
            plot_ci_values = True
            self._plot_roc_curve(all_labels, all_probs, auc_scores, plot_ci_band=plot_ci_band, plot_auc_ci=plot_ci_values, separate_plots=separate_plots)
            self._plot_pr_curve(all_labels, all_probs, plot_ci_band=plot_ci_band, plot_ap_ci=plot_ci_values, separate_plots=separate_plots)
            self._plot_calibration_curve(all_labels, all_probs, plot_ci_band=False, plot_brier_ci=False, separate_plots=separate_plots)
            self._plot_tsne(all_features, all_labels, all_preds)
            print(f"\n{'=' * 60}")
            print(f"Test completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"{'=' * 60}\n")
            return results
        finally:
            sys.stdout = original_stdout
            if self.logger:
                self.logger.close()
                print(f'Test log saved to {log_file}')

    def _plot_roc_curve(self, labels, probs, auc_scores, plot_ci_band=False, plot_auc_ci=False, separate_plots=False):
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.rcParams['font.size'] = 12
        class_indices = sorted([k for k in auc_scores.keys() if isinstance(k, int)])
        n_classes = len(class_indices)
        colors = ['#0F09C6', '#FF0000', '#FFAF02', '#308D14D0']
        class_label_map = ({0: 'HER2-negative', 1: 'HER2-positive'} if self.config.class_num_2 == 2
                           else {0: 'HER2-0', 1: 'HER2-low', 2: 'HER2-positive'})
        if n_classes == 3 and separate_plots:
            for idx, cls in enumerate(class_indices):
                plt.figure(figsize=(9, 7))
                handles = []
                labels_list = []
                y_true_binary = (labels == cls).astype(int)
                y_score = probs[:, cls]
                if plot_auc_ci:
                    auc_val, ci_lower, ci_upper = calculate_auc_ci(y_true_binary, y_score, n_bootstraps=1000)
                else:
                    auc_val = auc_scores[cls]
                fpr, tpr, _ = roc_curve(y_true_binary, y_score)
                if plot_ci_band:
                    print(f'Calculating ROC CI band for {class_label_map[cls]}...')
                    mean_fpr, mean_tpr, tpr_lower, tpr_upper = calculate_roc_ci_band(y_true_binary, y_score, n_bootstraps=1000)
                    plt.fill_between(mean_fpr, tpr_lower, tpr_upper, color=colors[idx % len(colors)], alpha=0.2, zorder=1)
                    line, = plt.plot(fpr, tpr, color=colors[idx % len(colors)], linewidth=2.5, alpha=0.9, zorder=3)
                else:
                    line, = plt.plot(fpr, tpr, color=colors[idx % len(colors)], linewidth=2.5, alpha=0.9, zorder=3)
                handles.append(line)
                if plot_auc_ci:
                    labels_list.append(f'{class_label_map[cls]} (AUC = {auc_val:.4f}, 95% CI [{ci_lower:.4f}-{ci_upper:.4f}])')
                else:
                    labels_list.append(f'{class_label_map[cls]} (AUC = {auc_val:.4f})')
                line_random, = plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5, alpha=0.6, zorder=2)
                handles.append(line_random)
                labels_list.append('Random')
                plt.xlim([-0.02, 1.02])
                plt.ylim([-0.02, 1.02])
                plt.xlabel('False Positive Rate', fontsize=14, fontfamily='Times New Roman')
                plt.ylabel('True Positive Rate', fontsize=14, fontfamily='Times New Roman')
                plt.title(f'ROC Curve - {class_label_map[cls]}', fontsize=15, pad=15, fontfamily='Times New Roman')
                plt.legend(handles, labels_list, loc='lower right', fontsize=12, framealpha=0.95, edgecolor='gray', shadow=True, prop={'family': 'Times New Roman'})
                plt.tick_params(labelsize=12)
                plt.tight_layout()
                save_path = os.path.join(self.config.output_dir, f'her2_roc_curve_class{cls}.png')
                plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
                print(f'ROC curve (Class {cls}) saved to {save_path}')
                plt.close()
            plt.figure(figsize=(9, 7))
            handles = []
            labels_list = []
            if 'macro' in auc_scores:
                print('Calculating Average ROC CI band...')
                macro_auc = auc_scores['macro']
                all_fpr = np.linspace(0, 1, 1000)
                original_mean_tpr = np.zeros_like(all_fpr)
                for cls in class_indices:
                    y_true_binary = (labels == cls).astype(int)
                    y_score = probs[:, cls]
                    fpr, tpr, _ = roc_curve(y_true_binary, y_score)
                    original_mean_tpr += np.interp(all_fpr, fpr, tpr)
                original_mean_tpr /= n_classes
                original_mean_tpr[0] = 0.0
                original_mean_tpr[-1] = 1.0
                macro_auc_scores = []
                rng = np.random.RandomState(42)
                for _ in range(1000):
                    indices = resample(np.arange(len(labels)), n_samples=len(labels), random_state=rng)
                    if len(np.unique(labels[indices])) < n_classes:
                        continue
                    try:
                        score = roc_auc_score(labels[indices], probs[indices], multi_class='ovr', average='macro')
                        macro_auc_scores.append(score)
                    except:
                        pass
                auc_ci_lower = np.percentile(macro_auc_scores, 2.5)
                auc_ci_upper = np.percentile(macro_auc_scores, 97.5)
                mean_fpr, _, tpr_lower, tpr_upper = calculate_avg_roc_ci_band(labels, probs, n_bootstraps=1000, ci=95)
                if plot_ci_band:
                    plt.fill_between(mean_fpr, tpr_lower, tpr_upper, color='#0F09C6', alpha=0.2, label='_nolegend_', zorder=1)
                line_avg, = plt.plot(all_fpr, original_mean_tpr, color='#0F09C6', linewidth=2.5, linestyle='-', alpha=0.8, zorder=4)
                handles.append(line_avg)
                if plot_auc_ci:
                    labels_list.append(f'Average (AUC = {macro_auc:.4f}, 95% CI [{auc_ci_lower:.4f}-{auc_ci_upper:.4f}])')
                else:
                    labels_list.append(f'Average (AUC = {macro_auc:.4f})')
            line_random, = plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5, alpha=0.6, zorder=2)
            handles.append(line_random)
            labels_list.append('Random')
            plt.xlim([-0.02, 1.02])
            plt.ylim([-0.02, 1.02])
            plt.xlabel('False Positive Rate', fontsize=14, fontfamily='Times New Roman')
            plt.ylabel('True Positive Rate', fontsize=14, fontfamily='Times New Roman')
            plt.title('ROC Curve - Average', fontsize=15, pad=15, fontfamily='Times New Roman')
            plt.legend(handles, labels_list, loc='lower right', fontsize=12, framealpha=0.95, edgecolor='gray', shadow=True, prop={'family': 'Times New Roman'})
            plt.tick_params(labelsize=12)
            plt.tight_layout()
            save_path = os.path.join(self.config.output_dir, 'her2_roc_curve_average.png')
            plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
            print(f'ROC curve (Average) saved to {save_path}')
            plt.close()
        else:
            plt.figure(figsize=(9, 7))
            handles = []
            labels_list = []
            if n_classes == 2:
                cls = 0
                y_true_binary = (labels == cls).astype(int)
                y_score = probs[:, cls]
                if plot_auc_ci:
                    auc_val, ci_lower, ci_upper = calculate_auc_ci(y_true_binary, y_score, n_bootstraps=1000)
                else:
                    auc_val = auc_scores[cls]
                fpr, tpr, _ = roc_curve(y_true_binary, y_score)
                if plot_ci_band:
                    print(f'Calculating ROC CI band for Ours...')
                    mean_fpr, mean_tpr, tpr_lower, tpr_upper = calculate_roc_ci_band(y_true_binary, y_score, n_bootstraps=1000)
                    plt.fill_between(mean_fpr, tpr_lower, tpr_upper, color=colors[0], alpha=0.2, zorder=1)
                    line, = plt.plot(fpr, tpr, color=colors[0], linewidth=2.5, alpha=0.9, zorder=3)
                else:
                    line, = plt.plot(fpr, tpr, color=colors[0], linewidth=2.5, alpha=0.9, zorder=3)
                handles.append(line)
                if plot_auc_ci:
                    labels_list.append(f'Ours (AUC = {auc_val:.4f}, 95% CI [{ci_lower:.4f}-{ci_upper:.4f}])')
                else:
                    labels_list.append(f'Ours (AUC = {auc_val:.4f})')
            elif n_classes == 3:
                for idx, cls in enumerate(class_indices):
                    y_true_binary = (labels == cls).astype(int)
                    y_score = probs[:, cls]
                    if plot_auc_ci:
                        auc_val, ci_lower, ci_upper = calculate_auc_ci(y_true_binary, y_score, n_bootstraps=1000)
                    else:
                        auc_val = auc_scores[cls]
                    fpr, tpr, _ = roc_curve(y_true_binary, y_score)
                    if plot_ci_band:
                        print(f'Calculating ROC CI band for {class_label_map[cls]}...')
                        mean_fpr, mean_tpr, tpr_lower, tpr_upper = calculate_roc_ci_band(y_true_binary, y_score, n_bootstraps=1000)
                        plt.fill_between(mean_fpr, tpr_lower, tpr_upper, color=colors[idx % len(colors)], alpha=0.2, zorder=1)
                        line, = plt.plot(fpr, tpr, color=colors[idx % len(colors)], linewidth=2.5, alpha=0.9, zorder=3)
                    else:
                        line, = plt.plot(fpr, tpr, color=colors[idx % len(colors)], linewidth=2.5, alpha=0.9, zorder=3)
                    handles.append(line)
                    if plot_auc_ci:
                        labels_list.append(f'{class_label_map[cls]} (AUC = {auc_val:.4f}, 95% CI [{ci_lower:.4f}-{ci_upper:.4f}])')
                    else:
                        labels_list.append(f'{class_label_map[cls]} (AUC = {auc_val:.4f})')
                if 'macro' in auc_scores:
                    print('Calculating Average ROC CI band...')
                    macro_auc = auc_scores['macro']
                    all_fpr = np.linspace(0, 1, 1000)
                    original_mean_tpr = np.zeros_like(all_fpr)
                    for cls in class_indices:
                        y_true_binary = (labels == cls).astype(int)
                        y_score = probs[:, cls]
                        fpr, tpr, _ = roc_curve(y_true_binary, y_score)
                        original_mean_tpr += np.interp(all_fpr, fpr, tpr)
                    original_mean_tpr /= n_classes
                    original_mean_tpr[0] = 0.0
                    original_mean_tpr[-1] = 1.0
                    macro_auc_scores = []
                    rng = np.random.RandomState(42)
                    for _ in range(1000):
                        indices = resample(np.arange(len(labels)), n_samples=len(labels), random_state=rng)
                        if len(np.unique(labels[indices])) < n_classes:
                            continue
                        try:
                            score = roc_auc_score(labels[indices], probs[indices], multi_class='ovr', average='macro')
                            macro_auc_scores.append(score)
                        except:
                            pass
                    auc_ci_lower = np.percentile(macro_auc_scores, 2.5)
                    auc_ci_upper = np.percentile(macro_auc_scores, 97.5)
                    mean_fpr, _, tpr_lower, tpr_upper = calculate_avg_roc_ci_band(labels, probs, n_bootstraps=1000, ci=95)
                    if plot_ci_band:
                        plt.fill_between(mean_fpr, tpr_lower, tpr_upper, color='#808080', alpha=0.2, label='_nolegend_', zorder=1)
                    line_avg, = plt.plot(all_fpr, original_mean_tpr, color='#000000', linewidth=2.5, linestyle='-', alpha=0.8, zorder=4)
                    handles.append(line_avg)
                    if plot_auc_ci:
                        labels_list.append(f'Average (AUC = {macro_auc:.4f}, 95% CI [{auc_ci_lower:.4f}-{auc_ci_upper:.4f}])')
                    else:
                        labels_list.append(f'Average (AUC = {macro_auc:.4f})')
            line_random, = plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5, alpha=0.6, zorder=2)
            handles.append(line_random)
            labels_list.append('Random')
            plt.xlim([-0.02, 1.02])
            plt.ylim([-0.02, 1.02])
            plt.xlabel('False Positive Rate', fontsize=14, fontfamily='Times New Roman')
            plt.ylabel('True Positive Rate', fontsize=14, fontfamily='Times New Roman')
            plt.title('ROC Curve', fontsize=15, pad=15, fontfamily='Times New Roman')
            plt.legend(handles, labels_list, loc='lower right', fontsize=12, framealpha=0.95, edgecolor='gray', shadow=True, prop={'family': 'Times New Roman'})
            plt.tick_params(labelsize=12)
            plt.tight_layout()
            save_path = os.path.join(self.config.output_dir, 'her2_roc_curve.png')
            plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
            print(f'ROC curve saved to {save_path}')
            plt.close()

    def _plot_pr_curve(self, labels, probs, plot_ci_band=True, plot_ap_ci=True, separate_plots=False):
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.rcParams['font.size'] = 12
        unique_labels = np.unique(labels)
        n_classes = len(unique_labels)
        colors = ['#0F09C6', '#FF0000', '#FFAF02', '#308D14D0']
        class_label_map = ({0: 'HER2-negative', 1: 'HER2-positive'} if self.config.class_num_2 == 2
                           else {0: 'HER2-0', 1: 'HER2-low', 2: 'HER2-positive'})
        if n_classes == 3 and separate_plots:
            all_ap_vals = []
            for idx, cls in enumerate(sorted(unique_labels)):
                plt.figure(figsize=(9, 7))
                handles = []
                labels_list = []
                y_true_binary = (labels == cls).astype(int)
                y_score = probs[:, cls]
                prec, rec, _ = precision_recall_curve(y_true_binary, y_score)
                ap_val = average_precision_score(y_true_binary, y_score)
                all_ap_vals.append(ap_val)
                ap_lower, ap_upper = (None, None)
                if plot_ap_ci:
                    print(f'Calculating AP CI for {class_label_map[cls]}...')
                    _, _, _, _, _, ap_lower, ap_upper = calculate_pr_ci_band(y_true_binary, y_score, n_bootstraps=1000)
                if plot_ci_band:
                    print(f'Calculating PR CI band for {class_label_map[cls]}...')
                    mean_recall, mean_prec, prec_lower, prec_upper, _, _, _ = calculate_pr_ci_band(y_true_binary, y_score, n_bootstraps=1000)
                    plt.fill_between(mean_recall, prec_lower, prec_upper, color=colors[idx % len(colors)], alpha=0.2, zorder=1)
                    line, = plt.plot(rec[::-1], prec[::-1], color=colors[idx % len(colors)], linewidth=2.5, alpha=0.9, zorder=3)
                else:
                    line, = plt.plot(rec[::-1], prec[::-1], color=colors[idx % len(colors)], linewidth=2.5, alpha=0.9, zorder=3)
                handles.append(line)
                if plot_ap_ci and ap_lower is not None:
                    labels_list.append(f'{class_label_map[cls]} (AP = {ap_val:.4f}, 95% CI [{ap_lower:.4f}-{ap_upper:.4f}])')
                else:
                    labels_list.append(f'{class_label_map[cls]} (AP = {ap_val:.4f})')
                positive_ratio = np.mean([np.sum(labels == cls) / len(labels) for cls in unique_labels])
                line_random, = plt.plot([0, 1], [positive_ratio, positive_ratio], 'k--', linewidth=1.5, alpha=0.6, zorder=2)
                handles.append(line_random)
                labels_list.append(f'Random (AP = {positive_ratio:.4f})')
                plt.xlim([-0.02, 1.02])
                plt.ylim([-0.02, 1.02])
                plt.xlabel('Recall', fontsize=14, fontfamily='Times New Roman')
                plt.ylabel('Precision', fontsize=14, fontfamily='Times New Roman')
                plt.title(f'Precision-Recall Curve - {class_label_map[cls]}', fontsize=15, pad=15, fontfamily='Times New Roman')
                plt.legend(handles, labels_list, loc='lower right', fontsize=12, framealpha=0.95, edgecolor='gray', shadow=True, prop={'family': 'Times New Roman'})
                plt.tick_params(labelsize=12)
                plt.tight_layout()
                save_path = os.path.join(self.config.output_dir, f'her2_pr_curve_class{cls}.png')
                plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
                print(f'PR curve (Class {cls}) saved to {save_path}')
                plt.close()
            plt.figure(figsize=(9, 7))
            handles = []
            labels_list = []
            all_recall = np.linspace(0, 1, 1000)
            original_mean_prec = np.zeros_like(all_recall)
            for cls in sorted(unique_labels):
                y_true_binary = (labels == cls).astype(int)
                y_score = probs[:, cls]
                prec, rec, _ = precision_recall_curve(y_true_binary, y_score)
                original_mean_prec += np.interp(all_recall, rec[::-1], prec[::-1])
            original_mean_prec /= n_classes
            print('Calculating Average PR CI band...')
            mean_recall, _, prec_lower, prec_upper, _, ap_lower, ap_upper = calculate_avg_pr_ci_band(labels, probs, n_bootstraps=1000, ci=95)
            macro_ap = np.mean(all_ap_vals)
            if plot_ci_band:
                plt.fill_between(mean_recall, prec_lower, prec_upper, color='#0F09C6', alpha=0.2, label='_nolegend_', zorder=1)
            line_avg, = plt.plot(all_recall, original_mean_prec, color='#0F09C6', linewidth=2.5, linestyle='-', alpha=0.8, zorder=4)
            handles.append(line_avg)
            if plot_ap_ci:
                labels_list.append(f'Average (AP = {macro_ap:.4f}, 95% CI [{ap_lower:.4f}-{ap_upper:.4f}])')
            else:
                labels_list.append(f'Average (AP = {macro_ap:.4f})')
            positive_ratio = np.mean([np.sum(labels == cls) / len(labels) for cls in unique_labels])
            line_random, = plt.plot([0, 1], [positive_ratio, positive_ratio], 'k--', linewidth=1.5, alpha=0.6, zorder=2)
            handles.append(line_random)
            labels_list.append(f'Random (AP = {positive_ratio:.4f})')
            plt.xlim([-0.02, 1.02])
            plt.ylim([-0.02, 1.02])
            plt.xlabel('Recall', fontsize=14, fontfamily='Times New Roman')
            plt.ylabel('Precision', fontsize=14, fontfamily='Times New Roman')
            plt.title('Precision-Recall Curve - Average', fontsize=15, pad=15, fontfamily='Times New Roman')
            plt.legend(handles, labels_list, loc='lower right', fontsize=12, framealpha=0.95, edgecolor='gray', shadow=True, prop={'family': 'Times New Roman'})
            plt.tick_params(labelsize=12)
            plt.tight_layout()
            save_path = os.path.join(self.config.output_dir, 'her2_pr_curve_average.png')
            plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
            print(f'PR curve (Average) saved to {save_path}')
            plt.close()
        else:
            plt.figure(figsize=(9, 7))
            handles = []
            labels_list = []
            if n_classes == 2:
                cls = 1
                y_true_binary = (labels == cls).astype(int)
                y_score = probs[:, cls]
                prec, rec, _ = precision_recall_curve(y_true_binary, y_score)
                ap_val = average_precision_score(y_true_binary, y_score)
                ap_lower, ap_upper = (None, None)
                if plot_ap_ci:
                    print('Calculating AP CI for Ours...')
                    _, _, _, _, _, ap_lower, ap_upper = calculate_pr_ci_band(y_true_binary, y_score, n_bootstraps=1000)
                if plot_ci_band:
                    print('Calculating PR CI band for Ours...')
                    mean_recall, mean_prec, prec_lower, prec_upper, _, _, _ = calculate_pr_ci_band(y_true_binary, y_score, n_bootstraps=1000)
                    plt.fill_between(mean_recall, prec_lower, prec_upper, color=colors[0], alpha=0.2, zorder=1)
                    line, = plt.plot(rec[::-1], prec[::-1], color=colors[0], linewidth=2.5, alpha=0.9, zorder=3)
                else:
                    line, = plt.plot(rec[::-1], prec[::-1], color=colors[0], linewidth=2.5, alpha=0.9, zorder=3)
                handles.append(line)
                if plot_ap_ci and ap_lower is not None:
                    labels_list.append(f'Ours (AP = {ap_val:.4f}, 95% CI [{ap_lower:.4f}-{ap_upper:.4f}])')
                else:
                    labels_list.append(f'Ours (AP = {ap_val:.4f})')
            elif n_classes == 3:
                all_ap_vals = []
                for idx, cls in enumerate(sorted(unique_labels)):
                    y_true_binary = (labels == cls).astype(int)
                    y_score = probs[:, cls]
                    prec, rec, _ = precision_recall_curve(y_true_binary, y_score)
                    ap_val = average_precision_score(y_true_binary, y_score)
                    all_ap_vals.append(ap_val)
                    ap_lower, ap_upper = (None, None)
                    if plot_ap_ci:
                        print(f'Calculating AP CI for {class_label_map[cls]}...')
                        _, _, _, _, _, ap_lower, ap_upper = calculate_pr_ci_band(y_true_binary, y_score, n_bootstraps=1000)
                    if plot_ci_band:
                        print(f'Calculating PR CI band for {class_label_map[cls]}...')
                        mean_recall, mean_prec, prec_lower, prec_upper, _, _, _ = calculate_pr_ci_band(y_true_binary, y_score, n_bootstraps=1000)
                        plt.fill_between(mean_recall, prec_lower, prec_upper, color=colors[idx % len(colors)], alpha=0.2, zorder=1)
                        line, = plt.plot(rec[::-1], prec[::-1], color=colors[idx % len(colors)], linewidth=2.5, alpha=0.9, zorder=3)
                    else:
                        line, = plt.plot(rec[::-1], prec[::-1], color=colors[idx % len(colors)], linewidth=2.5, alpha=0.9, zorder=3)
                    handles.append(line)
                    if plot_ap_ci and ap_lower is not None:
                        labels_list.append(f'{class_label_map[cls]} (AP = {ap_val:.4f}, 95% CI [{ap_lower:.4f}-{ap_upper:.4f}])')
                    else:
                        labels_list.append(f'{class_label_map[cls]} (AP = {ap_val:.4f})')
                all_recall = np.linspace(0, 1, 1000)
                original_mean_prec = np.zeros_like(all_recall)
                for cls in sorted(unique_labels):
                    y_true_binary = (labels == cls).astype(int)
                    y_score = probs[:, cls]
                    prec, rec, _ = precision_recall_curve(y_true_binary, y_score)
                    original_mean_prec += np.interp(all_recall, rec[::-1], prec[::-1])
                original_mean_prec /= n_classes
                print('Calculating Average PR CI band...')
                mean_recall, _, prec_lower, prec_upper, _, ap_lower, ap_upper = calculate_avg_pr_ci_band(labels, probs, n_bootstraps=1000, ci=95)
                macro_ap = np.mean(all_ap_vals)
                if plot_ci_band:
                    plt.fill_between(mean_recall, prec_lower, prec_upper, color='#808080', alpha=0.2, label='_nolegend_', zorder=1)
                line_avg, = plt.plot(all_recall, original_mean_prec, color='#000000', linewidth=2.5, linestyle='-', alpha=0.8, zorder=4)
                handles.append(line_avg)
                if plot_ap_ci:
                    labels_list.append(f'Average (AP = {macro_ap:.4f}, 95% CI [{ap_lower:.4f}-{ap_upper:.4f}])')
                else:
                    labels_list.append(f'Average (AP = {macro_ap:.4f})')
            if n_classes == 2:
                positive_ratio = np.sum(labels == 1) / len(labels)
            else:
                positive_ratio = np.mean([np.sum(labels == cls) / len(labels) for cls in unique_labels])
            line_random, = plt.plot([0, 1], [positive_ratio, positive_ratio], 'k--', linewidth=1.5, alpha=0.6, zorder=2)
            handles.append(line_random)
            labels_list.append(f'Random (AP = {positive_ratio:.4f})')
            plt.xlim([-0.02, 1.02])
            plt.ylim([-0.02, 1.02])
            plt.xlabel('Recall', fontsize=14, fontfamily='Times New Roman')
            plt.ylabel('Precision', fontsize=14, fontfamily='Times New Roman')
            plt.title('Precision-Recall Curve', fontsize=15, pad=15, fontfamily='Times New Roman')
            plt.legend(handles, labels_list, loc='lower right', fontsize=12, framealpha=0.95, edgecolor='gray', shadow=True, prop={'family': 'Times New Roman'})
            plt.tick_params(labelsize=12)
            plt.tight_layout()
            save_path = os.path.join(self.config.output_dir, 'her2_pr_curve.png')
            plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
            print(f'PR curve saved to {save_path}')
            plt.close()

    def _plot_calibration_curve(self, labels, probs, n_bins=5, plot_ci_band=True, plot_brier_ci=True, separate_plots=False):
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.rcParams['font.size'] = 12
        unique_labels = np.unique(labels)
        n_classes = len(unique_labels)
        colors = ['#0F09C6', '#FF0000', '#FFAF02', '#308D14D0']
        class_label_map = ({0: 'HER2-negative', 1: 'HER2-positive'} if self.config.class_num_2 == 2
                           else {0: 'HER2-0', 1: 'HER2-low', 2: 'HER2-positive'})
        bin_centers = np.linspace(1 / (2 * n_bins), 1 - 1 / (2 * n_bins), n_bins)
        print('\nBrier Scores:')
        if n_classes == 3 and separate_plots:
            all_brier_scores = []
            for idx, cls in enumerate(sorted(unique_labels)):
                plt.figure(figsize=(9, 7))
                handles = []
                labels_list = []
                y_true_binary = (labels == cls).astype(int)
                y_score = probs[:, cls]
                brier_score = brier_score_loss(y_true_binary, y_score)
                all_brier_scores.append(brier_score)
                if plot_brier_ci:
                    b_lower, b_upper = calculate_brier_ci(y_true_binary, y_score)
                    print(f'  Class {cls} ({class_label_map[cls]}) Brier Score: {brier_score:.4f} (95% CI [{b_lower:.4f}-{b_upper:.4f}])')
                else:
                    print(f'  Class {cls} ({class_label_map[cls]}) Brier Score: {brier_score:.4f}')
                fraction_of_positives, mean_predicted_value = calibration_curve(y_true_binary, y_score, n_bins=n_bins, strategy='uniform')
                if plot_ci_band:
                    print(f'Calculating Calibration CI band for {class_label_map[cls]}...')
                    ci_lower, ci_upper = calculate_calibration_ci_band(y_true_binary, y_score, n_bins=n_bins)
                    plt.fill_between(bin_centers, ci_lower, ci_upper, color=colors[idx % len(colors)], alpha=0.2, zorder=1)
                line, = plt.plot(mean_predicted_value, fraction_of_positives, marker='o', linewidth=2.5, alpha=0.9, color=colors[idx % len(colors)], markersize=8, zorder=3)
                handles.append(line)
                if plot_brier_ci:
                    labels_list.append(f'{class_label_map[cls]} (Brier = {brier_score:.4f}, 95% CI [{b_lower:.4f}-{b_upper:.4f}])')
                else:
                    labels_list.append(f'{class_label_map[cls]} (Brier = {brier_score:.4f})')
                line_perfect, = plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5, alpha=0.6, zorder=2)
                handles.append(line_perfect)
                labels_list.append('Perfect Calibration')
                plt.xlim([-0.02, 1.02])
                plt.ylim([-0.02, 1.02])
                plt.xlabel('Mean Predicted Probability', fontsize=14, fontfamily='Times New Roman')
                plt.ylabel('Fraction of Positives', fontsize=14, fontfamily='Times New Roman')
                plt.title(f'Calibration Curve - {class_label_map[cls]}', fontsize=15, pad=15, fontfamily='Times New Roman')
                plt.legend(handles, labels_list, loc='lower right', fontsize=10, framealpha=0.95, edgecolor='gray', shadow=True, prop={'family': 'Times New Roman'})
                plt.tick_params(labelsize=12)
                plt.tight_layout()
                save_path = os.path.join(self.config.output_dir, f'her2_calibration_curve_class{cls}.png')
                plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
                print(f'Calibration curve (Class {cls}) saved to {save_path}')
                plt.close()
            plt.figure(figsize=(9, 7))
            handles = []
            labels_list = []
            print('Calculating Average Calibration curve...')
            mean_brier = np.mean(all_brier_scores)
            if plot_brier_ci:
                print('Calculating Average Brier Score CI...')
                avg_brier_scores = []
                rng = np.random.RandomState(42)
                for _ in range(1000):
                    indices = resample(np.arange(len(labels)), n_samples=len(labels), random_state=rng)
                    if len(np.unique(labels[indices])) < n_classes:
                        continue
                    class_briers = []
                    for cls in sorted(unique_labels):
                        y_true_binary = (labels[indices] == cls).astype(int)
                        y_score = probs[indices, cls]
                        class_briers.append(brier_score_loss(y_true_binary, y_score))
                    avg_brier_scores.append(np.mean(class_briers))
                avg_brier_lower = np.percentile(avg_brier_scores, 2.5)
                avg_brier_upper = np.percentile(avg_brier_scores, 97.5)
            bins = np.linspace(0.0, 1.0, n_bins + 1)
            original_class_prob_trues = []
            for cls in sorted(unique_labels):
                y_true_binary = (labels == cls).astype(int)
                y_score = probs[:, cls]
                binids = np.digitize(y_score, bins) - 1
                binids[binids == n_bins] = n_bins - 1
                prob_true = np.zeros(n_bins)
                for i in range(n_bins):
                    mask = binids == i
                    prob_true[i] = np.mean(y_true_binary[mask]) if np.sum(mask) > 0 else np.nan
                original_class_prob_trues.append(prob_true)
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', category=RuntimeWarning)
                macro_avg_prob_true = np.nanmean(original_class_prob_trues, axis=0)
            if plot_ci_band:
                print('Calculating Average Calibration CI band...')
                ci_lower, ci_upper = calculate_avg_calibration_ci_band(labels, probs, n_bins=n_bins)
                plt.fill_between(bin_centers, ci_lower, ci_upper, color='#0F09C6', alpha=0.2, zorder=1)
            line_avg, = plt.plot(bin_centers, macro_avg_prob_true, marker='o', color='#0F09C6', linewidth=2.5, linestyle='-', alpha=0.8, markersize=8, zorder=4)
            handles.append(line_avg)
            if plot_brier_ci:
                labels_list.append(f'Average (Brier = {mean_brier:.4f}, 95% CI [{avg_brier_lower:.4f}-{avg_brier_upper:.4f}])')
            else:
                labels_list.append(f'Average (Brier = {mean_brier:.4f})')
            line_perfect, = plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5, alpha=0.6, zorder=2)
            handles.append(line_perfect)
            labels_list.append('Perfect Calibration')
            plt.xlim([-0.02, 1.02])
            plt.ylim([-0.02, 1.02])
            plt.xlabel('Mean Predicted Probability', fontsize=14, fontfamily='Times New Roman')
            plt.ylabel('Fraction of Positives', fontsize=14, fontfamily='Times New Roman')
            plt.title('Calibration Curve - Average', fontsize=15, pad=15, fontfamily='Times New Roman')
            plt.legend(handles, labels_list, loc='lower right', fontsize=10, framealpha=0.95, edgecolor='gray', shadow=True, prop={'family': 'Times New Roman'})
            plt.tight_layout()
            save_path = os.path.join(self.config.output_dir, 'her2_calibration_curve_average.png')
            plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
            plt.close()
        else:
            plt.figure(figsize=(9, 7))
            handles = []
            labels_list = []
            if n_classes == 2:
                cls = 1
                y_true_binary = (labels == cls).astype(int)
                y_score = probs[:, cls]
                brier_score = brier_score_loss(y_true_binary, y_score)
                if plot_brier_ci:
                    b_lower, b_upper = calculate_brier_ci(y_true_binary, y_score)
                    print(f'  Binary Brier Score: {brier_score:.4f} (95% CI [{b_lower:.4f}-{b_upper:.4f}])')
                else:
                    print(f'  Binary Brier Score: {brier_score:.4f}')
                fraction_of_positives, mean_predicted_value = calibration_curve(y_true_binary, y_score, n_bins=n_bins, strategy='uniform')
                if plot_ci_band:
                    print('Calculating Calibration CI band for Ours...')
                    ci_lower, ci_upper = calculate_calibration_ci_band(y_true_binary, y_score, n_bins=n_bins)
                    plt.fill_between(bin_centers, ci_lower, ci_upper, color=colors[0], alpha=0.2, zorder=1)
                line, = plt.plot(mean_predicted_value, fraction_of_positives, marker='o', linewidth=2.5, alpha=0.9, color=colors[0], markersize=8, zorder=3)
                handles.append(line)
                if plot_brier_ci:
                    labels_list.append(f'Ours (Brier = {brier_score:.4f}, 95% CI [{b_lower:.4f}-{b_upper:.4f}])')
                else:
                    labels_list.append(f'Ours (Brier = {brier_score:.4f})')
            elif n_classes == 3:
                all_brier_scores = []
                for idx, cls in enumerate(sorted(unique_labels)):
                    y_true_binary = (labels == cls).astype(int)
                    y_score = probs[:, cls]
                    brier_score = brier_score_loss(y_true_binary, y_score)
                    all_brier_scores.append(brier_score)
                    if plot_brier_ci:
                        b_lower, b_upper = calculate_brier_ci(y_true_binary, y_score)
                        print(f'  Class {cls} ({class_label_map[cls]}) Brier Score: {brier_score:.4f} [{b_lower:.4f}-{b_upper:.4f}]')
                    else:
                        print(f'  Class {cls} ({class_label_map[cls]}) Brier Score: {brier_score:.4f}')
                    fraction_of_positives, mean_predicted_value = calibration_curve(y_true_binary, y_score, n_bins=n_bins, strategy='uniform')
                    if plot_ci_band:
                        print(f'Calculating Calibration CI band for {class_label_map[cls]}...')
                        ci_lower, ci_upper = calculate_calibration_ci_band(y_true_binary, y_score, n_bins=n_bins)
                        plt.fill_between(bin_centers, ci_lower, ci_upper, color=colors[idx % len(colors)], alpha=0.2, zorder=1)
                    line, = plt.plot(mean_predicted_value, fraction_of_positives, marker='o', linewidth=2.5, alpha=0.9, color=colors[idx % len(colors)], markersize=8, zorder=3)
                    handles.append(line)
                    if plot_brier_ci:
                        labels_list.append(f'{class_label_map[cls]} (Brier = {brier_score:.4f}, 95% CI [{b_lower:.4f}-{b_upper:.4f}])')
                    else:
                        labels_list.append(f'{class_label_map[cls]} (Brier = {brier_score:.4f})')
                mean_brier = np.mean(all_brier_scores)
                if plot_brier_ci:
                    print('Calculating Average Brier Score CI...')
                    avg_brier_scores = []
                    rng = np.random.RandomState(42)
                    for _ in range(1000):
                        indices = resample(np.arange(len(labels)), n_samples=len(labels), random_state=rng)
                        if len(np.unique(labels[indices])) < n_classes:
                            continue
                        class_briers = []
                        for cls in sorted(unique_labels):
                            y_true_binary = (labels[indices] == cls).astype(int)
                            y_score = probs[indices, cls]
                            class_briers.append(brier_score_loss(y_true_binary, y_score))
                        avg_brier_scores.append(np.mean(class_briers))
                    avg_brier_lower = np.percentile(avg_brier_scores, 2.5)
                    avg_brier_upper = np.percentile(avg_brier_scores, 97.5)
                    print(f'  Mean Brier Score: {mean_brier:.4f} (95% CI [{avg_brier_lower:.4f}-{avg_brier_upper:.4f}])')
                else:
                    print(f'  Mean Brier Score: {mean_brier:.4f}')
                print('Calculating Average Calibration CI band...')
                bins = np.linspace(0.0, 1.0, n_bins + 1)
                original_class_prob_trues = []
                for cls in sorted(unique_labels):
                    y_true_binary = (labels == cls).astype(int)
                    y_score = probs[:, cls]
                    binids = np.digitize(y_score, bins) - 1
                    binids[binids == n_bins] = n_bins - 1
                    prob_true = np.zeros(n_bins)
                    for i in range(n_bins):
                        mask = binids == i
                        prob_true[i] = np.mean(y_true_binary[mask]) if np.sum(mask) > 0 else np.nan
                    original_class_prob_trues.append(prob_true)
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', category=RuntimeWarning)
                    macro_avg_prob_true = np.nanmean(original_class_prob_trues, axis=0)
                if plot_ci_band:
                    ci_lower, ci_upper = calculate_avg_calibration_ci_band(labels, probs, n_bins=n_bins)
                    plt.fill_between(bin_centers, ci_lower, ci_upper, color='#808080', alpha=0.2, zorder=1)
                line_avg, = plt.plot(bin_centers, macro_avg_prob_true, marker='o', color='#000000', linewidth=2.5, linestyle='-', alpha=0.8, markersize=8, zorder=4)
                handles.append(line_avg)
                if plot_brier_ci:
                    labels_list.append(f'Average (Brier = {mean_brier:.4f} [{avg_brier_lower:.4f}-{avg_brier_upper:.4f}])')
                else:
                    labels_list.append(f'Average (Brier = {mean_brier:.4f})')
            line_perfect, = plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5, alpha=0.6, zorder=2)
            handles.append(line_perfect)
            labels_list.append('Perfect Calibration')
            plt.xlim([-0.02, 1.02])
            plt.ylim([-0.02, 1.02])
            plt.xlabel('Mean Predicted Probability', fontsize=14, fontfamily='Times New Roman')
            plt.ylabel('Fraction of Positives', fontsize=14, fontfamily='Times New Roman')
            plt.title('Calibration Curve', fontsize=15, pad=15, fontfamily='Times New Roman')
            plt.legend(handles, labels_list, loc='lower right', fontsize=10, framealpha=0.95, edgecolor='gray', shadow=True, prop={'family': 'Times New Roman'})
            plt.tick_params(labelsize=12)
            plt.tight_layout()
            save_path = os.path.join(self.config.output_dir, 'her2_calibration_curve.png')
            plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
            print(f'Calibration curve saved to {save_path}')
            plt.close()

    def _plot_confusion_matrix(self, cm, class_names):
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.rcParams['font.size'] = 12
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)
        ax.set(xticks=np.arange(cm.shape[1]), yticks=np.arange(cm.shape[0]), xticklabels=class_names, yticklabels=class_names, ylabel='True Label', xlabel='Predicted Label')
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], 'd'), ha='center', va='center', color='black', fontsize=14, fontfamily='Times New Roman')
        ax.set_title('Confusion Matrix', fontsize=15, pad=15, fontfamily='Times New Roman')
        fig.tight_layout()
        save_path = os.path.join(self.config.output_dir, 'her2_confusion_matrix.png')
        plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
        print(f'Confusion matrix saved to {save_path}')
        plt.close()

    def _plot_tsne(self, features, labels, predictions):
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.rcParams['font.size'] = 12
        unique_labels = np.unique(labels)
        n_classes = len(unique_labels)
        if n_classes == 2:
            label_names = {0: 'Negative', 1: 'Positive'}
        elif n_classes == 3:
            label_names = {0: 'Zero Expression', 1: 'Low Expression', 2: 'Positive'}
        else:
            label_names = {i: f'Class {i}' for i in unique_labels}
        colors = ['#0F09C6', '#FF0000', '#308D14D0', '#FFAF02']
        color_map = {label: colors[i] for i, label in enumerate(unique_labels)}
        print('Generating t-SNE visualization...')
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        features_2d = tsne.fit_transform(features)
        plt.figure(figsize=(10, 8))
        for label in unique_labels:
            mask = labels == label
            plt.scatter(features_2d[mask, 0], features_2d[mask, 1], c=[color_map[label]], label=label_names[label], alpha=0.9, edgecolors='w', linewidth=0.5, s=80)
        plt.title('t-SNE', fontsize=14, fontfamily='Times New Roman')
        plt.xlabel('t-SNE Component 1', fontsize=12, fontfamily='Times New Roman')
        plt.ylabel('t-SNE Component 2', fontsize=12, fontfamily='Times New Roman')
        plt.legend(loc='lower right', framealpha=0.9, fontsize=11, prop={'family': 'Times New Roman'})
        plt.tight_layout()
        save_path = os.path.join(self.config.output_dir, 'her2_tsne.png')
        plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
        print(f't-SNE visualization saved to {save_path}')
        plt.close()
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Evaluate the final held-out HER2 split.')
    parser.add_argument('--classes', type=int, choices=[2, 3], default=3)
    parser.add_argument('--checkpoint-dir', required=True)
    parser.add_argument('--test-list', required=True)
    parser.add_argument('--data-root', default='.')
    parser.add_argument('--output-dir', default='./results/inference')
    args = parser.parse_args()
    config = Config(class_num_2=args.classes, data_root=args.data_root,
                    her2_test_dir=args.test_list, checkpoint_dir=args.checkpoint_dir,
                    output_dir=args.output_dir)
    her2_tester = TesterHer2(config)
    results = her2_tester.test()
