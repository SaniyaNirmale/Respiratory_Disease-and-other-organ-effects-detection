"""
src/training/evaluate.py
========================
Evaluation script for the Respiratory Digital Human Twin.
Generates performance visualizations (ROC, Confusion Matrix, etc.)
and saves detailed metric reports.
"""

import sys
import json
import logging
from pathlib import Path
from typing import Dict, List

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc, roc_auc_score,
    accuracy_score, f1_score, precision_score, recall_score
)

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    SPLITS_DIR, OUTPUTS_DIR, DEVICE, 
    DISEASE_LABELS, SEVERITY_LABELS, ORGAN_LABELS
)
from src.data.dataset import RespiratoryDataset
from src.models.full_model import RespiratoryMultiModalModel

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

FIGURES_DIR = OUTPUTS_DIR / "figures"
RESULTS_DIR = OUTPUTS_DIR / "results"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Visualization Helpers
# ---------------------------------------------------------------------------

def plot_confusion_matrix(y_true, y_pred, labels, title, filename):
    plt.figure(figsize=(10, 8))
    # Ensure cm is always (num_labels x num_labels)
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(labels)))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=150)
    plt.close()

def plot_roc_curves(y_true, y_probs, labels, filename):
    plt.figure(figsize=(10, 8))
    for i in range(len(labels)):
        # Binary target for this class
        y_true_binary = (y_true == i).astype(int)
        fpr, tpr, _ = roc_curve(y_true_binary, y_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{labels[i]} (AUC = {roc_auc:.2f})')
        
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Multi-Class ROC Curves')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig(FIGURES_DIR / filename, dpi=150)
    plt.close()

def plot_training_history(history_path: Path):
    if not history_path.exists():
        logger.warning(f"No history found at {history_path}. Skipping curves.")
        return

    with open(history_path, 'r') as f:
        history = json.load(f)
    
    epochs = [h['epoch'] for h in history]
    train_loss = [h['train_loss'] for h in history]
    # Assuming validation metrics were stored in history as well (from train.py)
    val_acc = [h['metrics'].get('dis_acc', 0) for h in history]
    val_f1 = [h['metrics'].get('dis_f1', 0) for h in history]

    # Loss Curve
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_loss, label='Training Loss', color='blue')
    plt.title('Training Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(FIGURES_DIR / "loss_curve.png")
    plt.close()

    # Accuracy/F1 Curve
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, val_acc, label='Val Accuracy', color='green')
    plt.plot(epochs, val_f1, label='Val F1 (Macro)', color='red')
    plt.title('Validation Performance')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(FIGURES_DIR / "accuracy_curve.png")
    plt.close()

# ---------------------------------------------------------------------------
# Evaluation Execution
# ---------------------------------------------------------------------------

def evaluate():
    # 1. Load Model
    ckpt_path = OUTPUTS_DIR / "checkpoints" / "best_model.pth"
    if not ckpt_path.exists():
        logger.error(f"Checkpoint not found at {ckpt_path}. Run train.py first.")
        return

    logger.info(f"Loading best model from {ckpt_path} ...")
    model = RespiratoryMultiModalModel().to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # 2. Load Test Data
    test_df = pd.read_csv(SPLITS_DIR / "test.csv")
    test_ds = RespiratoryDataset(test_df, mode='test')
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    # 3. Inference
    all_preds = {'dis': [], 'dis_probs': [], 'sev': [], 'org_probs': []}
    all_true = {'dis': [], 'sev': [], 'org': []}

    logger.info("Running inference on test set ...")
    with torch.no_grad():
        for batch in test_loader:
            images = batch['image'].to(DEVICE)
            tabular = batch['tabular'].to(DEVICE)
            demo = batch['demographics'].to(DEVICE)
            mask = batch['has_cxr'].to(DEVICE)
            
            out = model(images, tabular, demo, mask)
            
            all_preds['dis_probs'].append(torch.softmax(out['disease_logits'], dim=1).cpu().numpy())
            all_preds['dis'].append(torch.argmax(out['disease_logits'], dim=1).cpu().numpy())
            all_preds['sev'].append(torch.argmax(out['severity_logits'], dim=1).cpu().numpy())
            all_preds['org_probs'].append(out['organ_risks'].cpu().numpy())
            
            all_true['dis'].append(batch['disease_label'].numpy())
            all_true['sev'].append(batch['severity_label'].numpy())
            all_true['org'].append(batch['organ_risk'].numpy())

    # Flatten
    for k in all_preds: all_preds[k] = np.concatenate(all_preds[k])
    for k in all_true: all_true[k] = np.concatenate(all_true[k])

    # 4. Generate Reports & Plots
    logger.info("Generating performance reports ...")
    
    # Disease Classification Report
    dis_report = classification_report(all_true['dis'], all_preds['dis'], 
                                       labels=np.arange(len(DISEASE_LABELS)),
                                       target_names=DISEASE_LABELS, 
                                       output_dict=True,
                                       zero_division=0)
    pd.DataFrame(dis_report).transpose().to_csv(RESULTS_DIR / "classification_report.csv")
    
    plot_confusion_matrix(all_true['dis'], all_preds['dis'], DISEASE_LABELS, 
                         "Disease Classification Confusion Matrix", "confusion_matrix_disease.png")
    
    plot_roc_curves(all_true['dis'], all_preds['dis_probs'], DISEASE_LABELS, "roc_curves.png")

    # Severity Confusion Matrix
    plot_confusion_matrix(all_true['sev'], all_preds['sev'], SEVERITY_LABELS,
                         "Severity Estimation Confusion Matrix", "confusion_matrix_severity.png")

    # Organ Risk Metrics
    organ_auc_scores = {}
    organ_metrics = []
    for i, organ in enumerate(ORGAN_LABELS):
        try:
            score = roc_auc_score(all_true['org'][:, i], all_preds['org_probs'][:, i])
        except:
            score = 0.5
        organ_auc_scores[organ] = score
        organ_metrics.append({'Organ': organ, 'AUC': score})
    
    pd.DataFrame(organ_metrics).to_csv(RESULTS_DIR / "organ_metrics.csv", index=False)
    
    # Organ AUC Bar Chart
    plt.figure(figsize=(10, 6))
    plt.bar(organ_auc_scores.keys(), organ_auc_scores.values(), color='coral')
    plt.title('Organ Risk Assessment AUC Scores')
    plt.ylim([0, 1.1])
    plt.ylabel('ROC-AUC')
    plt.grid(axis='y', alpha=0.3)
    plt.savefig(FIGURES_DIR / "organ_auc_chart.png")
    plt.close()

    # Training Curves
    plot_training_history(RESULTS_DIR / "training_history.json")

    # Disease Metrics
    disease_auc = 0.5
    try:
        disease_auc = roc_auc_score(all_true['dis'], all_preds['dis_probs'], 
                                    multi_class='ovr', labels=np.arange(len(DISEASE_LABELS)))
    except Exception as e:
        logger.warning(f"Could not calculate Disease AUC: {e}")

    final_results = {
        'disease': {
            'accuracy': accuracy_score(all_true['dis'], all_preds['dis']),
            'f1_macro': f1_score(all_true['dis'], all_preds['dis'], average='macro'),
            'auc_ovr': disease_auc
        },
        'severity': {
            'accuracy': accuracy_score(all_true['sev'], all_preds['sev'])
        },
        'organ_risks': organ_auc_scores
    }
    
    with open(RESULTS_DIR / "final_results.json", "w") as f:
        json.dump(final_results, f, indent=4)

    # 6. Final Summary Table
    print("\n" + "="*60)
    print("FINAL EVALUATION SUMMARY (TEST SET)")
    print("="*60)
    print(f"{'Metric':<30} | {'Value':<10}")
    print("-" * 45)
    print(f"{'Disease Accuracy':<30} | {final_results['disease']['accuracy']:.4f}")
    print(f"{'Disease F1 (Macro)':<30} | {final_results['disease']['f1_macro']:.4f}")
    print(f"{'Disease AUC (OvR)':<30} | {final_results['disease']['auc_ovr']:.4f}")
    print("-" * 45)
    print(f"{'Severity Accuracy':<30} | {final_results['severity']['accuracy']:.4f}")
    print("-" * 45)
    for organ, auc_v in organ_auc_scores.items():
        print(f"{'Organ AUC (' + organ + ')':<30} | {auc_v:.4f}")
    print("="*60)

if __name__ == "__main__":
    evaluate()
