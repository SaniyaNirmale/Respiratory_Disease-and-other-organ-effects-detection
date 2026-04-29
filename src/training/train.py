"""
src/training/train.py
=====================
Complete training script for the Respiratory Digital Human Twin.
Implements two-stage training, uncertainty-weighted multi-task loss,
and comprehensive validation metrics.
"""

import os
import sys
import json
import time
import logging
from pathlib import Path
from typing import Dict, Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, mean_absolute_error
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    SPLITS_DIR, PROCESSED_DIR, OUTPUTS_DIR, DEVICE, SEED,
    NUM_DISEASE_CLASSES, ORGAN_LABELS, SEVERITY_LABELS
)
from src.data.dataset import RespiratoryDataset, apply_smote
from src.models.full_model import RespiratoryMultiModalModel

# ---------------------------------------------------------------------------
# Logging & Setup
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Create output dirs
CKPT_DIR = OUTPUTS_DIR / "checkpoints"
RESULTS_DIR = OUTPUTS_DIR / "results"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)

# ---------------------------------------------------------------------------
# Metric Utilities
# ---------------------------------------------------------------------------

def compute_metrics(y_true_dict: Dict[str, np.ndarray], y_pred_dict: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Calculate all validation metrics."""
    metrics = {}
    
    # 1. Disease Metrics
    dis_true = y_true_dict['disease']
    dis_probs = y_pred_dict['disease_probs']
    dis_pred = np.argmax(dis_probs, axis=1)
    
    metrics['dis_acc'] = accuracy_score(dis_true, dis_pred)
    metrics['dis_f1'] = f1_score(dis_true, dis_pred, average='macro')
    try:
        metrics['dis_auc'] = roc_auc_score(dis_true, dis_probs, multi_class='ovr')
    except:
        metrics['dis_auc'] = 0.5

    # 2. Severity Metrics
    sev_true = y_true_dict['severity']
    sev_probs = y_pred_dict['severity_probs']
    sev_pred = np.argmax(sev_probs, axis=1)
    
    metrics['sev_acc'] = accuracy_score(sev_true, sev_pred)
    metrics['sev_mae'] = mean_absolute_error(sev_true, sev_pred)

    # 3. Organ Risk Metrics (AUC per organ)
    org_true = y_true_dict['organ']
    org_probs = y_pred_dict['organ_probs']
    
    for i, organ in enumerate(ORGAN_LABELS):
        try:
            metrics[f'org_auc_{organ.lower()}'] = roc_auc_score(org_true[:, i], org_probs[:, i])
        except:
            metrics[f'org_auc_{organ.lower()}'] = 0.5
            
    return metrics

# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------

def train():
    # 1. Load Augmented Data
    logger.info("Loading augmented master dataset ...")
    augmented_csv = PROCESSED_DIR / "augmented_master.csv"
    if not augmented_csv.exists():
        logger.error(f"Augmented dataset not found at {augmented_csv}. Please run augment_dataset.py first.")
        return

    df = pd.read_csv(augmented_csv)
    logger.info(f"Total patients in augmented set: {len(df)}")

    # Split into Train (80%), Val (10%), Test (10%)
    # Using random state for reproducibility
    train_df = df.sample(frac=0.8, random_state=SEED)
    rest_df = df.drop(train_df.index)
    val_df = rest_df.sample(frac=0.5, random_state=SEED)
    test_df = rest_df.drop(val_df.index)

    logger.info(f"Split sizes -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # Save splits so evaluation script can find them
    train_df.to_csv(SPLITS_DIR / "train.csv", index=False)
    val_df.to_csv(SPLITS_DIR / "val.csv", index=False)
    test_df.to_csv(SPLITS_DIR / "test.csv", index=False)
    logger.info(f"Splits saved to {SPLITS_DIR}")
    
    # Note: We skip SMOTE here because the augmentation script already balanced the classes
    
    train_ds = RespiratoryDataset(train_df, mode='train')
    val_ds = RespiratoryDataset(val_df, mode='val')
    
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
    
    # 2. Initialize Model
    model = RespiratoryMultiModalModel().to(DEVICE)
    
    # 3. Training Params
    epochs = 30
    best_f1 = 0.0
    patience = 10
    no_improve_epochs = 0
    history = []
    
    # Loss functions from heads are available via model
    bce_loss_fn = nn.BCELoss()
    
    # 4. Epoch Loop
    for epoch in range(1, epochs + 1):
        # Stage Management
        if epoch == 1:
            logger.info(">>> STAGE 1: Frozen Backbone Training (Epochs 1-10)")
            model.image_encoder.freeze_backbone()
            optimizer = optim.AdamW(
                [p for n, p in model.named_parameters() if 'image_encoder.backbone' not in n],
                lr=1e-3, weight_decay=1e-4
            )
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-5)
        elif epoch == 11:
            logger.info(">>> STAGE 2: Full Fine-tuning (Epochs 11-30)")
            model.image_encoder.unfreeze_backbone()
            # Split LR
            optimizer = optim.AdamW([
                {'params': model.image_encoder.parameters(), 'lr': 1e-4},
                {'params': [p for n, p in model.named_parameters() if 'image_encoder' not in n], 'lr': 5e-4}
            ], weight_decay=1e-4)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-6)

        # --- Train Phase ---
        model.train()
        train_losses = {'total': [], 'disease': [], 'severity': [], 'organ': []}
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]"):
            images = batch['image'].to(DEVICE)
            tabular = batch['tabular'].to(DEVICE)
            demo = batch['demographics'].to(DEVICE)
            labels_d = batch['disease_label'].to(DEVICE)
            labels_s = batch['severity_label'].to(DEVICE)
            labels_o = batch['organ_risk'].to(DEVICE)
            mask = batch['has_cxr'].to(DEVICE)
            
            optimizer.zero_grad()
            
            # Forward
            out = model(images, tabular, demo, mask)
            
            # Individual Losses
            l_d = model.disease_head.loss_fn(out['disease_logits'], labels_d)
            l_s = model.severity_head.loss_fn(out['severity_logits'], labels_s)
            l_o = bce_loss_fn(out['organ_risks'], labels_o)
            
            # Uncertainty-Weighted Loss
            total_loss = model.compute_uncertainty_loss(l_d, l_s, l_o)
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_losses['total'].append(total_loss.item())
            train_losses['disease'].append(l_d.item())
            train_losses['severity'].append(l_s.item())
            train_losses['organ'].append(l_o.item())

        if 'scheduler' in locals():
            scheduler.step()

        # --- Val Phase ---
        model.eval()
        val_preds = {'disease_probs': [], 'severity_probs': [], 'organ_probs': []}
        val_true = {'disease': [], 'severity': [], 'organ': []}
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(DEVICE)
                tabular = batch['tabular'].to(DEVICE)
                demo = batch['demographics'].to(DEVICE)
                mask = batch['has_cxr'].to(DEVICE)
                
                out = model(images, tabular, demo, mask)
                
                val_preds['disease_probs'].append(torch.softmax(out['disease_logits'], dim=1).cpu().numpy())
                val_preds['severity_probs'].append(torch.softmax(out['severity_logits'], dim=1).cpu().numpy())
                val_preds['organ_probs'].append(out['organ_risks'].cpu().numpy())
                
                val_true['disease'].append(batch['disease_label'].numpy())
                val_true['severity'].append(batch['severity_label'].numpy())
                val_true['organ'].append(batch['organ_risk'].numpy())

        # Flatten val data
        for k in val_preds: val_preds[k] = np.concatenate(val_preds[k])
        for k in val_true: val_true[k] = np.concatenate(val_true[k])
        
        # Metrics
        epoch_metrics = compute_metrics(val_true, val_preds)
        avg_train_loss = np.mean(train_losses['total'])
        
        # Log Progress
        logger.info(f"Epoch {epoch} | Loss: {avg_train_loss:.4f} | Dis F1: {epoch_metrics['dis_f1']:.3f} | Sev MAE: {epoch_metrics['sev_mae']:.3f}")
        
        # Save History
        history.append({
            'epoch': epoch,
            'train_loss': avg_train_loss,
            'train_losses_detail': {k: np.mean(v) for k, v in train_losses.items()},
            'metrics': epoch_metrics
        })
        
        # 5. Best Model & Early Stopping
        current_f1 = epoch_metrics['dis_f1']
        if current_f1 > best_f1:
            best_f1 = current_f1
            no_improve_epochs = 0
            ckpt_path = CKPT_DIR / "best_model.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': epoch_metrics
            }, ckpt_path)
            logger.info(f"  --> Best model saved with F1: {best_f1:.4f}")
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= patience:
                logger.info(f"Early stopping triggered after {epoch} epochs.")
                break

    # Save final history
    with open(RESULTS_DIR / "training_history.json", "w") as f:
        json.dump(history, f, indent=4)
    logger.info(f"Training history saved to {RESULTS_DIR / 'training_history.json'}")

if __name__ == "__main__":
    train()
