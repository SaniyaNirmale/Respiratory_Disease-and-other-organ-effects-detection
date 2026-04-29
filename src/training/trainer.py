"""
src/training/trainer.py
========================
Training loop with:
  - Mixed-precision (torch.cuda.amp)
  - Cosine LR schedule with warm-up
  - Early stopping
  - Per-epoch metrics (accuracy, macro F1, AUC)
  - Checkpoint saving
"""

import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, classification_report,
)
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    DEVICE, EPOCHS, LEARNING_RATE, WEIGHT_DECAY, WARMUP_EPOCHS,
    CHECKPOINTS_DIR, RESULTS_DIR, NUM_DISEASE_CLASSES, DISEASE_LABELS, SEED,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

torch.manual_seed(SEED)
np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    """Focal loss for class imbalance."""
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, num_classes: int = NUM_DISEASE_CLASSES):
        super().__init__()
        self.gamma = gamma
        self.ce    = nn.CrossEntropyLoss(reduction="none")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, targets)
        pt      = torch.exp(-ce_loss)
        return ((1 - pt) ** self.gamma * ce_loss).mean()


# ---------------------------------------------------------------------------
# Metrics helper
# ---------------------------------------------------------------------------

def compute_metrics(all_labels, all_preds, all_probs):
    n = NUM_DISEASE_CLASSES
    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    try:
        auc = roc_auc_score(
            np.eye(n)[all_labels],
            all_probs,
            multi_class="ovr",
            average="macro",
        )
    except ValueError:
        auc = float("nan")

    return {"acc": acc, "f1": f1, "auc": auc}


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader:   DataLoader,
        epochs: int         = EPOCHS,
        lr: float           = LEARNING_RATE,
        wd: float           = WEIGHT_DECAY,
        patience: int       = 10,
        checkpoint_dir: Path = CHECKPOINTS_DIR,
        results_dir:    Path = RESULTS_DIR,
    ):
        self.model        = model.to(DEVICE)
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.epochs       = epochs
        self.patience     = patience
        self.ckpt_dir     = Path(checkpoint_dir)
        self.results_dir  = Path(results_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.criterion    = FocalLoss()
        self.severity_crit = nn.CrossEntropyLoss()
        self.organ_crit   = nn.BCEWithLogitsLoss()

        self.optimizer = AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr, weight_decay=wd,
        )

        # LR schedule: linear warmup → cosine
        warmup = LinearLR(self.optimizer, start_factor=0.1, total_iters=WARMUP_EPOCHS)
        cosine = CosineAnnealingLR(self.optimizer, T_max=epochs - WARMUP_EPOCHS, eta_min=1e-6)
        self.scheduler = SequentialLR(self.optimizer, schedulers=[warmup, cosine],
                                      milestones=[WARMUP_EPOCHS])

        self.scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE == "cuda"))

        self.history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": [], "val_auc": []}
        self.best_val_f1   = -1.0
        self.patience_ctr  = 0

    # ----- one epoch -----

    def _train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0

        for batch in tqdm(self.train_loader, desc="Train", leave=False):
            images, tab, demo, labels = [b.to(DEVICE) for b in batch]

            self.optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=(DEVICE == "cuda")):
                out   = self.model(images, tab, demo)
                loss  = self.criterion(out["disease_logits"], labels)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()

        return total_loss / len(self.train_loader)

    def _val_epoch(self):
        self.model.eval()
        total_loss  = 0.0
        all_labels  = []
        all_preds   = []
        all_probs   = []

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Val  ", leave=False):
                images, tab, demo, labels = [b.to(DEVICE) for b in batch]
                with torch.cuda.amp.autocast(enabled=(DEVICE == "cuda")):
                    out  = self.model(images, tab, demo)
                    loss = self.criterion(out["disease_logits"], labels)

                total_loss += loss.item()
                probs  = torch.softmax(out["disease_logits"], dim=-1).cpu().numpy()
                preds  = probs.argmax(axis=-1)
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds)
                all_probs.extend(probs)

        metrics = compute_metrics(
            np.array(all_labels),
            np.array(all_preds),
            np.array(all_probs),
        )
        return total_loss / len(self.val_loader), metrics

    # ----- main loop -----

    def fit(self):
        logger.info(f"Training on {DEVICE} for {self.epochs} epochs …")

        for epoch in range(1, self.epochs + 1):
            t0 = time.time()

            train_loss         = self._train_epoch()
            val_loss, metrics  = self._val_epoch()
            self.scheduler.step()

            elapsed = time.time() - t0
            logger.info(
                f"Epoch {epoch:03d}/{self.epochs}  "
                f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
                f"acc={metrics['acc']:.4f}  f1={metrics['f1']:.4f}  "
                f"auc={metrics['auc']:.4f}  [{elapsed:.1f}s]"
            )

            # History
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(metrics["acc"])
            self.history["val_f1"].append(metrics["f1"])
            self.history["val_auc"].append(metrics["auc"])

            # Checkpoint
            if metrics["f1"] > self.best_val_f1:
                self.best_val_f1 = metrics["f1"]
                self.patience_ctr = 0
                self._save_checkpoint(epoch, metrics)
            else:
                self.patience_ctr += 1
                if self.patience_ctr >= self.patience:
                    logger.info(f"Early stopping triggered at epoch {epoch}.")
                    break

        logger.info(f"Training complete. Best val F1: {self.best_val_f1:.4f}")
        return self.history

    def _save_checkpoint(self, epoch: int, metrics: dict):
        path = self.ckpt_dir / "best_model.pth"
        torch.save({
            "epoch":      epoch,
            "state_dict": self.model.state_dict(),
            "optimizer":  self.optimizer.state_dict(),
            "metrics":    metrics,
        }, path)
        logger.info(f"  ✓ Checkpoint saved → {path}  (F1={metrics['f1']:.4f})")

    def evaluate(self, test_loader: DataLoader):
        """Run evaluation on test set and print classification report."""
        self.model.eval()
        all_labels, all_preds, all_probs = [], [], []

        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Test"):
                images, tab, demo, labels = [b.to(DEVICE) for b in batch]
                out   = self.model(images, tab, demo)
                probs = torch.softmax(out["disease_logits"], dim=-1).cpu().numpy()
                preds = probs.argmax(axis=-1)
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds)
                all_probs.extend(probs)

        report = classification_report(
            all_labels, all_preds,
            target_names=DISEASE_LABELS,
            zero_division=0,
        )
        metrics = compute_metrics(np.array(all_labels), np.array(all_preds), np.array(all_probs))
        logger.info(f"\n{report}")
        logger.info(f"Test  acc={metrics['acc']:.4f}  f1={metrics['f1']:.4f}  auc={metrics['auc']:.4f}")
        return metrics
