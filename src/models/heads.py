"""
src/models/heads.py
====================
Task-specific output heads for the Respiratory Digital Human Twin.
Includes:
- Disease Classification (Focal Loss)
- Severity Estimation (Ordinal Loss)
- Multi-Organ Risk Prediction (BCE)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Loss Functions
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    """
    Focal Loss for imbalanced classification.
    FL(pt) = -alpha_t * (1 - pt)^gamma * log(pt)
    """
    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor = None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma * ce_loss).mean()
        return focal_loss

class OrdinalLoss(nn.Module):
    """
    Ordinal Cross-Entropy that penalizes distance from true rank.
    L = - sum (w(k, true) * log(P(k)))
    where w(k, true) increases with distance |k - true|.
    """
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, inputs, targets):
        # inputs: (B, C) logits
        # targets: (B) long indices
        probs = F.softmax(inputs, dim=1)
        log_probs = F.log_softmax(inputs, dim=1)
        
        batch_size = inputs.size(0)
        loss = 0
        for i in range(batch_size):
            true_idx = targets[i].item()
            # Weight vector for this sample
            # e.g., for true_idx=0, weights=[1, 2, 3]
            weights = torch.tensor([abs(k - true_idx) + 1.0 for k in range(self.num_classes)], device=inputs.device)
            loss += -(weights * log_probs[i]).sum()
            
        return loss / batch_size

# ---------------------------------------------------------------------------
# Output Heads
# ---------------------------------------------------------------------------

class DiseaseClassificationHead(nn.Module):
    """
    5-class disease classifier (COPD, Pneumonia, etc.)
    """
    def __init__(self, input_dim: int = 512, num_classes: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        self.loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    def forward(self, x):
        return self.net(x)

class SeverityEstimationHead(nn.Module):
    """
    3-level severity estimator (Mild, Moderate, Severe)
    """
    def __init__(self, input_dim: int = 512, num_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
        self.loss_fn = OrdinalLoss(num_classes=num_classes)

    def forward(self, x):
        return self.net(x)

class OrganRiskHead(nn.Module):
    """
    Multi-label organ risk predictor (Heart, Kidney, Liver, Brain)
    """
    def __init__(self, input_dim: int = 512, num_organs: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_organs)
        )
        # Final output is probabilities
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        logits = self.net(x)
        return self.sigmoid(logits)

if __name__ == "__main__":
    # Test
    feats = torch.randn(4, 512)
    h1 = DiseaseClassificationHead()
    h2 = SeverityEstimationHead()
    h3 = OrganRiskHead()
    
    print(f"Disease logits: {h1(feats).shape}") # (4, 5)
    print(f"Severity logits: {h2(feats).shape}") # (4, 3)
    print(f"Organ risks: {h3(feats).shape}") # (4, 4)
