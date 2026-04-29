"""
src/models/full_model.py
========================
End-to-end RespiratoryMultiModalModel.
Combines specialized encoders, cross-modal attention fusion, and task-specific heads.
Implements uncertainty-weighted multi-task loss for joint training.
"""

import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.image_encoder import ModifiedResNet50
from src.models.tabular_encoder import ModifiedBiLSTM
from src.models.demographic_encoder import DemographicMLP
from src.models.fusion import CrossModalAttentionFusion
from src.models.heads import DiseaseClassificationHead, SeverityEstimationHead, OrganRiskHead

class RespiratoryMultiModalModel(nn.Module):
    """
    The complete Multi-Organ Digital Human Twin (MODHT) model.
    """
    def __init__(self, tab_input_dim: int = 9, demo_input_dim: int = 3):
        super().__init__()
        
        # 1. Specialized Encoders
        self.image_encoder = ModifiedResNet50(embedding_dim=256)
        self.tabular_encoder = ModifiedBiLSTM(input_dim=tab_input_dim, embedding_dim=128)
        self.demo_encoder = DemographicMLP(input_dim=demo_input_dim, embedding_dim=64)
        
        # 2. Cross-Modal Fusion
        self.fusion = CrossModalAttentionFusion(
            image_dim=256,
            tabular_dim=128,
            demo_dim=64,
            internal_dim=256
        )
        
        # 3. Task-Specific Output Heads
        self.disease_head = DiseaseClassificationHead(input_dim=512, num_classes=5)
        self.severity_head = SeverityEstimationHead(input_dim=512, num_classes=3)
        self.organ_head = OrganRiskHead(input_dim=512, num_organs=4)
        
        # 4. Learnable uncertainty parameters for multi-task loss
        # sigma_i represents the noise for task i. Lower sigma = higher weight.
        self.log_sigma_disease = nn.Parameter(torch.zeros(1))
        self.log_sigma_severity = nn.Parameter(torch.zeros(1))
        self.log_sigma_organ = nn.Parameter(torch.zeros(1))

    def forward(self, image, tabular, demographics, has_cxr):
        """
        Forward pass for multimodal prediction.
        """
        # Encode
        img_emb = self.image_encoder(image)
        tab_emb = self.tabular_encoder(tabular)
        demo_emb = self.demo_encoder(demographics)
        
        # Fuse
        fused = self.fusion(img_emb, tab_emb, demo_emb, has_cxr)
        
        # Predict
        disease_logits = self.disease_head(fused)
        severity_logits = self.severity_head(fused)
        organ_risks = self.organ_head(fused)
        
        return {
            'disease_logits': disease_logits,
            'severity_logits': severity_logits,
            'organ_risks': organ_risks,
            'embedding': fused
        }

    def compute_uncertainty_loss(self, L_disease, L_severity, L_organ):
        """
        Calculates the uncertainty-weighted total loss.
        L_total = (1/(2*sigma_d^2)) * L_d + log(sigma_d) + ...
        """
        sigma_d = torch.exp(self.log_sigma_disease)
        sigma_s = torch.exp(self.log_sigma_severity)
        sigma_o = torch.exp(self.log_sigma_organ)
        
        loss = (1 / (2 * sigma_d**2)) * L_disease + self.log_sigma_disease + \
               (1 / (2 * sigma_s**2)) * L_severity + self.log_sigma_severity + \
               (1 / (2 * sigma_o**2)) * L_organ + self.log_sigma_organ
               
        return loss

if __name__ == "__main__":
    # Integration test
    model = RespiratoryMultiModalModel()
    
    # Mock data
    img = torch.randn(2, 3, 224, 224)
    tab = torch.randn(2, 9)
    demo = torch.randn(2, 3)
    mask = torch.tensor([1, 0])
    
    out = model(img, tab, demo, mask)
    
    print("\nFull Model Outputs:")
    for k, v in out.items():
        print(f"  {k:<16}: {v.shape}")
        
    # Mock losses
    L_d = torch.tensor(1.5, requires_grad=True)
    L_s = torch.tensor(0.8, requires_grad=True)
    L_o = torch.tensor(0.4, requires_grad=True)
    
    total_loss = model.compute_uncertainty_loss(L_d, L_s, L_o)
    print(f"\nUncertainty-Weighted Total Loss: {total_loss.item():.4f}")
