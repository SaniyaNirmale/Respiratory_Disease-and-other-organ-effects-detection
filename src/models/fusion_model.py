"""
src/models/fusion_model.py
===========================
Primary Multimodal Fusion Model for the Respiratory Digital Human Twin.
Integrates:
- Modified ResNet-50 (Images)
- Modified BiLSTM (Tabular/Labs)
- Demographic MLP (Context)
- Cross-Modal Attention (Fusion)
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    NUM_DISEASE_CLASSES, SEVERITY_LABELS, ORGAN_LABELS
)
from src.models.image_encoder import ModifiedResNet50
from src.models.tabular_encoder import ModifiedBiLSTM
from src.models.demographic_encoder import DemographicMLP
from src.models.fusion import CrossModalAttentionFusion

class MultimodalFusionModel(nn.Module):
    """
    Unified model architecture for respiratory health prediction.
    Fuses vision, clinical labs, and demographics using transformer-based cross-attention.
    """
    def __init__(
        self,
        tab_input_dim:  int = 9,
        demo_input_dim: int = 3,
        freeze_image_backbone: bool = False,
    ):
        super().__init__()

        # 1. Specialized Encoders
        self.image_encoder = ModifiedResNet50(embedding_dim=256, freeze_backbone=freeze_image_backbone)
        self.tab_encoder = ModifiedBiLSTM(input_dim=tab_input_dim, embedding_dim=128)
        self.demo_encoder = DemographicMLP(input_dim=demo_input_dim, embedding_dim=64)

        # 2. Advanced Transformer-based Fusion
        self.fusion = CrossModalAttentionFusion(
            image_dim=256, 
            tabular_dim=128, 
            demo_dim=64,
            internal_dim=256
        )

        # 3. Decision Heads (Outputs)
        self.disease_head  = nn.Linear(512, NUM_DISEASE_CLASSES)
        self.severity_head = nn.Linear(512, len(SEVERITY_LABELS))
        self.organ_head    = nn.Linear(512, len(ORGAN_LABELS))

    def forward(
        self,
        images: torch.Tensor,
        tab_feats: torch.Tensor,
        demo_feats: torch.Tensor,
        has_cxr_mask: torch.Tensor = None
    ) -> dict:
        """
        Processes multimodal input and returns task-specific predictions.
        """
        # If no mask provided, assume all patients have images
        if has_cxr_mask is None:
            has_cxr_mask = torch.ones(images.size(0), device=images.device)

        # Feature Extraction
        img_emb = self.image_encoder(images)     # (B, 256)
        tab_emb = self.tab_encoder(tab_feats)     # (B, 128)
        demo_emb = self.demo_encoder(demo_feats)  # (B, 64)

        # Multi-stage Cross-Modal Fusion
        unified = self.fusion(img_emb, tab_emb, demo_emb, has_cxr_mask) # (B, 512)

        return {
            "disease_logits":  self.disease_head(unified),
            "severity_logits": self.severity_head(unified),
            "organ_logits":    self.organ_head(unified),
            "joint_embed":     unified,
        }

if __name__ == "__main__":
    # Integration Test
    model = MultimodalFusionModel(tab_input_dim=9, demo_input_dim=3)
    
    # Mock inputs (batch size = 2)
    img_in = torch.randn(2, 3, 224, 224)
    tab_in = torch.randn(2, 9)
    demo_in = torch.randn(2, 3)
    mask_in = torch.tensor([1, 0]) # Patient 1 has CXR, Patient 2 does not
    
    out = model(img_in, tab_in, demo_in, mask_in)
    
    print("\nFusion Model Output Summary:")
    for k, v in out.items():
        print(f"  {k:<16}: {v.shape}")
