"""
src/models/demographic_encoder.py
==================================
MLP encoder for basic patient demographic features (Age, Gender, BMI).
"""

import torch
import torch.nn as nn

class DemographicMLP(nn.Module):
    """
    Two-layer MLP to encode background patient context.
    Input: (batch, 3) -> [age, gender, bmi]
    """
    def __init__(self, input_dim: int = 3, embedding_dim: int = 64):
        super().__init__()
        
        self.net = nn.Sequential(
            # Layer 1
            nn.Linear(input_dim, 32),
            nn.LayerNorm(32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            
            # Layer 2
            nn.Linear(32, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, 3)
        Returns (B, 64)
        """
        return self.net(x)

if __name__ == "__main__":
    model = DemographicMLP()
    dummy = torch.randn(4, 3)
    out = model(dummy)
    print(f"Demographic embedding shape: {out.shape}") # (4, 64)
