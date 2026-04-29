"""
src/models/tabular_encoder.py
==============================
Modified BiLSTM encoder for clinical tabular features.
Treats clinical labs/vitals as a sequence to capture inter-feature relationships.
Includes dual BiLSTM layers and a temporal attention mechanism.
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from config import TABULAR_EMBEDDING, DEMO_EMBEDDING

class ModifiedBiLSTM(nn.Module):
    """
    Advanced Tabular Encoder using Bi-directional LSTM and Attention.
    Treats the D features as a sequence of length D.
    """
    def __init__(self, input_dim: int, embedding_dim: int = TABULAR_EMBEDDING):
        super().__init__()
        self.input_dim = input_dim
        
        # 1. Input Projection
        # We project each of the 'input_dim' features into a 64-dimensional space.
        # This allows the LSTM to operate on a sequence of d timesteps, each with 64 channels.
        self.feature_proj = nn.Sequential(
            nn.Linear(1, 64),
            nn.LayerNorm(64),
            nn.ReLU()
        )
        
        # 2. BiLSTM Layer 1
        # hidden_size=128, bidirectional=True -> output_dim = 256
        self.lstm1 = nn.LSTM(input_size=64, hidden_size=128, 
                             num_layers=1, bidirectional=True, batch_first=True)
        self.drop1 = nn.Dropout(0.3)
        
        # 3. BiLSTM Layer 2
        # input_size=256, hidden_size=128, bidirectional=True -> output_dim = 256
        self.lstm2 = nn.LSTM(input_size=256, hidden_size=128,
                             num_layers=1, bidirectional=True, batch_first=True)
        self.drop2 = nn.Dropout(0.3)
        
        # 4. Attention Layer
        # Computes importance weights for each feature/timestep
        self.attn_layer = nn.Linear(256, 1)
        
        # 5. Output Projection
        self.out_proj = nn.Sequential(
            nn.Linear(256, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (batch, input_dim) - raw clinical features
        """
        # Reshape to sequence: (batch, input_dim, 1)
        # Treat each feature as a single timestep
        x = x.unsqueeze(-1)
        
        # Project each timestep to 64-dim
        x = self.feature_proj(x) # (batch, input_dim, 64)
        
        # BiLSTM Stage 1
        x, _ = self.lstm1(x) # (batch, input_dim, 256)
        x = self.drop1(x)
        
        # BiLSTM Stage 2
        x, _ = self.lstm2(x) # (batch, input_dim, 256)
        x = self.drop2(x)
        
        # Learnable Attention
        # e_t = tanh(W * h_t + b)
        e_t = torch.tanh(self.attn_layer(x)) # (batch, input_dim, 1)
        alpha_t = F.softmax(e_t, dim=1) # weights over timesteps
        
        # Context vector = sum(alpha_t * h_t)
        context = torch.sum(alpha_t * x, dim=1) # (batch, 256)
        
        # Final projection to 128-dim embedding
        return self.out_proj(context)

# Alias for main tabular encoder
TabularEncoder = ModifiedBiLSTM

class DemographicsEncoder(nn.Module):
    """
    Small MLP for the demographic / categorical features.
    """
    def __init__(self, input_dim: int, embedding_dim: int = DEMO_EMBEDDING,
                 dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

if __name__ == "__main__":
    # Test with 9 lab features
    tab_enc = ModifiedBiLSTM(input_dim=9)
    dummy_tab = torch.randn(4, 9)
    out = tab_enc(dummy_tab)
    print(f"Tabular Embedding (BiLSTM+Attn) shape: {out.shape}") # (4, 128)
    
    # Test demo encoder
    demo_enc = DemographicsEncoder(input_dim=3)
    dummy_demo = torch.randn(4, 3)
    print(f"Demo Embedding shape: {demo_enc(dummy_demo).shape}") # (4, 64)
