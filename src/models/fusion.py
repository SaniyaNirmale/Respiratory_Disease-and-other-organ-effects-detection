"""
src/models/fusion.py
====================
Advanced Cross-Modal Attention Fusion Module.
Enables bidirectional communication between Image, Tabular, and Demographic embeddings.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class TransformerLayer(nn.Module):
    """
    Standard Transformer block with MHA and Feed-Forward.
    """
    def __init__(self, dim: int = 256, num_heads: int = 8, ff_dim: int = 512):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        
        self.ff = nn.Sequential(
            nn.Linear(dim, ff_dim),
            nn.ReLU(inplace=True),
            nn.Linear(ff_dim, dim)
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        # Cross-attention
        # query: (B, 1, dim), key_value: (B, 1, dim)
        attn_out, _ = self.mha(query, key_value, key_value)
        x = self.norm1(query + attn_out)
        
        # Feed-forward
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)
        return x

class CrossModalAttentionFusion(nn.Module):
    """
    Multimodal fusion using cross-modal transformer layers.
    Allows image, tabular, and demographic data to interact.
    """
    def __init__(self, 
                 image_dim: int = 256, 
                 tabular_dim: int = 128, 
                 demo_dim: int = 64,
                 internal_dim: int = 256):
        super().__init__()
        
        # 1. Projections to common space
        self.image_proj = nn.Linear(image_dim, internal_dim)
        self.tabular_proj = nn.Linear(tabular_dim, internal_dim)
        self.demo_proj = nn.Linear(demo_dim, internal_dim)
        
        # 2. Attention Directions (2 layers each as requested)
        # Direction A: Image attends to Tabular
        self.img_attn_tab = nn.ModuleList([
            TransformerLayer(dim=internal_dim) for _ in range(2)
        ])
        
        # Direction B: Image attends to Demographics
        self.img_attn_demo = nn.ModuleList([
            TransformerLayer(dim=internal_dim) for _ in range(2)
        ])
        
        # Direction C: Tabular attends to Image
        self.tab_attn_img = nn.ModuleList([
            TransformerLayer(dim=internal_dim) for _ in range(2)
        ])
        
        # 3. Aggregator MLP
        # Concatenated shape: image_enhanced + image_demo + tabular_enhanced = 256 * 3 = 768
        self.aggregator = nn.Sequential(
            nn.Linear(768, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 512)
        )

    def forward(self, image_emb, tabular_emb, demo_emb, has_cxr_mask):
        """
        image_emb    : (B, 256)
        tabular_emb  : (B, 128)
        demo_emb     : (B, 64)
        has_cxr_mask : (B,) binary mask
        """
        # 0. Handle missing CXR
        # If has_cxr == 0, zero out image embedding
        image_emb = image_emb * has_cxr_mask.view(-1, 1).float()
        
        # 1. Project to common space (B, 256)
        img = F.relu(self.image_proj(image_emb)).unsqueeze(1) # (B, 1, 256)
        tab = F.relu(self.tabular_proj(tabular_emb)).unsqueeze(1)
        demo = F.relu(self.demo_proj(demo_emb)).unsqueeze(1)
        
        # 2. Apply Cross-Modal Attention
        
        # Path A: Image enhanced by Tabular context
        img_tab = img
        for layer in self.img_attn_tab:
            img_tab = layer(img_tab, tab)
            
        # Path B: Image enhanced by Demographic context
        img_demo = img
        for layer in self.img_attn_demo:
            img_demo = layer(img_demo, demo)
            
        # Path C: Tabular enhanced by Image context
        tab_img = tab
        for layer in self.tab_attn_img:
            tab_img = layer(tab_img, img)
            
        # 3. Concatenate and Aggregate
        # (B, 1, 256) -> (B, 256)
        fused = torch.cat([img_tab.squeeze(1), 
                           img_demo.squeeze(1), 
                           tab_img.squeeze(1)], dim=-1) # (B, 768)
        
        unified_rep = self.aggregator(fused) # (B, 512)
        return unified_rep

if __name__ == "__main__":
    fusion = CrossModalAttentionFusion()
    img_e = torch.randn(2, 256)
    tab_e = torch.randn(2, 128)
    demo_e = torch.randn(2, 64)
    mask = torch.tensor([1, 0]) # First sample has CXR, second doesn't
    
    out = fusion(img_e, tab_e, demo_e, mask)
    print(f"Unified patient representation shape: {out.shape}") # (2, 512)
