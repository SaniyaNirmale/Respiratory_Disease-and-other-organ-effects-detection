"""
src/models/image_encoder.py
===========================
Customized ResNet-50 image encoder for multimodal respiratory health analysis.
Features:
- Asymmetric initial convolutions (7x7, 1x7, 7x1)
- SE (Squeeze-and-Excitation) and CBAM attention blocks
- Multi-scale feature map tracking
- 2-stage training support (freeze/unfreeze)
- 256-dimensional embedding projection
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet50_Weights
import logging

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

# ---------------------------------------------------------------------------
# Attention Blocks
# ---------------------------------------------------------------------------

class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation block.
    Formula: s = sigmoid(W2 * ReLU(W1 * z))
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module.
    Combines Channel and Spatial attention.
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        # 1. Channel Attention
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid_channel = nn.Sigmoid()
        
        # 2. Spatial Attention
        self.conv_spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid_spatial = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Channel Attention
        avg_out = self.shared_mlp(self.avg_pool(x))
        max_out = self.shared_mlp(self.max_pool(x))
        channel_att = self.sigmoid_channel(avg_out + max_out)
        x = x * channel_att
        
        # Spatial Attention
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_in = torch.cat([avg_out, max_out], dim=1)
        spatial_att = self.sigmoid_spatial(self.conv_spatial(spatial_in))
        
        return x * spatial_att

# ---------------------------------------------------------------------------
# Initial Asymmetric Convolution
# ---------------------------------------------------------------------------

class AsymmetricConv1(nn.Module):
    """
    Replaces standard ResNet Conv1 with parallel asymmetric kernels.
    """
    def __init__(self, in_channels: int = 3, out_channels: int = 64):
        super().__init__()
        # Standard 7x7
        self.conv7x7 = nn.Conv2d(in_channels, out_channels, kernel_size=7, stride=2, padding=3, bias=False)
        # Asymmetric 1x7
        self.conv1x7 = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 7), stride=2, padding=(0, 3), bias=False)
        # Asymmetric 7x1
        self.conv7x1 = nn.Conv2d(in_channels, out_channels, kernel_size=(7, 1), stride=2, padding=(3, 0), bias=False)
        
        # Reduce concatenated channels (192 -> 64)
        self.reduction = nn.Conv2d(out_channels * 3, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        o1 = self.conv7x7(x)
        o2 = self.conv1x7(x)
        o3 = self.conv7x1(x)
        
        # Handle potential 1-pixel mismatches due to stride/padding of asymmetric kernels
        target_size = o1.shape[2:]
        if o2.shape[2:] != target_size:
            o2 = nn.functional.interpolate(o2, size=target_size, mode='bilinear', align_corners=False)
        if o3.shape[2:] != target_size:
            o3 = nn.functional.interpolate(o3, size=target_size, mode='bilinear', align_corners=False)
            
        out = torch.cat([o1, o2, o3], dim=1)
        out = self.reduction(out)
        out = self.bn(out)
        return self.relu(out)

# ---------------------------------------------------------------------------
# Modified ResNet-50
# ---------------------------------------------------------------------------

class ModifiedResNet50(nn.Module):
    """
    Advanced ResNet-50 with Asymmetric Convs, SE/CBAM Attention, 
    and Multi-scale support.
    """
    def __init__(self, embedding_dim: int = 256, freeze_backbone: bool = False):
        super().__init__()
        
        # 1. Load Pretrained ResNet-50
        base = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        
        # 2. Replace Conv1
        self.conv1 = AsymmetricConv1(3, 64)
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        
        # 3. Stages with Attention
        self.layer1 = nn.Sequential(base.layer1, SEBlock(256), CBAM(256))
        self.layer2 = nn.Sequential(base.layer2, SEBlock(512), CBAM(512))
        self.layer3 = nn.Sequential(base.layer3, SEBlock(1024), CBAM(1024))
        self.layer4 = nn.Sequential(base.layer4, SEBlock(2048), CBAM(2048))
        
        # 4. Global Pool
        self.avgpool = base.avgpool
        
        # 5. Projection MLP
        self.projection = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, embedding_dim)
        )
        
        # For multi-scale tracking
        self.feature_maps = {}

        if freeze_backbone:
            self.freeze_backbone()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Stage 0: Initial layers
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # Stage 1 (Conv2_x)
        x = self.layer1(x)
        self.feature_maps['conv2'] = x
        
        # Stage 2 (Conv3_x)
        x = self.layer2(x)
        self.feature_maps['conv3'] = x
        
        # Stage 3 (Conv4_x)
        x = self.layer3(x)
        self.feature_maps['conv4'] = x
        
        # Stage 4 (Conv5_x)
        x = self.layer4(x)
        self.feature_maps['conv5'] = x
        
        # Global Pool & Projection
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.projection(x)
        
        return x

    def freeze_backbone(self):
        """Freeze all layers except layer4 and projection MLP."""
        for name, param in self.named_parameters():
            if 'layer4' in name or 'projection' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
        logger.info("Backbone frozen (except Layer4 and Projection MLP).")

    def unfreeze_backbone(self):
        """Unfreeze all layers for fine-tuning."""
        for param in self.parameters():
            param.requires_grad = True
        logger.info("Backbone fully unfrozen.")

# Alias for compatibility if needed
CXRImageEncoder = ModifiedResNet50

if __name__ == "__main__":
    from config import IMAGE_SIZE
    model = ModifiedResNet50(embedding_dim=256)
    dummy = torch.randn(2, 3, 224, 224)
    out = model(dummy)
    print(f"Embedding shape: {out.shape}") # (2, 256)
    print(f"Tracked feature maps: {list(model.feature_maps.keys())}")
    
    model.freeze_backbone()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters (frozen): {trainable}")
    
    model.unfreeze_backbone()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters (unfrozen): {trainable}")
