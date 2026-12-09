#!/usr/bin/env python3
"""
Step 2 Model: Pretrained X3D-XS (CVPR 2020 3D CNN) + Numerical MLP Concatenation
================================================================================
Isolated under experiments/step2_3dcnn_backbone/.
- Replaces MobileNetV3-Small + 1D visual temporal conv/attn with Kinetics-400
  pretrained X3D-XS spatiotemporal 3D CNN.
- Preserves the exact NumericalEncoder (21 -> 64 -> 128 + temporal conv + masked attn)
  and the exact concatenation fusion head (384 -> 128 -> 5) from multimodal_network.py.
"""

from pathlib import Path
import sys
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from multimodal_network import NumericalEncoder


def load_pretrained_x3d_xs(pretrained: bool = True) -> nn.Module:
    """Loads official Kinetics-400 pretrained X3D-XS via PyTorch Hub (cached local fallback)."""
    hub_dir = Path.home() / ".cache" / "torch" / "hub" / "facebookresearch_pytorchvideo_main"
    try:
        if hub_dir.exists():
            return torch.hub.load(str(hub_dir), "x3d_xs", source="local", pretrained=pretrained)
    except Exception:
        pass
    return torch.hub.load("facebookresearch/pytorchvideo", "x3d_xs", pretrained=pretrained)


class X3DXSVisualEncoder(nn.Module):
    """
    Kinetics-400 pretrained X3D-XS visual encoder.
    Input:
      visual: [B, T, 3, 160, 160] RGB in [0, 1]
      mask:   [B, T] validity mask in {0, 1}
    Output:
      h_vis:  [B, 256]
    """
    def __init__(self, pretrained: bool = True, out_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        backbone = load_pretrained_x3d_xs(pretrained=pretrained)
        # Keep blocks[0..4] (stem + 4 ResStages) and blocks[5].pool (ProjectedPool -> 2048-D)
        # Remove blocks[5].proj (400-class Kinetics linear classifier)
        self.stem_and_stages = nn.ModuleList([backbone.blocks[i] for i in range(5)])
        self.temporal_pool = backbone.blocks[5].pool  # outputs [B, 2048, 1, 1, 1]

        self.visual_proj = nn.Sequential(
            nn.Linear(2048, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.out_dim = out_dim

        # Kinetics-400 normalization constants for [0, 1] RGB
        self.register_buffer("kinetics_mean", torch.tensor([0.45, 0.45, 0.45]).view(1, 3, 1, 1, 1))
        self.register_buffer("kinetics_std", torch.tensor([0.225, 0.225, 0.225]).view(1, 3, 1, 1, 1))

    def freeze_early_stages(self):
        """Phase 1: Freeze blocks[0..3]; keep blocks[4] and temporal_pool trainable."""
        for idx in range(4):
            for p in self.stem_and_stages[idx].parameters():
                p.requires_grad = False
            self.stem_and_stages[idx].eval()
        for p in self.stem_and_stages[4].parameters():
            p.requires_grad = True
        for p in self.temporal_pool.parameters():
            p.requires_grad = True

    def unfreeze_all_stages(self):
        """Phase 2: Unfreeze full X3D-XS backbone."""
        for block in self.stem_and_stages:
            for p in block.parameters():
                p.requires_grad = True
        for p in self.temporal_pool.parameters():
            p.requires_grad = True

    def set_train_mode(self, phase1: bool):
        if phase1:
            for idx in range(4):
                self.stem_and_stages[idx].eval()
            self.stem_and_stages[4].train()
            self.temporal_pool.train()
        else:
            for block in self.stem_and_stages:
                block.train()
            self.temporal_pool.train()
        self.visual_proj.train()

    def backbone_parameters(self):
        params = []
        for block in self.stem_and_stages:
            params.extend(p for p in block.parameters() if p.requires_grad)
        params.extend(p for p in self.temporal_pool.parameters() if p.requires_grad)
        return params

    def forward(self, visual: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = visual.shape
        # Reorder [B, T, C, H, W] -> [B, C, T, H, W]
        x = visual.permute(0, 2, 1, 3, 4)
        x = (x - self.kinetics_mean) / self.kinetics_std
        # Zero out masked padding frames before feeding into 3D convolutions
        x = x * mask.view(b, 1, t, 1, 1)

        for block in self.stem_and_stages:
            x = block(x)
        pooled = self.temporal_pool(x).flatten(1)  # [B, 2048]
        return self.visual_proj(pooled)            # [B, 256]


class CrowdMultimodalX3DXS(nn.Module):
    """
    Step 2 Multimodal Network:
    - Visual Branch: Pretrained X3D-XS (256-D)
    - Numerical Branch: Exact NumericalEncoder from multimodal_network.py (128-D)
    - Fusion Head: Simple concatenation [h_vis; h_num] -> LayerNorm -> Linear(384,128) -> GELU -> Dropout -> Linear(128,5)
    """
    def __init__(
        self,
        num_classes: int = 5,
        num_numerical_features: int = 21,
        pretrained_visual: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.visual_branch = X3DXSVisualEncoder(pretrained=pretrained_visual, out_dim=256, dropout=dropout)
        self.numerical_branch = NumericalEncoder(num_numerical_features, hidden_dim=128, out_dim=128)

        fusion_dim = self.visual_branch.out_dim + self.numerical_branch.out_dim  # 256 + 128 = 384
        self.classifier = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, visual: torch.Tensor, numerical: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h_vis = self.visual_branch(visual, mask)
        h_num = self.numerical_branch(numerical, mask)
        fused = torch.cat([h_vis, h_num], dim=-1)
        return self.classifier(fused)
