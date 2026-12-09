#!/usr/bin/env python3
"""
Step 3 Model: X3D-XS 3D CNN + Numerical MLP + Adaptive Multimodal Fusion (GMU + Modality Attention)
===================================================================================================
Isolated under experiments/step3_adaptive_fusion/.
- Reuses X3DXSVisualEncoder (256-D) from Step 2 and NumericalEncoder (128-D) from multimodal_network.py.
- Replaces static concatenation with:
    1) Shared Semantic Projection (D = 256, tanh)
    2) Gated Multimodal Unit (GMU, Arevalo et al., ICLR 2017)
    3) 2-Modality Softmax Importance Attention [alpha_vis, alpha_num]
    4) Residual LayerNorm fusion + Classifier Head (256 -> 128 -> 5)
"""

from pathlib import Path
import sys
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from multimodal_network import NumericalEncoder
from experiments.step2_3dcnn_backbone.model_step2_3dcnn import X3DXSVisualEncoder


class AdaptiveMultimodalFusion(nn.Module):
    """
    Combines Gated Multimodal Unit (GMU) feature-wise gating with scalar
    modality-level softmax importance attention [alpha_vis, alpha_num].
    """
    def __init__(self, vis_dim: int = 256, num_dim: int = 128, fusion_dim: int = 256):
        super().__init__()
        joint_dim = vis_dim + num_dim  # 384

        # 1. Shared Semantic Projection (D = 256)
        self.W_v = nn.Linear(vis_dim, fusion_dim)
        self.W_n = nn.Linear(num_dim, fusion_dim)

        # 2. GMU per-dimension gate
        self.W_g = nn.Linear(joint_dim, fusion_dim)

        # 3. 2-Modality Softmax Importance Attention (temperature = 1.0)
        self.W_alpha = nn.Linear(joint_dim, 2)

        self.fusion_norm = nn.LayerNorm(fusion_dim)

    def forward(self, h_vis: torch.Tensor, h_num: torch.Tensor):
        v_proj = torch.tanh(self.W_v(h_vis))  # [B, 256]
        n_proj = torch.tanh(self.W_n(h_num))  # [B, 256]

        joint = torch.cat([h_vis, h_num], dim=-1)  # [B, 384]

        # Per-dimension GMU gate
        g = torch.sigmoid(self.W_g(joint))  # [B, 256]
        h_gmu = g * v_proj + (1.0 - g) * n_proj

        # Scalar modality importance weights [alpha_vis, alpha_num]
        alpha = torch.softmax(self.W_alpha(joint), dim=-1)  # [B, 2]
        alpha_vis = alpha[:, 0:1]
        alpha_num = alpha[:, 1:2]
        h_attn = alpha_vis * v_proj + alpha_num * n_proj

        h_fused = self.fusion_norm(h_gmu + h_attn)  # [B, 256]
        return h_fused, alpha, g


class CrowdMultimodalAdaptiveX3DXS(nn.Module):
    """
    Step 3 Multimodal Network:
    - Visual Branch: Pretrained X3D-XS (256-D)
    - Numerical Branch: Exact NumericalEncoder (128-D)
    - Fusion: AdaptiveMultimodalFusion (GMU + Modality Attention -> 256-D)
    - Classifier: LayerNorm(256) -> Linear(256, 128) -> GELU -> Dropout(0.35) -> Linear(128, 5)
    """
    def __init__(
        self,
        num_classes: int = 5,
        num_numerical_features: int = 21,
        pretrained_visual: bool = True,
        visual_dropout: float = 0.3,
        head_dropout: float = 0.35,
        fusion_dim: int = 256,
    ):
        super().__init__()
        self.visual_branch = X3DXSVisualEncoder(pretrained=pretrained_visual, out_dim=256, dropout=visual_dropout)
        self.numerical_branch = NumericalEncoder(num_numerical_features, hidden_dim=128, out_dim=128)
        self.adaptive_fusion = AdaptiveMultimodalFusion(
            vis_dim=self.visual_branch.out_dim,
            num_dim=self.numerical_branch.out_dim,
            fusion_dim=fusion_dim,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, 128),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(128, num_classes),
        )

    def forward(
        self,
        visual: torch.Tensor,
        numerical: torch.Tensor,
        mask: torch.Tensor,
        return_gates: bool = False,
    ):
        h_vis = self.visual_branch(visual, mask)
        h_num = self.numerical_branch(numerical, mask)
        h_fused, alpha, g = self.adaptive_fusion(h_vis, h_num)
        logits = self.classifier(h_fused)
        if return_gates:
            return logits, alpha, g
        return logits
