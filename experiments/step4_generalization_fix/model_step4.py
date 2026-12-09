#!/usr/bin/env python3
"""
Step 4 Model: X3D-XS + Adaptive GMU & Modality Attention + Training Modality Dropout
======================================================================================
Isolated under experiments/step4_generalization_fix/.
Identical parameter/state_dict structure to CrowdMultimodalAdaptiveX3DXS (Step 3),
with:
  - Modality dropout (p=0.20 during training only) dropping visual stream h_vis so
    the 21-D numerical kinematic branch learns standalone Crowd/Congestion cues.
  - Higher classifier head dropout (0.45) to curb training background memorization.
"""

from pathlib import Path
import sys
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from multimodal_network import NumericalEncoder
from experiments.step2_3dcnn_backbone.model_step2_3dcnn import X3DXSVisualEncoder


class AdaptiveMultimodalFusionStep4(nn.Module):
    def __init__(
        self,
        vis_dim: int = 256,
        num_dim: int = 128,
        fusion_dim: int = 256,
        modality_drop_p: float = 0.20,
    ):
        super().__init__()
        joint_dim = vis_dim + num_dim
        self.modality_drop_p = modality_drop_p

        self.W_v = nn.Linear(vis_dim, fusion_dim)
        self.W_n = nn.Linear(num_dim, fusion_dim)
        self.W_g = nn.Linear(joint_dim, fusion_dim)
        self.W_alpha = nn.Linear(joint_dim, 2)
        self.fusion_norm = nn.LayerNorm(fusion_dim)

    def forward(self, h_vis: torch.Tensor, h_num: torch.Tensor):
        b = h_vis.size(0)
        if self.training and self.modality_drop_p > 0.0:
            # Drop visual modality for ~20% of training samples so numerical branch must carry prediction
            keep_vis = (torch.rand((b, 1), device=h_vis.device) >= self.modality_drop_p).to(h_vis.dtype)
        else:
            keep_vis = None

        h_vis_eff = h_vis * keep_vis if keep_vis is not None else h_vis
        v_proj = torch.tanh(self.W_v(h_vis_eff))
        if keep_vis is not None:
            v_proj = v_proj * keep_vis
        n_proj = torch.tanh(self.W_n(h_num))

        joint = torch.cat([h_vis_eff, h_num], dim=-1)
        g = torch.sigmoid(self.W_g(joint))
        if keep_vis is not None:
            # Force GMU gate to rely solely on numerical branch when visual is dropped
            g = g * keep_vis
        h_gmu = g * v_proj + (1.0 - g) * n_proj

        alpha = torch.softmax(self.W_alpha(joint), dim=-1)
        if keep_vis is not None:
            # Force alpha = [0, 1] on visual-dropped samples
            forced = torch.cat([torch.zeros_like(keep_vis), torch.ones_like(keep_vis)], dim=-1)
            alpha = alpha * keep_vis + forced * (1.0 - keep_vis)

        h_attn = alpha[:, 0:1] * v_proj + alpha[:, 1:2] * n_proj
        h_fused = self.fusion_norm(h_gmu + h_attn)
        return h_fused, alpha, g


class CrowdMultimodalStep4(nn.Module):
    def __init__(
        self,
        num_classes: int = 5,
        num_numerical_features: int = 21,
        pretrained_visual: bool = True,
        visual_dropout: float = 0.3,
        head_dropout: float = 0.45,
        fusion_dim: int = 256,
        modality_drop_p: float = 0.20,
    ):
        super().__init__()
        self.visual_branch = X3DXSVisualEncoder(pretrained=pretrained_visual, out_dim=256, dropout=visual_dropout)
        self.numerical_branch = NumericalEncoder(num_numerical_features, hidden_dim=128, out_dim=128)
        self.adaptive_fusion = AdaptiveMultimodalFusionStep4(
            vis_dim=self.visual_branch.out_dim,
            num_dim=self.numerical_branch.out_dim,
            fusion_dim=fusion_dim,
            modality_drop_p=modality_drop_p,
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
