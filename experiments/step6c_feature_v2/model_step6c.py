#!/usr/bin/env python3
"""
Phase 6C Model: X3D-XS + 26-D V2 NumericalEncoder + Adaptive GMU + Auxiliary Numerical Head
============================================================================================
Isolated under experiments/step6c_feature_v2/.
- Uses 26 V2 numerical features (fixed small_group dyad units + 5 local neighborhood context features).
- Adds an auxiliary numerical classification head (128 -> 64 -> 5) supervised with 0.30 * FocalLoss
  during training so NumericalEncoder learns standalone crowd behaviour discrimination.
"""

from pathlib import Path
import sys
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from multimodal_network import NumericalEncoder
from experiments.step2_3dcnn_backbone.model_step2_3dcnn import X3DXSVisualEncoder
from experiments.step4_generalization_fix.model_step4 import AdaptiveMultimodalFusionStep4


class CrowdMultimodalStep6C(nn.Module):
    def __init__(
        self,
        num_classes: int = 5,
        num_numerical_features: int = 26,
        pretrained_visual: bool = True,
        visual_dropout: float = 0.30,
        head_dropout: float = 0.30,
        fusion_dim: int = 256,
        modality_drop_p: float = 0.10,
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
        # Auxiliary numerical head prevents numerical branch atrophy
        self.num_classifier = nn.Sequential(
            nn.LayerNorm(self.numerical_branch.out_dim),
            nn.Linear(self.numerical_branch.out_dim, 64),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(64, num_classes),
        )

    def forward(
        self,
        visual: torch.Tensor | None,
        numerical: torch.Tensor | None,
        mask: torch.Tensor,
        return_gates: bool = False,
        return_aux: bool = False,
    ):
        if visual is None:
            b = numerical.size(0)
            h_vis = torch.zeros((b, self.visual_branch.out_dim), device=numerical.device, dtype=numerical.dtype)
        else:
            h_vis = self.visual_branch(visual, mask)

        if numerical is None:
            b = visual.size(0)
            h_num = torch.zeros((b, self.numerical_branch.out_dim), device=visual.device, dtype=visual.dtype)
        else:
            h_num = self.numerical_branch(numerical, mask)

        h_fused, alpha, g = self.adaptive_fusion(h_vis, h_num)
        logits = self.classifier(h_fused)

        if return_aux:
            num_logits = self.num_classifier(h_num)
            if return_gates:
                return logits, num_logits, alpha, g
            return logits, num_logits
        if return_gates:
            return logits, alpha, g
        return logits
