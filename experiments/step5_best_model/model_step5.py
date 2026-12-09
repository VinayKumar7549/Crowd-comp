#!/usr/bin/env python3
"""
Step 5 Model: Best-of-Both-Worlds Standalone X3D-XS + Adaptive GMU + Gentle Modality Dropout
=============================================================================================
Isolated under experiments/step5_best_model/.
Combines Step 2's clean visual/fight precision with Step 4's gentle kinematic forcing:
  - head_dropout = 0.30 (instead of 0.45)
  - modality_drop_p = 0.10 (instead of 0.20)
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


class CrowdMultimodalStep5(nn.Module):
    def __init__(
        self,
        num_classes: int = 5,
        num_numerical_features: int = 21,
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
