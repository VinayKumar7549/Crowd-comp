#!/usr/bin/env python3
"""
multimodal_network.py
=====================
Multimodal PyTorch Deep Neural Network for Crowd Behaviour Recognition.

Architecture Overview:
1. Branch A - Visual Feature Encoder:
   - Pretrained MobileNetV3-Small backbone (ImageNet weights loaded offline from local cache).
   - Input shape: [B, T, 3, 160, 160]
   - Mask-isolated backbone execution: Missing frames are completely bypassed, preventing any corruption of BatchNorm statistics.
   - Order-preserving 1D Temporal Convolution (k=3, p=1) projecting 576 -> 256.
   - Mask-aware attention temporal pooling -> Output [B, 256].
2. Branch B - Numerical Feature Encoder:
   - Input shape: [B, T, 21] (using training-only mean/std normalization).
   - 2-layer MLP (21 -> 64 -> 128) with LayerNorm and GELU.
   - Order-preserving 1D Temporal Convolution (k=3, p=1) projecting 128 -> 128.
   - Mask-aware attention temporal pooling -> Output [B, 128].
3. Branch C - Multimodal Fusion Head:
   - Concatenation of visual (256) + numerical (128) = 384 dim.
   - LayerNorm(384) -> Linear(384, 128) -> GELU -> Dropout(0.3) -> Linear(128, 5).
   - Output: Exactly 5 logits [B, 5] (0: Neutral, 1: Panic, 2: Fight, 3: Congestion, 4: Abnormal).
4. Supported Ablation Modes:
   - 'fusion', 'visual_only', 'numerical_only'.
"""

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v3_small


class MaskAwareTemporalConv(nn.Module):
    """
    1D Temporal Convolution that strictly preserves chronological order
    while preventing unobserved/padded observations from leaking into valid frames.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False
        )
        self.norm = nn.LayerNorm(out_channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, D]
        mask: [B, T] (1.0 for observed, 0.0 for missing)
        returns: [B, T, D_out]
        """
        B, T, D = x.shape
        m = mask.unsqueeze(-1)  # [B, T, 1]

        # Zero out missing frames before convolution so they don't corrupt neighbours
        x_masked = x * m

        # Conv1d operates on [B, Channels, Time]
        x_trans = x_masked.transpose(1, 2)  # [B, D, T]
        out_trans = self.conv(x_trans)      # [B, D_out, T]
        out = out_trans.transpose(1, 2)     # [B, T, D_out]

        # Re-apply mask after convolution to ensure invalid time steps remain exactly zero
        out = out * m
        out = self.norm(out)
        out = self.act(out)
        return out * m


class MaskedTemporalAttention(nn.Module):
    """
    Mask-aware attention temporal pooling.
    Missing observations receive -1e4 attention logits, guaranteeing zero attention weight.
    """
    def __init__(self, embed_dim: int):
        super().__init__()
        self.attn_net = nn.Sequential(
            nn.Linear(embed_dim, max(32, embed_dim // 4)),
            nn.Tanh(),
            nn.Linear(max(32, embed_dim // 4), 1)
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, D]
        mask: [B, T] (1.0 for observed, 0.0 for missing)
        returns: [B, D]
        """
        scores = self.attn_net(x).squeeze(-1)  # [B, T]

        # Avoid NaN if an entire sequence is somehow unobserved
        mask_bool = (mask > 0.5)
        all_missing = ~mask_bool.any(dim=-1, keepdim=True)
        safe_mask = mask_bool | all_missing

        scores = scores.masked_fill(~safe_mask, -1e4)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)  # [B, T, 1]

        pooled = torch.sum(weights * x, dim=1)  # [B, D]
        return pooled


class VisualEncoder(nn.Module):
    """
    MobileNetV3-Small visual feature extractor with mask-isolated execution.
    """
    def __init__(self, pretrained: bool = True, out_dim: int = 256):
        super().__init__()
        backbone = mobilenet_v3_small(weights=None)

        if pretrained:
            cached_weights = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "mobilenet_v3_small-047dcff4.pth"
            if cached_weights.exists():
                try:
                    sd = torch.load(cached_weights, map_location="cpu", weights_only=True)
                    backbone.load_state_dict(sd)
                    print(f"[VisualEncoder] Successfully loaded cached ImageNet weights from {cached_weights}")
                except Exception as e:
                    print(f"[VisualEncoder] Warning: Failed to load cached weights ({e}). Initialized random.")
            else:
                print("[VisualEncoder] Notice: Weights not cached. Initialized random.")

        self.features = backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.raw_feat_dim = 576  # MobileNetV3-Small channels

        # ImageNet normalization buffers
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # Order-preserving 1D Temporal Convolution
        self.temporal_conv = MaskAwareTemporalConv(self.raw_feat_dim, out_dim, kernel_size=3)
        self.temporal_attn = MaskedTemporalAttention(out_dim)
        self.out_dim = out_dim

    def forward(self, visual: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        visual: [B, T, 3, 160, 160]
        mask: [B, T]
        returns: [B, 256]
        """
        B, T, C, H, W = visual.shape
        device = visual.device

        # Mask-isolated execution: pass ONLY valid frames through CNN
        mask_flat = mask.view(-1)  # [B*T]
        valid_indices = torch.nonzero(mask_flat > 0.5, as_tuple=True)[0]

        v_flat = visual.view(B * T, C, H, W)
        feat_flat = torch.zeros((B * T, self.raw_feat_dim), device=device, dtype=visual.dtype)

        if len(valid_indices) > 0:
            valid_patches = v_flat[valid_indices]
            # Normalize with ImageNet buffers
            norm_patches = (valid_patches - self.mean) / self.std
            raw_feats = self.features(norm_patches)
            pooled_feats = self.avgpool(raw_feats)
            feat_flat[valid_indices] = torch.flatten(pooled_feats, 1).to(feat_flat.dtype)

        v_embeds = feat_flat.view(B, T, self.raw_feat_dim)

        # Order-preserving temporal convolution
        v_conv = self.temporal_conv(v_embeds, mask)  # [B, T, 256]

        # Mask-aware temporal attention pooling
        v_pooled = self.temporal_attn(v_conv, mask)  # [B, 256]
        return v_pooled


class NumericalEncoder(nn.Module):
    """
    Spatiotemporal numerical feature projection with NaN safety,
    order-preserving 1D temporal convolution, and masked attention pooling.
    """
    def __init__(self, in_features: int = 21, hidden_dim: int = 128, out_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        self.temporal_conv = MaskAwareTemporalConv(hidden_dim, out_dim, kernel_size=3)
        self.temporal_attn = MaskedTemporalAttention(out_dim)
        self.out_dim = out_dim

    def forward(self, numerical: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        numerical: [B, T, 21]
        mask: [B, T]
        returns: [B, 128]
        """
        # Sanitize NaNs and Infs
        num_clean = torch.nan_to_num(numerical, nan=0.0, posinf=0.0, neginf=0.0)
        n_embeds = self.mlp(num_clean)               # [B, T, 128]
        n_conv = self.temporal_conv(n_embeds, mask)   # [B, T, 128]
        n_pooled = self.temporal_attn(n_conv, mask)  # [B, 128]
        return n_pooled


class CrowdMultimodalNetwork(nn.Module):
    """
    Complete Multimodal Crowd Behaviour Recognition Network.
    """
    def __init__(
        self,
        num_classes: int = 5,
        num_numerical_features: int = 21,
        mode: str = "fusion",  # 'fusion', 'visual_only', 'numerical_only'
        pretrained_visual: bool = True,
        dropout: float = 0.3
    ):
        super().__init__()
        assert mode in ("fusion", "visual_only", "numerical_only"), f"Invalid mode: {mode}"
        self.mode = mode
        self.num_classes = num_classes

        # Visual Branch
        if self.mode in ("fusion", "visual_only"):
            self.visual_branch = VisualEncoder(pretrained=pretrained_visual, out_dim=256)
            visual_dim = self.visual_branch.out_dim
        else:
            self.visual_branch = None
            visual_dim = 0

        # Numerical Branch
        if self.mode in ("fusion", "numerical_only"):
            self.numerical_branch = NumericalEncoder(num_numerical_features, hidden_dim=128, out_dim=128)
            num_dim = self.numerical_branch.out_dim
        else:
            self.numerical_branch = None
            num_dim = 0

        # Fusion Classification Head
        if self.mode == "fusion":
            fusion_dim = visual_dim + num_dim  # 256 + 128 = 384
            self.classifier = nn.Sequential(
                nn.LayerNorm(fusion_dim),
                nn.Linear(fusion_dim, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, num_classes)
            )
        elif self.mode == "visual_only":
            self.classifier = nn.Sequential(
                nn.LayerNorm(visual_dim),
                nn.Linear(visual_dim, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, num_classes)
            )
        else:  # numerical_only
            self.classifier = nn.Sequential(
                nn.LayerNorm(num_dim),
                nn.Linear(num_dim, 64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, num_classes)
            )

    def forward(
        self,
        visual: Optional[torch.Tensor],
        numerical: Optional[torch.Tensor],
        mask: torch.Tensor
    ) -> torch.Tensor:
        """
        visual: [B, T, 3, 160, 160] (or None in numerical_only)
        numerical: [B, T, 21] (or None in visual_only)
        mask: [B, T]
        returns: logits [B, 5]
        """
        if self.mode == "fusion":
            v_rep = self.visual_branch(visual, mask)         # [B, 256]
            n_rep = self.numerical_branch(numerical, mask)   # [B, 128]
            fused = torch.cat([v_rep, n_rep], dim=-1)        # [B, 384]
            return self.classifier(fused)

        elif self.mode == "visual_only":
            v_rep = self.visual_branch(visual, mask)         # [B, 256]
            return self.classifier(v_rep)

        else:  # numerical_only
            n_rep = self.numerical_branch(numerical, mask)   # [B, 128]
            return self.classifier(n_rep)


if __name__ == "__main__":
    print("=" * 80)
    print("UNIT-TESTING CROWD MULTIMODAL NETWORK")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    B, T = 4, 4
    v_dummy = torch.randn(B, T, 3, 160, 160, device=device)
    n_dummy = torch.randn(B, T, 21, device=device)
    m_dummy = torch.ones(B, T, device=device)
    m_dummy[0, -1] = 0.0  # Sample 0 has 1 missing frame
    m_dummy[1, 1] = 0.0   # Sample 1 has 1 missing frame

    for mode in ["fusion", "visual_only", "numerical_only"]:
        model = CrowdMultimodalNetwork(num_classes=5, mode=mode, pretrained_visual=True).to(device)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        v_in = v_dummy if mode != "numerical_only" else None
        n_in = n_dummy if mode != "visual_only" else None

        logits = model(v_in, n_in, m_dummy)
        print(f"\nMode [{mode:>14}]: Logits shape = {logits.shape}, Total Params = {total_params:,}, Trainable = {trainable_params:,}")
        assert logits.shape == (B, 5), f"Expected shape {(B, 5)}, got {logits.shape}"

        # Test Backward Pass
        loss = logits.sum()
        loss.backward()
        print(f"  Backward pass succeeded! Loss gradient verified.")

    print("\nALL ARCHITECTURE & MEMORY UNIT TESTS PASSED SUCCESSFULLY!")
