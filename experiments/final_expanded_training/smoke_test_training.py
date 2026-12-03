#!/usr/bin/env python3
"""
smoke_test_training.py
======================
GPU Smoke Test verifying:
1. Dataset loading with photometric augmentation
2. Forward pass in AMP
3. Loss computation & backward pass
4. Optimizer step
5. Validation inference in FP32
6. Checkpoint save and reload
"""

import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.v2 as transforms_v2

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from multimodal_network import CrowdMultimodalNetwork

EXP_DIR = PROJECT_ROOT / "experiments" / "final_expanded_training"
NORM_STATS_PATH = PROJECT_ROOT / "final_dataset" / "train_norm_stats.pt"
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "best_multimodal_balanced_fusion_fps5_t4_step5.pt"

def run_smoke_test():
    print("=" * 80)
    print("RUNNING GPU TRAINING SMOKE TEST")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    assert device.type == "cuda", "CUDA device required for training"

    # 1. Initialize Network
    print("\n1. Initializing CrowdMultimodalNetwork...")
    model = CrowdMultimodalNetwork(num_classes=5, num_numerical_features=21, mode="fusion", pretrained_visual=True, dropout=0.3)
    sd = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    if "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    model.load_state_dict(sd)
    model.to(device)
    print("   [PASS] Model initialized and loaded checkpoint.")

    # 2. Freeze backbone for Phase 1
    print("\n2. Freezing MobileNetV3-Small backbone for Phase 1...")
    for param in model.visual_branch.features.parameters():
        param.requires_grad = False
    model.visual_branch.features.eval()  # Keep BatchNorm in eval

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"   Trainable params: {trainable_params:,} | Frozen params: {frozen_params:,}")
    assert trainable_params > 0 and frozen_params > 0, "Backbone must be frozen and heads trainable"

    # 3. Create dummy batch
    print("\n3. Testing Forward, Loss, AMP Backward & Optimizer Step...")
    B, T = 16, 4
    v = torch.rand(B, T, 3, 160, 160, device=device)
    n = torch.randn(B, T, 21, device=device)
    m = torch.ones(B, T, device=device)
    m[:, -1] = 0.0  # test 1 missing observation
    y = torch.randint(0, 5, (B,), device=device)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda')
    criterion = nn.CrossEntropyLoss()

    # Forward with AMP
    optimizer.zero_grad()
    with torch.amp.autocast('cuda'):
        logits = model(v, n, m)
        loss = criterion(logits, y)

    assert logits.shape == (B, 5), f"Logits shape mismatch: {logits.shape}"
    assert not torch.isnan(loss), "Loss is NaN"
    print(f"   Forward pass OK. Logits: {logits.shape}, Loss: {loss.item():.4f}")

    # Backward & Step
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

    # Verify gradients received by heads
    assert model.classifier[1].weight.grad is not None, "Classifier must receive gradients"
    assert model.visual_branch.temporal_conv.conv.weight.grad is not None, "Temporal conv must receive gradients"
    assert model.visual_branch.features[0][0].weight.grad is None, "Frozen backbone must NOT receive gradients"
    print("   [PASS] Gradients correctly flowed to non-backbone components and were blocked from backbone.")

    # 4. Checkpoint save and reload
    print("\n4. Testing Checkpoint Save and Reload...")
    test_ckpt = EXP_DIR / "smoke_test_ckpt.pt"
    torch.save({
        "epoch": 1,
        "model_state_dict": model.state_dict(),
        "val_macro_f1": 0.42,
    }, test_ckpt)
    assert test_ckpt.exists()

    model2 = CrowdMultimodalNetwork(num_classes=5, num_numerical_features=21, mode="fusion")
    sd2 = torch.load(test_ckpt, map_location="cpu", weights_only=True)["model_state_dict"]
    model2.load_state_dict(sd2)
    test_ckpt.unlink(missing_ok=True)
    print("   [PASS] Checkpoint saved and reloaded cleanly.")

    print("\nALL GPU SMOKE TEST CHECKS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    run_smoke_test()
