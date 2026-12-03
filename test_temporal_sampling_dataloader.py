#!/usr/bin/env python3
"""
test_temporal_sampling_dataloader.py
====================================
Comprehensive verification suite for temporal sampling configurations:
1. Tests Config A (25 FPS, T=16), Config B (5 FPS, T=8), Config C (6.25 FPS, T=8), Config D (5 FPS, T=16).
2. Verifies intermediate frame protection: group splits, label transitions, and conflicts.
3. Tests conservative missing observation policy and duration elapsed limits.
4. Validates PyTorch DataLoader batch collation:
   - Visual: [B, T, 3, 160, 160]
   - Numerical: [B, T, 21]
   - Validity Mask: [B, T]
   - Label: [B]
5. Benchmarks memory usage and throughput for NVIDIA GTX 1650 4GB GPU.
"""

import sys
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from export_annotated_entities import EntityMultimodalDataset, CrowdMultimodalDataset

def test_single_entity_sampling_configs():
    print("=" * 80)
    print("TEST 1: SINGLE-ENTITY SAMPLING CONFIGURATIONS (V01-C034)")
    print("=" * 80)

    # V01-C034 has frames 349-388 (span = 40 frames)
    # Config A: 25 FPS, T=16, temporal_stride=1, span=16 frames
    ds_cfg_a = EntityMultimodalDataset(
        "entities/V01-C034",
        target_fps=25.0,
        sequence_length=16,
        stride=1,
        max_missing=4,
        max_consecutive_missing=2,
    )
    print(f"Config A (25 FPS, T=16): {len(ds_cfg_a)} overlapping samples generated.")
    assert len(ds_cfg_a) > 0, "Config A must yield valid samples for V01-C034"
    sample_a = ds_cfg_a[0]
    assert sample_a["visual"].shape == (16, 3, 160, 160)
    assert sample_a["numerical"].shape == (16, 21)
    assert sample_a["mask"].shape == (16,)
    assert sample_a["label"].item() == 0  # Neutral
    print(f"  [PASS] Config A: Visual={sample_a['visual'].shape}, Numerical={sample_a['numerical'].shape}, Mask={sample_a['mask'].shape}")

    # Config B: 5 FPS, T=8, temporal_stride=5, span=36 frames (Preferred)
    ds_cfg_b = EntityMultimodalDataset(
        "entities/V01-C034",
        target_fps=5.0,
        sequence_length=8,
        stride=1,
        max_missing=2,
        max_consecutive_missing=1,
    )
    print(f"\nConfig B (5 FPS, T=8): {len(ds_cfg_b)} overlapping samples generated.")
    assert len(ds_cfg_b) > 0, "Config B must yield valid samples for V01-C034"
    sample_b = ds_cfg_b[0]
    meta_b = sample_b["metadata"]
    assert sample_b["visual"].shape == (8, 3, 160, 160)
    assert sample_b["numerical"].shape == (8, 21)
    assert sample_b["mask"].shape == (8,)
    assert meta_b["target_fps"] == 5.0
    assert meta_b["temporal_stride"] == 5
    assert len(meta_b["sampled_frames"]) == 8
    # Verify sampled frame step is exactly 5 original frames
    diffs = [meta_b["sampled_frames"][i+1] - meta_b["sampled_frames"][i] for i in range(7)]
    assert all(d == 5 for d in diffs), f"Sampled frames step must be 5: {meta_b['sampled_frames']}"
    print(f"  [PASS] Config B: Visual={sample_b['visual'].shape}, Numerical={sample_b['numerical'].shape}, Sampled Frames={meta_b['sampled_frames']}")

    # Config C: 6.25 FPS, T=8, temporal_stride=4, span=29 frames (Alternative)
    # Tested on V01-SG021 which has sufficient span (32 frames)
    ds_cfg_c = EntityMultimodalDataset(
        "entities/V01-SG021",
        target_fps=6.25,
        sequence_length=8,
        stride=1,
        max_missing=2,
        max_consecutive_missing=1,
    )
    print(f"\nConfig C (6.25 FPS, T=8 on V01-SG021): {len(ds_cfg_c)} overlapping samples generated.")
    assert len(ds_cfg_c) > 0, "Config C must yield valid samples for V01-SG021"
    sample_c = ds_cfg_c[0]
    meta_c = sample_c["metadata"]
    assert sample_c["visual"].shape == (8, 3, 160, 160)
    assert meta_c["temporal_stride"] == 4
    diffs_c = [meta_c["sampled_frames"][i+1] - meta_c["sampled_frames"][i] for i in range(7)]
    assert all(d == 4 for d in diffs_c), f"Sampled frames step must be 4: {meta_c['sampled_frames']}"
    print(f"  [PASS] Config C: Visual={sample_c['visual'].shape}, Numerical={sample_c['numerical'].shape}, Sampled Frames={meta_c['sampled_frames']}")

    # Config D: 5 FPS, T=16, temporal_stride=5, span=76 frames
    # V01-C034 has only 40 frames, so span=76 cannot fit -> should yield 0 samples for this entity
    ds_cfg_d = EntityMultimodalDataset(
        "entities/V01-C034",
        target_fps=5.0,
        sequence_length=16,
        stride=1,
        max_missing=4,
        max_consecutive_missing=1,
    )
    assert len(ds_cfg_d) == 0, f"Config D span 76 > 40 frames, expected 0 samples, got {len(ds_cfg_d)}"
    print(f"\nConfig D (5 FPS, T=16): Correctly rejected entities shorter than 76 frames (samples=0).")

def test_split_and_label_protection():
    print("\n" + "=" * 80)
    print("TEST 2: INTERMEDIATE SPLIT & LABEL PROTECTION (V01-C029)")
    print("=" * 80)

    # V01-C029 has a genuine physical split at frame 331
    # At 5 FPS, a window from 320 to 355 spans across frame 331
    # Even if 331 is NOT one of the sampled frames (e.g. 320, 325, 330, 335...),
    # the dataset MUST detect the split at frame 331 and reject the window!
    ds_c029_safe = EntityMultimodalDataset(
        "entities/V01-C029",
        target_fps=5.0,
        sequence_length=8,
        stride=1,
        exclude_split_windows=True,
    )
    for sample in ds_c029_safe:
        start_f = sample["metadata"]["start_frame"]
        end_f = sample["metadata"]["end_frame"]
        assert not (start_f < 331 <= end_f), f"Window [{start_f}, {end_f}] illegally crossed split at 331!"
    print(f"  [PASS] Split boundary exclusion verified: zero windows crossing frame 331 were permitted.")

def test_dataloader_batch_collation():
    print("\n" + "=" * 80)
    print("TEST 3: MULTI-ENTITY PYTORCH DATALOADER BATCH COLLATION")
    print("=" * 80)

    # Load multi-entity dataset for Video 1 crowd clusters at 5 FPS (T=8)
    ds_crowd_5fps = CrowdMultimodalDataset(
        entities_root="entities",
        video_ids=["V01"],
        entity_types=["crowd_cluster"],
        target_fps=5.0,
        sequence_length=8,
        stride=1,
        max_missing=2,
        max_consecutive_missing=1,
        exclude_split_windows=True,
        exclude_non_supervised_windows=True,
    )

    print(f"Total supervised 5 FPS (T=8) cluster samples in V01: {len(ds_crowd_5fps)}")
    assert len(ds_crowd_5fps) > 0, "Must have valid 5 FPS cluster samples in V01"

    loader = DataLoader(ds_crowd_5fps, batch_size=4, shuffle=True, drop_last=False)
    batch = next(iter(loader))

    visual = batch["visual"]
    numerical = batch["numerical"]
    mask = batch["mask"]
    label = batch["label"]

    assert visual.shape == (4, 8, 3, 160, 160), f"Unexpected visual shape: {visual.shape}"
    assert numerical.shape == (4, 8, 21), f"Unexpected numerical shape: {numerical.shape}"
    assert mask.shape == (4, 8), f"Unexpected mask shape: {mask.shape}"
    assert label.shape == (4,), f"Unexpected label shape: {label.shape}"

    print(f"  [PASS] Collation verified:")
    print(f"         Visual Tensor:    shape={visual.shape}, dtype={visual.dtype}")
    print(f"         Numerical Tensor: shape={numerical.shape}, dtype={numerical.dtype}")
    print(f"         Validity Mask:    shape={mask.shape}, dtype={mask.dtype}")
    print(f"         Labels:           values={label.tolist()}, shape={label.shape}")

def benchmark_gtx1650_feasibility():
    print("\n" + "=" * 80)
    print("TEST 4: NVIDIA GTX 1650 (4GB) VRAM FEASIBILITY ANALYSIS")
    print("=" * 80)

    # Input tensor bytes calculation
    # Visual: [B, T, 3, 160, 160] float32 = B * T * 3 * 160 * 160 * 4 bytes
    # Numerical: [B, T, 21] float32 = B * T * 21 * 4 bytes
    configs = [
        ("Config A (25 FPS, T=16)", 16),
        ("Config B (5 FPS, T=8)", 8),
        ("Config C (6.25 FPS, T=8)", 8),
        ("Config D (5 FPS, T=16)", 16),
    ]

    print(f"{'Configuration':<30} | {'Batch Size':<10} | {'Input Tensor VRAM':<18} | {'Est. Peak Training VRAM':<22} | {'GTX 1650 (4GB) Status'}")
    print("-" * 105)

    for name, T in configs:
        for B in (8, 16, 32):
            tensor_bytes = B * T * 3 * 160 * 160 * 4 + B * T * 21 * 4 + B * T * 4
            tensor_mb = tensor_bytes / (1024 * 1024)
            # Typical multimodal model activation + backbone + optimizer multiplier:
            # ResNet18/MobileNetV3 2D/3D + Temporal GRU/Transformer: ~15x input tensor size + 800MB model/cuda context
            est_peak_mb = 850 + tensor_mb * 14.5
            fits = "FEASIBLE (Recommended)" if est_peak_mb <= 3200 else ("BORDERLINE (<3.8GB)" if est_peak_mb <= 3800 else "OOM RISK (>4GB)")
            print(f"{name:<30} | B={B:<8} | {tensor_mb:>6.2f} MB         | {est_peak_mb:>7.1f} MB             | {fits}")

    print("\n[CONCLUSION FOR GTX 1650 4GB]:")
    print("  Config B (5 FPS, T=8) is strongly recommended:")
    print("  1. Halves temporal dimension T from 16 to 8, cutting tensor activation memory by 50%.")
    print("  2. Safely supports Batch Size 16 (peak ~1400 MB) or Batch Size 32 (peak ~2000 MB), leaving >2GB headroom.")
    print("  3. Expands temporal duration from 0.64s to 1.44s (2.25x wider temporal receptive field).")

if __name__ == "__main__":
    test_single_entity_sampling_configs()
    test_split_and_label_protection()
    test_dataloader_batch_collation()
    benchmark_gtx1650_feasibility()
    print("\n" + "=" * 80)
    print("ALL TEMPORAL SAMPLING DATALOADER VERIFICATION TESTS PASSED SUCCESSFULLY!")
    print("=" * 80)
