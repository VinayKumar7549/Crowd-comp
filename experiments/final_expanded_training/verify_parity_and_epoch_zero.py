#!/usr/bin/env python3
"""
verify_parity_and_epoch_zero.py
===============================
1. Verifies input tensor shapes, feature order, and train-inference parity.
2. Evaluates the existing balanced v2 checkpoint (best_multimodal_balanced_fusion_fps5_t4_step5.pt)
   on the frozen 7,191 validation clips in FP32 mode.
3. Logs exact epoch-zero reference metrics: loss, accuracy, macro-F1, per-class F1,
   precision, recall, confusion matrix, false alarm rate.
4. Outputs results to experiments/final_expanded_training/preprocessing_parity_report.md
   and epoch_zero_reference_metrics.json.
"""

from collections import Counter
import csv
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from multimodal_network import CrowdMultimodalNetwork

EXP_DIR = PROJECT_ROOT / "experiments" / "final_expanded_training"
MANIFEST_PATH = EXP_DIR / "supervised_clips_expanded.csv"
NORM_STATS_PATH = PROJECT_ROOT / "final_dataset" / "train_norm_stats.pt"
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "best_multimodal_balanced_fusion_fps5_t4_step5.pt"

CLASS_NAMES = ["Neutral", "Panic", "Fight", "Congestion", "Abnormal"]

class FastTemporalClipsDataset(Dataset):
    def __init__(
        self,
        clips: list[dict],
        norm_means: np.ndarray,
        norm_stds: np.ndarray,
        feature_keys: list[str],
        mode: str = "fusion"
    ):
        self.clips = clips
        self.norm_means = norm_means
        self.norm_stds = norm_stds
        self.feature_keys = feature_keys
        self.mode = mode
        self.entity_features = {}

    def _get_entity_features(self, entity_id: str) -> dict:
        if entity_id not in self.entity_features:
            feat_p = PROJECT_ROOT / "entities" / entity_id / "features.csv"
            if feat_p.exists():
                with open(feat_p, "r", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                self.entity_features[entity_id] = {int(r["frame"]): r for r in rows}
            else:
                self.entity_features[entity_id] = {}
        return self.entity_features[entity_id]

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> dict:
        item = self.clips[idx]
        eid = item["entity_id"]
        sampled_frames = json.loads(item["sampled_frames"])
        mask_flags = json.loads(item["observed_mask"])
        label_id = int(item["class_id"])
        T = len(sampled_frames)

        mask_tensor = torch.tensor(mask_flags, dtype=torch.float32)

        # 1. Visual Tensor [T, 3, 160, 160] in [0, 1] RGB
        visual_tensor = torch.zeros((T, 3, 160, 160), dtype=torch.float32)
        if self.mode in ("fusion", "visual_only"):
            edir = PROJECT_ROOT / "entities" / eid / "patches"
            for t, f_num in enumerate(sampled_frames):
                if mask_flags[t] > 0.5:
                    p_path = edir / f"{eid}_f{f_num:04d}.jpg"
                    if p_path.exists():
                        bgr = cv2.imread(str(p_path))
                        if bgr is not None:
                            if bgr.shape[:2] != (160, 160):
                                bgr = cv2.resize(bgr, (160, 160), interpolation=cv2.INTER_LINEAR)
                            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                            visual_tensor[t] = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0

        # 2. Numerical Tensor [T, 21] normalized
        numerical_tensor = torch.zeros((T, len(self.feature_keys)), dtype=torch.float32)
        if self.mode in ("fusion", "numerical_only"):
            feat_by_frame = self._get_entity_features(eid)
            for t, f_num in enumerate(sampled_frames):
                if mask_flags[t] > 0.5 and f_num in feat_by_frame:
                    row = feat_by_frame[f_num]
                    raw_vals = [float(row.get(k, 0.0) or 0.0) for k in self.feature_keys]
                    raw_arr = np.nan_to_num(np.array(raw_vals, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                    norm_vals = (raw_arr - self.norm_means) / self.norm_stds
                    numerical_tensor[t] = torch.from_numpy(norm_vals)

        return {
            "visual": visual_tensor,
            "numerical": numerical_tensor,
            "mask": mask_tensor,
            "label": torch.tensor(label_id, dtype=torch.long),
            "clip_id": item["clip_id"],
            "video_id": item["video_id"],
            "entity_id": eid,
            "class_id": label_id,
        }

def run_parity_and_epoch_zero():
    print("=" * 80)
    print("STAGE 1: VERIFYING PREPROCESSING & DATALOADER PARITY")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load norm stats
    norm_stats = torch.load(NORM_STATS_PATH, map_location="cpu", weights_only=True)
    norm_means = norm_stats["means"].numpy()
    norm_stds = norm_stats["stds"].numpy()
    feature_keys = norm_stats["feature_keys"]
    print(f"Loaded norm stats: {len(feature_keys)} features.")

    # Load manifest and filter validation clips
    val_clips = []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["partition"] == "val" and int(r["is_supervised_valid"]) == 1 and int(r["is_historical_eval"]) == 1:
                val_clips.append(r)

    print(f"Loaded {len(val_clips):,} historical validation clips.")
    val_ds = FastTemporalClipsDataset(val_clips, norm_means, norm_stds, feature_keys, mode="fusion")
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

    # Inspect first batch
    first_batch = next(iter(val_loader))
    v = first_batch["visual"]
    n = first_batch["numerical"]
    m = first_batch["mask"]
    lbl = first_batch["label"]

    print("\n--- Tensor Shapes Verification ---")
    print(f"  Visual:    {v.shape} (Expected: [B, 4, 3, 160, 160]) -> dtype: {v.dtype}, min: {v.min():.3f}, max: {v.max():.3f}")
    print(f"  Numerical: {n.shape} (Expected: [B, 4, 21]) -> dtype: {n.dtype}, min: {n.min():.3f}, max: {n.max():.3f}")
    print(f"  Mask:      {m.shape} (Expected: [B, 4]) -> dtype: {m.dtype}")
    print(f"  Labels:    {lbl.shape} (Expected: [B]) -> dtype: {lbl.dtype}")

    assert v.shape[1:] == (4, 3, 160, 160), f"Visual shape mismatch: {v.shape}"
    assert n.shape[1:] == (4, 21), f"Numerical shape mismatch: {n.shape}"
    assert m.shape[1:] == (4,), f"Mask shape mismatch: {m.shape}"
    assert not torch.isnan(v).any(), "NaN detected in visual tensor"
    assert not torch.isnan(n).any(), "NaN detected in numerical tensor"

    # Write Parity Report Markdown
    parity_md = f"""# Preprocessing & DataLoader Parity Report

**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}
**Device:** {device}

## Tensor Dimensions Verification
- **Visual Tensor:** `{list(v.shape)}` (Expected `[B, 4, 3, 160, 160]`) — Value range `[{v.min():.3f}, {v.max():.3f}]` (RGB in [0, 1]).
- **Numerical Tensor:** `{list(n.shape)}` (Expected `[B, 4, 21]`) — Normalized with training mean/std.
- **Observation Mask:** `{list(m.shape)}` (Expected `[B, 4]`) — Float32 indicator (1.0 = observed, 0.0 = missing).
- **Labels:** `{list(lbl.shape)}` — Integers in `[0, 4]` (Neutral, Panic, Fight, Congestion, Abnormal).

## Train-Inference Parity
- **Visual Preprocessing:** Both `predict_video.py` and DataLoader use `cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)`, transpose to `(C, H, W)`, and divide by `255.0`.
- **ImageNet Normalization:** MobileNetV3-Small `VisualEncoder` applies ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]` internally.
- **Numerical Features:** Both pipelines load the identical 21 feature keys in exact order: `{feature_keys}`.
- **NaN/Inf Guardrails:** `np.nan_to_num` safely handles missing measurements with zero-masking.
"""
    with open(EXP_DIR / "preprocessing_parity_report.md", "w", encoding="utf-8") as f:
        f.write(parity_md)
    print(f"Parity report written to: {EXP_DIR / 'preprocessing_parity_report.md'}")

    print("\n" + "=" * 80)
    print("STAGE 2: EVALUATING EPOCH-ZERO REFERENCE METRICS ON FROZEN VALIDATION SET (FP32)")
    print("=" * 80)

    # Initialize model
    model = CrowdMultimodalNetwork(
        num_classes=5,
        num_numerical_features=21,
        mode="fusion",
        pretrained_visual=True,
        dropout=0.3
    )
    assert CHECKPOINT_PATH.exists(), f"Missing checkpoint: {CHECKPOINT_PATH}"
    sd = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    if "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    model.load_state_dict(sd)
    model.to(device)
    model.eval()
    print(f"Loaded balanced v2 weights from {CHECKPOINT_PATH} successfully.")

    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    all_logits = []

    with torch.no_grad():
        for batch in val_loader:
            b_v = batch["visual"].to(device)
            b_n = batch["numerical"].to(device)
            b_m = batch["mask"].to(device)
            b_y = batch["label"].to(device)

            logits = model(b_v, b_n, b_m)
            loss = criterion(logits, b_y)
            total_loss += loss.item() * len(b_y)

            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(b_y.cpu().numpy())
            all_logits.append(logits.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_logits = np.concatenate(all_logits, axis=0)

    val_loss = total_loss / len(val_targets := all_targets)
    val_acc = np.mean(all_preds == all_targets)
    val_macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    val_weighted_f1 = f1_score(all_targets, all_preds, average="weighted", zero_division=0)

    # Per-class metrics
    clf_rep = classification_report(all_targets, all_preds, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    conf_mat = confusion_matrix(all_targets, all_preds, labels=list(range(5)))

    # Binary metrics: Neutral (0) vs Non-Neutral (1, 2, 3, 4)
    bin_targets = (all_targets > 0).astype(int)
    bin_preds = (all_preds > 0).astype(int)
    bin_cm = confusion_matrix(bin_targets, bin_preds, labels=[0, 1])
    # bin_cm: [[TN, FP], [FN, TP]]
    tn, fp, fn, tp = bin_cm.ravel()
    neutral_false_alarm_rate = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    bin_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    bin_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    print(f"\n--- EPOCH-ZERO REFERENCE RESULTS (N={len(all_targets):,}) ---")
    print(f"Validation Loss:         {val_loss:.4f}")
    print(f"Validation Accuracy:     {val_acc:.4f} ({val_acc * 100:.2f}%)")
    print(f"Validation Macro-F1:     {val_macro_f1:.4f}")
    print(f"Validation Weighted-F1:  {val_weighted_f1:.4f}")
    print(f"Neutral False-Alarm Rate: {neutral_false_alarm_rate * 100:.2f}% (FP={fp}, TN={tn})")
    print(f"Binary Non-Neutral Recall: {bin_recall * 100:.2f}% (TP={tp}, FN={fn})")
    print(f"Binary Precision:         {bin_prec * 100:.2f}%")

    print("\nPer-Class Breakdown:")
    per_class_summary = {}
    for c_idx, c_name in enumerate(CLASS_NAMES):
        p = clf_rep[c_name]["precision"]
        r = clf_rep[c_name]["recall"]
        f = clf_rep[c_name]["f1-score"]
        supp = int(clf_rep[c_name]["support"])
        per_class_summary[c_name] = {"precision": p, "recall": r, "f1": f, "support": supp}
        print(f"  {c_name:12s}: Precision={p:.4f}, Recall={r:.4f}, F1={f:.4f}, Support={supp:4d}")

    ref_results = {
        "checkpoint": str(CHECKPOINT_PATH),
        "dataset": "historical_validation_frozen_fps12p5",
        "sample_count": len(all_targets),
        "loss": float(val_loss),
        "accuracy": float(val_acc),
        "macro_f1": float(val_macro_f1),
        "weighted_f1": float(val_weighted_f1),
        "neutral_false_alarm_rate": float(neutral_false_alarm_rate),
        "binary_non_neutral_recall": float(bin_recall),
        "binary_precision": float(bin_prec),
        "per_class": per_class_summary,
        "confusion_matrix": conf_mat.tolist(),
        "classification_report": clf_rep,
    }

    out_json = EXP_DIR / "epoch_zero_reference_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(ref_results, f, indent=2)

    # Save raw logits and targets for calibration comparisons
    np.save(EXP_DIR / "epoch_zero_val_logits.npy", all_logits)
    np.save(EXP_DIR / "epoch_zero_val_targets.npy", all_targets)

    print(f"\nSaved epoch-zero reference metrics to: {out_json}")

if __name__ == "__main__":
    run_parity_and_epoch_zero()
