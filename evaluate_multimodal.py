#!/usr/bin/env python3
"""
evaluate_multimodal.py
======================
Evaluates trained Multimodal Crowd Behaviour DNN on Held-Out Test Videos.

Guarantees:
1. Strict Holdout: Evaluates strictly on the 5 locked test videos (V03, V12, V18, V27, V29).
2. Provenance Integrity: Evaluates strictly on 100% human-verified ground-truth.
3. Complete Research Metrics:
   - 5x5 Confusion Matrix
   - Overall Accuracy
   - Macro Precision, Macro Recall, Macro-F1
   - Weighted Precision, Weighted Recall, Weighted-F1
   - Per-Class Precision, Recall, F1, and Support
4. LaTeX Table Generator for Research Paper.
"""

import os
import sys
import csv
import json
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, accuracy_score, precision_recall_fscore_support

from train_multimodal import SupervisedClipsDataset
from multimodal_network import CrowdMultimodalNetwork

CLASS_NAMES = ["Neutral", "Panic", "Fight", "Congestion", "Abnormal"]

def main():
    parser = argparse.ArgumentParser(description="Evaluate Multimodal DNN on Test Split")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--config", type=str, default="fps5_t4_step5", help="Sampling config")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    args = parser.parse_args()

    print("=" * 80)
    print("EVALUATING MULTIMODAL MODEL ON HELD-OUT TEST VIDEOS")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Paths
    project_root = Path(".").resolve()
    manifest_path = project_root / "final_dataset" / "supervised_clips_manifest.csv"
    split_path = project_root / "final_dataset" / "split_manifest.json"
    norm_path = project_root / "final_dataset" / "train_norm_stats.pt"
    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load checkpoint
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    print(f"Loading checkpoint from {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    mode = ckpt.get("mode", "fusion")
    feature_keys = ckpt.get("feature_keys", [])
    print(f"Model Mode: {mode.upper()} | Best Training Epoch: {ckpt.get('epoch')} | Val Macro-F1: {ckpt.get('val_macro_f1', 0.0):.4f}")

    # 2. Load split manifest
    with open(split_path, "r", encoding="utf-8") as f:
        split_meta = json.load(f)
    test_videos = set(split_meta["video_level_splits"]["test_videos"])
    print(f"Held-out Test Videos ({len(test_videos)}): {sorted(test_videos)}")

    # 3. Load normalization stats
    norm_stats = torch.load(norm_path, map_location="cpu", weights_only=True)
    norm_means = norm_stats["means"]
    norm_stds = norm_stats["stds"]
    if not feature_keys:
        feature_keys = norm_stats["feature_keys"]

    # 4. Load test clips (STRICTLY manual_verified)
    test_clips = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["config_name"] != args.config:
                continue
            if int(r["is_supervised_valid"]) != 1:
                continue
            if r["video_id"] in test_videos and r["label_provenance"] == "manual_verified":
                test_clips.append(r)

    print(f"\nLoaded {len(test_clips):,} held-out test clips across test videos {sorted(test_videos)}.")

    test_class_counts = Counter(int(r["class_id"]) for r in test_clips)
    print("Test Set Ground-Truth Support per Class:")
    for c in range(5):
        print(f"  Class {c} ({CLASS_NAMES[c]:<12}): {test_class_counts.get(c, 0):>5} clips")

    test_ds = SupervisedClipsDataset(test_clips, norm_means, norm_stds, feature_keys, mode=mode)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # 5. Initialize Model & Load Weights
    model = CrowdMultimodalNetwork(num_classes=5, num_numerical_features=21, mode=mode, pretrained_visual=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_preds = []
    all_targets = []
    all_probs = []

    print("\nRunning inference on test partition...")
    with torch.no_grad():
        for batch in test_loader:
            v = batch["visual"].to(device) if mode != "numerical_only" else None
            n = batch["numerical"].to(device) if mode != "visual_only" else None
            m = batch["mask"].to(device)
            y = batch["label"].to(device)

            logits = model(v, n, m)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    # 6. Metrics Calculation
    acc = accuracy_score(all_targets, all_preds)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(all_targets, all_preds, average="macro", zero_division=0)
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(all_targets, all_preds, average="weighted", zero_division=0)

    cm = confusion_matrix(all_targets, all_preds, labels=[0, 1, 2, 3, 4])
    p_per, r_per, f1_per, s_per = precision_recall_fscore_support(all_targets, all_preds, labels=[0, 1, 2, 3, 4], zero_division=0)

    print("\n" + "=" * 80)
    print(f"TEST RESULTS — Mode: {mode.upper()} | Config: {args.config}")
    print("=" * 80)
    print(f"Overall Accuracy:  {acc * 100:.2f}%")
    print(f"Macro Precision:   {p_macro:.4f}")
    print(f"Macro Recall:      {r_macro:.4f}")
    print(f"Macro-F1 Score:    {f1_macro:.4f}")
    print(f"Weighted-F1 Score: {f1_wt:.4f}")

    print("\n--- Per-Class Performance ---")
    print(f"{'Class ID':<10} {'Class Name':<14} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
    print("-" * 72)
    for c in range(5):
        print(f"{c:<10} {CLASS_NAMES[c]:<14} {p_per[c]:<12.4f} {r_per[c]:<12.4f} {f1_per[c]:<12.4f} {s_per[c]:<10}")

    print("\n--- 5x5 Confusion Matrix ---")
    header = "Pred ->   " + "  ".join(f"{CLASS_NAMES[i][:6]:>6}" for i in range(5))
    print(header)
    print("-" * len(header))
    for i in range(5):
        row_str = f"True {CLASS_NAMES[i][:6]:<5} " + "  ".join(f"{cm[i, j]:>6}" for j in range(5))
        print(row_str)

    # 7. Save JSON Deliverables
    metrics_out = results_dir / f"test_metrics_{mode}_{args.config}.json"
    results_payload = {
        "checkpoint": str(ckpt_path),
        "mode": mode,
        "config": args.config,
        "test_videos": list(test_videos),
        "total_test_samples": len(all_targets),
        "accuracy": float(acc),
        "macro_precision": float(p_macro),
        "macro_recall": float(r_macro),
        "macro_f1": float(f1_macro),
        "weighted_f1": float(f1_wt),
        "per_class": {
            CLASS_NAMES[c]: {
                "class_id": c,
                "precision": float(p_per[c]),
                "recall": float(r_per[c]),
                "f1_score": float(f1_per[c]),
                "support": int(s_per[c])
            }
            for c in range(5)
        },
        "confusion_matrix": cm.tolist()
    }
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)
    print(f"\nSaved test metrics to {metrics_out}")

    # 8. LaTeX Table Output for Research Paper
    latex_table = f"""
% LaTeX Research Paper Table
\\begin{{table}}[htbp]
\\centering
\\caption{{Held-Out Test Set Performance across 5 Crowd Behaviour Classes ({mode.capitalize()} Mode, {args.config})}}
\\label{{tab:results_{mode}}}
\\begin{{tabular}}{{lcccc}}
\\hline
\\textbf{{Behaviour Class}} & \\textbf{{Precision}} & \\textbf{{Recall}} & \\textbf{{F1-Score}} & \\textbf{{Support}} \\\\
\\hline
Neutral & {p_per[0]:.3f} & {r_per[0]:.3f} & {f1_per[0]:.3f} & {s_per[0]} \\\\
Panic & {p_per[1]:.3f} & {r_per[1]:.3f} & {f1_per[1]:.3f} & {s_per[1]} \\\\
Fight & {p_per[2]:.3f} & {r_per[2]:.3f} & {f1_per[2]:.3f} & {s_per[2]} \\\\
Congestion & {p_per[3]:.3f} & {r_per[3]:.3f} & {f1_per[3]:.3f} & {s_per[3]} \\\\
Abnormal / Obstacle & {p_per[4]:.3f} & {r_per[4]:.3f} & {f1_per[4]:.3f} & {s_per[4]} \\\\
\\hline
\\textbf{{Macro Average}} & \\textbf{{{p_macro:.3f}}} & \\textbf{{{r_macro:.3f}}} & \\textbf{{{f1_macro:.3f}}} & {len(all_targets)} \\\\
\\textbf{{Overall Accuracy}} & \\multicolumn{{4}}{{c}}{{\\textbf{{{acc*100:.2f}\\%}}}} \\\\
\\hline
\\end{{tabular}}
\\end{{table}}
"""
    latex_out = results_dir / f"latex_table_{mode}_{args.config}.tex"
    with open(latex_out, "w", encoding="utf-8") as f:
        f.write(latex_table)
    print(f"Saved publication LaTeX table to {latex_out}")
    print("\n" + latex_table)

if __name__ == "__main__":
    main()
