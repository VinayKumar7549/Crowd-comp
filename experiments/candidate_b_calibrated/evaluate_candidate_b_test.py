#!/usr/bin/env python3
"""
evaluate_candidate_b_test.py
============================
Performs a single, exploratory evaluation of Candidate B on the frozen
historical test split (7,187 clips) using:
  - Raw uncalibrated argmax (tau=0.0)
  - Prior-adjusted argmax (tau=0.90, prior=[0.2119, 0.2830, 0.1594, 0.0431, 0.3026])

Saves test logits, test targets, confusion matrices, and metrics JSON files.
"""

import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from multimodal_network import CrowdMultimodalNetwork
from experiments.final_expanded_training.train_expanded_model import ExpandedTemporalDataset

OUTPUT_DIR = Path(__file__).resolve().parent
EXP_DIR = PROJECT_ROOT / "experiments" / "final_expanded_training"
MANIFEST_PATH = EXP_DIR / "supervised_clips_expanded.csv"
NORM_STATS_PATH = PROJECT_ROOT / "final_dataset" / "train_norm_stats.pt"
MODEL_PATH = EXP_DIR / "candidate_b_checkpoint.pt"
CALIBRATION_PATH = OUTPUT_DIR / "selected_calibration.json"

CLASS_NAMES = ["Neutral", "Panic", "Fight", "Congestion", "Abnormal"]

def compute_metrics(targets: np.ndarray, preds: np.ndarray):
    acc = float(np.mean(targets == preds))
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(targets, preds, average="weighted", zero_division=0))

    clf_rep = classification_report(targets, preds, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    conf_mat = confusion_matrix(targets, preds, labels=list(range(5)))

    bin_targets = (targets > 0).astype(int)
    bin_preds = (preds > 0).astype(int)
    bin_cm = confusion_matrix(bin_targets, bin_preds, labels=[0, 1])
    tn, fp, fn, tp = bin_cm.ravel()
    far = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
    bin_rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    bin_prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0

    per_class = {}
    for cname in CLASS_NAMES:
        per_class[cname] = {
            "precision": float(clf_rep[cname]["precision"]),
            "recall": float(clf_rep[cname]["recall"]),
            "f1": float(clf_rep[cname]["f1-score"]),
            "support": int(clf_rep[cname]["support"]),
        }

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "neutral_false_alarm_rate": far,
        "binary_non_neutral_recall": bin_rec,
        "binary_precision": bin_prec,
        "per_class": per_class,
        "confusion_matrix": conf_mat.tolist()
    }

def main():
    print("=" * 80)
    print("EXPLORATORY TEST EVALUATION: CANDIDATE B ON FROZEN TEST SET (7,187 CLIPS)")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 1. Load Calibration
    with open(CALIBRATION_PATH, "r", encoding="utf-8") as f:
        calib = json.load(f)
    tau = calib.get("tau", 0.90)
    priors = np.array(calib.get("prior_vector", [0.2]*5), dtype=np.float32)
    print(f"Loaded calibration: tau={tau:.2f}, prior={priors.tolist()}")

    # 2. Load Norm Stats
    norm_stats = torch.load(NORM_STATS_PATH, map_location="cpu", weights_only=True)
    norm_means = norm_stats["means"].numpy()
    norm_stds = norm_stats["stds"].numpy()
    feature_keys = norm_stats["feature_keys"]

    # 3. Load Test Manifest (Frozen Historical Test Set: exactly 7,187 valid clips)
    test_clips = []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["is_supervised_valid"]) != 1:
                continue
            if r["partition"] == "test" and int(r["is_historical_eval"]) == 1:
                test_clips.append(r)

    print(f"Loaded {len(test_clips):,} frozen historical test clips.")

    test_ds = ExpandedTemporalDataset(test_clips, norm_means, norm_stds, feature_keys, is_training=False, mode="fusion")
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

    # 4. Load Candidate B Model
    model = CrowdMultimodalNetwork(num_classes=5, num_numerical_features=21, mode="fusion", pretrained_visual=False)
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(sd)
    model.to(device)
    model.eval()

    all_logits = []
    all_targets = []

    with torch.no_grad():
        for batch in test_loader:
            b_v = batch["visual"].to(device)
            b_n = batch["numerical"].to(device)
            b_m = batch["mask"].to(device)
            b_y = batch["label"]

            out_logits = model(b_v, b_n, b_m)
            all_logits.append(out_logits.cpu().numpy())
            all_targets.append(b_y.numpy())

    logits = np.concatenate(all_logits, axis=0)
    targets = np.concatenate(all_targets, axis=0)

    # Save raw arrays
    np.save(OUTPUT_DIR / "test_logits.npy", logits)
    np.save(OUTPUT_DIR / "test_targets.npy", targets)
    print(f"Saved test logits ({logits.shape}) and targets ({targets.shape}) to {OUTPUT_DIR}")

    # A. Raw Uncalibrated Metrics (tau = 0.0)
    raw_preds = np.argmax(logits, axis=-1)
    raw_metrics = compute_metrics(targets, raw_preds)
    with open(OUTPUT_DIR / "test_metrics_raw.json", "w", encoding="utf-8") as f:
        json.dump(raw_metrics, f, indent=2)
    with open(OUTPUT_DIR / "test_confusion_matrix_raw.json", "w", encoding="utf-8") as f:
        json.dump(raw_metrics["confusion_matrix"], f, indent=2)

    print("\n--- TEST SPLIT: UNCALIBRATED (RAW ARGMAX, tau=0.0) ---")
    print(f"Accuracy:        {raw_metrics['accuracy']*100:.2f}%")
    print(f"Macro-F1:        {raw_metrics['macro_f1']:.4f}")
    print(f"Weighted-F1:     {raw_metrics['weighted_f1']:.4f}")
    print(f"Neutral FAR:     {raw_metrics['neutral_false_alarm_rate']*100:.2f}%")
    print(f"Binary Non-Neut Recall: {raw_metrics['binary_non_neutral_recall']*100:.2f}%")
    for cname in CLASS_NAMES:
        d = raw_metrics["per_class"][cname]
        print(f"  {cname:12s}: P={d['precision']:.4f}, R={d['recall']:.4f}, F1={d['f1']:.4f} (N={d['support']})")

    # B. Calibrated Metrics (tau = 0.90, prior_vector)
    adj_logits = logits - tau * np.log(priors + 1e-12)
    cal_preds = np.argmax(adj_logits, axis=-1)
    cal_metrics = compute_metrics(targets, cal_preds)
    with open(OUTPUT_DIR / "test_metrics_calibrated.json", "w", encoding="utf-8") as f:
        json.dump(cal_metrics, f, indent=2)
    with open(OUTPUT_DIR / "test_confusion_matrix_calibrated.json", "w", encoding="utf-8") as f:
        json.dump(cal_metrics["confusion_matrix"], f, indent=2)

    print(f"\n--- TEST SPLIT: CALIBRATED (PRIOR ADJUSTED, tau={tau:.2f}) ---")
    print(f"Accuracy:        {cal_metrics['accuracy']*100:.2f}%")
    print(f"Macro-F1:        {cal_metrics['macro_f1']:.4f}")
    print(f"Weighted-F1:     {cal_metrics['weighted_f1']:.4f}")
    print(f"Neutral FAR:     {cal_metrics['neutral_false_alarm_rate']*100:.2f}%")
    print(f"Binary Non-Neut Recall: {cal_metrics['binary_non_neutral_recall']*100:.2f}%")
    print(f"Binary Precision:       {cal_metrics['binary_precision']*100:.2f}%")
    for cname in CLASS_NAMES:
        d = cal_metrics["per_class"][cname]
        print(f"  {cname:12s}: P={d['precision']:.4f}, R={d['recall']:.4f}, F1={d['f1']:.4f} (N={d['support']})")

    print("\nAuthoritative Calibrated Confusion Matrix:")
    print(np.array(cal_metrics["confusion_matrix"]))

if __name__ == "__main__":
    main()
