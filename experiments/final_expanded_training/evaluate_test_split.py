#!/usr/bin/env python3
"""
evaluate_test_split.py
======================
Evaluates the final selected model on the frozen historical test split (7,187 clips).
Computes uncalibrated and calibrated metrics, confusion matrix, FAR, and per-class stats.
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

EXP_DIR = PROJECT_ROOT / "experiments" / "final_expanded_training"
MANIFEST_PATH = EXP_DIR / "supervised_clips_expanded.csv"
NORM_STATS_PATH = PROJECT_ROOT / "final_dataset" / "train_norm_stats.pt"
MODEL_PATH = EXP_DIR / "best_multimodal_expanded_fusion_fps12p5_t4_step2.pt"
CALIBRATION_PATH = EXP_DIR / "selected_calibration.json"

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
    print("EVALUATING SELECTED MODEL ON HISTORICAL TEST SPLIT")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load Calibration
    with open(CALIBRATION_PATH, "r", encoding="utf-8") as f:
        calib = json.load(f)
    tau = calib.get("tau", 0.0)
    priors = np.array(calib.get("class_priors", [0.2]*5), dtype=np.float32)
    print(f"Loaded calibration: tau={tau:.2f}, model={calib.get('selected_model')}")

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
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

    # 4. Load Model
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
            b_y = batch["label"].to(device)

            logits = model(b_v, b_n, b_m)
            all_logits.append(logits.cpu().numpy())
            all_targets.extend(b_y.cpu().numpy())

    all_logits = np.concatenate(all_logits, axis=0)
    all_targets = np.array(all_targets)

    # Uncalibrated metrics
    raw_preds = np.argmax(all_logits, axis=1)
    raw_metrics = compute_metrics(all_targets, raw_preds)

    print("\n--- TEST SPLIT: UNCALIBRATED (RAW ARGMAX) ---")
    print(f"Accuracy:    {raw_metrics['accuracy'] * 100:.2f}%")
    print(f"Macro-F1:    {raw_metrics['macro_f1']:.4f}")
    print(f"Weighted-F1: {raw_metrics['weighted_f1']:.4f}")
    print(f"FAR:         {raw_metrics['neutral_false_alarm_rate'] * 100:.2f}%")
    print(f"Bin Recall:  {raw_metrics['binary_non_neutral_recall'] * 100:.2f}%")
    for cname in CLASS_NAMES:
        f = raw_metrics["per_class"][cname]["f1"]
        r = raw_metrics["per_class"][cname]["recall"]
        p = raw_metrics["per_class"][cname]["precision"]
        s = raw_metrics["per_class"][cname]["support"]
        print(f"  {cname:12s}: F1={f:.4f}, Recall={r:.4f}, Precision={p:.4f}, Support={s}")

    # Calibrated metrics
    cal_logits = all_logits - tau * np.log(priors + 1e-8)
    cal_preds = np.argmax(cal_logits, axis=1)
    cal_metrics = compute_metrics(all_targets, cal_preds)

    print(f"\n--- TEST SPLIT: CALIBRATED (tau={tau:.2f}) ---")
    print(f"Accuracy:    {cal_metrics['accuracy'] * 100:.2f}%")
    print(f"Macro-F1:    {cal_metrics['macro_f1']:.4f}")
    print(f"Weighted-F1: {cal_metrics['weighted_f1']:.4f}")
    print(f"FAR:         {cal_metrics['neutral_false_alarm_rate'] * 100:.2f}%")
    print(f"Bin Recall:  {cal_metrics['binary_non_neutral_recall'] * 100:.2f}%")
    for cname in CLASS_NAMES:
        f = cal_metrics["per_class"][cname]["f1"]
        r = cal_metrics["per_class"][cname]["recall"]
        p = cal_metrics["per_class"][cname]["precision"]
        s = cal_metrics["per_class"][cname]["support"]
        print(f"  {cname:12s}: F1={f:.4f}, Recall={r:.4f}, Precision={p:.4f}, Support={s}")

    # Save test outputs
    test_results = {
        "uncalibrated": raw_metrics,
        "calibrated": cal_metrics,
        "calibration_tau": tau,
        "class_priors": priors.tolist(),
        "total_test_clips": len(all_targets),
    }

    with open(EXP_DIR / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_results, f, indent=2)

    with open(EXP_DIR / "test_confusion_matrix.json", "w", encoding="utf-8") as f:
        json.dump(cal_metrics["confusion_matrix"], f, indent=2)

    np.save(EXP_DIR / "test_logits.npy", all_logits)
    np.save(EXP_DIR / "test_targets.npy", all_targets)

    print(f"\nTest results saved to {EXP_DIR}")

if __name__ == "__main__":
    main()
