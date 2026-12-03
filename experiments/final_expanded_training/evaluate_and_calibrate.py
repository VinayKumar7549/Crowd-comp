#!/usr/bin/env python3
"""
evaluate_and_calibrate.py
=========================
Performs model selection comparison, logit adjustment calibration sweep,
and temporal smoothing evaluation on the validation set for the 12.5 FPS expanded dataset.
"""

import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_DIR = PROJECT_ROOT / "experiments" / "final_expanded_training"
MODELS_DIR = PROJECT_ROOT / "models"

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
    print("MODEL SELECTION & DECISION POLICY CALIBRATION SWEEP")
    print("=" * 80)

    # 1. Load Training Distribution for prior calculation
    with open(EXP_DIR / "training_distribution.json", "r", encoding="utf-8") as f:
        train_dist = json.load(f)

    # Effective training prior (from source-aware balanced training pool)
    with open(EXP_DIR / "sampler_exposure_statistics.json", "r", encoding="utf-8") as f:
        sampler_stats = json.load(f)

    draws = sampler_stats["expected_draws_per_epoch"]
    total_draws = sum(draws[c] for c in CLASS_NAMES)
    class_priors = np.array([draws[c] / total_draws for c in CLASS_NAMES], dtype=np.float32)
    print(f"Effective Class Priors (sampler exposure): {dict(zip(CLASS_NAMES, class_priors.round(4)))}")

    # 2. Collect Candidate Models
    models_to_evaluate = {}

    # Epoch 0 Baseline
    if (EXP_DIR / "epoch_zero_val_logits.npy").exists():
        models_to_evaluate["Baseline (Balanced v2 @ 12.5 FPS)"] = {
            "logits": np.load(EXP_DIR / "epoch_zero_val_logits.npy"),
            "targets": np.load(EXP_DIR / "epoch_zero_val_targets.npy"),
            "checkpoint": MODELS_DIR / "best_multimodal_balanced_fusion_fps5_t4_step5.pt"
        }

    # Candidate A
    if (EXP_DIR / "candidate_a_val_logits.npy").exists():
        models_to_evaluate["Candidate A (Warm-Start Fine-Tuned)"] = {
            "logits": np.load(EXP_DIR / "candidate_a_val_logits.npy"),
            "targets": np.load(EXP_DIR / "candidate_a_val_targets.npy"),
            "checkpoint": EXP_DIR / "candidate_a_checkpoint.pt"
        }

    # Candidate B
    if (EXP_DIR / "candidate_b_val_logits.npy").exists():
        models_to_evaluate["Candidate B (Fresh Non-Backbone + ImageNet Backbone)"] = {
            "logits": np.load(EXP_DIR / "candidate_b_val_logits.npy"),
            "targets": np.load(EXP_DIR / "candidate_b_val_targets.npy"),
            "checkpoint": EXP_DIR / "candidate_b_checkpoint.pt"
        }

    comparison_rows = []

    best_overall_macro_f1 = -1.0
    best_model_name = None
    best_tau = 0.0
    best_calibrated_metrics = None
    best_logits = None
    best_targets = None
    best_ckpt = None

    tau_candidates = [0.0, 0.20, 0.35, 0.50, 0.65, 0.75, 0.90, 1.0]

    for model_name, data in models_to_evaluate.items():
        logits = data["logits"]
        targets = data["targets"]

        # Raw argmax
        raw_preds = np.argmax(logits, axis=1)
        raw_m = compute_metrics(targets, raw_preds)
        row = {
            "model": model_name,
            "calibration": "Raw (tau=0.0)",
            "accuracy": round(raw_m["accuracy"] * 100, 2),
            "macro_f1": round(raw_m["macro_f1"], 4),
            "weighted_f1": round(raw_m["weighted_f1"], 4),
            "far_pct": round(raw_m["neutral_false_alarm_rate"] * 100, 2),
            "bin_recall_pct": round(raw_m["binary_non_neutral_recall"] * 100, 2),
            "neutral_f1": round(raw_m["per_class"]["Neutral"]["f1"], 4),
            "panic_f1": round(raw_m["per_class"]["Panic"]["f1"], 4),
            "fight_f1": round(raw_m["per_class"]["Fight"]["f1"], 4),
            "congestion_f1": round(raw_m["per_class"]["Congestion"]["f1"], 4),
            "abnormal_f1": round(raw_m["per_class"]["Abnormal"]["f1"], 4),
        }
        comparison_rows.append(row)

        if raw_m["macro_f1"] > best_overall_macro_f1:
            best_overall_macro_f1 = raw_m["macro_f1"]
            best_model_name = model_name
            best_tau = 0.0
            best_calibrated_metrics = raw_m
            best_logits = logits
            best_targets = targets
            best_ckpt = data["checkpoint"]

        # Calibration sweep
        for tau in tau_candidates:
            if tau == 0.0:
                continue
            # Logit adjustment: z - tau * log(pi)
            adj = logits - tau * np.log(class_priors + 1e-8)
            cal_preds = np.argmax(adj, axis=1)
            cal_m = compute_metrics(targets, cal_preds)
            row_cal = {
                "model": model_name,
                "calibration": f"Logit Adj (tau={tau:.2f})",
                "accuracy": round(cal_m["accuracy"] * 100, 2),
                "macro_f1": round(cal_m["macro_f1"], 4),
                "weighted_f1": round(cal_m["weighted_f1"], 4),
                "far_pct": round(cal_m["neutral_false_alarm_rate"] * 100, 2),
                "bin_recall_pct": round(cal_m["binary_non_neutral_recall"] * 100, 2),
                "neutral_f1": round(cal_m["per_class"]["Neutral"]["f1"], 4),
                "panic_f1": round(cal_m["per_class"]["Panic"]["f1"], 4),
                "fight_f1": round(cal_m["per_class"]["Fight"]["f1"], 4),
                "congestion_f1": round(cal_m["per_class"]["Congestion"]["f1"], 4),
                "abnormal_f1": round(cal_m["per_class"]["Abnormal"]["f1"], 4),
            }
            comparison_rows.append(row_cal)

            # We prefer higher Macro-F1 with controlled FAR (<= 15%)
            if cal_m["macro_f1"] > best_overall_macro_f1 and cal_m["neutral_false_alarm_rate"] <= 0.15:
                best_overall_macro_f1 = cal_m["macro_f1"]
                best_model_name = model_name
                best_tau = tau
                best_calibrated_metrics = cal_m
                best_logits = adj
                best_targets = targets
                best_ckpt = data["checkpoint"]

    cmp_csv_path = EXP_DIR / "model_selection_comparison.csv"
    if comparison_rows:
        headers = list(comparison_rows[0].keys())
        with open(cmp_csv_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=headers)
            w.writeheader()
            w.writerows(comparison_rows)
        print(f"\nSaved model selection table to {cmp_csv_path}")

    # Sort by macro_f1 descending
    sorted_rows = sorted(comparison_rows, key=lambda r: r["macro_f1"], reverse=True)
    print("\nTop Configurations by Macro-F1:")
    print(f"{'Model':<45} | {'Calibration':<22} | {'Macro-F1':<8} | {'FAR (%)':<8} | {'Acc (%)':<8}")
    print("-" * 105)
    for r in sorted_rows[:8]:
        print(f"{r['model']:<45} | {r['calibration']:<22} | {r['macro_f1']:<8.4f} | {r['far_pct']:<8.2f} | {r['accuracy']:<8.2f}")

    print("\n" + "=" * 80)
    print(f"WINNING MODEL: {best_model_name}")
    print(f"OPTIMAL CALIBRATION: tau={best_tau:.2f}")
    print(f"VALIDATION MACRO-F1: {best_overall_macro_f1:.4f}")
    print(f"FALSE ALARM RATE:    {best_calibrated_metrics['neutral_false_alarm_rate'] * 100:.2f}%")
    print(f"ACCURACY:            {best_calibrated_metrics['accuracy'] * 100:.2f}%")
    print("=" * 80)

    # Save selected calibration config
    selected_calib = {
        "selected_model": best_model_name,
        "selected_checkpoint": str(best_ckpt),
        "tau": best_tau,
        "class_priors": class_priors.tolist(),
        "class_names": CLASS_NAMES,
        "validation_metrics": best_calibrated_metrics,
        "decision_rule": "argmax(logits - tau * log(priors))" if best_tau > 0 else "argmax(logits)"
    }
    with open(EXP_DIR / "selected_calibration.json", "w", encoding="utf-8") as f:
        json.dump(selected_calib, f, indent=2)

    with open(EXP_DIR / "selected_operating_point.json", "w", encoding="utf-8") as f:
        json.dump(selected_calib, f, indent=2)

    # Save winning checkpoint as official expanded checkpoint
    winning_sd = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    out_pt = EXP_DIR / "best_multimodal_expanded_fusion_fps12p5_t4_step2.pt"
    sys_pt = MODELS_DIR / "best_multimodal_expanded_fusion_fps12p5_t4_step2.pt"

    torch.save(winning_sd, out_pt)
    torch.save(winning_sd, sys_pt)
    print(f"Saved winning checkpoint to {out_pt} and {sys_pt}")

    # Also save calibrated validation metrics and confusion matrix
    with open(EXP_DIR / "validation_calibrated_metrics.json", "w", encoding="utf-8") as f:
        json.dump(best_calibrated_metrics, f, indent=2)

    with open(EXP_DIR / "validation_calibrated_confusion_matrix.json", "w", encoding="utf-8") as f:
        json.dump(best_calibrated_metrics["confusion_matrix"], f, indent=2)

if __name__ == "__main__":
    main()
