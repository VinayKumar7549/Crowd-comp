#!/usr/bin/env python3
"""
experiments/refined_fusion_v3/evaluate_calibration_and_compare.py
=================================================================
Validation-only logit adjustment sweep and Baseline vs. Refined comparison
for `experiments/refined_fusion_v3`. Strictly does NOT inspect test data.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from balanced_sampler import CLASS_NAMES

exp_dir = PROJECT_ROOT / "experiments" / "refined_fusion_v3"
v2_dir = PROJECT_ROOT / "experiments" / "balanced_fusion_v2"


def compute_full_metrics(targets: np.ndarray, preds: np.ndarray) -> dict:
    acc = float(accuracy_score(targets, preds))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        targets, preds, average="macro", zero_division=0
    )
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        targets, preds, average="weighted", zero_division=0
    )
    p_per, r_per, f1_per, s_per = precision_recall_fscore_support(
        targets, preds, labels=[0, 1, 2, 3, 4], zero_division=0
    )
    cm = confusion_matrix(targets, preds, labels=[0, 1, 2, 3, 4])

    bin_targets = (targets > 0).astype(int)
    bin_preds = (preds > 0).astype(int)
    bin_p, bin_r, bin_f1, _ = precision_recall_fscore_support(
        bin_targets, bin_preds, average="binary", zero_division=0
    )

    neutral_fa = int(sum(cm[0, 1:]))
    abn_missed = int(sum(cm[1:, 0]))
    minority_mean_recall = float(np.mean([r_per[c] for c in range(1, 5)]))

    return {
        "accuracy": acc,
        "macro_f1": float(f1_macro),
        "macro_recall": float(r_macro),
        "macro_precision": float(p_macro),
        "weighted_f1": float(f1_wt),
        "minority_mean_recall": minority_mean_recall,
        "per_class_recall": {CLASS_NAMES[c]: float(r_per[c]) for c in range(5)},
        "per_class_precision": {CLASS_NAMES[c]: float(p_per[c]) for c in range(5)},
        "per_class_f1": {CLASS_NAMES[c]: float(f1_per[c]) for c in range(5)},
        "binary_detection": {
            "precision": float(bin_p),
            "recall": float(bin_r),
            "f1": float(bin_f1),
        },
        "neutral_false_alarms": neutral_fa,
        "neutral_fa_rate": float(neutral_fa / s_per[0]),
        "abnormal_missed": abn_missed,
        "abnormal_missed_rate": float(abn_missed / sum(s_per[1:])),
        "confusion_matrix": cm.tolist(),
    }


def run_calibration_sweep(logits: np.ndarray, targets: np.ndarray, prior_configs: dict, tau_grid: list[float]):
    sweep_results = []
    best_macro_f1 = -1.0
    best_cfg = None

    for prior_name, prior_vec in prior_configs.items():
        log_prior = np.log(prior_vec + 1e-12)
        for tau in tau_grid:
            adj_logits = logits if tau == 0.0 else (logits - tau * log_prior)
            preds = np.argmax(adj_logits, axis=1)
            m = compute_full_metrics(targets, preds)
            res = {
                "prior_name": prior_name,
                "prior_vector": [float(x) for x in prior_vec],
                "tau": float(tau),
                **m,
            }
            sweep_results.append(res)
            if m["macro_f1"] > best_macro_f1:
                best_macro_f1 = m["macro_f1"]
                best_cfg = res

    return sweep_results, best_cfg


def main():
    val_logits_fp32 = np.load(exp_dir / "val_logits.npy")
    val_logits_amp = np.load(exp_dir / "val_logits_amp.npy")
    val_targets = np.load(exp_dir / "val_targets.npy")

    ep0_logits_fp32 = np.load(exp_dir / "epoch0_val_logits_fp32.npy")
    ep0_logits_amp = np.load(exp_dir / "epoch0_val_logits_amp.npy")

    with open(exp_dir / "sampler_statistics.json", "r", encoding="utf-8") as f:
        sampler_stats = json.load(f)

    # Prior configurations compatible with alpha = 0.70 experiment
    eff_sampler_prior = np.array(
        [sampler_stats["expected_class_probabilities"][CLASS_NAMES[c]] for c in range(5)],
        dtype=np.float32,
    )
    eff_sampler_prior = eff_sampler_prior / eff_sampler_prior.sum()

    pool_counts = np.array([2700, 1607, 860, 229, 1754], dtype=np.float32)
    pool_prior = pool_counts / pool_counts.sum()

    raw_counts = np.array([38256, 1607, 860, 229, 1754], dtype=np.float32)
    raw_prior = raw_counts / raw_counts.sum()

    prior_configs = {
        "effective_sampler_alpha07": eff_sampler_prior,
        "balanced_pool": pool_prior,
        "raw_manifest": raw_prior,
    }
    tau_grid = [0.0, 0.25, 0.5, 0.75, 1.0]

    print("=" * 85)
    print("VALIDATION LOGIT ADJUSTMENT SWEEP — REFINED FUSION V3 (FP32)")
    print("=" * 85)
    sweep_fp32, best_fp32 = run_calibration_sweep(val_logits_fp32, val_targets, prior_configs, tau_grid)
    for r in sweep_fp32:
        rec = r["per_class_recall"]
        print(
            f"{r['prior_name']:<26} | tau={r['tau']:4.2f} | Acc={r['accuracy']*100:5.2f}% | "
            f"Macro-F1={r['macro_f1']:.4f} | R: N={rec['Neutral']*100:4.1f} P={rec['Panic']*100:4.1f} "
            f"F={rec['Fight']*100:4.1f} C={rec['Congestion']*100:4.1f} A={rec['Abnormal']*100:4.1f} | "
            f"FA={r['neutral_fa_rate']*100:5.2f}%"
        )

    print("\n" + "=" * 85)
    print("VALIDATION LOGIT ADJUSTMENT SWEEP — REFINED FUSION V3 (AMP)")
    print("=" * 85)
    sweep_amp, best_amp = run_calibration_sweep(val_logits_amp, val_targets, prior_configs, tau_grid)
    for r in sweep_amp:
        rec = r["per_class_recall"]
        print(
            f"{r['prior_name']:<26} | tau={r['tau']:4.2f} | Acc={r['accuracy']*100:5.2f}% | "
            f"Macro-F1={r['macro_f1']:.4f} | FA={r['neutral_fa_rate']*100:5.2f}%"
        )

    # Save FP32 sweep & selected calibration (matching predict_video.py format)
    with open(exp_dir / "logit_adjustment_sweep.json", "w", encoding="utf-8") as f:
        json.dump({"fp32": sweep_fp32, "amp": sweep_amp}, f, indent=2)

    with open(exp_dir / "selected_calibration.json", "w", encoding="utf-8") as f:
        json.dump(best_fp32, f, indent=2)

    # Reference baselines (v2) in both AMP (recorded 0.3888) and FP32 (inference parity)
    with open(v2_dir / "selected_calibration.json", "r", encoding="utf-8") as f:
        v2_cal = json.load(f)
    v2_tau = float(v2_cal["tau"])
    v2_log_prior = np.log(np.array(v2_cal["prior_vector"], dtype=np.float32) + 1e-12)

    baselines = {
        "v2_balanced_amp_unadjusted": compute_full_metrics(val_targets, np.argmax(ep0_logits_amp, axis=1)),
        "v2_balanced_amp_calibrated_tau075": compute_full_metrics(
            val_targets, np.argmax(ep0_logits_amp - v2_tau * v2_log_prior, axis=1)
        ),
        "v2_balanced_fp32_unadjusted": compute_full_metrics(val_targets, np.argmax(ep0_logits_fp32, axis=1)),
        "v2_balanced_fp32_calibrated_tau075": compute_full_metrics(
            val_targets, np.argmax(ep0_logits_fp32 - v2_tau * v2_log_prior, axis=1)
        ),
    }
    refined = {
        "v3_refined_fp32_unadjusted": compute_full_metrics(val_targets, np.argmax(val_logits_fp32, axis=1)),
        "v3_refined_fp32_selected_calib": best_fp32,
        "v3_refined_amp_unadjusted": compute_full_metrics(val_targets, np.argmax(val_logits_amp, axis=1)),
        "v3_refined_amp_selected_calib": best_amp,
    }

    comparison = {"baselines_v2": baselines, "refined_v3": refined}
    with open(exp_dir / "validation_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    # Write CSV summary
    rows = []
    for group_name, grp in [("Baseline v2", baselines), ("Refined v3", refined)]:
        for model_name, m in grp.items():
            rows.append({
                "Model": model_name,
                "Accuracy_%": round(m["accuracy"] * 100, 2),
                "Macro_F1": round(m["macro_f1"], 4),
                "Weighted_F1": round(m["weighted_f1"], 4),
                "Macro_Recall_%": round(m["macro_recall"] * 100, 2),
                "Minority_Mean_Recall_%": round(m["minority_mean_recall"] * 100, 2),
                "Neutral_Recall_%": round(m["per_class_recall"]["Neutral"] * 100, 2),
                "Panic_Recall_%": round(m["per_class_recall"]["Panic"] * 100, 2),
                "Fight_Recall_%": round(m["per_class_recall"]["Fight"] * 100, 2),
                "Congestion_Recall_%": round(m["per_class_recall"]["Congestion"] * 100, 2),
                "Abnormal_Recall_%": round(m["per_class_recall"]["Abnormal"] * 100, 2),
                "Neutral_FA_Rate_%": round(m["neutral_fa_rate"] * 100, 2),
                "Binary_Det_Precision_%": round(m["binary_detection"]["precision"] * 100, 2),
                "Binary_Det_Recall_%": round(m["binary_detection"]["recall"] * 100, 2),
            })

    csv_path = exp_dir / "validation_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 85)
    print("VALIDATION COMPARISON SUMMARY (FP32 & AMP)")
    print("=" * 85)
    for r in rows:
        print(
            f"{r['Model']:<36} | Acc={r['Accuracy_%']:5.2f}% | Macro-F1={r['Macro_F1']:.4f} | "
            f"MinRec={r['Minority_Mean_Recall_%']:5.2f}% | Cng={r['Congestion_Recall_%']:4.2f}% | "
            f"Fgt={r['Fight_Recall_%']:5.2f}% | Abn={r['Abnormal_Recall_%']:5.2f}% | FA={r['Neutral_FA_Rate_%']:5.2f}%"
        )


if __name__ == "__main__":
    main()
