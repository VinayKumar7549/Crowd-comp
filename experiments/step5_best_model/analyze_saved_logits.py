#!/usr/bin/env python3
"""
Part A: Saved-Logit Operating Point & 50/50 Ensemble Analysis (Step 2, Step 3, Step 4)
======================================================================================
Evaluates saved Validation (7,191) and Test (7,187) logits under:
  1. High-Precision Mode: Val FAR <= 8%, maximize Val Macro-F1
  2. Balanced Surveillance Mode: Val BinThreatRecall >= 45% and Val FAR <= 14%, maximize Val Macro-F1
Also evaluates 50/50 Ensemble: 0.5 * step2_logits + 0.5 * step4_logits.
"""

import json
from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from experiments.step1_balanced_resample.run_step1_experiment import compute_full_metrics

OUT_DIR = PROJECT_ROOT / "experiments" / "step5_best_model"


def search_operating_points(val_logits: np.ndarray, val_targets: np.ndarray, test_logits: np.ndarray, test_targets: np.ndarray):
    counts = np.bincount(val_targets, minlength=5).astype(np.float64)
    val_prior = counts / np.sum(counts)
    log_prior = np.log(val_prior + 1e-12)

    taus_pos = [round(0.02 * i, 2) for i in range(0, 51)]      # [0.00, 1.00]
    taus_ext = [round(0.02 * i, 2) for i in range(-25, 51)]    # [-0.50, 1.00]

    def find_best(taus, pred_fn):
        best_tau, best_val = None, None
        for tau in taus:
            m = compute_full_metrics(val_logits + tau * log_prior, val_targets)
            if pred_fn(m):
                if best_val is None or m["macro_f1"] > best_val["macro_f1"]:
                    best_tau, best_val = tau, m
        return best_tau, best_val

    # 0. Raw tau = 0.0
    raw_val = compute_full_metrics(val_logits, val_targets)
    raw_test = compute_full_metrics(test_logits, test_targets)

    # 1. High-Precision Mode: Val FAR <= 8%, max Val Macro-F1
    hp_tau, hp_val = find_best(taus_pos, lambda m: m["neutral_false_alarm_rate"] <= 0.08)
    hp_test = compute_full_metrics(test_logits + hp_tau * log_prior, test_targets) if hp_tau is not None else None

    # 2. Balanced Surveillance Mode: Val BinRec >= 45% and Val FAR <= 14%, max Val Macro-F1
    bs_tau, bs_val = find_best(taus_pos, lambda m: m["binary_non_neutral_recall"] >= 0.45 and m["neutral_false_alarm_rate"] <= 0.14)
    bs_scope = "tau_in_[0.0,1.0]"
    if bs_tau is None:
        # Check extended range [-0.50, 1.00] in case relaxing Neutral prior reaches BinRec >= 45%
        bs_tau, bs_val = find_best(taus_ext, lambda m: m["binary_non_neutral_recall"] >= 0.45 and m["neutral_false_alarm_rate"] <= 0.14)
        bs_scope = "tau_in_[-0.5,1.0]" if bs_tau is not None else "infeasible"

    if bs_tau is None:
        # Fallback: best BinRec within Val FAR <= 14%
        for tau in taus_ext:
            m = compute_full_metrics(val_logits + tau * log_prior, val_targets)
            if m["neutral_false_alarm_rate"] <= 0.14:
                if bs_val is None or m["binary_non_neutral_recall"] > bs_val["binary_non_neutral_recall"]:
                    bs_tau, bs_val = tau, m
        bs_scope = "closest_under_far14"

    bs_test = compute_full_metrics(test_logits + bs_tau * log_prior, test_targets) if bs_tau is not None else None

    return {
        "raw_tau0": {"tau": 0.0, "val": raw_val, "test": raw_test},
        "high_precision": {"tau": hp_tau, "val": hp_val, "test": hp_test},
        "balanced_surveillance": {"tau": bs_tau, "scope": bs_scope, "val": bs_val, "test": bs_test},
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s2_vl = np.load(PROJECT_ROOT / "experiments/step2_3dcnn_backbone/val_logits.npy")
    s2_vt = np.load(PROJECT_ROOT / "experiments/step2_3dcnn_backbone/val_targets.npy")
    s2_tl = np.load(PROJECT_ROOT / "experiments/step2_3dcnn_backbone/test_logits.npy")
    s2_tt = np.load(PROJECT_ROOT / "experiments/step2_3dcnn_backbone/test_targets.npy")

    s3_vl = np.load(PROJECT_ROOT / "experiments/step3_adaptive_fusion/val_logits.npy")
    s3_tl = np.load(PROJECT_ROOT / "experiments/step3_adaptive_fusion/test_logits.npy")

    s4_vl = np.load(PROJECT_ROOT / "experiments/step4_generalization_fix/val_logits.npy")
    s4_tl = np.load(PROJECT_ROOT / "experiments/step4_generalization_fix/test_logits.npy")

    ens_vl = 0.5 * s2_vl + 0.5 * s4_vl
    ens_tl = 0.5 * s2_tl + 0.5 * s4_tl

    models = {
        "Step 2 (X3D-XS)": (s2_vl, s2_tl),
        "Step 3 (Adaptive GMU)": (s3_vl, s3_tl),
        "Step 4 (ModDrop + Aug)": (s4_vl, s4_tl),
        "Ensemble (0.5*Step2 + 0.5*Step4)": (ens_vl, ens_tl),
    }

    results = {}
    for name, (vl, tl) in models.items():
        res = search_operating_points(vl, s2_vt, tl, s2_tt)
        results[name] = res
        print("=" * 85)
        print(f"MODEL: {name}")
        for mode_k, mode_lbl in [("raw_tau0", "Raw tau=0.0"), ("high_precision", "High-Precision (Val FAR<=8%)"), ("balanced_surveillance", "Balanced Surv (Rec>=45%, FAR<=14%)")]:
            d = res[mode_k]
            v, t = d["val"], d["test"]
            extra = f" [{d.get('scope','')}]" if "scope" in d else ""
            print(f"  {mode_lbl:34s} | tau={d['tau']}{extra}")
            print(f"    VAL : Acc={v['accuracy']*100:.2f}% | Macro-F1={v['macro_f1']:.4f} | FAR={v['neutral_false_alarm_rate']*100:.2f}% | BinRec={v['binary_non_neutral_recall']*100:.2f}% | BinPrec={v['binary_non_neutral_precision']*100:.2f}%")
            print(f"    TEST: Acc={t['accuracy']*100:.2f}% | Macro-F1={t['macro_f1']:.4f} | FAR={t['neutral_false_alarm_rate']*100:.2f}% | BinRec={t['binary_non_neutral_recall']*100:.2f}% | BinPrec={t['binary_non_neutral_precision']*100:.2f}% | FightF1={t['per_class']['Fight']['f1']:.4f} | CongF1={t['per_class']['Congestion']['f1']:.4f}")

    with open(OUT_DIR / "logit_ensemble_and_operating_points.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
