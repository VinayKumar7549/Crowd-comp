#!/usr/bin/env python3
"""
Stage 7 — Phase 4 Validation-Only Model Selection & Calibration + Confirmatory Test
===================================================================================
Compares Phase 6B (4k x 6ep) against Stage 7 scale experiments:
- exp_k5000_ep6 (5k x 6ep = 4,692 updates)
- exp_k10000_ep3_matched (10k x 3ep = 4,689 updates)
- exp_k10000_ep6_full (10k x 6ep = 9,378 updates)
All selection & calibration fitting (T, tau) are performed STRICTLY on Frozen Validation
(N=7,191). Frozen Test (N=7,187) is ONLY evaluated if --run_confirmatory_test is passed.
"""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from experiments.stage6_summary.evaluate_stage6_final import (
    compute_ece_and_brier,
    compute_full_metrics,
    eval_with_calibration,
    fit_temperature,
    per_video_breakdown,
)
from experiments.step5_best_model.model_step5 import CrowdMultimodalStep5
from experiments.step5_best_model.run_step5_experiment import (
    FocalLossWithLabelSmoothing,
    Step5GentleDataset,
    evaluate_model,
)
from experiments.step7_scale_and_context.run_phase7_context_crop import (
    Context175Dataset,
    ensure_ctx175_cache,
)

BASE_OUT = PROJECT_ROOT / "experiments" / "step7_scale_and_context"
MANIFEST_PATH = PROJECT_ROOT / "experiments" / "final_expanded_training" / "supervised_clips_expanded.csv"
NORM_STATS_PATH = PROJECT_ROOT / "final_dataset" / "train_norm_stats.pt"
CLASS_NAMES = ["Neutral", "Panic", "Fight", "Congestion", "Abnormal"]


def load_eval_manifests():
    val_hist, test_hist, val_exp, test_exp = [], [], [], []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["is_supervised_valid"]) != 1:
                continue
            part = r["partition"]
            is_h = int(r.get("is_historical_eval", 0)) == 1
            if part == "val":
                (val_hist if is_h else val_exp).append(r)
            elif part == "test":
                (test_hist if is_h else test_exp).append(r)
    assert len(val_hist) == 7191 and len(test_hist) == 7187
    return val_hist, test_hist, val_exp, test_exp


def search_tau_modes(val_logits: np.ndarray, val_targets: np.ndarray, T: float, val_prior: np.ndarray) -> dict:
    """Finds High-Precision (FAR<=8%), Balanced (FAR<=15%), and High-Sensitivity (FAR<=25%) taus on Val."""
    best_hp = None
    best_bal = None
    best_sens = None
    for step in range(-20, 121):
        tau = round(0.02 * step, 2)
        m = eval_with_calibration(val_logits, val_targets, T, tau, val_prior, sign=1.0)
        far = m["neutral_false_alarm_rate"]
        mf1 = m["macro_f1"]
        bin_rec = m["binary_non_neutral_recall"]
        if far <= 0.08:
            if best_hp is None or mf1 > best_hp["macro_f1"]:
                best_hp = m
        if 0.06 <= far <= 0.15:
            if best_bal is None or (mf1 + 0.25 * bin_rec) > (best_bal["macro_f1"] + 0.25 * best_bal["binary_non_neutral_recall"]):
                best_bal = m
        if far <= 0.25:
            if best_sens is None or (bin_rec, mf1) > (best_sens["binary_non_neutral_recall"], best_sens["macro_f1"]):
                best_sens = m
    if best_bal is None:
        best_bal = best_hp
    return {
        "high_precision_far8": best_hp,
        "balanced_far15": best_bal,
        "high_sensitivity_far25": best_sens,
    }


def entity_type_breakdown(logits: np.ndarray, targets: np.ndarray, clips: list[dict], T: float, tau: float, prior: np.ndarray) -> dict:
    adj = (logits / T) + tau * np.log(prior + 1e-12)
    out = {}
    etypes = [c["entity_type"] for c in clips]
    for et in ["isolated_person", "small_group", "crowd_cluster"]:
        idx = np.array([i for i, x in enumerate(etypes) if x == et])
        if len(idx) > 0:
            m = compute_full_metrics(adj[idx], targets[idx])
            out[et] = {
                "count": int(len(idx)),
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "neutral_far": m["neutral_false_alarm_rate"],
                "binary_recall": m["binary_non_neutral_recall"],
                "cong_recall": m["per_class"]["Congestion"]["recall"],
                "fight_f1": m["per_class"]["Fight"]["f1"],
                "panic_f1": m["per_class"]["Panic"]["f1"],
            }
    return out


def infer_logits(ckpt_path: Path, clips: list[dict], device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ns = torch.load(NORM_STATS_PATH, map_location="cpu", weights_only=True)
    norm_means = ns["means"].numpy()
    norm_stds = ns["stds"].numpy()
    feature_keys = list(ns["feature_keys"])

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "visual_context_scale" in ckpt:
        ensure_ctx175_cache(clips, scale=float(ckpt["visual_context_scale"]))
        ds = Context175Dataset(clips, norm_means, norm_stds, feature_keys, is_training=False)
    else:
        ds = Step5GentleDataset(clips, norm_means, norm_stds, feature_keys, is_training=False)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    model = CrowdMultimodalStep5(
        num_classes=5,
        num_numerical_features=len(feature_keys),
        pretrained_visual=False,
        visual_dropout=0.30,
        head_dropout=0.30,
        fusion_dim=256,
        modality_drop_p=0.10,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    crit = FocalLossWithLabelSmoothing(gamma=1.5, label_smoothing=0.05)
    _, logits_np, targets_np, alphas_np = evaluate_model(model, loader, crit, device)
    return logits_np, targets_np, alphas_np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_confirmatory_test", action="store_true")
    parser.add_argument("--candidates", nargs="*", default=["phase6b_k4000_ep6", "exp_k5000_ep6", "exp_k10000_ep3_matched", "exp_k10000_ep6_full"])
    args = parser.parse_args()

    val_hist, test_hist, val_exp, test_exp = load_eval_manifests()
    cand_dirs = {
        "phase6b_k4000_ep6": PROJECT_ROOT / "experiments" / "step6b_entity_sampling",
        "exp_k5000_ep6": BASE_OUT / "exp_k5000_ep6",
        "exp_k10000_ep3_matched": BASE_OUT / "exp_k10000_ep3_matched",
        "exp_k10000_ep6_full": BASE_OUT / "exp_k10000_ep6_full",
        "exp_context_crop_175": BASE_OUT / "exp_context_crop_175",
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_report = {}

    for cname in args.candidates:
        cdir = cand_dirs.get(cname, BASE_OUT / cname)
        vl_path = cdir / "val_logits.npy"
        vt_path = cdir / "val_targets.npy"
        if not vl_path.exists() or not vt_path.exists():
            print(f"Skipping {cname}: missing val_logits/targets in {cdir}")
            continue

        vl = np.load(vl_path)
        vt = np.load(vt_path)
        val_prior = np.bincount(vt, minlength=5).astype(np.float64)
        val_prior /= np.sum(val_prior)

        raw = eval_with_calibration(vl, vt, 1.0, 0.0, val_prior, sign=1.0)
        T_fit = fit_temperature(vl, vt)
        temp_only = eval_with_calibration(vl, vt, T_fit, 0.0, val_prior, sign=1.0)
        modes = search_tau_modes(vl, vt, T_fit, val_prior)
        hp = modes["high_precision_far8"]

        hp_tau = hp["tau"] if hp else 0.0
        per_vid = per_video_breakdown(vl, vt, val_hist, T_fit, hp_tau, val_prior, sign=1.0)
        per_ent = entity_type_breakdown(vl, vt, val_hist, T_fit, hp_tau, val_prior)

        val_report[cname] = {
            "val_raw": raw,
            "val_temp_only": temp_only,
            "val_operating_modes": modes,
            "val_per_video_hp": per_vid,
            "val_per_entity_type_hp": per_ent,
        }

        print(f"\n--- {cname} (Val N=7,191) ---")
        print(f"  Raw (T=1.0, tau=0.0):       Acc={raw['accuracy']*100:5.2f}% | MF1={raw['macro_f1']:.4f} | FAR={raw['neutral_false_alarm_rate']*100:5.2f}% | ECE={raw['ece_15bins']:.4f} | Brier={raw['brier_score']:.4f} | CongRec={raw['per_class']['Congestion']['recall']*100:5.2f}%")
        print(f"  TempOnly (T={T_fit:.3f}, tau=0): Acc={temp_only['accuracy']*100:5.2f}% | MF1={temp_only['macro_f1']:.4f} | FAR={temp_only['neutral_false_alarm_rate']*100:5.2f}% | ECE={temp_only['ece_15bins']:.4f} | Brier={temp_only['brier_score']:.4f}")
        for mname, mobj in modes.items():
            if mobj:
                print(f"  {mname:22s} (tau={mobj['tau']:+.2f}): Acc={mobj['accuracy']*100:5.2f}% | MF1={mobj['macro_f1']:.4f} | FAR={mobj['neutral_false_alarm_rate']*100:5.2f}% | BinRec={mobj['binary_non_neutral_recall']*100:5.2f}% | FightF1={mobj['per_class']['Fight']['f1']:.4f} | PanicF1={mobj['per_class']['Panic']['f1']:.4f} | CongF1={mobj['per_class']['Congestion']['f1']:.4f}")

    val_out = BASE_OUT / "phase4_validation_comparison.json"
    with open(val_out, "w", encoding="utf-8") as f:
        json.dump(val_report, f, indent=2)
    print(f"\nSaved Validation-Only comparison to {val_out}")

    if args.run_confirmatory_test:
        print("\n=== RUNNING FROZEN CONFIRMATORY TEST EVALUATION (N=7,187 + Expanded) ===")
        test_report = {}
        for cname in args.candidates:
            cdir = cand_dirs.get(cname, BASE_OUT / cname)
            ckpt = cdir / "best_checkpoint.pt"
            if cname not in val_report or not ckpt.exists():
                continue
            tl_path = cdir / "test_logits.npy"
            tt_path = cdir / "test_targets.npy"
            if tl_path.exists() and tt_path.exists():
                tl = np.load(tl_path)
                tt = np.load(tt_path)
            else:
                tl, tt, ta = infer_logits(ckpt, test_hist, device)
                np.save(tl_path, tl)
                np.save(tt_path, tt)
                np.save(cdir / "test_alphas.npy", ta)

            vt = np.load(cdir / "val_targets.npy")
            val_prior = np.bincount(vt, minlength=5).astype(np.float64)
            val_prior /= np.sum(val_prior)

            modes = val_report[cname]["val_operating_modes"]
            test_modes = {}
            test_modes["raw"] = eval_with_calibration(tl, tt, 1.0, 0.0, val_prior, sign=1.0)
            for mname, mobj in modes.items():
                if mobj:
                    test_modes[mname] = eval_with_calibration(
                        tl, tt, mobj["temperature"], mobj["tau"], val_prior, sign=1.0
                    )
            hp_m = modes["high_precision_far8"]
            per_vid_te = per_video_breakdown(
                tl, tt, test_hist, hp_m["temperature"], hp_m["tau"], val_prior, sign=1.0
            ) if hp_m else {}
            per_ent_te = entity_type_breakdown(
                tl, tt, test_hist, hp_m["temperature"], hp_m["tau"], val_prior
            ) if hp_m else {}

            test_report[cname] = {
                "test_modes": test_modes,
                "test_per_video_hp": per_vid_te,
                "test_per_entity_type_hp": per_ent_te,
            }
            hp_te = test_modes.get("high_precision_far8")
            raw_te = test_modes["raw"]
            print(f"\n--- {cname} (Frozen Test N=7,187) ---")
            print(f"  Raw: Acc={raw_te['accuracy']*100:5.2f}% | MF1={raw_te['macro_f1']:.4f} | FAR={raw_te['neutral_false_alarm_rate']*100:5.2f}% | CongRec={raw_te['per_class']['Congestion']['recall']*100:5.2f}%")
            if hp_te:
                print(f"  HP:  Acc={hp_te['accuracy']*100:5.2f}% | MF1={hp_te['macro_f1']:.4f} | FAR={hp_te['neutral_false_alarm_rate']*100:5.2f}% | BinRec={hp_te['binary_non_neutral_recall']*100:5.2f}% | ECE={hp_te['ece_15bins']:.4f} | FightF1={hp_te['per_class']['Fight']['f1']:.4f} | CongF1={hp_te['per_class']['Congestion']['f1']:.4f}")

        test_out = BASE_OUT / "phase4_confirmatory_test_results.json"
        with open(test_out, "w", encoding="utf-8") as f:
            json.dump(test_report, f, indent=2)
        print(f"\nSaved Confirmatory Test results to {test_out}")


if __name__ == "__main__":
    main()
