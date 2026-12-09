#!/usr/bin/env python3
"""
Phase 6D: Probability Calibration (Temperature Scaling, ECE, Brier), Confirmatory Evaluation,
Expanded-Only Evaluation (334 Val / 530 Test), and Phase 6B Modality Ablation
=============================================================================================
Isolated under experiments/stage6_summary/.
Selects operating calibration (T, tau) strictly on Frozen Validation (7,191), then runs ONE
locked confirmatory evaluation on Frozen Test (7,187) + separate Expanded-Only splits.
"""

from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from experiments.step5_best_model.model_step5 import CrowdMultimodalStep5
from experiments.step5_best_model.run_step5_experiment import Step5GentleDataset, FocalLossWithLabelSmoothing, evaluate_model

OUT_DIR = PROJECT_ROOT / "experiments" / "stage6_summary"
FULL_MANIFEST_PATH = PROJECT_ROOT / "experiments" / "final_expanded_training" / "supervised_clips_expanded.csv"
NORM_STATS_PATH = PROJECT_ROOT / "final_dataset" / "train_norm_stats.pt"
CLASS_NAMES = ["Neutral", "Panic", "Fight", "Congestion", "Abnormal"]


def compute_full_metrics(logits: np.ndarray, targets: np.ndarray, loss: float | None = None) -> dict:
    preds = np.argmax(logits, axis=-1)
    acc = float(np.mean(preds == targets))
    macro_f1 = float(f1_score(targets, preds, labels=list(range(5)), average="macro", zero_division=0))
    weighted_f1 = float(f1_score(targets, preds, labels=list(range(5)), average="weighted", zero_division=0))
    clf_rep = classification_report(
        targets, preds, labels=list(range(5)), target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    conf_mat = confusion_matrix(targets, preds, labels=list(range(5)))

    bin_targets = (targets > 0).astype(int)
    bin_preds = (preds > 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(bin_targets, bin_preds, labels=[0, 1]).ravel()
    far = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
    bin_rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    bin_prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0

    per_class = {
        cname: {
            "precision": float(clf_rep[cname]["precision"]),
            "recall": float(clf_rep[cname]["recall"]),
            "f1": float(clf_rep[cname]["f1-score"]),
            "support": int(clf_rep[cname]["support"]),
        }
        for cname in CLASS_NAMES
    }

    res = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "neutral_false_alarm_rate": far,
        "binary_non_neutral_recall": bin_rec,
        "binary_non_neutral_precision": bin_prec,
        "per_class": per_class,
        "confusion_matrix": conf_mat.tolist(),
    }
    if loss is not None:
        res["loss"] = float(loss)
    return res


def compute_ece_and_brier(logits: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> tuple[float, float, float]:
    """Computes NLL, 15-bin Expected Calibration Error (ECE), and multi-class Brier score."""
    t_logits = torch.from_numpy(logits).float()
    t_targets = torch.from_numpy(targets).long()
    nll = float(F.cross_entropy(t_logits, t_targets).item())
    probs = F.softmax(t_logits, dim=-1).numpy()

    # Multi-class Brier score: mean sum_c (p_c - y_c)^2
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(targets)), targets] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=-1)))

    # Top-confidence 15-bin ECE
    confs = np.max(probs, axis=-1)
    preds = np.argmax(probs, axis=-1)
    accs = (preds == targets).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == 0:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs > lo) & (confs <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / len(targets)) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
    return nll, float(ece), brier


def fit_temperature(val_logits: np.ndarray, val_targets: np.ndarray) -> float:
    """Fits scalar temperature T > 0 minimizing Validation NLL strictly on Val logits."""
    t_logits = torch.from_numpy(val_logits).float()
    t_targets = torch.from_numpy(val_targets).long()

    def obj(T):
        return float(F.cross_entropy(t_logits / T, t_targets).item())

    res = minimize_scalar(obj, bounds=(0.25, 5.0), method="bounded")
    return float(res.x)


def eval_with_calibration(logits: np.ndarray, targets: np.ndarray, T: float, tau: float, prior_vec: np.ndarray, sign: float = 1.0) -> dict:
    log_p = np.log(prior_vec + 1e-12)
    adj = (logits / T) + sign * tau * log_p
    m = compute_full_metrics(adj, targets)
    nll, ece, brier = compute_ece_and_brier(adj, targets)
    m["nll"] = nll
    m["ece_15bins"] = ece
    m["brier_score"] = brier
    m["temperature"] = float(T)
    m["tau"] = float(tau)
    return m


def per_video_breakdown(logits: np.ndarray, targets: np.ndarray, clips: list[dict], T: float, tau: float, prior_vec: np.ndarray, sign: float = 1.0) -> dict:
    log_p = np.log(prior_vec + 1e-12)
    adj = (logits / T) + sign * tau * log_p
    by_vid = defaultdict(list)
    for i, c in enumerate(clips):
        by_vid[c["video_id"]].append(i)
    out = {}
    for vid in sorted(by_vid.keys()):
        idx = np.array(by_vid[vid])
        m = compute_full_metrics(adj[idx], targets[idx])
        out[vid] = {
            "count": int(len(idx)),
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "neutral_far": m["neutral_false_alarm_rate"],
            "binary_threat_recall": m["binary_non_neutral_recall"],
            "fight_recall": m["per_class"]["Fight"]["recall"],
            "cong_recall": m["per_class"]["Congestion"]["recall"],
            "panic_recall": m["per_class"]["Panic"]["recall"],
        }
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load historical clips in exact manifest order to get video IDs for per-video breakdown + expanded-only clips
    val_hist_clips, test_hist_clips, val_exp_clips, test_exp_clips = [], [], [], []
    with open(FULL_MANIFEST_PATH, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["is_supervised_valid"]) != 1:
                continue
            part = r["partition"]
            is_h = int(r.get("is_historical_eval", 0)) == 1
            if part == "val":
                (val_hist_clips if is_h else val_exp_clips).append(r)
            elif part == "test":
                (test_hist_clips if is_h else test_exp_clips).append(r)

    assert len(val_hist_clips) == 7191 and len(test_hist_clips) == 7187
    print(f"Loaded clips: val_hist={len(val_hist_clips)}, test_hist={len(test_hist_clips)}, val_exp_only={len(val_exp_clips)}, test_exp_only={len(test_exp_clips)}")

    # Load saved logits across baselines & Stage 6 models
    def load_pair(base_dir: Path, prefix: str = ""):
        vl = np.load(base_dir / f"{prefix}val_logits.npy")
        vt = np.load(base_dir / f"{prefix}val_targets.npy")
        tl = np.load(base_dir / f"{prefix}test_logits.npy")
        tt = np.load(base_dir / f"{prefix}test_targets.npy")
        return vl, vt, tl, tt

    cb_vl = np.load(PROJECT_ROOT / "experiments/final_expanded_training/candidate_b_val_logits.npy")
    cb_vt = np.load(PROJECT_ROOT / "experiments/final_expanded_training/candidate_b_val_targets.npy")
    cb_tl = np.load(PROJECT_ROOT / "experiments/candidate_b_calibrated/test_logits.npy")
    cb_tt = np.load(PROJECT_ROOT / "experiments/candidate_b_calibrated/test_targets.npy")
    with open(PROJECT_ROOT / "experiments/candidate_b_calibrated/selected_calibration.json") as f:
        cb_cal = json.load(f)
    cb_prior = np.array(cb_cal["prior_vector"], dtype=np.float64)

    s5_vl, s5_vt, s5_tl, s5_tt = load_pair(PROJECT_ROOT / "experiments/step5_best_model")
    s6b_vl, s6b_vt, s6b_tl, s6b_tt = load_pair(PROJECT_ROOT / "experiments/step6b_entity_sampling")
    s6c_vl, s6c_vt, s6c_tl, s6c_tt = load_pair(PROJECT_ROOT / "experiments/step6c_feature_v2")

    val_counts = np.bincount(s6b_vt, minlength=5).astype(np.float64)
    val_prior = val_counts / np.sum(val_counts)

    # 1. Fit Temperature Scaling on Validation for Phase 6B Champion & Step 5
    T_6b = fit_temperature(s6b_vl, s6b_vt)
    T_s5 = fit_temperature(s5_vl, s5_vt)

    # Search tau under Temp Scaling on Validation ONLY (High-Precision: Val FAR <= 8%, max Val MF1)
    best_tau_6b_T = 0.0
    best_val_6b_T = None
    for tau in [round(0.02 * i, 2) for i in range(0, 61)]:
        m = eval_with_calibration(s6b_vl, s6b_vt, T_6b, tau, val_prior, sign=1.0)
        if m["neutral_false_alarm_rate"] <= 0.08:
            if best_val_6b_T is None or m["macro_f1"] > best_val_6b_T["macro_f1"]:
                best_tau_6b_T = tau
                best_val_6b_T = m

    # Export selected_calibration.json for Phase 6B Champion (compare T=1.0 vs fitted T on Val NLL/ECE/MF1)
    # Also check T=1.0 + tau=0.98 from Phase 6B
    val_6b_t1 = eval_with_calibration(s6b_vl, s6b_vt, 1.0, 0.98, val_prior, sign=1.0)
    print(f"Phase 6B Calibration Comparison on Val:")
    print(f"  T=1.000, tau=0.98 -> Val MF1={val_6b_t1['macro_f1']:.4f}, FAR={val_6b_t1['neutral_false_alarm_rate']*100:.2f}%, ECE={val_6b_t1['ece_15bins']:.4f}, Brier={val_6b_t1['brier_score']:.4f}")
    print(f"  T={T_6b:.3f}, tau={best_tau_6b_T:.2f} -> Val MF1={best_val_6b_T['macro_f1']:.4f}, FAR={best_val_6b_T['neutral_false_alarm_rate']*100:.2f}%, ECE={best_val_6b_T['ece_15bins']:.4f}, Brier={best_val_6b_T['brier_score']:.4f}")

    # Pick whichever has best Val Macro-F1 (or better ECE at equal MF1)
    use_temp_T, use_tau = (T_6b, best_tau_6b_T) if best_val_6b_T["macro_f1"] >= val_6b_t1["macro_f1"] else (1.0, 0.98)

    # Save Phase 6B selected_calibration.json for predict_video.py
    cal_payload = {
        "model": "Stage 6 Champion (Phase 6B: X3D-XS + Adaptive GMU + Focal Loss + Entity-Balanced Sampling)",
        "mode": "High-Precision + Temperature Scaling (Val FAR <= 8%)",
        "selected_tau": float(use_tau),
        "temperature": float(use_temp_T),
        "adjustment_sign": "add",
        "prior_name": "val_empirical_prior",
        "class_names": CLASS_NAMES,
        "val_empirical_prior": val_prior.tolist(),
        "adjustment_formula": f"logits / {use_temp_T:.3f} + {use_tau:.2f} * log(val_empirical_prior)",
    }
    with open(PROJECT_ROOT / "experiments/step6b_entity_sampling/selected_calibration.json", "w", encoding="utf-8") as f:
        json.dump(cal_payload, f, indent=2)

    summary = {
        "Candidate B (Raw tau=0.0)": {
            "val": eval_with_calibration(cb_vl, cb_vt, 1.0, 0.0, cb_prior, sign=-1.0),
            "test": eval_with_calibration(cb_tl, cb_tt, 1.0, 0.0, cb_prior, sign=-1.0),
        },
        "Candidate B (Calibrated tau=0.90)": {
            "val": eval_with_calibration(cb_vl, cb_vt, 1.0, 0.90, cb_prior, sign=-1.0),
            "test": eval_with_calibration(cb_tl, cb_tt, 1.0, 0.90, cb_prior, sign=-1.0),
        },
        "Step 5 (Raw tau=0.0)": {
            "val": eval_with_calibration(s5_vl, s5_vt, 1.0, 0.0, val_prior, sign=1.0),
            "test": eval_with_calibration(s5_tl, s5_tt, 1.0, 0.0, val_prior, sign=1.0),
        },
        "Step 5 (HP T=1.0, tau=0.40)": {
            "val": eval_with_calibration(s5_vl, s5_vt, 1.0, 0.40, val_prior, sign=1.0),
            "test": eval_with_calibration(s5_tl, s5_tt, 1.0, 0.40, val_prior, sign=1.0),
        },
        "Phase 6B (Raw tau=0.0)": {
            "val": eval_with_calibration(s6b_vl, s6b_vt, 1.0, 0.0, val_prior, sign=1.0),
            "test": eval_with_calibration(s6b_tl, s6b_tt, 1.0, 0.0, val_prior, sign=1.0),
        },
        "Phase 6B (HP T=1.0, tau=0.98)": {
            "val": eval_with_calibration(s6b_vl, s6b_vt, 1.0, 0.98, val_prior, sign=1.0),
            "test": eval_with_calibration(s6b_tl, s6b_tt, 1.0, 0.98, val_prior, sign=1.0),
        },
        f"Phase 6B (Temp+Prior T={T_6b:.3f}, tau={best_tau_6b_T:.2f})": {
            "val": eval_with_calibration(s6b_vl, s6b_vt, T_6b, best_tau_6b_T, val_prior, sign=1.0),
            "test": eval_with_calibration(s6b_tl, s6b_tt, T_6b, best_tau_6b_T, val_prior, sign=1.0),
        },
        "Phase 6C V2 (Raw tau=0.0)": {
            "val": eval_with_calibration(s6c_vl, s6c_vt, 1.0, 0.0, val_prior, sign=1.0),
            "test": eval_with_calibration(s6c_tl, s6c_tt, 1.0, 0.0, val_prior, sign=1.0),
        },
        "Phase 6C V2 (HP T=1.0, tau=0.92)": {
            "val": eval_with_calibration(s6c_vl, s6c_vt, 1.0, 0.92, val_prior, sign=1.0),
            "test": eval_with_calibration(s6c_tl, s6c_tt, 1.0, 0.92, val_prior, sign=1.0),
        },
    }

    # Per-video breakdown for Phase 6B Champion
    per_vid_6b = {
        "val_calibrated": per_video_breakdown(s6b_vl, s6b_vt, val_hist_clips, use_temp_T, use_tau, val_prior, sign=1.0),
        "test_calibrated": per_video_breakdown(s6b_tl, s6b_tt, test_hist_clips, use_temp_T, use_tau, val_prior, sign=1.0),
        "test_raw": per_video_breakdown(s6b_tl, s6b_tt, test_hist_clips, 1.0, 0.0, val_prior, sign=1.0),
    }

    # Run Phase 6B zero-training causal modality ablation + Expanded-Only (334 Val / 530 Test) evaluation
    ns = torch.load(NORM_STATS_PATH, map_location="cpu", weights_only=True)
    norm_means = ns["means"].numpy()
    norm_stds = ns["stds"].numpy()
    feature_keys = list(ns["feature_keys"])

    model_6b = CrowdMultimodalStep5(
        num_classes=5, num_numerical_features=len(feature_keys), pretrained_visual=False,
        visual_dropout=0.30, head_dropout=0.30, fusion_dim=256, modality_drop_p=0.10
    ).to(device)
    ckpt_6b = torch.load(PROJECT_ROOT / "experiments/step6b_entity_sampling/best_checkpoint.pt", map_location=device, weights_only=False)
    model_6b.load_state_dict(ckpt_6b["model_state_dict"])
    model_6b.eval()

    # Expanded-Only evaluation (334 Val / 530 Test)
    val_exp_ds = Step5GentleDataset(val_exp_clips, norm_means, norm_stds, feature_keys, is_training=False)
    test_exp_ds = Step5GentleDataset(test_exp_clips, norm_means, norm_stds, feature_keys, is_training=False)
    val_exp_loader = DataLoader(val_exp_ds, batch_size=32, shuffle=False, num_workers=0)
    test_exp_loader = DataLoader(test_exp_ds, batch_size=32, shuffle=False, num_workers=0)
    crit = FocalLossWithLabelSmoothing(gamma=1.5, label_smoothing=0.05)

    _, val_exp_logits, val_exp_targets, _ = evaluate_model(model_6b, val_exp_loader, crit, device)
    _, test_exp_logits, test_exp_targets, _ = evaluate_model(model_6b, test_exp_loader, crit, device)

    expanded_only_eval = {
        "val_expanded_only_334_raw": eval_with_calibration(val_exp_logits, val_exp_targets, 1.0, 0.0, val_prior, sign=1.0),
        "val_expanded_only_334_cal": eval_with_calibration(val_exp_logits, val_exp_targets, use_temp_T, use_tau, val_prior, sign=1.0),
        "test_expanded_only_530_raw": eval_with_calibration(test_exp_logits, test_exp_targets, 1.0, 0.0, val_prior, sign=1.0),
        "test_expanded_only_530_cal": eval_with_calibration(test_exp_logits, test_exp_targets, use_temp_T, use_tau, val_prior, sign=1.0),
    }

    # Causal zero-training ablation on Phase 6B Val (zeroing visual or numerical inputs)
    val_hist_ds = Step5GentleDataset(val_hist_clips, norm_means, norm_stds, feature_keys, is_training=False)
    val_hist_loader = DataLoader(val_hist_ds, batch_size=32, shuffle=False, num_workers=0)

    def run_zero_ablation(zero_vis: bool, zero_num: bool):
        all_l = []
        with torch.no_grad():
            for batch in val_hist_loader:
                bv = torch.zeros_like(batch["visual"]).to(device) if zero_vis else batch["visual"].to(device)
                bn = torch.zeros_like(batch["numerical"]).to(device) if zero_num else batch["numerical"].to(device)
                bm = batch["mask"].to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model_6b(bv, bn, bm).float()
                all_l.append(logits.cpu().numpy())
        l_np = np.concatenate(all_l, axis=0)
        return eval_with_calibration(l_np, s6b_vt, 1.0, 0.0, val_prior, sign=1.0)

    phase6b_ablation = {
        "val_full_multimodal": summary["Phase 6B (Raw tau=0.0)"]["val"],
        "val_visual_only_zero_num": run_zero_ablation(zero_vis=False, zero_num=True),
        "val_numerical_only_zero_vis": run_zero_ablation(zero_vis=True, zero_num=False),
    }

    payload = {
        "selected_champion": "Phase 6B (X3D-XS + Adaptive GMU + Focal Loss + Entity-Balanced Sampling, v1 schema)",
        "selected_calibration": cal_payload,
        "model_comparison": summary,
        "phase6b_causal_modality_ablation": phase6b_ablation,
        "phase6b_per_video_breakdown": per_vid_6b,
        "phase6b_expanded_only_eval": expanded_only_eval,
    }
    with open(OUT_DIR / "stage6_evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n=== STAGE 6 CALIBRATION & COMPARISON SUMMARY ===")
    for k, v in summary.items():
        vm, tm = v["val"], v["test"]
        print(f"{k:54s} | VAL: Acc={vm['accuracy']*100:5.2f} MF1={vm['macro_f1']:.4f} FAR={vm['neutral_false_alarm_rate']*100:5.2f} ECE={vm['ece_15bins']:.4f} Brier={vm['brier_score']:.4f} | TEST: Acc={tm['accuracy']*100:5.2f} MF1={tm['macro_f1']:.4f} FAR={tm['neutral_false_alarm_rate']*100:5.2f} ECE={tm['ece_15bins']:.4f} Brier={tm['brier_score']:.4f}")
    print("\n=== PHASE 6B MODALITY ABLATION (VAL 7,191) ===")
    for k, m in phase6b_ablation.items():
        print(f"  {k:28s}: MF1={m['macro_f1']:.4f} | FAR={m['neutral_false_alarm_rate']*100:.2f}% | FightF1={m['per_class']['Fight']['f1']:.4f}")
    print("\n=== EXPANDED-ONLY SPLIT (PHASE 6B) ===")
    for k, m in expanded_only_eval.items():
        print(f"  {k:32s}: Acc={m['accuracy']*100:.2f}% | MF1={m['macro_f1']:.4f} | FAR={m['neutral_false_alarm_rate']*100:.2f}%")


if __name__ == "__main__":
    main()
