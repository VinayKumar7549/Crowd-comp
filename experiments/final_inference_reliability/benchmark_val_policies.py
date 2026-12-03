#!/usr/bin/env python3
"""
benchmark_val_policies.py
=========================
STRICT VALIDATION-ONLY BENCHMARK (V02, V13, V25, V26, V28; N = 2,543 clips).
No Video 3 or Test split data is touched here.

Outputs under experiments/final_inference_reliability/:
  1. val_window_predictions.csv (per-window logits, unadjusted & calibrated probs)
  2. val_coverage_audit.json (legacy vs +2 fixed vs causal anchor coverage across V02,13,25,26,28)
  3. val_policy_comparison.csv & .json (Policies A, B, C grid + Temporal consistency)
  4. val_temporal_delay_analysis.csv (detection delay & brief event misses)
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(".").resolve()))
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from multimodal_network import CrowdMultimodalNetwork
from train_multimodal import SupervisedClipsDataset

OUT_DIR = Path("experiments/final_inference_reliability")
VAL_VIDEOS = ["V02", "V13", "V25", "V26", "V28"]
CLASS_NAMES = ["Neutral", "Panic", "Fight", "Congestion", "Abnormal"]


def audit_val_entity_coverage():
    """Compares legacy predict_video windowing vs +2 fixed vs causal anchor windowing across all 5 val videos."""
    vid_num_map = {"V02": 2, "V13": 13, "V25": 25, "V26": 26, "V28": 28}
    totals = Counter()
    by_type = defaultdict(Counter)

    for vid in VAL_VIDEOS:
        vdir = Path(f"outputs/Frame/{vid_num_map[vid]}")
        fe = list(csv.DictReader(open(vdir / "frame_entities.csv", encoding="utf-8")))
        frames_by_eid = defaultdict(set)
        type_by_eid = {}
        for r in fe:
            eid = r["entity_id"]
            frames_by_eid[eid].add(int(r["frame"]))
            type_by_eid[eid] = r["entity_type"]

        for eid, fset in frames_by_eid.items():
            totals["total_entities"] += 1
            et = type_by_eid[eid]
            by_type[et]["total"] += 1
            f0, f1 = min(fset), max(fset)
            span = f1 - f0 + 1
            if span >= 16:
                totals["span_ge16"] += 1
                by_type[et]["span_ge16"] += 1

            # 1. Legacy predict_video: range(f0, f1 - 16 + 1, 5)
            leg_wins = [s for s in range(f0, f1 - 16 + 1, 5)
                        if sum(1 for k in range(4) if (s + k * 5) in fset) >= 3]
            if leg_wins:
                totals["legacy_classified"] += 1
                by_type[et]["legacy_classified"] += 1

            # 2. +2 fixed step-5 matching manifest: range(f0, f1 - 16 + 2, 5)
            fix_wins = [s for s in range(f0, f1 - 16 + 2, 5)
                        if sum(1 for k in range(4) if (s + k * 5) in fset) >= 3]
            if fix_wins:
                totals["step5_fixed_classified"] += 1
                by_type[et]["step5_fixed_classified"] += 1

            # 3. Causal anchor at every frame t where entity is active and [t-15,t-10,t-5,t] has >=3 obs
            causal_wins = [t for t in range(f0 + 15, f1 + 1)
                           if (t in fset) and sum(1 for k in range(4) if (t - (3 - k) * 5) in fset) >= 3]
            if causal_wins:
                totals["causal_classified"] += 1
                by_type[et]["causal_classified"] += 1

    res = {
        "val_videos": VAL_VIDEOS,
        "totals": dict(totals),
        "by_type": {k: dict(v) for k, v in by_type.items()},
    }
    print("VALIDATION ENTITY COVERAGE AUDIT:", json.dumps(res, indent=2))
    with open(OUT_DIR / "val_coverage_audit.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res


def run_fp32_validation_inference():
    """Runs exact FP32 forward pass on the 2,543 manual_verified validation clips in chronological order."""
    val_clips = [
        r for r in csv.DictReader(open("final_dataset/supervised_clips_manifest.csv", encoding="utf-8"))
        if r["config_name"] == "fps5_t4_step5"
        and int(r["is_supervised_valid"]) == 1
        and r["video_id"] in VAL_VIDEOS
        and r["label_provenance"] == "manual_verified"
    ]
    # Sort strictly chronologically within each video/entity/segment
    val_clips.sort(key=lambda r: (r["video_id"], r["entity_id"], int(r["start_frame"])))

    norm_stats = torch.load("final_dataset/train_norm_stats.pt", map_location="cpu", weights_only=True)
    ds = SupervisedClipsDataset(val_clips, norm_stats["means"], norm_stats["stds"], norm_stats["feature_keys"], mode="fusion")
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load("models/best_multimodal_balanced_fusion_fps5_t4_step5.pt", map_location=device, weights_only=True)
    model = CrowdMultimodalNetwork(num_classes=5, num_numerical_features=21, mode="fusion", pretrained_visual=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    calib = json.load(open("experiments/balanced_fusion_v2/selected_calibration.json", encoding="utf-8"))
    tau = float(calib["tau"])
    log_prior = torch.tensor(np.log(np.array(calib["prior_vector"], dtype=np.float32) + 1e-12), device=device)

    all_raw_logits = []
    with torch.no_grad():
        for batch in loader:
            v = batch["visual"].to(device)
            n = batch["numerical"].to(device)
            m = batch["mask"].to(device)
            logits = model(v, n, m)
            all_raw_logits.append(logits.cpu().numpy())

    raw_logits = np.concatenate(all_raw_logits, axis=0)
    cal_logits = raw_logits - tau * log_prior.cpu().numpy()[None, :]

    def softmax(x):
        e = np.exp(x - np.max(x, axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    p_unadj = softmax(raw_logits)
    p_calib = softmax(cal_logits)

    csv_path = OUT_DIR / "val_window_predictions.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "clip_id", "video_id", "entity_id", "segment_id", "entity_type",
            "start_frame", "end_frame", "sampled_frames", "observed_mask",
            "true_class_id", "true_label",
            "unadj_pred", "calib_pred",
            "p_unadj_Neutral", "p_unadj_Panic", "p_unadj_Fight", "p_unadj_Congestion", "p_unadj_Abnormal",
            "p_calib_Neutral", "p_calib_Panic", "p_calib_Fight", "p_calib_Congestion", "p_calib_Abnormal",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for idx, clip in enumerate(val_clips):
            pu = p_unadj[idx]
            pc = p_calib[idx]
            w.writerow({
                "clip_id": clip["clip_id"],
                "video_id": clip["video_id"],
                "entity_id": clip["entity_id"],
                "segment_id": clip["segment_id"],
                "entity_type": clip["entity_type"],
                "start_frame": clip["start_frame"],
                "end_frame": clip["end_frame"],
                "sampled_frames": clip["sampled_frames"],
                "observed_mask": clip["observed_mask"],
                "true_class_id": clip["class_id"],
                "true_label": clip["behaviour_label"],
                "unadj_pred": CLASS_NAMES[int(np.argmax(pu))],
                "calib_pred": CLASS_NAMES[int(np.argmax(pc))],
                "p_unadj_Neutral": f"{pu[0]:.6f}",
                "p_unadj_Panic": f"{pu[1]:.6f}",
                "p_unadj_Fight": f"{pu[2]:.6f}",
                "p_unadj_Congestion": f"{pu[3]:.6f}",
                "p_unadj_Abnormal": f"{pu[4]:.6f}",
                "p_calib_Neutral": f"{pc[0]:.6f}",
                "p_calib_Panic": f"{pc[1]:.6f}",
                "p_calib_Fight": f"{pc[2]:.6f}",
                "p_calib_Congestion": f"{pc[3]:.6f}",
                "p_calib_Abnormal": f"{pc[4]:.6f}",
            })
    print(f"Saved {len(val_clips)} ordered validation window predictions to {csv_path}")
    return val_clips, p_unadj, p_calib


def compute_metrics(y_true: np.ndarray, preds: list[int], name: str, notes: str = "") -> dict:
    """
    preds[i] in {0,1,2,3,4} or -1 (Uncertain / Abstain).
    Abstentions are counted as:
      - NOT correct 5-class predictions (accuracy & per-class recall reflect misses honestly)
      - NOT Neutral false alarms (if true==0 and pred==-1, no abnormal alert was fired!)
      - Missed detections if true>=1 and pred==-1 (binary recall counts only true>=1 & pred>=1)
    """
    n = len(y_true)
    preds_arr = np.array(preds, dtype=int)
    uncertain_mask = (preds_arr == -1)
    n_unc = int(uncertain_mask.sum())
    coverage = (n - n_unc) / n

    # 5-class metrics mapping -1 to dummy sentinel 99 so TP=0 and never inflates any class precision
    y_eval = np.where(preds_arr == -1, 99, preds_arr)
    acc = float((preds_arr == y_true).mean())
    p_per, r_per, f1_per, s_per = precision_recall_fscore_support(y_true, y_eval, labels=[0, 1, 2, 3, 4], zero_division=0)
    macro_f1 = float(np.mean(f1_per))
    macro_rec = float(np.mean(r_per))
    macro_prec = float(np.mean(p_per))
    min_mean_rec = float(np.mean(r_per[1:]))

    # Binary non-Neutral detection metrics (pred in {1,2,3,4} = alert fired; -1 or 0 = no alert)
    true_abn = (y_true >= 1)
    pred_abn = (preds_arr >= 1)
    tp = int((true_abn & pred_abn).sum())
    fp = int((~true_abn & pred_abn).sum())
    fn = int((true_abn & ~pred_abn).sum())  # Includes Uncertain (-1) and Neutral (0) on true abnormal!
    tn = int((~true_abn & (preds_arr == 0)).sum())
    nu = int((~true_abn & uncertain_mask).sum())

    bin_rec = tp / max(1, int(true_abn.sum()))
    bin_prec = tp / max(1, (tp + fp))
    neut_fa = fp / max(1, int((~true_abn).sum()))

    return {
        "policy": name,
        "notes": notes,
        "n_clips": n,
        "coverage_pct": round(coverage * 100, 2),
        "abstention_pct": round((n_unc / n) * 100, 2),
        "neutral_uncertain_pct": round((nu / max(1, int((~true_abn).sum()))) * 100, 2),
        "accuracy_pct": round(acc * 100, 2),
        "macro_f1": round(macro_f1, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall_pct": round(macro_rec * 100, 2),
        "minority_mean_recall_pct": round(min_mean_rec * 100, 2),
        "binary_recall_pct": round(bin_rec * 100, 2),
        "binary_precision_pct": round(bin_prec * 100, 2),
        "neutral_fa_rate_pct": round(neut_fa * 100, 2),
        "neutral_false_alarms": fp,
        "neutral_recall_pct": round(float(r_per[0]) * 100, 2),
        "panic_recall_pct": round(float(r_per[1]) * 100, 2),
        "fight_recall_pct": round(float(r_per[2]) * 100, 2),
        "congestion_recall_pct": round(float(r_per[3]) * 100, 2),
        "abnormal_recall_pct": round(float(r_per[4]) * 100, 2),
    }


def apply_gate(probs: np.ndarray, mode_name: str, top_abn_thr=0.0, total_abn_thr=0.0, margin_thr=0.0, neutral_min_thr=0.50) -> list[int]:
    preds = []
    for p in probs:
        order = np.argsort(p)[::-1]
        c1, c2 = int(order[0]), int(order[1])
        p1, p2 = float(p[c1]), float(p[c2])
        margin = p1 - p2
        total_abn = 1.0 - float(p[0])
        if c1 == 0:
            # Neutral wins argmax: preserve Neutral if confident, else Uncertain if genuinely ambiguous
            if p1 >= neutral_min_thr:
                preds.append(0)
            else:
                preds.append(-1)
        else:
            # Non-Neutral alert must satisfy conservative alert criteria; otherwise Uncertain (NEVER forced Neutral!)
            if p1 >= top_abn_thr and total_abn >= total_abn_thr and margin >= margin_thr:
                preds.append(c1)
            else:
                preds.append(-1)
    return preds


def eval_temporal_policies(val_clips, probs, base_name: str, top_abn_thr=0.0, margin_thr=0.0):
    """Evaluates causal ordered temporal post-processing within each entity trajectory & computes onset delay."""
    # Group clip indices by (video_id, segment_id) preserving chronological start_frame
    groups = defaultdict(list)
    for idx, c in enumerate(val_clips):
        groups[(c["video_id"], c["segment_id"])].append(idx)

    y_true = np.array([int(c["class_id"]) for c in val_clips], dtype=int)
    n = len(val_clips)

    results = []

    # 1. Causal EMA smoothing (within contiguous segment, reset if start_frame gap > 15)
    for ema_alpha in [0.5, 0.4]:
        ema_preds = [-1] * n
        for key, idxs in groups.items():
            ema_p = None
            prev_sf = None
            for i in idxs:
                sf = int(val_clips[i]["start_frame"])
                if ema_p is None or (prev_sf is not None and sf - prev_sf > 15):
                    ema_p = probs[i].copy()
                else:
                    ema_p = ema_alpha * probs[i] + (1.0 - ema_alpha) * ema_p
                prev_sf = sf
                c1 = int(np.argmax(ema_p))
                s_idx = np.sort(ema_p)[::-1]
                if c1 == 0:
                    ema_preds[i] = 0 if ema_p[0] >= 0.50 else -1
                else:
                    if s_idx[0] >= top_abn_thr and (s_idx[0] - s_idx[1]) >= margin_thr:
                        ema_preds[i] = c1
                    else:
                        ema_preds[i] = -1
        results.append((
            compute_metrics(y_true, ema_preds, f"{base_name} + EMA(a={ema_alpha})", "Causal EMA within entity"),
            ema_preds
        ))

    # 2. K=2 consecutive valid window agreement for entering non-Neutral alert (step<=10 frames apart)
    for gap_lim, lbl in [(5, "2-Win Consec (step<=5)"), (15, "2-Win Spaced (gap<=15)")]:
        consec_preds = [-1] * n
        for key, idxs in groups.items():
            prev_c1 = None
            prev_sf = None
            for i in idxs:
                sf = int(val_clips[i]["start_frame"])
                p = probs[i]
                order = np.argsort(p)[::-1]
                c1 = int(order[0])
                p1, p2 = float(p[c1]), float(p[order[1]])
                gate_pass = (c1 == 0 and p1 >= 0.50) or (c1 >= 1 and p1 >= top_abn_thr and (p1 - p2) >= margin_thr)
                raw_c = c1 if gate_pass else -1

                if raw_c == 0:
                    consec_preds[i] = 0
                elif raw_c >= 1:
                    if prev_c1 == raw_c and prev_sf is not None and (sf - prev_sf) <= gap_lim:
                        consec_preds[i] = raw_c
                    else:
                        consec_preds[i] = -1  # pending confirmation -> Uncertain (never forced Neutral!)
                else:
                    consec_preds[i] = -1

                prev_c1 = raw_c if gate_pass else -1
                prev_sf = sf
        results.append((
            compute_metrics(y_true, consec_preds, f"{base_name} + {lbl}", "Requires 2 consecutive same alerts"),
            consec_preds
        ))

    # 3. Hysteresis (Enter >= enter_thr & margin; Stay >= stay_thr)
    hyst_preds = [-1] * n
    enter_thr = max(0.60, top_abn_thr)
    stay_thr = 0.45
    for key, idxs in groups.items():
        active_alert = None
        prev_sf = None
        for i in idxs:
            sf = int(val_clips[i]["start_frame"])
            if prev_sf is not None and (sf - prev_sf) > 15:
                active_alert = None
            p = probs[i]
            order = np.argsort(p)[::-1]
            c1 = int(order[0])
            p1, p2 = float(p[c1]), float(p[order[1]])
            if c1 == 0 and p1 >= 0.55:
                hyst_preds[i] = 0
                active_alert = None
            elif active_alert is not None and float(p[active_alert]) >= stay_thr and float(p[0]) < 0.55:
                hyst_preds[i] = active_alert
            elif c1 >= 1 and p1 >= enter_thr and (p1 - p2) >= margin_thr:
                hyst_preds[i] = c1
                active_alert = c1
            else:
                hyst_preds[i] = -1
                if c1 == 0:
                    active_alert = None
            prev_sf = sf
    results.append((
        compute_metrics(y_true, hyst_preds, f"{base_name} + Hysteresis(enter={enter_thr:.2f},stay={stay_thr:.2f})", "Hysteresis within entity"),
        hyst_preds
    ))

    # Measure Detection Delay per Ground-Truth Abnormal Segment
    # Compare raw calibrated/unadjusted vs each temporal policy
    delay_rows = []
    abn_segments = {k: idxs for k, idxs in groups.items() if int(val_clips[idxs[0]]["class_id"]) >= 1}
    raw_base = apply_gate(probs, "base", top_abn_thr=top_abn_thr, margin_thr=margin_thr, neutral_min_thr=0.50)

    for res_dict, tpreds in [("Raw Gate Base", raw_base)] + [(r[0]["policy"], r[1]) for r in results]:
        detected_segs = 0
        missed_segs = 0
        delays_frames = []
        brief_segs_total = 0
        brief_segs_missed = 0
        for key, idxs in abn_segments.items():
            seg_len_windows = len(idxs)
            is_brief = (seg_len_windows <= 3)
            if is_brief:
                brief_segs_total += 1
            first_end = int(val_clips[idxs[0]]["end_frame"])
            hit_end = None
            for idx in idxs:
                if tpreds[idx] >= 1:
                    hit_end = int(val_clips[idx]["end_frame"])
                    break
            if hit_end is not None:
                detected_segs += 1
                delays_frames.append(hit_end - first_end)
            else:
                missed_segs += 1
                if is_brief:
                    brief_segs_missed += 1
        delay_rows.append({
            "policy": res_dict,
            "total_abn_segments": len(abn_segments),
            "detected_abn_segments": detected_segs,
            "missed_abn_segments": missed_segs,
            "mean_delay_frames": round(float(np.mean(delays_frames)), 2) if delays_frames else None,
            "mean_delay_seconds": round(float(np.mean(delays_frames)) / 25.0, 3) if delays_frames else None,
            "max_delay_frames": int(np.max(delays_frames)) if delays_frames else None,
            "brief_segments_le3win": brief_segs_total,
            "brief_segments_missed": brief_segs_missed,
        })

    return [r[0] for r in results], delay_rows


def main():
    audit_val_entity_coverage()
    val_clips, p_unadj, p_calib = run_fp32_validation_inference()
    y_true = np.array([int(c["class_id"]) for c in val_clips], dtype=int)

    policy_rows = []
    # Policy A & B (Raw Softmax argmax, no Uncertainty abstention)
    preds_A = [int(np.argmax(p)) for p in p_unadj]
    preds_B = [int(np.argmax(p)) for p in p_calib]
    policy_rows.append(compute_metrics(y_true, preds_A, "Policy A: Balanced Unadjusted (tau=0.0)", "Standard argmax FP32"))
    policy_rows.append(compute_metrics(y_true, preds_B, "Policy B: Balanced Calibrated (tau=0.75)", "Standard argmax FP32 (Current Baseline)"))

    # Policy C Predefined Threshold Grid (Tested cleanly on both Unadjusted and Calibrated)
    grid = [
        ("C1_abn0.55", 0.55, 0.00, 0.00),
        ("C1_abn0.65", 0.65, 0.00, 0.00),
        ("C1_abn0.75", 0.75, 0.00, 0.00),
        ("C1_abn0.85", 0.85, 0.00, 0.00),
        ("C2_totAbn0.65_m0.15", 0.00, 0.65, 0.15),
        ("C2_totAbn0.75_m0.25", 0.00, 0.75, 0.25),
        ("C3_mild(0.55,m0.15)", 0.55, 0.55, 0.15),
        ("C3_mod(0.65,m0.20)", 0.65, 0.65, 0.20),
        ("C3_strict(0.75,m0.25)", 0.75, 0.75, 0.25),
        ("C3_ultra(0.85,m0.35)", 0.85, 0.85, 0.35),
    ]
    for pname, top_t, tot_t, m_t in grid:
        pr_u = apply_gate(p_unadj, pname, top_abn_thr=top_t, total_abn_thr=tot_t, margin_thr=m_t, neutral_min_thr=0.50)
        policy_rows.append(compute_metrics(y_true, pr_u, f"Policy C-Unadj: {pname}", f"tau=0.0, top>={top_t}, tot>={tot_t}, m>={m_t}"))

        pr_c = apply_gate(p_calib, pname, top_abn_thr=top_t, total_abn_thr=tot_t, margin_thr=m_t, neutral_min_thr=0.50)
        policy_rows.append(compute_metrics(y_true, pr_c, f"Policy C-Calib: {pname}", f"tau=0.75, top>={top_t}, tot>={tot_t}, m>={m_t}"))

    # Evaluate temporal consistency on top Unadjusted & Calibrated candidate gates
    t_res_u, d_rows_u = eval_temporal_policies(val_clips, p_unadj, "Unadj+Mod(0.65,m0.20)", top_abn_thr=0.65, margin_thr=0.20)
    t_res_c, d_rows_c = eval_temporal_policies(val_clips, p_calib, "Calib+Mod(0.65,m0.20)", top_abn_thr=0.65, margin_thr=0.20)
    t_res_u0, d_rows_u0 = eval_temporal_policies(val_clips, p_unadj, "Unadj(Raw)", top_abn_thr=0.0, margin_thr=0.0)
    t_res_c0, d_rows_c0 = eval_temporal_policies(val_clips, p_calib, "Calib(Raw)", top_abn_thr=0.0, margin_thr=0.0)

    all_rows = policy_rows + t_res_u0 + t_res_c0 + t_res_u + t_res_c
    all_delays = d_rows_u0 + d_rows_c0 + d_rows_u + d_rows_c

    with open(OUT_DIR / "val_policy_comparison.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    with open(OUT_DIR / "val_policy_comparison.json", "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)

    with open(OUT_DIR / "val_temporal_delay_analysis.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_delays[0].keys()))
        w.writeheader()
        w.writerows(all_delays)

    print("\n" + "=" * 100)
    print(f"{'Policy':<42} | {'Acc%':>6} | {'MF1':>6} | {'NeutFA%':>7} | {'BinRec%':>7} | {'BinPrec%':>8} | {'Cov%':>6} | {'Unc%':>6}")
    print("-" * 100)
    for r in all_rows:
        print(f"{r['policy']:<42} | {r['accuracy_pct']:6.2f} | {r['macro_f1']:6.4f} | {r['neutral_fa_rate_pct']:7.2f} | "
              f"{r['binary_recall_pct']:7.2f} | {r['binary_precision_pct']:8.2f} | {r['coverage_pct']:6.2f} | {r['abstention_pct']:6.2f}")
    print("\nTEMPORAL DELAY ANALYSIS:")
    for d in all_delays:
        print(" ", d)


if __name__ == "__main__":
    main()
