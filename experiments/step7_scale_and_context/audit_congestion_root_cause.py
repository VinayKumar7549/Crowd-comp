#!/usr/bin/env python3
"""
Stage 7 — Phase 5 Root-Cause Audit: Why Validation Congestion Fails (0/785 in Phase 6B)
=======================================================================================
1. Audits Congestion breakdown across Train / Val / Test by video_id & entity_type.
2. Audits Phase 6B predictions and gate weights on Val Congestion vs Val Neutral (same videos V25/V26).
3. Compares 21-D numerical feature distributions (+ group_size) across:
   - Train Congestion (V19/V20 vs V10/V11 vs all)
   - Val Congestion (V25/V26, isolated_person vs multi-person)
   - Val Neutral in V25/V26 (same cameras!) & all Val Neutral
   - Test Congestion (V18)
4. Generates visual contact sheets comparing actual 160x160 tight patches vs full CCTV frames vs 2.2x context crops.
"""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = PROJECT_ROOT / "experiments" / "step7_scale_and_context"
VIS_DIR = OUT_DIR / "visual_audit"
MANIFEST_PATH = PROJECT_ROOT / "experiments" / "final_expanded_training" / "supervised_clips_expanded.csv"
NORM_STATS_PATH = PROJECT_ROOT / "final_dataset" / "train_norm_stats.pt"
PHASE6B_DIR = PROJECT_ROOT / "experiments" / "step6b_entity_sampling"
CLASS_NAMES = ["Neutral", "Panic", "Fight", "Congestion", "Abnormal"]


def load_entity_features(entity_ids: set[str], feature_keys: list[str]) -> dict[str, dict[int, dict]]:
    """Loads features.csv only for the specified entity_ids (fast)."""
    cache = {}
    for eid in sorted(entity_ids):
        fpath = PROJECT_ROOT / "entities" / eid / "features.csv"
        if not fpath.exists():
            continue
        fmap = {}
        with open(fpath, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                fr = int(float(r["frame"]))
                vals = []
                for k in feature_keys:
                    try:
                        v = float(r.get(k, 0.0) or 0.0)
                        if not np.isfinite(v):
                            v = 0.0
                    except ValueError:
                        v = 0.0
                    vals.append(v)
                fmap[fr] = {
                    "feats": np.array(vals, dtype=np.float32),
                    "bbox": [
                        float(r.get("bbox_x1", 0) or 0),
                        float(r.get("bbox_y1", 0) or 0),
                        float(r.get("bbox_x2", 0) or 0),
                        float(r.get("bbox_y2", 0) or 0),
                    ],
                    "group_size": float(r.get("group_size", 1) or 1),
                }
        cache[eid] = fmap
    return cache


def summarize_clip_features(clips: list[dict], feat_cache: dict, feature_keys: list[str]) -> dict:
    vecs = []
    gsizes = []
    for c in clips:
        eid = c["entity_id"]
        frames = json.loads(c["sampled_frames"])
        mask = json.loads(c["observed_mask"])
        fmap = feat_cache.get(eid, {})
        c_vecs = []
        for fn, m in zip(frames, mask):
            if m > 0.5 and fn in fmap:
                c_vecs.append(fmap[fn]["feats"])
                gsizes.append(fmap[fn]["group_size"])
        if c_vecs:
            vecs.append(np.mean(c_vecs, axis=0))
    if not vecs:
        return {"count": 0}
    arr = np.stack(vecs, axis=0)
    stats = {"count": len(vecs), "mean_group_size": float(np.mean(gsizes)) if gsizes else 1.0}
    focus_feats = [
        "speed", "acceleration", "direction_change", "bbox_width", "bbox_height", "bbox_area",
        "density", "spatial_dispersion", "mean_individual_speed", "std_individual_speed",
        "velocity_dispersion", "directional_coherence", "area_change", "density_change",
    ]
    for k in focus_feats:
        idx = feature_keys.index(k)
        col = arr[:, idx]
        stats[k] = {
            "mean": float(np.mean(col)),
            "std": float(np.std(col)),
            "median": float(np.median(col)),
            "p10": float(np.percentile(col, 10)),
            "p90": float(np.percentile(col, 90)),
        }
    return stats


def make_patch_contact_sheet(examples: list[tuple[str, dict]], out_path: Path):
    """6 rows x 4 temporal frames of 160x160 patches saved for direct visual inspection."""
    cell_w, cell_h = 160, 160
    label_w = 340
    margin = 6
    rows = len(examples)
    cols = 4
    canvas = np.full(
        (rows * (cell_h + margin) + 40, label_w + cols * (cell_w + margin) + 20, 3),
        245,
        dtype=np.uint8,
    )
    cv2.putText(
        canvas,
        "Model Visual Input Audit (Actual 4-Frame 160x160 Entity Patches at 12.5 FPS)",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (20, 20, 20),
        2,
    )
    for r_idx, (title, clip) in enumerate(examples):
        y0 = 40 + r_idx * (cell_h + margin)
        eid = clip["entity_id"]
        frames = json.loads(clip["sampled_frames"])
        mask = json.loads(clip["observed_mask"])
        lines = title.split("|")
        for li, ltxt in enumerate(lines[:3]):
            cv2.putText(
                canvas, ltxt.strip(), (12, y0 + 42 + li * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (25, 25, 25), 1
            )
        for c_idx, (fn, m) in enumerate(zip(frames, mask)):
            x0 = label_w + c_idx * (cell_w + margin)
            p_path = PROJECT_ROOT / "entities" / eid / "patches" / f"{eid}_f{fn:04d}.jpg"
            if m > 0.5 and p_path.exists():
                img = cv2.imread(str(p_path))
                if img is not None:
                    if img.shape[:2] != (cell_h, cell_w):
                        img = cv2.resize(img, (cell_w, cell_h))
                    canvas[y0 : y0 + cell_h, x0 : x0 + cell_w] = img
                    cv2.putText(
                        canvas, f"f{fn}", (x0 + 5, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1
                    )
                    continue
            cv2.rectangle(canvas, (x0, y0), (x0 + cell_w, y0 + cell_h), (180, 180, 180), -1)
            cv2.putText(canvas, "MASK=0", (x0 + 38, y0 + 85), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 60, 60), 1)
    cv2.imwrite(str(out_path), canvas)


def make_context_comparison_sheet(examples: list[tuple[str, dict]], feat_cache: dict, out_path: Path):
    """Side-by-side: Full frame with bbox | Tight 160x160 patch | Expanded 2.4x context crop (160x160)."""
    rows = len(examples)
    full_w, full_h = 320, 210
    patch_sz = 210
    ctx_sz = 210
    label_w = 240
    gap = 12
    W = label_w + full_w + patch_sz + ctx_sz + 4 * gap + 20
    H = 45 + rows * (full_h + gap)
    canvas = np.full((H, W, 3), 245, dtype=np.uint8)
    headers = [
        (12, "Sequence / Entity"),
        (label_w, "Original CCTV Frame (Yellow BBox)"),
        (label_w + full_w + gap, "Current Model Crop (~1.08x)"),
        (label_w + full_w + patch_sz + 2 * gap, "Expanded Context (~2.4x)"),
    ]
    for hx, htxt in headers:
        cv2.putText(canvas, htxt, (hx, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (20, 20, 20), 2)

    for r_idx, (title, clip) in enumerate(examples):
        y0 = 45 + r_idx * (full_h + gap)
        eid = clip["entity_id"]
        vid_num = str(int(clip["video_id"][1:]))
        frames = json.loads(clip["sampled_frames"])
        mask = json.loads(clip["observed_mask"])
        fn = next((f for f, m in zip(frames, mask) if m > 0.5), frames[0])
        for li, ltxt in enumerate(title.split("|")):
            cv2.putText(canvas, ltxt.strip(), (12, y0 + 45 + li * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (25, 25, 25), 1)

        src_path = PROJECT_ROOT / "datasets" / "Frame" / "Frame" / vid_num / f"{fn}.jpg"
        p_path = PROJECT_ROOT / "entities" / eid / "patches" / f"{eid}_f{fn:04d}.jpg"
        bbox = feat_cache.get(eid, {}).get(fn, {}).get("bbox", None)

        x_full = label_w
        x_patch = label_w + full_w + gap
        x_ctx = label_w + full_w + patch_sz + 2 * gap

        if src_path.exists():
            src = cv2.imread(str(src_path))
            if src is not None:
                sh, sw = src.shape[:2]
                vis_full = src.copy()
                if bbox is not None:
                    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
                    cv2.rectangle(vis_full, (x1, y1), (x2, y2), (0, 255, 255), 3)
                    # Expanded 2.4x square crop centered on bbox
                    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    side = max(x2 - x1, y2 - y1) * 2.4
                    cx1 = max(0, int(round(cx - side / 2)))
                    cy1 = max(0, int(round(cy - side / 2)))
                    cx2 = min(sw, int(round(cx + side / 2)))
                    cy2 = min(sh, int(round(cy + side / 2)))
                    ctx_crop = src[cy1:cy2, cx1:cx2]
                    if ctx_crop.size > 0:
                        canvas[y0 : y0 + ctx_sz, x_ctx : x_ctx + ctx_sz] = cv2.resize(ctx_crop, (ctx_sz, ctx_sz))
                canvas[y0 : y0 + full_h, x_full : x_full + full_w] = cv2.resize(vis_full, (full_w, full_h))
        if p_path.exists():
            p_img = cv2.imread(str(p_path))
            if p_img is not None:
                canvas[y0 : y0 + patch_sz, x_patch : x_patch + patch_sz] = cv2.resize(p_img, (patch_sz, patch_sz))

    cv2.imwrite(str(out_path), canvas)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    ns = torch.load(NORM_STATS_PATH, map_location="cpu", weights_only=True)
    feature_keys = list(ns["feature_keys"])

    train_clips, val_hist, test_hist = [], [], []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["is_supervised_valid"]) != 1:
                continue
            part = r["partition"]
            is_h = int(r["is_historical_eval"]) == 1
            if part == "train":
                train_clips.append(r)
            elif part == "val" and is_h:
                val_hist.append(r)
            elif part == "test" and is_h:
                test_hist.append(r)

    assert len(val_hist) == 7191 and len(test_hist) == 7187

    # Load Phase 6B predictions on Val (7,191)
    val_logits = np.load(PHASE6B_DIR / "val_logits.npy")
    val_targets = np.load(PHASE6B_DIR / "val_targets.npy")
    alphas_path = PHASE6B_DIR / "val_alphas.npy"
    val_alphas = np.load(alphas_path) if alphas_path.exists() else None
    with open(PHASE6B_DIR / "selected_calibration.json", "r", encoding="utf-8") as f:
        cal = json.load(f)
    prior = np.array(cal["val_empirical_prior"], dtype=np.float64)
    cal_logits = val_logits / float(cal["temperature"]) + float(cal["selected_tau"]) * np.log(prior + 1e-12)
    raw_preds = np.argmax(val_logits, axis=-1)
    cal_preds = np.argmax(cal_logits, axis=-1)

    # Phase 6B predictions specifically on Val Congestion (class 3, N=785)
    val_cong_idx = [i for i, c in enumerate(val_hist) if c["behaviour_label"] == "Congestion"]
    cong_pred_breakdown = defaultdict(lambda: {"count": 0, "raw_pred_counts": Counter(), "cal_pred_counts": Counter(), "alphas_vis": [], "alphas_num": []})
    for idx in val_cong_idx:
        c = val_hist[idx]
        key = f"{c['video_id']}|{c['entity_type']}"
        cong_pred_breakdown[key]["count"] += 1
        cong_pred_breakdown[key]["raw_pred_counts"][CLASS_NAMES[int(raw_preds[idx])]] += 1
        cong_pred_breakdown[key]["cal_pred_counts"][CLASS_NAMES[int(cal_preds[idx])]] += 1
        if val_alphas is not None:
            cong_pred_breakdown[key]["alphas_vis"].append(float(val_alphas[idx, 0]))
            cong_pred_breakdown[key]["alphas_num"].append(float(val_alphas[idx, 1]))

    cong_pred_summary = {}
    for k, v in sorted(cong_pred_breakdown.items()):
        cong_pred_summary[k] = {
            "count": v["count"],
            "raw_pred_counts": dict(v["raw_pred_counts"]),
            "cal_pred_counts": dict(v["cal_pred_counts"]),
            "mean_alpha_vis": round(float(np.mean(v["alphas_vis"])), 4) if v["alphas_vis"] else None,
            "mean_alpha_num": round(float(np.mean(v["alphas_num"])), 4) if v["alphas_num"] else None,
        }

    # Feature audit cohorts
    tr_cong = [c for c in train_clips if c["behaviour_label"] == "Congestion"]
    tr_cong_v1920 = [c for c in tr_cong if c["video_id"] in ("V19", "V20")]
    tr_cong_other = [c for c in tr_cong if c["video_id"] not in ("V19", "V20")]
    val_cong = [c for c in val_hist if c["behaviour_label"] == "Congestion"]
    val_cong_iso = [c for c in val_cong if c["entity_type"] == "isolated_person"]
    val_cong_grp = [c for c in val_cong if c["entity_type"] != "isolated_person"]
    val_neu_v2526 = [c for c in val_hist if c["behaviour_label"] == "Neutral" and c["video_id"] in ("V25", "V26")]
    val_neu_v2526_iso = [c for c in val_neu_v2526 if c["entity_type"] == "isolated_person"]
    val_neu_all = [c for c in val_hist if c["behaviour_label"] == "Neutral"]
    te_cong = [c for c in test_hist if c["behaviour_label"] == "Congestion"]
    te_cong_iso = [c for c in te_cong if c["entity_type"] == "isolated_person"]

    all_cohorts = {
        "train_congestion_all": tr_cong,
        "train_congestion_V19_V20": tr_cong_v1920,
        "train_congestion_other_V01_V10_V11_V14": tr_cong_other,
        "val_congestion_all": val_cong,
        "val_congestion_V25": [c for c in val_cong if c["video_id"] == "V25"],
        "val_congestion_V26": [c for c in val_cong if c["video_id"] == "V26"],
        "val_congestion_isolated_person": val_cong_iso,
        "val_congestion_small_group_or_cluster": val_cong_grp,
        "val_neutral_same_scenes_V25_V26_iso": val_neu_v2526_iso,
        "val_neutral_all": val_neu_all,
        "test_congestion_V18_all": te_cong,
        "test_congestion_V18_iso": te_cong_iso,
    }

    needed_eids = set()
    for clist in all_cohorts.values():
        for c in clist:
            needed_eids.add(c["entity_id"])
    print(f"Loading features.csv for {len(needed_eids)} relevant entities...")
    feat_cache = load_entity_features(needed_eids, feature_keys)

    feat_summary = {}
    for cname, clist in all_cohorts.items():
        feat_summary[cname] = summarize_clip_features(clist, feat_cache, feature_keys)

    # Check clip overlap with annotations in V25/V26 (isolated vs group counts across all classes)
    v25_26_class_by_type = dict(
        Counter((c["video_id"], c["behaviour_label"], c["entity_type"]) for c in val_hist if c["video_id"] in ("V25", "V26"))
    )
    v25_26_str = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(v25_26_class_by_type.items())}

    # Select clean middle-window examples for visual contact sheets
    def pick_mid(clist):
        return clist[len(clist) // 2] if clist else None

    patch_examples = []
    for title, clist in [
        ("Train V19 | isolated_person | Congestion", [c for c in tr_cong if c["video_id"] == "V19" and c["entity_type"] == "isolated_person"]),
        ("Train V20 | crowd_cluster | Congestion", [c for c in tr_cong if c["video_id"] == "V20" and c["entity_type"] == "crowd_cluster"]),
        ("Train V11 | crowd_cluster | Congestion", [c for c in tr_cong if c["video_id"] == "V11"]),
        ("Val V25 | isolated_person | Phase6B->Neutral", [c for c in val_cong if c["video_id"] == "V25" and c["entity_type"] == "isolated_person"]),
        ("Val V26 | isolated_person | Phase6B->Neutral", [c for c in val_cong if c["video_id"] == "V26" and c["entity_type"] == "isolated_person"]),
        ("Test V18 | isolated_person | Congestion", te_cong_iso),
    ]:
        ex = pick_mid(clist)
        if ex is not None:
            patch_examples.append((f"{title} ({ex['entity_id']})", ex))

    ctx_examples = []
    for title, clist in [
        ("Train V19 | isolated_person", [c for c in tr_cong if c["video_id"] == "V19" and c["entity_type"] == "isolated_person"]),
        ("Val V25 | isolated_person", [c for c in val_cong if c["video_id"] == "V25" and c["entity_type"] == "isolated_person"]),
        ("Val V26 | isolated_person", [c for c in val_cong if c["video_id"] == "V26" and c["entity_type"] == "isolated_person"]),
        ("Test V18 | isolated_person", te_cong_iso),
    ]:
        ex = pick_mid(clist)
        if ex is not None:
            ctx_examples.append((f"{title} | {ex['entity_id']}", ex))

    make_patch_contact_sheet(patch_examples, VIS_DIR / "congestion_patch_comparison.png")
    make_context_comparison_sheet(ctx_examples, feat_cache, VIS_DIR / "congestion_context_comparison.png")

    audit_report = {
        "phase6b_val_congestion_predictions_by_video_type": cong_pred_summary,
        "v25_v26_val_label_by_entity_type": v25_26_str,
        "feature_cohort_comparison": feat_summary,
        "visual_sheets": [
            str(VIS_DIR / "congestion_patch_comparison.png"),
            str(VIS_DIR / "congestion_context_comparison.png"),
        ],
    }
    out_json = OUT_DIR / "phase5_congestion_root_cause_audit.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)

    print("\n=== PHASE 6B VAL CONGESTION PREDICTION BREAKDOWN ===")
    for k, v in cong_pred_summary.items():
        av_s = f"{v['mean_alpha_vis']:.3f}" if v["mean_alpha_vis"] is not None else "n/a"
        print(f"{k:26s} | n={v['count']:3d} | raw={v['raw_pred_counts']} | cal={v['cal_pred_counts']} | alpha_vis={av_s}")

    print("\n=== KEY KINEMATIC / DENSITY MEANS BY COHORT ===")
    for cname in [
        "train_congestion_V19_V20",
        "train_congestion_other_V01_V10_V11_V14",
        "val_congestion_isolated_person",
        "val_congestion_small_group_or_cluster",
        "val_neutral_same_scenes_V25_V26_iso",
        "test_congestion_V18_iso",
    ]:
        s = feat_summary[cname]
        if s["count"] == 0:
            continue
        print(
            f"{cname:40s} | n={s['count']:4d} | gsz={s['mean_group_size']:.2f} | "
            f"spd={s['speed']['mean']:6.1f} | dens={s['density']['mean']:.6f} | "
            f"area={s['bbox_area']['mean']:7.0f} | coh={s['directional_coherence']['mean']:.3f}"
        )
    print(f"\nSaved {out_json} and visual sheets in {VIS_DIR}")


if __name__ == "__main__":
    main()
