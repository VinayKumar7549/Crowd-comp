#!/usr/bin/env python3
"""
Stage 7 — Phase 1 & Phase 2 Audit + Dataset Scale Builder
=========================================================
Audits raw training/val/test counts, unique entities, unique annotation intervals,
unique contributing videos, Stage 6B (K=4000) actual sampler behavior, and
compares K=4000 vs K=5000 (25,000/epoch) vs K=10000 (50,000/epoch) configurations.
Saves machine-readable audit & config summaries under experiments/step7_scale_and_context/.
"""

from collections import Counter, defaultdict
import csv
import glob
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from experiments.step6b_entity_sampling.run_step6b_experiment import build_entity_epoch_clips

OUT_DIR = PROJECT_ROOT / "experiments" / "step7_scale_and_context"
MANIFEST_PATH = PROJECT_ROOT / "experiments" / "final_expanded_training" / "supervised_clips_expanded.csv"
STEP6B_LOG = PROJECT_ROOT / "experiments" / "step6b_entity_sampling" / "training_log.json"
STEP6B_DS = PROJECT_ROOT / "experiments" / "step6b_entity_sampling" / "dataset_summary.json"
CLASS_NAMES = ["Neutral", "Panic", "Fight", "Congestion", "Abnormal"]


def load_annotation_intervals() -> dict[tuple[str, str], list[tuple[int, int]]]:
    """Loads (entity_id, label) -> [(start_frame, end_frame), ...] from entities/*/annotations.csv."""
    intervals = defaultdict(list)
    for ann_path in sorted(glob.glob(str(PROJECT_ROOT / "entities" / "*" / "annotations.csv"))):
        with open(ann_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                eid = r.get("entity_id", "").strip()
                lbl = r.get("behaviour_label", r.get("label", "")).strip()
                try:
                    s = int(float(r.get("start_frame", 0)))
                    e = int(float(r.get("end_frame", 0)))
                except ValueError:
                    continue
                if eid and lbl:
                    intervals[(eid, lbl)].append((s, e))
    return intervals


def load_manifest_splits():
    train_clips, val_hist, test_hist, val_exp, test_exp = [], [], [], [], []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row["is_supervised_valid"]) != 1:
                continue
            part = row["partition"]
            hist = int(row["is_historical_eval"])
            if part == "train":
                train_clips.append(row)
            elif part == "val":
                if hist == 1:
                    val_hist.append(row)
                else:
                    val_exp.append(row)
            elif part == "test":
                if hist == 1:
                    test_hist.append(row)
                else:
                    test_exp.append(row)
    return train_clips, val_hist, test_hist, val_exp, test_exp


def count_intervals_hit(clips: list[dict], ann_intervals: dict) -> tuple[dict[str, int], dict[str, int]]:
    """Counts unique (entity_id, label, interval_idx) touched by valid clips per class."""
    hit_per_class = defaultdict(set)
    unmatched = Counter()
    seen_clip_ids = set()
    for c in clips:
        cid = c["clip_id"]
        if cid in seen_clip_ids:
            continue
        seen_clip_ids.add(cid)
        lbl = c["behaviour_label"]
        eid = c["entity_id"]
        sf, ef = int(c["start_frame"]), int(c["end_frame"])
        ivs = ann_intervals.get((eid, lbl), [])
        matched = False
        for idx, (is_f, ie_f) in enumerate(ivs):
            if not (ef < is_f or sf > ie_f):
                hit_per_class[lbl].add((eid, idx))
                matched = True
        if not matched:
            unmatched[lbl] += 1
    return {cname: len(hit_per_class[cname]) for cname in CLASS_NAMES}, dict(unmatched)


def analyze_sampler_scale(train_clips: list[dict], ann_intervals: dict, target_k: int, max_per_entity: int, epochs: int) -> dict:
    single_epoch, _ = build_entity_epoch_clips(
        train_clips, target_k_per_class=target_k, max_per_entity=max_per_entity, hard_neutral_ratio=0.60, seed=101
    )
    multi_epoch = []
    for ep in range(1, epochs + 1):
        ep_clips, _ = build_entity_epoch_clips(
            train_clips, target_k_per_class=target_k, max_per_entity=max_per_entity, hard_neutral_ratio=0.60, seed=100 + ep
        )
        multi_epoch.extend(ep_clips)

    def summarize_pool(pool):
        by_cls = defaultdict(list)
        for r in pool:
            by_cls[r["behaviour_label"]].append(r)
        out = {}
        for cname in CLASS_NAMES:
            sub = by_cls[cname]
            unique_clips = len(set(r["clip_id"] for r in sub))
            unique_entities = len(set(r["entity_id"] for r in sub))
            unique_videos = len(set(r["video_id"] for r in sub))
            upsampled = sum(1 for r in sub if int(r.get("is_upsampled_copy", 0)) == 1)
            dup_counts = Counter(r["clip_id"] for r in sub)
            max_dup = max(dup_counts.values()) if dup_counts else 0
            mean_dup = float(np.mean(list(dup_counts.values()))) if dup_counts else 0.0
            prov = dict(Counter(r["label_provenance"] for r in sub))
            ivs_hit, _ = count_intervals_hit(sub, ann_intervals)
            out[cname] = {
                "total_draws": len(sub),
                "unique_source_clips": unique_clips,
                "unique_entities": unique_entities,
                "unique_videos": unique_videos,
                "unique_intervals_hit": ivs_hit[cname],
                "marked_upsampled_draws": upsampled,
                "max_clip_exposure": int(max_dup),
                "mean_clip_exposure": round(mean_dup, 3),
                "provenance_breakdown": prov,
            }
        return out

    # Hash of deterministic epoch 1 clip sequence
    h = hashlib.sha256("\n".join(r["clip_id"] for r in single_epoch).encode("utf-8")).hexdigest()
    updates_per_epoch = int(np.ceil(len(single_epoch) / 32.0))
    return {
        "target_k_per_class": target_k,
        "total_per_epoch": len(single_epoch),
        "max_per_entity": max_per_entity,
        "epochs": epochs,
        "effective_batch_size": 32,
        "optimizer_updates_per_epoch": updates_per_epoch,
        "total_optimizer_updates": updates_per_epoch * epochs,
        "epoch1_sequence_sha256": h,
        "single_epoch_stats": summarize_pool(single_epoch),
        "cumulative_multi_epoch_stats": summarize_pool(multi_epoch),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ann_intervals = load_annotation_intervals()
    train_clips, val_hist, test_hist, val_exp, test_exp = load_manifest_splits()

    raw_by_cls = defaultdict(list)
    for r in train_clips:
        raw_by_cls[r["behaviour_label"]].append(r)

    raw_ivs_hit, raw_unmatched = count_intervals_hit(train_clips, ann_intervals)

    raw_summary = {}
    for cname in CLASS_NAMES:
        sub = raw_by_cls[cname]
        raw_summary[cname] = {
            "raw_valid_clips": len(sub),
            "unique_entities": len(set(r["entity_id"] for r in sub)),
            "unique_videos": len(set(r["video_id"] for r in sub)),
            "video_ids": sorted(set(r["video_id"] for r in sub)),
            "unique_intervals_hit": raw_ivs_hit[cname],
            "unmatched_clips_note": raw_unmatched.get(cname, 0),
            "entity_type_breakdown": dict(Counter(r["entity_type"] for r in sub)),
            "provenance_breakdown": dict(Counter(r["label_provenance"] for r in sub)),
        }

    step6b_log_info = {}
    if STEP6B_LOG.exists():
        with open(STEP6B_LOG, "r", encoding="utf-8") as f:
            l6 = json.load(f)
        def get_mf1(x):
            if "val_macro_f1" in x:
                return x["val_macro_f1"]
            return x.get("val", {}).get("macro_f1", 0.0)
        best_rec = max(l6, key=get_mf1) if l6 else None
        step6b_log_info = {
            "epochs_logged": len(l6),
            "epoch_1_pool_size": l6[0].get("epoch_pool_size") if l6 else None,
            "best_epoch": best_rec.get("epoch") if best_rec else None,
            "best_val_macro_f1": get_mf1(best_rec) if best_rec else None,
            "best_epoch_record": best_rec,
        }

    step6b_ds_info = {}
    if STEP6B_DS.exists():
        with open(STEP6B_DS, "r", encoding="utf-8") as f:
            step6b_ds_info = json.load(f)

    scale_configs = {
        "phase6b_k4000_ep6": analyze_sampler_scale(train_clips, ann_intervals, 4000, 12, 6),
        "stage7_k5000_ep6": analyze_sampler_scale(train_clips, ann_intervals, 5000, 12, 6),
        "stage7_k10000_ep3_matched_updates": analyze_sampler_scale(train_clips, ann_intervals, 10000, 12, 3),
        "stage7_k10000_ep6_full_epochs": analyze_sampler_scale(train_clips, ann_intervals, 10000, 12, 6),
        "stage7_k10000_maxent24_ep3": analyze_sampler_scale(train_clips, ann_intervals, 10000, 24, 3),
    }

    report = {
        "splits": {
            "train_valid_clips": len(train_clips),
            "val_historical_frozen": len(val_hist),
            "test_historical_frozen": len(test_hist),
            "val_expanded_only": len(val_exp),
            "test_expanded_only": len(test_exp),
        },
        "raw_training_summary": raw_summary,
        "phase6b_verified_info": {
            "log_summary": step6b_log_info,
            "dataset_summary": step6b_ds_info,
        },
        "scale_configurations": scale_configs,
    }

    out_path = OUT_DIR / "phase1_phase2_audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== RAW TRAINING SUMMARY ===")
    for cname in CLASS_NAMES:
        s = raw_summary[cname]
        print(
            f"{cname:10s} | clips={s['raw_valid_clips']:6d} | ents={s['unique_entities']:4d} | "
            f"ivs={s['unique_intervals_hit']:4d} | vids={s['unique_videos']:2d} | unmatched={s['unmatched_clips_note']}"
        )
    print("\n=== SCALE CONFIGURATIONS ===")
    for k, cfg in scale_configs.items():
        s1 = cfg["single_epoch_stats"]
        sc = cfg["cumulative_multi_epoch_stats"]
        print(
            f"{k:34s} | pool/ep={cfg['total_per_epoch']:5d} | upd/ep={cfg['optimizer_updates_per_epoch']:4d} | "
            f"tot_upd={cfg['total_optimizer_updates']:4d} | "
            f"Neu_uniq_cum={sc['Neutral']['unique_source_clips']:5d} | "
            f"Cong_max_exp_cum={sc['Congestion']['max_clip_exposure']:2d}x | "
            f"Cong_mean_exp_ep1={s1['Congestion']['mean_clip_exposure']:.2f}x"
        )
    print(f"\nSaved full audit to {out_path}")


if __name__ == "__main__":
    main()
