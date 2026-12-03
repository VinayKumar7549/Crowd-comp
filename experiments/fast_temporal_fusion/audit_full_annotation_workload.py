#!/usr/bin/env python3
"""
audit_full_annotation_workload.py
=================================
Performs a comprehensive, evidence-based audit of annotation eligibility
comparing:
- Configuration A: 5 FPS (fps5_t4_step5: T=4, stride=5, span=16, step=5, max_missing=1, max_consec=1)
- Configuration B: 12.5 FPS (fps12p5_t4_step2: T=4, stride=2, span=7, step=2, max_missing=1, max_consec=1)

Identifies:
1. Exact definition and behavior of the previous GUI eligibility filter.
2. Full dataset eligibility breakdown across categories A (Both), B (12.5 FPS only), C (5 FPS only), D (Ineligible).
3. Human annotation status across all eligible segments and entities.
4. Genuinely remaining unlabelled annotation intervals by MATLAB scene hint for Training videos.
5. Workload tables and recommendations.
"""

import sys
import csv
import json
import time
from pathlib import Path
from collections import Counter, defaultdict

PROJECT_ROOT = Path(".").resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from generate_annotation_segments import count_valid_temporal_windows

def run_audit():
    t0 = time.time()
    segments_csv = PROJECT_ROOT / "final_dataset" / "annotation_segments.csv"
    split_json = PROJECT_ROOT / "final_dataset" / "split_manifest.json"
    out_dir = PROJECT_ROOT / "experiments" / "fast_temporal_fusion"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(split_json, "r", encoding="utf-8") as f:
        split_meta = json.load(f)

    train_vids = set(split_meta["video_level_splits"]["train_videos"])
    val_vids = set(split_meta["video_level_splits"]["val_videos"])
    test_vids = set(split_meta["video_level_splits"]["test_videos"])

    print(f"Loaded Split: Train={len(train_vids)} vids, Val={len(val_vids)} vids, Test={len(test_vids)} vids")

    # Load all segments
    segments = []
    with open(segments_csv, "r", encoding="utf-8") as f:
        segments = list(csv.DictReader(f))
    print(f"Loaded {len(segments):,} segments from {segments_csv}")

    # Cache entity observations and split frames
    entity_obs_cache = {}
    entity_split_cache = {}

    def get_entity_data(eid):
        if eid in entity_obs_cache:
            return entity_obs_cache[eid], entity_split_cache[eid]
        feat_p = PROJECT_ROOT / "entities" / eid / "features.csv"
        obs = set()
        splits = set()
        if feat_p.exists():
            with open(feat_p, "r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    fn = int(r["frame"])
                    if int(r.get("is_observed", 1)) == 1:
                        obs.add(fn)
                    if int(r.get("is_split_boundary", 0)) == 1:
                        splits.add(fn)
        entity_obs_cache[eid] = obs
        entity_split_cache[eid] = splits
        return obs, splits

    # Audit records
    segment_audit = []
    
    # Progress tracker
    print("Computing window validity for all segments across 5 FPS and 12.5 FPS...")
    for idx, seg in enumerate(segments):
        vid = seg["video_id"]
        eid = seg["entity_id"]
        sid = seg["segment_id"]
        etype = seg["entity_type"]
        s_start = int(seg["segment_start_frame"])
        s_end = int(seg["segment_end_frame"])
        matlab_scene = seg.get("matlab_scene_label", "").strip()
        status = seg.get("annotation_status", "").strip().lower()
        manual_lbl = seg.get("manual_behaviour_label", "").strip()
        source = seg.get("label_source", "").strip().lower()

        # Partition
        if vid in train_vids:
            partition = "train"
        elif vid in val_vids:
            partition = "val"
        elif vid in test_vids:
            partition = "test"
        elif vid == "V30":
            partition = "excluded_v30"
        else:
            partition = "other"

        obs_frames, split_frames = get_entity_data(eid)

        # 5 FPS windows: T=4, stride=5, span=16, step=5, max_missing=1, max_consec=1
        w_5fps = count_valid_temporal_windows(
            start_frame=s_start,
            end_frame=s_end,
            obs_frames=obs_frames,
            split_frames=split_frames,
            sequence_length=4,
            temporal_stride=5,
            max_missing=1,
            max_consecutive_missing=1,
            sliding_step=5
        )

        # 12.5 FPS windows: T=4, stride=2, span=7, step=2, max_missing=1, max_consec=1
        w_12p5fps = count_valid_temporal_windows(
            start_frame=s_start,
            end_frame=s_end,
            obs_frames=obs_frames,
            split_frames=split_frames,
            sequence_length=4,
            temporal_stride=2,
            max_missing=1,
            max_consecutive_missing=1,
            sliding_step=2
        )

        # Eligibility category
        if w_5fps > 0 and w_12p5fps > 0:
            elig_cat = "both"
        elif w_5fps == 0 and w_12p5fps > 0:
            elig_cat = "12p5_only"
        elif w_5fps > 0 and w_12p5fps == 0:
            elig_cat = "5fps_only"
        else:
            elig_cat = "ineligible"

        # Annotation category
        # 1. manually verified (human annotated)
        # 2. accepted neutral (MATLAB scene is Neutral/Nothing, weak_scene_label)
        # 3. unlabelled / needs review in abnormal scene
        # 4. unlabelled in neutral scene
        # 5. conflicting review needed
        is_verified = (status == "verified" and source == "manual")
        is_weak_matlab = (status == "weak_scene_label" and source == "matlab_scene")
        is_unlabelled = (status in ("unlabelled", "needs_review", "") or source in ("unassigned", "provisional", ""))
        is_conflict = (status == "conflicting_review_needed")

        if is_verified:
            ann_class = "manually_verified"
        elif is_conflict:
            ann_class = "conflicting_review_needed"
        elif matlab_scene in ("Neutral", "Nothing") and is_weak_matlab:
            ann_class = "accepted_matlab_normal"
        elif matlab_scene in ("Panic", "Fight", "Congestion", "Obstacle", "Abnormal") and (is_unlabelled or is_weak_matlab):
            ann_class = "unlabelled_abnormal_scene"
        elif matlab_scene in ("Neutral", "Nothing") and is_unlabelled:
            ann_class = "unlabelled_neutral_scene"
        else:
            ann_class = "unlabelled_other"

        segment_audit.append({
            "video_id": vid,
            "entity_id": eid,
            "segment_id": sid,
            "entity_type": etype,
            "partition": partition,
            "start_frame": s_start,
            "end_frame": s_end,
            "duration": s_end - s_start + 1,
            "matlab_scene_label": matlab_scene,
            "manual_behaviour_label": manual_lbl,
            "annotation_status": status,
            "label_source": source,
            "w_5fps": w_5fps,
            "w_12p5fps": w_12p5fps,
            "eligibility_category": elig_cat,
            "annotation_classification": ann_class,
        })

    dur_calc = time.time() - t0
    print(f"Calculated eligibility for all {len(segment_audit):,} segments in {dur_calc:.1f}s.")

    # ---------------------------------------------------------
    # AGGREGATE SUMMARY STATISTICS
    # ---------------------------------------------------------

    # 1. Overall Eligibility by Partition
    summary_by_partition = defaultdict(lambda: defaultdict(int))
    entities_by_partition = defaultdict(lambda: defaultdict(set))

    for r in segment_audit:
        part = r["partition"]
        cat = r["eligibility_category"]
        summary_by_partition[part][cat] += 1
        summary_by_partition[part]["total_segments"] += 1
        entities_by_partition[part][cat].add(r["entity_id"])
        entities_by_partition[part]["total_entities"].add(r["entity_id"])
        if cat in ("both", "12p5_only"):
            entities_by_partition[part]["eligible_12p5_total"].add(r["entity_id"])
        if cat in ("both", "5fps_only"):
            entities_by_partition[part]["eligible_5fps_total"].add(r["entity_id"])

    # 2. Annotation Status for Newly Eligible (12.5 FPS Only) Segments
    newly_eligible_by_ann = defaultdict(lambda: Counter())
    newly_eligible_entities_by_ann = defaultdict(lambda: defaultdict(set))

    for r in segment_audit:
        if r["eligibility_category"] == "12p5_only":
            part = r["partition"]
            ann = r["annotation_classification"]
            scene = r["matlab_scene_label"]
            newly_eligible_by_ann[part][ann] += 1
            newly_eligible_entities_by_ann[part][ann].add(r["entity_id"])

    # 3. Training Workload by MATLAB Scene Hint for Newly Eligible Segments
    train_workload_by_scene = Counter()
    train_workload_entities = defaultdict(set)
    train_workload_vids = defaultdict(set)
    train_workload_windows = Counter()
    train_workload_verified_entities = defaultdict(set)
    train_workload_unlabelled_entities = defaultdict(set)

    for r in segment_audit:
        if r["partition"] == "train":
            scene = r["matlab_scene_label"]
            is_new = (r["eligibility_category"] == "12p5_only")
            if is_new:
                train_workload_by_scene[scene] += 1
                train_workload_entities[scene].add(r["entity_id"])
                train_workload_vids[scene].add(r["video_id"])
                train_workload_windows[scene] += r["w_12p5fps"]

                if r["annotation_classification"] == "manually_verified":
                    train_workload_verified_entities[scene].add(r["entity_id"])
                else:
                    train_workload_unlabelled_entities[scene].add(r["entity_id"])

    # 4. Save detailed audit JSON
    audit_data = {
        "metadata": {
            "total_segments_audited": len(segment_audit),
            "train_videos_count": len(train_vids),
            "val_videos_count": len(val_vids),
            "test_videos_count": len(test_vids),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "segment_counts_by_partition": {p: dict(c) for p, c in summary_by_partition.items()},
        "entity_counts_by_partition": {
            p: {k: len(v) for k, v in cats.items()} for p, cats in entities_by_partition.items()
        },
        "newly_eligible_12p5_only_segments_by_annotation": {p: dict(c) for p, c in newly_eligible_by_ann.items()},
        "newly_eligible_12p5_only_entities_by_annotation": {
            p: {k: len(v) for k, v in cats.items()} for p, cats in newly_eligible_entities_by_ann.items()
        },
        "training_workload_by_scene_hint": {
            scene: {
                "newly_eligible_segments": train_workload_by_scene[scene],
                "newly_eligible_entities": len(train_workload_entities[scene]),
                "already_manually_verified_entities": len(train_workload_verified_entities[scene]),
                "unlabelled_candidate_entities": len(train_workload_unlabelled_entities[scene]),
                "unique_source_videos": len(train_workload_vids[scene]),
                "source_videos": sorted(list(train_workload_vids[scene])),
                "valid_12p5_windows": train_workload_windows[scene],
            }
            for scene in sorted(train_workload_by_scene.keys())
        }
    }

    out_json = out_dir / "annotation_eligibility_audit.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(audit_data, f, indent=2)

    # ---------------------------------------------------------
    # PRINT FORMATTED AUDIT REPORT
    # ---------------------------------------------------------
    print("\n" + "=" * 90)
    print("TASK 2 & 3: ANNOTATION ELIGIBILITY AUDIT (5 FPS vs 12.5 FPS)")
    print("=" * 90)
    print(f"{'Partition':<14} | {'Total Segs':<11} | {'Both Configs':<13} | {'12.5 FPS Only':<14} | {'5 FPS Only':<11} | {'Ineligible':<11}")
    print("-" * 90)
    for p in ["train", "val", "test", "excluded_v30"]:
        c = summary_by_partition[p]
        print(f"{p:<14} | {c['total_segments']:>11,d} | {c['both']:>13,d} | {c['12p5_only']:>14,d} | {c['5fps_only']:>11,d} | {c['ineligible']:>11,d}")
    print("-" * 90)

    print("\nUNIQUE ENTITY COVERAGE BY PARTITION:")
    print(f"{'Partition':<14} | {'Total Ents':<11} | {'5 FPS Elig Ents':<16} | {'12.5 FPS Elig Ents':<18} | {'Newly Eligible (12.5 Only)':<26}")
    print("-" * 90)
    for p in ["train", "val", "test", "excluded_v30"]:
        e = entities_by_partition[p]
        e_tot = len(e["total_entities"])
        e_5 = len(e["eligible_5fps_total"])
        e_12 = len(e["eligible_12p5_total"])
        e_new = len(e["12p5_only"])
        print(f"{p:<14} | {e_tot:>11,d} | {e_5:>5,d} ({e_5/e_tot*100:5.1f}%) | {e_12:>6,d} ({e_12/e_tot*100:5.1f}%) | {e_new:>8,d} (+{e_new/e_tot*100:5.1f}%)")
    print("-" * 90)

    print("\n" + "=" * 90)
    print("TASK 6: TRAINING-ONLY NEWLY ELIGIBLE ANNOTATION WORKLOAD BY SCENE HINT")
    print("=" * 90)
    print(f"{'MATLAB Scene Hint':<20} | {'Newly Elig Segs':<16} | {'Total Ents':<11} | {'Verified Ents':<14} | {'Unlabelled Ents':<16} | {'Vids':<5} | {'12.5f Wins':<11}")
    print("-" * 90)
    total_unlabelled_train_ents = 0
    total_unlabelled_train_segs = 0
    total_new_wins = 0
    for scene, d in audit_data["training_workload_by_scene_hint"].items():
        print(f"{scene:<20} | {d['newly_eligible_segments']:>16,d} | {d['newly_eligible_entities']:>11,d} | {d['already_manually_verified_entities']:>14,d} | {d['unlabelled_candidate_entities']:>16,d} | {d['unique_source_videos']:>5d} | {d['valid_12p5_windows']:>11,d}")
        total_unlabelled_train_ents += d['unlabelled_candidate_entities']
        total_unlabelled_train_segs += d['newly_eligible_segments']
        total_new_wins += d['valid_12p5_windows']
    print("-" * 90)
    print(f"{'TOTAL':<20} | {total_unlabelled_train_segs:>16,d} | {'-':>11} | {'-':>14} | {total_unlabelled_train_ents:>16,d} | {'-':>5} | {total_new_wins:>11,d}")
    print("=" * 90)
    print(f"Full audit report written to: {out_json}")

if __name__ == "__main__":
    run_audit()
