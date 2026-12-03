#!/usr/bin/env python3
"""
audit_coverage_feasibility.py
=============================
Audit the coverage and feasibility of switching/adding the 12.5 FPS temporal configuration
(fps12p5_t4_step2) compared to the baseline 5 FPS configuration (fps5_t4_step5).

Analyzes:
1. Valid clip counts across Train, Val, and Test splits.
2. Unique eligible entities (overall and manually verified) and coverage gains.
3. Eligible annotation intervals and duration distributions.
4. Class distributions for each configuration.
5. Missing observation (mask) distributions.
6. Entity coverage breakdown by entity type (isolated_person, small_group, crowd_cluster).
"""

import sys
import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

# Ensure project root in sys.path
PROJECT_ROOT = Path(".").resolve()
sys.path.insert(0, str(PROJECT_ROOT))

def run_audit():
    manifest_path = PROJECT_ROOT / "final_dataset" / "supervised_clips_manifest.csv"
    split_path = PROJECT_ROOT / "final_dataset" / "split_manifest.json"
    segments_path = PROJECT_ROOT / "final_dataset" / "annotation_segments.csv"
    out_dir = PROJECT_ROOT / "experiments" / "fast_temporal_fusion"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(split_path, "r", encoding="utf-8") as f:
        split_meta = json.load(f)

    train_videos = set(split_meta["video_level_splits"]["train_videos"])
    val_videos = set(split_meta["video_level_splits"]["val_videos"])
    test_videos = set(split_meta["video_level_splits"]["test_videos"])

    print(f"Split Videos: Train={len(train_videos)}, Val={len(val_videos)}, Test={len(test_videos)}")

    # 1. Analyze annotation segments (entity lifetimes & intervals)
    all_segments = []
    val_total_entities = set()
    val_manual_entities = set()
    train_total_entities = set()
    entity_types = {}
    entity_durations = defaultdict(int)

    with open(segments_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            vid = r["video_id"]
            eid = r["entity_id"]
            etype = r["entity_type"]
            entity_types[eid] = etype
            start = int(r["segment_start_frame"])
            end = int(r["segment_end_frame"])
            duration = end - start + 1
            entity_durations[eid] = max(entity_durations[eid], duration)

            if vid in train_videos:
                train_total_entities.add(eid)
            elif vid in val_videos:
                val_total_entities.add(eid)
                if r["annotation_status"] == "verified" and r["label_source"] == "manual":
                    val_manual_entities.add(eid)

    print(f"Total entities in Val segments: {len(val_total_entities)}")
    print(f"Total manual verified entities in Val: {len(val_manual_entities)}")
    print(f"Total entities in Train segments: {len(train_total_entities)}")

    # 2. Analyze supervised clips manifest
    configs = ["fps5_t4_step5", "fps12p5_t4_step2"]
    clips_by_config = {cfg: defaultdict(list) for cfg in configs}
    entities_by_config = {cfg: {"train": set(), "val_all": set(), "val_manual": set()} for cfg in configs}
    class_counts_by_config = {cfg: {"train": Counter(), "val_manual": Counter(), "val_all": Counter()} for cfg in configs}
    mask_counts_by_config = {cfg: Counter() for cfg in configs}
    entity_type_coverage = {cfg: {"val_total": Counter(), "val_covered": Counter()} for cfg in configs}

    for eid in val_total_entities:
        etype = entity_types.get(eid, "unknown")
        for cfg in configs:
            entity_type_coverage[cfg]["val_total"][etype] += 1

    print(f"\nScanning {manifest_path}...")
    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cfg = row["config_name"]
            if cfg not in clips_by_config:
                continue

            is_valid = int(row["is_supervised_valid"])
            vid = row["video_id"]
            eid = row["entity_id"]
            label = row["behaviour_label"]
            cid = int(row["class_id"])
            prov = row["label_provenance"]
            etype = row["entity_type"]

            if is_valid == 1:
                # Mask observed count
                mask = json.loads(row["observed_mask"])
                obs_count = int(sum(mask))
                mask_counts_by_config[cfg][obs_count] += 1

                if vid in train_videos:
                    clips_by_config[cfg]["train"].append(row)
                    entities_by_config[cfg]["train"].add(eid)
                    class_counts_by_config[cfg]["train"][label] += 1
                elif vid in val_videos:
                    clips_by_config[cfg]["val_all"].append(row)
                    entities_by_config[cfg]["val_all"].add(eid)
                    class_counts_by_config[cfg]["val_all"][label] += 1
                    entity_type_coverage[cfg]["val_covered"][etype] += 1

                    if prov == "manual_verified":
                        clips_by_config[cfg]["val_manual"].append(row)
                        entities_by_config[cfg]["val_manual"].add(eid)
                        class_counts_by_config[cfg]["val_manual"][label] += 1
                elif vid in test_videos:
                    clips_by_config[cfg]["test"].append(row)

    # De-duplicate covered entities per type
    for cfg in configs:
        covered_eids = entities_by_config[cfg]["val_all"]
        entity_type_coverage[cfg]["val_covered_entities"] = Counter()
        for eid in covered_eids:
            etype = entity_types.get(eid, "unknown")
            entity_type_coverage[cfg]["val_covered_entities"][etype] += 1

    # 3. Format Audit Summary
    summary = {
        "dataset_split": {
            "train_videos": list(train_videos),
            "val_videos": list(val_videos),
            "test_videos": list(test_videos),
            "val_total_entities": len(val_total_entities),
            "val_manual_entities": len(val_manual_entities),
            "train_total_entities": len(train_total_entities),
        },
        "configs": {}
    }

    for cfg in configs:
        val_covered_all = len(entities_by_config[cfg]["val_all"])
        val_cov_all_pct = val_covered_all / len(val_total_entities) * 100 if val_total_entities else 0.0

        val_covered_man = len(entities_by_config[cfg]["val_manual"])
        val_cov_man_pct = val_covered_man / len(val_manual_entities) * 100 if val_manual_entities else 0.0

        train_covered = len(entities_by_config[cfg]["train"])
        train_cov_pct = train_covered / len(train_total_entities) * 100 if train_total_entities else 0.0

        summary["configs"][cfg] = {
            "valid_clips": {
                "train": len(clips_by_config[cfg]["train"]),
                "val_all": len(clips_by_config[cfg]["val_all"]),
                "val_manual": len(clips_by_config[cfg]["val_manual"]),
                "test": len(clips_by_config[cfg]["test"]),
                "total_valid": len(clips_by_config[cfg]["train"]) + len(clips_by_config[cfg]["val_all"]) + len(clips_by_config[cfg]["test"]),
            },
            "eligible_entities": {
                "train_entities": train_covered,
                "train_coverage_pct": train_cov_pct,
                "val_all_entities": val_covered_all,
                "val_all_coverage_pct": val_cov_all_pct,
                "val_manual_entities": val_covered_man,
                "val_manual_coverage_pct": val_cov_man_pct,
            },
            "class_distribution_train": dict(class_counts_by_config[cfg]["train"]),
            "class_distribution_val_manual": dict(class_counts_by_config[cfg]["val_manual"]),
            "class_distribution_val_all": dict(class_counts_by_config[cfg]["val_all"]),
            "observed_mask_distribution": dict(mask_counts_by_config[cfg]),
            "entity_type_coverage": {
                etype: {
                    "total": entity_type_coverage[cfg]["val_total"][etype],
                    "covered": entity_type_coverage[cfg]["val_covered_entities"][etype],
                    "coverage_pct": (entity_type_coverage[cfg]["val_covered_entities"][etype] / entity_type_coverage[cfg]["val_total"][etype] * 100) if entity_type_coverage[cfg]["val_total"][etype] > 0 else 0.0
                }
                for etype in ["isolated_person", "small_group", "crowd_cluster"]
            }
        }

    # Save to JSON
    json_path = out_dir / "coverage_feasibility_audit.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Print formatted comparison table
    print("\n" + "=" * 80)
    print("COVERAGE FEASIBILITY AUDIT: 5 FPS (fps5_t4_step5) vs 12.5 FPS (fps12p5_t4_step2)")
    print("=" * 80)
    print(f"{'Metric':<36} | {'5 FPS (Baseline)':<18} | {'12.5 FPS (Candidate)':<20} | {'Absolute Gain':<15}")
    print("-" * 96)

    c5 = summary["configs"]["fps5_t4_step5"]
    c12 = summary["configs"]["fps12p5_t4_step2"]

    print(f"{'Total Valid Clips':<36} | {c5['valid_clips']['total_valid']:>18,d} | {c12['valid_clips']['total_valid']:>20,d} | {c12['valid_clips']['total_valid'] - c5['valid_clips']['total_valid']:>+15,d}")
    print(f"{'  - Train Valid Clips':<36} | {c5['valid_clips']['train']:>18,d} | {c12['valid_clips']['train']:>20,d} | {c12['valid_clips']['train'] - c5['valid_clips']['train']:>+15,d}")
    print(f"{'  - Val Manual Clips':<36} | {c5['valid_clips']['val_manual']:>18,d} | {c12['valid_clips']['val_manual']:>20,d} | {c12['valid_clips']['val_manual'] - c5['valid_clips']['val_manual']:>+15,d}")
    print(f"{'  - Val All Clips':<36} | {c5['valid_clips']['val_all']:>18,d} | {c12['valid_clips']['val_all']:>20,d} | {c12['valid_clips']['val_all'] - c5['valid_clips']['val_all']:>+15,d}")
    print("-" * 96)

    cov5_all = c5['eligible_entities']['val_all_coverage_pct']
    cov12_all = c12['eligible_entities']['val_all_coverage_pct']
    print(f"{'Val All Entities Covered':<36} | {c5['eligible_entities']['val_all_entities']:>5d} / {len(val_total_entities)} ({cov5_all:5.1f}%) | {c12['eligible_entities']['val_all_entities']:>6d} / {len(val_total_entities)} ({cov12_all:5.1f}%) | {c12['eligible_entities']['val_all_entities'] - c5['eligible_entities']['val_all_entities']:>+5d} ({cov12_all - cov5_all:+5.1f}%)")

    cov5_man = c5['eligible_entities']['val_manual_coverage_pct']
    cov12_man = c12['eligible_entities']['val_manual_coverage_pct']
    print(f"{'Val Manual Entities Covered':<36} | {c5['eligible_entities']['val_manual_entities']:>5d} / {len(val_manual_entities)} ({cov5_man:5.1f}%) | {c12['eligible_entities']['val_manual_entities']:>6d} / {len(val_manual_entities)} ({cov12_man:5.1f}%) | {c12['eligible_entities']['val_manual_entities'] - c5['eligible_entities']['val_manual_entities']:>+5d} ({cov12_man - cov5_man:+5.1f}%)")
    print("-" * 96)

    print("Val Entity Coverage by Entity Type:")
    for etype in ["isolated_person", "small_group", "crowd_cluster"]:
        t5 = c5['entity_type_coverage'][etype]
        t12 = c12['entity_type_coverage'][etype]
        print(f"  {etype:<34} | {t5['covered']:>5d} / {t5['total']} ({t5['coverage_pct']:5.1f}%) | {t12['covered']:>6d} / {t12['total']} ({t12['coverage_pct']:5.1f}%) | {t12['covered'] - t5['covered']:>+5d} ({t12['coverage_pct'] - t5['coverage_pct']:+5.1f}%)")
    print("-" * 96)

    print("Val Manual Class Distribution:")
    classes = ["Neutral", "Panic", "Fight", "Congestion", "Abnormal"]
    for cls in classes:
        cnt5 = c5['class_distribution_val_manual'].get(cls, 0)
        cnt12 = c12['class_distribution_val_manual'].get(cls, 0)
        print(f"  {cls:<34} | {cnt5:>18,d} | {cnt12:>20,d} | {cnt12 - cnt5:>+15,d}")

    print("=" * 80)
    print(f"Audit results written to: {json_path}")

    # Check feasibility decision rule
    coverage_jump = cov12_all - cov5_all
    print(f"\nFeasibility Assessment: Validation Entity Coverage increased by {coverage_jump:+.2f}% points ({cov5_all:.1f}% -> {cov12_all:.1f}%).")
    if coverage_jump >= 15.0:
        print("DECISION: Substantial coverage gain confirmed (>= +15.0%). Proceeding to Step 2.")
    else:
        print("DECISION: Coverage gain is marginal (< +15.0%). Recommendation: Stop and remain with 5 FPS.")

if __name__ == "__main__":
    run_audit()
