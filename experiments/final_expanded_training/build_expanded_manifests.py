#!/usr/bin/env python3
"""
build_expanded_manifests.py
===========================
Constructs the versioned supervised clips manifest for the expanded 12.5 FPS training experiment:
`experiments/final_expanded_training/supervised_clips_expanded.csv`

Key Rules:
1. Primary configuration: fps12p5_t4_step2 (T=4, stride=2, span=7 source frames, step=2).
2. Incorporates newly verified user annotations from outputs/Frame/<v>/behaviour_annotations.csv.
3. Label Precedence:
   - Human-verified annotations (manual_verified) are authoritative.
   - Obstacle maps to Abnormal (class 4).
   - In training partition: MATLAB Neutral/Nothing scene intervals provide accepted_matlab_normal (Neutral, class 0).
   - In training partition: unverified entities in abnormal scenes are EXCLUDED.
   - In validation and test partitions: only manual_verified clips are used for evaluation.
     Historical evaluation clips (pre-existing verified annotations) are flagged with is_historical_eval=1.
4. Physical split protection: windows crossing intermediate split frames are rejected.
5. Missing observation masking: max 1 missing, max 1 consecutive missing.
6. Ambiguous entities (V01-C069, V01-C128, V01-C129, V01-SG161) excluded.
7. Video 30 permanently excluded.
"""

from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from annotate_behaviour import SceneHintProvider

OUTPUTS_ROOT = PROJECT_ROOT / "outputs" / "Frame"
ENTITIES_ROOT = PROJECT_ROOT / "entities"
MATLAB_PATH = PROJECT_ROOT / "datasets" / "Frame" / "dataset_frames_abnormal_labeling.m"
PRE_BACKUP_DIR = PROJECT_ROOT / "backups" / "annotations_backup_20261125_085541"
EXP_DIR = PROJECT_ROOT / "experiments" / "final_expanded_training"
EXP_DIR.mkdir(parents=True, exist_ok=True)
SNAPSHOT_DIR = EXP_DIR / "dataset_snapshot"
SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_MAP = {
    "Neutral": 0,
    "Panic": 1,
    "Fight": 2,
    "Congestion": 3,
    "Abnormal": 4,
    "Obstacle": 4,
}

AMBIGUOUS_ENTITIES = {"V01-C069", "V01-C128", "V01-C129", "V01-SG161"}

VIDEO_PARTITIONS = {
    "train": ["V01", "V04", "V05", "V06", "V07", "V08", "V09", "V10", "V11", "V14", "V15", "V16", "V17", "V19", "V20", "V21", "V22", "V23", "V24", "V31"],
    "val": ["V02", "V13", "V25", "V26", "V28"],
    "test": ["V03", "V12", "V18", "V27", "V29"],
    "excluded": ["V30"],
}

VID_TO_PARTITION = {}
for p, vlist in VIDEO_PARTITIONS.items():
    for v in vlist:
        VID_TO_PARTITION[v] = p

# Load historical verified annotations to tag is_historical_eval
historical_verified_keys = set()
for v_num in range(1, 32):
    ba_csv = PRE_BACKUP_DIR / "per_video_annotations" / f"{v_num}__behaviour_annotations.csv"
    if ba_csv.exists():
        with open(ba_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("annotation_status") in ("verified", "manual") or r.get("label_source") == "manual":
                    vid = f"V{int(r.get('video_id', str(v_num)).replace('V','')) if r.get('video_id') else v_num:02d}"
                    eid = r["entity_id"]
                    s_f = int(r["start_frame"])
                    e_f = int(r["end_frame"])
                    historical_verified_keys.add((vid, eid, s_f, e_f))

# Initialize SceneHintProviders
scene_providers = {}
for v_num in range(1, 32):
    vid = f"V{v_num:02d}"
    scene_providers[vid] = SceneHintProvider(vid, matlab_path=MATLAB_PATH)

def get_scene_hint(vid: str, start_f: int, end_f: int) -> str:
    prov = scene_providers.get(vid)
    if not prov or not prov.intervals:
        return "Neutral"
    best_hint = "Neutral"
    best_overlap = 0
    for s_f, e_f, code, lbl in prov.intervals:
        ov_s = max(start_f, s_f)
        ov_e = min(end_f, e_f)
        if ov_e >= ov_s:
            ov_len = ov_e - ov_s + 1
            if ov_len > best_overlap:
                best_overlap = ov_len
                best_hint = lbl
    return best_hint

# Load all current annotations
all_annotations = defaultdict(list)
for v_num in range(1, 32):
    v_dir = OUTPUTS_ROOT / str(v_num)
    ba_csv = v_dir / "behaviour_annotations.csv"
    if ba_csv.exists():
        with open(ba_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                vid = f"V{int(r.get('video_id', str(v_num)).replace('V','')) if r.get('video_id') else v_num:02d}"
                all_annotations[vid].append(dict(r))

print("=" * 80)
print("BUILDING EXPANDED 12.5 FPS SUPERVISED CLIPS MANIFEST")
print("=" * 80)

# Configuration: fps12p5_t4_step2
CFG_NAME = "fps12p5_t4_step2"
T = 4
STRIDE = 2
SPAN = 7
MAX_MISSING = 1
MAX_CONSEC = 1
STEP = 2

clip_records = []
stats = {
    "train": Counter(),
    "val_historical": Counter(),
    "val_new": Counter(),
    "test_historical": Counter(),
    "test_new": Counter(),
    "unique_entities": defaultdict(set),
    "unique_intervals": defaultdict(set),
    "source_videos": defaultdict(set),
}

# Pre-cache entity features
entity_features_cache = {}

def get_entity_features(eid: str):
    if eid not in entity_features_cache:
        feat_p = ENTITIES_ROOT / eid / "features.csv"
        if not feat_p.exists():
            entity_features_cache[eid] = {}
        else:
            with open(feat_p, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            entity_features_cache[eid] = {int(r["frame"]): r for r in rows}
    return entity_features_cache[eid]

# Iterate through videos
for vid in sorted(VID_TO_PARTITION.keys()):
    if vid == "V30":
        continue  # Video 30 permanently excluded
    partition = VID_TO_PARTITION[vid]
    ann_list = all_annotations.get(vid, [])
    print(f"Processing {vid} ({partition}): {len(ann_list)} annotation records...")

    for ann in ann_list:
        eid = ann["entity_id"]
        etype = ann.get("entity_type", "crowd_cluster")
        s_start = int(ann["start_frame"])
        s_end = int(ann["end_frame"])
        raw_lbl = ann.get("behaviour_label", "").strip()
        status = ann.get("annotation_status", "").strip().lower()
        source = ann.get("label_source", "").strip().lower()

        # Check span
        if (s_end - s_start + 1) < SPAN:
            continue

        # Determine label and provenance
        is_ver = (status in ("verified", "manual") or source == "manual")
        is_hist = (vid, eid, s_start, s_end) in historical_verified_keys

        if is_ver and raw_lbl in CLASS_MAP:
            label = "Abnormal" if raw_lbl == "Obstacle" else raw_lbl
            class_id = CLASS_MAP[label]
            provenance = "manual_verified"
        elif partition == "train":
            # Check MATLAB scene hint for automatic normal
            scene_hint = get_scene_hint(vid, s_start, s_end)
            if scene_hint in ("Neutral", "Nothing") and raw_lbl in ("Neutral", "Nothing", "weak_scene_label", ""):
                label = "Neutral"
                class_id = 0
                provenance = "accepted_matlab_normal"
            else:
                # Unverified abnormal scene in train -> excluded
                continue
        else:
            # Unverified in Val/Test -> excluded
            continue

        # Load entity features
        feat_by_frame = get_entity_features(eid)
        if not feat_by_frame:
            continue

        is_ambiguous = eid in AMBIGUOUS_ENTITIES

        # Generate temporal windows
        for start_f in range(s_start, s_end - SPAN + 2, STEP):
            clip_id = f"{eid}_{start_f:05d}_{CFG_NAME}"
            sampled_frames = [start_f + t * STRIDE for t in range(T)]
            end_f = sampled_frames[-1]

            if is_ambiguous:
                clip_records.append({
                    "clip_id": clip_id,
                    "video_id": vid,
                    "partition": partition,
                    "entity_id": eid,
                    "entity_type": etype,
                    "config_name": CFG_NAME,
                    "start_frame": start_f,
                    "end_frame": end_f,
                    "sampled_frames": json.dumps(sampled_frames),
                    "observed_mask": json.dumps([0.0] * T),
                    "behaviour_label": label,
                    "class_id": class_id,
                    "label_provenance": provenance,
                    "is_historical_eval": 1 if is_hist else 0,
                    "is_supervised_valid": 0,
                    "exclusion_reason": "ambiguous_contradictory_overlap"
                })
                continue

            # Check group split boundary across [start_f..end_f]
            is_valid = True
            ex_reason = "valid"
            for f in range(start_f + 1, end_f + 1):
                row = feat_by_frame.get(f)
                if row and int(row.get("is_split_boundary", 0)) == 1:
                    is_valid = False
                    ex_reason = "split_boundary"
                    break

            # Check sampled observations
            observed_flags = []
            for f in sampled_frames:
                row = feat_by_frame.get(f)
                obs = (row is not None) and (int(row.get("is_observed", 0)) == 1)
                observed_flags.append(1.0 if obs else 0.0)

            missing_count = sum(1 for o in observed_flags if o == 0.0)
            if is_valid and missing_count > MAX_MISSING:
                is_valid = False
                ex_reason = f"exceeds_max_missing_{missing_count}"

            cur_c = 0
            max_c = 0
            for o in observed_flags:
                if o == 0.0:
                    cur_c += 1
                    if cur_c > max_c: max_c = cur_c
                else:
                    cur_c = 0

            if is_valid and max_c > MAX_CONSEC:
                is_valid = False
                ex_reason = f"exceeds_max_consec_missing_{max_c}"

            if is_valid:
                if partition == "train":
                    stats["train"][label] += 1
                    stats["unique_entities"][label].add(eid)
                    stats["unique_intervals"][label].add((vid, eid, s_start, s_end))
                    stats["source_videos"][label].add(vid)
                elif partition == "val":
                    if is_hist:
                        stats["val_historical"][label] += 1
                    else:
                        stats["val_new"][label] += 1
                elif partition == "test":
                    if is_hist:
                        stats["test_historical"][label] += 1
                    else:
                        stats["test_new"][label] += 1

            clip_records.append({
                "clip_id": clip_id,
                "video_id": vid,
                "partition": partition,
                "entity_id": eid,
                "entity_type": etype,
                "config_name": CFG_NAME,
                "start_frame": start_f,
                "end_frame": end_f,
                "sampled_frames": json.dumps(sampled_frames),
                "observed_mask": json.dumps(observed_flags),
                "behaviour_label": label,
                "class_id": class_id,
                "label_provenance": provenance,
                "is_historical_eval": 1 if is_hist else 0,
                "is_supervised_valid": 1 if is_valid else 0,
                "exclusion_reason": ex_reason
            })

print(f"\nTotal clips evaluated: {len(clip_records):,}")

# Write expanded manifest
manifest_out = EXP_DIR / "supervised_clips_expanded.csv"
headers = [
    "clip_id", "video_id", "partition", "entity_id", "entity_type", "config_name",
    "start_frame", "end_frame", "sampled_frames", "observed_mask",
    "behaviour_label", "class_id", "label_provenance",
    "is_historical_eval", "is_supervised_valid", "exclusion_reason"
]

with open(manifest_out, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=headers)
    writer.writeheader()
    writer.writerows(clip_records)

print(f"Saved expanded clips manifest to: {manifest_out}")

# Feature Schema
feature_schema = {
    "num_features": 21,
    "feature_keys": [
        "centroid_x", "centroid_y", "velocity_x", "velocity_y", "speed", "acceleration",
        "direction", "direction_change", "bbox_width", "bbox_height", "bbox_area",
        "density", "spatial_dispersion", "mean_distance_to_centroid", "max_distance_to_centroid",
        "mean_individual_speed", "std_individual_speed", "velocity_dispersion",
        "directional_coherence", "area_change", "density_change"
    ],
    "norm_stats_file": "final_dataset/train_norm_stats.pt",
    "temporal_config": {
        "config_name": CFG_NAME,
        "sequence_length": T,
        "temporal_stride": STRIDE,
        "span_source_frames": SPAN,
        "elapsed_seconds": 0.24,
        "target_fps": 12.5,
        "max_missing_observations": MAX_MISSING,
        "max_consecutive_missing": MAX_CONSEC,
    }
}
with open(EXP_DIR / "feature_schema.json", "w", encoding="utf-8") as f:
    json.dump(feature_schema, f, indent=2)

# Training distribution summary
train_dist = {}
for lbl in ["Neutral", "Panic", "Fight", "Congestion", "Abnormal"]:
    train_dist[lbl] = {
        "valid_clips": stats["train"][lbl],
        "unique_entities": len(stats["unique_entities"][lbl]),
        "unique_intervals": len(stats["unique_intervals"][lbl]),
        "source_videos": sorted(list(stats["source_videos"][lbl])),
        "source_videos_count": len(stats["source_videos"][lbl]),
    }

eval_dist = {
    "train_total_valid_clips": sum(stats["train"].values()),
    "train_distribution": train_dist,
    "val_historical_valid_clips": dict(stats["val_historical"]),
    "val_historical_total": sum(stats["val_historical"].values()),
    "val_newly_verified_valid_clips": dict(stats["val_new"]),
    "test_historical_valid_clips": dict(stats["test_historical"]),
    "test_historical_total": sum(stats["test_historical"].values()),
    "test_newly_verified_valid_clips": dict(stats["test_new"]),
}

with open(EXP_DIR / "training_distribution.json", "w", encoding="utf-8") as f:
    json.dump(eval_dist, f, indent=2)

print("\n" + "=" * 80)
print("EXPANDED 12.5 FPS TRAINING DISTRIBUTION SUMMARY")
print("=" * 80)
print(f"Total Valid Training Clips: {eval_dist['train_total_valid_clips']:,}")
for lbl, d in train_dist.items():
    print(f"  {lbl:12s}: {d['valid_clips']:6,} clips | {d['unique_entities']:4d} entities | {d['unique_intervals']:4d} intervals | {d['source_videos_count']:2d} videos")

print(f"\nHistorical Validation Clips (Frozen Eval Set): {eval_dist['val_historical_total']:,} clips -> {dict(stats['val_historical'])}")
print(f"Newly Verified Validation Clips: {sum(stats['val_new'].values()):,} clips -> {dict(stats['val_new'])}")
print(f"Historical Test Clips (Frozen Eval Set): {eval_dist['test_historical_total']:,} clips -> {dict(stats['test_historical'])}")
print(f"Newly Verified Test Clips: {sum(stats['test_new'].values()):,} clips -> {dict(stats['test_new'])}")
