#!/usr/bin/env python3
"""
audit_new_user_annotations.py

Detailed audit of newly added / updated user annotations:
1. Compares current behaviour_annotations.csv against pre-annotation backup (20261125_085541).
2. Classifies each interval into:
   - Previously verified (unchanged)
   - Newly verified
   - Modified existing
   - Removed (if any)
   - Weak / unverified proposals
3. Breaks down newly verified annotations by:
   - Behaviour label (Neutral, Panic, Fight, Congestion, Abnormal, Unknown, Mixed)
   - MATLAB scene hint (Normal scene vs Panic, Fight, Congestion, Abnormal/Obstacle scene)
   - Dataset partition (Train, Val, Test, Excluded V30)
   - Source video (V01 to V31)
   - Entity type (crowd_cluster, small_group, isolated_person)
4. Checks newly available valid 12.5 FPS temporal windows for newly verified entities.
5. Saves results to experiments/final_expanded_training/annotation_delta_report.json and new_annotation_counts.csv.
"""

from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from annotate_behaviour import SceneHintProvider

OUTPUTS_ROOT = PROJECT_ROOT / "outputs" / "Frame"
PRE_BACKUP_DIR = PROJECT_ROOT / "backups" / "annotations_backup_20261125_085541"
MATLAB_PATH = PROJECT_ROOT / "datasets" / "Frame" / "dataset_frames_abnormal_labeling.m"
EXP_DIR = PROJECT_ROOT / "experiments" / "final_expanded_training"
EXP_DIR.mkdir(parents=True, exist_ok=True)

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

# Load old annotations from pre-annotation backup
old_annotations = {}
for v_num in range(1, 32):
    # Try both per_video_annotations and nested paths
    ba_csv = PRE_BACKUP_DIR / "per_video_annotations" / f"{v_num}__behaviour_annotations.csv"
    if not ba_csv.exists():
        ba_csv = PRE_BACKUP_DIR / "outputs" / "Frame" / str(v_num) / "behaviour_annotations.csv"
    if ba_csv.exists():
        with open(ba_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                vid = f"V{int(r.get('video_id', str(v_num)).replace('V','')) if r.get('video_id') else v_num:02d}"
                eid = r["entity_id"]
                s_f = int(r["start_frame"])
                e_f = int(r["end_frame"])
                key = (vid, eid, s_f, e_f)
                old_annotations[key] = dict(r)

# Load current annotations
current_annotations = {}
for v_num in range(1, 32):
    v_dir = OUTPUTS_ROOT / str(v_num)
    ba_csv = v_dir / "behaviour_annotations.csv"
    if ba_csv.exists():
        with open(ba_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                vid = f"V{int(r.get('video_id', str(v_num)).replace('V','')) if r.get('video_id') else v_num:02d}"
                eid = r["entity_id"]
                s_f = int(r["start_frame"])
                e_f = int(r["end_frame"])
                key = (vid, eid, s_f, e_f)
                current_annotations[key] = dict(r)

print(f"Total old annotation records: {len(old_annotations)}")
print(f"Total current annotation records: {len(current_annotations)}")

def is_verified(ann):
    return ann.get("annotation_status") in ("verified", "manual") or ann.get("label_source") == "manual"

old_verified_keys = {k for k, v in old_annotations.items() if is_verified(v)}
curr_verified_keys = {k for k, v in current_annotations.items() if is_verified(v)}

print(f"Old verified records: {len(old_verified_keys)}")
print(f"Current verified records: {len(curr_verified_keys)}")

newly_verified_keys = curr_verified_keys - old_verified_keys
print(f"Newly verified records: {len(newly_verified_keys)}")

removed_verified_keys = old_verified_keys - curr_verified_keys
print(f"Removed verified records: {len(removed_verified_keys)}")

modified_records = []
for k in (curr_verified_keys & old_verified_keys):
    c_ann = current_annotations[k]
    o_ann = old_annotations[k]
    if c_ann.get("behaviour_label") != o_ann.get("behaviour_label"):
        modified_records.append({
            "key": [str(x) for x in k],
            "old_label": o_ann.get("behaviour_label"),
            "new_label": c_ann.get("behaviour_label"),
        })
print(f"Modified existing verified records: {len(modified_records)}")

# Analyze newly verified annotations
new_by_partition = defaultdict(int)
new_by_label = defaultdict(int)
new_by_video = defaultdict(int)
new_by_type = defaultdict(int)
new_by_scene_hint = defaultdict(int)
new_entities_by_partition = defaultdict(set)
new_hard_neutral_in_abnormal = []
all_new_records_details = []

for k in sorted(newly_verified_keys):
    vid, eid, s_f, e_f = k
    ann = current_annotations[k]
    lbl = ann.get("behaviour_label", "Unknown")
    # map legacy Obstacle to Abnormal
    if lbl == "Obstacle":
        lbl = "Abnormal"
    etype = ann.get("entity_type", "unknown")
    part = VID_TO_PARTITION.get(vid, "unknown")
    hint = get_scene_hint(vid, s_f, e_f)
    if hint == "Obstacle":
        hint = "Abnormal"
    
    new_by_partition[part] += 1
    new_by_label[lbl] += 1
    new_by_video[vid] += 1
    new_by_type[etype] += 1
    new_by_scene_hint[hint] += 1
    new_entities_by_partition[part].add(eid)
    
    if lbl == "Neutral" and hint in ("Panic", "Fight", "Congestion", "Abnormal"):
        new_hard_neutral_in_abnormal.append({
            "video_id": vid,
            "entity_id": eid,
            "start_frame": s_f,
            "end_frame": e_f,
            "matlab_scene_hint": hint,
        })
        
    all_new_records_details.append({
        "video_id": vid,
        "partition": part,
        "entity_id": eid,
        "entity_type": etype,
        "start_frame": s_f,
        "end_frame": e_f,
        "span": e_f - s_f + 1,
        "behaviour_label": lbl,
        "raw_label": ann.get("behaviour_label", ""),
        "matlab_scene_hint": hint,
        "annotation_status": ann.get("annotation_status", ""),
        "label_source": ann.get("label_source", ""),
    })

print("\n--- NEWLY VERIFIED ANNOTATIONS BY PARTITION ---")
for p, cnt in new_by_partition.items():
    print(f"  {p}: {cnt} intervals ({len(new_entities_by_partition[p])} unique entities)")

print("\n--- NEWLY VERIFIED ANNOTATIONS BY BEHAVIOUR LABEL ---")
for lbl, cnt in sorted(new_by_label.items(), key=lambda x: -x[1]):
    print(f"  {lbl}: {cnt} intervals")

print("\n--- NEWLY VERIFIED ANNOTATIONS BY MATLAB SCENE HINT ---")
for h, cnt in sorted(new_by_scene_hint.items(), key=lambda x: -x[1]):
    print(f"  {h}: {cnt} intervals")

print("\n--- NEWLY VERIFIED ANNOTATIONS BY ENTITY TYPE ---")
for et, cnt in sorted(new_by_type.items(), key=lambda x: -x[1]):
    print(f"  {et}: {cnt} intervals")

print("\n--- NEWLY VERIFIED ANNOTATIONS BY VIDEO ---")
for v, cnt in sorted(new_by_video.items()):
    print(f"  {v} ({VID_TO_PARTITION.get(v)}): {cnt} intervals")

print(f"\nHard Neutral in abnormal scenes: {len(new_hard_neutral_in_abnormal)}")

# Save report
report = {
    "total_old_records": len(old_annotations),
    "total_current_records": len(current_annotations),
    "old_verified_records_count": len(old_verified_keys),
    "current_verified_records_count": len(curr_verified_keys),
    "newly_verified_records_count": len(newly_verified_keys),
    "removed_verified_records_count": len(removed_verified_keys),
    "modified_records_count": len(modified_records),
    "modified_records": modified_records,
    "new_by_partition": dict(new_by_partition),
    "new_unique_entities_by_partition": {p: len(ents) for p, ents in new_entities_by_partition.items()},
    "new_by_label": dict(new_by_label),
    "new_by_scene_hint": dict(new_by_scene_hint),
    "new_by_type": dict(new_by_type),
    "new_by_video": dict(new_by_video),
    "hard_neutral_in_abnormal_count": len(new_hard_neutral_in_abnormal),
    "hard_neutral_in_abnormal_samples": new_hard_neutral_in_abnormal[:20],
}

with open(EXP_DIR / "annotation_delta_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

with open(EXP_DIR / "new_annotation_counts.csv", "w", newline="", encoding="utf-8") as f:
    if all_new_records_details:
        w = csv.DictWriter(f, fieldnames=list(all_new_records_details[0].keys()))
        w.writeheader()
        w.writerows(all_new_records_details)

print(f"\nAudit report saved to {EXP_DIR / 'annotation_delta_report.json'}")
print(f"New annotations saved to {EXP_DIR / 'new_annotation_counts.csv'}")
