#!/usr/bin/env python3
"""
apply_matlab_neutral_suggestions.py

TASK 1: MATLAB-Assisted Label Suggestions
- Reads MATLAB scene ground truth from datasets/Frame/dataset_frames_abnormal_labeling.m.
- For MATLAB Neutral intervals (code 5), creates proposed Neutral labels for observed entities.
- Marks them as:
    label_source = "matlab_scene"
    annotation_status = "weak_scene_label"
- Never overwrites manually verified annotations. Video 1 (724 verified manual annotations) is 100% preserved.
- Keeps original MATLAB scene label separate from entity-level label.
- Does not create fake entity samples during Nothing intervals.
- Synchronizes:
    1. outputs/Frame/<v>/behaviour_annotations.csv
    2. entities/<entity_id>/annotations.csv
    3. entities/<entity_id>/features.csv (behaviour_label, annotation_status; supervised_training_valid stays 0)
    4. final_dataset/annotation_review_queue.csv
    5. final_dataset/training_manifest.csv
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATASETS_ROOT = PROJECT_ROOT / "datasets" / "Frame"
OUTPUTS_ROOT = PROJECT_ROOT / "outputs" / "Frame"
ENTITIES_ROOT = PROJECT_ROOT / "entities"
FINAL_DATASET_ROOT = PROJECT_ROOT / "final_dataset"
DEFAULT_MATLAB_FILE = DATASETS_ROOT / "dataset_frames_abnormal_labeling.m"


def parse_matlab_intervals(matlab_path: Path) -> dict[int, list[dict[str, Any]]]:
    """Parse dataset_frames_abnormal_labeling.m and return intervals per video."""
    code_to_label = {
        0: "Nothing",
        1: "Panic",
        2: "Fight",
        3: "Congestion",
        4: "Obstacle",
        5: "Neutral",
    }

    with open(matlab_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    # Extract header codes if present
    for line in lines:
        m_lbl = re.match(r"^\s*%\s*(\d+)\s*:\s*([a-zA-Z\s]+)", line)
        if m_lbl:
            code = int(m_lbl.group(1))
            name = m_lbl.group(2).strip()
            if "obstacle" in name.lower():
                code_to_label[code] = "Obstacle"
            else:
                code_to_label[code] = name.capitalize()

    raw_videos: dict[int, dict[str, Any]] = {}
    for line in lines:
        line_clean = line.strip()
        if not line_clean or line_clean.startswith("%"):
            continue
        clean_stmt = line_clean.split("%")[0].strip().rstrip(";* ")
        if not clean_stmt:
            continue

        m_zeros = re.match(r"video(\d+)\s*=\s*zeros\s*\(\s*1\s*,\s*(\d+)\s*\)", clean_stmt, re.IGNORECASE)
        if m_zeros:
            v_idx = int(m_zeros.group(1))
            tot_frames = int(m_zeros.group(2))
            raw_videos[v_idx] = {
                "total_frames": tot_frames,
                "labels": [0] * tot_frames,
            }
            continue

        m_assign = re.match(
            r"video(\d+)\s*\(\s*1\s*,\s*(\d+)\s*:\s*(end|\d+)\s*\)\s*=\s*(\d+)",
            clean_stmt,
            re.IGNORECASE,
        )
        if m_assign:
            v_idx = int(m_assign.group(1))
            s_idx = int(m_assign.group(2))
            e_token = m_assign.group(3)
            val = int(m_assign.group(4))

            if v_idx not in raw_videos:
                raw_videos[v_idx] = {"total_frames": 2000, "labels": [0] * 2000}

            tot = raw_videos[v_idx]["total_frames"]
            e_idx = tot if e_token.lower() == "end" else int(e_token)

            for idx in range(s_idx, min(e_idx + 1, tot + 1)):
                if 1 <= idx <= len(raw_videos[v_idx]["labels"]):
                    raw_videos[v_idx]["labels"][idx - 1] = val

    video_intervals: dict[int, list[dict[str, Any]]] = {}
    for v_idx, v_data in raw_videos.items():
        labels = v_data["labels"]
        intervals = []
        if labels:
            curr_val = labels[0]
            s_frame = 1
            for f_num in range(2, len(labels) + 1):
                val = labels[f_num - 1]
                if val != curr_val:
                    intervals.append({
                        "start_frame": s_frame,
                        "end_frame": f_num - 1,
                        "code": curr_val,
                        "advisory_scene_label": code_to_label.get(curr_val, "Unknown"),
                        "provenance": "dataset_frames_abnormal_labeling.m",
                    })
                    curr_val = val
                    s_frame = f_num
            intervals.append({
                "start_frame": s_frame,
                "end_frame": len(labels),
                "code": curr_val,
                "advisory_scene_label": code_to_label.get(curr_val, "Unknown"),
                "provenance": "dataset_frames_abnormal_labeling.m",
            })
        video_intervals[v_idx] = intervals

    return video_intervals


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def apply_matlab_neutral_to_video(
    v_num: int,
    intervals: list[dict[str, Any]],
    dry_run: bool = False,
) -> dict[str, Any]:
    """
    Apply proposed Neutral labels to unlabelled entities observed in Neutral intervals for video v_num.
    NEVER touches Video 1 or any verified/manual annotations.
    """
    vid_id = f"V{v_num:02d}"
    if v_num == 1:
        print(f"[{vid_id}] Skipping Video 1: All 724 manual annotations are strictly preserved.")
        return {"video_id": vid_id, "skipped": True, "reason": "video_1_strictly_preserved"}

    v_dir = OUTPUTS_ROOT / str(v_num)
    el_path = v_dir / "entity_lifetimes.csv"
    ba_path = v_dir / "behaviour_annotations.csv"

    if not el_path.exists() or not ba_path.exists():
        return {"video_id": vid_id, "skipped": True, "reason": "files_not_found"}

    # Identify MATLAB Neutral intervals
    neutral_intervals = [
        (iv["start_frame"], iv["end_frame"])
        for iv in intervals
        if iv["advisory_scene_label"] == "Neutral"
    ]
    # Identify abnormal intervals
    abnormal_intervals = [
        (iv["start_frame"], iv["end_frame"])
        for iv in intervals
        if iv["advisory_scene_label"] in ("Panic", "Fight", "Congestion", "Obstacle")
    ]

    # Read existing behaviour annotations
    with open(ba_path, "r", encoding="utf-8") as f:
        existing_ann_rows = list(csv.DictReader(f))

    # Group existing annotations by entity_id
    existing_by_eid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in existing_ann_rows:
        existing_by_eid[r["entity_id"]].append(r)

    # Read entity lifetimes
    with open(el_path, "r", encoding="utf-8") as f:
        lifetimes = list(csv.DictReader(f))

    new_annotations: list[dict[str, Any]] = []
    entities_updated: set[str] = set()
    neutral_assigned_count = 0
    preserved_verified_count = 0

    for el in lifetimes:
        eid = el["entity_id"]
        etype = el["entity_type"]
        f_start = int(el["first_frame"])
        f_end = int(el["last_frame"])

        curr_anns = existing_by_eid.get(eid, [])

        # Check if already manually verified
        has_verified = any(a.get("annotation_status") in ("verified", "manual") for a in curr_anns)
        if has_verified:
            # Strictly preserve
            for a in curr_anns:
                new_annotations.append(dict(a))
            preserved_verified_count += 1
            continue

        # Check overlap with Neutral intervals
        overlapping_neutrals = []
        for ns, ne in neutral_intervals:
            ov_s = max(f_start, ns)
            ov_e = min(f_end, ne)
            if ov_s <= ov_e:
                overlapping_neutrals.append((ov_s, ov_e))

        # Check overlap with abnormal intervals
        overlapping_abnormals = []
        for as_, ae in abnormal_intervals:
            ov_s = max(f_start, as_)
            ov_e = min(f_end, ae)
            if ov_s <= ov_e:
                overlapping_abnormals.append((ov_s, ov_e))

        if overlapping_neutrals and not overlapping_abnormals:
            # Entirely in Neutral intervals
            new_annotations.append({
                "video_id": vid_id,
                "entity_id": eid,
                "entity_type": etype,
                "start_frame": f_start,
                "end_frame": f_end,
                "behaviour_label": "Neutral",
                "annotation_status": "weak_scene_label",
                "label_source": "matlab_scene",
            })
            entities_updated.add(eid)
            neutral_assigned_count += 1

        elif overlapping_neutrals and overlapping_abnormals:
            # Entity crosses Neutral and abnormal boundary: split intervals
            for ov_s, ov_e in overlapping_neutrals:
                new_annotations.append({
                    "video_id": vid_id,
                    "entity_id": eid,
                    "entity_type": etype,
                    "start_frame": ov_s,
                    "end_frame": ov_e,
                    "behaviour_label": "Neutral",
                    "annotation_status": "weak_scene_label",
                    "label_source": "matlab_scene",
                })
            for ov_s, ov_e in overlapping_abnormals:
                new_annotations.append({
                    "video_id": vid_id,
                    "entity_id": eid,
                    "entity_type": etype,
                    "start_frame": ov_s,
                    "end_frame": ov_e,
                    "behaviour_label": "Unlabelled",
                    "annotation_status": "unlabelled",
                    "label_source": "provisional",
                })
            entities_updated.add(eid)
            neutral_assigned_count += 1

        else:
            # Strictly in abnormal or unannotated/nothing interval: retain unlabelled
            new_annotations.append({
                "video_id": vid_id,
                "entity_id": eid,
                "entity_type": etype,
                "start_frame": f_start,
                "end_frame": f_end,
                "behaviour_label": "Unlabelled",
                "annotation_status": "unlabelled",
                "label_source": "provisional",
            })

    if dry_run:
        return {
            "video_id": vid_id,
            "neutral_assigned_count": neutral_assigned_count,
            "preserved_verified_count": preserved_verified_count,
            "total_annotations": len(new_annotations),
            "dry_run": True,
        }

    # Write updated behaviour_annotations.csv
    fields = [
        "video_id",
        "entity_id",
        "entity_type",
        "start_frame",
        "end_frame",
        "behaviour_label",
        "annotation_status",
        "label_source",
    ]
    with open(ba_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(new_annotations)

    ba_hash = compute_file_sha256(ba_path)

    # Now update per-entity archival files in entities/<entity_id>/
    # Only for updated entities
    new_by_eid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a in new_annotations:
        new_by_eid[a["entity_id"]].append(a)

    for eid in entities_updated:
        edir = ENTITIES_ROOT / eid
        if not edir.exists():
            continue

        ann_csv = edir / "annotations.csv"
        feat_csv = edir / "features.csv"

        # Update annotations.csv
        ann_fields = [
            "video_id",
            "entity_id",
            "entity_type",
            "start_frame",
            "end_frame",
            "behaviour_label",
            "annotation_status",
            "label_source",
            "provenance_sha256",
        ]
        with open(ann_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=ann_fields)
            w.writeheader()
            for a in new_by_eid[eid]:
                w.writerow({
                    "video_id": a["video_id"],
                    "entity_id": a["entity_id"],
                    "entity_type": a["entity_type"],
                    "start_frame": a["start_frame"],
                    "end_frame": a["end_frame"],
                    "behaviour_label": a["behaviour_label"],
                    "annotation_status": a["annotation_status"],
                    "label_source": a.get("label_source", "matlab_scene"),
                    "provenance_sha256": ba_hash,
                })

        # Update features.csv
        if feat_csv.exists():
            with open(feat_csv, "r", encoding="utf-8") as f:
                feat_rows = list(csv.DictReader(f))

            if feat_rows:
                fieldnames = list(feat_rows[0].keys())
                for r in feat_rows:
                    fn = int(r["frame"])
                    # Find matching interval
                    m_anns = [a for a in new_by_eid[eid] if int(a["start_frame"]) <= fn <= int(a["end_frame"])]
                    if m_anns:
                        r["behaviour_label"] = m_anns[0]["behaviour_label"]
                        r["annotation_status"] = m_anns[0]["annotation_status"]
                        # weak_scene_label is NOT verified supervised training valid
                        if m_anns[0]["annotation_status"] in ("verified", "manual"):
                            r["supervised_training_valid"] = "1"
                        else:
                            r["supervised_training_valid"] = "0"

                with open(feat_csv, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=fieldnames)
                    w.writeheader()
                    w.writerows(feat_rows)

    return {
        "video_id": vid_id,
        "neutral_assigned_count": neutral_assigned_count,
        "preserved_verified_count": preserved_verified_count,
        "total_annotations": len(new_annotations),
        "entities_updated": len(entities_updated),
    }


def synchronize_manifests(matlab_intervals: dict[int, list[dict[str, Any]]]) -> dict[str, int]:
    """
    Synchronize final_dataset/training_manifest.csv and final_dataset/annotation_review_queue.csv
    across all 31 videos. Video 1 remains 100% verified.
    """
    training_rows = []
    review_queue_rows = []

    total_verified = 0
    total_weak_neutral = 0
    total_unlabelled = 0

    for v_num in range(1, 32):
        vid_id = f"V{v_num:02d}"
        v_out_dir = OUTPUTS_ROOT / str(v_num)
        el_path = v_out_dir / "entity_lifetimes.csv"
        ann_path = v_out_dir / "behaviour_annotations.csv"

        if not el_path.exists() or not ann_path.exists():
            continue

        with open(ann_path, "r", encoding="utf-8") as f:
            anns_by_eid = defaultdict(list)
            for r in csv.DictReader(f):
                anns_by_eid[r["entity_id"]].append(r)

        with open(el_path, "r", encoding="utf-8") as f:
            for el in csv.DictReader(f):
                eid = el["entity_id"]
                etype = el["entity_type"]
                f_start = int(el["first_frame"])
                f_end = int(el["last_frame"])
                f_obs = int(el["observed_frames"])
                f_miss = int(el["missing_frame_count"])

                ann_list = anns_by_eid.get(eid, [])
                labels = list(set(a["behaviour_label"] for a in ann_list)) if ann_list else ["Unlabelled"]
                primary_lbl = labels[0] if len(labels) == 1 else "Mixed"
                ann_status = ann_list[0].get("annotation_status", "unlabelled") if ann_list else "unlabelled"

                # Check training eligibility (verified single-label only)
                is_training_eligible = (
                    ann_status in ("verified", "manual")
                    and primary_lbl in ("Neutral", "Panic", "Fight", "Congestion", "Obstacle")
                )
                if is_training_eligible:
                    total_verified += 1
                elif ann_status == "weak_scene_label":
                    total_weak_neutral += 1
                else:
                    total_unlabelled += 1

                training_rows.append({
                    "video_id": vid_id,
                    "entity_id": eid,
                    "entity_type": etype,
                    "first_frame": f_start,
                    "last_frame": f_end,
                    "observed_frames": f_obs,
                    "missing_frames": f_miss,
                    "behaviour_label": primary_lbl,
                    "supervised_training_valid": 1 if is_training_eligible else 0,
                    "exclusion_reason": "" if is_training_eligible else f"status_{ann_status}_label_{primary_lbl}",
                })

                # Review queue: entities needing human review/annotation
                # Priority:
                # - Abnormal intervals: high (crowd_cluster) / medium (small_group) / low (isolated_person)
                # - Proposed neutral: advisory_neutral (needs confirmation if desired)
                v_hints = matlab_intervals.get(v_num, [])
                ov_abnormal = any(
                    h["advisory_scene_label"] in ("Panic", "Fight", "Congestion", "Obstacle")
                    and max(f_start, h["start_frame"]) <= min(f_end, h["end_frame"])
                    for h in v_hints
                )

                if ann_status != "verified" and ann_status != "manual":
                    if ov_abnormal:
                        priority = "high" if etype == "crowd_cluster" else ("medium" if etype == "small_group" else "low")
                    elif ann_status == "weak_scene_label":
                        priority = "proposed_neutral"
                    else:
                        priority = "low"

                    review_queue_rows.append({
                        "video_id": vid_id,
                        "entity_id": eid,
                        "entity_type": etype,
                        "first_frame": f_start,
                        "last_frame": f_end,
                        "observed_frames": f_obs,
                        "current_label": primary_lbl,
                        "review_priority": priority,
                        "advisory_scene_context": json.dumps([
                            h for h in v_hints
                            if max(f_start, h["start_frame"]) <= min(f_end, h["end_frame"])
                        ]),
                    })

    # Write training_manifest.csv
    with open(FINAL_DATASET_ROOT / "training_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "video_id", "entity_id", "entity_type", "first_frame", "last_frame",
            "observed_frames", "missing_frames", "behaviour_label",
            "supervised_training_valid", "exclusion_reason",
        ])
        w.writeheader()
        w.writerows(training_rows)

    # Write annotation_review_queue.csv
    with open(FINAL_DATASET_ROOT / "annotation_review_queue.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "video_id", "entity_id", "entity_type", "first_frame", "last_frame",
            "observed_frames", "current_label", "review_priority", "advisory_scene_context",
        ])
        w.writeheader()
        w.writerows(review_queue_rows)

    return {
        "total_verified": total_verified,
        "total_weak_neutral": total_weak_neutral,
        "total_unlabelled": total_unlabelled,
        "review_queue_size": len(review_queue_rows),
    }


def main():
    parser = argparse.ArgumentParser(description="Apply MATLAB Neutral proposed labels across videos 2-31.")
    parser.add_argument("--video", type=int, default=None, help="Specific video number (2-31). If None, runs all.")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without writing files.")
    parser.add_argument("--matlab-file", type=Path, default=DEFAULT_MATLAB_FILE, help="Path to MATLAB file.")
    args = parser.parse_args()

    matlab_path = args.matlab_file.resolve()
    print(f"Reading MATLAB scene ground truth from: {matlab_path}")
    intervals_by_video = parse_matlab_intervals(matlab_path)

    v_list = [args.video] if args.video else list(range(2, 32))

    total_neutral_assigned = 0
    total_entities_updated = 0

    print("=" * 70)
    print("APPLYING MATLAB-ASSISTED NEUTRAL PROPOSALS (TASK 1)")
    print("=" * 70)

    for v_num in v_list:
        if v_num == 1:
            print("[V01] Strictly preserved. Skipping.")
            continue
        v_intervals = intervals_by_video.get(v_num, [])
        res = apply_matlab_neutral_to_video(v_num, v_intervals, dry_run=args.dry_run)
        if not res.get("skipped"):
            assigned = res.get("neutral_assigned_count", 0)
            updated = res.get("entities_updated", 0)
            total_neutral_assigned += assigned
            total_entities_updated += updated
            print(f"[{res['video_id']}] Proposed Neutral assigned to {assigned} entity intervals ({updated} entities).")

    print("\nSynchronizing master manifests...")
    stats = synchronize_manifests(intervals_by_video)
    print(f"Master manifests synchronized:")
    print(f"  Verified supervised entities (Video 1): {stats['total_verified']}")
    print(f"  Proposed MATLAB Neutral entities: {stats['total_weak_neutral']}")
    print(f"  Unlabelled candidate entities: {stats['total_unlabelled']}")
    print(f"  Review queue size: {stats['review_queue_size']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
