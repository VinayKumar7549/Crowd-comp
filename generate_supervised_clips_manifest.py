#!/usr/bin/env python3
"""
generate_supervised_clips_manifest.py
=====================================
Builds the definitive segment-aware supervised training clip manifest:
`final_dataset/supervised_clips_manifest.csv`

Key Features:
1. Reconciles dual-provenance labels:
   - `manual_verified`: High-confidence ground truth from manual GUI verification.
   - `accepted_matlab_normal`: Approved scene-derived Neutral labels from MATLAB Neutral (5) and Nothing (0) scenes.
2. Segment-aware window extraction:
   - Multi-behaviour entities (e.g. V01-C072) contribute valid single-label clips for their pure verified windows.
3. Strict safety exclusions:
   - Ambiguous/conflicting entities (V01-C069, V01-C128, V01-C129, V01-SG161) excluded.
   - Windows crossing group-split boundaries (is_split_boundary == 1) excluded.
   - Windows crossing behaviour transitions excluded.
   - Windows exceeding missing frame threshold excluded.
   - Video 30 excluded.
4. Dual configuration support:
   - Primary: fps5_t4_step5 (T=4, stride=5, span=16)
   - Comparison: fps12p5_t4_step2 (T=4, stride=2, span=7)
"""

import os
import re
import csv
import json
from pathlib import Path
from collections import defaultdict, Counter

CLASS_MAP = {
    "Neutral": 0,
    "Panic": 1,
    "Fight": 2,
    "Congestion": 3,
    "Abnormal": 4,
    "Obstacle": 4  # compatible alias
}

AMBIGUOUS_ENTITIES = {"V01-C069", "V01-C128", "V01-C129", "V01-SG161"}

def main():
    print("=" * 80)
    print("GENERATING SEGMENT-AWARE SUPERVISED CLIPS MANIFEST")
    print("=" * 80)

    project_root = Path(".").resolve()
    segments_csv = project_root / "final_dataset" / "annotation_segments.csv"
    manifest_out = project_root / "final_dataset" / "supervised_clips_manifest.csv"
    manifest_out.parent.mkdir(parents=True, exist_ok=True)

    if not segments_csv.exists():
        raise FileNotFoundError(f"Missing {segments_csv}")

    # Read all segments
    with open(segments_csv, "r", encoding="utf-8", errors="replace") as f:
        segments = list(csv.DictReader(f))

    print(f"Loaded {len(segments)} segments from {segments_csv}")

    # Configurations to generate
    configs = [
        {
            "name": "fps5_t4_step5",
            "target_fps": 5.0,
            "T": 4,
            "temporal_stride": 5,
            "span": 16,
            "max_missing": 1,
            "max_consec_missing": 1,
            "step": 5
        },
        {
            "name": "fps12p5_t4_step2",
            "target_fps": 12.5,
            "T": 4,
            "temporal_stride": 2,
            "span": 7,
            "max_missing": 1,
            "max_consec_missing": 1,
            "step": 2
        }
    ]

    # Pre-cache features.csv per entity to avoid reading repeatedly
    entity_features_cache = {}

    clip_records = []
    total_valid_counts = Counter()
    total_entity_counts = defaultdict(set)
    class_clip_counts = defaultdict(Counter)
    provenance_counts = defaultdict(Counter)

    for seg in segments:
        vid = seg["video_id"]
        if vid == "V30":
            continue  # Video 30 excluded by policy

        eid = seg["entity_id"]
        seg_id = seg["segment_id"]
        etype = seg["entity_type"]
        s_start = int(seg["segment_start_frame"])
        s_end = int(seg["segment_end_frame"])
        obs_count = int(seg.get("observed_frame_count", 0))

        status = seg.get("annotation_status", "").strip().lower()
        manual_lbl = seg.get("manual_behaviour_label", "").strip()
        matlab_scene = seg.get("matlab_scene_label", "").strip()

        # Determine label and provenance
        if status == "verified" and manual_lbl in CLASS_MAP:
            label = "Abnormal" if manual_lbl == "Obstacle" else manual_lbl
            class_id = CLASS_MAP[label]
            provenance = "manual_verified"
        elif matlab_scene in ("Neutral", "Nothing"):
            label = "Neutral"
            class_id = 0
            provenance = "accepted_matlab_normal"
        else:
            # Unverified abnormal scene segment -> excluded from supervised training
            continue

        if obs_count < 3:
            continue  # cannot form T=4 clip with max_missing=1

        # Check ambiguous entities
        is_ambiguous = eid in AMBIGUOUS_ENTITIES

        # Load entity features
        if eid not in entity_features_cache:
            feat_path = project_root / seg.get("features_path", f"entities/{eid}/features.csv")
            if not feat_path.exists():
                feat_path = project_root / f"entities/{eid}/features.csv"
            if not feat_path.exists():
                continue
            with open(feat_path, "r", encoding="utf-8") as f:
                feat_rows = list(csv.DictReader(f))
            feat_by_frame = {int(r["frame"]): r for r in feat_rows}
            entity_features_cache[eid] = feat_by_frame
        else:
            feat_by_frame = entity_features_cache[eid]

        # Generate clips for each configuration
        for cfg in configs:
            cfg_name = cfg["name"]
            T = cfg["T"]
            stride = cfg["temporal_stride"]
            span = cfg["span"]
            max_missing = cfg["max_missing"]
            max_consec = cfg["max_consec_missing"]
            step = cfg["step"]

            if (s_end - s_start + 1) < span:
                continue

            for start_f in range(s_start, s_end - span + 2, step):
                clip_id = f"{seg_id}_{cfg_name}_{start_f:05d}"
                sampled_frames = [start_f + t * stride for t in range(T)]
                end_f = sampled_frames[-1]

                # Check ambiguous exclusion
                if is_ambiguous:
                    clip_records.append({
                        "clip_id": clip_id,
                        "video_id": vid,
                        "entity_id": eid,
                        "segment_id": seg_id,
                        "entity_type": etype,
                        "config_name": cfg_name,
                        "start_frame": start_f,
                        "end_frame": end_f,
                        "sampled_frames": json.dumps(sampled_frames),
                        "observed_mask": json.dumps([0.0] * T),
                        "behaviour_label": label,
                        "class_id": class_id,
                        "label_provenance": provenance,
                        "is_supervised_valid": 0,
                        "exclusion_reason": "ambiguous_contradictory_overlap"
                    })
                    continue

                # Check intermediate group split boundary across [start_f..end_f]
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
                if is_valid and missing_count > max_missing:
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

                if is_valid and max_c > max_consec:
                    is_valid = False
                    ex_reason = f"exceeds_max_consec_missing_{max_c}"

                if is_valid:
                    total_valid_counts[cfg_name] += 1
                    total_entity_counts[cfg_name].add(eid)
                    class_clip_counts[cfg_name][label] += 1
                    provenance_counts[cfg_name][provenance] += 1

                clip_records.append({
                    "clip_id": clip_id,
                    "video_id": vid,
                    "entity_id": eid,
                    "segment_id": seg_id,
                    "entity_type": etype,
                    "config_name": cfg_name,
                    "start_frame": start_f,
                    "end_frame": end_f,
                    "sampled_frames": json.dumps(sampled_frames),
                    "observed_mask": json.dumps(observed_flags),
                    "behaviour_label": label,
                    "class_id": class_id,
                    "label_provenance": provenance,
                    "is_supervised_valid": 1 if is_valid else 0,
                    "exclusion_reason": ex_reason
                })

    print(f"\nTotal evaluated clip records: {len(clip_records)}")

    # Write manifest
    headers = [
        "clip_id", "video_id", "entity_id", "segment_id", "entity_type", "config_name",
        "start_frame", "end_frame", "sampled_frames", "observed_mask",
        "behaviour_label", "class_id", "label_provenance",
        "is_supervised_valid", "exclusion_reason"
    ]
    with open(manifest_out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(clip_records)

    print(f"Successfully generated {manifest_out} ({os.path.getsize(manifest_out):,} bytes)")

    print("\n" + "=" * 80)
    print("MANIFEST SUMMARY STATS")
    print("=" * 80)
    for cfg in configs:
        cn = cfg["name"]
        print(f"\n>>> Configuration: {cn} <<<")
        print(f"  Valid Supervised Clips: {total_valid_counts[cn]:,}")
        print(f"  Contributing Unique Entities: {len(total_entity_counts[cn]):,}")
        print(f"  Valid Clips by Class: {dict(class_clip_counts[cn])}")
        print(f"  Valid Clips by Provenance: {dict(provenance_counts[cn])}")

if __name__ == "__main__":
    main()
