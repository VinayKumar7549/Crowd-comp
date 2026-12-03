#!/usr/bin/env python3
"""
build_annotation_dataset.py

Builds an annotation-ready dataset from existing canonical tracking and clustering CSV outputs.
Produces two standardized CSV files per video:
  1. frame_entities.csv: Chronologically sorted entity occurrences per frame
     (crowd clusters, two-person small groups, and isolated individuals).
  2. entity_lifetimes.csv: Temporal boundaries, observation counts, gap counts,
     and participating member track IDs per entity.

Permanent video-scoped entity ID format:
  - Crowd cluster:      V{video_num:02d}-C{cluster_num:03d}   (e.g., V01-C033)
  - Small group:        V{video_num:02d}-SG{group_num:03d}   (e.g., V01-SG004)
  - Isolated individual: V{video_num:02d}-P{track_num:03d}    (e.g., V01-P045)

Preserves exact tracking gaps without inventing data or modifying existing files.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Set, Tuple


def infer_video_id(dir_path: Path) -> str:
    """Infer standardized video ID (e.g., 'V01') from directory or metadata."""
    dir_name = dir_path.name.strip()
    
    # Try parsing pure integer folder names (e.g., '1' -> 'V01')
    if dir_name.isdigit():
        return f"V{int(dir_name):02d}"
    
    # Try pattern like 'video_01' or 'video01' or 'V01'
    m = re.search(r"(?:video_?|v)(\d+)", dir_name, re.IGNORECASE)
    if m:
        return f"V{int(m.group(1)):02d}"
    
    # Default fallback
    return f"V_{dir_name}"


def load_canonical_data(video_dir: Path) -> dict[str, Any]:
    """Load existing tracking, person clustering, and cluster features CSVs."""
    pc_path = video_dir / "person_clusters.csv"
    pt_path = video_dir / "person_tracking.csv"
    cf_path = video_dir / "cluster_features.csv"
    pers_path = video_dir / "persistent_clusters.csv"
    meta_path = video_dir / "video_metadata.json"

    if not pc_path.exists():
        raise FileNotFoundError(f"Missing required person_clusters.csv in {video_dir}")
    if not pt_path.exists():
        raise FileNotFoundError(f"Missing required person_tracking.csv in {video_dir}")
    if not cf_path.exists():
        raise FileNotFoundError(f"Missing required cluster_features.csv in {video_dir}")

    # Read person_tracking.csv
    with open(pt_path, "r", encoding="utf-8") as f:
        pt_rows = list(csv.DictReader(f))

    # Read person_clusters.csv
    with open(pc_path, "r", encoding="utf-8") as f:
        pc_rows = list(csv.DictReader(f))

    # Read cluster_features.csv
    with open(cf_path, "r", encoding="utf-8") as f:
        cf_rows = list(csv.DictReader(f))

    # Read persistent_clusters.csv (if exists)
    pers_rows = []
    if pers_path.exists():
        with open(pers_path, "r", encoding="utf-8") as f:
            pers_rows = list(csv.DictReader(f))

    return {
        "person_tracking": pt_rows,
        "person_clusters": pc_rows,
        "cluster_features": cf_rows,
        "persistent_clusters": pers_rows,
        "meta_path": meta_path,
    }


def extract_frame_entities(
    video_dir: Path,
    video_id: str,
    canonical_data: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Extract every detected entity (crowd cluster, small group, isolated person) per frame."""
    if canonical_data is None:
        canonical_data = load_canonical_data(video_dir)

    pc_rows = canonical_data["person_clusters"]

    # Group person_clusters rows by frame
    rows_by_frame: dict[int, list[dict[str, str]]] = defaultdict(list)
    for r in pc_rows:
        rows_by_frame[int(r["frame"])].append(r)

    frame_entities: list[dict[str, Any]] = []

    for f_idx in sorted(rows_by_frame.keys()):
        rows = rows_by_frame[f_idx]

        # Group non-isolated persons by (group_type, group_id)
        groups: dict[tuple[str, str], dict[str, Any]] = defaultdict(
            lambda: {"members": set(), "bbox": None, "gtype": None}
        )

        for r in rows:
            gtype = r["group_type"]
            gid = r["group_id"]
            tid = int(r["track_id"])
            bbox = (
                float(r["cluster_x1"]),
                float(r["cluster_y1"]),
                float(r["cluster_x2"]),
                float(r["cluster_y2"]),
            )

            if gtype == "isolated_person":
                entity_id = f"{video_id}-P{tid:03d}"
                frame_entities.append({
                    "video_id": video_id,
                    "frame": f_idx,
                    "entity_id": entity_id,
                    "entity_type": "isolated_person",
                    "group_size": 1,
                    "member_track_ids": str(tid),
                    "x1": f"{bbox[0]:.2f}",
                    "y1": f"{bbox[1]:.2f}",
                    "x2": f"{bbox[2]:.2f}",
                    "y2": f"{bbox[3]:.2f}",
                })
            else:
                groups[(gtype, gid)]["members"].add(tid)
                groups[(gtype, gid)]["bbox"] = bbox
                groups[(gtype, gid)]["gtype"] = gtype

        # Add crowd clusters and small groups
        for (gtype, gid), gdata in groups.items():
            members = sorted(gdata["members"])
            bbox = gdata["bbox"]

            if gtype == "crowd_cluster":
                cid = int(gid)
                entity_id = f"{video_id}-C{cid:03d}"
                frame_entities.append({
                    "video_id": video_id,
                    "frame": f_idx,
                    "entity_id": entity_id,
                    "entity_type": "crowd_cluster",
                    "group_size": len(members),
                    "member_track_ids": ",".join(str(m) for m in members),
                    "x1": f"{bbox[0]:.2f}",
                    "y1": f"{bbox[1]:.2f}",
                    "x2": f"{bbox[2]:.2f}",
                    "y2": f"{bbox[3]:.2f}",
                })
            elif gtype == "small_group":
                sg_num = int(gid.split("_")[1]) if "_" in gid else int(gid)
                entity_id = f"{video_id}-SG{sg_num:03d}"
                frame_entities.append({
                    "video_id": video_id,
                    "frame": f_idx,
                    "entity_id": entity_id,
                    "entity_type": "small_group",
                    "group_size": len(members),
                    "member_track_ids": ",".join(str(m) for m in members),
                    "x1": f"{bbox[0]:.2f}",
                    "y1": f"{bbox[1]:.2f}",
                    "x2": f"{bbox[2]:.2f}",
                    "y2": f"{bbox[3]:.2f}",
                })

    # Sort strictly chronologically by frame, then entity_id
    frame_entities.sort(key=lambda x: (x["frame"], x["entity_id"]))
    return frame_entities


def compute_entity_lifetimes(
    frame_entities: list[dict[str, Any]],
    video_id: str,
) -> list[dict[str, Any]]:
    """Compute temporal lifetime, observed frames, gaps, and member tracks for every entity."""
    entity_frames: dict[str, list[int]] = defaultdict(list)
    entity_types: dict[str, str] = {}
    entity_members: dict[str, set[int]] = defaultdict(set)

    for item in frame_entities:
        eid = item["entity_id"]
        f_idx = int(item["frame"])
        etype = item["entity_type"]

        entity_frames[eid].append(f_idx)
        entity_types[eid] = etype

        raw_members = item["member_track_ids"].split(",")
        for m in raw_members:
            if m.strip():
                entity_members[eid].add(int(m.strip()))

    lifetimes: list[dict[str, Any]] = []

    # Sort entities deterministically: first by entity_type order, then by numeric id
    type_priority = {"crowd_cluster": 0, "small_group": 1, "isolated_person": 2}

    def sort_key(eid: str) -> tuple[int, int]:
        etype = entity_types[eid]
        # Extract trailing digits from entity_id
        num_match = re.search(r"(\d+)$", eid)
        num = int(num_match.group(1)) if num_match else 0
        return (type_priority.get(etype, 99), num)

    for eid in sorted(entity_frames.keys(), key=sort_key):
        frames = sorted(entity_frames[eid])
        first_frame = frames[0]
        last_frame = frames[-1]
        observed_frames = len(frames)
        missing_frame_count = (last_frame - first_frame + 1) - observed_frames
        sorted_members = sorted(entity_members[eid])
        member_str = ",".join(str(m) for m in sorted_members)

        lifetimes.append({
            "video_id": video_id,
            "entity_id": eid,
            "entity_type": entity_types[eid],
            "first_frame": first_frame,
            "last_frame": last_frame,
            "observed_frames": observed_frames,
            "missing_frame_count": missing_frame_count,
            "member_track_ids": member_str,
        })

    return lifetimes


def validate_integrity(
    canonical_data: dict[str, Any],
    frame_entities: list[dict[str, Any]],
    entity_lifetimes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Rigorous verification matching generated entities with canonical CSVs."""
    pt_rows = canonical_data["person_tracking"]
    pc_rows = canonical_data["person_clusters"]
    cf_rows = canonical_data["cluster_features"]
    pers_rows = canonical_data["persistent_clusters"]

    total_person_detections = len(pt_rows)
    unique_person_tracks = len(set(r["track_id"] for r in pt_rows))

    # Unique entities in generated data
    crowd_entities = [e for e in entity_lifetimes if e["entity_type"] == "crowd_cluster"]
    sg_entities = [e for e in entity_lifetimes if e["entity_type"] == "small_group"]
    iso_entities = [e for e in entity_lifetimes if e["entity_type"] == "isolated_person"]

    # Canonical unique counts
    canon_crowd_count = len(set(r["persistent_cluster_id"] for r in pers_rows))
    canon_sg_count = len(set(r["group_id"] for r in cf_rows if r["group_type"] == "small_group"))
    canon_iso_count = len(set(r["track_id"] for r in pc_rows if r["group_type"] == "isolated_person"))

    assert len(crowd_entities) == canon_crowd_count, (
        f"Crowd entities count mismatch: {len(crowd_entities)} vs {canon_crowd_count}"
    )
    assert len(sg_entities) == canon_sg_count, (
        f"Small group entities count mismatch: {len(sg_entities)} vs {canon_sg_count}"
    )
    assert len(iso_entities) == canon_iso_count, (
        f"Isolated persons count mismatch: {len(iso_entities)} vs {canon_iso_count}"
    )

    # Frame-by-frame person conservation check
    entities_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for fe in frame_entities:
        entities_by_frame[fe["frame"]].append(fe)

    pt_by_frame: dict[int, int] = defaultdict(int)
    for r in pt_rows:
        pt_by_frame[int(r["frame"])] += 1

    for f_idx, expected_count in pt_by_frame.items():
        ents = entities_by_frame.get(f_idx, [])
        actual_count = sum(e["group_size"] for e in ents)
        assert actual_count == expected_count, (
            f"Frame {f_idx}: person count mismatch! Entities had {actual_count}, person_tracking had {expected_count}"
        )

    # Chronological sort check
    prev_frame = 0
    for fe in frame_entities:
        assert fe["frame"] >= prev_frame, "frame_entities.csv is not sorted chronologically!"
        prev_frame = fe["frame"]

    # Gap calculation consistency check
    for el in entity_lifetimes:
        span = el["last_frame"] - el["first_frame"] + 1
        expected_missing = span - el["observed_frames"]
        assert el["missing_frame_count"] == expected_missing, (
            f"Entity {el['entity_id']}: missing_frame_count mismatch ({el['missing_frame_count']} vs {expected_missing})"
        )

    return {
        "total_person_detections": total_person_detections,
        "unique_person_tracks": unique_person_tracks,
        "total_crowd_groups": len(crowd_entities),
        "total_two_person_groups": len(sg_entities),
        "total_isolated_persons": len(iso_entities),
        "total_frame_entity_rows": len(frame_entities),
        "total_entity_lifetime_rows": len(entity_lifetimes),
        "all_records_retained": True,
    }


def save_annotation_dataset(
    frame_entities: list[dict[str, Any]],
    entity_lifetimes: list[dict[str, Any]],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Save frame_entities.csv and entity_lifetimes.csv to output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_entities_path = output_dir / "frame_entities.csv"
    entity_lifetimes_path = output_dir / "entity_lifetimes.csv"

    # 1. Write frame_entities.csv
    fe_fields = [
        "video_id",
        "frame",
        "entity_id",
        "entity_type",
        "group_size",
        "member_track_ids",
        "x1",
        "y1",
        "x2",
        "y2",
    ]
    with open(frame_entities_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fe_fields)
        writer.writeheader()
        writer.writerows(frame_entities)

    # 2. Write entity_lifetimes.csv
    el_fields = [
        "video_id",
        "entity_id",
        "entity_type",
        "first_frame",
        "last_frame",
        "observed_frames",
        "missing_frame_count",
        "member_track_ids",
    ]
    with open(entity_lifetimes_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=el_fields)
        writer.writeheader()
        writer.writerows(entity_lifetimes)

    return frame_entities_path, entity_lifetimes_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build annotation-ready entity dataset from existing pipeline CSV outputs."
    )
    parser.add_argument(
        "--video-dir",
        type=Path,
        default=Path("outputs/Frame/1"),
        help="Path to processed video directory containing person_clusters.csv and cluster_features.csv (default: outputs/Frame/1)",
    )
    parser.add_argument(
        "--video-id",
        type=str,
        default=None,
        help="Video identifier (e.g. V01). If omitted, inferred from directory name.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save generated CSV files (defaults to same as --video-dir).",
    )
    args = parser.parse_args()

    video_dir = args.video_dir.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else video_dir
    video_id = args.video_id or infer_video_id(video_dir)

    print(f"=== Building Annotation Dataset ===")
    print(f"Video Directory:   {video_dir}")
    print(f"Video ID:          {video_id}")
    print(f"Output Directory:  {output_dir}")

    # 1. Load canonical CSVs
    canonical_data = load_canonical_data(video_dir)

    # 2. Extract frame entities
    frame_entities = extract_frame_entities(video_dir, video_id, canonical_data)

    # 3. Compute entity lifetimes
    entity_lifetimes = compute_entity_lifetimes(frame_entities, video_id)

    # 4. Rigorous validation
    metrics = validate_integrity(canonical_data, frame_entities, entity_lifetimes)

    # 5. Save outputs
    fe_path, el_path = save_annotation_dataset(frame_entities, entity_lifetimes, output_dir)

    print("\n=== Generation & Validation Successful ===")
    print(f"Total person tracks:          {metrics['unique_person_tracks']}")
    print(f"Total crowd groups:           {metrics['total_crowd_groups']}")
    print(f"Total two-person groups:      {metrics['total_two_person_groups']}")
    print(f"Total isolated persons:       {metrics['total_isolated_persons']}")
    print(f"Total frame entity rows:      {metrics['total_frame_entity_rows']}")
    print(f"Total entity lifetime rows:   {metrics['total_entity_lifetime_rows']}")
    print(f"All existing records retained: {metrics['all_records_retained']}")
    print(f"\nGenerated CSV paths:")
    print(f"  - {fe_path}")
    print(f"  - {el_path}")


if __name__ == "__main__":
    main()
