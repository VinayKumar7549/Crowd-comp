#!/usr/bin/env python3
"""
export_annotated_entities.py

Final Dataset Construction Pipeline
Generates complete, synchronized, per-entity datasets linking:
  1. Permanent entity ID (video_id, entity_id, frame)
  2. All available pipeline-derived numerical features (complete archival preservation)
  3. Original tracking and group membership information (no fabricated IDs)
  4. Image patches cropped from the full-body entity bounding box
  5. Behaviour labels assigned manually
  6. Exact original frame numbers
  7. Explicit validity information for missing detections (empty/NaN values in CSV)
  8. Programmatic group split detection and supervised training exclusion

Directory structure:
  entities/<entity_id>/
      features.csv
      members.csv
      annotations.csv
      run_provenance.json
      patches/
          <entity_id>_f<frame:04d>.jpg
"""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hash of a file for run provenance."""
    if not file_path.exists():
        return "FILE_NOT_FOUND"
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def safe_float(val: Any, default: float = 0.0) -> float:
    """Safely convert value to float, handling empty, None, and NaN strings."""
    if val is None:
        return default
    try:
        s = str(val).strip()
        if not s or s.lower() in ("nan", "none", "null", ""):
            return default
        f = float(s)
        return default if math.isnan(f) or math.isinf(f) else f
    except (ValueError, TypeError):
        return default


def safe_int(val: Any, default: int = 0) -> int:
    """Safely convert value to int."""
    if val is None:
        return default
    try:
        s = str(val).strip()
        if not s or s.lower() in ("nan", "none", "null", ""):
            return default
        return int(float(s))
    except (ValueError, TypeError):
        return default


class EntityDatasetExporter:
    """
    Exports synchronized, per-entity dataset packages for manually annotated entities.
    Preserves ALL available pipeline features and tracks physical group splits.
    """

    ALL_FEATURE_FIELDS = [
        # 1. Identity & Validity Metadata
        "video_id",
        "entity_id",
        "frame",
        "is_observed",
        "is_valid_group",
        "archive_valid",
        "supervised_training_valid",
        "is_split_boundary",
        "split_details",
        "patch_path",
        "entity_type",
        "group_size",
        "member_track_ids",
        # 2. Spatial Extent & Bounding Box
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
        "bbox_width",
        "bbox_height",
        "bbox_area",
        # 3. Position & Centroid
        "centroid_x",
        "centroid_y",
        "centroid_dx",
        "centroid_dy",
        "displacement",
        # 4. Motion & Kinematics
        "velocity_x",
        "velocity_y",
        "speed",
        "acceleration",
        "direction",
        "direction_change",
        # 5. Group Geometry & Dispersion
        "density",
        "spatial_dispersion",
        "mean_distance_to_centroid",
        "median_distance_to_centroid",
        "std_distance_to_centroid",
        "max_distance_to_centroid",
        # 6. Internal Member Dynamics
        "mean_individual_speed",
        "std_individual_speed",
        "max_individual_speed",
        "mean_velocity_x",
        "mean_velocity_y",
        "velocity_dispersion",
        "directional_coherence",
        # 7. Temporal Morphometrics
        "area_change",
        "width_change",
        "height_change",
        "density_change",
        # 8. Behaviour Ground Truth
        "behaviour_label",
        "annotation_status",
    ]

    MEMBERS_FIELDS = [
        "video_id",
        "entity_id",
        "frame",
        "track_id",
        "detection_confidence",
        "person_x1",
        "person_y1",
        "person_x2",
        "person_y2",
        "person_width",
        "person_height",
        "foot_x",
        "foot_y",
        "distance_to_centroid",
        "individual_speed",
        "individual_direction",
        "entity_state_in_frame",
    ]

    def __init__(
        self,
        video_dir: str | Path = "outputs/Frame/1",
        frames_dir: str | Path = "datasets/Frame/Frame/1",
        video_id: Optional[str] = None,
        output_dir: str | Path = "entities",
        target_patch_size: tuple[int, int] = (160, 160),
        padding_ratio: float = 0.10,
    ):
        self.video_dir = Path(video_dir).resolve()
        self.frames_dir = Path(frames_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.target_patch_size = target_patch_size
        self.padding_ratio = padding_ratio

        # Determine normalized video ID
        if video_id is not None and str(video_id).strip():
            vid_clean = str(video_id).strip()
            if vid_clean.isdigit():
                self.video_id = f"V{int(vid_clean):02d}"
            else:
                self.video_id = vid_clean
        else:
            p_name = self.video_dir.name
            if p_name.isdigit():
                self.video_id = f"V{int(p_name):02d}"
            elif p_name.startswith("V") and p_name[1:].isdigit():
                self.video_id = p_name
            else:
                self.video_id = p_name

        # Pipeline input files
        self.annotations_path = self.video_dir / "behaviour_annotations.csv"
        self.fe_path = self.video_dir / "frame_entities.csv"
        self.pt_path = self.video_dir / "person_tracking.csv"
        self.pc_path = self.video_dir / "person_clusters.csv"
        self.cst_path = self.video_dir / "cluster_spatiotemporal_features.csv"
        self.pm_path = self.video_dir / "person_motion_features.csv"

        for p in (self.annotations_path, self.fe_path, self.pt_path):
            if not p.exists():
                raise FileNotFoundError(f"Required pipeline output missing: {p}")

        # Provenance tracking
        self.provenance = {
            "annotations_sha256": compute_sha256(self.annotations_path),
            "frame_entities_sha256": compute_sha256(self.fe_path),
            "person_tracking_sha256": compute_sha256(self.pt_path),
            "cluster_spatiotemporal_features_sha256": compute_sha256(self.cst_path),
            "person_motion_features_sha256": compute_sha256(self.pm_path),
            "source_video_dir": str(self.video_dir),
            "source_frames_dir": str(self.frames_dir),
            "video_id": self.video_id,
        }

        self._load_metadata()

    def _load_metadata(self):
        """Index pipeline outputs and precompute physical group split boundaries."""
        print(f"[EntityExporter] Indexing pipeline data from {self.video_dir} for video {self.video_id}...")

        # 1. Manual Behaviour Annotations
        self.annotations_by_entity: dict[str, list[dict]] = defaultdict(list)
        with open(self.annotations_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                eid = r["entity_id"]
                self.annotations_by_entity[eid].append({
                    "video_id": r.get("video_id", self.video_id),
                    "entity_id": eid,
                    "entity_type": r["entity_type"],
                    "start_frame": int(r["start_frame"]),
                    "end_frame": int(r["end_frame"]),
                    "behaviour_label": r["behaviour_label"],
                    "annotation_status": r.get("annotation_status", "verified"),
                })

        # 2. Frame Entities & Person-to-Entity mapping
        self.fe_by_entity_frame: dict[tuple[str, int], dict] = {}
        self.frames_by_entity: dict[str, list[int]] = defaultdict(list)
        self.entity_members_by_frame: dict[tuple[str, int], set[int]] = {}
        self.person_entity_by_frame: dict[tuple[int, int], tuple[str, str]] = {}  # (frame, track_id) -> (entity_id, entity_type)

        with open(self.fe_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                eid = r["entity_id"]
                fn = int(r["frame"])
                etype = r["entity_type"]
                self.fe_by_entity_frame[(eid, fn)] = r
                self.frames_by_entity[eid].append(fn)

                mems = set(int(x) for x in r["member_track_ids"].split(",") if x.strip())
                self.entity_members_by_frame[(eid, fn)] = mems
                for m in mems:
                    self.person_entity_by_frame[(fn, m)] = (eid, etype)

        for eid in self.frames_by_entity:
            self.frames_by_entity[eid].sort()

        # 3. Person Tracking: (frame, track_id) -> row
        self.pt_by_frame_track: dict[tuple[int, int], dict] = {}
        with open(self.pt_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                fn = int(r["frame"])
                tid = int(r["track_id"])
                self.pt_by_frame_track[(fn, tid)] = r

        # 4. Spatiotemporal Cluster Features: (cluster_num, frame) -> row
        self.cst_by_cluster_frame: dict[tuple[int, int], dict] = {}
        if self.cst_path.exists():
            with open(self.cst_path, "r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    fn = int(r["frame"])
                    cid = safe_int(r["persistent_cluster_id"], -1)
                    if cid != -1:
                        self.cst_by_cluster_frame[(cid, fn)] = r

        # 5. Person Motion Features: (track_id, frame) -> row
        self.pm_by_track_frame: dict[tuple[int, int], dict] = {}
        if self.pm_path.exists():
            with open(self.pm_path, "r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    fn = int(r["frame"])
                    tid = safe_int(r["track_id"], -1)
                    if tid != -1:
                        self.pm_by_track_frame[(tid, fn)] = r

        # 6. Person Clusters (State tracking): (frame, track_id) -> group_type
        self.pc_state_by_frame_track: dict[tuple[int, int], str] = {}
        if self.pc_path.exists():
            with open(self.pc_path, "r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    fn = int(r["frame"])
                    tid = int(r["track_id"])
                    self.pc_state_by_frame_track[(fn, tid)] = r.get("group_type", "isolated_person")

        # 7. Precompute Physical Group Split Boundaries
        self._detect_all_group_splits()

        print(
            f"[EntityExporter] Loaded {len(self.annotations_by_entity)} annotated entities, "
            f"{len(self.fe_by_entity_frame)} entity-frame records, "
            f"{len(self.pt_by_frame_track)} person tracking records."
        )

    def _detect_all_group_splits(self):
        """
        Detects physical group split events across all entities.
        A physical group split occurs when members of an existing group at frame f_prev
        permanently separate and diverge to a different group entity of equivalent scale
        (e.g., crowd_cluster members diverging to form another crowd_cluster, like V01-C029 at frame 331).
        Transient tracking fluctuations where members return within subsequent frames are excluded.
        """
        self.split_events_by_entity_frame: dict[tuple[str, int], str] = {}

        for eid, frames in self.frames_by_entity.items():
            if "-C" not in eid and "-SG" not in eid:
                continue

            for i in range(1, len(frames)):
                f_prev = frames[i - 1]
                f_curr = frames[i]

                # Only examine consecutive or closely following frames (gap <= 3)
                if f_curr - f_prev > 3:
                    continue

                m_prev = self.entity_members_by_frame.get((eid, f_prev), set())
                m_curr = self.entity_members_by_frame.get((eid, f_curr), set())

                lost_members = m_prev - m_curr
                if not lost_members:
                    continue

                # Filter out transient fluctuations: check if lost members return within next 5 frames
                permanent_lost = set()
                for m in lost_members:
                    returns = False
                    for f_future in frames[i:]:
                        if f_future > f_curr + 5:
                            break
                        if m in self.entity_members_by_frame.get((eid, f_future), set()):
                            returns = True
                            break
                    if not returns:
                        permanent_lost.add(m)

                if not permanent_lost:
                    continue

                # Check destinations of permanently lost members in frame f_curr
                group_destinations = {}
                for m in permanent_lost:
                    dest_info = self.person_entity_by_frame.get((f_curr, m))
                    if dest_info:
                        dest_eid, dest_etype = dest_info
                        # For crowd cluster, genuine split is when members diverge to another crowd_cluster
                        # For small group, genuine split is when members diverge to another small_group or crowd_cluster
                        if dest_eid != eid and (dest_etype == "crowd_cluster" or ("-SG" in eid and dest_etype == "small_group")):
                            group_destinations[m] = dest_eid

                # If lost members formed or joined another cluster/group permanently, record physical split
                if group_destinations:
                    detail = (
                        f"Physical split at frame {f_curr}: members {sorted(list(group_destinations.keys()))} "
                        f"diverged to {group_destinations}"
                    )
                    self.split_events_by_entity_frame[(eid, f_curr)] = detail

    def _extract_crop_patch(
        self,
        frame_num: int,
        bbox: list[float],
    ) -> Optional[np.ndarray]:
        """
        Crop entity bounding box with consistent context padding and aspect-ratio-preserving resize.
        Returns standardized [160, 160, 3] BGR image.
        """
        img_path = self.frames_dir / f"{frame_num}.jpg"
        if not img_path.exists():
            return None

        img = cv2.imread(str(img_path))
        if img is None:
            return None

        h_img, w_img = img.shape[:2]
        x1, y1, x2, y2 = bbox

        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        pad_x = self.padding_ratio * bw
        pad_y = self.padding_ratio * bh

        x1_pad = max(0, int(round(x1 - pad_x)))
        y1_pad = max(0, int(round(y1 - pad_y)))
        x2_pad = min(w_img, int(round(x2 + pad_x)))
        y2_pad = min(h_img, int(round(y2 + pad_y)))

        if x2_pad <= x1_pad or y2_pad <= y1_pad:
            return None

        crop = img[y1_pad:y2_pad, x1_pad:x2_pad]
        crop_h, crop_w = crop.shape[:2]
        if crop_h == 0 or crop_w == 0:
            return None

        target_w, target_h = self.target_patch_size
        scale = min(target_w / float(crop_w), target_h / float(crop_h))
        new_w = max(1, int(round(crop_w * scale)))
        new_h = max(1, int(round(crop_h * scale)))

        resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        off_x = (target_w - new_w) // 2
        off_y = (target_h - new_h) // 2
        canvas[off_y:off_y + new_h, off_x:off_x + new_w] = resized

        return canvas

    def export_entity(
        self,
        entity_id: str,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """
        Export complete synchronized package for a single entity across its annotated interval.
        """
        if entity_id not in self.annotations_by_entity:
            raise KeyError(f"Entity '{entity_id}' has no manual behaviour annotations in {self.annotations_path}")

        ann_list = self.annotations_by_entity[entity_id]
        entity_dir = self.output_dir / entity_id
        patches_dir = entity_dir / "patches"
        entity_dir.mkdir(parents=True, exist_ok=True)
        patches_dir.mkdir(parents=True, exist_ok=True)

        entity_ann_bytes = json.dumps(ann_list, sort_keys=True).encode("utf-8")
        entity_ann_hash = hashlib.sha256(entity_ann_bytes).hexdigest()

        prov_path = entity_dir / "run_provenance.json"
        if not force_refresh and prov_path.exists():
            try:
                with open(prov_path, "r", encoding="utf-8") as pf:
                    existing_prov = json.load(pf)
                if (
                    existing_prov.get("entity_annotation_sha256") == entity_ann_hash
                    and existing_prov.get("frame_entities_sha256") == self.provenance["frame_entities_sha256"]
                    and existing_prov.get("person_tracking_sha256") == self.provenance["person_tracking_sha256"]
                ):
                    print(f"[EntityExporter] Entity {entity_id} up-to-date with matching provenance. Skipping.")
                    return {"entity_id": entity_id, "status": "up_to_date", "path": str(entity_dir)}
            except Exception:
                pass

        print(f"[EntityExporter] Exporting synchronized package for {entity_id} -> {entity_dir}...")

        # Complete archival frames for this entity:
        # Union of all manual annotation interval frames PLUS all observed frames from frame_entities.csv
        ann_frames = set()
        for a in ann_list:
            ann_frames.update(range(a["start_frame"], a["end_frame"] + 1))
        obs_frames = set(self.frames_by_entity.get(entity_id, []))
        all_entity_frames = sorted(list(ann_frames.union(obs_frames)))

        # 1. Export annotations.csv (all manual intervals preserved exactly)
        ann_out_path = entity_dir / "annotations.csv"
        ann_fields = [
            "video_id", "entity_id", "entity_type", "start_frame", "end_frame",
            "behaviour_label", "annotation_status", "provenance_sha256"
        ]
        with open(ann_out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=ann_fields)
            w.writeheader()
            for a in ann_list:
                w.writerow({
                    **a,
                    "video_id": self.video_id,
                    "provenance_sha256": self.provenance["annotations_sha256"]
                })

        # 2. Extract features and members frame-by-frame
        features_rows: list[dict] = []
        members_rows: list[dict] = []

        total_observed = 0
        total_missing = 0
        detected_splits: list[int] = []
        conflicting_frames: list[int] = []

        is_cluster = ("-C" in entity_id)
        is_group = ("-SG" in entity_id)
        is_person = ("-P" in entity_id)

        cluster_num = safe_int(entity_id.split("-C")[-1], -1) if is_cluster else -1
        track_num = safe_int(entity_id.split("-P")[-1], -1) if is_person else -1

        prev_obs_feat: Optional[dict] = None

        for fn in all_entity_frames:
            fe_row = self.fe_by_entity_frame.get((entity_id, fn))
            is_obs = (fe_row is not None)

            # Determine frame-specific annotation label across all intervals
            matching_anns = [a for a in ann_list if a["start_frame"] <= fn <= a["end_frame"]]
            if not matching_anns:
                frame_label = "Unlabelled"
                frame_status = "unlabelled"
            elif len(matching_anns) == 1:
                frame_label = matching_anns[0]["behaviour_label"]
                frame_status = matching_anns[0]["annotation_status"]
            else:
                # Multiple intervals cover this frame! Check for label consensus vs conflict
                distinct_labels = sorted(list(set(a["behaviour_label"] for a in matching_anns)))
                if len(distinct_labels) == 1:
                    frame_label = distinct_labels[0]
                    frame_status = matching_anns[0]["annotation_status"]
                else:
                    # Conflicting overlapping annotations! Flag explicitly for review
                    frame_label = f"Conflicting: {'/'.join(distinct_labels)}"
                    frame_status = "conflicting_review_needed"
                    conflicting_frames.append(fn)

            # Check programmatic split event
            split_detail = self.split_events_by_entity_frame.get((entity_id, fn), "")
            is_split = 1 if split_detail else 0
            if is_split:
                detected_splits.append(fn)

            # Explicit distinction: archive_valid vs supervised_training_valid
            archive_valid = 1
            is_sup_valid = (
                is_obs == 1
                and is_split == 0
                and frame_label in ("Neutral", "Panic", "Fight", "Congestion", "Obstacle", "Abnormal")
                and frame_status in ("verified", "manual")
            )
            supervised_training_valid = 1 if is_sup_valid else 0

            if is_obs:
                total_observed += 1

                # Visual patch extraction
                bbox = [
                    float(fe_row["x1"]), float(fe_row["y1"]),
                    float(fe_row["x2"]), float(fe_row["y2"])
                ]
                patch_filename = f"{entity_id}_f{fn:04d}.jpg"
                patch_file = patches_dir / patch_filename
                patch_rel_path = f"patches/{patch_filename}"

                if not patch_file.exists() or force_refresh:
                    patch_img = self._extract_crop_patch(fn, bbox)
                    if patch_img is not None:
                        cv2.imwrite(str(patch_file), patch_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    else:
                        patch_rel_path = ""

                # Feature Extraction: Complete Preservation
                cst_row = self.cst_by_cluster_frame.get((cluster_num, fn), {}) if is_cluster else {}
                pm_row = self.pm_by_track_frame.get((track_num, fn), {}) if is_person else {}

                bw = float(fe_row["x2"]) - float(fe_row["x1"])
                bh = float(fe_row["y2"]) - float(fe_row["y1"])
                cx = (float(fe_row["x1"]) + float(fe_row["x2"])) / 2.0
                cy = (float(fe_row["y1"]) + float(fe_row["y2"])) / 2.0
                barea = bw * bh

                # Kinematics and dynamics derivation based on entity type
                if is_cluster:
                    c_cx = safe_float(cst_row.get("centroid_x", cx))
                    c_cy = safe_float(cst_row.get("centroid_y", cy))
                    c_dx = safe_float(cst_row.get("centroid_dx", 0.0))
                    c_dy = safe_float(cst_row.get("centroid_dy", 0.0))
                    c_disp = safe_float(cst_row.get("cluster_displacement", math.sqrt(c_dx**2 + c_dy**2)))
                    vx = safe_float(cst_row.get("cluster_velocity_x", 0.0))
                    vy = safe_float(cst_row.get("cluster_velocity_y", 0.0))
                    spd = safe_float(cst_row.get("cluster_speed", 0.0))
                    acc = safe_float(cst_row.get("cluster_acceleration", 0.0))
                    direction = safe_float(cst_row.get("cluster_direction", 0.0))
                    dir_chg = safe_float(cst_row.get("cluster_direction_change", 0.0))
                    density = safe_float(cst_row.get("density", 0.0))
                    dispersion = safe_float(cst_row.get("spatial_dispersion", 0.0))
                    mean_dist = safe_float(cst_row.get("mean_distance_to_centroid", 0.0))
                    median_dist = safe_float(cst_row.get("median_distance_to_centroid", 0.0))
                    std_dist = safe_float(cst_row.get("std_distance_to_centroid", 0.0))
                    max_dist = safe_float(cst_row.get("max_distance_to_centroid", 0.0))
                    mean_indiv_spd = safe_float(cst_row.get("mean_individual_speed", 0.0))
                    std_indiv_spd = safe_float(cst_row.get("std_individual_speed", 0.0))
                    max_indiv_spd = safe_float(cst_row.get("max_individual_speed", 0.0))
                    mean_vx = safe_float(cst_row.get("mean_velocity_x", 0.0))
                    mean_vy = safe_float(cst_row.get("mean_velocity_y", 0.0))
                    vel_disp = safe_float(cst_row.get("velocity_dispersion", 0.0))
                    dir_coh = safe_float(cst_row.get("directional_coherence", 1.0))
                    area_chg = safe_float(cst_row.get("area_change", 0.0))
                    w_chg = safe_float(cst_row.get("width_change", 0.0))
                    h_chg = safe_float(cst_row.get("height_change", 0.0))
                    density_chg = safe_float(cst_row.get("density_change", 0.0))
                elif is_person:
                    c_cx = safe_float(pm_row.get("foot_x", cx))
                    c_cy = safe_float(pm_row.get("foot_y", cy))
                    c_dx = safe_float(pm_row.get("dx", 0.0))
                    c_dy = safe_float(pm_row.get("dy", 0.0))
                    c_disp = safe_float(pm_row.get("displacement", math.sqrt(c_dx**2 + c_dy**2)))
                    vx = safe_float(pm_row.get("velocity_x", 0.0))
                    vy = safe_float(pm_row.get("velocity_y", 0.0))
                    spd = safe_float(pm_row.get("speed", 0.0))
                    acc = safe_float(pm_row.get("acceleration", 0.0))
                    direction = safe_float(pm_row.get("direction", 0.0))
                    dir_chg = safe_float(pm_row.get("direction_change", 0.0))
                    density = 1.0 / max(1.0, barea)
                    dispersion = 0.0
                    mean_dist = 0.0
                    median_dist = 0.0
                    std_dist = 0.0
                    max_dist = 0.0
                    mean_indiv_spd = spd
                    std_indiv_spd = 0.0
                    max_indiv_spd = spd
                    mean_vx = vx
                    mean_vy = vy
                    vel_disp = 0.0
                    dir_coh = 1.0
                    area_chg = 0.0
                    w_chg = 0.0
                    h_chg = 0.0
                    density_chg = 0.0
                else:  # small_group (dyad)
                    m_tids = [int(m) for m in fe_row["member_track_ids"].split(",") if m.strip()]
                    speeds, vels, dists = [], [], []
                    c_cx, c_cy = cx, cy

                    for m_tid in m_tids:
                        pm_rec = self.pm_by_track_frame.get((m_tid, fn), {})
                        pt_rec = self.pt_by_frame_track.get((fn, m_tid), {})
                        s = safe_float(pm_rec.get("speed", 0.0))
                        speeds.append(s)
                        vels.append((safe_float(pm_rec.get("velocity_x", 0.0)), safe_float(pm_rec.get("velocity_y", 0.0))))

                        fx = safe_float(pt_rec.get("foot_x", (safe_float(pt_rec.get("x1")) + safe_float(pt_rec.get("x2"))) / 2.0))
                        fy = safe_float(pt_rec.get("foot_y", safe_float(pt_rec.get("y2"))))
                        dists.append(math.sqrt((fx - c_cx)**2 + (fy - c_cy)**2))

                    spd = float(np.mean(speeds)) if speeds else 0.0
                    mean_indiv_spd = spd
                    std_indiv_spd = float(np.std(speeds)) if len(speeds) > 1 else 0.0
                    max_indiv_spd = float(np.max(speeds)) if speeds else 0.0
                    vel_disp = std_indiv_spd

                    if len(vels) == 2:
                        vx = (vels[0][0] + vels[1][0]) / 2.0
                        vy = (vels[0][1] + vels[1][1]) / 2.0
                        norm0 = math.sqrt(vels[0][0]**2 + vels[0][1]**2)
                        norm1 = math.sqrt(vels[1][0]**2 + vels[1][1]**2)
                        dir_coh = float(np.clip((vels[0][0]*vels[1][0] + vels[0][1]*vels[1][1]) / (norm0 * norm1), -1.0, 1.0)) if norm0 > 0.1 and norm1 > 0.1 else 1.0
                    else:
                        vx, vy = 0.0, 0.0
                        dir_coh = 1.0

                    mean_vx, mean_vy = vx, vy
                    density = len(m_tids) / max(1.0, barea)
                    dispersion = bw / 4.0
                    mean_dist = float(np.mean(dists)) if dists else 0.0
                    median_dist = float(np.median(dists)) if dists else 0.0
                    std_dist = float(np.std(dists)) if len(dists) > 1 else 0.0
                    max_dist = float(np.max(dists)) if dists else 0.0

                    if prev_obs_feat:
                        c_dx = c_cx - float(prev_obs_feat["centroid_x"])
                        c_dy = c_cy - float(prev_obs_feat["centroid_y"])
                        c_disp = math.sqrt(c_dx**2 + c_dy**2)
                        acc = spd - float(prev_obs_feat["speed"])
                        direction = math.atan2(vy, vx)
                        dir_chg = direction - float(prev_obs_feat["direction"])
                        area_chg = barea - float(prev_obs_feat["bbox_area"])
                        w_chg = bw - float(prev_obs_feat["bbox_width"])
                        h_chg = bh - float(prev_obs_feat["bbox_height"])
                        density_chg = density - float(prev_obs_feat["density"])
                    else:
                        c_dx, c_dy, c_disp, acc, direction, dir_chg = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                        area_chg, w_chg, h_chg, density_chg = 0.0, 0.0, 0.0, 0.0

                feat_dict = {
                    "video_id": self.video_id,
                    "entity_id": entity_id,
                    "frame": fn,
                    "is_observed": 1,
                    "is_valid_group": 1 if (is_cluster or is_group) else 0,
                    "archive_valid": archive_valid,
                    "supervised_training_valid": supervised_training_valid,
                    "is_split_boundary": is_split,
                    "split_details": split_detail,
                    "patch_path": patch_rel_path,
                    "entity_type": fe_row["entity_type"],
                    "group_size": safe_int(fe_row["group_size"], 1),
                    "member_track_ids": fe_row["member_track_ids"],
                    "bbox_x1": f"{float(fe_row['x1']):.2f}",
                    "bbox_y1": f"{float(fe_row['y1']):.2f}",
                    "bbox_x2": f"{float(fe_row['x2']):.2f}",
                    "bbox_y2": f"{float(fe_row['y2']):.2f}",
                    "bbox_width": f"{bw:.2f}",
                    "bbox_height": f"{bh:.2f}",
                    "bbox_area": f"{barea:.2f}",
                    "centroid_x": f"{c_cx:.2f}",
                    "centroid_y": f"{c_cy:.2f}",
                    "centroid_dx": f"{c_dx:.2f}",
                    "centroid_dy": f"{c_dy:.2f}",
                    "displacement": f"{c_disp:.2f}",
                    "velocity_x": f"{vx:.4f}",
                    "velocity_y": f"{vy:.4f}",
                    "speed": f"{spd:.4f}",
                    "acceleration": f"{acc:.4f}",
                    "direction": f"{direction:.4f}",
                    "direction_change": f"{dir_chg:.4f}",
                    "density": f"{density:.6f}",
                    "spatial_dispersion": f"{dispersion:.4f}",
                    "mean_distance_to_centroid": f"{mean_dist:.4f}",
                    "median_distance_to_centroid": f"{median_dist:.4f}",
                    "std_distance_to_centroid": f"{std_dist:.4f}",
                    "max_distance_to_centroid": f"{max_dist:.4f}",
                    "mean_individual_speed": f"{mean_indiv_spd:.4f}",
                    "std_individual_speed": f"{std_indiv_spd:.4f}",
                    "max_individual_speed": f"{max_indiv_spd:.4f}",
                    "mean_velocity_x": f"{mean_vx:.4f}",
                    "mean_velocity_y": f"{mean_vy:.4f}",
                    "velocity_dispersion": f"{vel_disp:.4f}",
                    "directional_coherence": f"{dir_coh:.4f}",
                    "area_change": f"{area_chg:.4f}",
                    "width_change": f"{w_chg:.4f}",
                    "height_change": f"{h_chg:.4f}",
                    "density_change": f"{density_chg:.6f}",
                    "behaviour_label": frame_label,
                    "annotation_status": frame_status,
                }
                features_rows.append(feat_dict)
                prev_obs_feat = feat_dict

                # Populate member details for actual detected members
                m_tids = [int(m) for m in fe_row["member_track_ids"].split(",") if m.strip()]
                for m_tid in m_tids:
                    pt_rec = self.pt_by_frame_track.get((fn, m_tid), {})
                    pm_rec = self.pm_by_track_frame.get((m_tid, fn), {})

                    p_x1 = safe_float(pt_rec.get("x1", 0.0))
                    p_y1 = safe_float(pt_rec.get("y1", 0.0))
                    p_x2 = safe_float(pt_rec.get("x2", 0.0))
                    p_y2 = safe_float(pt_rec.get("y2", 0.0))
                    f_x = safe_float(pt_rec.get("foot_x", (p_x1 + p_x2) / 2.0))
                    f_y = safe_float(pt_rec.get("foot_y", p_y2))

                    dist_c = math.sqrt((f_x - c_cx) ** 2 + (f_y - c_cy) ** 2)
                    m_state = self.pc_state_by_frame_track.get((fn, m_tid), fe_row["entity_type"])

                    members_rows.append({
                        "video_id": self.video_id,
                        "entity_id": entity_id,
                        "frame": fn,
                        "track_id": m_tid,
                        "detection_confidence": f"{safe_float(pt_rec.get('confidence', 1.0)):.4f}",
                        "person_x1": f"{p_x1:.2f}",
                        "person_y1": f"{p_y1:.2f}",
                        "person_x2": f"{p_x2:.2f}",
                        "person_y2": f"{p_y2:.2f}",
                        "person_width": f"{max(0.0, p_x2 - p_x1):.2f}",
                        "person_height": f"{max(0.0, p_y2 - p_y1):.2f}",
                        "foot_x": f"{f_x:.2f}",
                        "foot_y": f"{f_y:.2f}",
                        "distance_to_centroid": f"{dist_c:.2f}",
                        "individual_speed": f"{safe_float(pm_rec.get('speed', 0.0)):.4f}",
                        "individual_direction": f"{safe_float(pm_rec.get('direction', 0.0)):.4f}",
                        "entity_state_in_frame": m_state,
                    })
            else:
                total_missing += 1
                # Archival Missing Observation: Store empty / NaN values with explicit is_observed = 0
                feat_dict = {
                    "video_id": self.video_id,
                    "entity_id": entity_id,
                    "frame": fn,
                    "is_observed": 0,
                    "is_valid_group": 0,
                    "archive_valid": 1,
                    "supervised_training_valid": 0,
                    "is_split_boundary": 0,
                    "split_details": "",
                    "patch_path": "",
                    "entity_type": ann_list[0]["entity_type"],
                    "group_size": "",
                    "member_track_ids": "",
                    "bbox_x1": "", "bbox_y1": "", "bbox_x2": "", "bbox_y2": "",
                    "bbox_width": "", "bbox_height": "", "bbox_area": "",
                    "centroid_x": "", "centroid_y": "", "centroid_dx": "", "centroid_dy": "",
                    "displacement": "", "velocity_x": "", "velocity_y": "", "speed": "",
                    "acceleration": "", "direction": "", "direction_change": "",
                    "density": "", "spatial_dispersion": "",
                    "mean_distance_to_centroid": "", "median_distance_to_centroid": "",
                    "std_distance_to_centroid": "", "max_distance_to_centroid": "",
                    "mean_individual_speed": "", "std_individual_speed": "",
                    "max_individual_speed": "", "mean_velocity_x": "",
                    "mean_velocity_y": "", "velocity_dispersion": "",
                    "directional_coherence": "", "area_change": "",
                    "width_change": "", "height_change": "", "density_change": "",
                    "behaviour_label": frame_label,
                    "annotation_status": frame_status,
                }
                features_rows.append(feat_dict)
                # Note: No fabricated member records (e.g. track_id = -1) are written to members.csv

        # 3. Write features.csv
        feat_out_path = entity_dir / "features.csv"
        with open(feat_out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.ALL_FEATURE_FIELDS)
            w.writeheader()
            w.writerows(features_rows)

        # 4. Write members.csv
        members_out_path = entity_dir / "members.csv"
        with open(members_out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.MEMBERS_FIELDS)
            w.writeheader()
            w.writerows(members_rows)

        # 5. Write run_provenance.json
        provenance_data = {
            **self.provenance,
            "entity_id": entity_id,
            "entity_annotation_sha256": entity_ann_hash,
            "entity_type": ann_list[0]["entity_type"],
            "annotated_intervals": [
                {
                    "start_frame": a["start_frame"],
                    "end_frame": a["end_frame"],
                    "behaviour_label": a["behaviour_label"],
                    "annotation_status": a.get("annotation_status", "verified")
                }
                for a in ann_list
            ],
            "archival_start_frame": all_entity_frames[0],
            "archival_end_frame": all_entity_frames[-1],
            "total_archival_frames": len(all_entity_frames),
            "observed_frames": total_observed,
            "missing_frames": total_missing,
            "unlabelled_frames": sum(1 for r in features_rows if r["behaviour_label"] == "Unlabelled"),
            "has_split_boundary": len(detected_splits) > 0,
            "split_boundary_frames": detected_splits,
            "has_conflicting_annotations": len(conflicting_frames) > 0,
            "conflicting_frames": conflicting_frames,
            "behaviour_label": ann_list[0]["behaviour_label"] if len(set(a["behaviour_label"] for a in ann_list)) == 1 else "Multi-Interval/Mixed",
            "export_timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with open(prov_path, "w", encoding="utf-8") as pf:
            json.dump(provenance_data, pf, indent=2)

        return {
            "entity_id": entity_id,
            "status": "exported",
            "path": str(entity_dir),
            "total_frames": len(all_entity_frames),
            "observed_frames": total_observed,
            "missing_frames": total_missing,
            "unlabelled_frames": sum(1 for r in features_rows if r["behaviour_label"] == "Unlabelled"),
            "split_boundary_frames": detected_splits,
            "conflicting_frames": conflicting_frames,
        }

    def export_all(self, force_refresh: bool = False) -> list[dict]:
        """Export all manually annotated entities in the video."""
        results = []
        for eid in sorted(self.annotations_by_entity.keys()):
            res = self.export_entity(eid, force_refresh=force_refresh)
            results.append(res)
        return results


class EntityMultimodalDataset(Dataset):
    """
    PyTorch Dataset loading synchronized visual patch sequences, numerical features,
    validity masks, and labels from an exported entity package (`entities/<entity_id>/`).

    Programmatically enforces physical split boundary exclusion:
    Windows crossing an entity split boundary are automatically excluded from supervised training
    when `exclude_split_windows=True`.
    """

    FEATURE_KEYS_21 = [
        "centroid_x", "centroid_y", "velocity_x", "velocity_y", "speed",
        "acceleration", "direction", "direction_change",
        "bbox_width", "bbox_height", "bbox_area", "density", "spatial_dispersion",
        "mean_distance_to_centroid", "max_distance_to_centroid", "mean_individual_speed",
        "std_individual_speed", "velocity_dispersion", "directional_coherence",
        "area_change", "density_change"
    ]

    SUPERVISED_LABELS = {
        "Neutral": 0,
        "Panic": 1,
        "Fight": 2,
        "Congestion": 3,
        "Obstacle": 4,
        "Abnormal": 4,
    }

    LABEL_TO_IDX = {
        "Neutral": 0,
        "Panic": 1,
        "Fight": 2,
        "Congestion": 3,
        "Obstacle": 4,
        "Abnormal": 4,
        "Mixed": -1,
        "Unknown": -1,
        "Conflicting": -1,
        "Unlabelled": -1,
        "Unannotated": -1,
    }

    def __init__(
        self,
        entity_dir: str | Path,
        sequence_length: Optional[int] = 16,
        stride: int = 16,
        feature_keys: Optional[list[str]] = None,
        exclude_split_windows: bool = True,
        exclude_non_supervised_windows: Optional[bool] = None,
        max_missing: int = 4,
        max_consecutive_missing: int = 2,
        target_fps: Optional[float] = None,
        source_fps: Optional[float] = None,
        temporal_stride: Optional[int] = None,
        max_consecutive_missing_seconds: Optional[float] = None,
        sliding_step_frames: Optional[int] = None,
        allow_weak_labels: bool = False,
    ):
        self.entity_dir = Path(entity_dir).resolve()
        self.features_path = self.entity_dir / "features.csv"
        self.members_path = self.entity_dir / "members.csv"
        self.patches_dir = self.entity_dir / "patches"

        if not self.features_path.exists():
            raise FileNotFoundError(f"Missing features.csv in {self.entity_dir}")

        with open(self.features_path, "r", encoding="utf-8") as f:
            self.features = list(csv.DictReader(f))

        self.sequence_length = sequence_length
        self.stride = stride
        self.feature_keys = feature_keys or self.FEATURE_KEYS_21
        self.exclude_split_windows = exclude_split_windows
        self.max_missing = max_missing
        self.max_consecutive_missing = max_consecutive_missing
        self.max_consecutive_missing_seconds = max_consecutive_missing_seconds
        self.allow_weak_labels = allow_weak_labels

        # Resolve FPS and temporal stride
        self.source_fps = source_fps or self._infer_source_fps()
        self.target_fps = target_fps
        if temporal_stride is not None:
            self.temporal_stride = max(1, int(temporal_stride))
        elif target_fps is not None:
            self.temporal_stride = max(1, int(round(self.source_fps / target_fps)))
        else:
            self.temporal_stride = 1

        if exclude_non_supervised_windows is not None:
            self.exclude_non_supervised = exclude_non_supervised_windows
        else:
            self.exclude_non_supervised = exclude_split_windows

        # Fast lookup mapping: source_frame -> row dict
        self.feat_by_frame = {int(r["frame"]): r for r in self.features}
        self.frames_sorted = sorted(self.feat_by_frame.keys())
        self.first_frame = self.frames_sorted[0] if self.frames_sorted else 0
        self.last_frame = self.frames_sorted[-1] if self.frames_sorted else 0

        self.samples = []
        self.split_excluded_count = 0
        self.conflict_excluded_count = 0
        self.missing_excluded_count = 0
        self.non_supervised_excluded_count = 0
        self.label_transition_excluded_count = 0

        total_rows = len(self.features)

        # Legacy consecutive-row mode for backward compatibility when target_fps is None and temporal_stride == 1
        if self.target_fps is None and self.temporal_stride == 1 and sliding_step_frames is None:
            if self.sequence_length is None or self.sequence_length >= total_rows:
                window_indices = list(range(total_rows))
                is_sup_valid, reason = self._evaluate_legacy_window(window_indices)
                if self.exclude_non_supervised and not is_sup_valid:
                    self._record_exclusion(reason)
                else:
                    self.samples.append((window_indices, is_sup_valid, reason, "legacy"))
            else:
                for s in range(0, total_rows - self.sequence_length + 1, self.stride):
                    window_indices = list(range(s, s + self.sequence_length))
                    is_sup_valid, reason = self._evaluate_legacy_window(window_indices)
                    if self.exclude_non_supervised and not is_sup_valid:
                        self._record_exclusion(reason)
                        continue
                    self.samples.append((window_indices, is_sup_valid, reason, "legacy"))
        else:
            # True Source Frame Temporal Sampling Mode
            T = self.sequence_length or total_rows
            span_source = (T - 1) * self.temporal_stride + 1
            if sliding_step_frames is not None:
                step = sliding_step_frames
            else:
                step = self.stride * self.temporal_stride

            if (self.last_frame - self.first_frame + 1) >= span_source:
                for s_frame in range(self.first_frame, self.last_frame - span_source + 2, max(1, step)):
                    sampled_frames = [s_frame + t * self.temporal_stride for t in range(T)]
                    is_sup_valid, reason = self._evaluate_sampled_window(sampled_frames)
                    if self.exclude_non_supervised and not is_sup_valid:
                        self._record_exclusion(reason)
                        continue
                    self.samples.append((sampled_frames, is_sup_valid, reason, "sampled"))

    def _infer_source_fps(self) -> float:
        try:
            m = re.search(r"V(\d+)", self.entity_dir.name, re.IGNORECASE)
            if m:
                v_num = int(m.group(1))
                v_meta = Path("outputs") / "Frame" / str(v_num) / "video_metadata.json"
                if v_meta.exists():
                    with open(v_meta, "r", encoding="utf-8") as f:
                        d = json.load(f)
                        return float(d.get("source_fps", 25.0))
        except Exception:
            pass
        return 25.0

    def _evaluate_legacy_window(self, window_indices: list[int]) -> tuple[bool, str]:
        rows = [self.features[i] for i in window_indices]
        missing_count = sum(1 for r in rows if safe_int(r.get("is_observed", 0)) == 0)
        max_consec = 0
        cur_consec = 0
        for r in rows:
            if safe_int(r.get("is_observed", 0)) == 0:
                cur_consec += 1
                if cur_consec > max_consec:
                    max_consec = cur_consec
            else:
                cur_consec = 0

        if missing_count > self.max_missing:
            return False, f"exceeds_max_missing_{missing_count}"
        if max_consec > self.max_consecutive_missing:
            return False, f"exceeds_max_consecutive_missing_{max_consec}"

        if self.exclude_split_windows:
            if any(safe_int(r.get("is_split_boundary", 0)) == 1 for r in rows[1:]):
                return False, "split_boundary"

        labels = [r.get("behaviour_label", "Unlabelled") for r in rows]
        if any("Conflicting" in l or "Ambiguous" in l for l in labels):
            return False, "conflicting_annotations"

        first_lbl = labels[0]
        if first_lbl not in self.SUPERVISED_LABELS:
            return False, f"non_supervised_label_{first_lbl}"
        if not self.allow_weak_labels and any(
            r.get("annotation_status") != "verified" and safe_int(r.get("supervised_training_valid", 0)) == 0
            for r in rows if safe_int(r.get("is_observed", 0)) == 1
        ):
            return False, "unverified_weak_label"
        if any(l != first_lbl for l in labels):
            return False, "label_transition"

        return True, "valid"

    def _evaluate_sampled_window(self, sampled_frames: list[int]) -> tuple[bool, str]:
        start_f = sampled_frames[0]
        end_f = sampled_frames[-1]

        # 1. Requirement 4: Intermediate Frame Checks across ALL source frames [start_f, end_f]
        if self.exclude_split_windows:
            for f in range(start_f + 1, end_f + 1):
                row = self.feat_by_frame.get(f)
                if row and safe_int(row.get("is_split_boundary", 0)) == 1:
                    return False, "split_boundary"

        observed_in_span = [
            self.feat_by_frame[f] for f in range(start_f, end_f + 1)
            if f in self.feat_by_frame and safe_int(self.feat_by_frame[f].get("is_observed", 0)) == 1
        ]
        if not observed_in_span:
            return False, "no_observations_in_span"

        intermediate_labels = [r.get("behaviour_label", "Unlabelled") for r in observed_in_span]
        if any("Conflicting" in l or "Ambiguous" in l or "Mixed" in l for l in intermediate_labels):
            return False, "conflicting_annotations"

        primary_label = intermediate_labels[0]
        if self.exclude_non_supervised and primary_label not in self.SUPERVISED_LABELS:
            return False, f"non_supervised_label_{primary_label}"

        if self.exclude_non_supervised and not self.allow_weak_labels:
            if any(
                r.get("annotation_status") != "verified" and safe_int(r.get("supervised_training_valid", 0)) == 0
                for r in observed_in_span
            ):
                return False, "unverified_weak_label"

        if any(l != primary_label for l in intermediate_labels):
            return False, "label_transition"

        # 2. Requirement 5: Sampled Observations & Masking Policy
        missing_count = sum(
            1 for f in sampled_frames
            if not (f in self.feat_by_frame and safe_int(self.feat_by_frame[f].get("is_observed", 0)) == 1)
        )
        cur_consec = 0
        max_consec = 0
        for f in sampled_frames:
            obs = (f in self.feat_by_frame and safe_int(self.feat_by_frame[f].get("is_observed", 0)) == 1)
            if not obs:
                cur_consec += 1
                if cur_consec > max_consec:
                    max_consec = cur_consec
            else:
                cur_consec = 0

        if missing_count > self.max_missing:
            return False, f"exceeds_max_missing_{missing_count}"

        if max_consec > self.max_consecutive_missing:
            return False, f"exceeds_max_consecutive_missing_{max_consec}"

        time_gap = max_consec * (self.temporal_stride / self.source_fps)
        if self.max_consecutive_missing_seconds and time_gap > self.max_consecutive_missing_seconds:
            return False, f"exceeds_max_consecutive_missing_seconds_{time_gap:.2f}s"

        return True, "valid"

    def _record_exclusion(self, reason: str):
        if reason == "split_boundary":
            self.split_excluded_count += 1
        elif "conflict" in reason:
            self.conflict_excluded_count += 1
        elif "missing" in reason or "time_gap" in reason:
            self.missing_excluded_count += 1
        elif "transition" in reason:
            self.label_transition_excluded_count += 1
        else:
            self.non_supervised_excluded_count += 1

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.samples[idx]
        is_sup_valid = item[1]
        validity_reason = item[2]
        mode = item[3]

        if mode == "legacy":
            indices = item[0]
            sampled_frames = [int(self.features[i]["frame"]) for i in indices]
        else:
            sampled_frames = item[0]

        t_len = len(sampled_frames)
        visual_tensor = torch.zeros((t_len, 3, 160, 160), dtype=torch.float32)
        numerical_tensor = torch.zeros((t_len, len(self.feature_keys)), dtype=torch.float32)
        mask_tensor = torch.zeros((t_len,), dtype=torch.float32)

        observed_in_span = [
            self.feat_by_frame[f] for f in range(sampled_frames[0], sampled_frames[-1] + 1)
            if f in self.feat_by_frame and safe_int(self.feat_by_frame[f].get("is_observed", 0)) == 1
        ]
        primary_label = observed_in_span[0].get("behaviour_label", "Unlabelled") if observed_in_span else "Unlabelled"
        label_idx = self.SUPERVISED_LABELS.get(primary_label, -1)

        for t, fn in enumerate(sampled_frames):
            row = self.feat_by_frame.get(fn)
            is_obs = (row is not None) and (safe_int(row.get("is_observed", 0)) == 1)

            if is_obs:
                mask_tensor[t] = 1.0

                p_rel = row.get("patch_path", "")
                if p_rel:
                    p_abs = self.entity_dir / p_rel
                    if p_abs.exists():
                        bgr = cv2.imread(str(p_abs))
                        if bgr is not None:
                            if bgr.shape[:2] != (160, 160):
                                bgr = cv2.resize(bgr, (160, 160), interpolation=cv2.INTER_LINEAR)
                            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                            visual_tensor[t] = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0

                for k_idx, key in enumerate(self.feature_keys):
                    numerical_tensor[t, k_idx] = safe_float(row.get(key, 0.0), 0.0)

        meta_row = self.features[0] if self.features else {}
        return {
            "visual": visual_tensor,
            "numerical": numerical_tensor,
            "mask": mask_tensor,
            "label": torch.tensor(label_idx, dtype=torch.long),
            "archive_valid": torch.tensor(1, dtype=torch.long),
            "supervised_training_valid": torch.tensor(1 if is_sup_valid else 0, dtype=torch.long),
            "is_training_valid": torch.tensor(1 if is_sup_valid else 0, dtype=torch.long),
            "metadata": {
                "entity_id": meta_row.get("entity_id", self.entity_dir.name),
                "video_id": meta_row.get("video_id", self.entity_dir.name.split("-")[0]),
                "start_frame": sampled_frames[0],
                "end_frame": sampled_frames[-1],
                "sampled_frames": sampled_frames,
                "sequence_length": t_len,
                "target_fps": self.target_fps or self.source_fps,
                "source_fps": self.source_fps,
                "temporal_stride": self.temporal_stride,
                "observed_count": int(mask_tensor.sum().item()),
                "missing_count": int(t_len - mask_tensor.sum().item()),
                "behaviour_label": primary_label,
                "label_id": label_idx,
                "archive_valid": True,
                "supervised_training_valid": is_sup_valid,
                "validity_reason": validity_reason,
            }
        }


class CrowdMultimodalDataset(Dataset):
    """
    Multi-Entity PyTorch Dataset aggregating temporal sequences across multiple entity packages.
    Supports filtering by video IDs, entity types, behaviour classes, and supervised status.
    """
    def __init__(
        self,
        entities_root: str | Path = "entities",
        entity_ids: Optional[list[str]] = None,
        video_ids: Optional[list[str]] = None,
        entity_types: Optional[list[str]] = None,
        sequence_length: int = 8,
        stride: int = 1,
        target_fps: float = 5.0,
        source_fps: float = 25.0,
        temporal_stride: Optional[int] = None,
        max_missing: int = 2,
        max_consecutive_missing: int = 1,
        max_consecutive_missing_seconds: Optional[float] = None,
        exclude_split_windows: bool = True,
        exclude_non_supervised_windows: bool = True,
        allow_weak_labels: bool = False,
    ):
        self.entities_root = Path(entities_root).resolve()
        self.allow_weak_labels = allow_weak_labels
        self.entity_datasets: list[EntityMultimodalDataset] = []
        self.global_index: list[tuple[EntityMultimodalDataset, int]] = []

        if entity_ids:
            edirs = [self.entities_root / eid for eid in entity_ids if (self.entities_root / eid).is_dir()]
        else:
            edirs = sorted([d for d in self.entities_root.iterdir() if d.is_dir()], key=lambda d: d.name)

        if video_ids:
            v_prefixes = set()
            for v in video_ids:
                m_v = re.search(r"(\d+)", str(v))
                if m_v:
                    v_prefixes.add(f"V{int(m_v.group(1)):02d}-")
            edirs = [d for d in edirs if any(d.name.startswith(p) for p in v_prefixes)]

        for edir in edirs:
            try:
                ds = EntityMultimodalDataset(
                    entity_dir=edir,
                    sequence_length=sequence_length,
                    stride=stride,
                    target_fps=target_fps,
                    source_fps=source_fps,
                    temporal_stride=temporal_stride,
                    max_missing=max_missing,
                    max_consecutive_missing=max_consecutive_missing,
                    max_consecutive_missing_seconds=max_consecutive_missing_seconds,
                    exclude_split_windows=exclude_split_windows,
                    exclude_non_supervised_windows=exclude_non_supervised_windows,
                    allow_weak_labels=allow_weak_labels,
                )
                if len(ds) > 0:
                    if entity_types:
                        first_row = ds.features[0] if ds.features else {}
                        if first_row.get("entity_type") not in entity_types:
                            continue
                    self.entity_datasets.append(ds)
                    for s_idx in range(len(ds)):
                        self.global_index.append((ds, s_idx))
            except Exception:
                continue

    def __len__(self) -> int:
        return len(self.global_index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ent_ds, s_idx = self.global_index[idx]
        return ent_ds[s_idx]


def main():
    parser = argparse.ArgumentParser(description="Export synchronized per-entity dataset packages.")
    parser.add_argument("--video-dir", default="outputs/Frame/1", help="Video output directory")
    parser.add_argument("--frames-dir", default="datasets/Frame/Frame/1", help="Source frames directory")
    parser.add_argument("--video-id", default=None, help="Video ID (e.g. V01). Inferred from --video-dir if omitted.")
    parser.add_argument("--output-dir", default="entities", help="Destination entities directory")
    parser.add_argument("--entity-id", default=None, help="Specific entity ID to export (e.g. V01-C034)")
    parser.add_argument("--all-annotated", action="store_true", help="Export all annotated entities in the video")
    parser.add_argument("--force-refresh", action="store_true", help="Force re-export even if provenance matches")
    args = parser.parse_args()

    exporter = EntityDatasetExporter(
        video_dir=args.video_dir,
        frames_dir=args.frames_dir,
        video_id=args.video_id,
        output_dir=args.output_dir,
    )

    if args.all_annotated:
        print(f"[CLI] Exporting all annotated entities to {args.output_dir}...")
        results = exporter.export_all(force_refresh=args.force_refresh)
        print(f"[CLI] Export completed for {len(results)} entities.")
    elif args.entity_id:
        print(f"[CLI] Exporting single entity: {args.entity_id}...")
        res = exporter.export_entity(args.entity_id, force_refresh=args.force_refresh)
        print(f"[CLI] Export result: {res}")
    else:
        print("[CLI] No export target specified. Use --entity-id <ID> or --all-annotated.")


if __name__ == "__main__":
    main()
