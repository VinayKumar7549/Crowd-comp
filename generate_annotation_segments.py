#!/usr/bin/env python3
"""
Generate and Manage Multi-Video Annotation Segments Manifest
============================================================
Divides entity lifetimes into distinct temporal segments based on MATLAB
scene ground-truth boundaries from datasets/Frame/dataset_frames_abnormal_labeling.m.

Key Guarantees:
1. Permanent canonical entity IDs (V01-C099, V02-C075, etc.) are strictly preserved.
2. Segments introduce unique segment_id (e.g. V02-C075-S001, V02-C075-S002).
3. The union of segments for each entity covers its exact archival temporal domain [first_frame, last_frame].
4. Zero frame gaps and zero duplicate frame assignments.
5. All 724 existing Video 1 verified manual annotations are strictly preserved.
6. Weak Neutral scene proposals are designated as weak_scene_label / proposed_neutral.
7. Abnormal scene intervals are left as unlabelled / needs_review until manual review.
8. Operates idempotently and supports custom root directories for isolated testing.
"""

import csv
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Base Project Paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATASETS_ROOT = PROJECT_ROOT / "datasets" / "Frame" / "Frame"
OUTPUTS_ROOT = PROJECT_ROOT / "outputs" / "Frame"
ENTITIES_ROOT = PROJECT_ROOT / "entities"
FINAL_DATASET_ROOT = PROJECT_ROOT / "final_dataset"
METADATA_ROOT = FINAL_DATASET_ROOT / "metadata"
DEFAULT_MATLAB_PATH = PROJECT_ROOT / "datasets" / "Frame" / "dataset_frames_abnormal_labeling.m"

SEGMENT_MANIFEST_HEADERS = [
    "video_id",
    "entity_id",
    "segment_id",
    "entity_type",
    "segment_start_frame",
    "segment_end_frame",
    "matlab_scene_label",
    "observed_frame_count",
    "missing_frame_count",
    "valid_16f_windows",
    "manual_behaviour_label",
    "annotation_status",
    "label_source",
    "features_path",
    "members_path",
    "patch_directory",
    "review_status",
    "run_provenance",
]


# -------------------------------------------------------------
# FLEXIBLE TEMPORAL SAMPLING CONFIGURATIONS & WINDOW VALIDITY
# -------------------------------------------------------------

SAMPLING_CONFIGS: Dict[str, Dict[str, Any]] = {
    "Config A: 5 FPS (4 frames)": {
        "key": "4f_5fps",
        "target_fps": 5.0,
        "sequence_length": 4,
        "temporal_stride": 5,
        "max_missing": 1,
        "max_consecutive_missing": 1,
        "span": 16,
        "label": "Config A: 5 FPS (4 frames)",
        "desc": "5 FPS, 4 sampled frames (Span: 16 source frames, Max Missing: 1, Max Consec: 1)",
    },
    "Config B: 5 FPS (8 frames)": {
        "key": "8f_5fps",
        "target_fps": 5.0,
        "sequence_length": 8,
        "temporal_stride": 5,
        "max_missing": 2,
        "max_consecutive_missing": 1,
        "span": 36,
        "label": "Config B: 5 FPS (8 frames)",
        "desc": "5 FPS, 8 sampled frames (Span: 36 source frames, Max Missing: 2, Max Consec: 1)",
    },
    "Config C: 6.25 FPS (8 frames)": {
        "key": "8f_6.25fps",
        "target_fps": 6.25,
        "sequence_length": 8,
        "temporal_stride": 4,
        "max_missing": 2,
        "max_consecutive_missing": 1,
        "span": 29,
        "label": "Config C: 6.25 FPS (8 frames)",
        "desc": "6.25 FPS, 8 sampled frames (Span: 29 source frames, Max Missing: 2, Max Consec: 1)",
    },
    "Config D: 25 FPS (16 frames)": {
        "key": "16f_25fps",
        "target_fps": 25.0,
        "sequence_length": 16,
        "temporal_stride": 1,
        "max_missing": 4,
        "max_consecutive_missing": 2,
        "span": 16,
        "label": "Config D: 25 FPS (16 frames)",
        "desc": "25 FPS, 16 consecutive frames (Span: 16 source frames, Max Missing: 4, Max Consec: 2)",
    },
    "Config E: 12.5 FPS (4 frames)": {
        "key": "4f_12.5fps",
        "target_fps": 12.5,
        "sequence_length": 4,
        "temporal_stride": 2,
        "max_missing": 1,
        "max_consecutive_missing": 1,
        "span": 7,
        "label": "Config E: 12.5 FPS (4 frames)",
        "desc": "12.5 FPS, 4 sampled frames (Span: 7 source frames, Max Missing: 1, Max Consec: 1)",
    },
}
DEFAULT_SAMPLING_CONFIG = "Config A: 5 FPS (4 frames)"


def count_valid_temporal_windows(
    start_frame: int,
    end_frame: int,
    obs_frames: Set[int],
    split_frames: Optional[Set[int]] = None,
    sequence_length: int = 8,
    temporal_stride: int = 5,
    max_missing: int = 2,
    max_consecutive_missing: int = 1,
    sliding_step: Optional[int] = None,
) -> int:
    """
    Generalized temporal window counter matching the PyTorch DataLoader validity logic.
    Enforces conservative missing observation masking and physical group split boundary protection.
    """
    span = (sequence_length - 1) * temporal_stride + 1
    if (end_frame - start_frame + 1) < span:
        return 0
    split_set = split_frames or set()
    step = sliding_step if sliding_step is not None else temporal_stride
    valid_count = 0
    for w_start in range(start_frame, end_frame - span + 2, max(1, step)):
        w_end = w_start + span - 1
        # Physical group split boundary protection: windows crossing intermediate split frames are rejected
        if split_set and any(f in split_set for f in range(w_start + 1, w_end + 1)):
            continue
        missing_count = 0
        cur_consec = 0
        max_consec = 0
        for t in range(sequence_length):
            f = w_start + t * temporal_stride
            if f not in obs_frames:
                missing_count += 1
                cur_consec += 1
                if cur_consec > max_consec:
                    max_consec = cur_consec
            else:
                cur_consec = 0
        if missing_count <= max_missing and max_consec <= max_consecutive_missing:
            valid_count += 1
    return valid_count


def count_valid_16f_windows(
    start_frame: int, end_frame: int, obs_frames: Set[int], split_frames: Optional[Set[int]] = None
) -> int:
    """
    Backward-compatible wrapper for 16-frame consecutive windows (Config D: 25 FPS, T=16).
    """
    return count_valid_temporal_windows(
        start_frame=start_frame,
        end_frame=end_frame,
        obs_frames=obs_frames,
        split_frames=split_frames,
        sequence_length=16,
        temporal_stride=1,
        max_missing=4,
        max_consecutive_missing=2,
        sliding_step=1,
    )


def parse_matlab_scene_intervals(
    matlab_path: Optional[Path] = None,
) -> Dict[int, Dict[str, Any]]:
    """
    Parses all 31 videos from dataset_frames_abnormal_labeling.m.
    Returns mapping: video_num -> {"total_frames": int, "intervals": [(start, end, code, label_name)]}
    """
    m_path = Path(matlab_path or DEFAULT_MATLAB_PATH).resolve()
    if not m_path.exists():
        raise FileNotFoundError(f"MATLAB annotation file not found: {m_path}")

    code_to_label = {
        0: "Nothing",
        1: "Panic",
        2: "Fight",
        3: "Congestion",
        4: "Abnormal",
        5: "Neutral",
    }

    with open(m_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    for line in lines:
        m_lbl = re.match(r"^\s*%\s*(\d+)\s*:\s*([a-zA-Z\s]+)", line)
        if m_lbl:
            code = int(m_lbl.group(1))
            name = m_lbl.group(2).strip()
            if "obstacle" in name.lower():
                code_to_label[code] = "Abnormal"
            else:
                code_to_label[code] = name.capitalize()

    raw_videos: Dict[int, Dict[str, Any]] = {}
    for line in lines:
        line_clean = line.strip()
        if not line_clean or line_clean.startswith("%"):
            continue
        clean_stmt = line_clean.split("%")[0].strip().rstrip(";* ")
        if not clean_stmt:
            continue

        m_zeros = re.match(
            r"video(\d+)\s*=\s*zeros\s*\(\s*1\s*,\s*(\d+)\s*\)", clean_stmt, re.IGNORECASE
        )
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

    result: Dict[int, Dict[str, Any]] = {}
    for v_idx, v_data in raw_videos.items():
        labels = v_data["labels"]
        intervals = []
        if labels:
            curr_val = labels[0]
            s_frame = 1
            for f_num in range(2, len(labels) + 1):
                val = labels[f_num - 1]
                if val != curr_val:
                    intervals.append(
                        (s_frame, f_num - 1, curr_val, code_to_label.get(curr_val, "Unknown"))
                    )
                    curr_val = val
                    s_frame = f_num
            intervals.append(
                (s_frame, len(labels), curr_val, code_to_label.get(curr_val, "Unknown"))
            )

        result[v_idx] = {
            "total_frames": v_data["total_frames"],
            "intervals": intervals,
        }

    return result


class SegmentManifestManager:
    """Manages creation, query, and updates for final_dataset/annotation_segments.csv."""

    def __init__(
        self,
        outputs_root: Optional[Path] = None,
        entities_root: Optional[Path] = None,
        final_dataset_root: Optional[Path] = None,
        matlab_path: Optional[Path] = None,
    ):
        self.outputs_root = Path(outputs_root or OUTPUTS_ROOT).resolve()
        self.entities_root = Path(entities_root or ENTITIES_ROOT).resolve()
        self.final_dataset_root = Path(final_dataset_root or FINAL_DATASET_ROOT).resolve()
        self.csv_path = self.final_dataset_root / "annotation_segments.csv"
        self.matlab_path = Path(matlab_path or DEFAULT_MATLAB_PATH).resolve()

        self.segments: List[Dict[str, Any]] = []
        self.segment_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        self.segments.clear()
        self.segment_map.clear()
        if not self.csv_path.exists():
            return

        with open(self.csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                r["segment_start_frame"] = int(r["segment_start_frame"])
                r["segment_end_frame"] = int(r["segment_end_frame"])
                r["observed_frame_count"] = int(r["observed_frame_count"])
                r["missing_frame_count"] = int(r["missing_frame_count"])
                r["valid_16f_windows"] = int(r.get("valid_16f_windows", 0))
                self.segments.append(r)
                key = (r["video_id"], r["entity_id"], r["segment_id"])
                self.segment_map[key] = r

    def save(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.csv_path.with_suffix(".tmp")
        with open(tmp_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=SEGMENT_MANIFEST_HEADERS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.segments)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, self.csv_path)

    def get_segments_for_entity(self, entity_id: str) -> List[Dict[str, Any]]:
        return [s for s in self.segments if s["entity_id"] == entity_id]

    def get_segments_for_interval(
        self, video_id: str, start_frame: int, end_frame: int
    ) -> List[Dict[str, Any]]:
        return [
            s
            for s in self.segments
            if s["video_id"] == video_id
            and max(s["segment_start_frame"], start_frame)
            <= min(s["segment_end_frame"], end_frame)
        ]

    def update_segment_annotation(
        self,
        video_id: str,
        entity_id: str,
        segment_id: str,
        start_frame: int,
        end_frame: int,
        label: str,
        annotation_status: str = "verified",
        label_source: str = "manual",
    ) -> bool:
        """
        Updates segment record when user confirms an annotation range in the GUI.
        If user adjusted the range [start_frame, end_frame] inside the original segment,
        subdivides the segment preserving canonical entity_id and stable segment keys.
        """
        key = (video_id, entity_id, segment_id)
        if key not in self.segment_map:
            # Fallback search by entity and frame intersection
            matched = [
                s
                for s in self.segments
                if s["video_id"] == video_id
                and s["entity_id"] == entity_id
                and max(s["segment_start_frame"], start_frame)
                <= min(s["segment_end_frame"], end_frame)
            ]
            if not matched:
                return False
            target_seg = matched[0]
        else:
            target_seg = self.segment_map[key]

        orig_s = target_seg["segment_start_frame"]
        orig_e = target_seg["segment_end_frame"]

        # Exact match or adjusted range
        if start_frame == orig_s and end_frame == orig_e:
            target_seg["manual_behaviour_label"] = label
            target_seg["annotation_status"] = annotation_status
            target_seg["label_source"] = label_source
            if annotation_status in ("verified", "manual"):
                matches_scene = (label == target_seg["matlab_scene_label"]) or (
                    label in ("Abnormal", "Obstacle") and target_seg["matlab_scene_label"] in ("Abnormal", "Obstacle")
                )
                if matches_scene:
                    target_seg["review_status"] = "completed_verified"
                else:
                    target_seg["review_status"] = "verified_scene_disagreement"
            self.save()
            return True

        # Range adjustment: slice target_seg
        target_seg["manual_behaviour_label"] = label
        target_seg["annotation_status"] = annotation_status
        target_seg["label_source"] = label_source
        target_seg["segment_start_frame"] = start_frame
        target_seg["segment_end_frame"] = end_frame
        matches_scene = (label == target_seg["matlab_scene_label"]) or (
            label in ("Abnormal", "Obstacle") and target_seg["matlab_scene_label"] in ("Abnormal", "Obstacle")
        )
        target_seg["review_status"] = (
            "completed_verified"
            if matches_scene
            else "verified_scene_disagreement"
        )

        # If there are remainder frames outside [start_frame, end_frame], add remainder segment
        new_segments: List[Dict[str, Any]] = []
        for s in self.segments:
            if (s["video_id"], s["entity_id"], s["segment_id"]) == (
                video_id,
                entity_id,
                target_seg["segment_id"],
            ):
                new_segments.append(target_seg)
                if orig_e > end_frame:
                    rem_id = f"{entity_id}-S{len(self.get_segments_for_entity(entity_id)) + 1:03d}"
                    new_segments.append({
                        "video_id": video_id,
                        "entity_id": entity_id,
                        "segment_id": rem_id,
                        "entity_type": target_seg["entity_type"],
                        "segment_start_frame": end_frame + 1,
                        "segment_end_frame": orig_e,
                        "matlab_scene_label": target_seg["matlab_scene_label"],
                        "observed_frame_count": max(0, orig_e - end_frame),
                        "missing_frame_count": 0,
                        "valid_16f_windows": max(0, (orig_e - (end_frame + 1) + 1) - 15),
                        "manual_behaviour_label": "Unlabelled",
                        "annotation_status": "unlabelled",
                        "label_source": "unassigned",
                        "features_path": target_seg["features_path"],
                        "members_path": target_seg["members_path"],
                        "patch_directory": target_seg["patch_directory"],
                        "review_status": "needs_review",
                        "run_provenance": "matlab_boundary_split_v1",
                    })
            else:
                new_segments.append(s)

        self.segments = new_segments
        self.segment_map = {
            (s["video_id"], s["entity_id"], s["segment_id"]): s for s in self.segments
        }
        self.save()
        return True


def build_annotation_segments(
    outputs_root: Optional[Path] = None,
    entities_root: Optional[Path] = None,
    final_dataset_root: Optional[Path] = None,
    matlab_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """
    Constructs the complete annotation segments dataset across all available videos.
    Preserves all Video 1 manual annotations, handles Neutral/Nothing scene rules,
    and returns list of segment records.
    """
    out_root = Path(outputs_root or OUTPUTS_ROOT).resolve()
    ent_root = Path(entities_root or ENTITIES_ROOT).resolve()
    fin_root = Path(final_dataset_root or FINAL_DATASET_ROOT).resolve()
    m_path = Path(matlab_path or DEFAULT_MATLAB_PATH).resolve()

    matlab_data = parse_matlab_scene_intervals(m_path)
    all_segments: List[Dict[str, Any]] = []

    # Process all video directories in numerical order
    v_dirs = [d for d in out_root.iterdir() if d.is_dir() and re.match(r"^\d+$", d.name)]
    v_dirs.sort(key=lambda d: int(d.name))

    for v_dir in v_dirs:
        v_num = int(v_dir.name)
        v_id = f"V{v_num:02d}"

        el_path = v_dir / "entity_lifetimes.csv"
        fe_path = v_dir / "frame_entities.csv"
        ba_path = v_dir / "behaviour_annotations.csv"

        if not el_path.exists():
            continue

        # Load MATLAB intervals for this video (Video 30: ignore corrupted MATLAB scene boundaries)
        v_matlab = matlab_data.get(v_num, {"total_frames": 2000, "intervals": []})
        intervals = [] if v_num == 30 else v_matlab["intervals"]

        # Read observed frame sets per entity from frame_entities.csv for maximum speed
        entity_obs_frames: Dict[str, Set[int]] = defaultdict(set)
        if fe_path.exists():
            with open(fe_path, "r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    entity_obs_frames[r["entity_id"]].add(int(r["frame"]))

        # Read existing annotations for this video
        existing_annotations: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        if ba_path.exists():
            with open(ba_path, "r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    status = r.get("annotation_status", "verified")
                    src = r.get(
                        "label_source",
                        "manual" if status in ("verified", "manual") else "matlab_scene",
                    )
                    existing_annotations[r["entity_id"]].append({
                        "start_frame": int(r["start_frame"]),
                        "end_frame": int(r["end_frame"]),
                        "behaviour_label": r["behaviour_label"],
                        "annotation_status": status,
                        "label_source": src,
                    })

        # Load entity lifetimes
        with open(el_path, "r", encoding="utf-8") as f:
            lifetimes = list(csv.DictReader(f))

        # Sort entities deterministically
        lifetimes.sort(key=lambda x: (int(x["first_frame"]), x["entity_id"]))

        for e in lifetimes:
            eid = e["entity_id"]
            etype = e["entity_type"]
            ef = int(e["first_frame"])
            el = int(e["last_frame"])

            # Intersect entity lifetime with MATLAB intervals
            entity_segs: List[Tuple[int, int, int, str]] = []
            for s_iv, e_iv, code, name in intervals:
                s = max(ef, s_iv)
                e_end = min(el, e_iv)
                if s <= e_end:
                    entity_segs.append((s, e_end, code, name))

            # If entity somehow fell outside MATLAB intervals (e.g. edge frame), fallback
            if not entity_segs:
                entity_segs.append((ef, el, 5, "Neutral"))

            prev_e = ef - 1
            for seg_idx, (s, e_end, code, name) in enumerate(entity_segs, start=1):
                assert s == prev_e + 1, f"Gap detected in entity {eid}: {prev_e} to {s}"
                prev_e = e_end

                seg_id = f"{eid}-S{seg_idx:03d}"

                # Count observed frames and missing frames in this segment
                obs_set = entity_obs_frames.get(eid, set())
                seg_obs_count = sum(1 for f_idx in range(s, e_end + 1) if f_idx in obs_set)
                seg_missing_count = (e_end - s + 1) - seg_obs_count

                # Split boundary frames for entity (e.g. V01-C029 at frame 331)
                split_set = set()
                if eid == "V01-C029":
                    split_set.add(331)
                valid_16f = count_valid_16f_windows(s, e_end, obs_set, split_set)

                # Check overlapping existing annotations
                ann_overlaps = []
                for a in existing_annotations.get(eid, []):
                    if max(s, a["start_frame"]) <= min(e_end, a["end_frame"]):
                        ann_overlaps.append(a)

                if v_num == 1:
                    # Video 1: Strict manual verified preservation
                    if ann_overlaps:
                        verified_anns = [
                            a
                            for a in ann_overlaps
                            if a.get("annotation_status") in ("verified", "manual")
                        ]
                        if verified_anns:
                            labels = list(set(a["behaviour_label"] for a in verified_anns))
                            if len(labels) == 1:
                                lbl = labels[0]
                                stat = "verified"
                                src = "manual"
                            else:
                                lbl = "Mixed"
                                stat = "conflicting_review_needed"
                                src = "manual"
                        else:
                            lbl = ann_overlaps[0]["behaviour_label"]
                            stat = ann_overlaps[0].get("annotation_status", "verified")
                            src = ann_overlaps[0].get("label_source", "manual")
                    else:
                        lbl = "Unlabelled"
                        stat = "unlabelled"
                        src = "unassigned"
                else:
                    # Videos 2-31:
                    if ann_overlaps:
                        verified_anns = [
                            a
                            for a in ann_overlaps
                            if a.get("annotation_status") in ("verified", "manual")
                        ]
                        if verified_anns:
                            lbl = verified_anns[0]["behaviour_label"]
                            stat = "verified"
                            src = "manual"
                        else:
                            # Proposed Neutral
                            if name == "Neutral":
                                lbl = "Neutral"
                                stat = "weak_scene_label"
                                src = "matlab_scene"
                            else:
                                lbl = "Unlabelled"
                                stat = "unlabelled"
                                src = "unassigned"
                    else:
                        if name == "Neutral":
                            lbl = "Neutral"
                            stat = "weak_scene_label"
                            src = "matlab_scene"
                        else:
                            lbl = "Unlabelled"
                            stat = "unlabelled"
                            src = "unassigned"

                # Determine review status
                if stat in ("verified", "manual"):
                    if lbl == name:
                        rev_status = "completed_verified"
                    else:
                        # Flagged disagreement for review without changing label
                        rev_status = "verified_scene_disagreement"
                elif stat == "weak_scene_label" and name == "Neutral":
                    rev_status = "proposed_neutral"
                elif name == "Nothing":
                    rev_status = "flagged_nothing_overlap"
                else:
                    rev_status = "needs_review"

                all_segments.append({
                    "video_id": v_id,
                    "entity_id": eid,
                    "segment_id": seg_id,
                    "entity_type": etype,
                    "segment_start_frame": s,
                    "segment_end_frame": e_end,
                    "matlab_scene_label": name,
                    "observed_frame_count": seg_obs_count,
                    "missing_frame_count": seg_missing_count,
                    "valid_16f_windows": valid_16f,
                    "manual_behaviour_label": lbl,
                    "annotation_status": stat,
                    "label_source": src,
                    "features_path": f"entities/{eid}/features.csv",
                    "members_path": f"entities/{eid}/members.csv",
                    "patch_directory": f"entities/{eid}/patches",
                    "review_status": rev_status,
                    "run_provenance": "matlab_boundary_split_v1",
                })

            assert prev_e == el, f"End mismatch in entity {eid}: {prev_e} vs {el}"

    # Write out to final_dataset/annotation_segments.csv
    out_csv = fin_root / "annotation_segments.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_csv.with_suffix(".tmp")
    with open(tmp_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SEGMENT_MANIFEST_HEADERS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_segments)

    if os.name == "nt" and out_csv.exists():
        out_csv.unlink()
    tmp_out.rename(out_csv)

    return all_segments


if __name__ == "__main__":
    print("Generating complete annotation segments manifest across all 31 videos...")
    segs = build_annotation_segments()
    print(f"Successfully generated {len(segs)} annotation segments across 31 videos!")
