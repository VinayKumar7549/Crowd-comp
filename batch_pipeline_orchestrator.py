#!/usr/bin/env python3
"""
batch_pipeline_orchestrator.py

Unified 31-Video Dataset Preparation & Orchestration Pipeline
Executes protected, clean rebuild and per-entity archival export across all 31 videos.

Phases handled:
1. Video inventory & checkpoint tracking (resumable, non-destructive).
2. Pipeline execution (YOLOv8 + ByteTrack + DBSCAN + Hungarian temporal tracking + feature extraction).
   - Reuses existing frozen runs (Videos 1..3, 5..11, 13) without re-running.
   - Executes missing videos sequentially on GTX 1650 with VRAM cache clearing.
3. Consistent entity indexing (build_annotation_dataset.py logic):
   - Computes frame_entities.csv and entity_lifetimes.csv with strict person conservation.
4. Annotation provenance setup:
   - Video 1: 100% protected, preserves 724 verified manual annotations.
   - Other videos: provisional Unlabelled annotations recorded, advisory scene hints indexed.
5. Complete per-entity archival export (export_annotated_entities.py):
   - features.csv (48-column full preservation), members.csv, annotations.csv, run_provenance.json, patches/ (160x160).
6. Source-to-export reconciliation audit:
   - Compares person detections, entity-frame observations, patch existence, and primary key uniqueness.
   - Stores validation reports under final_dataset/validation_reports/.
7. Unified dataset manifests:
   - final_dataset/pipeline_run_manifest.json
   - final_dataset/archive_manifest.csv
   - final_dataset/annotation_review_queue.csv
   - final_dataset/training_manifest.csv
   - final_dataset/validation_reports/master_31_video_audit.json
   - project_archive/cleanup_candidates_manifest.csv
"""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import cv2
import numpy as np
import torch

# Import project pipeline modules
import run_pipeline as rp
from build_annotation_dataset import extract_frame_entities, compute_entity_lifetimes, validate_integrity, save_annotation_dataset
from export_annotated_entities import EntityDatasetExporter, compute_sha256, safe_float, safe_int


WORKSPACE_ROOT = Path(".").resolve()
DATASETS_ROOT = WORKSPACE_ROOT / "datasets" / "Frame" / "Frame"
OUTPUTS_ROOT = WORKSPACE_ROOT / "outputs" / "Frame"
ENTITIES_ROOT = WORKSPACE_ROOT / "entities"
FINAL_DATASET_ROOT = WORKSPACE_ROOT / "final_dataset"
REPORTS_ROOT = FINAL_DATASET_ROOT / "validation_reports"
METADATA_ROOT = FINAL_DATASET_ROOT / "metadata"
CHECKPOINT_PATH = METADATA_ROOT / "batch_checkpoint.json"
SCENE_HINTS_PATH = WORKSPACE_ROOT / "datasets" / "Frame" / "dataset_frames_abnormal_labeling.m"


def check_disk_space(min_free_gb: float = 8.0) -> float:
    """Check available drive space and return free GB. Aborts if below threshold."""
    total, used, free = shutil.disk_usage(WORKSPACE_ROOT)
    free_gb = free / (1024 ** 3)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"INSUFFICIENT DISK SPACE: Only {free_gb:.2f} GB free on drive. "
            f"Required safe margin is {min_free_gb:.2f} GB. Stopping to prevent disk exhaustion."
        )
    return free_gb


def parse_scene_hints() -> dict[int, list[dict]]:
    """Parse advisory scene hints from MATLAB ground truth file."""
    if not SCENE_HINTS_PATH.exists():
        return {}
    text = SCENE_HINTS_PATH.read_text(encoding="utf-8")
    hints_by_video = defaultdict(list)
    
    # Label mapping in MATLAB file: 0: Nothing, 1: Panic, 2: Fight, 3: Congestion, 4: Obstacle, 5: Neutral
    matlab_lbl = {0: "Nothing", 1: "Panic", 2: "Fight", 3: "Congestion", 4: "Obstacle", 5: "Neutral"}
    
    for line in text.splitlines():
        line = line.strip()
        # Pattern e.g.: video01(1,830:1515)=4;
        import re
        m = re.match(r"video(\d+)\s*\(\s*1\s*,\s*(\d+)\s*:\s*(\d+|end)\s*\)\s*=\s*(\d+)", line)
        if m:
            v_num = int(m.group(1))
            s_frame = int(m.group(2))
            e_frame_str = m.group(3)
            lbl_id = int(m.group(4))
            lbl_name = matlab_lbl.get(lbl_id, "Unknown")
            hints_by_video[v_num].append({
                "start_frame": s_frame,
                "end_frame": -1 if e_frame_str == "end" else int(e_frame_str),
                "advisory_scene_label": lbl_name,
                "provenance": "dataset_frames_abnormal_labeling.m",
            })
    return dict(hints_by_video)


class MasterBatchOrchestrator:
    def __init__(
        self,
        target_videos: list[int] | None = None,
        force_reexport_entities: bool = False,
        yolo_model: str = "yolov8n.pt",
        conf: float = 0.15,
        imgsz: int = 640,
        device: str = "auto",
    ):
        self.target_videos = target_videos or list(range(1, 32))
        self.force_reexport_entities = force_reexport_entities
        self.yolo_model_path = yolo_model
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.preloaded_yolo = None

        REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
        METADATA_ROOT.mkdir(parents=True, exist_ok=True)
        ENTITIES_ROOT.mkdir(parents=True, exist_ok=True)

        self.scene_hints = parse_scene_hints()
        # Save scene hints metadata
        with open(METADATA_ROOT / "scene_hints.json", "w", encoding="utf-8") as f:
            json.dump(self.scene_hints, f, indent=2)

        self.checkpoint = self._load_checkpoint()

    def _load_checkpoint(self) -> dict:
        if CHECKPOINT_PATH.exists():
            try:
                with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "last_updated_utc": datetime.now(timezone.utc).isoformat(),
            "completed_videos": {},
        }

    def _save_checkpoint(self):
        self.checkpoint["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
        temp_cp = CHECKPOINT_PATH.with_suffix(".tmp")
        with open(temp_cp, "w", encoding="utf-8") as f:
            json.dump(self.checkpoint, f, indent=2)
        temp_cp.replace(CHECKPOINT_PATH)

    def _get_preloaded_model(self):
        if self.preloaded_yolo is None:
            print(f"[Orchestrator] Pre-loading YOLO model [{self.yolo_model_path}] for batch execution...")
            from ultralytics import YOLO
            self.preloaded_yolo = YOLO(self.yolo_model_path)
        return self.preloaded_yolo

    def run_stage_pipeline(self, v_num: int) -> dict:
        """Stage 1: Ensure raw pipeline CSV outputs exist."""
        vid_id = f"V{v_num:02d}"
        v_out_dir = OUTPUTS_ROOT / str(v_num)
        pt_path = v_out_dir / "person_tracking.csv"
        pers_path = v_out_dir / "persistent_clusters.csv"
        meta_path = v_out_dir / "video_metadata.json"

        # Check if complete valid outputs already exist
        if pt_path.exists() and pers_path.exists() and meta_path.exists():
            print(f"[{vid_id}] Pipeline Stage: Existing complete run outputs found in {v_out_dir}. REUSING.")
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            return {"status": "reused_frozen_run", "metadata": meta}

        # Otherwise, run pipeline
        frames_dir = DATASETS_ROOT / str(v_num)
        if not frames_dir.exists():
            raise FileNotFoundError(f"Missing frame directory for Video {v_num}: {frames_dir}")

        jpgs = list(frames_dir.glob("*.jpg"))
        if not jpgs:
            raise ValueError(f"No JPG frames found in {frames_dir}")

        v_out_dir.mkdir(parents=True, exist_ok=True)
        out_video = v_out_dir / "result.mp4"

        print(f"[{vid_id}] Pipeline Stage: Executing run_pipeline on {len(jpgs)} frames -> {v_out_dir}...")
        t0 = time.time()
        model = self._get_preloaded_model()

        res = rp.run_pipeline(
            input_path=str(frames_dir),
            output_path=str(out_video),
            model_path=self.yolo_model_path,
            device_arg=self.device,
            conf=self.conf,
            imgsz=self.imgsz,
            fps_arg=25.0,
            save_features=True,
            preloaded_model=model,
        )
        elapsed = time.time() - t0
        print(f"[{vid_id}] Pipeline Stage: Completed in {elapsed:.1f}s ({len(jpgs)/max(1.0, elapsed):.1f} FPS).")

        # Clear PyTorch GPU memory cache between videos
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return {"status": "freshly_executed", "metadata": meta}

    def run_stage_indexing(self, v_num: int) -> dict:
        """Stage 2: Ensure frame_entities.csv and entity_lifetimes.csv exist."""
        vid_id = f"V{v_num:02d}"
        v_out_dir = OUTPUTS_ROOT / str(v_num)
        fe_path = v_out_dir / "frame_entities.csv"
        el_path = v_out_dir / "entity_lifetimes.csv"

        if fe_path.exists() and el_path.exists():
            with open(fe_path, "r", encoding="utf-8") as f:
                fe_count = sum(1 for _ in f) - 1
            with open(el_path, "r", encoding="utf-8") as f:
                el_count = sum(1 for _ in f) - 1
            print(f"[{vid_id}] Indexing Stage: Found existing frame_entities ({fe_count} rows), lifetimes ({el_count} entities). REUSING.")
            return {"status": "reused", "frame_entities_count": fe_count, "entity_count": el_count}

        print(f"[{vid_id}] Indexing Stage: Deriving frame_entities and lifetimes from pipeline CSVs...")
        canonical_data = rp.load_canonical_data(v_out_dir) if hasattr(rp, "load_canonical_data") else None
        if canonical_data is None:
            # Use build_annotation_dataset loader
            from build_annotation_dataset import load_canonical_data
            canonical_data = load_canonical_data(v_out_dir)

        frame_entities = extract_frame_entities(v_out_dir, vid_id, canonical_data)
        entity_lifetimes = compute_entity_lifetimes(frame_entities, vid_id)
        metrics = validate_integrity(canonical_data, frame_entities, entity_lifetimes)
        fe_path, el_path = save_annotation_dataset(frame_entities, entity_lifetimes, v_out_dir)

        print(f"[{vid_id}] Indexing Stage: Validated {metrics['total_frame_entity_rows']} observations, {metrics['total_entity_lifetime_rows']} entities.")
        return {"status": "generated", "frame_entities_count": metrics["total_frame_entity_rows"], "entity_count": metrics["total_entity_lifetime_rows"]}

    def run_stage_annotations(self, v_num: int) -> dict:
        """Stage 3: Ensure behaviour_annotations.csv exists with clear provenance."""
        vid_id = f"V{v_num:02d}"
        v_out_dir = OUTPUTS_ROOT / str(v_num)
        ann_path = v_out_dir / "behaviour_annotations.csv"
        el_path = v_out_dir / "entity_lifetimes.csv"

        if ann_path.exists():
            with open(ann_path, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            verified_count = sum(1 for r in rows if r.get("annotation_status") in ("verified", "manual"))
            unlabelled_count = sum(1 for r in rows if r.get("annotation_status") == "unlabelled")
            print(f"[{vid_id}] Annotations Stage: Preserving existing {ann_path.name} ({len(rows)} records, {verified_count} verified, {unlabelled_count} unlabelled).")
            return {
                "status": "preserved_existing",
                "total_annotations": len(rows),
                "verified_count": verified_count,
                "unlabelled_count": unlabelled_count,
                "path": str(ann_path)
            }

        # Otherwise, create provisional unlabelled annotations for every entity
        print(f"[{vid_id}] Annotations Stage: Generating provisional unlabelled behaviour annotations...")
        with open(el_path, "r", encoding="utf-8") as f:
            el_rows = list(csv.DictReader(f))

        ann_rows = []
        for r in el_rows:
            ann_rows.append({
                "video_id": vid_id,
                "entity_id": r["entity_id"],
                "entity_type": r["entity_type"],
                "start_frame": r["first_frame"],
                "end_frame": r["last_frame"],
                "behaviour_label": "Unlabelled",
                "annotation_status": "unlabelled",
            })

        fieldnames = ["video_id", "entity_id", "entity_type", "start_frame", "end_frame", "behaviour_label", "annotation_status"]
        with open(ann_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(ann_rows)

        print(f"[{vid_id}] Annotations Stage: Created {ann_path.name} with {len(ann_rows)} provisional unlabelled entity records.")
        return {
            "status": "provisional_unlabelled_created",
            "total_annotations": len(ann_rows),
            "verified_count": 0,
            "unlabelled_count": len(ann_rows),
            "path": str(ann_path)
        }

    def run_stage_export(self, v_num: int) -> dict:
        """Stage 4: Export per-entity archival packages into entities/<entity_id>/."""
        vid_id = f"V{v_num:02d}"
        v_out_dir = OUTPUTS_ROOT / str(v_num)
        frames_dir = DATASETS_ROOT / str(v_num)

        exporter = EntityDatasetExporter(
            video_dir=v_out_dir,
            frames_dir=frames_dir,
            video_id=vid_id,
            output_dir=ENTITIES_ROOT,
        )

        print(f"[{vid_id}] Export Stage: Exporting {len(exporter.annotations_by_entity)} entities to {ENTITIES_ROOT}...")
        results = exporter.export_all(force_refresh=self.force_reexport_entities)

        reused_count = sum(1 for r in results if r.get("status") == "up_to_date")
        exported_count = sum(1 for r in results if r.get("status") == "exported")
        total_obs = sum(r.get("observed_frames", 0) for r in results if r.get("status") == "exported")
        total_miss = sum(r.get("missing_frames", 0) for r in results if r.get("status") == "exported")

        print(f"[{vid_id}] Export Stage: Finished ({reused_count} up-to-date, {exported_count} exported, {total_obs} observed frames, {total_miss} missing frames).")
        return {
            "total_entities": len(results),
            "reused_count": reused_count,
            "exported_count": exported_count,
            "observed_frames": total_obs,
            "missing_frames": total_miss,
        }

    def run_stage_audit(self, v_num: int) -> dict:
        """Stage 5: Perform rigorous source-to-export reconciliation audit."""
        vid_id = f"V{v_num:02d}"
        v_out_dir = OUTPUTS_ROOT / str(v_num)
        frames_dir = DATASETS_ROOT / str(v_num)

        fe_path = v_out_dir / "frame_entities.csv"
        pt_path = v_out_dir / "person_tracking.csv"
        el_path = v_out_dir / "entity_lifetimes.csv"
        ann_path = v_out_dir / "behaviour_annotations.csv"

        with open(pt_path, "r", encoding="utf-8") as f:
            pt_rows = list(csv.DictReader(f))
        with open(fe_path, "r", encoding="utf-8") as f:
            fe_rows = list(csv.DictReader(f))
        with open(el_path, "r", encoding="utf-8") as f:
            el_rows = list(csv.DictReader(f))

        # Check entity directory existence & reconciliation
        exported_entity_ids = set()
        missing_entity_dirs = []
        total_exported_observed = 0
        total_exported_missing = 0
        missing_patches = []
        duplicate_keys = set()
        seen_keys = set()

        for el in el_rows:
            eid = el["entity_id"]
            edir = ENTITIES_ROOT / eid
            if not edir.exists():
                missing_entity_dirs.append(eid)
                continue
            exported_entity_ids.add(eid)

            feat_path = edir / "features.csv"
            if feat_path.exists():
                with open(feat_path, "r", encoding="utf-8") as f:
                    for r in csv.DictReader(f):
                        pkey = (r["video_id"], r["entity_id"], int(r["frame"]))
                        if pkey in seen_keys:
                            duplicate_keys.add(pkey)
                        seen_keys.add(pkey)

                        if safe_int(r["is_observed"]) == 1:
                            total_exported_observed += 1
                            ppath = r.get("patch_path", "")
                            if ppath:
                                patch_abs = edir / ppath
                                if not patch_abs.exists():
                                    missing_patches.append(f"{eid}_f{r['frame']}")
                        else:
                            total_exported_missing += 1

        source_fe_count = len(fe_rows)
        source_pt_count = len(pt_rows)

        # Audit person track conservation: every person detection must have an entity-frame observation
        source_person_obs = defaultdict(set)
        for r in pt_rows:
            source_person_obs[int(r["frame"])].add(int(r["track_id"]))

        entity_person_obs = defaultdict(set)
        for r in fe_rows:
            fn = int(r["frame"])
            mems = [int(m) for m in r["member_track_ids"].split(",") if m.strip()]
            for m in mems:
                entity_person_obs[fn].add(m)

        unmatched_person_detections = 0
        for fn, tids in source_person_obs.items():
            diff = tids - entity_person_obs.get(fn, set())
            unmatched_person_detections += len(diff)

        # Audit report dict
        audit_report = {
            "video_id": vid_id,
            "video_number": v_num,
            "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "source_frames_dir": str(frames_dir),
            "source_pipeline_dir": str(v_out_dir),
            "source_total_frames": len(list(frames_dir.glob("*.jpg"))),
            "source_person_detections": source_pt_count,
            "source_entity_frame_observations": source_fe_count,
            "source_total_entities": len(el_rows),
            "exported_entities_count": len(exported_entity_ids),
            "missing_entity_dirs_count": len(missing_entity_dirs),
            "exported_observed_entity_frames": total_exported_observed,
            "exported_missing_entity_frames": total_exported_missing,
            "unmatched_person_detections": unmatched_person_detections,
            "duplicate_primary_keys_count": len(duplicate_keys),
            "missing_patches_count": len(missing_patches),
            "is_fully_reconciled": (
                len(missing_entity_dirs) == 0
                and total_exported_observed == source_fe_count
                and unmatched_person_detections == 0
                and len(duplicate_keys) == 0
                and len(missing_patches) == 0
            ),
        }

        # Save per-video audit report
        report_file = REPORTS_ROOT / f"{vid_id}_audit_report.json"
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(audit_report, f, indent=2)

        status_str = "PASSED" if audit_report["is_fully_reconciled"] else "FAILURES_DETECTED"
        print(f"[{vid_id}] Audit Stage: {status_str}. Source fe={source_fe_count}, Exported obs={total_exported_observed}, Missing dirs={len(missing_entity_dirs)}, Missing patches={len(missing_patches)}.")
        return audit_report

    def process_video(self, v_num: int) -> dict:
        """Run all 5 stages for a single video with disk check and checkpointing."""
        vid_id = f"V{v_num:02d}"
        free_gb = check_disk_space(min_free_gb=8.0)
        print(f"\n{'='*80}\n>>> PROCESSING VIDEO {v_num:2d} ({vid_id}) [Drive Free: {free_gb:.2f} GB]\n{'='*80}")

        t_start = time.time()
        # Stage 1: Pipeline
        stage1 = self.run_stage_pipeline(v_num)

        # Stage 2: Indexing
        stage2 = self.run_stage_indexing(v_num)

        # Stage 3: Annotations
        stage3 = self.run_stage_annotations(v_num)

        # Stage 4: Export
        stage4 = self.run_stage_export(v_num)

        # Stage 5: Audit
        stage5 = self.run_stage_audit(v_num)

        total_time = time.time() - t_start
        video_summary = {
            "video_id": vid_id,
            "video_number": v_num,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(total_time, 2),
            "pipeline_status": stage1["status"],
            "entity_count": stage2["entity_count"],
            "frame_entities_count": stage2["frame_entities_count"],
            "annotation_status": stage3["status"],
            "verified_annotations": stage3["verified_count"],
            "unlabelled_annotations": stage3["unlabelled_count"],
            "audit_passed": stage5["is_fully_reconciled"],
        }

        # Update checkpoint
        self.checkpoint["completed_videos"][vid_id] = video_summary
        self._save_checkpoint()

        print(f">>> COMPLETED VIDEO {v_num:2d} ({vid_id}) in {total_time:.1f}s. Checkpoint updated.")
        return video_summary

    def run_all(self):
        """Execute all target videos sequentially and build master deliverables."""
        print("=" * 80)
        print(f"MASTER 31-VIDEO BATCH ORCHESTRATOR STARTING")
        print(f"Target Videos ({len(self.target_videos)}): {self.target_videos}")
        print("=" * 80)

        for v_num in self.target_videos:
            vid_id = f"V{v_num:02d}"
            # Check if video is already checkpointed and verified
            if vid_id in self.checkpoint["completed_videos"]:
                prev = self.checkpoint["completed_videos"][vid_id]
                rep_file = REPORTS_ROOT / f"{vid_id}_audit_report.json"
                if prev.get("audit_passed") and rep_file.exists():
                    print(f"[{vid_id}] Already completed and verified in checkpoint ({prev.get('completed_utc')}). SKIPPING.")
                    continue

            self.process_video(v_num)

        print("\n" + "=" * 80)
        print("ALL TARGET VIDEOS PROCESSED. BUILDING MASTER DATASET MANIFESTS...")
        print("=" * 80)
        self.generate_master_deliverables()

    def generate_master_deliverables(self):
        """Build unified manifests and final dataset files."""
        # 1. master_31_video_audit.json
        all_audits = []
        for v_num in range(1, 32):
            vid_id = f"V{v_num:02d}"
            rep_file = REPORTS_ROOT / f"{vid_id}_audit_report.json"
            if rep_file.exists():
                with open(rep_file, "r", encoding="utf-8") as f:
                    all_audits.append(json.load(f))
            else:
                all_audits.append({
                    "video_id": vid_id,
                    "video_number": v_num,
                    "status": "NOT_PROCESSED",
                    "is_fully_reconciled": False,
                })

        master_audit_path = REPORTS_ROOT / "master_31_video_audit.json"
        total_audited = sum(1 for a in all_audits if a.get("is_fully_reconciled"))
        master_summary = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "total_videos_cataloged": len(all_audits),
            "fully_reconciled_videos": total_audited,
            "videos": all_audits,
        }
        with open(master_audit_path, "w", encoding="utf-8") as f:
            json.dump(master_summary, f, indent=2)
        print(f"Master audit report saved: {master_audit_path} ({total_audited}/31 reconciled).")

        # 2. archive_manifest.csv & training_manifest.csv & annotation_review_queue.csv
        archive_rows = []
        training_rows = []
        review_queue_rows = []
        pipeline_runs = {}

        for v_num in range(1, 32):
            vid_id = f"V{v_num:02d}"
            v_out_dir = OUTPUTS_ROOT / str(v_num)
            el_path = v_out_dir / "entity_lifetimes.csv"
            ann_path = v_out_dir / "behaviour_annotations.csv"
            meta_path = v_out_dir / "video_metadata.json"

            if not el_path.exists():
                continue

            # Record pipeline run metadata
            if meta_path.exists():
                with open(meta_path, "r", encoding="utf-8") as f:
                    v_meta = json.load(f)
                pipeline_runs[vid_id] = {
                    "video_id": vid_id,
                    "source_path": v_meta.get("input_path", ""),
                    "processed_frames": v_meta.get("processed_frames", 0),
                    "processing_fps": v_meta.get("processing_fps", 0),
                    "device": v_meta.get("device", ""),
                    "total_person_detections": v_meta.get("total_person_detections", 0),
                    "unique_person_tracks": v_meta.get("unique_person_tracks", 0),
                    "persistent_clusters_count": v_meta.get("persistent_clusters_count", 0),
                }

            # Read annotations
            anns_by_eid = defaultdict(list)
            if ann_path.exists():
                with open(ann_path, "r", encoding="utf-8") as f:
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
                    mems = el["member_track_ids"]

                    edir = ENTITIES_ROOT / eid
                    patch_count = len(list((edir / "patches").glob("*.jpg"))) if edir.exists() else 0

                    ann_list = anns_by_eid.get(eid, [])
                    labels = list(set(a["behaviour_label"] for a in ann_list)) if ann_list else ["Unlabelled"]
                    primary_lbl = labels[0] if len(labels) == 1 else "Mixed"
                    ann_status = ann_list[0].get("annotation_status", "unlabelled") if ann_list else "unlabelled"

                    archive_rows.append({
                        "video_id": vid_id,
                        "entity_id": eid,
                        "entity_type": etype,
                        "first_frame": f_start,
                        "last_frame": f_end,
                        "observed_frames": f_obs,
                        "missing_frames": f_miss,
                        "member_track_ids": mems,
                        "patch_count": patch_count,
                        "behaviour_label": primary_lbl,
                        "annotation_status": ann_status,
                        "archive_valid": 1,
                    })

                    # Training manifest: single-label verified samples only
                    is_training_eligible = (
                        ann_status in ("verified", "manual")
                        and primary_lbl in ("Neutral", "Panic", "Fight", "Congestion", "Obstacle")
                    )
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
                    if ann_status == "unlabelled" or "Conflicting" in primary_lbl:
                        review_queue_rows.append({
                            "video_id": vid_id,
                            "entity_id": eid,
                            "entity_type": etype,
                            "first_frame": f_start,
                            "last_frame": f_end,
                            "observed_frames": f_obs,
                            "current_label": primary_lbl,
                            "review_priority": "high" if etype == "crowd_cluster" else ("medium" if etype == "small_group" else "low"),
                            "advisory_scene_context": json.dumps([h for h in self.scene_hints.get(v_num, []) if h["start_frame"] <= f_end and (h["end_frame"] == -1 or h["end_frame"] >= f_start)]),
                        })

        # Write archive_manifest.csv
        with open(FINAL_DATASET_ROOT / "archive_manifest.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "video_id", "entity_id", "entity_type", "first_frame", "last_frame",
                "observed_frames", "missing_frames", "member_track_ids", "patch_count",
                "behaviour_label", "annotation_status", "archive_valid"
            ])
            w.writeheader()
            w.writerows(archive_rows)
        print(f"Archive manifest written: {FINAL_DATASET_ROOT / 'archive_manifest.csv'} ({len(archive_rows)} entities).")

        # Write training_manifest.csv
        with open(FINAL_DATASET_ROOT / "training_manifest.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "video_id", "entity_id", "entity_type", "first_frame", "last_frame",
                "observed_frames", "missing_frames", "behaviour_label",
                "supervised_training_valid", "exclusion_reason"
            ])
            w.writeheader()
            w.writerows(training_rows)
        print(f"Training manifest written: {FINAL_DATASET_ROOT / 'training_manifest.csv'}.")

        # Write annotation_review_queue.csv
        with open(FINAL_DATASET_ROOT / "annotation_review_queue.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "video_id", "entity_id", "entity_type", "first_frame", "last_frame",
                "observed_frames", "current_label", "review_priority", "advisory_scene_context"
            ])
            w.writeheader()
            w.writerows(review_queue_rows)
        print(f"Annotation review queue written: {FINAL_DATASET_ROOT / 'annotation_review_queue.csv'} ({len(review_queue_rows)} unannotated entities).")

        # Write pipeline_run_manifest.json
        with open(FINAL_DATASET_ROOT / "pipeline_run_manifest.json", "w", encoding="utf-8") as f:
            json.dump({
                "manifest_version": "1.0",
                "task": "crowd_multimodal_behaviour_recognition",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "total_videos": len(pipeline_runs),
                "total_entities_archived": len(archive_rows),
                "total_review_queue_items": len(review_queue_rows),
                "pipeline_runs": pipeline_runs,
            }, f, indent=2)

        # Write cleanup candidates manifest
        cleanup_rows = [
            {"path": "check_c034.py", "reason": "temporary test file", "disposition": "SAFE_TO_DELETE"},
            {"path": "scratch/", "reason": "transient scratch directory", "disposition": "SAFE_TO_DELETE_CONTENTS"},
            {"path": "__pycache__", "reason": "compiled python cache", "disposition": "SAFE_TO_CLEAN"},
        ]
        with open(WORKSPACE_ROOT / "project_archive" / "cleanup_candidates_manifest.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["path", "reason", "disposition"])
            w.writeheader()
            w.writerows(cleanup_rows)
        print("Cleanup candidates manifest written.")


def main():
    parser = argparse.ArgumentParser(description="Master 31-Video Dataset Preparation Orchestrator.")
    parser.add_argument("--videos", nargs="+", type=int, default=None, help="List of video numbers to process (e.g. 1 2 3 ... 31). Default: all 1..31.")
    parser.add_argument("--force-reexport", action="store_true", help="Force re-export of entity packages even if provenance matches.")
    parser.add_argument("--device", default="auto", help="Compute device: auto, cpu, or cuda:0")
    args = parser.parse_args()

    orchestrator = MasterBatchOrchestrator(
        target_videos=args.videos,
        force_reexport_entities=args.force_reexport,
        device=args.device,
    )
    orchestrator.run_all()


if __name__ == "__main__":
    main()
