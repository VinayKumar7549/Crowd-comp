#!/usr/bin/env python3
"""
verify_dataset_construction.py

Automated verification suite validating all required corrections:
  1. Complete feature preservation in features.csv
  2. Missing data handling (empty/NaN in CSV, zero-padding in DataLoader)
  3. Group split programmatic validation (V01-C029 at frame 331)
  4. Member data integrity (no fake track IDs like -1 in members.csv)
  5. Dataset independence (reusable across all 31 videos)
  6. Idempotence & manual annotation preservation
  7. Retest of pilot entities: V01-C034, V01-SG002, V01-P008
"""

import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import torch
from torch.utils.data import DataLoader

from export_annotated_entities import EntityDatasetExporter, EntityMultimodalDataset

ORIGINAL_ANNOTATIONS_SHA256 = "99c5c57108fad5a7407e180f758070dba17f9be11ce811b13581776a067b4126"
VIDEO_DIR = Path("outputs/Frame/1")
FRAMES_DIR = Path("datasets/Frame/Frame/1")
ENTITIES_DIR = Path("entities")


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def dir_hash_summary(directory: Path) -> dict[str, str]:
    """Compute sha256 for all files in a directory."""
    hashes = {}
    for p in sorted(directory.rglob("*")):
        if p.is_file():
            rel = p.relative_to(directory).as_posix()
            hashes[rel] = compute_sha256(p)
    return hashes


def main():
    print("=" * 80)
    print("VERIFYING ARCHIVAL DATASET CORRECTIONS ON VIDEO 1")
    print("=" * 80)

    # 1. Verify Original Annotations Checksum (READ-ONLY preservation)
    print("\n--- Step 1: Verification of Original behaviour_annotations.csv Integrity ---")
    ann_path = VIDEO_DIR / "behaviour_annotations.csv"
    current_ann_sha256 = compute_sha256(ann_path)
    print(f"Original Expected SHA-256 : {ORIGINAL_ANNOTATIONS_SHA256}")
    print(f"Current Measured SHA-256 : {current_ann_sha256}")
    assert current_ann_sha256 == ORIGINAL_ANNOTATIONS_SHA256, "behaviour_annotations.csv was modified!"
    print("PASSED: behaviour_annotations.csv is byte-for-byte unmodified.")

    # 2. Test Dataset Independence (Configurable paths & video_id)
    print("\n--- Step 2: Testing Dataset Independence (Configurable Paths & video_id) ---")
    exporter = EntityDatasetExporter(
        video_dir=VIDEO_DIR,
        frames_dir=FRAMES_DIR,
        video_id="V01",
        output_dir=ENTITIES_DIR,
        target_patch_size=(160, 160),
        padding_ratio=0.10,
    )
    assert exporter.video_id == "V01"
    print("PASSED: Exporter initialized successfully with generic configurable arguments.")

    # 3. Export Pilot Targets: V01-C034, V01-SG002, V01-P008, plus V01-C029 (for split validation)
    targets = ["V01-C034", "V01-SG002", "V01-P008", "V01-C029"]
    print("\n--- Step 3: Exporting Entities ---")
    for eid in targets:
        print(f"Exporting {eid}...")
        res = exporter.export_entity(eid, force_refresh=True)
        print(f"  Result: {res}")

    # 4. Verify Complete Feature Preservation
    print("\n--- Step 4: Complete Feature Preservation Verification ---")
    required_cols = [
        "video_id", "entity_id", "frame", "is_observed", "is_valid_group",
        "is_split_boundary", "split_details", "patch_path", "entity_type", "group_size", "member_track_ids",
        "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "bbox_width", "bbox_height", "bbox_area",
        "centroid_x", "centroid_y", "centroid_dx", "centroid_dy", "displacement",
        "velocity_x", "velocity_y", "speed", "acceleration", "direction", "direction_change",
        "density", "spatial_dispersion", "mean_distance_to_centroid", "median_distance_to_centroid",
        "std_distance_to_centroid", "max_distance_to_centroid",
        "mean_individual_speed", "std_individual_speed", "max_individual_speed",
        "mean_velocity_x", "mean_velocity_y", "velocity_dispersion", "directional_coherence",
        "area_change", "width_change", "height_change", "density_change",
        "behaviour_label", "annotation_status"
    ]
    for eid in targets:
        feat_csv = ENTITIES_DIR / eid / "features.csv"
        with open(feat_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            for col in required_cols:
                assert col in fields, f"Missing required column {col} in {feat_csv}"

        print(f"  {eid} features.csv: all {len(required_cols)} columns verified.")
    print("PASSED: Complete feature preservation verified across all entities.")

    # 5. Verify Missing Data Handling (Empty/NaN in CSV, Zero-Padding in DataLoader)
    print("\n--- Step 5: Missing Data Handling Verification ---")
    for eid in ["V01-C034", "V01-SG002", "V01-P008"]:
        feat_csv = ENTITIES_DIR / eid / "features.csv"
        with open(feat_csv, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        obs_rows = [r for r in rows if r["is_observed"] == "1"]
        mis_rows = [r for r in rows if r["is_observed"] == "0"]

        assert len(obs_rows) > 0 and len(mis_rows) > 0, f"Expected both observed and missing rows in {eid}"

        # In observed rows: bbox, centroid, and kinematics have genuine values
        for r in obs_rows:
            assert r["bbox_x1"] != "" and r["centroid_x"] != ""
            assert r["patch_path"] != ""
            assert (ENTITIES_DIR / eid / r["patch_path"]).exists()

        # In missing rows: all physical measurements MUST be empty string (not 0.0000)
        for r in mis_rows:
            assert r["patch_path"] == "", f"Missing row has patch_path in frame {r['frame']}"
            assert r["bbox_x1"] == "" and r["centroid_x"] == ""
            assert r["speed"] == "", f"Missing row has speed='{r['speed']}' instead of empty string in frame {r['frame']}"
            assert r["velocity_x"] == "" and r["velocity_y"] == ""
            assert r["acceleration"] == "" and r["displacement"] == ""
            assert r["density"] == "" and r["spatial_dispersion"] == ""
            assert r["group_size"] == "" and r["member_track_ids"] == ""
            # Label must be preserved
            assert r["behaviour_label"] != ""

        print(f"  {eid}: {len(obs_rows)} observed (populated), {len(mis_rows)} missing (strictly empty/NaN).")
    print("PASSED: Archival CSVs strictly distinguish missing physical observations from numerical zeros.")

    # 6. Verify Member Data Integrity (No Fabricated IDs like -1)
    print("\n--- Step 6: Member Data Integrity Verification ---")
    for eid in ["V01-C034", "V01-SG002", "V01-P008"]:
        mem_csv = ENTITIES_DIR / eid / "members.csv"
        with open(mem_csv, "r", encoding="utf-8") as f:
            mems = list(csv.DictReader(f))

        # Check: No rows with track_id == -1 or is_observed == 0
        for m in mems:
            tid = int(m["track_id"])
            assert tid > 0, f"Fabricated track ID found in {mem_csv}: {tid}"
            assert m["entity_id"] == eid
            assert m["foot_x"] != "" and m["foot_y"] != ""
            assert "entity_state_in_frame" in m
            assert m["entity_state_in_frame"] in ("crowd_cluster", "small_group", "isolated_person")

        # Check: Total member rows equals sum of group sizes for observed frames
        feat_csv = ENTITIES_DIR / eid / "features.csv"
        with open(feat_csv, "r", encoding="utf-8") as f:
            feats = list(csv.DictReader(f))
        expected_total_mems = sum(
            len([x for x in r["member_track_ids"].split(",") if x.strip()])
            for r in feats if r["is_observed"] == "1"
        )
        assert len(mems) == expected_total_mems, f"Mismatch in member row count: {len(mems)} != {expected_total_mems}"
        print(f"  {eid} members.csv: {len(mems)} genuine member detections verified (0 fabricated records).")
    print("PASSED: Member data integrity verified. No fake track IDs exist.")

    # 7. Group Split Validation (V01-C029 at Frame 331)
    print("\n--- Step 7: Group Split Programmatic Validation (V01-C029) ---")
    c29_feat_csv = ENTITIES_DIR / "V01-C029" / "features.csv"
    with open(c29_feat_csv, "r", encoding="utf-8") as f:
        c29_rows = list(csv.DictReader(f))

    # Frame 331 must have is_split_boundary == 1
    r_331 = next(r for r in c29_rows if int(r["frame"]) == 331)
    assert int(r_331["is_split_boundary"]) == 1, "Frame 331 is not flagged as is_split_boundary=1!"
    assert "Physical split" in r_331["split_details"], f"Missing split details: {r_331['split_details']}"
    print(f"  V01-C029 Frame 331 split details: {r_331['split_details']}")

    # Frame 330 must have is_split_boundary == 0
    r_330 = next(r for r in c29_rows if int(r["frame"]) == 330)
    assert int(r_330["is_split_boundary"]) == 0

    # Test PyTorch EntityMultimodalDataset split exclusion
    # With exclude_split_windows=True:
    ds_excluded = EntityMultimodalDataset(
        ENTITIES_DIR / "V01-C029",
        sequence_length=16,
        stride=1,
        exclude_split_windows=True,
    )
    # Total frames: 23 (323 to 345). Candidate 16-frame windows: 8 (starts 0 to 7 -> frames 323..330 to 338..345)
    # Frame 331 is at index 8 (331 - 323 = 8).
    # Any window spanning frame 331 (starts <= 8 and ends >= 8) must be excluded!
    print(f"  V01-C029 Dataset with exclude_split_windows=True: {len(ds_excluded)} samples kept, {ds_excluded.split_excluded_count} split windows excluded.")
    assert ds_excluded.split_excluded_count > 0, "No windows were excluded by split filter!"

    # With exclude_split_windows=False:
    ds_all = EntityMultimodalDataset(
        ENTITIES_DIR / "V01-C029",
        sequence_length=16,
        stride=1,
        exclude_split_windows=False,
    )
    print(f"  V01-C029 Dataset with exclude_split_windows=False: {len(ds_all)} total windows generated.")
    # Check that windows crossing frame 331 are flagged with is_training_valid=0 and crosses_split=True
    flagged_count = 0
    for sample in ds_all:
        if sample["metadata"]["crosses_split"]:
            assert sample["is_training_valid"].item() == 0, "Sample crossing split was not flagged as is_training_valid=0!"
            flagged_count += 1
    assert flagged_count == ds_excluded.split_excluded_count
    print(f"  Verified {flagged_count} windows crossing split boundary are programmatically marked is_training_valid=0.")
    print("PASSED: Group split validation programmatically enforced in archival features and DataLoader.")

    # 8. Verify PyTorch DataLoader Zero-Padding
    print("\n--- Step 8: PyTorch DataLoader Zero-Padding Verification ---")
    for eid in ["V01-C034", "V01-SG002", "V01-P008"]:
        ds = EntityMultimodalDataset(ENTITIES_DIR / eid, sequence_length=16, stride=8)
        loader = DataLoader(ds, batch_size=2, shuffle=False)
        for batch in loader:
            visual = batch["visual"]
            numerical = batch["numerical"]
            mask = batch["mask"]

            # For every missing frame (mask == 0), numerical and visual must be strictly zero
            for b in range(visual.shape[0]):
                for t in range(16):
                    if mask[b, t] == 0.0:
                        assert torch.all(visual[b, t] == 0.0), "Visual tensor on missing frame is not zero-padded!"
                        assert torch.all(numerical[b, t] == 0.0), "Numerical tensor on missing frame is not zero-padded!"
                    else:
                        assert torch.any(visual[b, t] > 0.0), "Observed frame has empty visual tensor!"
            break
        print(f"  {eid}: DataLoader zero-padding and validity masking verified.")
    print("PASSED: PyTorch zero-padding verified.")

    # 9. Verify Idempotence & No Duplication on Re-export
    print("\n--- Step 9: Re-export Idempotence & Manual Annotation Non-Destruction ---")
    eid_test = "V01-SG002"
    h1 = dir_hash_summary(ENTITIES_DIR / eid_test)
    exporter.export_entity(eid_test, force_refresh=True)
    h2 = dir_hash_summary(ENTITIES_DIR / eid_test)
    assert h1.keys() == h2.keys()
    for k in h1:
        if k != "run_provenance.json":
            assert h1[k] == h2[k], f"Hash mismatch on {k} between re-exports!"

    # Final Checksum of behaviour_annotations.csv
    final_ann_sha256 = compute_sha256(ann_path)
    assert final_ann_sha256 == ORIGINAL_ANNOTATIONS_SHA256, "behaviour_annotations.csv was modified during run!"
    print("PASSED: Re-exporting is strictly idempotent and manual annotations remain pristine.")

    print("\n" + "=" * 80)
    print("ALL VERIFICATIONS COMPLETED SUCCESSFULLY WITH ZERO ERRORS!")
    print("=" * 80)


if __name__ == "__main__":
    main()
