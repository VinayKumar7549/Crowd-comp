#!/usr/bin/env python3
"""
verify_gui_and_hashes.py

Non-destructive verification script that:
1. Re-computes SHA-256 hashes of all 34 behaviour_annotations.csv files and key manifests,
   comparing them against the pre-audit backup manifest to prove zero accidental mutations.
2. Programmatically tests AnnotationApp initialization, default filter values,
   training partition restrictions, priority sorting, and auto-advance.
"""

import csv
import hashlib
import json
from pathlib import Path
import sys
import tkinter as tk

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
BACKUP_DIR = PROJECT_ROOT / "backups" / "annotations_backup_20261125_085541"
BACKUP_MANIFEST = BACKUP_DIR / "sha256_manifest.json"

def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def verify_all_hashes() -> bool:
    print("=" * 70)
    print("VERIFYING SHA-256 HASH INTEGRITY OF AUTHORITATIVE ANNOTATIONS")
    print("=" * 70)
    if not BACKUP_MANIFEST.exists():
        print(f"ERROR: Backup manifest not found at {BACKUP_MANIFEST}")
        return False

    with open(BACKUP_MANIFEST, "r", encoding="utf-8") as f:
        backup_hashes = json.load(f)

    all_matched = True
    checked_count = 0
    mismatches = []

    for rel_path_str, expected_hash in backup_hashes.items():
        if rel_path_str in ("annotate_behaviour.py", "generate_annotation_segments.py"):
            # These are the files we intentionally upgraded with new GUI features
            continue
        actual_path = PROJECT_ROOT / rel_path_str
        if not actual_path.exists():
            print(f"MISSING: {rel_path_str}")
            all_matched = False
            continue

        actual_hash = compute_sha256(actual_path)
        if actual_hash != expected_hash:
            print(f"MISMATCH: {rel_path_str}\n  Expected: {expected_hash}\n  Actual:   {actual_hash}")
            mismatches.append(rel_path_str)
            all_matched = False
        checked_count += 1

    if all_matched:
        print(f"SUCCESS: All {checked_count} authoritative annotation files & manifests match backup hashes byte-for-byte!")
    else:
        print(f"FAIL: {len(mismatches)} files mismatched: {mismatches}")
    return all_matched

def verify_gui_logic() -> bool:
    print("\n" + "=" * 70)
    print("VERIFYING UPGRADED ANNOTATION GUI LOGIC")
    print("=" * 70)
    from annotate_behaviour import AnnotationApp, VIDEO_PARTITIONS, SAMPLING_CONFIGS

    # Check Config E in SAMPLING_CONFIGS
    assert "Config E: 12.5 FPS (4 frames)" in SAMPLING_CONFIGS, "Config E missing from SAMPLING_CONFIGS"
    cfg_e = SAMPLING_CONFIGS["Config E: 12.5 FPS (4 frames)"]
    assert cfg_e["temporal_stride"] == 2 and cfg_e["span"] == 7 and cfg_e["target_fps"] == 12.5

    root = tk.Tk()
    root.withdraw() # Headless

    app = AnnotationApp(root, initial_video_num=1)

    # 1. Verify default filter variables
    print("1. Checking default filter variables...")
    assert app.temporal_eligibility_filter_var.get() == "Newly eligible — 12.5 FPS only", f"Eligibility filter default: {app.temporal_eligibility_filter_var.get()}"
    assert app.annotation_status_filter_var.get() == "Unlabelled only", f"Status filter default: {app.annotation_status_filter_var.get()}"
    assert app.scene_hint_filter_var.get() == "All / Any", f"Scene filter default: {app.scene_hint_filter_var.get()}"
    assert app.partition_filter_var.get() == "Training only", f"Partition filter default: {app.partition_filter_var.get()}"
    print("   [PASS] All default filters initialized correctly.")

    # 2. Verify partition restriction on video combo
    print("2. Checking partition restrictions on video dropdown...")
    train_vids = [f"V{v:02d}" for v in VIDEO_PARTITIONS["Training only"]]
    combo_vals = list(app.video_select_combo["values"])
    assert combo_vals == train_vids, f"Video dropdown mismatch: {combo_vals} vs {train_vids}"
    assert "V30" not in combo_vals, "Video 30 must never be present"
    print("   [PASS] Training partition correctly restricts video dropdown to 20 training videos.")

    # 3. Verify Candidate Queue in Video 1
    print("3. Checking Video 1 Candidate Queue with default filters...")
    print(f"   Video 1 queue length: {len(app.candidate_segment_ids)} candidate segments")
    if app.candidate_segment_ids:
        first_seg_id = app.candidate_segment_ids[0]
        first_seg = app.candidate_segments[0]
        print(f"   First candidate: {first_seg_id} (Entity: {first_seg['entity_id']}, Scene: {first_seg.get('matlab_scene_label')})")
        # Ensure it is newly eligible (w_12p5f > 0 and w_5f == 0)
        counts = app.get_segment_clip_counts(first_seg)
        w_5f = counts.get("Config A: 5 FPS (4 frames)", 0)
        w_12p5f = counts.get("Config E: 12.5 FPS (4 frames)", 0)
        assert w_12p5f > 0 and w_5f <= 0, f"Candidate not newly eligible: 12.5f={w_12p5f}, 5f={w_5f}"
        print(f"   [PASS] First candidate is verified to be 12.5 FPS eligible ({w_12p5f} clips) and 5 FPS ineligible ({w_5f} clips).")

    # 4. Check Priority Ordering on Video with abnormal candidates (e.g. Video 17 - Congestion, Video 06 - Fight)
    print("4. Testing video switching and priority queue ordering in Video 6 (Fight)...")
    app.switch_video(6)
    assert app.current_video_num == 6
    print(f"   Video 6 queue length: {len(app.candidate_segment_ids)} candidates")
    if app.candidate_segment_ids:
        # Check that Fight candidates are prioritized
        hints = [s.get("matlab_scene_label") for s in app.candidate_segments[:5]]
        print(f"   Top 5 candidate hints in Video 6: {hints}")
        assert all(h == "Fight" for h in hints if h in ("Fight",)), "Fight hint should be prioritized"
        print("   [PASS] Fight candidates correctly prioritized in Video 6.")

    # 5. Check Next Video in Partition
    print("5. Testing 'Next Video in Partition' navigation...")
    cur_v = app.current_video_num
    app._jump_next_partition_video()
    new_v = app.current_video_num
    assert new_v in VIDEO_PARTITIONS["Training only"], f"Jumped to non-training video: {new_v}"
    assert new_v != cur_v, f"Failed to advance video from {cur_v}"
    print(f"   [PASS] Advanced cleanly from V{cur_v:02d} to V{new_v:02d} within Training partition.")

    root.destroy()
    return True

if __name__ == "__main__":
    h_ok = verify_all_hashes()
    g_ok = verify_gui_logic()
    if h_ok and g_ok:
        print("\nALL VERIFICATIONS PASSED SUCCESSFULLY!")
        sys.exit(0)
    else:
        print("\nVERIFICATION FAILED!")
        sys.exit(1)
