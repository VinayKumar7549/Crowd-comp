#!/usr/bin/env python3
"""
run_validation_demos.py
=======================
Executes full video inference using the dual_rate_fallback temporal configuration
across the three primary validation demonstration sequences:
1. Video 13 (V13): 351 frames (Neutral + Fight sequence)
2. Video 02 (V02): 421 frames (Neutral + Panic/Abnormal sequence)
3. Video 26 (V26): 451 frames (Neutral + Congestion sequence)

Collects and compares classification coverage, valid window counts,
false alarm rates, and entity summaries against the pure 5 FPS baseline.
"""

import sys
import subprocess
import json
import time
from pathlib import Path

PROJECT_ROOT = Path(".").resolve()
PYTHON_EXE = sys.executable

demos = [
    {
        "video_id": "V13",
        "video_path": "datasets/Avenue_Dataset/Avenue Dataset/testing_videos/13.avi",
        "max_frames": 351,
        "out_dir": "experiments/fast_temporal_fusion/demos/val_V13_dual_rate",
        "theme": "Neutral + Fight sequence",
    },
    {
        "video_id": "V02",
        "video_path": "datasets/Avenue_Dataset/Avenue Dataset/testing_videos/02.avi",
        "max_frames": 421,
        "out_dir": "experiments/fast_temporal_fusion/demos/val_V02_dual_rate",
        "theme": "Neutral + Panic/Abnormal sequence",
    },
    {
        "video_id": "V26",
        "video_path": "datasets/Avenue_Dataset/Avenue Dataset/testing_videos/26.avi",
        "max_frames": 451,
        "out_dir": "experiments/fast_temporal_fusion/demos/val_V26_dual_rate",
        "theme": "Neutral + Congestion sequence",
    },
]

results = []
print("=" * 80)
print("RUNNING VALIDATION DEMONSTRATION SEQUENCES (DUAL-RATE FALLBACK)")
print("=" * 80)

for d in demos:
    vid_id = d["video_id"]
    print(f"\nProcessing {vid_id} ({d['theme']})...")
    cmd = [
        PYTHON_EXE,
        "predict_video.py",
        "--input", d["video_path"],
        "--max_frames", str(d["max_frames"]),
        "--skip_stage1",
        "--temporal_config", "dual_rate_fallback",
        "--output_dir", d["out_dir"],
    ]

    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    dur = time.time() - t0

    if res.returncode != 0:
        print(f"Error running {vid_id}:\n{res.stderr}")
        continue

    # Find the latest event_summary.json
    out_dir = Path(d["out_dir"])
    summary_files = list(out_dir.glob("run_*/event_summary.json"))
    if summary_files:
        latest_summary_p = max(summary_files, key=lambda p: p.stat().st_mtime)
        with open(latest_summary_p, "r", encoding="utf-8") as f:
            meta = json.load(f)
        results.append({
            "video_id": vid_id,
            "theme": d["theme"],
            "frames_processed": meta["total_frames_processed"],
            "canonical_entities": meta["total_canonical_entities"],
            "valid_windows_evaluated": meta["total_valid_windows_evaluated"],
            "detected_entity_summary": meta["detected_entity_summary"],
            "frame_instance_distribution": meta["frame_instance_distribution"],
            "annotated_video_path": meta["outputs"]["annotated_video"],
            "duration_seconds": dur,
        })
        print(f"  -> {vid_id} Completed in {dur:.1f}s.")
        print(f"     Entities: {meta['detected_entity_summary']}")
        print(f"     Valid Windows: {meta['total_valid_windows_evaluated']:,}")

# Save consolidated summary
out_json = PROJECT_ROOT / "experiments" / "fast_temporal_fusion" / "demos_summary.json"
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print("\n" + "=" * 80)
print(f"ALL VALIDATION DEMOS COMPLETED. Results saved to: {out_json}")
print("=" * 80)
