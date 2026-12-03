#!/usr/bin/env python3
"""
analyze_demos_and_build_comparison.py
=====================================
1. Inspects event_summary.json, predictions.csv, and per_window_predictions.csv
   across V13, V02, V26, and V03_improved_after vs legacy V03 smoke test.
2. Builds side-by-side MP4 video comparing legacy calibrated_smoke_test vs
   improved causal_reliable V03, plus key PNG snapshots of V03, V13, V02, and V26.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np

OUT_DIR = Path("experiments/final_inference_reliability")
DEMO_ROOT = OUT_DIR / "demos"
SNAP_DIR = OUT_DIR / "snapshots"
SNAP_DIR.mkdir(parents=True, exist_ok=True)

LEGACY_V03 = Path("inference_output/calibrated_smoke_test/run_20261124_214513")
RUNS = {
    "val_V13_neutral_fight": sorted((DEMO_ROOT / "val_V13_neutral_fight").glob("run_*"))[-1],
    "val_V02_abnormal_panic": sorted((DEMO_ROOT / "val_V02_abnormal_panic").glob("run_*"))[-1],
    "val_V26_neutral_congestion": sorted((DEMO_ROOT / "val_V26_neutral_congestion").glob("run_*"))[-1],
    "v03_improved_after": sorted((DEMO_ROOT / "v03_improved_after").glob("run_*"))[-1],
}


def inspect_runs():
    summary_all = {}
    for name, rdir in RUNS.items():
        es = json.load(open(rdir / "event_summary.json", encoding="utf-8"))
        pw = list(csv.DictReader(open(rdir / "per_window_predictions.csv", encoding="utf-8")))
        pf = list(csv.DictReader(open(rdir / "predictions.csv", encoding="utf-8")))

        # Check time-local transitions within individual entities
        seq_by_eid = defaultdict(list)
        for row in pf:
            seq_by_eid[row["entity_id"]].append((int(row["frame"]), row["predicted_class"]))
        changing_entities = {}
        for eid, seq in seq_by_eid.items():
            # distinct non-observing/non-insufficient states or transitions including Uncertain -> Neutral etc.
            labels_only = []
            for _, lbl in seq:
                if not labels_only or labels_only[-1] != lbl:
                    labels_only.append(lbl)
            if len(labels_only) >= 2:
                changing_entities[eid] = labels_only

        win_counts = Counter(r["final_decision"] for r in pw)
        raw_win_counts = Counter(r["raw_decision"] for r in pw)

        # Entities ever having specific abnormal class across per_window_predictions
        alert_eids = defaultdict(list)
        for eid, rows in [(e, [r for r in pw if r["entity_id"] == e]) for e in sorted(set(r["entity_id"] for r in pw))]:
            fd = Counter(r["final_decision"] for r in rows)
            for k in ("Panic", "Fight", "Congestion", "Abnormal", "Uncertain"):
                if fd[k] > 0:
                    alert_eids[k].append((eid, int(fd[k]), len(rows)))

        info = {
            "run_dir": str(rdir),
            "annotated_video": es["outputs"]["annotated_video"],
            "total_frames_processed": es["total_frames_processed"],
            "fps_throughput": round(es["fps_throughput"], 2),
            "total_canonical_entities": es["total_canonical_entities"],
            "total_valid_windows": es["total_valid_windows_evaluated"],
            "detected_entity_summary": es["detected_entity_summary"],
            "frame_instance_distribution": es["frame_instance_distribution"],
            "raw_window_decisions": dict(raw_win_counts),
            "gated_window_decisions": dict(win_counts),
            "entities_with_dynamic_transitions_count": len(changing_entities),
            "sample_dynamic_transitions": dict(list(changing_entities.items())[:10]),
            "entities_with_alerts_or_uncertain": dict(alert_eids),
        }
        summary_all[name] = info
        print(f"\n=== {name} ===")
        print(f"  Frames: {info['total_frames_processed']}, Throughput: {info['fps_throughput']} FPS")
        print(f"  Entities: {info['total_canonical_entities']}, Summary: {info['detected_entity_summary']}")
        print(f"  Frame Instances: {info['frame_instance_distribution']}")
        print(f"  Raw Windows: {info['raw_window_decisions']} -> Gated EMA Windows: {info['gated_window_decisions']}")
        print(f"  Dynamic Entities (transitioning state over time): {info['entities_with_dynamic_transitions_count']}")
        print(f"  Alert Entities: {info['entities_with_alerts_or_uncertain']}")

    # Print V03 key entities before vs after specifically
    print("\n=== V03 KEY ENTITIES: BEFORE (LEGACY) VS AFTER (CAUSAL_RELIABLE) ===")
    leg_pf = defaultdict(list)
    for r in csv.DictReader(open(LEGACY_V03 / "predictions.csv", encoding="utf-8")):
        leg_pf[r["entity_id"]].append(r["predicted_class"])
    new_pf = defaultdict(list)
    for r in csv.DictReader(open(RUNS["v03_improved_after"] / "predictions.csv", encoding="utf-8")):
        new_pf[r["entity_id"]].append((int(r["frame"]), r["predicted_class"], float(r["score"])))

    for eid in ["V_INF-C000", "V_INF-C001", "V_INF-P001", "V_INF-P002", "V_INF-P018", "V_INF-SG004", "V_INF-SG005"]:
        l_cnt = dict(Counter(leg_pf.get(eid, [])))
        n_seq = new_pf.get(eid, [])
        n_cnt = dict(Counter(x[1] for x in n_seq))
        transitions = []
        for fn, lbl, _ in n_seq:
            if not transitions or transitions[-1][0] != lbl:
                transitions.append((lbl, fn))
        print(f"  {eid}: BEFORE={l_cnt} | AFTER_COUNTS={n_cnt} | AFTER_TIMELINE={transitions}")

    with open(OUT_DIR / "demos_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_all, f, indent=2)
    return summary_all


def build_v03_side_by_side_and_snapshots():
    cap_before = cv2.VideoCapture(str(LEGACY_V03 / "annotated_behaviour_video.mp4"))
    cap_after = cv2.VideoCapture(str(RUNS["v03_improved_after"] / "annotated_behaviour_video.mp4"))

    out_cmp = DEMO_ROOT / "v03_before_vs_after_comparison.mp4"
    fps = 25.0
    writer = None
    f_idx = 0
    while True:
        r1, img1 = cap_before.read()
        r2, img2 = cap_after.read()
        if not r1 or not r2:
            break
        f_idx += 1
        h, w = img1.shape[:2]
        # Top banner strip on combined canvas
        bar_h = 36
        canvas = np.zeros((h + bar_h, w * 2 + 8, 3), dtype=np.uint8)
        canvas[bar_h:, :w] = img1
        canvas[bar_h:, w + 8:] = img2
        cv2.putText(canvas, f"BEFORE: Legacy Calibration Only (Frame {f_idx})", (18, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 180, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"AFTER: Parity Fixed + Causal EMA + Policy C (Frame {f_idx})", (w + 26, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 240, 140), 2, cv2.LINE_AA)
        if writer is None:
            writer = cv2.VideoWriter(str(out_cmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (canvas.shape[1], canvas.shape[0]))
        writer.write(canvas)
        if f_idx in (20, 35, 50):
            cv2.imwrite(str(SNAP_DIR / f"v03_before_vs_after_f{f_idx:04d}.png"), canvas)

    cap_before.release()
    cap_after.release()
    if writer is not None:
        writer.release()
    print(f"Saved V03 side-by-side comparison MP4 -> {out_cmp}")

    # Extract sample frames from the 3 longer validation videos
    extract_specs = [
        ("val_V13_neutral_fight", 200, [240, 355, 420, 480]),       # 240=Neutral, 355..480=Fight
        ("val_V02_abnormal_panic", 850, [920, 1120, 1200, 1245]),   # 920..1120=Abnormal, 1200..1245=Panic
        ("val_V26_neutral_congestion", 800, [840, 960, 1080, 1200]), # 840=Neutral, 960..1200=Congestion
    ]
    for name, sframe, targets in extract_specs:
        cap = cv2.VideoCapture(str(RUNS[name] / "annotated_behaviour_video.mp4"))
        idx = sframe
        while True:
            ret, frm = cap.read()
            if not ret:
                break
            if idx in targets:
                cv2.imwrite(str(SNAP_DIR / f"{name}_f{idx:04d}.png"), frm)
            idx += 1
        cap.release()
    print(f"Saved validation demo snapshots into {SNAP_DIR}")


if __name__ == "__main__":
    inspect_runs()
    build_v03_side_by_side_and_snapshots()
