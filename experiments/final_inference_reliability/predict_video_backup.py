#!/usr/bin/env python3
"""
predict_video.py
================
End-to-End Real-World Crowd Behaviour Video Inference Pipeline.

Workflow:
Input (Video .mp4 or Frame Directory)
  │
  ▼ 1. Stage 1 Ingestion (run_pipeline.py)
  Extracts frames -> YOLOv8 Detection -> ByteTrack -> Foot-Point DBSCAN -> Spatiotemporal Features
  │
  ▼ 2. Entity Construction (build_annotation_dataset.py)
  Generates canonical entities, bounding boxes, and temporal trajectories
  │
  ▼ 3. Multimodal DNN Inference (multimodal_network.py)
  Loads trained model & normalization stats -> Evaluates sliding windows -> Predicts 5-class probabilities
  │
  ▼ 4. Video & CSV Rendering
  Color-coded bounding box overlays on video frames + Structured predictions CSV + Event summary JSON.
"""

import os
import sys
import csv
import json
import time
import math
import shutil
import argparse
from pathlib import Path
from collections import defaultdict, Counter

import cv2
import numpy as np
import torch

from multimodal_network import CrowdMultimodalNetwork
import run_pipeline as rp
import build_annotation_dataset as bad

CLASS_NAMES = ["Neutral", "Panic", "Fight", "Congestion", "Abnormal"]

CLASS_COLORS = {
    "Neutral": (0, 200, 0),        # Green
    "Panic": (0, 140, 255),        # Orange
    "Fight": (0, 0, 255),          # Red
    "Congestion": (0, 255, 255),    # Yellow
    "Abnormal": (200, 0, 200),     # Purple / Magenta
    "insufficient_evidence": (160, 160, 160)  # Gray
}

NUMERICAL_FEATURE_KEYS = [
    "velocity_x", "velocity_y", "speed", "acceleration", "direction", "direction_change",
    "bbox_width", "bbox_height", "bbox_area", "density", "spatial_dispersion",
    "mean_distance_to_centroid", "max_distance_to_centroid", "mean_individual_speed",
    "std_individual_speed", "velocity_dispersion", "directional_coherence",
    "area_change", "density_change", "group_size", "is_group_feature_valid"
]


def extract_patch_from_frame(img: np.ndarray, bbox: tuple[float, float, float, float], target_size=(160, 160), pad_frac=0.08) -> np.ndarray:
    """Extracts padded, aspect-ratio preserved patch letterboxed into target_size."""
    h_img, w_img = img.shape[:2]
    bx1, by1, bx2, by2 = bbox
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)

    px = bw * pad_frac
    py = bh * pad_frac

    x1 = max(0, int(round(bx1 - px)))
    y1 = max(0, int(round(by1 - py)))
    x2 = min(w_img, int(round(bx2 + px)))
    y2 = min(h_img, int(round(by2 + py)))

    if x2 <= x1 or y2 <= y1:
        return np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)

    crop = img[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]
    if ch <= 0 or cw <= 0:
        return np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)

    tw, th = target_size
    scale = min(tw / cw, th / ch)
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))

    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((th, tw, 3), dtype=np.uint8)
    ox = (tw - nw) // 2
    oy = (th - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas


def run_stage1_inference(input_path: str, output_dir: Path, conf: float = 0.15, device_str: str = "auto", max_frames: int | None = None) -> Path:
    """Executes Stage 1 tracking, grouping, and feature extraction."""
    print(f"\n[Step 1/4] Running Stage 1 Detection & Tracking on {input_path}...")
    stage1_out = output_dir / "stage1_pipeline"
    stage1_out.mkdir(parents=True, exist_ok=True)

    rp.run_pipeline(
        input_path=input_path,
        output_path=str(stage1_out / "stage1_video.mp4"),
        device_arg=device_str,
        conf=conf,
        max_frames=max_frames,
        save_features=True
    )
    print(f"  Stage 1 completed. Features saved to {stage1_out}")
    return stage1_out


def run_entity_construction(stage1_dir: Path) -> list[dict]:
    """Builds canonical frame entities and entity lifetimes."""
    print(f"\n[Step 2/4] Constructing Canonical Entities & Temporal Trajectories...")
    canon_data = bad.load_canonical_data(stage1_dir)
    frame_entities = bad.extract_frame_entities(stage1_dir, "V_INF", canon_data)
    entity_lifetimes = bad.compute_entity_lifetimes(frame_entities, "V_INF")
    bad.save_annotation_dataset(frame_entities, entity_lifetimes, stage1_dir)
    print(f"  Constructed {len(entity_lifetimes)} canonical entities across {len(frame_entities)} frame-instances.")
    return frame_entities


def load_numerical_features_lookup(stage1_dir: Path) -> dict:
    """Loads spatiotemporal and motion features into a unified lookup by (entity_id, frame)."""
    lookup = {}

    # 1. Cluster Spatiotemporal Features
    cst_path = stage1_dir / "cluster_spatiotemporal_features.csv"
    if cst_path.exists():
        with open(cst_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                f_num = int(r["frame"])
                g_type = r.get("group_type", "")
                pid = r.get("persistent_id", "")
                if not pid:
                    pid = r.get("persistent_cluster_id", r.get("group_id", ""))
                
                if "small" in g_type.lower() or "sg" in g_type.lower():
                    eid = f"V_INF-SG{int(pid):03d}"
                else:
                    eid = f"V_INF-C{int(pid):03d}"
                lookup[(eid, f_num)] = r

    # 2. Person Motion Features
    pm_path = stage1_dir / "person_motion_features.csv"
    if pm_path.exists():
        with open(pm_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                f_num = int(r["frame"])
                tid = int(r["track_id"])
                eid = f"V_INF-P{tid:03d}"
                lookup[(eid, f_num)] = r

    return lookup


def main():
    parser = argparse.ArgumentParser(description="End-to-End Real-World Video Inference Pipeline")
    parser.add_argument("--input", type=str, required=True, help="Input video (.mp4, .avi) or directory of frames")
    parser.add_argument("--checkpoint", type=str, default="models/best_multimodal_fusion_fps5_t4_step5.pt", help="Path to trained model checkpoint")
    parser.add_argument("--output_dir", type=str, default="inference_output", help="Directory to save output video & CSV")
    parser.add_argument("--conf", type=float, default=0.15, help="YOLO confidence threshold")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('cuda' or 'cpu')")
    parser.add_argument("--max_frames", type=int, default=None, help="Optional maximum frames to process for rapid inference")
    parser.add_argument("--skip_stage1", action="store_true", help="Skip stage1 if already processed in output_dir")
    parser.add_argument("--calibration", type=str, default=None, help="Optional path to calibration JSON (e.g. experiments/balanced_fusion_v2/selected_calibration.json) for logit adjustment")
    parser.add_argument("--input_fps", type=float, default=None, help="Explicit FPS for input source (overrides video header or default 25.0 FPS for frame directories)")
    args = parser.parse_args()

    print("=" * 80)
    print("END-TO-END CROWD BEHAVIOUR VIDEO INFERENCE")
    print(f"Input: {args.input}")
    print(f"Checkpoint: {args.checkpoint}")
    print("=" * 80)

    t_start = time.time()
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input does not exist: {input_path}")

    # Create run output directory
    session_id = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = Path(args.output_dir) / session_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Run Stage 1 & Entity Extraction
    stage1_dir = run_dir / "stage1_pipeline"
    if not args.skip_stage1 or not (stage1_dir / "person_tracking.csv").exists():
        stage1_dir = run_stage1_inference(str(input_path), run_dir, conf=args.conf, device_str=args.device, max_frames=args.max_frames)
    else:
        print(f"Skipping Stage 1, using existing features in {stage1_dir}")

    # 2. Entity Construction
    frame_entities = run_entity_construction(stage1_dir)
    feat_lookup = load_numerical_features_lookup(stage1_dir)

    # 3. Cache frames in memory for fast patch extraction
    print("\nCaching video frames for inference...")
    streamer = rp.FrameStreamer(input_path, max_frames=args.max_frames)
    frames_dict = {}
    ordered_frame_nums = []
    sample_frame_shape = None

    for f_num, img in streamer.stream():
        frames_dict[f_num] = img
        ordered_frame_nums.append(f_num)
        if sample_frame_shape is None:
            sample_frame_shape = img.shape
    streamer.close()
    print(f"  Cached {len(frames_dict)} frames in memory.")

    # 4. Load Model, Calibration & Normalization
    print(f"\n[Step 3/4] Running Multimodal DNN Behaviour Recognition...")
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    mode = ckpt.get("mode", "fusion")
    feature_keys = ckpt.get("feature_keys", NUMERICAL_FEATURE_KEYS)

    # Determine input source FPS and temporal sampling step
    if args.input_fps is not None and args.input_fps > 0:
        source_fps = float(args.input_fps)
    else:
        source_fps = float(getattr(streamer, "fps", 25.0))
        if source_fps <= 0 or math.isnan(source_fps):
            source_fps = 25.0

    if abs(source_fps - 25.0) < 0.5:
        step_frames = 5
        min_span = 16
    else:
        step_frames = max(1, int(round(source_fps / 5.0)))
        min_span = 3 * step_frames + 1

    print(f"  Source FPS: {source_fps:.2f} (Temporal Sampling: step={step_frames} frames, min_span={min_span} frames)")

    # Optional Logit Adjustment / Calibration
    calib_meta = None
    log_prior_tensor = None
    tau_val = 0.0

    if args.calibration:
        calib_path = Path(args.calibration)
        if not calib_path.exists():
            raise FileNotFoundError(f"Calibration file not found: {calib_path}")
        with open(calib_path, "r", encoding="utf-8") as f:
            calib_meta = json.load(f)

        if "prior_vector" not in calib_meta or "tau" not in calib_meta:
            raise ValueError(f"Calibration JSON must contain 'prior_vector' and 'tau': {calib_path}")

        prior_vec = calib_meta["prior_vector"]
        if len(prior_vec) != 5:
            raise ValueError(f"Prior vector must have exactly 5 elements, got {len(prior_vec)}: {prior_vec}")

        for idx, p in enumerate(prior_vec):
            if p <= 0 or math.isnan(p) or math.isinf(p):
                raise ValueError(f"Prior probability for class {idx} must be positive and finite, got {p}")

        tau_val = float(calib_meta["tau"])
        if tau_val < 0 or math.isnan(tau_val) or math.isinf(tau_val):
            raise ValueError(f"Tau must be a non-negative finite float, got {tau_val}")

        if ckpt.get("is_calibrated", False):
            print("  [WARNING] Checkpoint indicates it is already calibrated. Skipping external adjustment to prevent double adjustment.")
            calib_meta = None
        else:
            prior_arr = np.array(prior_vec, dtype=np.float32)
            log_prior_tensor = torch.tensor(np.log(prior_arr + 1e-12), dtype=torch.float32, device=device)
            print(f"  [Calibration Applied] tau={tau_val}, prior source={calib_meta.get('prior_name', 'custom')}")
            print(f"    Prior vector: {[round(x, 4) for x in prior_vec]}")
    else:
        print("  [Calibration] None (Uncalibrated raw Softmax mode)")

    norm_stats = torch.load("final_dataset/train_norm_stats.pt", map_location="cpu", weights_only=True)
    norm_means = norm_stats["means"].numpy()
    norm_stds = norm_stats["stds"].numpy()

    model = CrowdMultimodalNetwork(num_classes=5, num_numerical_features=len(feature_keys), mode=mode, pretrained_visual=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Organize frame entities by entity_id: list of {frame, bbox}
    entities_data = defaultdict(dict)
    for r in frame_entities:
        eid = r["entity_id"]
        f_num = int(r["frame"])
        bbox = (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]))
        entities_data[eid][f_num] = {
            "bbox": bbox,
            "entity_type": r["entity_type"]
        }

    # Predict Behaviours per Entity
    entity_predictions = {}
    entity_summary = Counter()

    for eid, frame_map in entities_data.items():
        all_frames = sorted(frame_map.keys())
        first_f, last_f = all_frames[0], all_frames[-1]
        span_total = last_f - first_f + 1

        if span_total < min_span:
            for f in all_frames:
                entity_predictions[(eid, f)] = ("insufficient_evidence", 0.0)
            entity_summary["insufficient_evidence"] += 1
            continue

        window_preds = []
        for s_frame in range(first_f, last_f - min_span + 1, step_frames):
            sampled_frames = [s_frame + t * step_frames for t in range(4)]
            mask_flags = [1.0 if fn in frame_map else 0.0 for fn in sampled_frames]

            if sum(mask_flags) < 3:
                continue

            m_tensor = torch.tensor([mask_flags], dtype=torch.float32, device=device)

            # Visual tensor [1, 4, 3, 160, 160]
            v_tensor = torch.zeros((1, 4, 3, 160, 160), dtype=torch.float32, device=device)
            if mode != "numerical_only":
                for t, fn in enumerate(sampled_frames):
                    if mask_flags[t] > 0.5 and fn in frames_dict:
                        img = frames_dict[fn]
                        bbox = frame_map[fn]["bbox"]
                        patch = extract_patch_from_frame(img, bbox, target_size=(160, 160))
                        rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
                        v_tensor[0, t] = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0

            # Numerical tensor [1, 4, 21]
            n_tensor = torch.zeros((1, 4, len(feature_keys)), dtype=torch.float32, device=device)
            if mode != "visual_only":
                for t, fn in enumerate(sampled_frames):
                    if mask_flags[t] > 0.5:
                        raw_r = feat_lookup.get((eid, fn), {})
                        raw_v = []
                        for k in feature_keys:
                            v = float(raw_r.get(k, 0.0) or 0.0)
                            if math.isnan(v) or math.isinf(v):
                                 v = 0.0
                            raw_v.append(v)
                        norm_v = (np.array(raw_v, dtype=np.float32) - norm_means) / norm_stds
                        n_tensor[0, t] = torch.from_numpy(norm_v)

            with torch.no_grad():
                v_in = v_tensor if mode != "numerical_only" else None
                n_in = n_tensor if mode != "visual_only" else None
                logits = model(v_in, n_in, m_tensor)

                if log_prior_tensor is not None:
                    adj_logits = logits - tau_val * log_prior_tensor
                else:
                    adj_logits = logits

                probs = torch.softmax(adj_logits, dim=1)[0].cpu().numpy()
                cid = int(np.argmax(probs))
                conf = float(probs[cid])
                window_preds.append((CLASS_NAMES[cid], conf))

        if window_preds:
            pred_classes = [wp[0] for wp in window_preds]
            best_cls = Counter(pred_classes).most_common(1)[0][0]
            avg_conf = float(np.mean([wp[1] for wp in window_preds if wp[0] == best_cls]))
            for f in all_frames:
                entity_predictions[(eid, f)] = (best_cls, avg_conf)
            entity_summary[best_cls] += 1
        else:
            for f in all_frames:
                entity_predictions[(eid, f)] = ("insufficient_evidence", 0.0)
            entity_summary["insufficient_evidence"] += 1

    print(f"  Predicted behaviours across {len(entity_summary)} entity categories: {dict(entity_summary)}")

    # 5. Render Output Video & Predictions CSV
    print(f"\n[Step 4/4] Rendering Output Annotated Video & Predictions CSV...")
    pred_csv_path = run_dir / "predictions.csv"
    summary_json_path = run_dir / "event_summary.json"
    out_vid_path = run_dir / "annotated_behaviour_video.mp4"

    predictions_by_frame = defaultdict(list)
    for r in frame_entities:
        f_num = int(r["frame"])
        eid = r["entity_id"]
        pred_cls, conf = entity_predictions.get((eid, f_num), ("Neutral", 0.5))
        predictions_by_frame[f_num].append({
            "entity_id": eid,
            "entity_type": r.get("entity_type", "crowd_cluster"),
            "predicted_class": pred_cls,
            "confidence": conf,
            "bbox": (int(float(r["x1"])), int(float(r["y1"])), int(float(r["x2"])), int(float(r["y2"])))
        })

    # Write predictions.csv
    with open(pred_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "entity_id", "entity_type", "predicted_class", "confidence", "x1", "y1", "x2", "y2"])
        for f_num in sorted(predictions_by_frame.keys()):
            for item in predictions_by_frame[f_num]:
                b = item["bbox"]
                writer.writerow([f_num, item["entity_id"], item["entity_type"], item["predicted_class"], f"{item['confidence']:.4f}", b[0], b[1], b[2], b[3]])

    # Render video
    if ordered_frame_nums and sample_frame_shape:
        h, w = sample_frame_shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_vid_path), fourcc, source_fps, (w, h))

        for f_num in ordered_frame_nums:
            img = frames_dict[f_num].copy()
            frame_preds = predictions_by_frame.get(f_num, [])
            for item in frame_preds:
                b = item["bbox"]
                cls_name = item["predicted_class"]
                conf = item["confidence"]
                color = CLASS_COLORS.get(cls_name, (0, 255, 0))

                # Draw bounding box
                cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), color, 2)
                # Draw label banner
                lbl_str = f"{item['entity_id']}: {cls_name} ({conf*100:.1f}%)" if conf > 0 else f"{item['entity_id']}: {cls_name}"
                cv2.putText(img, lbl_str, (b[0], max(15, b[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

            # Global status watermark
            cv2.putText(img, f"Frame: {f_num} | Active Entities: {len(frame_preds)}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            writer.write(img)

        writer.release()
        print(f"  Rendered annotated video to {out_vid_path} at {source_fps:.2f} FPS")

    # Write summary JSON
    total_dur = time.time() - t_start
    summary_payload = {
        "input_source": str(input_path),
        "checkpoint": str(args.checkpoint),
        "total_frames_processed": len(ordered_frame_nums),
        "processing_time_seconds": float(total_dur),
        "fps_throughput": float(len(ordered_frame_nums) / max(0.1, total_dur)),
        "detected_behaviour_distribution": dict(entity_summary),
        "calibration": {
            "applied": bool(log_prior_tensor is not None),
            "calibration_file": str(args.calibration) if args.calibration else None,
            "prior_source": calib_meta.get("prior_name") if calib_meta else None,
            "tau": tau_val if log_prior_tensor is not None else 0.0,
            "prior_vector": calib_meta.get("prior_vector") if calib_meta else None
        },
        "fps_metadata": {
            "source_fps": float(source_fps),
            "step_frames": int(step_frames),
            "min_span": int(min_span)
        },
        "outputs": {
            "annotated_video": str(out_vid_path),
            "predictions_csv": str(pred_csv_path)
        }
    }
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("\n" + "=" * 80)
    print("INFERENCE RUN COMPLETE!")
    print(f"Annotated Video:  {out_vid_path}")
    print(f"Predictions CSV:  {pred_csv_path}")
    print(f"Summary JSON:     {summary_json_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
