#!/usr/bin/env python3
"""
predict_video.py
================
End-to-End Crowd Behaviour Video Inference Pipeline.

Supports three explicit inference modes:
  1. 'causal_reliable' (Recommended Default):
     - Exact training/inference visual (pad=0.10, INTER_AREA) and 21-feature
       numerical parity across crowd_cluster, small_group, and isolated_person.
     - Strictly causal frame-by-frame time-local sliding windows
       [t-3*step, t-2*step, t-step, t] (>=3/4 observed; no future backfilling).
     - Validation-selected within-entity causal EMA (alpha=0.4) + conservative
       Policy C alert gate (top>=0.65, margin>=0.20) with explicit 'Uncertain'
       status (never forcing uncertain non-Neutral predictions into Neutral).
     - Distinguishes 'Observing...' (<16 frames elapsed) from completed or
       stale 'Insufficient data' (>10 frames without a valid window).
  2. 'causal_raw':
     - Same exact preprocessing parity + causal time-local windows, outputting
       unsmoothed window argmax without Policy C / EMA filtering.
  3. 'legacy':
     - Preserves the original whole-lifetime retrospective behaviour for exact
       reproducibility of baseline artifacts.
"""

import csv
import json
import math
import time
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
    "Neutral": (0, 190, 0),              # Crisp Green
    "Panic": (0, 140, 255),              # Orange
    "Fight": (0, 0, 220),                # Red
    "Congestion": (0, 215, 235),         # Yellow
    "Abnormal": (200, 0, 200),           # Magenta
    "Uncertain": (155, 155, 155),        # Subtle Gray
    "observing": (155, 155, 155),        # Subtle Gray
    "insufficient_evidence": (140, 140, 140),
}

DEFAULT_CHECKPOINT = "models/best_multimodal_balanced_fusion_fps5_t4_step5.pt"
DEFAULT_CALIBRATION = "experiments/balanced_fusion_v2/selected_calibration.json"


def infer_model_type_from_state_dict(state_dict: dict) -> str:
    """Auto-detects model architecture from checkpoint state_dict keys."""
    keys = list(state_dict.keys())
    if any(k.startswith("num_classifier.") for k in keys):
        return "step6c_adaptive_x3d"
    if any(k.startswith("adaptive_fusion.") for k in keys):
        return "step3_adaptive_x3d"
    if any(k.startswith("visual_branch.stem_and_stages.") or k.startswith("visual_branch.visual_proj.") for k in keys):
        return "step2_x3d"
    return "mobilenet"


def load_behaviour_model(
    ckpt_path: str,
    model_type: str,
    num_numerical_features: int,
    mode: str,
    device: torch.device,
) -> tuple[torch.nn.Module, str, dict]:
    """Loads Candidate B/MobileNetV3, Step 2 X3D-XS, Step 3-5 Adaptive GMU, or Step 6C model."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    resolved_type = infer_model_type_from_state_dict(sd) if model_type == "auto" else model_type

    if resolved_type == "mobilenet":
        model = CrowdMultimodalNetwork(
            num_classes=5,
            num_numerical_features=num_numerical_features,
            mode=mode,
            pretrained_visual=False,
        ).to(device)
    elif resolved_type == "step2_x3d":
        from experiments.step2_3dcnn_backbone.model_step2_3dcnn import CrowdMultimodalX3DXS
        model = CrowdMultimodalX3DXS(
            num_classes=5,
            num_numerical_features=num_numerical_features,
            pretrained_visual=False,
        ).to(device)
    elif resolved_type == "step3_adaptive_x3d":
        from experiments.step3_adaptive_fusion.model_step3_adaptive import CrowdMultimodalAdaptiveX3DXS
        model = CrowdMultimodalAdaptiveX3DXS(
            num_classes=5,
            num_numerical_features=num_numerical_features,
            pretrained_visual=False,
        ).to(device)
    elif resolved_type == "step6c_adaptive_x3d":
        from experiments.step6c_feature_v2.model_step6c import CrowdMultimodalStep6C
        model = CrowdMultimodalStep6C(
            num_classes=5,
            num_numerical_features=num_numerical_features,
            pretrained_visual=False,
        ).to(device)
    else:
        raise ValueError(f"Unsupported model_type: {resolved_type}")

    model.load_state_dict(sd)
    model.eval()
    return model, resolved_type, ckpt


def parse_calibration_file(calib_path: str, device: torch.device) -> tuple[torch.Tensor | None, float, float, float, str]:
    """
    Loads prior calibration JSON. Supports:
      - Standard logit subtraction (Candidate B): logits / T - tau * log(prior)
      - Step 3/5/6 empirical prior addition:     logits / T + tau * log(prior)
    Returns (log_prior_tensor, tau, sign, temperature, description).
    """
    if not calib_path or calib_path.lower() == "none":
        return None, 0.0, -1.0, 1.0, "raw_argmax (tau=0.0, T=1.0)"
    p = Path(calib_path)
    if not p.exists():
        return None, 0.0, -1.0, 1.0, "raw_argmax (file missing, tau=0.0, T=1.0)"

    with open(p, "r", encoding="utf-8") as f:
        meta = json.load(f)

    temp = float(meta.get("temperature", 1.0))
    if temp <= 0.0:
        temp = 1.0

    if "val_empirical_prior" in meta and "selected_tau" in meta and "prior_vector" not in meta:
        tau = float(meta["selected_tau"])
        pvec = np.array(meta["val_empirical_prior"], dtype=np.float32)
        sign = 1.0
        temp_str = f" / {temp:.3f}" if abs(temp - 1.0) > 1e-4 else ""
        formula = f"logits{temp_str} + {tau:.2f} * log(val_empirical_prior)"
    else:
        tau = float(meta.get("tau", meta.get("selected_tau", 0.0)))
        pvec = np.array(meta.get("prior_vector", meta.get("class_priors", [0.2] * 5)), dtype=np.float32)
        sign = 1.0 if meta.get("adjustment_sign", "subtract") == "add" else -1.0
        op = "+" if sign > 0 else "-"
        temp_str = f" / {temp:.3f}" if abs(temp - 1.0) > 1e-4 else ""
        formula = f"logits{temp_str} {op} {tau:.2f} * log({meta.get('prior_name', 'prior')})"

    log_prior = torch.tensor(np.log(pvec + 1e-12), dtype=torch.float32, device=device)
    return log_prior, tau, sign, temp, formula


def _safe_float(val, default: float = 0.0) -> float:
    try:
        v = float(val)
        return default if (math.isnan(v) or math.isinf(v)) else v
    except (TypeError, ValueError):
        return default


def _safe_int(val, default: int = -1) -> int:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def extract_patch_from_frame(
    img: np.ndarray,
    bbox: tuple[float, float, float, float],
    target_size: tuple[int, int] = (160, 160),
    pad_frac: float = 0.10,
    interpolation: int = cv2.INTER_AREA,
    context_scale: float = 0.0,
) -> np.ndarray:
    """Extracts either square context crop (context_scale>0) or tight letterboxed patch."""
    h_img, w_img = img.shape[:2]
    bx1, by1, bx2, by2 = bbox
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)

    if context_scale > 0.0:
        cx = 0.5 * (bx1 + bx2)
        cy = 0.5 * (by1 + by2)
        side = max(4.0, max(bw, bh)) * float(context_scale)
        if side >= min(w_img, h_img):
            sw_c = min(float(w_img), side)
            sh_c = min(float(h_img), side)
            ax1 = max(0, min(w_img - int(round(sw_c)), int(round(cx - sw_c * 0.5))))
            ay1 = max(0, min(h_img - int(round(sh_c)), int(round(cy - sh_c * 0.5))))
            ax2 = min(w_img, ax1 + max(4, int(round(sw_c))))
            ay2 = min(h_img, ay1 + max(4, int(round(sh_c))))
        else:
            s_int = max(8, int(round(side)))
            ax1 = max(0, min(w_img - s_int, int(round(cx - s_int * 0.5))))
            ay1 = max(0, min(h_img - s_int, int(round(cy - s_int * 0.5))))
            ax2 = ax1 + s_int
            ay2 = ay1 + s_int
        crop = img[ay1:ay2, ax1:ax2]
        if crop.size == 0:
            return np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
        return cv2.resize(crop, target_size, interpolation=interpolation)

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
    scale = min(tw / float(cw), th / float(ch))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))

    resized = cv2.resize(crop, (nw, nh), interpolation=interpolation)
    canvas = np.zeros((th, tw, 3), dtype=np.uint8)
    ox = (tw - nw) // 2
    oy = (th - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas


def run_stage1_inference(
    input_path: str,
    output_dir: Path,
    conf: float = 0.15,
    device_str: str = "auto",
    start_frame: int = 1,
    max_frames: int | None = None,
    fps_arg: float = 25.0,
) -> Path:
    """Executes Stage 1 detection, tracking, grouping, and spatiotemporal CSV export."""
    print(f"\n[Step 1/4] Running Stage 1 Detection & Tracking on {input_path} (start={start_frame}, max={max_frames})...")
    stage1_out = output_dir / "stage1_pipeline"
    stage1_out.mkdir(parents=True, exist_ok=True)

    rp.run_pipeline(
        input_path=input_path,
        output_path=str(stage1_out / "stage1_video.mp4"),
        device_arg=device_str,
        conf=conf,
        start_frame=start_frame,
        max_frames=max_frames,
        fps_arg=fps_arg,
        save_features=True,
    )
    print(f"  Stage 1 completed. Features saved to {stage1_out}")
    return stage1_out


def run_entity_construction(stage1_dir: Path) -> list[dict]:
    """Builds canonical frame entities and entity lifetimes."""
    print("\n[Step 2/4] Constructing Canonical Entities & Temporal Trajectories...")
    canon_data = bad.load_canonical_data(stage1_dir)
    frame_entities = bad.extract_frame_entities(stage1_dir, "V_INF", canon_data)
    entity_lifetimes = bad.compute_entity_lifetimes(frame_entities, "V_INF")
    bad.save_annotation_dataset(frame_entities, entity_lifetimes, stage1_dir)
    print(f"  Constructed {len(entity_lifetimes)} canonical entities across {len(frame_entities)} frame-instances.")
    return frame_entities


def load_legacy_features_lookup(stage1_dir: Path) -> dict:
    """Legacy Stage 1 CSV lookup preserved solely for '--inference_mode legacy'."""
    lookup = {}
    cst_path = stage1_dir / "cluster_spatiotemporal_features.csv"
    if cst_path.exists():
        with open(cst_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                f_num = int(r["frame"])
                g_type = r.get("group_type", "")
                pid = r.get("persistent_id", "") or r.get("persistent_cluster_id", r.get("group_id", ""))
                eid = f"V_INF-SG{int(pid):03d}" if ("small" in g_type.lower() or "sg" in g_type.lower()) else f"V_INF-C{int(pid):03d}"
                lookup[(eid, f_num)] = r
    pm_path = stage1_dir / "person_motion_features.csv"
    if pm_path.exists():
        with open(pm_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                lookup[(f"V_INF-P{int(r['track_id']):03d}", int(r["frame"]))] = r
    return lookup


def build_exact_entity_features_lookup(stage1_dir: Path, frame_entities: list[dict]) -> dict[tuple[str, int], dict]:
    """
    Constructs all 21 numerical features identically to export_annotated_entities.py
    across crowd_cluster, isolated_person, and small_group entities.
    """
    pt_by_ft = {}
    pt_path = stage1_dir / "person_tracking.csv"
    if pt_path.exists():
        with open(pt_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                pt_by_ft[(int(r["frame"]), int(r["track_id"]))] = r

    cst_by_cf = {}
    cst_path = stage1_dir / "cluster_spatiotemporal_features.csv"
    if cst_path.exists():
        with open(cst_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cid = _safe_int(r.get("persistent_cluster_id", -1), -1)
                if cid != -1:
                    cst_by_cf[(cid, int(r["frame"]))] = r

    pm_by_tf = {}
    pm_path = stage1_dir / "person_motion_features.csv"
    if pm_path.exists():
        with open(pm_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                tid = _safe_int(r.get("track_id", -1), -1)
                if tid != -1:
                    pm_by_tf[(tid, int(r["frame"]))] = r

    by_eid = defaultdict(list)
    for r in frame_entities:
        by_eid[r["entity_id"]].append(r)

    lookup = {}
    for eid, erows in by_eid.items():
        erows.sort(key=lambda r: int(r["frame"]))
        etype = erows[0]["entity_type"]
        is_cluster = (etype == "crowd_cluster")
        is_person = (etype == "isolated_person")
        num_str = "".join(ch for ch in eid.split("-")[-1] if ch.isdigit())
        num_id = int(num_str) if num_str else -1

        prev_obs = None
        for fe_row in erows:
            fn = int(fe_row["frame"])
            bw = float(fe_row["x2"]) - float(fe_row["x1"])
            bh = float(fe_row["y2"]) - float(fe_row["y1"])
            cx = (float(fe_row["x1"]) + float(fe_row["x2"])) / 2.0
            cy = (float(fe_row["y1"]) + float(fe_row["y2"])) / 2.0
            barea = bw * bh

            if is_cluster:
                cst = cst_by_cf.get((num_id, fn), {})
                feat = {
                    "centroid_x": _safe_float(cst.get("centroid_x", cx)),
                    "centroid_y": _safe_float(cst.get("centroid_y", cy)),
                    "velocity_x": _safe_float(cst.get("cluster_velocity_x", 0.0)),
                    "velocity_y": _safe_float(cst.get("cluster_velocity_y", 0.0)),
                    "speed": _safe_float(cst.get("cluster_speed", 0.0)),
                    "acceleration": _safe_float(cst.get("cluster_acceleration", 0.0)),
                    "direction": _safe_float(cst.get("cluster_direction", 0.0)),
                    "direction_change": _safe_float(cst.get("cluster_direction_change", 0.0)),
                    "bbox_width": bw,
                    "bbox_height": bh,
                    "bbox_area": barea,
                    "density": _safe_float(cst.get("density", 0.0)),
                    "spatial_dispersion": _safe_float(cst.get("spatial_dispersion", 0.0)),
                    "mean_distance_to_centroid": _safe_float(cst.get("mean_distance_to_centroid", 0.0)),
                    "max_distance_to_centroid": _safe_float(cst.get("max_distance_to_centroid", 0.0)),
                    "mean_individual_speed": _safe_float(cst.get("mean_individual_speed", 0.0)),
                    "std_individual_speed": _safe_float(cst.get("std_individual_speed", 0.0)),
                    "velocity_dispersion": _safe_float(cst.get("velocity_dispersion", 0.0)),
                    "directional_coherence": _safe_float(cst.get("directional_coherence", 1.0)),
                    "area_change": _safe_float(cst.get("area_change", 0.0)),
                    "density_change": _safe_float(cst.get("density_change", 0.0)),
                }
            elif is_person:
                pm = pm_by_tf.get((num_id, fn), {})
                spd = _safe_float(pm.get("speed", 0.0))
                feat = {
                    "centroid_x": _safe_float(pm.get("foot_x", cx)),
                    "centroid_y": _safe_float(pm.get("foot_y", cy)),
                    "velocity_x": _safe_float(pm.get("velocity_x", 0.0)),
                    "velocity_y": _safe_float(pm.get("velocity_y", 0.0)),
                    "speed": spd,
                    "acceleration": _safe_float(pm.get("acceleration", 0.0)),
                    "direction": _safe_float(pm.get("direction", 0.0)),
                    "direction_change": _safe_float(pm.get("direction_change", 0.0)),
                    "bbox_width": bw,
                    "bbox_height": bh,
                    "bbox_area": barea,
                    "density": 1.0 / max(1.0, barea),
                    "spatial_dispersion": 0.0,
                    "mean_distance_to_centroid": 0.0,
                    "max_distance_to_centroid": 0.0,
                    "mean_individual_speed": spd,
                    "std_individual_speed": 0.0,
                    "velocity_dispersion": 0.0,
                    "directional_coherence": 1.0,
                    "area_change": 0.0,
                    "density_change": 0.0,
                }
            else:
                # small_group (dyad)
                m_tids = [int(m) for m in fe_row["member_track_ids"].split(",") if m.strip()]
                speeds, vels, dists = [], [], []
                c_cx, c_cy = cx, cy
                for m_tid in m_tids:
                    pm_rec = pm_by_tf.get((m_tid, fn), {})
                    pt_rec = pt_by_ft.get((fn, m_tid), {})
                    speeds.append(_safe_float(pm_rec.get("speed", 0.0)))
                    vels.append((_safe_float(pm_rec.get("velocity_x", 0.0)), _safe_float(pm_rec.get("velocity_y", 0.0))))
                    fx = _safe_float(pt_rec.get("foot_x", (_safe_float(pt_rec.get("x1")) + _safe_float(pt_rec.get("x2"))) / 2.0))
                    fy = _safe_float(pt_rec.get("foot_y", _safe_float(pt_rec.get("y2"))))
                    dists.append(math.sqrt((fx - c_cx) ** 2 + (fy - c_cy) ** 2))

                spd = float(np.mean(speeds)) if speeds else 0.0
                std_indiv_spd = float(np.std(speeds)) if len(speeds) > 1 else 0.0
                if len(vels) == 2:
                    vx = (vels[0][0] + vels[1][0]) / 2.0
                    vy = (vels[0][1] + vels[1][1]) / 2.0
                    n0 = math.sqrt(vels[0][0] ** 2 + vels[0][1] ** 2)
                    n1 = math.sqrt(vels[1][0] ** 2 + vels[1][1] ** 2)
                    dir_coh = float(np.clip((vels[0][0] * vels[1][0] + vels[0][1] * vels[1][1]) / (n0 * n1), -1.0, 1.0)) if n0 > 0.1 and n1 > 0.1 else 1.0
                else:
                    vx, vy, dir_coh = 0.0, 0.0, 1.0

                density = len(m_tids) / max(1.0, barea)
                dispersion = bw / 4.0
                mean_dist = float(np.mean(dists)) if dists else 0.0
                max_dist = float(np.max(dists)) if dists else 0.0
                if prev_obs is not None:
                    acc = spd - prev_obs["speed"]
                    direction = math.atan2(vy, vx)
                    dir_chg = direction - prev_obs["direction"]
                    area_chg = barea - prev_obs["bbox_area"]
                    density_chg = density - prev_obs["density"]
                else:
                    acc, direction, dir_chg, area_chg, density_chg = 0.0, 0.0, 0.0, 0.0, 0.0

                feat = {
                    "centroid_x": c_cx,
                    "centroid_y": c_cy,
                    "velocity_x": vx,
                    "velocity_y": vy,
                    "speed": spd,
                    "acceleration": acc,
                    "direction": direction,
                    "direction_change": dir_chg,
                    "bbox_width": bw,
                    "bbox_height": bh,
                    "bbox_area": barea,
                    "density": density,
                    "spatial_dispersion": dispersion,
                    "mean_distance_to_centroid": mean_dist,
                    "max_distance_to_centroid": max_dist,
                    "mean_individual_speed": spd,
                    "std_individual_speed": std_indiv_spd,
                    "velocity_dispersion": std_indiv_spd,
                    "directional_coherence": dir_coh,
                    "area_change": area_chg,
                    "density_change": density_chg,
                }
            prev_obs = feat
            lookup[(eid, fn)] = feat
    return lookup


def build_window_tensors(
    sampled_frames: list[int],
    mask_flags: list[float],
    eid: str,
    frame_map: dict,
    frames_dict: dict,
    feat_lookup: dict,
    feature_keys: list[str],
    norm_means: np.ndarray,
    norm_stds: np.ndarray,
    mode: str,
    device: torch.device,
    pad_frac: float,
    interpolation: int,
    patch_cache: dict | None = None,
    context_scale: float = 0.0,
):
    m_tensor = torch.tensor(mask_flags, dtype=torch.float32)
    v_tensor = torch.zeros((4, 3, 160, 160), dtype=torch.float32)
    if mode != "numerical_only":
        for t, fn in enumerate(sampled_frames):
            if mask_flags[t] > 0.5 and fn in frames_dict:
                cache_key = (eid, fn)
                if patch_cache is not None and cache_key in patch_cache:
                    v_tensor[t] = patch_cache[cache_key]
                else:
                    patch = extract_patch_from_frame(
                        frames_dict[fn],
                        frame_map[fn]["bbox"],
                        target_size=(160, 160),
                        pad_frac=pad_frac,
                        interpolation=interpolation,
                        context_scale=context_scale,
                    )
                    rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
                    t_img = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0
                    if patch_cache is not None:
                        patch_cache[cache_key] = t_img
                    v_tensor[t] = t_img

    n_tensor = torch.zeros((4, len(feature_keys)), dtype=torch.float32)
    if mode != "visual_only":
        for t, fn in enumerate(sampled_frames):
            if mask_flags[t] > 0.5:
                raw_r = feat_lookup.get((eid, fn), {})
                raw_v = []
                for k in feature_keys:
                    val = _safe_float(raw_r.get(k, 0.0), 0.0)
                    raw_v.append(val)
                norm_v = (np.array(raw_v, dtype=np.float32) - norm_means) / norm_stds
                n_tensor[t] = torch.from_numpy(norm_v)
    return v_tensor, n_tensor, m_tensor


def evaluate_windows_batched(
    model: torch.nn.Module,
    window_specs: list[dict],
    entities_data: dict,
    frames_dict: dict,
    feat_lookup: dict,
    feature_keys: list[str],
    norm_means: np.ndarray,
    norm_stds: np.ndarray,
    mode: str,
    device: torch.device,
    pad_frac: float,
    interpolation: int,
    resolved_model_type: str,
    batch_size: int = 32,
    context_scale: float = 0.0,
) -> list[np.ndarray]:
    """Evaluates all scheduled sliding windows in GPU mini-batches, returning raw logits per window."""
    if not window_specs:
        return []
    patch_cache = {}
    use_amp = device.type == "cuda" and resolved_model_type in ("step2_x3d", "step3_adaptive_x3d", "step6c_adaptive_x3d")
    bs = max(1, int(batch_size))
    out_logits: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(window_specs), bs):
            chunk = window_specs[start:start + bs]
            v_list, n_list, m_list = [], [], []
            for spec in chunk:
                eid = spec["eid"]
                v_t, n_t, m_t = build_window_tensors(
                    spec["sampled_frames"],
                    spec["mask_flags"],
                    eid,
                    entities_data[eid],
                    frames_dict,
                    feat_lookup,
                    feature_keys,
                    norm_means,
                    norm_stds,
                    mode,
                    device,
                    pad_frac,
                    interpolation,
                    patch_cache=patch_cache,
                    context_scale=context_scale,
                )
                v_list.append(v_t)
                n_list.append(n_t)
                m_list.append(m_t)

            v_b = torch.stack(v_list, dim=0).to(device, non_blocking=True) if mode != "numerical_only" else None
            n_b = torch.stack(n_list, dim=0).to(device, non_blocking=True) if mode != "visual_only" else None
            m_b = torch.stack(m_list, dim=0).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits_b = model(v_b, n_b, m_b).float()
            logits_np = logits_b.cpu().numpy()
            for row_idx in range(len(chunk)):
                out_logits.append(logits_np[row_idx])
    return out_logits


def apply_policy_c_gate(
    probs: np.ndarray,
    alert_min_score: float,
    alert_min_margin: float,
    neutral_min_score: float,
) -> tuple[str, float, float]:
    order = np.argsort(probs)[::-1]
    c1, c2 = int(order[0]), int(order[1])
    p1, p2 = float(probs[c1]), float(probs[c2])
    margin = p1 - p2
    if c1 == 0:
        if p1 >= neutral_min_score:
            return "Neutral", p1, margin
        return "Uncertain", p1, margin
    if p1 >= alert_min_score and margin >= alert_min_margin:
        return CLASS_NAMES[c1], p1, margin
    return "Uncertain", p1, margin


def draw_label_pill(
    img: np.ndarray,
    text: str,
    x: int,
    y_top: int,
    color: tuple[int, int, int],
    font_scale: float = 0.44,
) -> None:
    h_img, w_img = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 4, 3

    rx1 = max(0, min(w_img - tw - 2 * pad_x - 1, x))
    ry2 = y_top - 2
    if ry2 - th - 2 * pad_y < 42:  # keep clear of top status bar
        ry2 = min(h_img - 2, y_top + th + 2 * pad_y + 4)
    ry1 = max(0, ry2 - th - 2 * pad_y)
    rx2 = min(w_img - 1, rx1 + tw + 2 * pad_x)

    overlay = img.copy()
    cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)
    cv2.rectangle(img, (rx1, ry1), (rx2, ry2), color, 1)
    cv2.putText(img, text, (rx1 + pad_x, ry2 - pad_y), font, font_scale, (245, 248, 250), thickness, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description="End-to-End Crowd Behaviour Video Inference Pipeline")
    parser.add_argument("--input", type=str, required=True, help="Input video (.mp4, .avi) or directory of frames")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT, help="Path to trained model checkpoint")
    parser.add_argument("--output_dir", type=str, default="inference_output", help="Directory to save output video & CSV")
    parser.add_argument("--conf", type=float, default=0.15, help="YOLO confidence threshold")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('cuda' or 'cpu')")
    parser.add_argument("--start_frame", type=int, default=1, help="1-based start frame index for streaming")
    parser.add_argument("--max_frames", type=int, default=None, help="Optional maximum frames to process")
    parser.add_argument("--skip_stage1", action="store_true", help="Skip Stage 1 if stage1_pipeline/ exists in output_dir")
    parser.add_argument("--calibration", type=str, default=DEFAULT_CALIBRATION, help="Path to calibration JSON (pass 'none' to disable)")
    parser.add_argument("--input_fps", type=float, default=None, help="Explicit FPS for input source")

    # Temporal sampling & dual-rate fallback flags
    parser.add_argument("--temporal_config", type=str, default="dual_rate_fallback",
                        choices=["dual_rate_fallback", "fps5_t4_step5", "fps12p5_t4_step2"],
                        help="Temporal config: 'dual_rate_fallback' (5 FPS for span>=16, 12.5 FPS for span 7-15), 'fps5_t4_step5', or 'fps12p5_t4_step2'")
    parser.add_argument("--fast_checkpoint", type=str, default="models/best_multimodal_fast_fusion_fps12p5_t4_step2.pt",
                        help="Checkpoint for 12.5 FPS temporal configuration")
    parser.add_argument("--fast_calibration", type=str, default="experiments/fast_temporal_fusion/selected_calibration.json",
                        help="Calibration JSON for 12.5 FPS temporal configuration (pass 'none' for raw tau=0.0)")
    parser.add_argument("--model_type", type=str, default="auto",
                        choices=["auto", "mobilenet", "step2_x3d", "step3_adaptive_x3d", "step6c_adaptive_x3d"],
                        help="Model architecture ('auto' inspects checkpoint keys cleanly)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for GPU window evaluation (1=sequential)")
    parser.add_argument("--feature_schema", type=str, default="auto", choices=["auto", "v1", "v2"],
                        help="Numerical feature schema ('auto' reads checkpoint metadata, defaulting to v1)")
    parser.add_argument("--norm_stats", type=str, default=None, help="Optional override path for feature norm stats .pt")
    parser.add_argument("--visual_context_scale", type=float, default=-1.0,
                        help="Square context crop scale (-1=auto from checkpoint metadata, 0=tight bbox, 1.75=Stage 7 context crop)")

    # Reliability & visualization flags
    parser.add_argument("--inference_mode", type=str, default="causal_reliable",
                        choices=["causal_reliable", "causal_raw", "legacy"],
                        help="causal_reliable (default), causal_raw (no EMA/gate), or legacy (original retrospective)")
    parser.add_argument("--ema_alpha", type=float, default=0.4, help="Causal EMA smoothing factor (0<alpha<=1)")
    parser.add_argument("--alert_threshold", type=float, default=0.65, help="Policy C minimum top score for non-Neutral alert")
    parser.add_argument("--alert_margin", type=float, default=0.20, help="Policy C minimum margin (top1 - top2) for non-Neutral alert")
    parser.add_argument("--neutral_threshold", type=float, default=0.50, help="Minimum Neutral score when Neutral is argmax")
    parser.add_argument("--stale_max_frames", type=int, default=10, help="Expire stale causal prediction after N missed frames")
    parser.add_argument("--debug_overlay", action="store_true", help="Show full entity IDs and confidence scores on boxes")
    args = parser.parse_args()

    resolved_ckpt_banner = args.fast_checkpoint if args.temporal_config == "fps12p5_t4_step2" else args.checkpoint
    print("=" * 80)
    print(f"END-TO-END CROWD BEHAVIOUR VIDEO INFERENCE ({args.inference_mode.upper()})")
    print(f"Input: {args.input} (start={args.start_frame}, max={args.max_frames})")
    print(f"Temporal Config: {args.temporal_config} | Active Checkpoint: {resolved_ckpt_banner}")
    print(f"Model Type: {args.model_type} | Feature Schema: {args.feature_schema} | Batch Size: {args.batch_size}")
    print("=" * 80)

    t_start = time.time()
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input does not exist: {input_path}")

    session_id = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = Path(args.output_dir) / session_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage 1 Detection & Tracking
    fps_init = float(args.input_fps) if (args.input_fps and args.input_fps > 0) else 25.0
    stage1_dir = run_dir / "stage1_pipeline"
    cached_root_stage1 = Path(args.output_dir) / "stage1_pipeline"
    if args.skip_stage1 and cached_root_stage1.exists() and (cached_root_stage1 / "person_tracking.csv").exists():
        if not stage1_dir.exists():
            import shutil
            shutil.copytree(cached_root_stage1, stage1_dir)
        print(f"Skipping Stage 1, using cached features in {cached_root_stage1}")
    elif not args.skip_stage1 or not (stage1_dir / "person_tracking.csv").exists():
        stage1_dir = run_stage1_inference(
            str(input_path),
            run_dir,
            conf=args.conf,
            device_str=args.device,
            start_frame=args.start_frame,
            max_frames=args.max_frames,
            fps_arg=fps_init,
        )
    else:
        print(f"Skipping Stage 1, using existing features in {stage1_dir}")

    # 2. Canonical Entities
    frame_entities = run_entity_construction(stage1_dir)
    if args.inference_mode == "legacy":
        pad_frac = 0.08
        interp_mode = cv2.INTER_LINEAR
    else:
        pad_frac = 0.10
        interp_mode = cv2.INTER_AREA

    # 3. Cache Video Frames for Inference & Rendering
    print("\nCaching video frames for inference...")
    streamer = rp.FrameStreamer(input_path, start_frame=args.start_frame, max_frames=args.max_frames, target_fps=fps_init)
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
    print("\n[Step 3/4] Running Multimodal DNN Behaviour Recognition...")
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    active_ckpt_path = args.fast_checkpoint if args.temporal_config == "fps12p5_t4_step2" else args.checkpoint

    # Peek checkpoint metadata first so feature_schema & norm_stats match training
    ckpt_meta = torch.load(active_ckpt_path, map_location="cpu", weights_only=False)
    resolved_schema = ckpt_meta.get("feature_schema", "v1") if args.feature_schema == "auto" else args.feature_schema
    context_scale = float(ckpt_meta.get("visual_context_scale", 0.0)) if args.visual_context_scale < 0.0 else float(args.visual_context_scale)
    default_ns_path = ckpt_meta.get("norm_stats_path", "final_dataset/train_norm_stats.pt")
    norm_stats_path = args.norm_stats if args.norm_stats else default_ns_path
    norm_stats = torch.load(norm_stats_path, map_location="cpu", weights_only=True)
    norm_means = norm_stats["means"].numpy()
    norm_stds = norm_stats["stds"].numpy()
    default_feature_keys = list(norm_stats["feature_keys"])

    if args.inference_mode == "legacy":
        feat_lookup = load_legacy_features_lookup(stage1_dir)
    elif resolved_schema == "v2":
        from experiments.step6c_feature_v2.build_v2_features import build_v2_entity_features_lookup
        feat_lookup = build_v2_entity_features_lookup(stage1_dir, frame_entities)
    else:
        feat_lookup = build_exact_entity_features_lookup(stage1_dir, frame_entities)

    if args.input_fps is not None and args.input_fps > 0:
        source_fps = float(args.input_fps)
    else:
        source_fps = float(getattr(streamer, "fps", 25.0))
        if source_fps <= 0 or math.isnan(source_fps):
            source_fps = 25.0

    step_5 = max(1, int(round(source_fps / 5.0)))
    min_span_5 = 3 * step_5 + 1
    step_12 = max(1, int(round(source_fps / 12.5)))
    min_span_12 = 3 * step_12 + 1
    if args.temporal_config == "fps12p5_t4_step2":
        step_frames, min_span = step_12, min_span_12
    elif args.temporal_config == "fps5_t4_step5":
        step_frames, min_span = step_5, min_span_5
    else:  # dual_rate_fallback starts emitting at 12.5 FPS span (min_span_12)
        step_frames, min_span = step_12, min_span_12

    print(f"  Source FPS: {source_fps:.2f} | Schema: {resolved_schema} ({len(default_feature_keys)} feats) | Sampling: T=4, step={step_frames}, span={min_span}, pad={pad_frac:.2f}, ctx_scale={context_scale:.2f}")

    # Temporal configuration parameters
    print(f"\n[Temporal Configuration] Active mode: {args.temporal_config.upper()}")
    log_prior_tensor_5, tau_val_5, sign_val_5, temp_val_5, formula_5 = parse_calibration_file(args.calibration, device)
    log_prior_tensor_12, tau_val_12, sign_val_12, temp_val_12, formula_12 = parse_calibration_file(args.fast_calibration, device)
    print(f"  5 FPS Calibration:    {formula_5}")
    print(f"  12.5 FPS Calibration: {formula_12}")

    # Checkpoint loading
    print(f"  Loading model checkpoint from {active_ckpt_path} (model_type={args.model_type}, batch_size={args.batch_size})...")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model, resolved_model_type, active_ckpt = load_behaviour_model(
        active_ckpt_path, args.model_type, len(default_feature_keys), "fusion", device
    )
    mode = active_ckpt.get("mode", "fusion")
    feature_keys = active_ckpt.get("feature_keys", default_feature_keys)
    print(f"  Resolved architecture: {resolved_model_type} (mode={mode}, schema={resolved_schema}, params={sum(p.numel() for p in model.parameters()):,})")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Group entity observations
    entities_data = defaultdict(dict)
    for r in frame_entities:
        eid = r["entity_id"]
        f_num = int(r["frame"])
        mems = set(int(x) for x in r["member_track_ids"].split(",") if x.strip())
        entities_data[eid][f_num] = {
            "bbox": (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])),
            "entity_type": r["entity_type"],
            "members": mems,
        }

    # Inference per Entity (Pass 1: Schedule windows; Pass 2: Batched GPU forward; Pass 3: Causal EMA/Policy C)
    frame_entity_decisions = {}  # (eid, f_num) -> (pred_class, score, raw_class, ema_score)
    window_records = []
    entity_final_summary = Counter()

    def _schedule_rate(elapsed_span: int):
        if args.temporal_config == "dual_rate_fallback":
            if elapsed_span >= min_span_5:
                return step_5, min_span_5, log_prior_tensor_5, tau_val_5, sign_val_5, temp_val_5, "5fps"
            if elapsed_span >= min_span_12:
                return step_12, min_span_12, log_prior_tensor_12, tau_val_12, sign_val_12, temp_val_12, "12.5fps"
            return step_12, min_span_12, log_prior_tensor_12, tau_val_12, sign_val_12, temp_val_12, "observing"
        if args.temporal_config == "fps12p5_t4_step2":
            return step_12, min_span_12, log_prior_tensor_12, tau_val_12, sign_val_12, temp_val_12, "12.5fps"
        return step_5, min_span_5, log_prior_tensor_5, tau_val_5, sign_val_5, temp_val_5, "5fps"

    scheduled_windows = []
    legacy_win_slots = {}   # (eid, s_frame) -> index in scheduled_windows
    causal_win_slots = {}   # (eid, fn) -> (index, cur_step, cur_min_span, cur_log_prior, cur_tau, cur_sign, cur_temp, cur_rate_name)

    for eid, frame_map in sorted(entities_data.items()):
        all_frames = sorted(frame_map.keys())
        first_f, last_f = all_frames[0], all_frames[-1]
        if args.inference_mode == "legacy":
            if (last_f - first_f + 1) >= min_span:
                for s_frame in range(first_f, last_f - min_span + 1, step_frames):
                    sampled_frames = [s_frame + t * step_frames for t in range(4)]
                    mask_flags = [1.0 if fn in frame_map else 0.0 for fn in sampled_frames]
                    if sum(mask_flags) >= 3:
                        legacy_win_slots[(eid, s_frame)] = len(scheduled_windows)
                        scheduled_windows.append({"eid": eid, "sampled_frames": sampled_frames, "mask_flags": mask_flags})
        else:
            for fn in all_frames:
                elapsed_span = fn - first_f + 1
                cur_step, cur_min_span, cur_log_prior, cur_tau, cur_sign, cur_temp, cur_rate_name = _schedule_rate(elapsed_span)
                sampled_frames = [fn - (3 - t) * cur_step for t in range(4)]
                mask_flags = [1.0 if sf in frame_map else 0.0 for sf in sampled_frames]
                if (elapsed_span >= cur_min_span) and (sum(mask_flags) >= 3):
                    causal_win_slots[(eid, fn)] = (
                        len(scheduled_windows), cur_step, cur_min_span,
                        cur_log_prior, cur_tau, cur_sign, cur_temp, cur_rate_name,
                        sampled_frames, mask_flags,
                    )
                    scheduled_windows.append({"eid": eid, "sampled_frames": sampled_frames, "mask_flags": mask_flags})

    raw_logits_all = evaluate_windows_batched(
        model, scheduled_windows, entities_data, frames_dict, feat_lookup,
        feature_keys, norm_means, norm_stds, mode, device, pad_frac, interp_mode,
        resolved_model_type, batch_size=args.batch_size, context_scale=context_scale,
    )

    for eid, frame_map in sorted(entities_data.items()):
        all_frames = sorted(frame_map.keys())
        first_f, last_f = all_frames[0], all_frames[-1]
        etype = frame_map[first_f]["entity_type"]

        if args.inference_mode == "legacy":
            span_total = last_f - first_f + 1
            if span_total < min_span:
                for f in all_frames:
                    frame_entity_decisions[(eid, f)] = ("insufficient_evidence", 0.0, "insufficient_evidence", 0.0)
                entity_final_summary["insufficient_evidence"] += 1
                continue

            window_preds = []
            for s_frame in range(first_f, last_f - min_span + 1, step_frames):
                slot_idx = legacy_win_slots.get((eid, s_frame))
                if slot_idx is None:
                    continue
                sampled_frames = scheduled_windows[slot_idx]["sampled_frames"]
                mask_flags = scheduled_windows[slot_idx]["mask_flags"]
                logits_np = raw_logits_all[slot_idx]
                logits_t = torch.from_numpy(logits_np).to(device).unsqueeze(0)
                adj_logits = (logits_t / temp_val_5) + (sign_val_5 * tau_val_5 * log_prior_tensor_5) if log_prior_tensor_5 is not None else (logits_t / temp_val_5)
                probs = torch.softmax(adj_logits, dim=1)[0].cpu().numpy()
                cid = int(np.argmax(probs))
                window_preds.append((CLASS_NAMES[cid], float(probs[cid])))
                window_records.append({
                    "entity_id": eid, "entity_type": etype,
                    "start_frame": sampled_frames[0], "end_frame": sampled_frames[-1],
                    "sampled_frames": json.dumps(sampled_frames), "observed_mask": json.dumps(mask_flags),
                    "raw_decision": CLASS_NAMES[cid], "final_decision": CLASS_NAMES[cid],
                    "top_score": f"{float(probs[cid]):.4f}", "margin": "0.0000",
                    **{f"logit_{c}": f"{float(logits_np[i]):.4f}" for i, c in enumerate(CLASS_NAMES)},
                    **{f"prob_{c}": f"{float(probs[i]):.4f}" for i, c in enumerate(CLASS_NAMES)},
                })

            if window_preds:
                best_cls = Counter([wp[0] for wp in window_preds]).most_common(1)[0][0]
                avg_conf = float(np.mean([wp[1] for wp in window_preds if wp[0] == best_cls]))
                for f in all_frames:
                    frame_entity_decisions[(eid, f)] = (best_cls, avg_conf, best_cls, avg_conf)
                entity_final_summary[best_cls] += 1
            else:
                for f in all_frames:
                    frame_entity_decisions[(eid, f)] = ("insufficient_evidence", 0.0, "insufficient_evidence", 0.0)
                entity_final_summary["insufficient_evidence"] += 1
            continue

        # CAUSAL TIME-LOCAL MODES ('causal_reliable' or 'causal_raw')
        ema_probs = None
        prev_win_end = None
        prev_anchor_members = None
        last_valid_end = None
        last_decision = None  # (final_cls, score, raw_cls, raw_score)
        ever_classified_classes = []

        for fn in all_frames:
            elapsed_span = fn - first_f + 1
            slot = causal_win_slots.get((eid, fn))
            if slot is not None:
                (slot_idx, cur_step, cur_min_span, cur_log_prior, cur_tau,
                 cur_sign, cur_temp, cur_rate_name, sampled_frames, mask_flags) = slot

                # Reset EMA if temporal gap > (3 * cur_step) or complete membership discontinuity
                curr_members = frame_map[fn]["members"]
                if prev_win_end is not None:
                    gap_reset = (fn - prev_win_end) > (3 * cur_step)
                    mem_disjoint = bool(prev_anchor_members and curr_members and len(prev_anchor_members & curr_members) == 0)
                    if gap_reset or mem_disjoint:
                        ema_probs = None

                logits_np = raw_logits_all[slot_idx]
                logits_t = torch.from_numpy(logits_np).to(device).unsqueeze(0)
                adj_logits = (logits_t / cur_temp) + (cur_sign * cur_tau * cur_log_prior) if cur_log_prior is not None else (logits_t / cur_temp)
                probs = torch.softmax(adj_logits, dim=1)[0].cpu().numpy()

                raw_cid = int(np.argmax(probs))
                raw_cls = CLASS_NAMES[raw_cid]
                raw_score = float(probs[raw_cid])

                if args.inference_mode == "causal_reliable":
                    ema_probs = probs.copy() if ema_probs is None else (args.ema_alpha * probs + (1.0 - args.ema_alpha) * ema_probs)
                    eval_probs = ema_probs
                    final_cls, final_score, margin = apply_policy_c_gate(
                        eval_probs, args.alert_threshold, args.alert_margin, args.neutral_threshold
                    )
                else:
                    eval_probs = probs
                    s_p = np.sort(eval_probs)[::-1]
                    margin = float(s_p[0] - s_p[1])
                    final_cls, final_score = raw_cls, raw_score

                last_decision = (final_cls, final_score, raw_cls, raw_score)
                last_valid_end = fn
                prev_win_end = fn
                prev_anchor_members = curr_members
                ever_classified_classes.append(final_cls)
                frame_entity_decisions[(eid, fn)] = last_decision

                window_records.append({
                    "entity_id": eid,
                    "entity_type": etype,
                    "temporal_rate": cur_rate_name,
                    "start_frame": sampled_frames[0],
                    "end_frame": sampled_frames[-1],
                    "sampled_frames": json.dumps(sampled_frames),
                    "observed_mask": json.dumps(mask_flags),
                    "raw_decision": raw_cls,
                    "final_decision": final_cls,
                    "top_score": f"{final_score:.4f}",
                    "margin": f"{margin:.4f}",
                    **{f"logit_{c}": f"{float(logits_np[i]):.4f}" for i, c in enumerate(CLASS_NAMES)},
                    **{f"prob_{c}": f"{float(eval_probs[i]):.4f}" for i, c in enumerate(CLASS_NAMES)},
                })
            else:
                # No valid window completed at frame fn
                _, cur_min_span, _, _, _, _, _ = _schedule_rate(elapsed_span)
                if last_decision is not None and last_valid_end is not None and (fn - last_valid_end) <= args.stale_max_frames:
                    frame_entity_decisions[(eid, fn)] = last_decision
                else:
                    # Stale expired OR never formed a valid window yet
                    if elapsed_span < cur_min_span:
                        frame_entity_decisions[(eid, fn)] = ("observing", 0.0, "observing", 0.0)
                    else:
                        frame_entity_decisions[(eid, fn)] = ("insufficient_evidence", 0.0, "insufficient_evidence", 0.0)

        if ever_classified_classes:
            non_unc = [c for c in ever_classified_classes if c != "Uncertain"]
            dom_cls = Counter(non_unc).most_common(1)[0][0] if non_unc else "Uncertain"
            entity_final_summary[dom_cls] += 1
        else:
            entity_final_summary["insufficient_evidence"] += 1

    print(f"  Entity final summary ({len(entities_data)} entities): {dict(entity_final_summary)}")
    print(f"  Evaluated valid sliding windows: {len(window_records)} (batch_size={args.batch_size})")

    # 5. Render Annotated Video & Write CSVs/JSON
    print("\n[Step 4/4] Rendering Clean Annotated Video, Per-Frame CSV & Per-Window CSV...")
    pred_csv_path = run_dir / "predictions.csv"
    win_csv_path = run_dir / "per_window_predictions.csv"
    summary_json_path = run_dir / "event_summary.json"
    out_vid_path = run_dir / "annotated_behaviour_video.mp4"

    predictions_by_frame = defaultdict(list)
    frame_status_counts = Counter()
    for r in frame_entities:
        f_num = int(r["frame"])
        eid = r["entity_id"]
        pred_cls, score, raw_cls, raw_score = frame_entity_decisions.get(
            (eid, f_num), ("insufficient_evidence", 0.0, "insufficient_evidence", 0.0)
        )
        frame_status_counts[pred_cls] += 1
        predictions_by_frame[f_num].append({
            "entity_id": eid,
            "entity_type": r.get("entity_type", "crowd_cluster"),
            "predicted_class": pred_cls,
            "score": score,
            "raw_class": raw_cls,
            "raw_score": raw_score,
            "bbox": (int(float(r["x1"])), int(float(r["y1"])), int(float(r["x2"])), int(float(r["y2"]))),
        })

    # Write per-frame predictions.csv
    with open(pred_csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "entity_id", "entity_type", "predicted_class", "score", "raw_class", "raw_score", "x1", "y1", "x2", "y2"])
        for f_num in sorted(predictions_by_frame.keys()):
            for item in predictions_by_frame[f_num]:
                b = item["bbox"]
                w.writerow([
                    f_num, item["entity_id"], item["entity_type"],
                    item["predicted_class"], f"{item['score']:.4f}",
                    item["raw_class"], f"{item['raw_score']:.4f}",
                    b[0], b[1], b[2], b[3],
                ])

    # Write per_window_predictions.csv
    win_fields = [
        "entity_id", "entity_type", "temporal_rate", "start_frame", "end_frame", "sampled_frames", "observed_mask",
        "raw_decision", "final_decision", "top_score", "margin",
    ] + [f"logit_{c}" for c in CLASS_NAMES] + [f"prob_{c}" for c in CLASS_NAMES]
    with open(win_csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=win_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(window_records)

    # Render Clean Academic Overlay Video
    if ordered_frame_nums and sample_frame_shape:
        h, w_img = sample_frame_shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_vid_path), fourcc, source_fps, (w_img, h))

        for seq_idx, f_num in enumerate(ordered_frame_nums):
            img = frames_dict[f_num].copy()
            frame_preds = predictions_by_frame.get(f_num, [])

            if args.inference_mode == "legacy":
                for item in frame_preds:
                    b = item["bbox"]
                    cls_name = item["predicted_class"]
                    conf_v = item["score"]
                    color = CLASS_COLORS.get(cls_name, (0, 200, 0))
                    cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), color, 2)
                    lbl = f"{item['entity_id']}: {cls_name} ({conf_v*100:.1f}%)" if conf_v > 0 else f"{item['entity_id']}: {cls_name}"
                    cv2.putText(img, lbl, (b[0], max(15, b[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
                cv2.putText(img, f"Frame: {f_num} | Active Entities: {len(frame_preds)}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            else:
                n_active = len(frame_preds)
                n_classified = sum(1 for it in frame_preds if it["predicted_class"] in CLASS_NAMES)
                n_obs_unc = n_active - n_classified
                active_alerts = Counter(it["predicted_class"] for it in frame_preds if it["predicted_class"] in ("Panic", "Fight", "Congestion", "Abnormal"))

                # Draw boxes (subtle thin gray for Observing/Insufficient/Uncertain; crisp 2px for classified)
                for item in frame_preds:
                    b = item["bbox"]
                    cls_name = item["predicted_class"]
                    sc = item["score"]
                    color = CLASS_COLORS.get(cls_name, (155, 155, 155))
                    thick = 2 if cls_name in CLASS_NAMES else 1
                    cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), color, thick)

                    if cls_name == "observing":
                        disp_lbl = "Observing..."
                    elif cls_name == "insufficient_evidence":
                        disp_lbl = "Insufficient data"
                    elif cls_name == "Uncertain":
                        disp_lbl = "Uncertain"
                    else:
                        disp_lbl = cls_name if not args.debug_overlay else f"{cls_name} ({sc:.2f})"

                    if args.debug_overlay:
                        short_id = item["entity_id"].replace("V_INF-", "")
                        disp_lbl = f"{short_id}: {disp_lbl}"

                    draw_label_pill(img, disp_lbl, b[0], b[1], color, font_scale=0.40)

                # Unobtrusive dark translucent header bar
                hdr_overlay = img.copy()
                cv2.rectangle(hdr_overlay, (0, 0), (w_img, 34), (15, 20, 28), -1)
                cv2.addWeighted(hdr_overlay, 0.78, img, 0.22, 0, img)

                t_sec = seq_idx / max(1.0, source_fps)
                alert_str = ", ".join(f"{k}:{v}" for k, v in sorted(active_alerts.items())) if active_alerts else "None"
                hud_left = f"Fr {f_num} ({t_sec:.1f}s) | Active:{n_active} | Class:{n_classified} | Obs/Unc:{n_obs_unc}"
                hud_right = f"Alerts: {alert_str}"
                cv2.putText(img, hud_left, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 245), 1, cv2.LINE_AA)
                (rw, _), _ = cv2.getTextSize(hud_right, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                alert_col = (0, 140, 255) if active_alerts else (100, 220, 120)
                cv2.putText(img, hud_right, (max(480, w_img - rw - 14), 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, alert_col, 1, cv2.LINE_AA)

            writer.write(img)

        writer.release()
        print(f"  Rendered annotated video to {out_vid_path} at {source_fps:.2f} FPS")

    total_dur = time.time() - t_start
    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    summary_payload = {
        "input_source": str(input_path),
        "checkpoint": str(active_ckpt_path),
        "model_type": resolved_model_type,
        "feature_schema": resolved_schema,
        "batch_size": int(args.batch_size),
        "inference_mode": args.inference_mode,
        "start_frame": args.start_frame,
        "total_frames_processed": len(ordered_frame_nums),
        "processing_time_seconds": float(total_dur),
        "fps_throughput": float(len(ordered_frame_nums) / max(0.1, total_dur)),
        "peak_vram_mb": round(float(peak_vram_mb), 1),
        "total_canonical_entities": len(entities_data),
        "total_valid_windows_evaluated": len(window_records),
        "detected_entity_summary": dict(entity_final_summary),
        "frame_instance_distribution": dict(frame_status_counts),
        "policy_settings": {
            "ema_alpha": args.ema_alpha if args.inference_mode == "causal_reliable" else None,
            "alert_threshold": args.alert_threshold if args.inference_mode == "causal_reliable" else None,
            "alert_margin": args.alert_margin if args.inference_mode == "causal_reliable" else None,
            "neutral_threshold": args.neutral_threshold if args.inference_mode == "causal_reliable" else None,
            "stale_max_frames": args.stale_max_frames if args.inference_mode != "legacy" else None,
            "patch_padding_ratio": pad_frac,
            "visual_context_scale": context_scale,
        },
        "temporal_config": args.temporal_config,
        "calibration": {
            "applied_5fps": bool(log_prior_tensor_5 is not None),
            "tau_5fps": tau_val_5 if log_prior_tensor_5 is not None else 0.0,
            "formula_5fps": formula_5,
            "applied_12fps": bool(log_prior_tensor_12 is not None),
            "tau_12fps": tau_val_12 if log_prior_tensor_12 is not None else 0.0,
            "formula_12fps": formula_12,
        },
        "fps_metadata": {
            "source_fps": float(source_fps),
            "step_frames": int(step_frames),
            "min_span": int(min_span),
        },
        "outputs": {
            "annotated_video": str(out_vid_path),
            "predictions_csv": str(pred_csv_path),
            "per_window_csv": str(win_csv_path),
        },
    }
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("\n" + "=" * 80)
    print("INFERENCE RUN COMPLETE!")
    print(f"Annotated Video:      {out_vid_path}")
    print(f"Per-Frame CSV:        {pred_csv_path}")
    print(f"Per-Window CSV:       {win_csv_path}")
    print(f"Summary JSON:         {summary_json_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
