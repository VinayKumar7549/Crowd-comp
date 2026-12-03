#!/usr/bin/env python3
"""
verify_exact_parity_fix.py
==========================
Tests exact parity between training dataset inputs (entities/{eid}/) and a
parity-corrected Stage-1 feature & patch extractor reading directly from
stage1_pipeline CSVs (person_tracking, person_clusters, person_motion_features,
cluster_spatiotemporal_features, frame_entities) + raw frames.
Also inspects the 1 Video-3 entity with span>=16 but insufficient_evidence.
"""

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(".").resolve()))
import cv2
import numpy as np
import torch

from multimodal_network import CrowdMultimodalNetwork
import predict_video as pv

OUT_DIR = Path("experiments/final_inference_reliability")


def safe_float(val, default=0.0):
    try:
        v = float(val)
        return default if (math.isnan(v) or math.isinf(v)) else v
    except (TypeError, ValueError):
        return default


def safe_int(val, default=-1):
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def extract_patch_exact_parity(img, bbox, target_size=(160, 160), pad_frac=0.10):
    h_img, w_img = img.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = pad_frac * bw
    py = pad_frac * bh
    x1p = max(0, int(round(x1 - px)))
    y1p = max(0, int(round(y1 - py)))
    x2p = min(w_img, int(round(x2 + px)))
    y2p = min(h_img, int(round(y2 + py)))
    if x2p <= x1p or y2p <= y1p:
        return np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
    crop = img[y1p:y2p, x1p:x2p]
    ch, cw = crop.shape[:2]
    if ch == 0 or cw == 0:
        return np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
    tw, th = target_size
    scale = min(tw / float(cw), th / float(ch))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((th, tw, 3), dtype=np.uint8)
    ox = (tw - nw) // 2
    oy = (th - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas


def build_exact_entity_features_from_stage1(stage1_dir: Path, frame_entities: list[dict]) -> dict[tuple[str, int], dict]:
    """Replicates export_annotated_entities.py lines 572-740 identically from Stage 1 CSVs."""
    pt_by_ft = {}
    with open(stage1_dir / "person_tracking.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pt_by_ft[(int(r["frame"]), int(r["track_id"]))] = r

    cst_by_cf = {}
    cst_p = stage1_dir / "cluster_spatiotemporal_features.csv"
    if cst_p.exists():
        with open(cst_p, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                fn = int(r["frame"])
                cid = safe_int(r.get("persistent_cluster_id", -1), -1)
                if cid != -1:
                    cst_by_cf[(cid, fn)] = r

    pm_by_tf = {}
    pm_p = stage1_dir / "person_motion_features.csv"
    if pm_p.exists():
        with open(pm_p, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                fn = int(r["frame"])
                tid = safe_int(r.get("track_id", -1), -1)
                if tid != -1:
                    pm_by_tf[(tid, fn)] = r

    # Group frame_entities by entity_id in chronological order (needed for small_group prev_obs_feat deltas)
    by_eid = defaultdict(list)
    for r in frame_entities:
        by_eid[r["entity_id"]].append(r)

    lookup = {}
    for eid, erows in by_eid.items():
        erows.sort(key=lambda r: int(r["frame"]))
        etype = erows[0]["entity_type"]
        is_cluster = (etype == "crowd_cluster")
        is_person = (etype == "isolated_person")
        # Extract trailing numeric ID
        num_str = "".join(c for c in eid.split("-")[-1] if c.isdigit())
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
                    "centroid_x": safe_float(cst.get("centroid_x", cx)),
                    "centroid_y": safe_float(cst.get("centroid_y", cy)),
                    "velocity_x": safe_float(cst.get("cluster_velocity_x", 0.0)),
                    "velocity_y": safe_float(cst.get("cluster_velocity_y", 0.0)),
                    "speed": safe_float(cst.get("cluster_speed", 0.0)),
                    "acceleration": safe_float(cst.get("cluster_acceleration", 0.0)),
                    "direction": safe_float(cst.get("cluster_direction", 0.0)),
                    "direction_change": safe_float(cst.get("cluster_direction_change", 0.0)),
                    "bbox_width": bw,
                    "bbox_height": bh,
                    "bbox_area": barea,
                    "density": safe_float(cst.get("density", 0.0)),
                    "spatial_dispersion": safe_float(cst.get("spatial_dispersion", 0.0)),
                    "mean_distance_to_centroid": safe_float(cst.get("mean_distance_to_centroid", 0.0)),
                    "max_distance_to_centroid": safe_float(cst.get("max_distance_to_centroid", 0.0)),
                    "mean_individual_speed": safe_float(cst.get("mean_individual_speed", 0.0)),
                    "std_individual_speed": safe_float(cst.get("std_individual_speed", 0.0)),
                    "velocity_dispersion": safe_float(cst.get("velocity_dispersion", 0.0)),
                    "directional_coherence": safe_float(cst.get("directional_coherence", 1.0)),
                    "area_change": safe_float(cst.get("area_change", 0.0)),
                    "density_change": safe_float(cst.get("density_change", 0.0)),
                }
            elif is_person:
                pm = pm_by_tf.get((num_id, fn), {})
                spd = safe_float(pm.get("speed", 0.0))
                feat = {
                    "centroid_x": safe_float(pm.get("foot_x", cx)),
                    "centroid_y": safe_float(pm.get("foot_y", cy)),
                    "velocity_x": safe_float(pm.get("velocity_x", 0.0)),
                    "velocity_y": safe_float(pm.get("velocity_y", 0.0)),
                    "speed": spd,
                    "acceleration": safe_float(pm.get("acceleration", 0.0)),
                    "direction": safe_float(pm.get("direction", 0.0)),
                    "direction_change": safe_float(pm.get("direction_change", 0.0)),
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
            else:  # small_group (dyad)
                m_tids = [int(m) for m in fe_row["member_track_ids"].split(",") if m.strip()]
                speeds, vels, dists = [], [], []
                c_cx, c_cy = cx, cy
                for m_tid in m_tids:
                    pm_rec = pm_by_tf.get((m_tid, fn), {})
                    pt_rec = pt_by_ft.get((fn, m_tid), {})
                    speeds.append(safe_float(pm_rec.get("speed", 0.0)))
                    vels.append((safe_float(pm_rec.get("velocity_x", 0.0)), safe_float(pm_rec.get("velocity_y", 0.0))))
                    fx = safe_float(pt_rec.get("foot_x", (safe_float(pt_rec.get("x1")) + safe_float(pt_rec.get("x2"))) / 2.0))
                    fy = safe_float(pt_rec.get("foot_y", safe_float(pt_rec.get("y2"))))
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


def main():
    # 1. Inspect the 1 Video-3 span>=16 entity that got insufficient_evidence
    sm_dir = Path("inference_output/calibrated_smoke_test/run_20261124_214513")
    inf_fe = list(csv.DictReader(open(sm_dir / "stage1_pipeline/frame_entities.csv", encoding="utf-8")))
    inf_el = list(csv.DictReader(open(sm_dir / "stage1_pipeline/entity_lifetimes.csv", encoding="utf-8")))
    inf_pr = {r["entity_id"]: r["predicted_class"] for r in csv.DictReader(open(sm_dir / "predictions.csv", encoding="utf-8"))}

    by_eid = defaultdict(set)
    for r in inf_fe:
        by_eid[r["entity_id"]].add(int(r["frame"]))

    for el in inf_el:
        eid = el["entity_id"]
        f0, f1 = int(el["first_frame"]), int(el["last_frame"])
        span = f1 - f0 + 1
        if span >= 16 and inf_pr.get(eid) == "insufficient_evidence":
            obs_set = sorted(by_eid[eid])
            wins_curr = [([s+t*5 for t in range(4)], sum(1 for k in range(4) if s+k*5 in by_eid[eid]))
                         for s in range(f0, f1 - 16 + 1, 5)]
            wins_fixed = [([s+t*5 for t in range(4)], sum(1 for k in range(4) if s+k*5 in by_eid[eid]))
                          for s in range(f0, f1 - 16 + 2, 5)]
            wins_any_start = [([s+t*5 for t in range(4)], sum(1 for k in range(4) if s+k*5 in by_eid[eid]))
                              for s in range(f0, f1 - 16 + 2) if sum(1 for k in range(4) if s+k*5 in by_eid[eid]) >= 3]
            print(f"Span>=16 Insufficient Entity in V03: {eid} ({el['entity_type']}), first={f0}, last={f1}, span={span}, obs={obs_set}")
            print(f"  Current windows (step=5, last-16+1): {wins_curr}")
            print(f"  +2 boundary windows (step=5, last-16+2): {wins_fixed}")
            print(f"  Any valid anchor offsets (step=1): {wins_any_start[:5]} (count={len(wins_any_start)})")

    # 2. Verify exact parity fix on the 6 V02 clips
    v2_dir = Path("outputs/Frame/2")
    fe_rows = list(csv.DictReader(open(v2_dir / "frame_entities.csv", encoding="utf-8")))
    exact_lookup = build_exact_entity_features_from_stage1(v2_dir, fe_rows)

    norm_stats = torch.load("final_dataset/train_norm_stats.pt", map_location="cpu", weights_only=True)
    feature_keys = list(norm_stats["feature_keys"])
    means = norm_stats["means"].numpy()
    stds = norm_stats["stds"].numpy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load("models/best_multimodal_balanced_fusion_fps5_t4_step5.pt", map_location=device, weights_only=True)
    model = CrowdMultimodalNetwork(num_classes=5, num_numerical_features=21, mode="fusion", pretrained_visual=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    calib = json.load(open("experiments/balanced_fusion_v2/selected_calibration.json", encoding="utf-8"))
    tau = float(calib["tau"])
    log_prior = torch.tensor(np.log(np.array(calib["prior_vector"], dtype=np.float32) + 1e-12), device=device)

    raw_dir = Path("datasets/Frame/Frame/2")
    raw_imgs = {int("".join(c for c in p.stem if c.isdigit())): p for p in raw_dir.iterdir() if p.suffix.lower() in {".jpg", ".png"}}

    prev_report = json.load(open(OUT_DIR / "phase1_investigation_report.json", encoding="utf-8"))
    v2_clips_map = {r["clip_id"]: r for r in csv.DictReader(open("final_dataset/supervised_clips_manifest.csv", encoding="utf-8")) if r["video_id"] == "V02"}

    fixed_parity = []
    for item in prev_report["parity_audit"]:
        clip = v2_clips_map[item["clip_id"]]
        eid = clip["entity_id"]
        sframes = json.loads(clip["sampled_frames"])
        mask = json.loads(clip["observed_mask"])
        feat_csv = {int(r["frame"]): r for r in csv.DictReader(open(f"entities/{eid}/features.csv", encoding="utf-8"))}

        v_tr = torch.zeros((1, 4, 3, 160, 160), dtype=torch.float32, device=device)
        n_tr = torch.zeros((1, 4, 21), dtype=torch.float32, device=device)
        v_fx = torch.zeros((1, 4, 3, 160, 160), dtype=torch.float32, device=device)
        n_fx = torch.zeros((1, 4, 21), dtype=torch.float32, device=device)
        m_t = torch.tensor([mask], dtype=torch.float32, device=device)

        for t, fn in enumerate(sframes):
            if mask[t] > 0.5:
                bgr_tr = cv2.imread(f"entities/{eid}/patches/{eid}_f{fn:04d}.jpg")
                v_tr[0, t] = torch.from_numpy(cv2.cvtColor(bgr_tr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)).float() / 255.0

                row_tr = feat_csv[fn]
                arr_tr = np.array([float(row_tr.get(k, 0.0) or 0.0) for k in feature_keys], dtype=np.float32)
                n_tr[0, t] = torch.from_numpy((arr_tr - means) / stds)

                raw_bgr = cv2.imread(str(raw_imgs[fn]))
                bbox = (float(row_tr["bbox_x1"]), float(row_tr["bbox_y1"]), float(row_tr["bbox_x2"]), float(row_tr["bbox_y2"]))
                patch_fx = extract_patch_exact_parity(raw_bgr, bbox, (160, 160), 0.10)
                v_fx[0, t] = torch.from_numpy(cv2.cvtColor(patch_fx, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)).float() / 255.0

                row_fx = exact_lookup[(eid, fn)]
                arr_fx = np.array([float(row_fx[k]) for k in feature_keys], dtype=np.float32)
                n_fx[0, t] = torch.from_numpy((arr_fx - means) / stds)

        with torch.no_grad():
            z_tr = model(v_tr, n_tr, m_t) - tau * log_prior
            z_fx = model(v_fx, n_fx, m_t) - tau * log_prior
            p_tr = torch.softmax(z_tr, dim=1)[0].cpu().numpy()
            p_fx = torch.softmax(z_fx, dim=1)[0].cpu().numpy()

        cls_names = ["Neutral", "Panic", "Fight", "Congestion", "Abnormal"]
        n_linf = float((n_tr - n_fx).abs().max().item())
        v_linf = float((v_tr - v_fx).abs().max().item())
        z_linf = float((z_tr - z_fx).abs().max().item())
        c_tr = cls_names[int(np.argmax(p_tr))]
        c_fx = cls_names[int(np.argmax(p_fx))]
        print(f"[FIXED PARITY {eid} ({clip['entity_type']})]: Num_Linf={n_linf:.6f}, Vis_Linf={v_linf:.4f} (JPEG Q=95 delta), Logit_Linf={z_linf:.4f} | Train={c_tr}({np.max(p_tr):.3f}) vs FixedPV={c_fx}({np.max(p_fx):.3f})")
        fixed_parity.append({
            "clip_id": clip["clip_id"],
            "entity_type": clip["entity_type"],
            "num_linf_after_fix": n_linf,
            "vis_linf_after_fix": v_linf,
            "logit_linf_after_fix": z_linf,
            "pred_train": f"{c_tr} ({np.max(p_tr):.3f})",
            "pred_fixed_pv": f"{c_fx} ({np.max(p_fx):.3f})",
        })

    with open(OUT_DIR / "parity_fix_verification.json", "w", encoding="utf-8") as f:
        json.dump(fixed_parity, f, indent=2)


if __name__ == "__main__":
    main()
