#!/usr/bin/env python3
"""
Phase 6C: Shared Versioned Feature Schema V2 (26 Features) + Offline Cache & Norm Stats Builder
===============================================================================================
Fixes small_group (-SG) unit mismatches and adds 5 k-NN / radius=120px neighborhood context
features for ALL 3 entity tiers (including isolated_person).

Exported helper `build_v2_entity_features_lookup(...)` is shared identically by BOTH:
  - Offline V2 cache & dataset loader (experiments/step6c_feature_v2/)
  - Live inference pipeline (predict_video.py --feature_schema v2)
"""

import csv
import json
import math
from pathlib import Path
from collections import defaultdict
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

V2_FEATURE_KEYS = [
    "centroid_x", "centroid_y", "velocity_x", "velocity_y", "speed",
    "acceleration", "direction", "direction_change", "bbox_width", "bbox_height",
    "bbox_area", "density", "spatial_dispersion", "mean_distance_to_centroid",
    "max_distance_to_centroid", "mean_individual_speed", "std_individual_speed",
    "velocity_dispersion", "directional_coherence", "area_change", "density_change",
    # 5 Neighborhood Context Features (radius = 120 px around entity centroid)
    "local_neighbor_count", "local_crowd_density", "local_mean_speed",
    "local_speed_ratio", "local_directional_coherence",
]

NEIGHBOR_RADIUS_PX = 120.0


def _sf(val, default: float = 0.0) -> float:
    try:
        v = float(val)
        return default if (math.isnan(v) or math.isinf(v)) else v
    except (TypeError, ValueError):
        return default


def _si(val, default: int = -1) -> int:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def compute_v2_lookup_core(
    by_eid: dict[str, list[dict]],
    pt_by_frame: dict[int, list[tuple[int, float, float]]],
    pm_by_tf: dict[tuple[int, int], dict],
    cst_by_cf: dict[tuple[int, int], dict] | None = None,
    from_entity_csv: bool = False,
    fps: float = 25.0,
) -> dict[tuple[str, int], dict[str, float]]:
    """
    Core deterministic V2 extractor shared between offline cache building and predict_video.py.
    """
    pt_by_ft = {}
    for fn, items in pt_by_frame.items():
        for tid, fx, fy in items:
            pt_by_ft[(fn, tid)] = (fx, fy)

    lookup: dict[tuple[str, int], dict[str, float]] = {}

    for eid, erows in by_eid.items():
        erows.sort(key=lambda r: int(r["frame"]))
        etype = erows[0]["entity_type"]
        is_cluster = (etype == "crowd_cluster")
        is_person = (etype == "isolated_person")
        num_str = "".join(ch for ch in eid.split("-")[-1] if ch.isdigit())
        num_id = int(num_str) if num_str else -1

        prev_obs = None
        for fe_row in erows:
            if from_entity_csv and _si(fe_row.get("is_observed", 1), 1) != 1:
                continue
            fn = int(fe_row["frame"])
            x1_k = "bbox_x1" if from_entity_csv else "x1"
            y1_k = "bbox_y1" if from_entity_csv else "y1"
            x2_k = "bbox_x2" if from_entity_csv else "x2"
            y2_k = "bbox_y2" if from_entity_csv else "y2"
            bw = max(1.0, _sf(fe_row.get(x2_k)) - _sf(fe_row.get(x1_k)))
            bh = max(1.0, _sf(fe_row.get(y2_k)) - _sf(fe_row.get(y1_k)))
            cx = (_sf(fe_row.get(x1_k)) + _sf(fe_row.get(x2_k))) / 2.0
            cy = (_sf(fe_row.get(y1_k)) + _sf(fe_row.get(y2_k))) / 2.0
            barea = bw * bh
            m_tids = [int(m) for m in fe_row.get("member_track_ids", "").split(",") if m.strip()]

            if is_cluster:
                if from_entity_csv:
                    feat = {k: _sf(fe_row.get(k, 0.0)) for k in V2_FEATURE_KEYS[:21]}
                else:
                    cst = (cst_by_cf or {}).get((num_id, fn), {})
                    feat = {
                        "centroid_x": _sf(cst.get("centroid_x", cx)),
                        "centroid_y": _sf(cst.get("centroid_y", cy)),
                        "velocity_x": _sf(cst.get("cluster_velocity_x", 0.0)),
                        "velocity_y": _sf(cst.get("cluster_velocity_y", 0.0)),
                        "speed": _sf(cst.get("cluster_speed", 0.0)),
                        "acceleration": _sf(cst.get("cluster_acceleration", 0.0)),
                        "direction": _sf(cst.get("cluster_direction", 0.0)),
                        "direction_change": _sf(cst.get("cluster_direction_change", 0.0)),
                        "bbox_width": bw,
                        "bbox_height": bh,
                        "bbox_area": barea,
                        "density": _sf(cst.get("density", 0.0)),
                        "spatial_dispersion": _sf(cst.get("spatial_dispersion", 0.0)),
                        "mean_distance_to_centroid": _sf(cst.get("mean_distance_to_centroid", 0.0)),
                        "max_distance_to_centroid": _sf(cst.get("max_distance_to_centroid", 0.0)),
                        "mean_individual_speed": _sf(cst.get("mean_individual_speed", 0.0)),
                        "std_individual_speed": _sf(cst.get("std_individual_speed", 0.0)),
                        "velocity_dispersion": _sf(cst.get("velocity_dispersion", 0.0)),
                        "directional_coherence": _sf(cst.get("directional_coherence", 1.0)),
                        "area_change": _sf(cst.get("area_change", 0.0)),
                        "density_change": _sf(cst.get("density_change", 0.0)),
                    }
            elif is_person:
                if from_entity_csv:
                    feat = {k: _sf(fe_row.get(k, 0.0)) for k in V2_FEATURE_KEYS[:21]}
                else:
                    pm = pm_by_tf.get((num_id, fn), {})
                    spd = _sf(pm.get("speed", 0.0))
                    feat = {
                        "centroid_x": _sf(pm.get("foot_x", cx)),
                        "centroid_y": _sf(pm.get("foot_y", cy)),
                        "velocity_x": _sf(pm.get("velocity_x", 0.0)),
                        "velocity_y": _sf(pm.get("velocity_y", 0.0)),
                        "speed": spd,
                        "acceleration": _sf(pm.get("acceleration", 0.0)),
                        "direction": _sf(pm.get("direction", 0.0)),
                        "direction_change": _sf(pm.get("direction_change", 0.0)),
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
                # small_group (dyad) WITH V2 UNIT & MATH FIXES
                speeds, vels, feet, dists = [], [], [], []
                c_cx, c_cy = cx, cy
                for m_tid in m_tids:
                    pm_rec = pm_by_tf.get((m_tid, fn), {})
                    fx, fy = pt_by_ft.get((fn, m_tid), (c_cx, c_cy))
                    speeds.append(_sf(pm_rec.get("speed", 0.0)))
                    vels.append((_sf(pm_rec.get("velocity_x", 0.0)), _sf(pm_rec.get("velocity_y", 0.0))))
                    feet.append((fx, fy))
                    dists.append(math.hypot(fx - c_cx, fy - c_cy))

                spd = float(np.mean(speeds)) if speeds else 0.0
                std_indiv_spd = float(np.std(speeds)) if len(speeds) > 1 else 0.0
                if vels:
                    vx = float(np.mean([v[0] for v in vels]))
                    vy = float(np.mean([v[1] for v in vels]))
                    vel_disp = float(math.sqrt(np.mean([(v[0] - vx) ** 2 + (v[1] - vy) ** 2 for v in vels])))
                else:
                    vx, vy, vel_disp = 0.0, 0.0, 0.0

                if len(vels) == 2:
                    n0 = math.hypot(vels[0][0], vels[0][1])
                    n1 = math.hypot(vels[1][0], vels[1][1])
                    dir_coh = float(np.clip((vels[0][0] * vels[1][0] + vels[0][1] * vels[1][1]) / (n0 * n1), -1.0, 1.0)) if n0 > 0.1 and n1 > 0.1 else 1.0
                else:
                    dir_coh = 1.0

                if feet:
                    mfx = float(np.mean([f[0] for f in feet]))
                    mfy = float(np.mean([f[1] for f in feet]))
                    dispersion = float(math.sqrt(np.mean([(f[0] - mfx) ** 2 + (f[1] - mfy) ** 2 for f in feet])))
                else:
                    dispersion = 0.0

                density = max(1, len(m_tids)) / max(1.0, barea)
                mean_dist = float(np.mean(dists)) if dists else 0.0
                max_dist = float(np.max(dists)) if dists else 0.0
                direction = math.degrees(math.atan2(vy, vx)) if math.hypot(vx, vy) > 1e-6 else 0.0

                if prev_obs is not None:
                    dt = max(1, fn - prev_obs["frame"]) / fps
                    acc = math.hypot(vx - prev_obs["velocity_x"], vy - prev_obs["velocity_y"]) / dt
                    diff = abs(direction - prev_obs["direction"])
                    dir_chg = (360.0 - diff) if diff > 180.0 else diff
                    area_chg = (barea - prev_obs["bbox_area"]) / dt
                    density_chg = (density - prev_obs["density"]) / dt
                else:
                    acc, dir_chg, area_chg, density_chg = 0.0, 0.0, 0.0, 0.0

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
                    "velocity_dispersion": vel_disp,
                    "directional_coherence": dir_coh,
                    "area_change": area_chg,
                    "density_change": density_chg,
                }

            prev_obs = {
                "frame": fn,
                "velocity_x": feat["velocity_x"],
                "velocity_y": feat["velocity_y"],
                "direction": feat["direction"],
                "bbox_area": feat["bbox_area"],
                "density": feat["density"],
            }

            # 5 Local Neighborhood Context Features (radius = 120 px) across ALL 3 tiers
            ent_cx, ent_cy = feat["centroid_x"], feat["centroid_y"]
            own_set = set(m_tids) if m_tids else ({num_id} if (is_person and num_id != -1) else set())

            neighbor_tids = []
            for tid, fx, fy in pt_by_frame.get(fn, ()):
                if tid not in own_set and math.hypot(fx - ent_cx, fy - ent_cy) <= NEIGHBOR_RADIUS_PX:
                    neighbor_tids.append(tid)

            n_nbr = float(len(neighbor_tids))
            local_dens = ((1.0 + n_nbr) / (math.pi * (NEIGHBOR_RADIUS_PX ** 2))) * 1e4

            pool_tids = list(own_set) + neighbor_tids
            pool_speeds = []
            unit_vecs = []
            for tid in pool_tids:
                pm_rec = pm_by_tf.get((tid, fn))
                if pm_rec is not None:
                    s = _sf(pm_rec.get("speed", 0.0))
                    pvx = _sf(pm_rec.get("velocity_x", 0.0))
                    pvy = _sf(pm_rec.get("velocity_y", 0.0))
                    pool_speeds.append(s)
                    vn = math.hypot(pvx, pvy)
                    if vn > 0.5:
                        unit_vecs.append((pvx / vn, pvy / vn))

            if not pool_speeds:
                pool_speeds = [feat["speed"]]
                vn = math.hypot(feat["velocity_x"], feat["velocity_y"])
                if vn > 0.5:
                    unit_vecs.append((feat["velocity_x"] / vn, feat["velocity_y"] / vn))

            local_mean_spd = float(np.mean(pool_speeds))
            local_spd_ratio = feat["speed"] / max(1.0, local_mean_spd)
            if len(unit_vecs) > 1:
                mx = float(np.mean([u[0] for u in unit_vecs]))
                my = float(np.mean([u[1] for u in unit_vecs]))
                local_coh = float(min(1.0, math.hypot(mx, my)))
            else:
                local_coh = 1.0

            feat["local_neighbor_count"] = n_nbr
            feat["local_crowd_density"] = local_dens
            feat["local_mean_speed"] = local_mean_spd
            feat["local_speed_ratio"] = local_spd_ratio
            feat["local_directional_coherence"] = local_coh

            lookup[(eid, fn)] = feat

    return lookup


def build_v2_entity_features_lookup(stage1_dir: Path, frame_entities: list[dict], fps: float = 25.0) -> dict[tuple[str, int], dict[str, float]]:
    """Live inference helper imported by predict_video.py --feature_schema v2."""
    pt_by_frame = defaultdict(list)
    pt_path = stage1_dir / "person_tracking.csv"
    if pt_path.exists():
        with open(pt_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                fn = int(r["frame"])
                tid = int(r["track_id"])
                fx = _sf(r.get("foot_x", (_sf(r.get("x1")) + _sf(r.get("x2"))) / 2.0))
                fy = _sf(r.get("foot_y", _sf(r.get("y2"))))
                pt_by_frame[fn].append((tid, fx, fy))

    pm_by_tf = {}
    pm_path = stage1_dir / "person_motion_features.csv"
    if pm_path.exists():
        with open(pm_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                tid = _si(r.get("track_id", -1), -1)
                if tid != -1:
                    pm_by_tf[(tid, int(r["frame"]))] = r

    cst_by_cf = {}
    cst_path = stage1_dir / "cluster_spatiotemporal_features.csv"
    if cst_path.exists():
        with open(cst_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cid = _si(r.get("persistent_cluster_id", -1), -1)
                if cid != -1:
                    cst_by_cf[(cid, int(r["frame"]))] = r

    by_eid = defaultdict(list)
    for r in frame_entities:
        by_eid[r["entity_id"]].append(r)

    return compute_v2_lookup_core(by_eid, pt_by_frame, pm_by_tf, cst_by_cf=cst_by_cf, from_entity_csv=False, fps=fps)


def main():
    out_dir = PROJECT_ROOT / "experiments" / "step6c_feature_v2"
    cache_dir = out_dir / "v2_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Group entity CSV directories by video_id V01..V31
    ents_by_vid = defaultdict(list)
    for ed in sorted((PROJECT_ROOT / "entities").iterdir()):
        if ed.is_dir() and "-" in ed.name:
            vid_str = ed.name.split("-")[0]
            ents_by_vid[vid_str].append(ed)

    for vid_str in sorted(ents_by_vid.keys()):
        if vid_str == "V30":
            continue
        vid_num = str(int(vid_str[1:]))
        s1_dir = PROJECT_ROOT / "outputs" / "Frame" / vid_num

        pt_by_frame = defaultdict(list)
        with open(s1_dir / "person_tracking.csv", "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                fn = int(r["frame"])
                tid = int(r["track_id"])
                fx = _sf(r.get("foot_x", (_sf(r.get("x1")) + _sf(r.get("x2"))) / 2.0))
                fy = _sf(r.get("foot_y", _sf(r.get("y2"))))
                pt_by_frame[fn].append((tid, fx, fy))

        pm_by_tf = {}
        with open(s1_dir / "person_motion_features.csv", "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                pm_by_tf[(int(r["track_id"]), int(r["frame"]))] = r

        by_eid = {}
        for ed in ents_by_vid[vid_str]:
            fp = ed / "features.csv"
            if fp.exists():
                with open(fp, "r", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                if rows:
                    by_eid[ed.name] = rows

        v2_lookup = compute_v2_lookup_core(by_eid, pt_by_frame, pm_by_tf, from_entity_csv=True, fps=25.0)
        # Store as {eid: {frame_str: [26 floats]}}
        serial = defaultdict(dict)
        for (eid, fn), feat in v2_lookup.items():
            serial[eid][str(fn)] = [float(feat[k]) for k in V2_FEATURE_KEYS]
        with open(cache_dir / f"{vid_str}.json", "w", encoding="utf-8") as f:
            json.dump(serial, f)
        print(f"Cached {vid_str}: {len(serial)} entities, {len(v2_lookup)} observed frame vectors", flush=True)

    # Fit train_norm_stats_v2.pt strictly on valid training clips (20 training videos only!)
    manifest_path = PROJECT_ROOT / "experiments" / "final_expanded_training" / "supervised_clips_expanded.csv"
    vid_cache = {}
    feats_accum = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["partition"] != "train" or int(r["is_supervised_valid"]) != 1:
                continue
            vid = r["video_id"]
            if vid not in vid_cache:
                with open(cache_dir / f"{vid}.json", "r", encoding="utf-8") as vf:
                    vid_cache[vid] = json.load(vf)
            eid = r["entity_id"]
            sframes = json.loads(r["sampled_frames"])
            mflags = json.loads(r["observed_mask"])
            ef_map = vid_cache[vid].get(eid, {})
            for fn, mf in zip(sframes, mflags):
                if mf > 0.5 and str(fn) in ef_map:
                    feats_accum.append(ef_map[str(fn)])

    arr = np.nan_to_num(np.array(feats_accum, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    means = arr.mean(axis=0).astype(np.float32)
    stds = np.maximum(arr.std(axis=0), 1e-6).astype(np.float32)
    torch.save({
        "feature_keys": V2_FEATURE_KEYS,
        "means": torch.from_numpy(means),
        "stds": torch.from_numpy(stds),
        "num_train_observations": int(len(arr)),
    }, out_dir / "train_norm_stats_v2.pt")
    with open(out_dir / "train_norm_stats_v2.json", "w", encoding="utf-8") as f:
        json.dump({"feature_keys": V2_FEATURE_KEYS, "means": means.tolist(), "stds": stds.tolist(), "num_train_observations": int(len(arr))}, f, indent=2)
    print(f"Saved train_norm_stats_v2.pt from {len(arr):,} training observations (20 train videos only).")


if __name__ == "__main__":
    main()
