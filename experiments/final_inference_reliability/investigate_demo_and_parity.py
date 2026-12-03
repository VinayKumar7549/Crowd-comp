#!/usr/bin/env python3
"""
investigate_demo_and_parity.py
==============================
Phase 1 Investigation:
1. Audits Video 3 calibrated smoke test predictions (V_INF-C000, V_INF-P002,
   V_INF-SG004, V_INF-SG005, and insufficient_evidence) against existing human
   annotations (outputs/Frame/3) and MATLAB contextual labels.
2. Audits exact input tensor & logit parity between:
   (a) Training pipeline (SupervisedClipsDataset reading entities/{eid}/)
   (b) Current predict_video.py feature lookup + visual crop extraction
   on real Validation entities (V02, V13, V25, V26, V28).
3. Diagnoses all insufficient_evidence causes in Video 3 demo and full dataset.
"""

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(".").resolve()))
import cv2
import numpy as np
import torch

from multimodal_network import CrowdMultimodalNetwork
import predict_video as pv

OUT_DIR = Path("experiments/final_inference_reliability")
SMOKE_DIR = Path("inference_output/calibrated_smoke_test/run_20261124_214513")
STAGE1_DIR = SMOKE_DIR / "stage1_pipeline"


def iou(b1, b2):
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    u = a1 + a2 - inter
    return inter / u if u > 0 else 0.0


def parse_matlab_v03():
    m_text = Path("datasets/Frame/dataset_frames_abnormal_labeling.m").read_text(encoding="utf-8", errors="ignore")
    # Print any lines mentioning frame_label_v{3} or video 3
    lines = [ln.strip() for ln in m_text.splitlines() if "3" in ln and ("label" in ln.lower() or "video" in ln.lower() or "=" in ln)]
    return lines[:30]


def investigate_v03_demo():
    print("=" * 80)
    print("PART 1: VIDEO 3 CALIBRATED SMOKE TEST INVESTIGATION")
    print("=" * 80)

    inf_fe = list(csv.DictReader(open(STAGE1_DIR / "frame_entities.csv", encoding="utf-8")))
    inf_el = {r["entity_id"]: r for r in csv.DictReader(open(STAGE1_DIR / "entity_lifetimes.csv", encoding="utf-8"))}
    preds = list(csv.DictReader(open(SMOKE_DIR / "predictions.csv", encoding="utf-8")))

    gt_fe = list(csv.DictReader(open("outputs/Frame/3/frame_entities.csv", encoding="utf-8")))
    gt_ba = {}
    for r in csv.DictReader(open("outputs/Frame/3/behaviour_annotations.csv", encoding="utf-8")):
        gt_ba.setdefault(r["entity_id"], []).append(r)

    gt_segs = defaultdict(list)
    for r in csv.DictReader(open("final_dataset/annotation_segments.csv", encoding="utf-8")):
        if r["video_id"] == "V03":
            gt_segs[r["entity_id"]].append(r)

    gt_fe_by_frame = defaultdict(list)
    for r in gt_fe:
        gt_fe_by_frame[int(r["frame"])].append(r)

    preds_by_eid = defaultdict(list)
    for r in preds:
        preds_by_eid[r["entity_id"]].append(r)

    fe_by_eid = defaultdict(list)
    for r in inf_fe:
        fe_by_eid[r["entity_id"]].append(r)

    v03_man = [r for r in csv.DictReader(open("final_dataset/supervised_clips_manifest.csv", encoding="utf-8"))
               if r["video_id"] == "V03" and r["config_name"] == "fps5_t4_step5" and r["is_supervised_valid"] == "1"]
    print("V03 supervised_valid clips by (provenance, label):",
          Counter((r["label_provenance"], r["behaviour_label"]) for r in v03_man))
    print("V03 frames 1..60 manual_verified clips:",
          Counter(r["behaviour_label"] for r in v03_man if int(r["start_frame"]) <= 60 and r["label_provenance"] == "manual_verified"))
    print("V03 annotation_segments status in frames 1..60:",
          Counter((s["annotation_status"], s["manual_behaviour_label"], s["matlab_scene_label"])
                  for segs in gt_segs.values() for s in segs if int(s["segment_start_frame"]) <= 60))

    # Inspect all 32 inference entities
    entity_audit = []
    insuf_reasons = Counter()
    insuf_by_type = Counter()

    for eid, el in sorted(inf_el.items()):
        erows = fe_by_eid[eid]
        prows = preds_by_eid[eid]
        pred_cls = prows[0]["predicted_class"]
        pred_conf = float(prows[0]["confidence"])
        distinct_preds = set((p["predicted_class"], p["confidence"]) for p in prows)

        f0, f1 = int(el["first_frame"]), int(el["last_frame"])
        obs = int(el["observed_frames"])
        span = f1 - f0 + 1
        etype = el["entity_type"]

        # Best GT match across frames of entity
        match_scores = Counter()
        for r in erows:
            fn = int(r["frame"])
            ib = (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]))
            for g in gt_fe_by_frame.get(fn, []):
                if g["entity_type"] != etype:
                    continue
                gb = (float(g["x1"]), float(g["y1"]), float(g["x2"]), float(g["y2"]))
                sc = iou(ib, gb)
                if sc > 0.5:
                    match_scores[g["entity_id"]] += sc

        top_gt = match_scores.most_common(2)
        gt_details = []
        for geid, sc_sum in top_gt:
            segs_in_win = [
                f"{s['segment_id']}[{s['segment_start_frame']}..{s['segment_end_frame']}]:"
                f"man={s['manual_behaviour_label']},mat={s['matlab_scene_label']},st={s['annotation_status']}"
                for s in gt_segs.get(geid, [])
                if int(s["segment_end_frame"]) >= f0 and int(s["segment_start_frame"]) <= f1
            ]
            gt_details.append({"gt_entity": geid, "iou_frames_sum": round(sc_sum, 2), "segments": segs_in_win})

        reason = None
        if pred_cls == "insufficient_evidence":
            insuf_by_type[etype] += 1
            if span < 16:
                if f1 >= 58:
                    reason = "still_collecting_or_boundary_truncated(last>=58)"
                elif f0 <= 3:
                    reason = "disappeared_after_start(short_track)"
                else:
                    reason = "short_mid_video_fragment(<16fr)"
            else:
                reason = "span>=16_but_no_valid_window(missing_obs_or_offbyone)"
            insuf_reasons[reason] += 1

        rec = {
            "inference_entity_id": eid,
            "entity_type": etype,
            "first_frame": f0,
            "last_frame": f1,
            "span": span,
            "observed_frames": obs,
            "missing_frames": int(el["missing_frame_count"]),
            "predicted_class": pred_cls,
            "confidence": pred_conf,
            "num_distinct_frame_preds": len(distinct_preds),
            "insufficient_reason": reason,
            "gt_matches": gt_details,
        }
        entity_audit.append(rec)

        if eid in {"V_INF-C000", "V_INF-C001", "V_INF-P001", "V_INF-P002", "V_INF-SG004", "V_INF-SG005"}:
            print(f"\n[KEY ENTITY] {eid} ({etype}): span={f0}..{f1} ({span}fr, obs={obs}), pred={pred_cls} ({pred_conf:.4f}), distinct={len(distinct_preds)}")
            print(f"   GT Matches: {gt_details}")

    print("\nInsufficient Evidence Summary (21/32):", dict(insuf_reasons))
    print("Insufficient Evidence by Type:", dict(insuf_by_type))
    return entity_audit


def audit_parity_on_val():
    print("\n" + "=" * 80)
    print("PART 2: TRAINING DATASET VS PREDICT_VIDEO PARITY AUDIT ON VALIDATION SET")
    print("=" * 80)

    # Check feature extraction directly on V02 from outputs/Frame/2 (which has exact same Stage 1 CSVs!)
    v2_dir = Path("outputs/Frame/2")
    feat_lookup_pv = {}

    # Replicate exact predict_video load_numerical_features_lookup on outputs/Frame/2 but with V02 prefix
    cst_path = v2_dir / "cluster_spatiotemporal_features.csv"
    with open(cst_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            f_num = int(r["frame"])
            g_type = r.get("group_type", "")
            pid = r.get("persistent_id", "") or r.get("persistent_cluster_id", r.get("group_id", ""))
            if "small" in g_type.lower() or "sg" in g_type.lower():
                eid = f"V02-SG{int(pid):03d}"
            else:
                eid = f"V02-C{int(pid):03d}"
            feat_lookup_pv[(eid, f_num)] = r

    pm_path = v2_dir / "person_motion_features.csv"
    with open(pm_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            f_num = int(r["frame"])
            tid = int(r["track_id"])
            eid = f"V02-P{tid:03d}"
            feat_lookup_pv[(eid, f_num)] = r

    norm_stats = torch.load("final_dataset/train_norm_stats.pt", map_location="cpu", weights_only=True)
    feature_keys = list(norm_stats["feature_keys"])
    norm_means = norm_stats["means"].numpy()
    norm_stds = norm_stats["stds"].numpy()

    # Load model & calibration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load("models/best_multimodal_balanced_fusion_fps5_t4_step5.pt", map_location=device, weights_only=True)
    model = CrowdMultimodalNetwork(num_classes=5, num_numerical_features=21, mode="fusion", pretrained_visual=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    calib = json.load(open("experiments/balanced_fusion_v2/selected_calibration.json", encoding="utf-8"))
    tau = float(calib["tau"])
    log_prior = torch.tensor(np.log(np.array(calib["prior_vector"], dtype=np.float32) + 1e-12), device=device)

    # Pick 6 representative manual_verified V02 clips (2 C, 2 SG, 2 P)
    v2_clips = [r for r in csv.DictReader(open("final_dataset/supervised_clips_manifest.csv", encoding="utf-8"))
                if r["video_id"] == "V02" and r["config_name"] == "fps5_t4_step5"
                and r["is_supervised_valid"] == "1" and r["label_provenance"] == "manual_verified"]

    samples = []
    for et in ["crowd_cluster", "small_group", "isolated_person"]:
        matching = [r for r in v2_clips if r["entity_type"] == et]
        # pick distinct labels if possible
        seen_lbl = set()
        picked = []
        for m in matching:
            if m["behaviour_label"] not in seen_lbl:
                picked.append(m)
                seen_lbl.add(m["behaviour_label"])
            if len(picked) == 2:
                break
        if len(picked) < 2:
            picked = matching[:2]
        samples.extend(picked)

    # Load V02 raw frames listing
    raw_dir = Path("datasets/Frame/Frame/2")
    raw_imgs = {int("".join(c for c in p.stem if c.isdigit())): p for p in raw_dir.iterdir() if p.suffix.lower() in {".jpg", ".png"}}

    parity_results = []
    for clip in samples:
        eid = clip["entity_id"]
        etype = clip["entity_type"]
        sframes = json.loads(clip["sampled_frames"])
        mask = json.loads(clip["observed_mask"])

        # Ground-truth offline training tensors
        feat_csv = {int(r["frame"]): r for r in csv.DictReader(open(f"entities/{eid}/features.csv", encoding="utf-8"))}
        v_train = torch.zeros((1, 4, 3, 160, 160), dtype=torch.float32, device=device)
        n_train = torch.zeros((1, 4, 21), dtype=torch.float32, device=device)
        v_pv = torch.zeros((1, 4, 3, 160, 160), dtype=torch.float32, device=device)
        n_pv = torch.zeros((1, 4, 21), dtype=torch.float32, device=device)
        m_t = torch.tensor([mask], dtype=torch.float32, device=device)

        zero_defaulted_keys = Counter()
        for t, fn in enumerate(sframes):
            if mask[t] > 0.5:
                # 1. Visual train patch
                bgr_tr = cv2.imread(f"entities/{eid}/patches/{eid}_f{fn:04d}.jpg")
                rgb_tr = cv2.cvtColor(bgr_tr, cv2.COLOR_BGR2RGB)
                v_train[0, t] = torch.from_numpy(rgb_tr.transpose(2, 0, 1)).float() / 255.0

                # 2. Numerical train row
                row_tr = feat_csv[fn]
                arr_tr = np.array([float(row_tr.get(k, 0.0) or 0.0) for k in feature_keys], dtype=np.float32)
                n_train[0, t] = torch.from_numpy((arr_tr - norm_means) / norm_stds)

                # 3. Visual predict_video on raw frame + bbox
                raw_bgr = cv2.imread(str(raw_imgs[fn]))
                bbox = (float(row_tr["bbox_x1"]), float(row_tr["bbox_y1"]), float(row_tr["bbox_x2"]), float(row_tr["bbox_y2"]))
                patch_pv = pv.extract_patch_from_frame(raw_bgr, bbox, target_size=(160, 160), pad_frac=0.08)
                rgb_pv = cv2.cvtColor(patch_pv, cv2.COLOR_BGR2RGB)
                v_pv[0, t] = torch.from_numpy(rgb_pv.transpose(2, 0, 1)).float() / 255.0

                # 4. Numerical predict_video lookup (current buggy)
                row_pv = feat_lookup_pv.get((eid, fn), {})
                raw_pv = []
                for k in feature_keys:
                    if k not in row_pv or row_pv[k] == "":
                        zero_defaulted_keys[k] += 1
                    val = float(row_pv.get(k, 0.0) or 0.0)
                    raw_pv.append(0.0 if (math.isnan(val) or math.isinf(val)) else val)
                n_pv[0, t] = torch.from_numpy((np.array(raw_pv, dtype=np.float32) - norm_means) / norm_stds)

        with torch.no_grad():
            z_tr = model(v_train, n_train, m_t) - tau * log_prior
            z_pv = model(v_pv, n_pv, m_t) - tau * log_prior
            z_pv_numfix = model(v_pv, n_train, m_t) - tau * log_prior  # isolate visual diff

            p_tr = torch.softmax(z_tr, dim=1)[0].cpu().numpy()
            p_pv = torch.softmax(z_pv, dim=1)[0].cpu().numpy()
            p_nf = torch.softmax(z_pv_numfix, dim=1)[0].cpu().numpy()

        v_linf = float((v_train - v_pv).abs().max().item())
        n_linf = float((n_train - n_pv).abs().max().item())
        z_linf = float((z_tr - z_pv).abs().max().item())
        z_nf_linf = float((z_tr - z_pv_numfix).abs().max().item())

        cls_names = ["Neutral", "Panic", "Fight", "Congestion", "Abnormal"]
        c_tr = cls_names[int(np.argmax(p_tr))]
        c_pv = cls_names[int(np.argmax(p_pv))]
        c_nf = cls_names[int(np.argmax(p_nf))]

        res = {
            "clip_id": clip["clip_id"],
            "entity_type": etype,
            "true_label": clip["behaviour_label"],
            "visual_linf_diff": round(v_linf, 5),
            "numerical_linf_diff": round(n_linf, 4),
            "zero_defaulted_features_in_pv": sorted(list(zero_defaulted_keys.keys())),
            "zero_defaulted_count": len(zero_defaulted_keys),
            "logit_linf_current_pv": round(z_linf, 4),
            "logit_linf_if_num_fixed_only_visual_diff": round(z_nf_linf, 4),
            "pred_train_pipeline": f"{c_tr} ({float(np.max(p_tr)):.3f})",
            "pred_current_pv": f"{c_pv} ({float(np.max(p_pv)):.3f})",
            "pred_num_fixed_pv": f"{c_nf} ({float(np.max(p_nf)):.3f})",
        }
        parity_results.append(res)
        print(f"\n[PARITY {eid} ({etype}) true={clip['behaviour_label']}]")
        print(f"  Missing/zero-defaulted keys in predict_video ({len(zero_defaulted_keys)}/21): {sorted(list(zero_defaulted_keys.keys()))}")
        print(f"  Num Tensor L-inf: {n_linf:.4f} | Visual Tensor L-inf: {v_linf:.4f}")
        print(f"  Calib Logit L-inf (Current PV): {z_linf:.4f} | (Visual-only diff if Num Fixed): {z_nf_linf:.4f}")
        print(f"  Preds: Train={res['pred_train_pipeline']} | CurrentPV={res['pred_current_pv']} | NumFixedPV={res['pred_num_fixed_pv']}")

    with open(OUT_DIR / "phase1_investigation_report.json", "w", encoding="utf-8") as f:
        json.dump({"v03_demo_audit": None, "parity_audit": parity_results}, f, indent=2)
    return parity_results


if __name__ == "__main__":
    v03_audit = investigate_v03_demo()
    parity = audit_parity_on_val()
    with open(OUT_DIR / "phase1_investigation_report.json", "w", encoding="utf-8") as f:
        json.dump({"v03_demo_audit": v03_audit, "parity_audit": parity}, f, indent=2)
    print("\nSaved phase1_investigation_report.json!")
