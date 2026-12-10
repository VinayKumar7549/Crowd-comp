#!/usr/bin/env python3
"""
Stage 7 — Phase 7 Controlled Context-Aware Visual Experiment (1.75x Square Context Crop)
========================================================================================
Motivated directly by Phase 5 Root-Cause Audit:
- 85.0% (667/785) of Val Congestion (V25/V26) are isolated_person tracks where 1.08x tight
  letterboxed crops pad ~45% of pixels with black bars and strip surrounding crowd context,
  while 21-D single-person kinematics lack neighborhood crowd density.
- Option A replaces tight 1.08x letterboxed crops with 1.75x square context crops from raw
  854x480 frames (keeping model architecture, loss, hyperparameters, and 5k/class schedule
  100% identical to exp_k5000_ep6).
- Evaluates strictly on Frozen Validation (N=7,191); never touches Test during training/selection.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from experiments.step5_best_model.model_step5 import CrowdMultimodalStep5
from experiments.step5_best_model.run_step5_experiment import (
    FocalLossWithLabelSmoothing,
    evaluate_model,
)
from experiments.step6b_entity_sampling.run_step6b_experiment import build_entity_epoch_clips
from experiments.step7_scale_and_context.run_scale_comparison import (
    set_seed,
    summarize_epoch_exposure,
    summarize_gates,
)

BASE_OUT = PROJECT_ROOT / "experiments" / "step7_scale_and_context"
EXP_DIR = BASE_OUT / "exp_context_crop_175"
CACHE_DIR = BASE_OUT / "ctx175_cache"
FULL_MANIFEST_PATH = PROJECT_ROOT / "experiments" / "final_expanded_training" / "supervised_clips_expanded.csv"
NORM_STATS_PATH = PROJECT_ROOT / "final_dataset" / "train_norm_stats.pt"


def ensure_ctx175_cache(clips: list[dict], scale: float = 1.75) -> int:
    """Extracts 160x160 square context patches grouped by (video_id, frame) for speed."""
    needed_by_vf = defaultdict(set)
    needed_eids = set()
    missing_count = 0

    for c in clips:
        eid = c["entity_id"]
        vid = c["video_id"]
        frames = json.loads(c["sampled_frames"])
        mask = json.loads(c["observed_mask"])
        for fn, m in zip(frames, mask):
            if m > 0.5:
                out_p = CACHE_DIR / eid / f"{eid}_f{fn:04d}.jpg"
                if not out_p.exists():
                    needed_by_vf[(vid, fn)].add(eid)
                    needed_eids.add(eid)
                    missing_count += 1

    if not needed_by_vf:
        print(f"Context {scale:.2f}x cache complete (0 missing patches).")
        return 0

    print(f"Building {scale:.2f}x context cache: {missing_count} missing (eid, frame) pairs across {len(needed_eids)} entities...")
    t0 = time.time()

    # Load bbox maps for needed entities
    bbox_map = {}
    for eid in sorted(needed_eids):
        fpath = PROJECT_ROOT / "entities" / eid / "features.csv"
        if not fpath.exists():
            continue
        emap = {}
        with open(fpath, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                fr = int(float(r["frame"]))
                try:
                    emap[fr] = (
                        float(r["bbox_x1"]),
                        float(r["bbox_y1"]),
                        float(r["bbox_x2"]),
                        float(r["bbox_y2"]),
                    )
                except (ValueError, KeyError):
                    pass
        bbox_map[eid] = emap

    written = 0
    for (vid, fn), eids in sorted(needed_by_vf.items()):
        vid_num = str(int(vid[1:]))
        src_path = PROJECT_ROOT / "datasets" / "Frame" / "Frame" / vid_num / f"{fn}.jpg"
        if not src_path.exists():
            continue
        src = cv2.imread(str(src_path))
        if src is None:
            continue
        sh, sw = src.shape[:2]

        for eid in eids:
            out_dir = CACHE_DIR / eid
            out_dir.mkdir(parents=True, exist_ok=True)
            out_p = out_dir / f"{eid}_f{fn:04d}.jpg"
            bbox = bbox_map.get(eid, {}).get(fn)
            if bbox is None:
                continue
            x1, y1, x2, y2 = bbox
            w = max(4.0, x2 - x1)
            h = max(4.0, y2 - y1)
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            side = max(w, h) * scale

            if side >= min(sw, sh):
                # Clamp window inside frame if oversized cluster
                side_w = min(float(sw), side)
                side_h = min(float(sh), side)
                ax1 = max(0, min(sw - int(round(side_w)), int(round(cx - side_w * 0.5))))
                ay1 = max(0, min(sh - int(round(side_h)), int(round(cy - side_h * 0.5))))
                ax2 = min(sw, ax1 + max(4, int(round(side_w))))
                ay2 = min(sh, ay1 + max(4, int(round(side_h))))
            else:
                s_int = max(8, int(round(side)))
                ax1 = max(0, min(sw - s_int, int(round(cx - s_int * 0.5))))
                ay1 = max(0, min(sh - s_int, int(round(cy - s_int * 0.5))))
                ax2 = ax1 + s_int
                ay2 = ay1 + s_int

            crop = src[ay1:ay2, ax1:ax2]
            if crop.size == 0:
                continue
            resized = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(str(out_p), resized, [cv2.IMWRITE_JPEG_QUALITY, 92])
            written += 1

    print(f"Extracted {written} context patches in {time.time() - t0:.1f}s")
    return written


class Context175Dataset(Dataset):
    """Loads 1.75x square context patches + identical V1 21-D numerical features & Step5Gentle aug."""

    def __init__(
        self,
        clips: list[dict],
        norm_means: np.ndarray,
        norm_stds: np.ndarray,
        feature_keys: list[str],
        is_training: bool = False,
        upsample_noise_std: float = 0.015,
    ):
        self.clips = clips
        self.norm_means = norm_means
        self.norm_stds = norm_stds
        self.feature_keys = feature_keys
        self.is_training = is_training
        self.upsample_noise_std = upsample_noise_std
        self.feat_cache = {}

    def _get_entity_feats(self, eid: str) -> dict[int, np.ndarray]:
        if eid in self.feat_cache:
            return self.feat_cache[eid]
        fmap = {}
        fpath = PROJECT_ROOT / "entities" / eid / "features.csv"
        if fpath.exists():
            with open(fpath, "r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    fr = int(float(r["frame"]))
                    vals = []
                    for k in self.feature_keys:
                        try:
                            v = float(r.get(k, 0.0) or 0.0)
                            if not np.isfinite(v):
                                v = 0.0
                        except ValueError:
                            v = 0.0
                        vals.append(v)
                    fmap[fr] = np.array(vals, dtype=np.float32)
        self.feat_cache[eid] = fmap
        return fmap

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> dict:
        item = self.clips[idx]
        eid = item["entity_id"]
        sampled_frames = json.loads(item["sampled_frames"])
        mask_flags = json.loads(item["observed_mask"])
        label_id = int(item["class_id"])
        is_copy = int(item.get("is_upsampled_copy", 0)) == 1
        T = len(sampled_frames)

        mask_tensor = torch.tensor(mask_flags, dtype=torch.float32)

        if self.is_training:
            area_scale = random.uniform(0.92, 1.0)
            ratio = random.uniform(0.95, 1.05)
            ch = min(160, max(144, int(round(160.0 * (area_scale / ratio) ** 0.5))))
            cw = min(160, max(144, int(round(160.0 * (area_scale * ratio) ** 0.5))))
            top = random.randint(0, 160 - ch)
            left = random.randint(0, 160 - cw)
            b_fac = 1.0 + random.uniform(-0.18, 0.18)
            c_fac = 1.0 + random.uniform(-0.18, 0.18)
            s_fac = 1.0 + random.uniform(-0.15, 0.15)

        visual_tensor = torch.zeros((T, 3, 160, 160), dtype=torch.float32)
        cdir = CACHE_DIR / eid
        orig_dir = PROJECT_ROOT / "entities" / eid / "patches"

        for t, f_num in enumerate(sampled_frames):
            if mask_flags[t] > 0.5:
                p_path = cdir / f"{eid}_f{f_num:04d}.jpg"
                if not p_path.exists():
                    p_path = orig_dir / f"{eid}_f{f_num:04d}.jpg"
                if p_path.exists():
                    bgr = cv2.imread(str(p_path))
                    if bgr is not None:
                        if bgr.shape[:2] != (160, 160):
                            bgr = cv2.resize(bgr, (160, 160), interpolation=cv2.INTER_LINEAR)
                        if self.is_training:
                            crop_bgr = bgr[top : top + ch, left : left + cw]
                            bgr = cv2.resize(crop_bgr, (160, 160), interpolation=cv2.INTER_LINEAR)
                            if abs(s_fac - 1.0) > 1e-3:
                                hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
                                hsv[:, :, 1] = np.clip(hsv[:, :, 1].astype(np.float32) * s_fac, 0, 255).astype(np.uint8)
                                bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
                            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
                            rgb = np.clip(rgb * c_fac + (b_fac - 1.0) * 128.0, 0.0, 255.0)
                            visual_tensor[t] = torch.from_numpy(rgb.transpose(2, 0, 1)) / 255.0
                        else:
                            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                            visual_tensor[t] = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0

        numerical_tensor = torch.zeros((T, len(self.feature_keys)), dtype=torch.float32)
        ef_map = self._get_entity_feats(eid)
        for t, f_num in enumerate(sampled_frames):
            if mask_flags[t] > 0.5 and f_num in ef_map:
                norm_vals = (ef_map[f_num] - self.norm_means) / self.norm_stds
                if self.is_training and is_copy and self.upsample_noise_std > 0:
                    norm_vals = norm_vals + np.random.normal(0.0, self.upsample_noise_std, size=norm_vals.shape).astype(
                        np.float32
                    )
                numerical_tensor[t] = torch.from_numpy(norm_vals)

        return {
            "visual": visual_tensor,
            "numerical": numerical_tensor,
            "mask": mask_tensor,
            "label": torch.tensor(label_id, dtype=torch.long),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_k", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--scale", type=float, default=1.75)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    args = parser.parse_args()

    EXP_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ns = torch.load(NORM_STATS_PATH, map_location="cpu", weights_only=True)
    norm_means = ns["means"].numpy()
    norm_stds = ns["stds"].numpy()
    feature_keys = list(ns["feature_keys"])

    train_clips, val_clips = [], []
    with open(FULL_MANIFEST_PATH, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["is_supervised_valid"]) != 1:
                continue
            if r["partition"] == "train":
                train_clips.append(r)
            elif r["partition"] == "val" and int(r["is_historical_eval"]) == 1:
                val_clips.append(r)

    # Pre-generate all epoch pools deterministically so cache can be built once cleanly
    epoch_pools = []
    all_needed = list(val_clips)
    for ep in range(1, args.epochs + 1):
        ep_clips, _ = build_entity_epoch_clips(
            train_clips, target_k_per_class=args.target_k, max_per_entity=12, hard_neutral_ratio=0.60, seed=100 + ep
        )
        epoch_pools.append(ep_clips)
        all_needed.extend(ep_clips)

    ensure_ctx175_cache(all_needed, scale=args.scale)

    val_ds = Context175Dataset(val_clips, norm_means, norm_stds, feature_keys, is_training=False)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    model = CrowdMultimodalStep5(
        num_classes=5,
        num_numerical_features=len(feature_keys),
        pretrained_visual=True,
        visual_dropout=0.30,
        head_dropout=0.30,
        fusion_dim=256,
        modality_drop_p=0.10,
    ).to(device)
    model.visual_branch.freeze_early_stages()

    criterion = FocalLossWithLabelSmoothing(gamma=1.5, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    best_val_f1 = -1.0
    best_epoch = 0
    best_val_metrics, best_val_logits, best_val_targets, best_val_alphas = None, None, None, None
    training_log = []
    cumulative_clip_counts = Counter()
    ckpt_path = EXP_DIR / "best_checkpoint.pt"

    print("=" * 80)
    print(f"PHASE 7 CONTEXT CROP ({args.scale:.2f}x) | target_k={args.target_k}/class | epochs={args.epochs} | device={device}")
    print("=" * 80)

    for epoch in range(1, args.epochs + 1):
        ep_clips = epoch_pools[epoch - 1]
        exposure_ep = summarize_epoch_exposure(ep_clips, cumulative_clip_counts)
        train_ds = Context175Dataset(ep_clips, norm_means, norm_stds, feature_keys, is_training=True)
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda")
        )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        model.visual_branch.set_train_mode(phase1=True)

        running_loss = 0.0
        samples_seen = 0
        t0 = time.time()
        optimizer.zero_grad()

        for step_idx, batch in enumerate(train_loader, start=1):
            b_v = batch["visual"].to(device, non_blocking=True)
            b_n = batch["numerical"].to(device, non_blocking=True)
            b_m = batch["mask"].to(device, non_blocking=True)
            b_y = batch["label"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(b_v, b_n, b_m)
                loss = criterion(logits, b_y) / args.grad_accum
            if scaler is not None:
                scaler.scale(loss).backward()
                if (step_idx % args.grad_accum == 0) or (step_idx == len(train_loader)):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
            running_loss += (loss.item() * args.grad_accum) * len(b_y)
            samples_seen += len(b_y)

        scheduler.step()
        train_loss = running_loss / max(1, samples_seen)
        dur = time.time() - t0
        peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

        val_metrics, val_logits, val_targets, val_alphas = evaluate_model(model, val_loader, criterion, device)
        gate_stats = summarize_gates(val_alphas, val_targets, val_logits)
        val_f1 = val_metrics["macro_f1"]

        is_best = val_f1 > best_val_f1
        if is_best:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_val_metrics = val_metrics
            best_val_logits = val_logits
            best_val_targets = val_targets
            best_val_alphas = val_alphas
            torch.save(
                {
                    "epoch": epoch,
                    "exp_name": "exp_context_crop_175",
                    "visual_context_scale": args.scale,
                    "target_k": args.target_k,
                    "backbone": "x3d_xs",
                    "fusion": "adaptive_gmu_focal",
                    "feature_schema": "v1",
                    "norm_stats_path": str(NORM_STATS_PATH.relative_to(PROJECT_ROOT)),
                    "total_params": sum(p.numel() for p in model.parameters()),
                    "model_state_dict": model.state_dict(),
                    "macro_f1": val_f1,
                    "val_metrics": val_metrics,
                    "config": "fps12p5_t4_step2",
                },
                ckpt_path,
            )

        print(
            f"[Epoch {epoch:02d}/{args.epochs:02d}] ({dur:.1f}s, {peak_vram_mb:.0f}MB) | "
            f"TrLoss={train_loss:.4f} | ValAcc={val_metrics['accuracy']*100:.2f}% | ValMF1={val_f1:.4f} | "
            f"FAR={val_metrics['neutral_false_alarm_rate']*100:.2f}% | "
            f"CongRec={val_metrics['per_class']['Congestion']['recall']*100:.2f}% | "
            f"FightF1={val_metrics['per_class']['Fight']['f1']:.4f} | {'SAVED_BEST' if is_best else 'kept'}",
            flush=True,
        )

        training_log.append(
            {
                "epoch": epoch,
                "duration_sec": round(dur, 1),
                "peak_vram_mb": round(peak_vram_mb, 1),
                "train_loss": train_loss,
                "exposure_summary": exposure_ep,
                "val_metrics": val_metrics,
                "val_gate_stats": gate_stats,
                "is_best": is_best,
            }
        )
        with open(EXP_DIR / "training_log.json", "w", encoding="utf-8") as f:
            json.dump(training_log, f, indent=2)

    np.save(EXP_DIR / "val_logits.npy", best_val_logits)
    np.save(EXP_DIR / "val_targets.npy", best_val_targets)
    np.save(EXP_DIR / "val_alphas.npy", best_val_alphas)
    with open(EXP_DIR / "val_metrics.json", "w", encoding="utf-8") as f:
        json.dump(best_val_metrics, f, indent=2)

    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest().upper()
    with open(EXP_DIR / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "exp_name": "exp_context_crop_175",
                "visual_context_scale": args.scale,
                "target_k_per_class": args.target_k,
                "epochs": args.epochs,
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_val_f1,
                "best_val_metrics": best_val_metrics,
                "best_checkpoint_sha256": ckpt_sha,
            },
            f,
            indent=2,
        )
    print(f"FINISHED Phase 7 Context Crop ({args.scale:.2f}x) | Best Epoch={best_epoch} | Best Val MF1={best_val_f1:.4f}")


if __name__ == "__main__":
    main()
