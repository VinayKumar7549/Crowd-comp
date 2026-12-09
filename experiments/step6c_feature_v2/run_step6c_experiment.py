#!/usr/bin/env python3
"""
Phase 6C Experiment: Feature Schema V2 (26-D) + Auxiliary Numerical Loss + Entity Sampling
===========================================================================================
Isolated under experiments/step6c_feature_v2/.
- Uses V2 numerical cache (fixed small_group dyad units + 5 local neighborhood context features)
  and train_norm_stats_v2.pt (fitted strictly on 20 training videos).
- Uses entity-balanced epoch sampling from Phase 6B (unless --use_fixed_k5000 is set) +
  Phase-1 6-epoch training (blocks[0..3] frozen).
- Auxiliary numerical supervision: L = L_focal_fused + 0.30 * L_focal_num.
- Evaluates Full Multimodal, Visual-Only (num=0), Numerical-Only (vis=0), and Aux Head on Val,
  plus entity_type breakdown (isolated_person, small_group, crowd_cluster).
"""

import argparse
from collections import defaultdict
import csv
import json
import math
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
from experiments.step1_balanced_resample.run_step1_experiment import compute_full_metrics
from experiments.step3_adaptive_fusion.run_step3_experiment import summarize_gates_by_class
from experiments.step5_best_model.analyze_saved_logits import search_operating_points
from experiments.step5_best_model.run_step5_experiment import FocalLossWithLabelSmoothing
from experiments.step6b_entity_sampling.run_step6b_experiment import build_entity_epoch_clips
from experiments.step6c_feature_v2.model_step6c import CrowdMultimodalStep6C

EXP_DIR = PROJECT_ROOT / "experiments" / "step6c_feature_v2"
V2_CACHE_DIR = EXP_DIR / "v2_cache"
NORM_STATS_V2_PATH = EXP_DIR / "train_norm_stats_v2.pt"
FULL_MANIFEST_PATH = PROJECT_ROOT / "experiments" / "final_expanded_training" / "supervised_clips_expanded.csv"
CLASS_NAMES = ["Neutral", "Panic", "Fight", "Congestion", "Abnormal"]


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Step6CV2Dataset(Dataset):
    """Loads 160x160 patches + cached 26-D V2 numerical features."""
    def __init__(
        self,
        clips: list[dict],
        v2_cache: dict[str, dict],
        norm_means: np.ndarray,
        norm_stds: np.ndarray,
        is_training: bool = False,
        upsample_noise_std: float = 0.015,
    ):
        self.clips = clips
        self.v2_cache = v2_cache
        self.norm_means = norm_means
        self.norm_stds = norm_stds
        self.is_training = is_training
        self.upsample_noise_std = upsample_noise_std
        self.n_feats = len(norm_means)

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> dict:
        item = self.clips[idx]
        vid = item["video_id"]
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
            ch = min(160, max(144, int(round(160.0 * math.sqrt(area_scale / ratio)))))
            cw = min(160, max(144, int(round(160.0 * math.sqrt(area_scale * ratio)))))
            top = random.randint(0, 160 - ch)
            left = random.randint(0, 160 - cw)
            b_fac = 1.0 + random.uniform(-0.18, 0.18)
            c_fac = 1.0 + random.uniform(-0.18, 0.18)
            s_fac = 1.0 + random.uniform(-0.15, 0.15)

        visual_tensor = torch.zeros((T, 3, 160, 160), dtype=torch.float32)
        edir = PROJECT_ROOT / "entities" / eid / "patches"
        for t, f_num in enumerate(sampled_frames):
            if mask_flags[t] > 0.5:
                p_path = edir / f"{eid}_f{f_num:04d}.jpg"
                if p_path.exists():
                    bgr = cv2.imread(str(p_path))
                    if bgr is not None:
                        if bgr.shape[:2] != (160, 160):
                            bgr = cv2.resize(bgr, (160, 160), interpolation=cv2.INTER_LINEAR)
                        if self.is_training:
                            crop_bgr = bgr[top:top + ch, left:left + cw]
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

        numerical_tensor = torch.zeros((T, self.n_feats), dtype=torch.float32)
        ef_map = self.v2_cache.get(vid, {}).get(eid, {})
        for t, f_num in enumerate(sampled_frames):
            if mask_flags[t] > 0.5 and str(f_num) in ef_map:
                raw_arr = np.nan_to_num(np.array(ef_map[str(f_num)], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                norm_vals = (raw_arr - self.norm_means) / self.norm_stds
                if self.is_training and is_copy and self.upsample_noise_std > 0:
                    norm_vals = norm_vals + np.random.normal(0.0, self.upsample_noise_std, size=norm_vals.shape).astype(np.float32)
                numerical_tensor[t] = torch.from_numpy(norm_vals)

        return {
            "visual": visual_tensor,
            "numerical": numerical_tensor,
            "mask": mask_tensor,
            "label": torch.tensor(label_id, dtype=torch.long),
        }


def evaluate_model(model, loader, criterion, device, zero_vis=False, zero_num=False, use_aux_head=False):
    model.eval()
    total_loss = 0.0
    all_logits, all_targets, all_alphas = [], [], []
    with torch.no_grad():
        for batch in loader:
            b_v = None if zero_vis else batch["visual"].to(device, non_blocking=True)
            b_n = None if zero_num else batch["numerical"].to(device, non_blocking=True)
            b_m = batch["mask"].to(device, non_blocking=True)
            b_y = batch["label"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits, num_logits, alpha, _ = model(b_v, b_n, b_m, return_gates=True, return_aux=True)
                out = num_logits if use_aux_head else logits
                loss = criterion(out.float(), b_y)
            total_loss += loss.item() * len(b_y)
            all_logits.append(out.float().cpu().numpy())
            all_targets.append(b_y.cpu().numpy())
            all_alphas.append(alpha.float().cpu().numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    alphas_np = np.concatenate(all_alphas, axis=0)
    metrics = compute_full_metrics(logits_np, targets_np, loss=total_loss / len(targets_np))
    return metrics, logits_np, targets_np, alphas_np


def entity_type_breakdown(logits: np.ndarray, targets: np.ndarray, clips: list[dict]) -> dict:
    out = {}
    etypes = [c["entity_type"] for c in clips]
    for et in ["isolated_person", "small_group", "crowd_cluster"]:
        idx = np.array([i for i, x in enumerate(etypes) if x == et])
        if len(idx) > 0:
            m = compute_full_metrics(logits[idx], targets[idx])
            out[et] = {
                "count": int(len(idx)),
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "neutral_far": m["neutral_false_alarm_rate"],
                "cong_recall": m["per_class"]["Congestion"]["recall"],
                "fight_f1": m["per_class"]["Fight"]["f1"],
            }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_k", type=int, default=4000)
    parser.add_argument("--max_per_entity", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--aux_weight", type=float, default=0.30)
    parser.add_argument("--modality_drop_p", type=float, default=0.10)
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 80)
    print(f"PHASE 6C: FEATURE SCHEMA V2 (26-D) + AUXILIARY NUMERICAL LOSS ({args.aux_weight}) ON {device}")
    print("=" * 80)

    ns = torch.load(NORM_STATS_V2_PATH, map_location="cpu", weights_only=True)
    norm_means = ns["means"].numpy()
    norm_stds = ns["stds"].numpy()
    feature_keys = list(ns["feature_keys"])

    v2_cache = {}
    for p in sorted(V2_CACHE_DIR.glob("*.json")):
        with open(p, "r", encoding="utf-8") as f:
            v2_cache[p.stem] = json.load(f)

    train_clips, val_clips, test_clips = [], [], []
    with open(FULL_MANIFEST_PATH, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["is_supervised_valid"]) != 1:
                continue
            part = r["partition"]
            if part == "train":
                train_clips.append(r)
            elif part == "val" and int(r["is_historical_eval"]) == 1:
                val_clips.append(r)
            elif part == "test" and int(r["is_historical_eval"]) == 1:
                test_clips.append(r)

    val_ds = Step6CV2Dataset(val_clips, v2_cache, norm_means, norm_stds, is_training=False)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

    model = CrowdMultimodalStep6C(
        num_classes=5,
        num_numerical_features=len(feature_keys),
        pretrained_visual=True,
        visual_dropout=0.30,
        head_dropout=0.30,
        fusion_dim=256,
        modality_drop_p=args.modality_drop_p,
    ).to(device)
    model.visual_branch.freeze_early_stages()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: CrowdMultimodalStep6C | Feats={len(feature_keys)} | Total params={total_params:,} | Trainable={trainable_params:,}")

    criterion = FocalLossWithLabelSmoothing(gamma=1.5, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    best_val_f1 = -1.0
    best_epoch = 0
    best_val_metrics, best_val_logits, best_val_targets, best_val_alphas = None, None, None, None
    training_log = []
    ckpt_path = EXP_DIR / "best_checkpoint.pt"

    for epoch in range(1, args.epochs + 1):
        epoch_clips, _ = build_entity_epoch_clips(
            train_clips, target_k_per_class=args.target_k, max_per_entity=args.max_per_entity, seed=200 + epoch
        )
        train_ds = Step6CV2Dataset(epoch_clips, v2_cache, norm_means, norm_stds, is_training=True)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        model.visual_branch.set_train_mode(phase1=True)

        running_loss = 0.0
        steps = 0
        t0 = time.time()
        optimizer.zero_grad()

        for step_idx, batch in enumerate(train_loader, start=1):
            b_v = batch["visual"].to(device, non_blocking=True)
            b_n = batch["numerical"].to(device, non_blocking=True)
            b_m = batch["mask"].to(device, non_blocking=True)
            b_y = batch["label"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits, num_logits = model(b_v, b_n, b_m, return_aux=True)
                loss_fused = criterion(logits, b_y)
                loss_num = criterion(num_logits, b_y)
                loss = (loss_fused + args.aux_weight * loss_num) / args.grad_accum
            if scaler is not None:
                scaler.scale(loss).backward()
                if (step_idx % args.grad_accum == 0) or (step_idx == len(train_loader)):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
            else:
                loss.backward()
                if (step_idx % args.grad_accum == 0) or (step_idx == len(train_loader)):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    optimizer.step()
                    optimizer.zero_grad()
            running_loss += (loss.item() * args.grad_accum) * len(b_y)
            steps += len(b_y)

        scheduler.step()
        train_loss = running_loss / steps
        dur = time.time() - t0
        peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

        val_metrics, val_logits, val_targets, val_alphas = evaluate_model(model, val_loader, criterion, device)
        aux_metrics, _, _, _ = evaluate_model(model, val_loader, criterion, device, use_aux_head=True)
        val_f1 = val_metrics["macro_f1"]
        print(
            f"[Epoch {epoch:02d}/{args.epochs:02d}] ({dur:.1f}s, {peak_vram_mb:.0f}MB) | "
            f"TrLoss={train_loss:.4f} | ValAcc={val_metrics['accuracy']*100:.2f}% | ValMF1={val_f1:.4f} | "
            f"FAR={val_metrics['neutral_false_alarm_rate']*100:.2f}% | CongRec={val_metrics['per_class']['Congestion']['recall']*100:.2f}% | "
            f"AuxNumMF1={aux_metrics['macro_f1']:.4f}",
            flush=True,
        )

        training_log.append({
            "epoch": epoch,
            "duration_sec": round(dur, 1),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "train_loss": train_loss,
            "val_metrics": val_metrics,
            "val_aux_num_macro_f1": aux_metrics["macro_f1"],
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_val_metrics, best_val_logits, best_val_targets, best_val_alphas = val_metrics, val_logits, val_targets, val_alphas
            torch.save({
                "epoch": epoch,
                "phase": "Phase-1 V2 + AuxNum",
                "backbone": "x3d_xs",
                "fusion": "adaptive_gmu_focal_aux",
                "feature_schema": "v2",
                "feature_keys": feature_keys,
                "norm_stats_path": "experiments/step6c_feature_v2/train_norm_stats_v2.pt",
                "total_params": total_params,
                "model_state_dict": model.state_dict(),
                "macro_f1": best_val_f1,
                "val_metrics": best_val_metrics,
                "config": "fps12p5_t4_step2",
            }, ckpt_path)
            print(f"  >>> Saved new best checkpoint (Epoch {epoch}, Val Macro-F1={best_val_f1:.4f})", flush=True)

    # Evaluate best checkpoint: Causal modality ablations on Val + Test confirmation
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])

    vis_only_val, _, _, _ = evaluate_model(model, val_loader, criterion, device, zero_num=True)
    num_only_val, _, _, _ = evaluate_model(model, val_loader, criterion, device, zero_vis=True)
    aux_head_val, _, _, _ = evaluate_model(model, val_loader, criterion, device, use_aux_head=True)

    test_ds = Step6CV2Dataset(test_clips, v2_cache, norm_means, norm_stds, is_training=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    test_metrics, test_logits, test_targets, test_alphas = evaluate_model(model, test_loader, criterion, device)

    op_points = search_operating_points(best_val_logits, best_val_targets, test_logits, test_targets)
    gate_analysis = {
        "best_epoch": best_epoch,
        "validation": summarize_gates_by_class(best_val_alphas, best_val_targets),
        "test": summarize_gates_by_class(test_alphas, test_targets),
    }
    ablation_summary = {
        "val_full_multimodal": best_val_metrics,
        "val_visual_only_zero_num": vis_only_val,
        "val_numerical_only_zero_vis": num_only_val,
        "val_aux_numerical_head": aux_head_val,
        "val_entity_type_breakdown": entity_type_breakdown(best_val_logits, best_val_targets, val_clips),
        "test_entity_type_breakdown": entity_type_breakdown(test_logits, test_targets, test_clips),
    }

    print("\n" + "=" * 80)
    print(f"PHASE 6C COMPLETE (Best Epoch {best_epoch})")
    print(f"Val Causal Ablation: Full={best_val_metrics['macro_f1']:.4f} | VisOnly={vis_only_val['macro_f1']:.4f} | NumOnly={num_only_val['macro_f1']:.4f} | AuxHead={aux_head_val['macro_f1']:.4f}")
    for k, lbl in [("raw_tau0", "Raw (tau=0.0)"), ("high_precision", "High-Precision (Val FAR<=8%)")]:
        d = op_points[k]
        v, t = d["val"], d["test"]
        print(f"  {lbl:28s} (tau={d['tau']}) | VAL: Acc={v['accuracy']*100:.2f}%, F1={v['macro_f1']:.4f}, FAR={v['neutral_false_alarm_rate']*100:.2f}% | TEST: Acc={t['accuracy']*100:.2f}%, F1={t['macro_f1']:.4f}, FAR={t['neutral_false_alarm_rate']*100:.2f}%")
    print("=" * 80)

    with open(EXP_DIR / "training_log.json", "w", encoding="utf-8") as f:
        json.dump(training_log, f, indent=2)
    with open(EXP_DIR / "val_metrics.json", "w", encoding="utf-8") as f:
        json.dump(best_val_metrics, f, indent=2)
    with open(EXP_DIR / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)
    with open(EXP_DIR / "operating_points.json", "w", encoding="utf-8") as f:
        json.dump(op_points, f, indent=2)
    with open(EXP_DIR / "modality_gate_analysis.json", "w", encoding="utf-8") as f:
        json.dump(gate_analysis, f, indent=2)
    with open(EXP_DIR / "ablation_summary.json", "w", encoding="utf-8") as f:
        json.dump(ablation_summary, f, indent=2)

    np.save(EXP_DIR / "val_logits.npy", best_val_logits)
    np.save(EXP_DIR / "val_targets.npy", best_val_targets)
    np.save(EXP_DIR / "test_logits.npy", test_logits)
    np.save(EXP_DIR / "test_targets.npy", test_targets)


if __name__ == "__main__":
    main()
