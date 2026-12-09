#!/usr/bin/env python3
"""
Step 4 Experiment: Anti-Memorization & Modality-Balancing Fixes
===============================================================
Isolated under experiments/step4_generalization_fix/.
Applies 4 targeted fixes on top of Step 3:
  1. Stronger temporally-consistent spatial/color/cutout augmentation (no H-flip).
  2. Modality dropout (p=0.20) on visual stream h_vis during training.
  3. Stronger regularization: Phase1 lr=1e-4, weight_decay=5e-4, head_dropout=0.45, label_smoothing=0.08.
  4. Constrained Validation calibration (Val FAR <= 15%) evaluated after raw tau=0.0.
"""

import argparse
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
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from experiments.step1_balanced_resample.run_step1_experiment import compute_full_metrics
from experiments.step3_adaptive_fusion.run_step3_experiment import summarize_gates_by_class
from experiments.step4_generalization_fix.model_step4 import CrowdMultimodalStep4

EXP_DIR = PROJECT_ROOT / "experiments" / "step4_generalization_fix"
STEP1_DIR = PROJECT_ROOT / "experiments" / "step1_balanced_resample"
BALANCED_TRAIN_MANIFEST = STEP1_DIR / "balanced_train_manifest.csv"
FULL_MANIFEST_PATH = PROJECT_ROOT / "experiments" / "final_expanded_training" / "supervised_clips_expanded.csv"
NORM_STATS_PATH = PROJECT_ROOT / "final_dataset" / "train_norm_stats.pt"

CLASS_NAMES = ["Neutral", "Panic", "Fight", "Congestion", "Abnormal"]


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Step4AugmentedDataset(Dataset):
    """
    Reuses Step 1 balanced manifest (25,000 clips) and frozen Val/Test splits.
    During training, applies IDENTICAL spatial crop/scale (0.82-1.0), color jitter,
    and random cutout (p=0.25, 10-15% box) across all T=4 observed frames of a clip.
    No horizontal flips (preserves x-kinematics parity).
    """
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
        self.entity_features = {}

    def _get_entity_features(self, entity_id: str) -> dict:
        if entity_id not in self.entity_features:
            feat_p = PROJECT_ROOT / "entities" / entity_id / "features.csv"
            if feat_p.exists():
                with open(feat_p, "r", encoding="utf-8") as f:
                    self.entity_features[entity_id] = {int(r["frame"]): r for r in csv.DictReader(f)}
            else:
                self.entity_features[entity_id] = {}
        return self.entity_features[entity_id]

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

        # Sample clip-level temporally consistent visual transform parameters
        if self.is_training:
            area_scale = random.uniform(0.82, 1.0)
            ratio = random.uniform(0.92, 1.08)
            ch = min(160, max(128, int(round(160.0 * math.sqrt(area_scale / ratio)))))
            cw = min(160, max(128, int(round(160.0 * math.sqrt(area_scale * ratio)))))
            top = random.randint(0, 160 - ch)
            left = random.randint(0, 160 - cw)

            b_fac = 1.0 + random.uniform(-0.25, 0.25)
            c_fac = 1.0 + random.uniform(-0.25, 0.25)
            s_fac = 1.0 + random.uniform(-0.20, 0.20)
            h_fac = random.uniform(-0.04, 0.04)

            do_cutout = random.random() < 0.25
            if do_cutout:
                cut_h = random.randint(16, 24)  # 10%-15% of 160
                cut_w = random.randint(16, 24)
                cut_y = random.randint(0, 160 - cut_h)
                cut_x = random.randint(0, 160 - cut_w)

        visual_tensor = torch.zeros((T, 3, 160, 160), dtype=torch.float32)
        edir = PROJECT_ROOT / "entities" / eid / "patches"
        h_shift = int(round(h_fac * 180.0)) if self.is_training else 0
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
                            if h_shift != 0 or abs(s_fac - 1.0) > 1e-3:
                                hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
                                if h_shift != 0:
                                    hsv[:, :, 0] = ((hsv[:, :, 0].astype(np.int16) + h_shift) % 180).astype(np.uint8)
                                if abs(s_fac - 1.0) > 1e-3:
                                    hsv[:, :, 1] = np.clip(hsv[:, :, 1].astype(np.float32) * s_fac, 0, 255).astype(np.uint8)
                                bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
                            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
                            rgb = np.clip(rgb * c_fac + (b_fac - 1.0) * 128.0, 0.0, 255.0)
                            if do_cutout:
                                rgb[cut_y:cut_y + cut_h, cut_x:cut_x + cut_w, :] = 0.0
                            visual_tensor[t] = torch.from_numpy(rgb.transpose(2, 0, 1)) / 255.0
                        else:
                            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                            visual_tensor[t] = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0

        numerical_tensor = torch.zeros((T, len(self.feature_keys)), dtype=torch.float32)
        feat_by_frame = self._get_entity_features(eid)
        for t, f_num in enumerate(sampled_frames):
            if mask_flags[t] > 0.5 and f_num in feat_by_frame:
                row = feat_by_frame[f_num]
                raw_vals = [float(row.get(k, 0.0) or 0.0) for k in self.feature_keys]
                raw_arr = np.nan_to_num(np.array(raw_vals, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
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


def evaluate_model(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    all_logits, all_targets, all_alphas = [], [], []
    with torch.no_grad():
        for batch in loader:
            b_v = batch["visual"].to(device, non_blocking=True)
            b_n = batch["numerical"].to(device, non_blocking=True)
            b_m = batch["mask"].to(device, non_blocking=True)
            b_y = batch["label"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits, alpha, _ = model(b_v, b_n, b_m, return_gates=True)
                loss = criterion(logits.float(), b_y)
            total_loss += loss.item() * len(b_y)
            all_logits.append(logits.float().cpu().numpy())
            all_targets.append(b_y.cpu().numpy())
            all_alphas.append(alpha.float().cpu().numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    alphas_np = np.concatenate(all_alphas, axis=0)
    metrics = compute_full_metrics(logits_np, targets_np, loss=total_loss / len(targets_np))
    return metrics, logits_np, targets_np, alphas_np


def constrained_validation_calibration(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    test_logits: np.ndarray,
    test_targets: np.ndarray,
    max_far: float = 0.15,
) -> dict:
    """
    Tune constrained calibration on Frozen Validation logits ONLY:
      1) 1-parameter prior-shift tau: logits + tau * log(val_prior) subject to Val FAR <= 15%
      2) Constrained class bias calibration: tau prior-shift + Congestion logit boost delta_c
         subject to Val FAR <= 15% and maximizing Val Macro-F1.
    """
    counts = np.bincount(val_targets, minlength=5).astype(np.float64)
    val_prior = counts / np.sum(counts)
    log_prior = np.log(val_prior + 1e-12)

    # (a) 1-parameter prior-shift tau constrained by Val FAR <= max_far
    best_tau = 0.0
    best_tau_val = None
    for tau in [round(0.05 * i, 2) for i in range(0, 21)]:
        m = compute_full_metrics(val_logits + tau * log_prior, val_targets)
        if m["neutral_false_alarm_rate"] <= max_far:
            if best_tau_val is None or m["macro_f1"] > best_tau_val["macro_f1"]:
                best_tau = tau
                best_tau_val = m
    if best_tau_val is None:
        best_tau_val = compute_full_metrics(val_logits, val_targets)
    best_tau_test = compute_full_metrics(test_logits + best_tau * log_prior, test_targets)

    # (b) Constrained 2-parameter (tau, congestion_boost) on Val only (Val FAR <= max_far)
    best_pair = (best_tau, 0.0)
    best_pair_val = best_tau_val
    for tau in [round(0.1 * i, 2) for i in range(0, 11)]:
        for dc in [round(0.25 * j, 2) for j in range(0, 17)]:
            bias = tau * log_prior.copy()
            bias[3] += dc  # Congestion logit offset
            m = compute_full_metrics(val_logits + bias, val_targets)
            if m["neutral_false_alarm_rate"] <= max_far and m["macro_f1"] > best_pair_val["macro_f1"]:
                best_pair = (tau, dc)
                best_pair_val = m

    final_bias = best_pair[0] * log_prior.copy()
    final_bias[3] += best_pair[1]
    best_pair_test = compute_full_metrics(test_logits + final_bias, test_targets)

    return {
        "max_val_far_constraint": max_far,
        "val_empirical_prior": val_prior.tolist(),
        "prior_shift_only": {
            "selected_tau": best_tau,
            "val_metrics": best_tau_val,
            "test_metrics": best_tau_test,
        },
        "constrained_congestion_calibrated": {
            "selected_tau": best_pair[0],
            "congestion_boost": best_pair[1],
            "bias_vector": final_bias.tolist(),
            "val_metrics": best_pair_val,
            "test_metrics": best_pair_test,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--phase1_epochs", type=int, default=4)
    parser.add_argument("--phase2_epochs", type=int, default=4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--phase1_lr", type=float, default=1e-4)
    parser.add_argument("--phase2_backbone_lr", type=float, default=1e-5)
    parser.add_argument("--phase2_heads_lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--head_dropout", type=float, default=0.45)
    parser.add_argument("--label_smoothing", type=float, default=0.08)
    parser.add_argument("--modality_drop_p", type=float, default=0.20)
    parser.add_argument("--noise_std", type=float, default=0.015)
    args = parser.parse_args()

    set_seed(42)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 80)
    print(f"STEP 4 EXPERIMENT: ANTI-MEMORIZATION + MODALITY DROPOUT ON {device}")
    print(f"Phase1 LR={args.phase1_lr}, WD={args.weight_decay}, HeadDrop={args.head_dropout}, LS={args.label_smoothing}, ModDrop={args.modality_drop_p}")
    print("=" * 80)

    norm_stats = torch.load(NORM_STATS_PATH, map_location="cpu", weights_only=True)
    norm_means = norm_stats["means"].numpy()
    norm_stds = norm_stats["stds"].numpy()
    feature_keys = list(norm_stats["feature_keys"])

    with open(BALANCED_TRAIN_MANIFEST, "r", encoding="utf-8") as f:
        balanced_train = list(csv.DictReader(f))

    val_clips, test_clips = [], []
    with open(FULL_MANIFEST_PATH, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["is_supervised_valid"]) != 1:
                continue
            part = r["partition"]
            if part == "val" and int(r["is_historical_eval"]) == 1:
                val_clips.append(r)
            elif part == "test" and int(r["is_historical_eval"]) == 1:
                test_clips.append(r)

    assert len(balanced_train) == 25000
    assert len(val_clips) == 7191
    assert len(test_clips) == 7187

    train_ds = Step4AugmentedDataset(balanced_train, norm_means, norm_stds, feature_keys, is_training=True, upsample_noise_std=args.noise_std)
    val_ds = Step4AugmentedDataset(val_clips, norm_means, norm_stds, feature_keys, is_training=False, upsample_noise_std=0.0)
    test_ds = Step4AugmentedDataset(test_clips, norm_means, norm_stds, feature_keys, is_training=False, upsample_noise_std=0.0)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

    model = CrowdMultimodalStep4(
        num_classes=5,
        num_numerical_features=len(feature_keys),
        pretrained_visual=True,
        visual_dropout=0.3,
        head_dropout=args.head_dropout,
        fusion_dim=256,
        modality_drop_p=args.modality_drop_p,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())

    model.visual_branch.freeze_early_stages()
    phase1_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: CrowdMultimodalStep4 | Total params: {total_params:,} | Phase 1 trainable: {phase1_trainable:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.phase1_lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.phase1_epochs, eta_min=1e-5)

    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    total_epochs = args.phase1_epochs + args.phase2_epochs
    best_val_f1 = -1.0
    best_epoch = 0
    best_val_metrics = None
    best_val_logits = None
    best_val_targets = None
    best_val_alphas = None
    patience_counter = 0
    training_log = []
    phase_name = "Phase 1 (Freeze X3D blocks[0..3])"
    ckpt_path = EXP_DIR / "best_checkpoint.pt"

    for epoch in range(1, total_epochs + 1):
        if epoch == args.phase1_epochs + 1:
            phase_name = "Phase 2 (Full X3D-XS Fine-tune)"
            model.visual_branch.unfreeze_all_stages()
            bb_params = model.visual_branch.backbone_parameters()
            hd_params = (
                list(model.visual_branch.visual_proj.parameters())
                + list(model.numerical_branch.parameters())
                + list(model.adaptive_fusion.parameters())
                + list(model.classifier.parameters())
            )
            optimizer = torch.optim.AdamW([
                {"params": bb_params, "lr": args.phase2_backbone_lr},
                {"params": hd_params, "lr": args.phase2_heads_lr},
            ], weight_decay=args.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.phase2_epochs, eta_min=1e-6)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        model.train()
        model.visual_branch.set_train_mode(phase1=(epoch <= args.phase1_epochs))

        running_loss = 0.0
        steps = 0
        t0 = time.time()
        optimizer.zero_grad()

        for step_idx, batch in enumerate(train_loader, start=1):
            b_v = batch["visual"].to(device, non_blocking=True)
            b_n = batch["numerical"].to(device, non_blocking=True)
            b_m = batch["mask"].to(device, non_blocking=True)
            b_y = batch["label"].to(device, non_blocking=True)

            if scaler is not None:
                with torch.amp.autocast("cuda"):
                    logits = model(b_v, b_n, b_m)
                    loss = criterion(logits.float(), b_y) / args.grad_accum
                scaler.scale(loss).backward()
                if (step_idx % args.grad_accum == 0) or (step_idx == len(train_loader)):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
            else:
                logits = model(b_v, b_n, b_m)
                loss = criterion(logits, b_y) / args.grad_accum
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
        val_f1 = val_metrics["macro_f1"]
        val_cong_rec = val_metrics["per_class"]["Congestion"]["recall"]
        print(
            f"[Epoch {epoch:02d}/{total_epochs:02d}] {phase_name} ({dur:.1f}s, VRAM={peak_vram_mb:.0f}MB) | "
            f"Train Loss={train_loss:.4f} | Val Loss={val_metrics['loss']:.4f} | "
            f"Val Acc={val_metrics['accuracy']*100:.2f}% | Val Macro-F1={val_f1:.4f} | "
            f"FAR={val_metrics['neutral_false_alarm_rate']*100:.2f}% | Val Cong Rec={val_cong_rec*100:.2f}%",
            flush=True,
        )

        training_log.append({
            "epoch": epoch,
            "phase": phase_name,
            "duration_sec": round(dur, 1),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "train_loss": train_loss,
            "val_metrics": val_metrics,
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_val_metrics = val_metrics
            best_val_logits = val_logits
            best_val_targets = val_targets
            best_val_alphas = val_alphas
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "phase": phase_name,
                "backbone": "x3d_xs",
                "fusion": "adaptive_gmu_modality_drop",
                "total_params": total_params,
                "head_dropout": args.head_dropout,
                "label_smoothing": args.label_smoothing,
                "modality_drop_p": args.modality_drop_p,
                "model_state_dict": model.state_dict(),
                "macro_f1": best_val_f1,
                "val_metrics": best_val_metrics,
                "config": "fps12p5_t4_step2",
            }, ckpt_path)
            print(f"  >>> Saved new best checkpoint (Epoch {epoch}, Val Macro-F1={best_val_f1:.4f})", flush=True)
        else:
            patience_counter += 1
            print(f"  --- No improvement ({patience_counter}/{args.patience})", flush=True)
            if patience_counter >= args.patience:
                print(f"[Early Stopping] Triggered at Epoch {epoch}", flush=True)
                break

    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_metrics, test_logits, test_targets, test_alphas = evaluate_model(model, test_loader, criterion, device)

    gate_analysis = {
        "best_epoch": best_epoch,
        "validation": summarize_gates_by_class(best_val_alphas, best_val_targets),
        "test": summarize_gates_by_class(test_alphas, test_targets),
    }

    calib_res = constrained_validation_calibration(best_val_logits, best_val_targets, test_logits, test_targets, max_far=0.15)

    print("\n" + "=" * 80)
    print(f"STEP 4 FINAL EVALUATION (Best Epoch {best_epoch}, tau=0.0)")
    print(f"VAL : Acc={best_val_metrics['accuracy']*100:.2f}% | Macro-F1={best_val_metrics['macro_f1']:.4f} | FAR={best_val_metrics['neutral_false_alarm_rate']*100:.2f}% | CongRec={best_val_metrics['per_class']['Congestion']['recall']*100:.2f}%")
    print(f"TEST: Acc={test_metrics['accuracy']*100:.2f}% | Macro-F1={test_metrics['macro_f1']:.4f} | FAR={test_metrics['neutral_false_alarm_rate']*100:.2f}% | CongRec={test_metrics['per_class']['Congestion']['recall']*100:.2f}%")
    p1 = calib_res["prior_shift_only"]
    p2 = calib_res["constrained_congestion_calibrated"]
    print(f"CALIB (prior_shift tau={p1['selected_tau']}): Val Macro-F1={p1['val_metrics']['macro_f1']:.4f} (FAR={p1['val_metrics']['neutral_false_alarm_rate']*100:.2f}%) | Test Macro-F1={p1['test_metrics']['macro_f1']:.4f}, Acc={p1['test_metrics']['accuracy']*100:.2f}%, FAR={p1['test_metrics']['neutral_false_alarm_rate']*100:.2f}%")
    print(f"CALIB (tau={p2['selected_tau']}, cong_boost={p2['congestion_boost']}): Val Macro-F1={p2['val_metrics']['macro_f1']:.4f} (FAR={p2['val_metrics']['neutral_false_alarm_rate']*100:.2f}%, CongRec={p2['val_metrics']['per_class']['Congestion']['recall']*100:.2f}%) | Test Macro-F1={p2['test_metrics']['macro_f1']:.4f}, Acc={p2['test_metrics']['accuracy']*100:.2f}%, FAR={p2['test_metrics']['neutral_false_alarm_rate']*100:.2f}%")
    print("=" * 80)

    with open(EXP_DIR / "training_log.json", "w", encoding="utf-8") as f:
        json.dump(training_log, f, indent=2)
    with open(EXP_DIR / "val_metrics.json", "w", encoding="utf-8") as f:
        json.dump(best_val_metrics, f, indent=2)
    with open(EXP_DIR / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)
    with open(EXP_DIR / "modality_gate_analysis.json", "w", encoding="utf-8") as f:
        json.dump(gate_analysis, f, indent=2)
    with open(EXP_DIR / "calibration_check.json", "w", encoding="utf-8") as f:
        json.dump(calib_res, f, indent=2)

    np.save(EXP_DIR / "val_logits.npy", best_val_logits)
    np.save(EXP_DIR / "val_targets.npy", best_val_targets)
    np.save(EXP_DIR / "test_logits.npy", test_logits)
    np.save(EXP_DIR / "test_targets.npy", test_targets)


if __name__ == "__main__":
    main()
