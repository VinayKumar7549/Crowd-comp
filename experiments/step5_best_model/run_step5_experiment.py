#!/usr/bin/env python3
"""
Step 5 Part B: Standalone X3D-XS + Adaptive GMU + Focal Loss (gamma=1.5, ls=0.05)
=================================================================================
Isolated under experiments/step5_best_model/.
- Reuses K=5,000/class balanced manifest (25,000 clips) and frozen Val (7,191) / Test (7,187).
- Mild clip-aligned augmentation keeping Fight limbs intact:
  NO cutout, scale=(0.92, 1.0), brightness=0.18, contrast=0.18, saturation=0.15.
- Modality dropout p=0.10, head_dropout=0.30, Phase 1 lr=2e-4, wd=1e-4.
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from experiments.step1_balanced_resample.run_step1_experiment import compute_full_metrics
from experiments.step3_adaptive_fusion.run_step3_experiment import summarize_gates_by_class
from experiments.step5_best_model.analyze_saved_logits import search_operating_points
from experiments.step5_best_model.model_step5 import CrowdMultimodalStep5

EXP_DIR = PROJECT_ROOT / "experiments" / "step5_best_model"
STEP1_DIR = PROJECT_ROOT / "experiments" / "step1_balanced_resample"
BALANCED_TRAIN_MANIFEST = STEP1_DIR / "balanced_train_manifest.csv"
FULL_MANIFEST_PATH = PROJECT_ROOT / "experiments" / "final_expanded_training" / "supervised_clips_expanded.csv"
NORM_STATS_PATH = PROJECT_ROOT / "final_dataset" / "train_norm_stats.pt"


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FocalLossWithLabelSmoothing(nn.Module):
    def __init__(self, gamma: float = 1.5, label_smoothing: float = 0.05):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits.float(), dim=-1)
        pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1).exp().clamp(1e-6, 1.0)
        ce = F.cross_entropy(logits.float(), targets, reduction="none", label_smoothing=self.label_smoothing)
        loss = ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()


class Step5GentleDataset(Dataset):
    """
    Clip-aligned gentle augmentation preserving Fight limb visibility:
      - scale=(0.92, 1.0), no Cutout/RandomErasing, no H-flip
      - brightness=0.18, contrast=0.18, saturation=0.15
      - numerical noise std=0.015 on upsampled minority copies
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--phase1_epochs", type=int, default=4)
    parser.add_argument("--phase2_epochs", type=int, default=4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--phase1_lr", type=float, default=2e-4)
    parser.add_argument("--phase2_backbone_lr", type=float, default=1e-5)
    parser.add_argument("--phase2_heads_lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--head_dropout", type=float, default=0.30)
    parser.add_argument("--modality_drop_p", type=float, default=0.10)
    parser.add_argument("--focal_gamma", type=float, default=1.5)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    args = parser.parse_args()

    set_seed(42)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 80)
    print(f"STEP 5 STANDALONE: X3D-XS + ADAPTIVE GMU + FOCAL LOSS (gamma={args.focal_gamma}) ON {device}")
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

    train_ds = Step5GentleDataset(balanced_train, norm_means, norm_stds, feature_keys, is_training=True)
    val_ds = Step5GentleDataset(val_clips, norm_means, norm_stds, feature_keys, is_training=False)
    test_ds = Step5GentleDataset(test_clips, norm_means, norm_stds, feature_keys, is_training=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

    model = CrowdMultimodalStep5(
        num_classes=5,
        num_numerical_features=len(feature_keys),
        pretrained_visual=True,
        visual_dropout=0.30,
        head_dropout=args.head_dropout,
        fusion_dim=256,
        modality_drop_p=args.modality_drop_p,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    model.visual_branch.freeze_early_stages()
    phase1_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: CrowdMultimodalStep5 | Total params: {total_params:,} | Phase 1 trainable: {phase1_trainable:,}")

    criterion = FocalLossWithLabelSmoothing(gamma=args.focal_gamma, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.phase1_lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.phase1_epochs, eta_min=1e-5)

    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    total_epochs = args.phase1_epochs + args.phase2_epochs
    best_val_f1 = -1.0
    best_epoch = 0
    best_val_metrics, best_val_logits, best_val_targets, best_val_alphas = None, None, None, None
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
                    loss = criterion(logits, b_y) / args.grad_accum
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
        print(
            f"[Epoch {epoch:02d}/{total_epochs:02d}] {phase_name} ({dur:.1f}s, VRAM={peak_vram_mb:.0f}MB) | "
            f"Train Loss={train_loss:.4f} | Val Loss={val_metrics['loss']:.4f} | "
            f"Val Acc={val_metrics['accuracy']*100:.2f}% | Val Macro-F1={val_f1:.4f} | FAR={val_metrics['neutral_false_alarm_rate']*100:.2f}% | "
            f"BinRec={val_metrics['binary_non_neutral_recall']*100:.2f}%",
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
                "fusion": "adaptive_gmu_focal",
                "total_params": total_params,
                "head_dropout": args.head_dropout,
                "modality_drop_p": args.modality_drop_p,
                "focal_gamma": args.focal_gamma,
                "label_smoothing": args.label_smoothing,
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

    op_points = search_operating_points(best_val_logits, best_val_targets, test_logits, test_targets)

    print("\n" + "=" * 80)
    print(f"STEP 5 FINAL EVALUATION (Best Epoch {best_epoch})")
    for k, lbl in [("raw_tau0", "Raw (tau=0.0)"), ("high_precision", "High-Precision (Val FAR<=8%)"), ("balanced_surveillance", "Balanced Surveillance")]:
        d = op_points[k]
        v, t = d["val"], d["test"]
        print(f"  {lbl:28s} (tau={d['tau']}) | VAL: Acc={v['accuracy']*100:.2f}%, F1={v['macro_f1']:.4f}, FAR={v['neutral_false_alarm_rate']*100:.2f}%, BinRec={v['binary_non_neutral_recall']*100:.2f}% | TEST: Acc={t['accuracy']*100:.2f}%, F1={t['macro_f1']:.4f}, FAR={t['neutral_false_alarm_rate']*100:.2f}%, BinRec={t['binary_non_neutral_recall']*100:.2f}%")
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

    np.save(EXP_DIR / "val_logits.npy", best_val_logits)
    np.save(EXP_DIR / "val_targets.npy", best_val_targets)
    np.save(EXP_DIR / "test_logits.npy", test_logits)
    np.save(EXP_DIR / "test_targets.npy", test_targets)


if __name__ == "__main__":
    main()
