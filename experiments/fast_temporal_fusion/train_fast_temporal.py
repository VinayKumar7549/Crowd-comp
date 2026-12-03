#!/usr/bin/env python3
"""
train_fast_temporal.py
======================
Controlled fine-tuning of the existing multimodal fusion DNN on the 12.5 FPS
configuration (fps12p5_t4_step2; T=4, stride=2, span=7 frames = 0.24s).

Key Guarantees:
1. Exact same neural network architecture (CrowdMultimodalNetwork: MobileNetV3-Small + 21-MLP + 1D Temporal Conv + Masked Temporal Attention).
2. Weights initialized from the proven balanced checkpoint:
   models/best_multimodal_balanced_fusion_fps5_t4_step5.pt
3. Differential learning rates: 1e-5 for visual backbone, 5e-5 for temporal/MLP/heads.
4. Balanced training pool: 100% of minority clips (13,018) + 3,500 entity-diverse Neutral clips.
5. Class-aware WeightedRandomSampler (alpha=1.0) + unweighted CrossEntropy.
6. Validation on 100% human-verified clips from V02, V13, V25, V26, V28.
7. PyTorch AMP mixed precision (batch size 32) on GTX 1650.
8. Bounded 6-8 epochs with early stopping on validation macro-F1.
"""

import sys
import csv
import json
import time
import argparse
from pathlib import Path
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

PROJECT_ROOT = Path(".").resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from multimodal_network import CrowdMultimodalNetwork
from balanced_sampler import (
    CLASS_NAMES,
    build_balanced_training_pool,
    create_class_aware_sampler,
)


class FastTemporalClipsDataset(Dataset):
    """
    Fast PyTorch Dataset caching entity features in memory to maximize GPU utilization.
    """
    def __init__(
        self,
        clips: list[dict],
        norm_means: np.ndarray,
        norm_stds: np.ndarray,
        feature_keys: list[str],
        mode: str = "fusion"
    ):
        self.clips = clips
        self.norm_means = norm_means
        self.norm_stds = norm_stds
        self.feature_keys = feature_keys
        self.mode = mode
        self.entity_features = {}

    def _get_entity_features(self, entity_id: str) -> dict:
        if entity_id not in self.entity_features:
            feat_p = PROJECT_ROOT / "entities" / entity_id / "features.csv"
            if feat_p.exists():
                with open(feat_p, "r", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                self.entity_features[entity_id] = {int(r["frame"]): r for r in rows}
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
        T = len(sampled_frames)

        mask_tensor = torch.tensor(mask_flags, dtype=torch.float32)

        # 1. Visual Tensor [T, 3, 160, 160]
        visual_tensor = torch.zeros((T, 3, 160, 160), dtype=torch.float32)
        if self.mode in ("fusion", "visual_only"):
            edir = PROJECT_ROOT / "entities" / eid / "patches"
            for t, f_num in enumerate(sampled_frames):
                if mask_flags[t] > 0.5:
                    p_path = edir / f"{eid}_f{f_num:04d}.jpg"
                    if p_path.exists():
                        bgr = cv2.imread(str(p_path))
                        if bgr is not None:
                            if bgr.shape[:2] != (160, 160):
                                bgr = cv2.resize(bgr, (160, 160), interpolation=cv2.INTER_LINEAR)
                            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                            visual_tensor[t] = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0

        # 2. Numerical Tensor [T, 21]
        numerical_tensor = torch.zeros((T, len(self.feature_keys)), dtype=torch.float32)
        if self.mode in ("fusion", "numerical_only"):
            feat_by_frame = self._get_entity_features(eid)
            for t, f_num in enumerate(sampled_frames):
                if mask_flags[t] > 0.5 and f_num in feat_by_frame:
                    row = feat_by_frame[f_num]
                    raw_vals = [float(row.get(k, 0.0) or 0.0) for k in self.feature_keys]
                    raw_arr = np.nan_to_num(np.array(raw_vals, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                    norm_vals = (raw_arr - self.norm_means) / self.norm_stds
                    numerical_tensor[t] = torch.from_numpy(norm_vals)

        return {
            "visual": visual_tensor,
            "numerical": numerical_tensor,
            "mask": mask_tensor,
            "label": torch.tensor(label_id, dtype=torch.long),
            "clip_id": item["clip_id"],
            "video_id": item["video_id"],
            "entity_id": eid,
            "class_id": label_id,
        }


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Multimodal DNN on 12.5 FPS temporal configuration")
    parser.add_argument("--epochs", type=int, default=7, help="Number of fine-tuning epochs (default: 7)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--backbone_lr", type=float, default=1e-5, help="Backbone LR (default: 1e-5)")
    parser.add_argument("--heads_lr", type=float, default=5e-5, help="Heads LR (default: 5e-5)")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay (default: 0.01)")
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience (default: 3)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--target_neutral", type=int, default=3500, help="Target Neutral clips in pool")
    parser.add_argument("--init_checkpoint", type=str, default="models/best_multimodal_balanced_fusion_fps5_t4_step5.pt")
    parser.add_argument("--exp_dir", type=str, default="experiments/fast_temporal_fusion")
    parser.add_argument("--save_name", type=str, default="best_multimodal_fast_fusion_fps12p5_t4_step2.pt")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print("=" * 80)
    print("FAST TEMPORAL MULTIMODAL FINE-TUNING (fps12p5_t4_step2)")
    print(f"Base Checkpoint: {args.init_checkpoint}")
    print(f"Differential LR: Backbone={args.backbone_lr}, Heads={args.heads_lr} | Epochs: {args.epochs}")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    exp_dir = PROJECT_ROOT / args.exp_dir
    exp_dir.mkdir(parents=True, exist_ok=True)
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load split manifest
    with open(PROJECT_ROOT / "final_dataset" / "split_manifest.json", "r", encoding="utf-8") as f:
        split_meta = json.load(f)
    train_videos = set(split_meta["video_level_splits"]["train_videos"])
    val_videos = set(split_meta["video_level_splits"]["val_videos"])

    # 2. Load norm stats
    norm_stats = torch.load(PROJECT_ROOT / "final_dataset" / "train_norm_stats.pt", map_location="cpu", weights_only=True)
    norm_means = norm_stats["means"].numpy()
    norm_stds = norm_stats["stds"].numpy()
    feature_keys = norm_stats["feature_keys"]

    # 3. Load 12.5 FPS clips
    manifest_p = PROJECT_ROOT / "final_dataset" / "supervised_clips_manifest.csv"
    print(f"Filtering clips from {manifest_p} for config 'fps12p5_t4_step2'...")
    raw_train_clips = []
    val_clips = []

    with open(manifest_p, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["config_name"] != "fps12p5_t4_step2" or int(r["is_supervised_valid"]) != 1:
                continue
            vid = r["video_id"]
            prov = r["label_provenance"]
            if vid in train_videos:
                raw_train_clips.append(r)
            elif vid in val_videos and prov == "manual_verified":
                val_clips.append(r)

    print(f"Raw Train Clips: {len(raw_train_clips):,} | Val Manual Clips: {len(val_clips):,}")

    # 4. Construct Balanced Training Pool
    selected_csv = exp_dir / "selected_train_samples.csv"
    train_clips, pool_stats = build_balanced_training_pool(
        raw_train_clips,
        target_neutral=args.target_neutral,
        seed=args.seed,
        output_csv_path=selected_csv,
    )
    print(f"\n[Balanced Pool] Retained {len(train_clips):,} clips ({pool_stats['minority_retained']:,} minority, {pool_stats['neutral_retained']:,} neutral).")
    with open(exp_dir / "class_counts_before_after.json", "w", encoding="utf-8") as f:
        json.dump(pool_stats, f, indent=2)

    # 5. Sampler Initialization
    train_sampler, sampler_stats = create_class_aware_sampler(
        train_clips,
        alpha=1.0,
        seed=args.seed,
        num_samples=len(train_clips),
    )
    with open(exp_dir / "sampler_statistics.json", "w", encoding="utf-8") as f:
        json.dump(sampler_stats, f, indent=2)

    train_ds = FastTemporalClipsDataset(train_clips, norm_means, norm_stds, feature_keys, mode="fusion")
    val_ds = FastTemporalClipsDataset(val_clips, norm_means, norm_stds, feature_keys, mode="fusion")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    # 6. Initialize Network from 5 FPS balanced checkpoint
    print(f"\nLoading weights from base checkpoint: {args.init_checkpoint}...")
    base_ckpt = torch.load(PROJECT_ROOT / args.init_checkpoint, map_location=device, weights_only=False)

    model = CrowdMultimodalNetwork(
        num_classes=5,
        num_numerical_features=len(feature_keys),
        mode="fusion",
        pretrained_visual=False,
    ).to(device)

    model.load_state_dict(base_ckpt["model_state_dict"])
    print("Checkpoint weights loaded successfully into exact same architecture!")

    # 7. Optimizer with Differential Learning Rate
    backbone_params = list(model.visual_branch.features.parameters())
    backbone_ids = set(id(p) for p in backbone_params)
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.backbone_lr, "weight_decay": args.weight_decay},
        {"params": head_params, "lr": args.heads_lr, "weight_decay": args.weight_decay},
    ])

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda') if device.type == "cuda" else None

    # Zero-shot baseline evaluation on 12.5 FPS val set
    print("\nRunning Zero-Shot (Epoch 0) Evaluation on 12.5 FPS Val set...", flush=True)
    model.eval()
    val_logits_list, val_targets_list = [], []
    with torch.no_grad():
        for batch in val_loader:
            v_t = batch["visual"].to(device, non_blocking=True)
            n_t = batch["numerical"].to(device, non_blocking=True)
            m_t = batch["mask"].to(device, non_blocking=True)
            targets = batch["label"].to(device, non_blocking=True)

            with torch.amp.autocast('cuda') if device.type == "cuda" else torch.nullcontext():
                logits = model(v_t, n_t, m_t)

            val_logits_list.append(logits.cpu())
            val_targets_list.append(targets.cpu())

    epoch0_logits = torch.cat(val_logits_list, dim=0).numpy()
    epoch0_targets = torch.cat(val_targets_list, dim=0).numpy()
    epoch0_preds = np.argmax(epoch0_logits, axis=1)

    p_m0, r_m0, f1_m0, _ = precision_recall_fscore_support(epoch0_targets, epoch0_preds, average="macro", zero_division=0)
    acc0 = accuracy_score(epoch0_targets, epoch0_preds)
    print(f"Zero-Shot Baseline (Epoch 0): Macro-F1 = {f1_m0:.4f} | Macro-Rec = {r_m0:.4f} | Acc = {acc0:.4f}", flush=True)

    best_macro_f1 = f1_m0
    best_epoch = 0
    patience_counter = 0
    training_history = [{
        "epoch": 0,
        "train_loss": None,
        "val_macro_f1": float(f1_m0),
        "val_macro_recall": float(r_m0),
        "val_macro_precision": float(p_m0),
        "val_accuracy": float(acc0),
    }]

    best_val_logits = epoch0_logits
    best_val_targets = epoch0_targets

    best_ckpt_state = {
        "epoch": 0,
        "model_state_dict": {k: v.cpu().clone() for k, v in model.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
        "val_macro_f1": float(f1_m0),
        "val_macro_recall": float(r_m0),
        "val_macro_precision": float(p_m0),
        "val_accuracy": float(acc0),
        "config": "fps12p5_t4_step2",
        "mode": "fusion",
        "feature_keys": feature_keys,
    }

    # 8. Training Loop
    start_time = time.time()
    for ep in range(1, args.epochs + 1):
        ep_start = time.time()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for b_idx, batch in enumerate(train_loader):
            v_t = batch["visual"].to(device, non_blocking=True)
            n_t = batch["numerical"].to(device, non_blocking=True)
            m_t = batch["mask"].to(device, non_blocking=True)
            targets = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad()

            if scaler is not None:
                with torch.amp.autocast('cuda'):
                    logits = model(v_t, n_t, m_t)
                    loss = criterion(logits, targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(v_t, n_t, m_t)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()

            running_loss += loss.item()
            n_batches += 1

            if (b_idx + 1) % 100 == 0 or (b_idx + 1) == len(train_loader):
                print(f"  [Ep {ep:2d}/{args.epochs}] Batch {b_idx+1:4d}/{len(train_loader)} - Batch Loss: {loss.item():.4f} (Avg: {running_loss/n_batches:.4f})", flush=True)

        scheduler.step()
        train_loss = running_loss / max(1, n_batches)

        # Validation
        model.eval()
        v_logits, v_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                v_t = batch["visual"].to(device, non_blocking=True)
                n_t = batch["numerical"].to(device, non_blocking=True)
                m_t = batch["mask"].to(device, non_blocking=True)
                targets = batch["label"].to(device, non_blocking=True)

                with torch.amp.autocast('cuda') if device.type == "cuda" else torch.nullcontext():
                    logits = model(v_t, n_t, m_t)

                v_logits.append(logits.cpu())
                v_targets.append(targets.cpu())

        cat_logits = torch.cat(v_logits, dim=0).numpy()
        cat_targets = torch.cat(v_targets, dim=0).numpy()
        preds = np.argmax(cat_logits, axis=1)

        p_m, r_m, f1_m, _ = precision_recall_fscore_support(cat_targets, preds, average="macro", zero_division=0)
        p_w, r_w, f1_w, _ = precision_recall_fscore_support(cat_targets, preds, average="weighted", zero_division=0)
        acc = accuracy_score(cat_targets, preds)
        ep_duration = time.time() - ep_start

        log_line = f"Epoch {ep:2d}/{args.epochs} [{ep_duration:4.1f}s] - Loss: {train_loss:.4f} | Val Macro-F1: {f1_m:.4f} | Val Macro-Rec: {r_m:.4f} | Val Acc: {acc:.4f}"
        print(log_line, flush=True)

        with open(exp_dir / "live_progress.txt", "a", encoding="utf-8") as pf:
            pf.write(log_line + "\n")

        training_history.append({
            "epoch": ep,
            "train_loss": float(train_loss),
            "val_macro_f1": float(f1_m),
            "val_macro_recall": float(r_m),
            "val_macro_precision": float(p_m),
            "val_weighted_f1": float(f1_w),
            "val_accuracy": float(acc),
            "duration_seconds": float(ep_duration)
        })

        if f1_m > best_macro_f1:
            improvement = f1_m - best_macro_f1
            best_macro_f1 = f1_m
            best_epoch = ep
            patience_counter = 0
            best_val_logits = cat_logits
            best_val_targets = cat_targets

            p_per, r_per, f_per, _ = precision_recall_fscore_support(cat_targets, preds, average=None, zero_division=0)
            cm = confusion_matrix(cat_targets, preds, labels=list(range(5))).tolist()

            best_ckpt_state = {
                "epoch": ep,
                "model_state_dict": {k: v.cpu().clone() for k, v in model.state_dict().items()},
                "optimizer_state_dict": optimizer.state_dict(),
                "val_macro_f1": float(f1_m),
                "val_macro_recall": float(r_m),
                "val_macro_precision": float(p_m),
                "val_weighted_f1": float(f1_w),
                "val_accuracy": float(acc),
                "per_class_recall": {CLASS_NAMES[c]: float(r_per[c]) for c in range(5)},
                "per_class_precision": {CLASS_NAMES[c]: float(p_per[c]) for c in range(5)},
                "per_class_f1": {CLASS_NAMES[c]: float(f_per[c]) for c in range(5)},
                "confusion_matrix": cm,
                "config": "fps12p5_t4_step2",
                "mode": "fusion",
                "feature_keys": feature_keys,
                "training_strategy": "fine_tuned_balanced_fast_temporal",
            }
            print(f"  -> NEW BEST Macro-F1: {best_macro_f1:.4f} (+{improvement:.4f}). Checkpoint staged.")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"  -> Early stopping triggered (no improvement in {args.patience} epochs).")
                break

    total_training_time = time.time() - start_time
    print(f"\nTraining completed in {total_training_time:.1f}s. Best Epoch: {best_epoch} with Macro-F1: {best_macro_f1:.4f}")

    # 9. Save Best Model Checkpoint
    target_ckpt_path = models_dir / args.save_name
    exp_ckpt_path = exp_dir / args.save_name
    torch.save(best_ckpt_state, target_ckpt_path)
    torch.save(best_ckpt_state, exp_ckpt_path)
    print(f"Saved best checkpoint to: {target_ckpt_path} and {exp_ckpt_path}")

    # 10. Save Training Artifacts
    np.save(exp_dir / "val_logits.npy", best_val_logits)
    np.save(exp_dir / "val_targets.npy", best_val_targets)

    with open(exp_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump({
            "args": vars(args),
            "best_epoch": best_epoch,
            "best_macro_f1": float(best_macro_f1),
            "total_time_seconds": float(total_training_time),
            "history": training_history,
        }, f, indent=2)

    with open(exp_dir / "best_validation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(best_ckpt_state, f, indent=2)

    print("All training artifacts saved successfully.")

if __name__ == "__main__":
    main()
