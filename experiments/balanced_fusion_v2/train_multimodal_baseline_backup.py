#!/usr/bin/env python3
"""
train_multimodal.py
===================
End-to-end Leakage-Free Multimodal Training Pipeline for Crowd Behaviour Recognition.

Key Guarantees:
1. Strict Video-Level Split: Zero data leakage between Train, Val, and Test.
2. Normalization: Fitted strictly on training observations.
3. Provenance Integrity: Val and Test sets evaluate strictly on 100% human-verified ground-truth.
4. Class-Imbalance Handling: Inverse class frequency weighted Cross-Entropy.
5. VRAM Optimization for GTX 1650 (4 GB):
   - PyTorch AMP mixed precision (torch.amp.autocast('cuda') + GradScaler).
   - Batch size 16 (peak VRAM ~1.4 GB).
6. Early Stopping & Checkpoint Saving:
   - Tracks Validation Macro-F1 and saves `models/best_multimodal_<config>.pt`.
"""

import os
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
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from multimodal_network import CrowdMultimodalNetwork


class SupervisedClipsDataset(Dataset):
    """
    PyTorch Dataset loading pre-indexed clips from `supervised_clips_manifest.csv`.
    """
    def __init__(
        self,
        clips: list[dict],
        norm_means: torch.Tensor,
        norm_stds: torch.Tensor,
        feature_keys: list[str],
        mode: str = "fusion"
    ):
        self.clips = clips
        self.norm_means = norm_means.numpy()
        self.norm_stds = norm_stds.numpy()
        self.feature_keys = feature_keys
        self.mode = mode

        # Cache features per entity to avoid reading CSV repeatedly
        self.entity_features = {}

    def _get_entity_features(self, entity_id: str) -> dict:
        if entity_id not in self.entity_features:
            feat_p = Path(f"entities/{entity_id}/features.csv")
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
        if self.mode in ("fusion", "visual_only"):
            visual_tensor = torch.zeros((T, 3, 160, 160), dtype=torch.float32)
            edir = Path(f"entities/{eid}/patches")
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
        else:
            visual_tensor = torch.zeros((1,), dtype=torch.float32)

        # 2. Numerical Tensor [T, 21]
        if self.mode in ("fusion", "numerical_only"):
            numerical_tensor = torch.zeros((T, len(self.feature_keys)), dtype=torch.float32)
            feat_by_frame = self._get_entity_features(eid)
            for t, f_num in enumerate(sampled_frames):
                if mask_flags[t] > 0.5 and f_num in feat_by_frame:
                    row = feat_by_frame[f_num]
                    raw_vals = []
                    for k in self.feature_keys:
                        v = float(row.get(k, 0.0) or 0.0)
                        if np.isnan(v) or np.isinf(v):
                            v = 0.0
                        raw_vals.append(v)
                    norm_vals = (np.array(raw_vals, dtype=np.float32) - self.norm_means) / self.norm_stds
                    numerical_tensor[t] = torch.from_numpy(norm_vals)
        else:
            numerical_tensor = torch.zeros((1,), dtype=torch.float32)

        return {
            "visual": visual_tensor,
            "numerical": numerical_tensor,
            "mask": mask_tensor,
            "label": torch.tensor(label_id, dtype=torch.long),
            "clip_id": item["clip_id"],
            "video_id": item["video_id"],
            "entity_id": eid,
            "behaviour_label": item["behaviour_label"],
            "label_provenance": item["label_provenance"]
        }


def main():
    parser = argparse.ArgumentParser(description="Train Multimodal Crowd Behaviour DNN")
    parser.add_argument("--config", type=str, default="fps5_t4_step5", help="Sampling config (default: fps5_t4_step5)")
    parser.add_argument("--mode", type=str, default="fusion", choices=["fusion", "visual_only", "numerical_only"], help="Ablation mode")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate (default: 3e-4)")
    parser.add_argument("--weight_decay", type=float, default=1e-2, help="Weight decay (default: 1e-2)")
    parser.add_argument("--max_train_samples", type=int, default=None, help="Optional max train samples for quick testing")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (epochs)")
    args = parser.parse_args()

    print("=" * 80)
    print(f"MULTIMODAL TRAINING — Mode: {args.mode.upper()} | Config: {args.config}")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # Paths
    project_root = Path(".").resolve()
    manifest_path = project_root / "final_dataset" / "supervised_clips_manifest.csv"
    split_path = project_root / "final_dataset" / "split_manifest.json"
    norm_path = project_root / "final_dataset" / "train_norm_stats.pt"
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load split manifest
    with open(split_path, "r", encoding="utf-8") as f:
        split_meta = json.load(f)

    train_videos = set(split_meta["video_level_splits"]["train_videos"])
    val_videos = set(split_meta["video_level_splits"]["val_videos"])
    test_videos = set(split_meta["video_level_splits"]["test_videos"])

    # 2. Load normalization stats
    norm_stats = torch.load(norm_path, map_location="cpu", weights_only=True)
    norm_means = norm_stats["means"]
    norm_stds = norm_stats["stds"]
    feature_keys = norm_stats["feature_keys"]

    # 3. Load manifest clips
    print(f"Loading clips from {manifest_path} for config {args.config}...")
    train_clips = []
    val_clips = []

    with open(manifest_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["config_name"] != args.config:
                continue
            if int(r["is_supervised_valid"]) != 1:
                continue
            vid = r["video_id"]
            prov = r["label_provenance"]

            if vid in train_videos:
                train_clips.append(r)
            elif vid in val_videos and prov == "manual_verified":
                val_clips.append(r)

    print(f"Loaded {len(train_clips):,} train clips and {len(val_clips):,} val clips.")

    # Class balance check & Loss weights
    train_class_counts = Counter(int(r["class_id"]) for r in train_clips)
    print("Train Class Distribution (0:Neutral, 1:Panic, 2:Fight, 3:Congestion, 4:Abnormal):")
    for c in range(5):
        print(f"  Class {c}: {train_class_counts.get(c, 0):>6} clips")

    # Compute inverse class frequency weights
    total_train = len(train_clips)
    class_weights = torch.zeros(5, dtype=torch.float32)
    for c in range(5):
        cnt = train_class_counts.get(c, 1)
        w = total_train / (5.0 * cnt)
        class_weights[c] = min(w, 12.0)  # clamp to max 12.0 to avoid extreme loss swings

    print(f"\nComputed Class Weights for Loss: {class_weights.tolist()}")

    # Subsample training clips if requested
    if args.max_train_samples and len(train_clips) > args.max_train_samples:
        np.random.seed(42)
        idx = np.random.choice(len(train_clips), args.max_train_samples, replace=False)
        train_clips = [train_clips[i] for i in idx]
        print(f"Subsampled train clips to {len(train_clips):,} for rapid training.")

    # DataLoaders
    train_ds = SupervisedClipsDataset(train_clips, norm_means, norm_stds, feature_keys, mode=args.mode)
    val_ds = SupervisedClipsDataset(val_clips, norm_means, norm_stds, feature_keys, mode=args.mode)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    # 4. Model Initialization
    model = CrowdMultimodalNetwork(num_classes=5, num_numerical_features=21, mode=args.mode, pretrained_visual=True).to(device)

    # Freeze visual backbone for first 3 epochs if visual is active
    if args.mode in ("fusion", "visual_only"):
        for param in model.visual_branch.features.parameters():
            param.requires_grad = False
        print("[Training Strategy] Backbone frozen for initial epochs to stabilize temporal & fusion heads.")

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler('cuda') if torch.cuda.is_available() else None

    checkpoint_path = models_dir / f"best_multimodal_{args.mode}_{args.config}.pt"
    log_path = models_dir / f"training_log_{args.mode}_{args.config}.json"

    best_val_macro_f1 = -1.0
    best_epoch = -1
    epochs_no_improve = 0
    history = []

    print("\n" + "=" * 80)
    print("STARTING TRAINING LOOP")
    print("=" * 80)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # Unfreeze visual backbone at Epoch 4
        if epoch == 4 and args.mode in ("fusion", "visual_only"):
            for param in model.visual_branch.features.parameters():
                param.requires_grad = True
            # Re-initialize optimizer with differential learning rates
            backbone_params = list(model.visual_branch.features.parameters())
            head_params = [p for n, p in model.named_parameters() if not n.startswith("visual_branch.features")]
            optimizer = torch.optim.AdamW([
                {"params": backbone_params, "lr": args.lr * 0.1},
                {"params": head_params, "lr": args.lr}
            ], weight_decay=args.weight_decay)
            print(f"[Epoch {epoch}] Unfroze visual backbone for fine-tuning at lr={args.lr * 0.1:.1e}")

        # --- TRAINING PHASE ---
        model.train()
        train_loss_total = 0.0
        train_preds = []
        train_targets = []

        for batch in train_loader:
            v = batch["visual"].to(device) if args.mode != "numerical_only" else None
            n = batch["numerical"].to(device) if args.mode != "visual_only" else None
            m = batch["mask"].to(device)
            y = batch["label"].to(device)

            optimizer.zero_grad()

            if scaler is not None:
                with torch.amp.autocast('cuda'):
                    logits = model(v, n, m)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(v, n, m)
                loss = criterion(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            train_loss_total += loss.item() * len(y)
            train_preds.extend(torch.argmax(logits, dim=1).detach().cpu().numpy())
            train_targets.extend(y.detach().cpu().numpy())

        scheduler.step()
        train_loss = train_loss_total / len(train_ds)
        train_acc = accuracy_score(train_targets, train_preds)

        # --- VALIDATION PHASE ---
        model.eval()
        val_loss_total = 0.0
        val_preds = []
        val_targets = []

        with torch.no_grad():
            for batch in val_loader:
                v = batch["visual"].to(device) if args.mode != "numerical_only" else None
                n = batch["numerical"].to(device) if args.mode != "visual_only" else None
                m = batch["mask"].to(device)
                y = batch["label"].to(device)

                if scaler is not None:
                    with torch.amp.autocast('cuda'):
                        logits = model(v, n, m)
                        loss = criterion(logits, y)
                else:
                    logits = model(v, n, m)
                    loss = criterion(logits, y)

                val_loss_total += loss.item() * len(y)
                val_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
                val_targets.extend(y.cpu().numpy())

        val_loss = val_loss_total / len(val_ds)
        val_acc = accuracy_score(val_targets, val_preds)

        # Metrics: Macro & Weighted F1
        p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(val_targets, val_preds, average="macro", zero_division=0)
        p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(val_targets, val_preds, average="weighted", zero_division=0)

        elapsed = time.time() - t0

        print(f"Epoch {epoch:02d}/{args.epochs:02d} [{elapsed:.1f}s] | "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc*100:.2f}% | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc*100:.2f}%, Macro-F1: {f1_macro:.4f}, Weighted-F1: {f1_wt:.4f}")

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_macro_f1": f1_macro,
            "val_weighted_f1": f1_wt,
            "time_seconds": elapsed
        }
        history.append(epoch_record)

        # Checkpoint based on highest Validation Macro-F1
        if f1_macro > best_val_macro_f1:
            best_val_macro_f1 = f1_macro
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_macro_f1": f1_macro,
                "val_weighted_f1": f1_wt,
                "val_accuracy": val_acc,
                "config": args.config,
                "mode": args.mode,
                "feature_keys": feature_keys,
                "class_weights": class_weights.tolist()
            }, checkpoint_path)
            print(f"  --> Saved new best checkpoint to {checkpoint_path} (Val Macro-F1: {f1_macro:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"[Early Stopping] Validation Macro-F1 did not improve for {args.patience} epochs. Stopping.")
                break

    print("\n" + "=" * 80)
    print(f"TRAINING COMPLETE! Best Epoch: {best_epoch} with Val Macro-F1: {best_val_macro_f1:.4f}")
    print(f"Best model saved to: {checkpoint_path}")
    print("=" * 80)

    # Save log
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump({
            "config": args.config,
            "mode": args.mode,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val_macro_f1,
            "history": history
        }, f, indent=2)
    print(f"Saved training history to {log_path}")

if __name__ == "__main__":
    main()
