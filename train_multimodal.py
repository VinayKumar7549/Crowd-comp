#!/usr/bin/env python3
"""
train_multimodal.py
===================
End-to-end Leakage-Free Multimodal Training Pipeline for Crowd Behaviour Recognition.

Key Guarantees:
1. Strict Video-Level Split: Zero data leakage between Train, Val, and Test.
2. Normalization: Fitted strictly on training observations.
3. Provenance Integrity: Val and Test sets evaluate strictly on 100% human-verified ground-truth.
4. Balanced Training Exposure:
   - Source-aware Neutral downsampling (~2,700 diverse Neutral clips) preserving 100% minority clips (4,450 clips).
   - Configurable class-aware WeightedRandomSampler.
   - Controlled unweighted Cross-Entropy (or optional Focal Loss) avoiding double-correction.
5. VRAM Optimization for GTX 1650 (4 GB):
   - PyTorch AMP mixed precision (torch.amp.autocast('cuda') + GradScaler).
   - Batch size 16 (peak VRAM ~1.4 GB).
6. Early Stopping & Checkpoint Saving:
   - Tracks Validation Macro-F1 and saves `models/best_multimodal_balanced_<config>.pt`.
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
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from multimodal_network import CrowdMultimodalNetwork
from balanced_sampler import (
    CLASS_NAMES,
    build_balanced_training_pool,
    create_class_aware_sampler,
    MulticlassFocalLoss,
)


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
        self.norm_means = norm_means.numpy() if hasattr(norm_means, "numpy") else np.array(norm_means)
        self.norm_stds = norm_stds.numpy() if hasattr(norm_stds, "numpy") else np.array(norm_stds)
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
    parser = argparse.ArgumentParser(description="Train Multimodal Crowd Behaviour DNN with Balanced Exposure")
    parser.add_argument("--config", type=str, default="fps5_t4_step5", help="Sampling config (default: fps5_t4_step5)")
    parser.add_argument("--mode", type=str, default="fusion", choices=["fusion", "visual_only", "numerical_only"], help="Ablation mode")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate (default: 3e-4)")
    parser.add_argument("--weight_decay", type=float, default=1e-2, help="Weight decay (default: 1e-2)")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (epochs)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--use_balanced_pool", action="store_true", default=True, help="Use source-aware balanced training pool")
    parser.add_argument("--target_neutral", type=int, default=2700, help="Target Neutral clips in balanced pool (default: 2700)")
    parser.add_argument("--sampler_strategy", type=str, default="weighted", choices=["weighted", "none"], help="Training sampler")
    parser.add_argument("--sampler_alpha", type=float, default=1.0, help="Exponent alpha for weighted sampler (1.0 = equal exposure)")
    parser.add_argument("--loss_type", type=str, default="ce", choices=["ce", "focal"], help="Loss function (ce or focal)")
    parser.add_argument("--focal_gamma", type=float, default=2.0, help="Gamma parameter for Focal Loss")
    parser.add_argument("--exp_dir", type=str, default="experiments/balanced_fusion_v2", help="Directory for experimental artifacts")
    parser.add_argument("--save_model_name", type=str, default="best_multimodal_balanced_fusion_fps5_t4_step5.pt", help="Checkpoint filename in models/")
    args = parser.parse_args()

    # Set seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print("=" * 80)
    print(f"MULTIMODAL TRAINING — Mode: {args.mode.upper()} | Config: {args.config}")
    print(f"Strategy: Balanced Pool (Neutral={args.target_neutral}) | Sampler: {args.sampler_strategy} (alpha={args.sampler_alpha}) | Loss: {args.loss_type.upper()}")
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
    exp_dir = project_root / args.exp_dir
    exp_dir.mkdir(parents=True, exist_ok=True)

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
    raw_train_clips = []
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
                raw_train_clips.append(r)
            elif vid in val_videos and prov == "manual_verified":
                val_clips.append(r)

    print(f"Loaded {len(raw_train_clips):,} raw train clips and {len(val_clips):,} val clips.")

    # 4. Construct Balanced Training Pool
    if args.use_balanced_pool:
        selected_csv = exp_dir / "selected_train_samples.csv"
        train_clips, pool_stats = build_balanced_training_pool(
            raw_train_clips,
            target_neutral=args.target_neutral,
            seed=args.seed,
            output_csv_path=selected_csv,
        )
        print(f"\n[Balanced Pool] Retained {len(train_clips):,} clips ({pool_stats['minority_retained']} minority, {pool_stats['neutral_retained']} neutral).")
        with open(exp_dir / "class_counts_before_after.json", "w", encoding="utf-8") as f:
            json.dump(pool_stats, f, indent=2)
    else:
        train_clips = raw_train_clips

    # Class distribution in active training pool
    train_class_counts = Counter(int(r["class_id"]) for r in train_clips)
    print("\nActive Train Pool Distribution:")
    for c in range(5):
        print(f"  Class {c} ({CLASS_NAMES[c]:<12}): {train_class_counts.get(c, 0):>6} clips ({train_class_counts.get(c,0)/len(train_clips)*100:5.2f}%)")

    # 5. Sampler Initialization
    train_sampler = None
    if args.sampler_strategy == "weighted":
        train_sampler, sampler_stats = create_class_aware_sampler(
            train_clips,
            alpha=args.sampler_alpha,
            seed=args.seed,
            num_samples=len(train_clips),
        )
        with open(exp_dir / "sampler_statistics.json", "w", encoding="utf-8") as f:
            json.dump(sampler_stats, f, indent=2)
        print(f"\n[Sampler] Initialized WeightedRandomSampler (alpha={args.sampler_alpha}). Target samples per epoch: {len(train_clips)}")
        for c in range(5):
            print(f"  Class {c} ({CLASS_NAMES[c]:<12}): Expected {sampler_stats['expected_samples_per_epoch'][CLASS_NAMES[c]]:.1f} samples/epoch ({sampler_stats['expected_class_probabilities'][CLASS_NAMES[c]]*100:5.2f}%)")

    # DataLoaders
    train_ds = SupervisedClipsDataset(train_clips, norm_means, norm_stds, feature_keys, mode=args.mode)
    val_ds = SupervisedClipsDataset(val_clips, norm_means, norm_stds, feature_keys, mode=args.mode)

    if train_sampler is not None:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler, num_workers=0, pin_memory=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)

    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    # 6. Model Initialization
    model = CrowdMultimodalNetwork(num_classes=5, num_numerical_features=21, mode=args.mode, pretrained_visual=True).to(device)

    # Freeze visual backbone for first 3 epochs if visual is active
    if args.mode in ("fusion", "visual_only"):
        for param in model.visual_branch.features.parameters():
            param.requires_grad = False
        print("[Training Strategy] Backbone frozen for initial epochs to stabilize temporal & fusion heads.")

    # 7. Loss Criterion: Standard unweighted Cross-Entropy (or Focal Loss)
    if args.loss_type == "focal":
        criterion = MulticlassFocalLoss(gamma=args.focal_gamma)
        print(f"[Loss] Using Multiclass Focal Loss (gamma={args.focal_gamma}).")
    else:
        criterion = nn.CrossEntropyLoss()
        print("[Loss] Using Standard Unweighted Cross-Entropy Loss (avoiding double-correction).")

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler('cuda') if torch.cuda.is_available() else None

    # Checkpoint paths
    exp_checkpoint_path = exp_dir / f"best_multimodal_balanced_{args.mode}_{args.config}.pt"
    models_checkpoint_path = models_dir / args.save_model_name if args.save_model_name else None
    log_path = exp_dir / f"training_log_{args.mode}_{args.config}.json"
    val_metrics_path = exp_dir / "validation_metrics.json"

    # Save Experiment Config
    exp_config = {
        "config": args.config,
        "mode": args.mode,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "seed": args.seed,
        "use_balanced_pool": args.use_balanced_pool,
        "target_neutral": args.target_neutral,
        "sampler_strategy": args.sampler_strategy,
        "sampler_alpha": args.sampler_alpha,
        "loss_type": args.loss_type,
        "focal_gamma": args.focal_gamma if args.loss_type == "focal" else None,
        "total_train_pool": len(train_clips),
        "total_val_clips": len(val_clips),
    }
    with open(exp_dir / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(exp_config, f, indent=2)

    best_val_macro_f1 = -1.0
    best_epoch = -1
    best_val_metrics = {}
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
        visited_clip_ids = []

        for batch in train_loader:
            v = batch["visual"].to(device) if args.mode != "numerical_only" else None
            n = batch["numerical"].to(device) if args.mode != "visual_only" else None
            m = batch["mask"].to(device)
            y = batch["label"].to(device)
            visited_clip_ids.extend(batch["clip_id"])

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
        train_loss = train_loss_total / len(visited_clip_ids)
        train_acc = accuracy_score(train_targets, train_preds)

        # Sampler exposure audit for this epoch
        epoch_sampled_classes = Counter(train_targets)
        unique_visited_clips = len(set(visited_clip_ids))
        repeated_clips_count = len(visited_clip_ids) - unique_visited_clips

        # --- VALIDATION PHASE ---
        model.eval()
        val_loss_total = 0.0
        val_preds = []
        val_targets = []
        val_logits_all = []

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
                val_logits_all.extend(logits.cpu().numpy())

        val_loss = val_loss_total / len(val_ds)
        val_acc = accuracy_score(val_targets, val_preds)

        # Macro & Weighted metrics
        p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(val_targets, val_preds, average="macro", zero_division=0)
        p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(val_targets, val_preds, average="weighted", zero_division=0)

        # Per-Class metrics
        p_per, r_per, f1_per, s_per = precision_recall_fscore_support(val_targets, val_preds, labels=[0, 1, 2, 3, 4], zero_division=0)
        cm = confusion_matrix(val_targets, val_preds, labels=[0, 1, 2, 3, 4])

        # False alarm analysis:
        # Neutral predicted as Abnormal: cm[0, 1] + cm[0, 2] + cm[0, 3] + cm[0, 4]
        neutral_false_alarms = int(sum(cm[0, 1:]))
        # Actual Abnormal predicted as Neutral: sum(cm[1:, 0])
        abnormal_missed = int(sum(cm[1:, 0]))

        elapsed = time.time() - t0

        print(f"Epoch {epoch:02d}/{args.epochs:02d} [{elapsed:.1f}s] | "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc*100:.2f}% | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc*100:.2f}%, Macro-F1: {f1_macro:.4f}, Weighted-F1: {f1_wt:.4f}")
        print(f"   Sampled Exposure: {dict(epoch_sampled_classes)} | Unique Clips: {unique_visited_clips}/{len(train_clips)} (Repeated: {repeated_clips_count})")
        print(f"   Val Recall: Neutral={r_per[0]*100:.1f}%, Panic={r_per[1]*100:.1f}%, Fight={r_per[2]*100:.1f}%, Congestion={r_per[3]*100:.1f}%, Abnormal={r_per[4]*100:.1f}%")
        print(f"   Val F1:     Neutral={f1_per[0]:.4f}, Panic={f1_per[1]:.4f}, Fight={f1_per[2]:.4f}, Congestion={f1_per[3]:.4f}, Abnormal={f1_per[4]:.4f}")
        print(f"   Neutral FA (Neut->Abn): {neutral_false_alarms}/{s_per[0]} ({neutral_false_alarms/s_per[0]*100:.2f}%) | Missed Abn (Abn->Neut): {abnormal_missed}/{sum(s_per[1:])} ({abnormal_missed/sum(s_per[1:])*100:.2f}%)")

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_macro_f1": f1_macro,
            "val_macro_recall": r_macro,
            "val_macro_precision": p_macro,
            "val_weighted_f1": f1_wt,
            "per_class_recall": {CLASS_NAMES[c]: float(r_per[c]) for c in range(5)},
            "per_class_precision": {CLASS_NAMES[c]: float(p_per[c]) for c in range(5)},
            "per_class_f1": {CLASS_NAMES[c]: float(f1_per[c]) for c in range(5)},
            "sampled_class_exposure": {CLASS_NAMES[c]: int(epoch_sampled_classes.get(c, 0)) for c in range(5)},
            "unique_clips_consumed": unique_visited_clips,
            "repeated_clips_count": repeated_clips_count,
            "neutral_false_alarms": neutral_false_alarms,
            "abnormal_missed": abnormal_missed,
            "lr": optimizer.param_groups[0]["lr"],
            "time_seconds": elapsed,
        }
        history.append(epoch_record)

        # Checkpoint based on highest Validation Macro-F1
        if f1_macro > best_val_macro_f1:
            best_val_macro_f1 = f1_macro
            best_epoch = epoch
            epochs_no_improve = 0

            checkpoint_payload = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_macro_f1": f1_macro,
                "val_macro_recall": r_macro,
                "val_macro_precision": p_macro,
                "val_weighted_f1": f1_wt,
                "val_accuracy": val_acc,
                "per_class_recall": {CLASS_NAMES[c]: float(r_per[c]) for c in range(5)},
                "per_class_f1": {CLASS_NAMES[c]: float(f1_per[c]) for c in range(5)},
                "config": args.config,
                "mode": args.mode,
                "feature_keys": feature_keys,
                "confusion_matrix": cm.tolist(),
                "strategy": "balanced_fusion_v2",
                "sampler_alpha": args.sampler_alpha,
                "loss_type": args.loss_type,
            }

            torch.save(checkpoint_payload, exp_checkpoint_path)
            print(f"  --> Saved new best checkpoint to {exp_checkpoint_path} (Val Macro-F1: {f1_macro:.4f})")

            # Also promote to models/ if requested
            if models_checkpoint_path:
                torch.save(checkpoint_payload, models_checkpoint_path)
                print(f"  --> Promoted best model to {models_checkpoint_path}")

            best_val_metrics = {
                "best_epoch": best_epoch,
                "val_macro_f1": f1_macro,
                "val_macro_recall": r_macro,
                "val_accuracy": val_acc,
                "val_weighted_f1": f1_wt,
                "per_class_recall": {CLASS_NAMES[c]: float(r_per[c]) for c in range(5)},
                "per_class_f1": {CLASS_NAMES[c]: float(f1_per[c]) for c in range(5)},
                "confusion_matrix": cm.tolist(),
                "neutral_false_alarms": neutral_false_alarms,
                "abnormal_missed": abnormal_missed,
            }

            # Save best validation logits for logit adjustment experiment
            np.save(exp_dir / "val_logits.npy", np.array(val_logits_all))
            np.save(exp_dir / "val_targets.npy", np.array(val_targets))

        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"[Early Stopping] Validation Macro-F1 did not improve for {args.patience} epochs. Stopping.")
                break

    print("\n" + "=" * 80)
    print(f"TRAINING COMPLETE! Best Epoch: {best_epoch} with Val Macro-F1: {best_val_macro_f1:.4f}")
    print(f"Experimental checkpoint: {exp_checkpoint_path}")
    if models_checkpoint_path:
        print(f"Promoted checkpoint:     {models_checkpoint_path}")
    print("=" * 80)

    # Save log and best val metrics
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump({
            "config": args.config,
            "mode": args.mode,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val_macro_f1,
            "history": history
        }, f, indent=2)

    with open(val_metrics_path, "w", encoding="utf-8") as f:
        json.dump(best_val_metrics, f, indent=2)

    with open(exp_dir / "validation_confusion_matrix.json", "w", encoding="utf-8") as f:
        json.dump({"confusion_matrix": best_val_metrics.get("confusion_matrix", [])}, f, indent=2)

    print(f"Saved complete training history and validation metrics to {exp_dir}")


if __name__ == "__main__":
    main()
