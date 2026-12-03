#!/usr/bin/env python3
"""
experiments/refined_fusion_v3/finetune_refined.py
=================================================
Controlled Fine-Tuning of the Existing Balanced Multimodal DNN (`best_multimodal_balanced_fusion_fps5_t4_step5.pt`)
with Reduced Sampler Aggressiveness (alpha = 0.70) and Differential Low Learning Rates.

Strictly preserves:
- `multimodal_network.py` unchanged
- Original 20/5/5 video-level split and Video 30 exclusion
- Original 7,150-clip balanced pool (`experiments/balanced_fusion_v2/selected_train_samples.csv`)
- Original normalization (`final_dataset/train_norm_stats.pt`)
- Original checkpoints untouched
"""

import os
import sys
import csv
import json
import time
import hashlib
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from multimodal_network import CrowdMultimodalNetwork
from balanced_sampler import CLASS_NAMES, create_class_aware_sampler
from train_multimodal import SupervisedClipsDataset


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_metrics_bundle(targets: np.ndarray, preds: np.ndarray) -> dict:
    acc = float(accuracy_score(targets, preds))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        targets, preds, average="macro", zero_division=0
    )
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        targets, preds, average="weighted", zero_division=0
    )
    p_per, r_per, f1_per, s_per = precision_recall_fscore_support(
        targets, preds, labels=[0, 1, 2, 3, 4], zero_division=0
    )
    cm = confusion_matrix(targets, preds, labels=[0, 1, 2, 3, 4])

    bin_targets = (targets > 0).astype(int)
    bin_preds = (preds > 0).astype(int)
    bin_p, bin_r, bin_f1, _ = precision_recall_fscore_support(
        bin_targets, bin_preds, average="binary", zero_division=0
    )

    neutral_fa = int(sum(cm[0, 1:]))
    neutral_fa_rate = float(neutral_fa / s_per[0]) if s_per[0] > 0 else 0.0
    abnormal_missed = int(sum(cm[1:, 0]))
    abnormal_missed_rate = float(abnormal_missed / sum(s_per[1:])) if sum(s_per[1:]) > 0 else 0.0
    minority_mean_recall = float(np.mean([r_per[c] for c in range(1, 5)]))

    return {
        "accuracy": acc,
        "macro_f1": float(f1_macro),
        "macro_recall": float(r_macro),
        "macro_precision": float(p_macro),
        "weighted_f1": float(f1_wt),
        "minority_mean_recall": minority_mean_recall,
        "per_class_recall": {CLASS_NAMES[c]: float(r_per[c]) for c in range(5)},
        "per_class_precision": {CLASS_NAMES[c]: float(p_per[c]) for c in range(5)},
        "per_class_f1": {CLASS_NAMES[c]: float(f1_per[c]) for c in range(5)},
        "per_class_support": {CLASS_NAMES[c]: int(s_per[c]) for c in range(5)},
        "binary_detection": {
            "precision": float(bin_p),
            "recall": float(bin_r),
            "f1": float(bin_f1),
        },
        "neutral_false_alarms": neutral_fa,
        "neutral_fa_rate": neutral_fa_rate,
        "abnormal_missed": abnormal_missed,
        "abnormal_missed_rate": abnormal_missed_rate,
        "confusion_matrix": cm.tolist(),
    }


def evaluate_model(model: nn.Module, val_loader: DataLoader, criterion: nn.Module, device: torch.device, use_amp: bool):
    model.eval()
    val_loss_total = 0.0
    logits_fp32_all = []
    logits_amp_all = []
    targets_all = []

    with torch.no_grad():
        for batch in val_loader:
            v = batch["visual"].to(device)
            n = batch["numerical"].to(device)
            m = batch["mask"].to(device)
            y = batch["label"].to(device)

            logits_fp32 = model(v, n, m)
            if use_amp:
                with torch.amp.autocast("cuda"):
                    logits_amp = model(v, n, m)
                    loss = criterion(logits_amp, y)
                logits_amp_all.extend(logits_amp.cpu().numpy())
            else:
                loss = criterion(logits_fp32, y)
                logits_amp_all.extend(logits_fp32.cpu().numpy())

            val_loss_total += float(loss.item()) * len(y)
            logits_fp32_all.extend(logits_fp32.cpu().numpy())
            targets_all.extend(y.cpu().numpy())

    logits_fp32_arr = np.array(logits_fp32_all, dtype=np.float32)
    logits_amp_arr = np.array(logits_amp_all, dtype=np.float32)
    targets_arr = np.array(targets_all, dtype=np.int64)
    val_loss = val_loss_total / len(targets_arr)
    return val_loss, logits_fp32_arr, logits_amp_arr, targets_arr


def main():
    parser = argparse.ArgumentParser(description="Controlled Fine-Tuning of Balanced Multimodal Fusion DNN")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--backbone_lr", type=float, default=1e-5)
    parser.add_argument("--head_lr", type=float, default=4e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--sampler_alpha", type=float, default=0.70)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    exp_dir = PROJECT_ROOT / "experiments" / "refined_fusion_v3"
    exp_dir.mkdir(parents=True, exist_ok=True)
    models_dir = PROJECT_ROOT / "models"

    # Reproducibility seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available()

    base_ckpt_path = models_dir / "best_multimodal_balanced_fusion_fps5_t4_step5.pt"
    net_file_path = PROJECT_ROOT / "multimodal_network.py"
    base_ckpt_sha_before = sha256_file(base_ckpt_path)
    net_sha_before = sha256_file(net_file_path)

    print("=" * 80)
    print("CONTROLLED FINE-TUNING — REFINED BALANCED FUSION V3 (alpha=0.70)")
    print(f"Device: {device} | AMP: {use_amp} | Epochs: {args.epochs} | Patience: {args.patience}")
    print(f"Starting checkpoint: {base_ckpt_path}")
    print(f"  SHA256 before: {base_ckpt_sha_before}")
    print(f"LRs: backbone={args.backbone_lr:.1e}, numerical/temporal/head={args.head_lr:.1e}, wd={args.weight_decay:.1e}")
    print("=" * 80)

    # 1. Verify splits & load normalization
    with open("final_dataset/split_manifest.json", "r", encoding="utf-8") as f:
        split_meta = json.load(f)
    train_videos = set(split_meta["video_level_splits"]["train_videos"])
    val_videos = set(split_meta["video_level_splits"]["val_videos"])
    assert "V30" not in train_videos and "V30" not in val_videos

    norm_stats = torch.load("final_dataset/train_norm_stats.pt", map_location="cpu", weights_only=True)
    norm_means = norm_stats["means"]
    norm_stds = norm_stats["stds"]
    feature_keys = norm_stats["feature_keys"]

    # 2. Load and verify exact balanced pool + val clips
    manifest_by_id = {}
    val_clips = []
    with open("final_dataset/supervised_clips_manifest.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["config_name"] == "fps5_t4_step5" and int(r["is_supervised_valid"]) == 1:
                manifest_by_id[r["clip_id"]] = r
                if r["video_id"] in val_videos and r["label_provenance"] == "manual_verified":
                    val_clips.append(r)

    with open("experiments/balanced_fusion_v2/selected_train_samples.csv", "r", encoding="utf-8") as f:
        train_clips = list(csv.DictReader(f))

    assert len(train_clips) == 7150
    assert all(manifest_by_id.get(r["clip_id"]) == r and r["video_id"] in train_videos for r in train_clips)
    assert len(val_clips) == 2543

    # 3. Sampler & DataLoaders
    train_sampler, sampler_stats = create_class_aware_sampler(
        train_clips, alpha=args.sampler_alpha, seed=args.seed, num_samples=len(train_clips)
    )
    with open(exp_dir / "sampler_statistics.json", "w", encoding="utf-8") as f:
        json.dump(sampler_stats, f, indent=2)

    train_ds = SupervisedClipsDataset(train_clips, norm_means, norm_stds, feature_keys, mode="fusion")
    val_ds = SupervisedClipsDataset(val_clips, norm_means, norm_stds, feature_keys, mode="fusion")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler, num_workers=0, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=use_amp)

    # 4. Load existing trained balanced fusion checkpoint
    model = CrowdMultimodalNetwork(
        num_classes=5, num_numerical_features=21, mode="fusion", pretrained_visual=False
    ).to(device)
    ckpt = torch.load(base_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    # Ensure ALL parameters are trainable (do NOT freeze visual_branch.features)
    for param in model.parameters():
        param.requires_grad = True

    backbone_params = [p for n, p in model.named_parameters() if n.startswith("visual_branch.features")]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("visual_branch.features")]
    all_params = list(model.parameters())
    assert len(backbone_params) > 0 and len(head_params) > 0
    assert len(backbone_params) + len(head_params) == len(all_params)

    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    backbone_trainable = sum(p.numel() for p in backbone_params if p.requires_grad)
    head_trainable = sum(p.numel() for p in head_params if p.requires_grad)
    print(f"Trainable parameters: total={total_trainable:,} (backbone={backbone_trainable:,}, head+num+temp={head_trainable:,})")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr},
            {"params": head_params, "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    # Save experiment config
    exp_config = {
        "strategy": "refined_fusion_v3_finetune",
        "starting_checkpoint": str(base_ckpt_path.relative_to(PROJECT_ROOT)),
        "starting_checkpoint_sha256": base_ckpt_sha_before,
        "multimodal_network_sha256": net_sha_before,
        "config": "fps5_t4_step5",
        "mode": "fusion",
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "backbone_lr": args.backbone_lr,
        "head_lr": args.head_lr,
        "weight_decay": args.weight_decay,
        "scheduler": "CosineAnnealingLR(eta_min=1e-6)",
        "sampler_alpha": args.sampler_alpha,
        "loss_type": "ce",
        "seed": args.seed,
        "total_train_pool": len(train_clips),
        "total_val_clips": len(val_clips),
        "trainable_params_total": total_trainable,
        "trainable_params_backbone": backbone_trainable,
        "trainable_params_head_num_temp": head_trainable,
    }
    with open(exp_dir / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(exp_config, f, indent=2)

    # 5. Epoch 0 reference evaluation
    print("\nEvaluating Epoch 0 (Loaded Balanced Checkpoint Reference)...")
    ep0_loss, ep0_logits_fp32, ep0_logits_amp, ep0_targets = evaluate_model(
        model, val_loader, criterion, device, use_amp
    )
    ep0_metrics_fp32 = compute_metrics_bundle(ep0_targets, np.argmax(ep0_logits_fp32, axis=1))
    ep0_metrics_amp = compute_metrics_bundle(ep0_targets, np.argmax(ep0_logits_amp, axis=1))
    np.save(exp_dir / "epoch0_val_logits_fp32.npy", ep0_logits_fp32)
    np.save(exp_dir / "epoch0_val_logits_amp.npy", ep0_logits_amp)
    np.save(exp_dir / "epoch0_val_targets.npy", ep0_targets)

    # Also evaluate Epoch 0 with v2 selected calibration (balanced_pool, tau=0.75) in both FP32 & AMP
    with open(PROJECT_ROOT / "experiments" / "balanced_fusion_v2" / "selected_calibration.json", "r", encoding="utf-8") as f:
        v2_cal = json.load(f)
    v2_tau = float(v2_cal["tau"])
    v2_log_prior = np.log(np.array(v2_cal["prior_vector"], dtype=np.float32) + 1e-12)
    ep0_cal_fp32 = compute_metrics_bundle(ep0_targets, np.argmax(ep0_logits_fp32 - v2_tau * v2_log_prior, axis=1))
    ep0_cal_amp = compute_metrics_bundle(ep0_targets, np.argmax(ep0_logits_amp - v2_tau * v2_log_prior, axis=1))

    print(f"  Epoch 0 Reference [FP32 Unadj]: Acc={ep0_metrics_fp32['accuracy']*100:.2f}%, Macro-F1={ep0_metrics_fp32['macro_f1']:.4f}, FA={ep0_metrics_fp32['neutral_fa_rate']*100:.2f}%")
    print(f"  Epoch 0 Reference [FP32 Calib]: Acc={ep0_cal_fp32['accuracy']*100:.2f}%, Macro-F1={ep0_cal_fp32['macro_f1']:.4f}, FA={ep0_cal_fp32['neutral_fa_rate']*100:.2f}%")
    print(f"  Epoch 0 Reference [AMP  Unadj]: Acc={ep0_metrics_amp['accuracy']*100:.2f}%, Macro-F1={ep0_metrics_amp['macro_f1']:.4f}, FA={ep0_metrics_amp['neutral_fa_rate']*100:.2f}%")
    print(f"  Epoch 0 Reference [AMP  Calib]: Acc={ep0_cal_amp['accuracy']*100:.2f}%, Macro-F1={ep0_cal_amp['macro_f1']:.4f}, FA={ep0_cal_amp['neutral_fa_rate']*100:.2f}%")

    # 6. Fine-Tuning Loop
    best_val_macro_f1 = -1.0
    best_epoch = -1
    best_val_metrics = {}
    epochs_no_improve = 0
    history = []

    exp_ckpt_path = exp_dir / "best_multimodal_refined_fusion_fps5_t4_step5.pt"
    models_ckpt_path = models_dir / "best_multimodal_refined_fusion_fps5_t4_step5.pt"

    print("\n" + "=" * 80)
    print("STARTING FINE-TUNING LOOP")
    print("=" * 80)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        train_loss_total = 0.0
        train_preds = []
        train_targets = []
        visited_clip_ids = []
        cong_clip_ids = []

        for batch in train_loader:
            v = batch["visual"].to(device)
            n = batch["numerical"].to(device)
            m = batch["mask"].to(device)
            y = batch["label"].to(device)
            cids = batch["clip_id"]
            visited_clip_ids.extend(cids)
            for cid, lbl in zip(cids, y.cpu().tolist()):
                if lbl == 3:
                    cong_clip_ids.append(cid)

            optimizer.zero_grad()
            if scaler is not None:
                with torch.amp.autocast("cuda"):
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

            train_loss_total += float(loss.item()) * len(y)
            train_preds.extend(torch.argmax(logits, dim=1).detach().cpu().numpy())
            train_targets.extend(y.detach().cpu().numpy())

        lr_bb_curr = optimizer.param_groups[0]["lr"]
        lr_hd_curr = optimizer.param_groups[1]["lr"]
        scheduler.step()

        train_loss = train_loss_total / len(visited_clip_ids)
        train_acc = float(accuracy_score(train_targets, train_preds))
        epoch_sampled_classes = Counter(train_targets)
        unique_visited = len(set(visited_clip_ids))
        cong_reps = Counter(cong_clip_ids)
        max_cong_reps = max(cong_reps.values()) if cong_reps else 0

        # Validation evaluation (use FP32 logits as canonical inference parity, also log AMP)
        val_loss, val_logits_fp32, val_logits_amp, val_targets = evaluate_model(
            model, val_loader, criterion, device, use_amp
        )
        metrics_fp32 = compute_metrics_bundle(val_targets, np.argmax(val_logits_fp32, axis=1))
        metrics_amp = compute_metrics_bundle(val_targets, np.argmax(val_logits_amp, axis=1))

        f1_macro = metrics_fp32["macro_f1"]
        elapsed = time.time() - t0

        r_per = metrics_fp32["per_class_recall"]
        f1_per = metrics_fp32["per_class_f1"]
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} [{elapsed:.1f}s] | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc*100:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Acc: {metrics_fp32['accuracy']*100:.2f}%, "
            f"Macro-F1: {f1_macro:.4f} (AMP:{metrics_amp['macro_f1']:.4f}), Weighted-F1: {metrics_fp32['weighted_f1']:.4f}"
        )
        print(
            f"   Sampled: { {CLASS_NAMES[k]: epoch_sampled_classes[k] for k in range(5)} } | "
            f"Unique: {unique_visited}/{len(train_clips)} | MaxCongRep/ep: {max_cong_reps}"
        )
        print(
            f"   Val Recall: Neutral={r_per['Neutral']*100:.1f}%, Panic={r_per['Panic']*100:.1f}%, "
            f"Fight={r_per['Fight']*100:.1f}%, Cong={r_per['Congestion']*100:.1f}%, Abn={r_per['Abnormal']*100:.1f}% | "
            f"FA={metrics_fp32['neutral_false_alarms']}/1887 ({metrics_fp32['neutral_fa_rate']*100:.2f}%)"
        )

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_metrics_fp32": metrics_fp32,
            "val_macro_f1_amp": metrics_amp["macro_f1"],
            "sampled_class_exposure": {CLASS_NAMES[c]: int(epoch_sampled_classes.get(c, 0)) for c in range(5)},
            "unique_clips_consumed": unique_visited,
            "congestion_unique_in_epoch": len(cong_reps),
            "congestion_max_reps_in_epoch": max_cong_reps,
            "lr_backbone": lr_bb_curr,
            "lr_head": lr_hd_curr,
            "time_seconds": elapsed,
        }
        history.append(record)

        if f1_macro > best_val_macro_f1:
            best_val_macro_f1 = f1_macro
            best_epoch = epoch
            epochs_no_improve = 0
            best_val_metrics = {
                "best_epoch": best_epoch,
                **metrics_fp32,
                "val_macro_f1_amp": metrics_amp["macro_f1"],
            }

            ckpt_payload = {
                "epoch": epoch,
                "parent_checkpoint": "models/best_multimodal_balanced_fusion_fps5_t4_step5.pt",
                "parent_checkpoint_sha256": base_ckpt_sha_before,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_macro_f1": metrics_fp32["macro_f1"],
                "val_macro_recall": metrics_fp32["macro_recall"],
                "val_macro_precision": metrics_fp32["macro_precision"],
                "val_weighted_f1": metrics_fp32["weighted_f1"],
                "val_accuracy": metrics_fp32["accuracy"],
                "per_class_recall": metrics_fp32["per_class_recall"],
                "per_class_f1": metrics_fp32["per_class_f1"],
                "config": "fps5_t4_step5",
                "mode": "fusion",
                "feature_keys": feature_keys,
                "confusion_matrix": metrics_fp32["confusion_matrix"],
                "strategy": "refined_fusion_v3",
                "sampler_alpha": args.sampler_alpha,
                "loss_type": "ce",
            }
            torch.save(ckpt_payload, exp_ckpt_path)
            torch.save(ckpt_payload, models_ckpt_path)
            np.save(exp_dir / "val_logits.npy", val_logits_fp32)
            np.save(exp_dir / "val_logits_amp.npy", val_logits_amp)
            np.save(exp_dir / "val_targets.npy", val_targets)
            print(f"  --> Saved best refined checkpoint to {models_ckpt_path} (Val Macro-F1: {best_val_macro_f1:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"[Early Stopping] No validation Macro-F1 improvement for {args.patience} epochs.")
                break

    # Verify original checkpoint and network untouched
    assert sha256_file(base_ckpt_path) == base_ckpt_sha_before, "CRITICAL: Base checkpoint modified!"
    assert sha256_file(net_file_path) == net_sha_before, "CRITICAL: multimodal_network.py modified!"

    # Save logs & metadata
    with open(exp_dir / "training_log.json", "w", encoding="utf-8") as f:
        json.dump({
            "epoch0_reference": {
                "fp32_unadjusted": ep0_metrics_fp32,
                "fp32_v2_calibrated": ep0_cal_fp32,
                "amp_unadjusted": ep0_metrics_amp,
                "amp_v2_calibrated": ep0_cal_amp,
                "val_loss": ep0_loss,
            },
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val_macro_f1,
            "history": history,
        }, f, indent=2)

    with open(exp_dir / "validation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(best_val_metrics, f, indent=2)

    with open(exp_dir / "validation_confusion_matrix.json", "w", encoding="utf-8") as f:
        json.dump({"confusion_matrix": best_val_metrics.get("confusion_matrix", [])}, f, indent=2)

    with open(exp_dir / "best_checkpoint_metadata.json", "w", encoding="utf-8") as f:
        json.dump({
            "refined_checkpoint_path": str(models_ckpt_path.relative_to(PROJECT_ROOT)),
            "refined_checkpoint_sha256": sha256_file(models_ckpt_path),
            "parent_checkpoint_sha256_verified": base_ckpt_sha_before,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val_macro_f1,
        }, f, indent=2)

    print("\n" + "=" * 80)
    print(f"FINE-TUNING COMPLETE! Best Epoch: {best_epoch} | Unadjusted Val Macro-F1: {best_val_macro_f1:.4f}")
    print(f"Baseline Checkpoint SHA256 Preserved: {base_ckpt_sha_before}")
    print("=" * 80)


if __name__ == "__main__":
    main()
