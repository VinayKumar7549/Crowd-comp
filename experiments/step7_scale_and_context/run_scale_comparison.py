#!/usr/bin/env python3
"""
Stage 7 — Phase 3 Controlled Training Sample Scale Comparison (5,000 vs 10,000/class)
====================================================================================
Isolated under experiments/step7_scale_and_context/.
Preserves exact Phase 6B architecture (CrowdMultimodalStep5), FocalLoss(1.5, ls=0.05),
blocks[0..3] frozen Phase-1 optimization (AdamW lr=2e-4->1e-5, wd=1e-4), gentle aug,
v1 21-D numerical features, and entity-balanced epoch resampling (max_per_entity=12).
NEVER touches Frozen Test (7,187) during training or selection; Validation (7,191) only.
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

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from experiments.step1_balanced_resample.run_step1_experiment import compute_full_metrics
from experiments.step5_best_model.model_step5 import CrowdMultimodalStep5
from experiments.step5_best_model.run_step5_experiment import (
    FocalLossWithLabelSmoothing,
    Step5GentleDataset,
    evaluate_model,
)
from experiments.step6b_entity_sampling.run_step6b_experiment import build_entity_epoch_clips

BASE_OUT = PROJECT_ROOT / "experiments" / "step7_scale_and_context"
FULL_MANIFEST_PATH = PROJECT_ROOT / "experiments" / "final_expanded_training" / "supervised_clips_expanded.csv"
NORM_STATS_PATH = PROJECT_ROOT / "final_dataset" / "train_norm_stats.pt"
CLASS_NAMES = ["Neutral", "Panic", "Fight", "Congestion", "Abnormal"]


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def summarize_gates(alphas: np.ndarray, targets: np.ndarray, logits: np.ndarray) -> dict:
    preds = np.argmax(logits, axis=-1)
    out = {"by_true_class": {}, "overall": {}}
    out["overall"] = {
        "mean_alpha_vis": float(np.mean(alphas[:, 0])),
        "std_alpha_vis": float(np.std(alphas[:, 0])),
        "mean_alpha_num": float(np.mean(alphas[:, 1])),
        "std_alpha_num": float(np.std(alphas[:, 1])),
        "frac_vis_gt_0p9": float(np.mean(alphas[:, 0] > 0.9)),
        "frac_num_gt_0p9": float(np.mean(alphas[:, 1] > 0.9)),
        "accuracy": float(np.mean(preds == targets)),
    }
    for cid, cname in enumerate(CLASS_NAMES):
        idx = np.where(targets == cid)[0]
        if len(idx) == 0:
            continue
        av = alphas[idx, 0]
        an = alphas[idx, 1]
        out["by_true_class"][cname] = {
            "count": int(len(idx)),
            "mean_alpha_vis": float(np.mean(av)),
            "std_alpha_vis": float(np.std(av)),
            "p10_alpha_vis": float(np.percentile(av, 10)),
            "p90_alpha_vis": float(np.percentile(av, 90)),
            "mean_alpha_num": float(np.mean(an)),
            "std_alpha_num": float(np.std(an)),
            "p10_alpha_num": float(np.percentile(an, 10)),
            "p90_alpha_num": float(np.percentile(an, 90)),
        }
    return out


def summarize_epoch_exposure(epoch_clips: list[dict], cumulative_clip_counts: Counter) -> dict:
    by_cls = defaultdict(list)
    for r in epoch_clips:
        by_cls[r["behaviour_label"]].append(r)
        cumulative_clip_counts[r["clip_id"]] += 1

    per_cls = {}
    for cname in CLASS_NAMES:
        sub = by_cls[cname]
        c_counts = Counter(r["clip_id"] for r in sub)
        per_cls[cname] = {
            "draws": len(sub),
            "unique_clips": len(c_counts),
            "unique_entities": len(set(r["entity_id"] for r in sub)),
            "unique_videos": len(set(r["video_id"] for r in sub)),
            "marked_upsampled": sum(1 for r in sub if int(r.get("is_upsampled_copy", 0)) == 1),
            "max_epoch_clip_repeat": max(c_counts.values()) if c_counts else 0,
            "mean_epoch_clip_repeat": round(float(np.mean(list(c_counts.values()))), 3) if c_counts else 0.0,
            "provenance": dict(Counter(r["label_provenance"] for r in sub)),
        }
    return per_cls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, required=True)
    parser.add_argument("--target_k", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--max_per_entity", type=int, default=12)
    parser.add_argument("--hard_neutral_ratio", type=float, default=0.60)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--modality_drop_p", type=float, default=0.10)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    exp_dir = BASE_OUT / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 80)
    print(
        f"STAGE 7 SCALE RUN: {args.exp_name} | target_k={args.target_k}/class | "
        f"epochs={args.epochs} | max_per_entity={args.max_per_entity} | device={device}"
    )
    print("=" * 80)

    ns = torch.load(NORM_STATS_PATH, map_location="cpu", weights_only=True)
    norm_means = ns["means"].numpy()
    norm_stds = ns["stds"].numpy()
    feature_keys = list(ns["feature_keys"])

    train_clips, val_clips = [], []
    with open(FULL_MANIFEST_PATH, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["is_supervised_valid"]) != 1:
                continue
            part = r["partition"]
            if part == "train":
                train_clips.append(r)
            elif part == "val" and int(r["is_historical_eval"]) == 1:
                val_clips.append(r)

    assert len(val_clips) == 7191, f"Expected 7191 val clips, got {len(val_clips)}"
    val_ds = Step5GentleDataset(val_clips, norm_means, norm_stds, feature_keys, is_training=False)
    val_loader = DataLoader(
        val_ds,
        batch_size=32,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    model = CrowdMultimodalStep5(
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
    print(f"Model: CrowdMultimodalStep5 | Params: {total_params:,} total / {trainable_params:,} trainable")

    criterion = FocalLossWithLabelSmoothing(gamma=1.5, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    if args.dry_run:
        ep_clips, _ = build_entity_epoch_clips(
            train_clips,
            target_k_per_class=args.target_k,
            max_per_entity=args.max_per_entity,
            hard_neutral_ratio=args.hard_neutral_ratio,
            seed=101,
        )
        ds_sub = Step5GentleDataset(ep_clips[:64], norm_means, norm_stds, feature_keys, is_training=True)
        ld_sub = DataLoader(ds_sub, batch_size=args.batch_size, shuffle=True, num_workers=0)
        t0 = time.time()
        model.train()
        model.visual_branch.set_train_mode(phase1=True)
        for batch in ld_sub:
            b_v = batch["visual"].to(device)
            b_n = batch["numerical"].to(device)
            b_m = batch["mask"].to(device)
            b_y = batch["label"].to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(b_v, b_n, b_m)
                loss = criterion(logits, b_y)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        vram = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
        print(f"DRY RUN PASSED | 64 samples in {time.time() - t0:.2f}s | Peak VRAM={vram:.1f} MB")
        return

    best_val_f1 = -1.0
    best_epoch = 0
    best_val_metrics, best_val_logits, best_val_targets, best_val_alphas = None, None, None, None
    training_log = []
    cumulative_clip_counts = Counter()
    total_optimizer_updates = 0
    ckpt_path = exp_dir / "best_checkpoint.pt"

    for epoch in range(1, args.epochs + 1):
        epoch_clips, _ = build_entity_epoch_clips(
            train_clips,
            target_k_per_class=args.target_k,
            max_per_entity=args.max_per_entity,
            hard_neutral_ratio=args.hard_neutral_ratio,
            seed=100 + epoch,
        )
        ep_hash = hashlib.sha256("\n".join(r["clip_id"] for r in epoch_clips).encode("utf-8")).hexdigest()
        exposure_ep = summarize_epoch_exposure(epoch_clips, cumulative_clip_counts)

        train_ds = Step5GentleDataset(epoch_clips, norm_means, norm_stds, feature_keys, is_training=True)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=False,
        )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        model.visual_branch.set_train_mode(phase1=True)

        running_loss = 0.0
        samples_seen = 0
        epoch_opt_updates = 0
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
                    epoch_opt_updates += 1
            else:
                loss.backward()
                if (step_idx % args.grad_accum == 0) or (step_idx == len(train_loader)):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    epoch_opt_updates += 1
            running_loss += (loss.item() * args.grad_accum) * len(b_y)
            samples_seen += len(b_y)

        total_optimizer_updates += epoch_opt_updates
        scheduler.step()
        train_loss = running_loss / max(1, samples_seen)
        dur = time.time() - t0
        peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

        val_metrics, val_logits, val_targets, val_alphas = evaluate_model(model, val_loader, criterion, device)
        gate_stats = summarize_gates(val_alphas, val_targets, val_logits)
        val_f1 = val_metrics["macro_f1"]

        is_best = val_f1 > best_val_f1
        status = "SAVED_BEST" if is_best else "kept_prev"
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
                    "exp_name": args.exp_name,
                    "target_k": args.target_k,
                    "total_epochs": args.epochs,
                    "optimizer_updates_so_far": total_optimizer_updates,
                    "backbone": "x3d_xs",
                    "fusion": "adaptive_gmu_focal",
                    "feature_schema": "v1",
                    "norm_stats_path": str(NORM_STATS_PATH.relative_to(PROJECT_ROOT)),
                    "total_params": total_params,
                    "model_state_dict": model.state_dict(),
                    "macro_f1": val_f1,
                    "val_metrics": val_metrics,
                    "config": "fps12p5_t4_step2",
                },
                ckpt_path,
            )

        print(
            f"[Epoch {epoch:02d}/{args.epochs:02d}] ({dur:.1f}s, {peak_vram_mb:.0f}MB, upd={epoch_opt_updates}) | "
            f"TrLoss={train_loss:.4f} | ValLoss={val_metrics['loss']:.4f} | ValAcc={val_metrics['accuracy']*100:.2f}% | "
            f"ValMF1={val_f1:.4f} | FAR={val_metrics['neutral_false_alarm_rate']*100:.2f}% | "
            f"CongRec={val_metrics['per_class']['Congestion']['recall']*100:.2f}% | "
            f"FightF1={val_metrics['per_class']['Fight']['f1']:.4f} | {status}",
            flush=True,
        )

        training_log.append(
            {
                "epoch": epoch,
                "duration_sec": round(dur, 1),
                "peak_vram_mb": round(peak_vram_mb, 1),
                "epoch_pool_size": len(epoch_clips),
                "epoch_sequence_sha256": ep_hash,
                "optimizer_updates_epoch": epoch_opt_updates,
                "total_optimizer_updates": total_optimizer_updates,
                "lr_after_epoch": float(optimizer.param_groups[0]["lr"]),
                "train_loss": train_loss,
                "exposure_summary": exposure_ep,
                "val_metrics": val_metrics,
                "val_gate_stats": gate_stats,
                "is_best": is_best,
            }
        )
        # Flush incremental logs after every epoch
        with open(exp_dir / "training_log.json", "w", encoding="utf-8") as f:
            json.dump(training_log, f, indent=2)

    np.save(exp_dir / "val_logits.npy", best_val_logits)
    np.save(exp_dir / "val_targets.npy", best_val_targets)
    np.save(exp_dir / "val_alphas.npy", best_val_alphas)
    with open(exp_dir / "val_metrics.json", "w", encoding="utf-8") as f:
        json.dump(best_val_metrics, f, indent=2)

    # Save final checkpoint SHA256 and cumulative exposure statistics
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest().upper()
    summary = {
        "exp_name": args.exp_name,
        "target_k_per_class": args.target_k,
        "epochs": args.epochs,
        "max_per_entity": args.max_per_entity,
        "hard_neutral_ratio": args.hard_neutral_ratio,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "total_optimizer_updates": total_optimizer_updates,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "best_val_metrics": best_val_metrics,
        "best_checkpoint_sha256": ckpt_sha,
        "cumulative_unique_clips_touched": len(cumulative_clip_counts),
        "max_cumulative_clip_exposure": max(cumulative_clip_counts.values()) if cumulative_clip_counts else 0,
    }
    with open(exp_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=" * 80)
    print(f"FINISHED {args.exp_name} | Best Epoch={best_epoch} | Best Val MF1={best_val_f1:.4f} | SHA256={ckpt_sha[:16]}...")
    print("=" * 80)


if __name__ == "__main__":
    main()
