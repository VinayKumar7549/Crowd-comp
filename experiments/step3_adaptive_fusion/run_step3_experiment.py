#!/usr/bin/env python3
"""
Step 3 Experiment: Adaptive Multimodal Fusion (GMU + Modality Attention)
========================================================================
Isolated under experiments/step3_adaptive_fusion/.
- Reuses Step 1 balanced training manifest (K=5,000/class = 25,000 clips),
  frozen Validation (7,191), frozen Test (7,187), and train_norm_stats.pt.
- Trains with CrossEntropyLoss(label_smoothing=0.05), uniform shuffle=True,
  and same 2-phase X3D-XS schedule as Step 2.
- Logs per-class modality weights (alpha_vis, alpha_num) on Val and Test.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from experiments.step1_balanced_resample.run_step1_experiment import (
    BalancedResampleDataset,
    compute_full_metrics,
)
from experiments.step3_adaptive_fusion.model_step3_adaptive import CrowdMultimodalAdaptiveX3DXS

EXP_DIR = PROJECT_ROOT / "experiments" / "step3_adaptive_fusion"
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


def evaluate_model(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    all_logits = []
    all_targets = []
    all_alphas = []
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


def summarize_gates_by_class(alphas: np.ndarray, targets: np.ndarray) -> dict:
    summary = {
        "overall": {
            "count": int(len(targets)),
            "mean_alpha_vis": float(np.mean(alphas[:, 0])),
            "std_alpha_vis": float(np.std(alphas[:, 0])),
            "mean_alpha_num": float(np.mean(alphas[:, 1])),
            "std_alpha_num": float(np.std(alphas[:, 1])),
        },
        "per_class": {},
    }
    for cid, cname in enumerate(CLASS_NAMES):
        idx = targets == cid
        if np.any(idx):
            summary["per_class"][cname] = {
                "count": int(np.sum(idx)),
                "mean_alpha_vis": float(np.mean(alphas[idx, 0])),
                "std_alpha_vis": float(np.std(alphas[idx, 0])),
                "mean_alpha_num": float(np.mean(alphas[idx, 1])),
                "std_alpha_num": float(np.std(alphas[idx, 1])),
            }
    return summary


def tune_prior_shift_calibration(val_logits: np.ndarray, val_targets: np.ndarray, test_logits: np.ndarray, test_targets: np.ndarray) -> dict:
    """
    Secondary check: since training was uniform (0.20/class), evaluate prior-shift
    adjustment logits + tau * log(val_prior) selected strictly on Validation Macro-F1.
    """
    counts = np.bincount(val_targets, minlength=5).astype(np.float64)
    val_prior = counts / np.sum(counts)
    log_prior = np.log(val_prior + 1e-12)

    best_tau = 0.0
    best_val_m = compute_full_metrics(val_logits, val_targets)
    sweep = []
    for tau in [round(0.05 * i, 2) for i in range(0, 21)]:
        adj_val = val_logits + tau * log_prior
        m = compute_full_metrics(adj_val, val_targets)
        sweep.append({
            "tau": tau,
            "val_acc": m["accuracy"],
            "val_macro_f1": m["macro_f1"],
            "val_far": m["neutral_false_alarm_rate"],
        })
        if m["macro_f1"] > best_val_m["macro_f1"]:
            best_val_m = m
            best_tau = tau

    adj_test = test_logits + best_tau * log_prior
    best_test_m = compute_full_metrics(adj_test, test_targets)
    return {
        "selected_tau": best_tau,
        "val_empirical_prior": val_prior.tolist(),
        "val_metrics_calibrated": best_val_m,
        "test_metrics_calibrated": best_test_m,
        "sweep": sweep,
    }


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
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--noise_std", type=float, default=0.015)
    args = parser.parse_args()

    set_seed(42)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 80)
    print(f"STEP 3 EXPERIMENT: X3D-XS + ADAPTIVE GMU FUSION ON {device}")
    print(f"Batch={args.batch_size}, GradAccum={args.grad_accum}, LabelSmoothing={args.label_smoothing}")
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

    train_ds = BalancedResampleDataset(balanced_train, norm_means, norm_stds, feature_keys, is_training=True, upsample_noise_std=args.noise_std)
    val_ds = BalancedResampleDataset(val_clips, norm_means, norm_stds, feature_keys, is_training=False, upsample_noise_std=0.0)
    test_ds = BalancedResampleDataset(test_clips, norm_means, norm_stds, feature_keys, is_training=False, upsample_noise_std=0.0)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

    model = CrowdMultimodalAdaptiveX3DXS(
        num_classes=5,
        num_numerical_features=len(feature_keys),
        pretrained_visual=True,
        visual_dropout=0.3,
        head_dropout=0.35,
        fusion_dim=256,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())

    model.visual_branch.freeze_early_stages()
    phase1_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: CrowdMultimodalAdaptiveX3DXS | Total params: {total_params:,} | Phase 1 trainable: {phase1_trainable:,}")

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
            phase2_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"\n[Phase 2] Unfroze full X3D-XS | Trainable params: {phase2_trainable:,}", flush=True)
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
        print(
            f"[Epoch {epoch:02d}/{total_epochs:02d}] {phase_name} ({dur:.1f}s, VRAM={peak_vram_mb:.0f}MB) | "
            f"Train Loss={train_loss:.4f} | Val Loss={val_metrics['loss']:.4f} | "
            f"Val Acc={val_metrics['accuracy']*100:.2f}% | Val Macro-F1={val_f1:.4f} | FAR={val_metrics['neutral_false_alarm_rate']*100:.2f}%",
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
                "fusion": "adaptive_gmu_attention",
                "total_params": total_params,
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

    calibration_check = tune_prior_shift_calibration(best_val_logits, best_val_targets, test_logits, test_targets)

    print("\n" + "=" * 80)
    print(f"STEP 3 FINAL EVALUATION (Best Epoch {best_epoch}, X3D-XS + Adaptive GMU, tau=0.0)")
    print(f"VAL : Acc={best_val_metrics['accuracy']*100:.2f}% | Macro-F1={best_val_metrics['macro_f1']:.4f} | Weighted-F1={best_val_metrics['weighted_f1']:.4f} | FAR={best_val_metrics['neutral_false_alarm_rate']*100:.2f}% | BinRec={best_val_metrics['binary_non_neutral_recall']*100:.2f}% | BinPrec={best_val_metrics['binary_non_neutral_precision']*100:.2f}%")
    print(f"TEST: Acc={test_metrics['accuracy']*100:.2f}% | Macro-F1={test_metrics['macro_f1']:.4f} | Weighted-F1={test_metrics['weighted_f1']:.4f} | FAR={test_metrics['neutral_false_alarm_rate']*100:.2f}% | BinRec={test_metrics['binary_non_neutral_recall']*100:.2f}% | BinPrec={test_metrics['binary_non_neutral_precision']*100:.2f}%")
    print(f"CALIBRATION CHECK (tau={calibration_check['selected_tau']} on Val prior shift): Val Macro-F1={calibration_check['val_metrics_calibrated']['macro_f1']:.4f}, Test Macro-F1={calibration_check['test_metrics_calibrated']['macro_f1']:.4f}, Test Acc={calibration_check['test_metrics_calibrated']['accuracy']*100:.2f}%, Test FAR={calibration_check['test_metrics_calibrated']['neutral_false_alarm_rate']*100:.2f}%")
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
        json.dump(calibration_check, f, indent=2)

    np.save(EXP_DIR / "val_logits.npy", best_val_logits)
    np.save(EXP_DIR / "val_targets.npy", best_val_targets)
    np.save(EXP_DIR / "test_logits.npy", test_logits)
    np.save(EXP_DIR / "test_targets.npy", test_targets)


if __name__ == "__main__":
    main()
