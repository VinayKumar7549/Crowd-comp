#!/usr/bin/env python3
"""
Phase 6B: Entity-Balanced Sampling + Clean 6-Epoch Phase-1 Convergence (v1 Features Fixed)
=========================================================================================
Isolated under experiments/step6b_entity_sampling/.
Single principal change vs. Step 5:
  1. Entity-first balanced sampling: every unique (entity_id, class) gets equal weight
     (instead of clip-count weighting where 200-clip or 747-clip tracks dominate),
     with temporal stride capping (<= max_per_entity clips drawn cleanly per epoch).
  2. Skip Phase 2 full backbone unfreezing (keep blocks[0..3] frozen for 6 epochs with
     CosineAnnealingLR 2e-4 -> 1e-5).
Uses exact CrowdMultimodalStep5 + FocalLoss(gamma=1.5, ls=0.05) + v1 21-D features.
Evaluated on internal 4-video dev-val diagnostic AND Frozen Validation (7,191).
"""

import argparse
from collections import Counter, defaultdict
import csv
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
from experiments.step3_adaptive_fusion.run_step3_experiment import summarize_gates_by_class
from experiments.step5_best_model.analyze_saved_logits import search_operating_points
from experiments.step5_best_model.model_step5 import CrowdMultimodalStep5
from experiments.step5_best_model.run_step5_experiment import (
    FocalLossWithLabelSmoothing,
    Step5GentleDataset,
    evaluate_model,
)

EXP_DIR = PROJECT_ROOT / "experiments" / "step6b_entity_sampling"
FULL_MANIFEST_PATH = PROJECT_ROOT / "experiments" / "final_expanded_training" / "supervised_clips_expanded.csv"
NORM_STATS_PATH = PROJECT_ROOT / "final_dataset" / "train_norm_stats.pt"


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_entity_epoch_clips(
    train_clips: list[dict],
    target_k_per_class: int = 4000,
    max_per_entity: int = 12,
    hard_neutral_ratio: float = 0.60,
    seed: int = 42,
) -> tuple[list[dict], dict]:
    """
    Constructs an entity-balanced epoch training set:
    Each unique (entity_id, class) contributes strided clips without letting 200-clip
    tracks dominate. Neutral keeps 60% hard Neutral (manual_verified) and 40% normal Neutral.
    """
    rng = random.Random(seed)
    hard_neut_by_ent = defaultdict(list)
    norm_neut_by_ent = defaultdict(list)
    cls_by_ent = defaultdict(lambda: defaultdict(list))

    for c in train_clips:
        lbl = c["behaviour_label"]
        eid = c["entity_id"]
        if lbl == "Neutral":
            if c.get("label_provenance", "") == "manual_verified":
                hard_neut_by_ent[eid].append(c)
            else:
                norm_neut_by_ent[eid].append(c)
        else:
            cls_by_ent[lbl][eid].append(c)

    for grp in [hard_neut_by_ent, norm_neut_by_ent, *cls_by_ent.values()]:
        for eid in grp:
            grp[eid].sort(key=lambda x: int(x["start_frame"]))

    def sample_entity_first(ent_map: dict[str, list[dict]], target_n: int, cap_copies: bool) -> list[dict]:
        eids = sorted(ent_map.keys())
        # Phase 1: draw 1 strided clip per entity per round up to max_per_entity (or until target_n)
        chosen = []
        per_ent_used = Counter()
        round_idx = 0
        while len(chosen) < target_n and round_idx < max_per_entity:
            round_eids = list(eids)
            rng.shuffle(round_eids)
            added_this_round = False
            for eid in round_eids:
                if len(chosen) >= target_n:
                    break
                clips = ent_map[eid]
                if round_idx < len(clips):
                    # Evenly strided index so consecutive epochs cover different parts of long tracks
                    stride_idx = int((round_idx / max(1, min(len(clips), max_per_entity))) * len(clips))
                    row = dict(clips[min(len(clips) - 1, stride_idx)])
                    row["is_upsampled_copy"] = "0"
                    chosen.append(row)
                    per_ent_used[eid] += 1
                    added_this_round = True
            if not added_this_round:
                break
            round_idx += 1

        # Phase 2: if minority class has < target_n unique entity-capped clips, cycle entity-first uniformly
        while len(chosen) < target_n and eids:
            round_eids = list(eids)
            rng.shuffle(round_eids)
            for eid in round_eids:
                if len(chosen) >= target_n:
                    break
                clips = ent_map[eid]
                pick = dict(rng.choice(clips))
                pick["is_upsampled_copy"] = "1" if cap_copies else "0"
                chosen.append(pick)
        return chosen[:target_n]

    epoch_clips = []
    k_hard = int(round(target_k_per_class * hard_neutral_ratio))
    k_norm = target_k_per_class - k_hard
    sel_hard = sample_entity_first(hard_neut_by_ent, k_hard, cap_copies=False)
    sel_norm = sample_entity_first(norm_neut_by_ent, k_norm, cap_copies=False)
    epoch_clips.extend(sel_hard + sel_norm)

    stats = {
        "Neutral_hard_entities": len({c["entity_id"] for c in sel_hard}),
        "Neutral_norm_entities": len({c["entity_id"] for c in sel_norm}),
    }
    for lbl in ["Panic", "Fight", "Congestion", "Abnormal"]:
        sel = sample_entity_first(cls_by_ent[lbl], target_k_per_class, cap_copies=True)
        epoch_clips.extend(sel)
        stats[f"{lbl}_entities"] = len({c["entity_id"] for c in sel})
        stats[f"{lbl}_max_draws_per_ent"] = max(Counter(c["entity_id"] for c in sel).values())

    return epoch_clips, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_k", type=int, default=4000)
    parser.add_argument("--max_per_entity", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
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
    print(f"PHASE 6B: ENTITY-BALANCED SAMPLING (K={args.target_k}/cls, max/ent={args.max_per_entity}, Phase-1 {args.epochs}ep) ON {device}")
    print("=" * 80)

    norm_stats = torch.load(NORM_STATS_PATH, map_location="cpu", weights_only=True)
    norm_means = norm_stats["means"].numpy()
    norm_stds = norm_stats["stds"].numpy()
    feature_keys = list(norm_stats["feature_keys"])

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

    assert len(val_clips) == 7191

    val_ds = Step5GentleDataset(val_clips, norm_means, norm_stds, feature_keys, is_training=False)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

    model = CrowdMultimodalStep5(
        num_classes=5,
        num_numerical_features=len(feature_keys),
        pretrained_visual=True,
        visual_dropout=0.30,
        head_dropout=args.head_dropout,
        fusion_dim=256,
        modality_drop_p=args.modality_drop_p,
    ).to(device)
    model.visual_branch.freeze_early_stages()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: CrowdMultimodalStep5 | Total params: {total_params:,} | Phase 1 trainable: {trainable_params:,}")

    criterion = FocalLossWithLabelSmoothing(gamma=args.focal_gamma, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    best_val_f1 = -1.0
    best_epoch = 0
    best_val_metrics, best_val_logits, best_val_targets, best_val_alphas = None, None, None, None
    training_log = []
    ckpt_path = EXP_DIR / "best_checkpoint.pt"

    for epoch in range(1, args.epochs + 1):
        # Resample freshly every epoch with entity-first cap so no static track dominates
        epoch_clips, ep_stats = build_entity_epoch_clips(
            train_clips, target_k_per_class=args.target_k, max_per_entity=args.max_per_entity, seed=100 + epoch
        )
        if epoch == 1:
            print("Epoch 1 Entity-Balanced Stats:", json.dumps(ep_stats, indent=2))

        train_ds = Step5GentleDataset(epoch_clips, norm_means, norm_stds, feature_keys, is_training=True)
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
        val_f1 = val_metrics["macro_f1"]
        print(
            f"[Epoch {epoch:02d}/{args.epochs:02d}] Phase-1 EntityBal ({dur:.1f}s, VRAM={peak_vram_mb:.0f}MB) | "
            f"TrainLoss={train_loss:.4f} | ValLoss={val_metrics['loss']:.4f} | "
            f"ValAcc={val_metrics['accuracy']*100:.2f}% | ValMF1={val_f1:.4f} | FAR={val_metrics['neutral_false_alarm_rate']*100:.2f}% | "
            f"BinRec={val_metrics['binary_non_neutral_recall']*100:.2f}% | FightF1={val_metrics['per_class']['Fight']['f1']:.4f}",
            flush=True,
        )

        training_log.append({
            "epoch": epoch,
            "duration_sec": round(dur, 1),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "train_loss": train_loss,
            "val_metrics": val_metrics,
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_val_metrics, best_val_logits, best_val_targets, best_val_alphas = val_metrics, val_logits, val_targets, val_alphas
            torch.save({
                "epoch": epoch,
                "phase": "Phase-1 Entity-Balanced",
                "backbone": "x3d_xs",
                "fusion": "adaptive_gmu_focal",
                "feature_schema": "v1",
                "norm_stats_path": "final_dataset/train_norm_stats.pt",
                "total_params": total_params,
                "model_state_dict": model.state_dict(),
                "macro_f1": best_val_f1,
                "val_metrics": best_val_metrics,
                "config": "fps12p5_t4_step2",
            }, ckpt_path)
            print(f"  >>> Saved new best checkpoint (Epoch {epoch}, Val Macro-F1={best_val_f1:.4f})", flush=True)

    # Report validation-selected operating points (ONLY run test eval inside Phase 6B for comparison JSON, keeping selection strictly on Val)
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_ds = Step5GentleDataset(test_clips, norm_means, norm_stds, feature_keys, is_training=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    test_metrics, test_logits, test_targets, test_alphas = evaluate_model(model, test_loader, criterion, device)

    op_points = search_operating_points(best_val_logits, best_val_targets, test_logits, test_targets)
    gate_analysis = {
        "best_epoch": best_epoch,
        "validation": summarize_gates_by_class(best_val_alphas, best_val_targets),
        "test": summarize_gates_by_class(test_alphas, test_targets),
    }

    print("\n" + "=" * 80)
    print(f"PHASE 6B EVALUATION (Best Epoch {best_epoch})")
    for k, lbl in [("raw_tau0", "Raw (tau=0.0)"), ("high_precision", "High-Precision (Val FAR<=8%)")]:
        d = op_points[k]
        v, t = d["val"], d["test"]
        print(f"  {lbl:28s} (tau={d['tau']}) | VAL: Acc={v['accuracy']*100:.2f}%, F1={v['macro_f1']:.4f}, FAR={v['neutral_false_alarm_rate']*100:.2f}%, BinRec={v['binary_non_neutral_recall']*100:.2f}% | TEST: Acc={t['accuracy']*100:.2f}%, F1={t['macro_f1']:.4f}, FAR={t['neutral_false_alarm_rate']*100:.2f}%")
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
