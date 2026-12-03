#!/usr/bin/env python3
"""
train_expanded_model.py
=======================
Master Training Script for Expanded 12.5 FPS Multimodal Crowd Behaviour DNN.

Key Architecture:
- MobileNetV3-Small visual encoder (out_dim=256)
- 21-feature numerical MLP (out_dim=128)
- 1D Temporal Convolutions (k=3, p=1) & Masked Temporal Attention
- Multimodal Fusion Head (384 -> 128 -> 5)

Training Strategy:
- Staged Transfer Learning:
  * Phase 1 (Epochs 1-4): Freeze MobileNetV3-Small backbone. Train non-backbone components with AdamW (lr=1e-4).
  * Phase 2 (Epochs 5-10): Unfreeze top blocks of backbone (features[-3:]) with differential lr (backbone=5e-6, heads=2.5e-5).
- Source-aware balanced training pool with moderate alpha=0.65 weighting.
- Photometric augmentation applied consistently across observed clip patches.
- AMP (Automatic Mixed Precision) during training.
- Exact FP32 evaluation on frozen 7,191 validation clips after every completed epoch.
- Comprehensive logging and automatic checkpoint preservation based on validation Macro-F1.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from multimodal_network import CrowdMultimodalNetwork

EXP_DIR = PROJECT_ROOT / "experiments" / "final_expanded_training"
MANIFEST_PATH = EXP_DIR / "supervised_clips_expanded.csv"
NORM_STATS_PATH = PROJECT_ROOT / "final_dataset" / "train_norm_stats.pt"
INITIAL_CHECKPOINT_PATH = PROJECT_ROOT / "models" / "best_multimodal_balanced_fusion_fps5_t4_step5.pt"
OUTPUT_CHECKPOINT_PATH = EXP_DIR / "best_multimodal_expanded_fusion_fps12p5_t4_step2.pt"
SYSTEM_CHECKPOINT_PATH = PROJECT_ROOT / "models" / "best_multimodal_expanded_fusion_fps12p5_t4_step2.pt"

CLASS_NAMES = ["Neutral", "Panic", "Fight", "Congestion", "Abnormal"]

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class ExpandedTemporalDataset(Dataset):
    def __init__(
        self,
        clips: list[dict],
        norm_means: np.ndarray,
        norm_stds: np.ndarray,
        feature_keys: list[str],
        is_training: bool = False,
        mode: str = "fusion"
    ):
        self.clips = clips
        self.norm_means = norm_means
        self.norm_stds = norm_stds
        self.feature_keys = feature_keys
        self.is_training = is_training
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

        # Photometric augmentation parameters (shared across all T frames of a clip)
        if self.is_training:
            brightness_factor = 1.0 + random.uniform(-0.15, 0.15)
            contrast_factor = 1.0 + random.uniform(-0.15, 0.15)
        else:
            brightness_factor = 1.0
            contrast_factor = 1.0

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
                            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

                            if self.is_training:
                                # Apply photometric transforms consistently
                                rgb = np.clip(rgb * contrast_factor + (brightness_factor - 1.0) * 128.0, 0, 255)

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

def build_source_aware_pool(all_train_clips: list[dict]) -> tuple[list[dict], dict]:
    """
    Constructs the diverse, source-aware training pool:
    - Retains 100% of newly verified and existing minority clips.
    - Retains all verified hard Neutral clips in abnormal scenes.
    - Selects a representative stratified sample of normal-scene Neutral across all 20 training videos.
    """
    by_class = defaultdict(list)
    hard_neutral = []
    normal_neutral_by_vid = defaultdict(list)

    for c in all_train_clips:
        cid = int(c["class_id"])
        lbl = c["behaviour_label"]
        prov = c.get("label_provenance", "")
        vid = c["video_id"]

        if cid == 0:
            if prov == "manual_verified":
                hard_neutral.append(c)
            else:
                normal_neutral_by_vid[vid].append(c)
        else:
            by_class[lbl].append(c)

    # Retain all minority clips
    retained_clips = []
    for lbl in ["Panic", "Fight", "Congestion", "Abnormal"]:
        retained_clips.extend(by_class[lbl])

    # Retain all hard neutral
    retained_clips.extend(hard_neutral)

    # Stratified sampling of normal neutral: ~275 clips per video across 20 videos = 5,500 clips
    sampled_normal_neutral = []
    for vid, v_clips in sorted(normal_neutral_by_vid.items()):
        # Sample deterministically with even stride
        quota = min(len(v_clips), 275)
        if len(v_clips) <= quota:
            sampled_normal_neutral.extend(v_clips)
        else:
            step = len(v_clips) / quota
            indices = [int(i * step) for i in range(quota)]
            sampled_normal_neutral.extend([v_clips[i] for i in indices])

    retained_clips.extend(sampled_normal_neutral)

    # Calculate statistics
    class_counts = Counter(c["behaviour_label"] for c in retained_clips)
    pool_stats = {
        "total_retained_clips": len(retained_clips),
        "class_breakdown": dict(class_counts),
        "minority_total": sum(class_counts[c] for c in ["Panic", "Fight", "Congestion", "Abnormal"]),
        "hard_neutral_count": len(hard_neutral),
        "normal_neutral_count": len(sampled_normal_neutral),
        "unique_entities": len(set(c["entity_id"] for c in retained_clips)),
    }

    # Save to CSV
    selected_csv = EXP_DIR / "selected_training_samples.csv"
    headers = list(retained_clips[0].keys())
    with open(selected_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows(retained_clips)

    return retained_clips, pool_stats

def create_source_aware_sampler(clips: list[dict], samples_per_epoch: int = 8000, alpha: float = 0.65) -> tuple[WeightedRandomSampler, dict]:
    """
    Creates a WeightedRandomSampler with moderate power alpha=0.65.
    Calculates exact effective draws per class and repetition rate.
    """
    class_counts = Counter(int(c["class_id"]) for c in clips)
    class_weights = {}
    for cid, cnt in class_counts.items():
        class_weights[cid] = (1.0 / cnt) ** alpha

    sample_weights = [class_weights[int(c["class_id"])] for c in clips]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=samples_per_epoch,
        replacement=True
    )

    # Compute expected draws
    total_w = sum(sample_weights)
    expected_draws = {}
    repetition_rates = {}
    for cid, cname in enumerate(CLASS_NAMES):
        cnt = class_counts[cid]
        w_sum = sum(sample_weights[i] for i, c in enumerate(clips) if int(c["class_id"]) == cid)
        exp_d = (w_sum / total_w) * samples_per_epoch
        expected_draws[cname] = round(exp_d, 1)
        repetition_rates[cname] = round(exp_d / cnt, 2) if cnt > 0 else 0.0

    sampler_stats = {
        "samples_per_epoch": samples_per_epoch,
        "alpha": alpha,
        "expected_draws_per_epoch": expected_draws,
        "repetition_rate_per_epoch": repetition_rates,
        "pool_class_counts": {CLASS_NAMES[cid]: cnt for cid, cnt in class_counts.items()}
    }

    with open(EXP_DIR / "sampler_exposure_statistics.json", "w", encoding="utf-8") as f:
        json.dump(sampler_stats, f, indent=2)

    return sampler, sampler_stats

def evaluate_model(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    all_logits = []

    with torch.no_grad():
        for batch in loader:
            b_v = batch["visual"].to(device)
            b_n = batch["numerical"].to(device)
            b_m = batch["mask"].to(device)
            b_y = batch["label"].to(device)

            logits = model(b_v, b_n, b_m)
            loss = criterion(logits, b_y)
            total_loss += loss.item() * len(b_y)

            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(b_y.cpu().numpy())
            all_logits.append(logits.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_logits = np.concatenate(all_logits, axis=0)

    val_loss = total_loss / len(all_targets)
    val_acc = np.mean(all_preds == all_targets)
    val_macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    val_weighted_f1 = f1_score(all_targets, all_preds, average="weighted", zero_division=0)

    clf_rep = classification_report(all_targets, all_preds, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    conf_mat = confusion_matrix(all_targets, all_preds, labels=list(range(5)))

    bin_targets = (all_targets > 0).astype(int)
    bin_preds = (all_preds > 0).astype(int)
    bin_cm = confusion_matrix(bin_targets, bin_preds, labels=[0, 1])
    tn, fp, fn, tp = bin_cm.ravel()
    neutral_far = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    bin_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    bin_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    per_class = {}
    for cname in CLASS_NAMES:
        per_class[cname] = {
            "precision": float(clf_rep[cname]["precision"]),
            "recall": float(clf_rep[cname]["recall"]),
            "f1": float(clf_rep[cname]["f1-score"]),
            "support": int(clf_rep[cname]["support"]),
        }

    return {
        "loss": float(val_loss),
        "accuracy": float(val_acc),
        "macro_f1": float(val_macro_f1),
        "weighted_f1": float(val_weighted_f1),
        "neutral_false_alarm_rate": float(neutral_far),
        "binary_non_neutral_recall": float(bin_recall),
        "binary_precision": float(bin_prec),
        "per_class": per_class,
        "confusion_matrix": conf_mat.tolist(),
    }, all_logits, all_targets

def main():
    print("=" * 80, flush=True)
    print("STARTING MASTER TRAINING (12.5 FPS EXPANDED DATASET)", flush=True)
    print("=" * 80, flush=True)

    parser = argparse.ArgumentParser(description="Master Training for Expanded 12.5 FPS Multimodal DNN")
    parser.add_argument("--candidate", type=str, default="B", choices=["A", "B"], help="Candidate model: A (warm-start) or B (fresh non-backbone init)")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--samples_per_epoch", type=int, default=8000)
    parser.add_argument("--phase1_epochs", type=int, default=5, help="Epochs with frozen backbone (default: 5)")
    parser.add_argument("--phase2_epochs", type=int, default=4, help="Epochs with selective fine-tuning (default: 4)")
    parser.add_argument("--patience", type=int, default=4, help="Early stopping patience (default: 4)")
    parser.add_argument("--phase1_lr", type=float, default=2e-4)
    parser.add_argument("--phase2_backbone_lr", type=float, default=1e-5)
    parser.add_argument("--phase2_heads_lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 80)
    print(f"MASTER TRAINING EXPERIMENT (CANDIDATE {args.candidate}) ON {device}")
    print(f"Config: 12.5 FPS, Samples/epoch={args.samples_per_epoch}, Phase1_lr={args.phase1_lr}")
    print("=" * 80)

    # 1. Load Norm Stats
    norm_stats = torch.load(NORM_STATS_PATH, map_location="cpu", weights_only=True)
    norm_means = norm_stats["means"].numpy()
    norm_stds = norm_stats["stds"].numpy()
    feature_keys = norm_stats["feature_keys"]

    # 2. Load Manifest Clips
    all_train_clips = []
    val_clips = []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["is_supervised_valid"]) != 1:
                continue
            if r["partition"] == "train":
                all_train_clips.append(r)
            elif r["partition"] == "val" and int(r["is_historical_eval"]) == 1:
                val_clips.append(r)

    print(f"Loaded {len(all_train_clips):,} eligible training clips and {len(val_clips):,} historical validation clips.")

    # 3. Construct Balanced Training Pool
    train_pool, pool_stats = build_source_aware_pool(all_train_clips)
    print(f"\n[Training Pool] Retained {pool_stats['total_retained_clips']:,} clips:")
    for k, v in pool_stats["class_breakdown"].items():
        print(f"  {k:12s}: {v:5,d} clips")
    print(f"  Hard Neutral: {pool_stats['hard_neutral_count']:,} | Normal Neutral: {pool_stats['normal_neutral_count']:,}")

    # 4. Construct Sampler
    train_sampler, sampler_stats = create_source_aware_sampler(train_pool, samples_per_epoch=args.samples_per_epoch, alpha=0.65)
    print(f"\n[Sampler] Expected class exposure per {args.samples_per_epoch} epoch draws:")
    for k, d in sampler_stats["expected_draws_per_epoch"].items():
        rep = sampler_stats["repetition_rate_per_epoch"][k]
        print(f"  {k:12s}: ~{d:5.0f} draws (pool rep: {rep:.2f}x)")

    # 5. DataLoaders
    train_ds = ExpandedTemporalDataset(train_pool, norm_means, norm_stds, feature_keys, is_training=True, mode="fusion")
    val_ds = ExpandedTemporalDataset(val_clips, norm_means, norm_stds, feature_keys, is_training=False, mode="fusion")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    # 6. Initialize Network
    cand_name = f"candidate_{args.candidate.lower()}"
    cand_checkpoint_path = EXP_DIR / f"{cand_name}_checkpoint.pt"
    cand_log_path = EXP_DIR / f"{cand_name}_log.json"
    cand_metrics_path = EXP_DIR / f"{cand_name}_val_metrics.json"
    cand_cm_path = EXP_DIR / f"{cand_name}_confusion_matrix.json"
    cand_logits_path = EXP_DIR / f"{cand_name}_val_logits.npy"
    cand_targets_path = EXP_DIR / f"{cand_name}_val_targets.npy"

    model = CrowdMultimodalNetwork(num_classes=5, num_numerical_features=21, mode="fusion", pretrained_visual=True, dropout=0.3)
    if args.candidate == "A":
        print(f"\n[Model Initialization] Candidate A: Loading warm-start weights from {INITIAL_CHECKPOINT_PATH}")
        sd = torch.load(INITIAL_CHECKPOINT_PATH, map_location="cpu", weights_only=True)
        if "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        model.load_state_dict(sd)
    else:
        print(f"\n[Model Initialization] Candidate B: Fresh non-backbone initialization + ImageNet MobileNetV3-Small visual backbone")

    model.to(device)

    # Epoch 0 Baseline Evaluation
    criterion = nn.CrossEntropyLoss()
    print(f"\n--- Evaluating Epoch 0 ({'Warm-Start Initial State' if args.candidate == 'A' else 'Random Initialization'}) ---")
    ep0_metrics, ep0_logits, ep0_targets = evaluate_model(model, val_loader, criterion, device)
    print(f"Epoch 0 Validation: Loss={ep0_metrics['loss']:.4f}, Acc={ep0_metrics['accuracy']:.4f}, Macro-F1={ep0_metrics['macro_f1']:.4f}")
    for cname in CLASS_NAMES:
        f = ep0_metrics['per_class'][cname]['f1']
        r = ep0_metrics['per_class'][cname]['recall']
        print(f"  {cname:12s}: F1={f:.4f}, Recall={r:.4f}")

    if args.candidate == "A":
        best_val_macro_f1 = ep0_metrics["macro_f1"]
    else:
        best_val_macro_f1 = 0.0

    best_epoch = 0
    best_metrics = ep0_metrics
    best_logits = ep0_logits
    best_targets = ep0_targets

    # Save initial candidate checkpoint
    torch.save({
        "epoch": 0,
        "candidate": args.candidate,
        "model_state_dict": model.state_dict(),
        "macro_f1": ep0_metrics["macro_f1"],
        "metrics": best_metrics
    }, cand_checkpoint_path)

    training_log = [
        {"epoch": 0, "phase": "epoch_zero_init", "train_loss": 0.0, "val_metrics": ep0_metrics}
    ]

    scaler = torch.amp.GradScaler('cuda') if device.type == "cuda" else None
    total_epochs = args.phase1_epochs + args.phase2_epochs
    patience_counter = 0

    # -------------------------------------------------------------
    # PHASE 1: FROZEN BACKBONE TRAINING (EPOCHS 1 - 4)
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print(f"PHASE 1: TRAINING NON-BACKBONE COMPONENTS (EPOCHS 1-{args.phase1_epochs})")
    print("=" * 80)

    # Freeze backbone
    for param in model.visual_branch.features.parameters():
        param.requires_grad = False
    model.visual_branch.features.eval()

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.phase1_lr,
        weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.phase1_epochs, eta_min=1e-5)

    current_phase = "Phase 1 (Heads only)"
    for epoch in range(1, total_epochs + 1):
        if epoch == args.phase1_epochs + 1:
            # ---------------------------------------------------------
            # PHASE 2: SELECTIVE BACKBONE FINE-TUNING (EPOCHS 5 - 8)
            # ---------------------------------------------------------
            print("\n" + "=" * 80)
            print(f"PHASE 2: SELECTIVE BACKBONE FINE-TUNING (EPOCHS {epoch}-{total_epochs})")
            print("=" * 80)
            current_phase = "Phase 2 (Selective Fine-tuning)"

            # Unfreeze top 3 blocks of MobileNetV3-Small
            for block in model.visual_branch.features[-3:]:
                for param in block.parameters():
                    param.requires_grad = True

            backbone_params = [p for p in model.visual_branch.features.parameters() if p.requires_grad]
            heads_params = [p for n, p in model.named_parameters() if not n.startswith("visual_branch.features") and p.requires_grad]

            optimizer = torch.optim.AdamW([
                {"params": backbone_params, "lr": args.phase2_backbone_lr},
                {"params": heads_params, "lr": args.phase2_heads_lr}
            ], weight_decay=args.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.phase2_epochs, eta_min=1e-6)

        model.train()
        # Keep frozen backbone parts in eval mode
        if epoch <= args.phase1_epochs:
            model.visual_branch.features.eval()
        else:
            # Keep only the unfrozen top blocks in train mode, remaining in eval
            model.visual_branch.features.eval()
            for block in model.visual_branch.features[-3:]:
                block.train()

        running_loss = 0.0
        train_steps = 0
        train_preds = []
        train_targets = []
        t0 = time.time()

        for batch in train_loader:
            b_v = batch["visual"].to(device)
            b_n = batch["numerical"].to(device)
            b_m = batch["mask"].to(device)
            b_y = batch["label"].to(device)

            optimizer.zero_grad()
            if scaler is not None:
                with torch.amp.autocast('cuda'):
                    logits = model(b_v, b_n, b_m)
                    loss = criterion(logits, b_y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(b_v, b_n, b_m)
                loss = criterion(logits, b_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

            running_loss += loss.item() * len(b_y)
            train_steps += len(b_y)
            train_preds.extend(torch.argmax(logits, dim=1).detach().cpu().numpy())
            train_targets.extend(b_y.cpu().numpy())

        scheduler.step()
        train_duration = time.time() - t0
        train_loss = running_loss / train_steps
        train_acc = np.mean(np.array(train_preds) == np.array(train_targets))
        train_macro_f1 = f1_score(train_targets, train_preds, average="macro", zero_division=0)

        # Validation evaluation
        val_res, val_logits, val_targets = evaluate_model(model, val_loader, criterion, device)
        val_macro = val_res["macro_f1"]

        print(f"\n[Epoch {epoch:02d}/{total_epochs:02d}] {current_phase} (took {train_duration:.1f}s)")
        print(f"  Train: Loss={train_loss:.4f}, Acc={train_acc * 100:.2f}%, Macro-F1={train_macro_f1:.4f}")
        print(f"  Val:   Loss={val_res['loss']:.4f}, Acc={val_res['accuracy'] * 100:.2f}%, Macro-F1={val_macro:.4f}, Weighted-F1={val_res['weighted_f1']:.4f}")
        print(f"  FAR:   {val_res['neutral_false_alarm_rate'] * 100:.2f}% | Binary Non-Neutral Recall: {val_res['binary_non_neutral_recall'] * 100:.2f}%")
        for cname in CLASS_NAMES:
            cf1 = val_res['per_class'][cname]['f1']
            crec = val_res['per_class'][cname]['recall']
            print(f"    - {cname:10s}: F1={cf1:.4f}, Recall={crec:.4f}")

        training_log.append({
            "epoch": epoch,
            "phase": current_phase,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "train_macro_f1": train_macro_f1,
            "val_metrics": val_res,
        })

        # Check for improvement
        if val_macro > best_val_macro_f1:
            imp = val_macro - best_val_macro_f1
            best_val_macro_f1 = val_macro
            best_epoch = epoch
            best_metrics = val_res
            best_logits = val_logits
            best_targets = val_targets
            patience_counter = 0

            # Save best checkpoint
            torch.save({
                "epoch": epoch,
                "candidate": args.candidate,
                "model_state_dict": model.state_dict(),
                "macro_f1": best_val_macro_f1,
                "accuracy": val_res["accuracy"],
                "metrics": best_metrics,
                "config": "fps12p5_t4_step2"
            }, cand_checkpoint_path)

            print(f"  >>> NEW BEST MODEL SAVED! (+{imp:.4f} Macro-F1 -> {best_val_macro_f1:.4f})")
        else:
            patience_counter += 1
            print(f"  --- No improvement (Patience: {patience_counter}/{args.patience})")
            if patience_counter >= args.patience:
                print(f"\n[Early Stopping] Triggered after {args.patience} evaluations without improvement.")
                break

    print("\n" + "=" * 80)
    print(f"TRAINING COMPLETE (CANDIDATE {args.candidate}). Best Epoch: {best_epoch} with Validation Macro-F1: {best_val_macro_f1:.4f}")
    print("=" * 80)

    # Save training log and validation metrics
    with open(cand_log_path, "w", encoding="utf-8") as f:
        json.dump(training_log, f, indent=2)

    with open(cand_metrics_path, "w", encoding="utf-8") as f:
        json.dump(best_metrics, f, indent=2)

    with open(cand_cm_path, "w", encoding="utf-8") as f:
        json.dump(best_metrics["confusion_matrix"], f, indent=2)

    np.save(cand_logits_path, best_logits)
    np.save(cand_targets_path, best_targets)
    print(f"Candidate {args.candidate} results saved to {EXP_DIR}")

if __name__ == "__main__":
    main()
