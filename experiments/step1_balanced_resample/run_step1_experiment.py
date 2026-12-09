#!/usr/bin/env python3
"""
Step 1 Controlled Experiment: Balanced Training Data (Downsample Neutral + Upsample Minorities)
================================================================================================
Isolated experiment under experiments/step1_balanced_resample/.
- Does NOT modify multimodal_network.py or the 20/5/5 whole-video split.
- Does NOT touch experiments/final_expanded_training/, experiments/candidate_b_calibrated/,
  or final_submission_package/.
- Uses uniform DataLoader shuffling (no WeightedRandomSampler), unweighted CrossEntropyLoss,
  and raw argmax (tau = 0.0).
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from multimodal_network import CrowdMultimodalNetwork

EXP_DIR = PROJECT_ROOT / "experiments" / "step1_balanced_resample"
MANIFEST_PATH = PROJECT_ROOT / "experiments" / "final_expanded_training" / "supervised_clips_expanded.csv"
NORM_STATS_PATH = PROJECT_ROOT / "final_dataset" / "train_norm_stats.pt"

CLASS_NAMES = ["Neutral", "Panic", "Fight", "Congestion", "Abnormal"]

CANDIDATE_B_REF = {
    "val": {"accuracy": 0.70894, "macro_f1": 0.4224, "neutral_false_alarm_rate": 0.13372},
    "test": {"accuracy": 0.6740, "macro_f1": 0.4145, "neutral_false_alarm_rate": 0.2254},
}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stratified_downsample(clips: list[dict], target_k: int, rng: random.Random) -> list[dict]:
    """Deterministically downsample clips while preserving proportional video representation."""
    if len(clips) <= target_k:
        return list(clips)
    by_vid = defaultdict(list)
    for c in clips:
        by_vid[c["video_id"]].append(c)
    total = len(clips)
    selected = []
    # Initial proportional allocation per video
    remainders = []
    for vid in sorted(by_vid.keys()):
        v_clips = sorted(by_vid[vid], key=lambda x: x["clip_id"])
        exact = (len(v_clips) / total) * target_k
        quota = min(len(v_clips), int(exact))
        if quota > 0:
            step = len(v_clips) / quota
            selected.extend(v_clips[int(i * step)] for i in range(quota))
        remainders.append((exact - quota, vid, v_clips, quota))

    # Fill any rounding deficit from largest remainders
    deficit = target_k - len(selected)
    if deficit > 0:
        selected_ids = {c["clip_id"] for c in selected}
        pool_extra = []
        for _, vid, v_clips, _ in sorted(remainders, reverse=True):
            for c in v_clips:
                if c["clip_id"] not in selected_ids:
                    pool_extra.append(c)
        rng.shuffle(pool_extra)
        selected.extend(pool_extra[:deficit])

    return selected[:target_k]


def build_balanced_training_set(
    all_train_clips: list[dict],
    target_k: int = 5000,
    hard_neutral_ratio: float = 0.60,
    seed: int = 42,
) -> tuple[list[dict], dict]:
    """
    Constructs a strictly balanced training set with target_k clips per class:
    - Neutral: stratified downsample keeping 60% Hard Neutral (manual_verified in abnormal scenes)
      and 40% Normal Neutral (accepted_matlab_normal) across training videos.
    - Minorities (< target_k): retain 100% original clips (is_upsampled_copy=0) plus
      stratified duplicated copies (is_upsampled_copy=1) up to target_k.
    - Abnormal (> target_k): stratified downsample to target_k.
    """
    rng = random.Random(seed)

    hard_neutral = []
    normal_neutral = []
    by_class = defaultdict(list)

    for c in all_train_clips:
        lbl = c["behaviour_label"]
        prov = c.get("label_provenance", "")
        if lbl == "Neutral":
            if prov == "manual_verified":
                hard_neutral.append(c)
            else:
                normal_neutral.append(c)
        else:
            by_class[lbl].append(c)

    raw_counts = {
        "Neutral_total": len(hard_neutral) + len(normal_neutral),
        "Neutral_hard": len(hard_neutral),
        "Neutral_normal": len(normal_neutral),
        "Panic": len(by_class["Panic"]),
        "Fight": len(by_class["Fight"]),
        "Congestion": len(by_class["Congestion"]),
        "Abnormal": len(by_class["Abnormal"]),
    }

    balanced_rows = []
    copy_summary = {}

    # 1. Downsample Neutral (60% hard, 40% normal)
    k_hard = min(len(hard_neutral), int(round(target_k * hard_neutral_ratio)))
    k_norm = target_k - k_hard
    sel_hard = stratified_downsample(hard_neutral, k_hard, rng)
    sel_norm = stratified_downsample(normal_neutral, k_norm, rng)
    for c in sel_hard + sel_norm:
        row = dict(c)
        row["is_upsampled_copy"] = "0"
        row["copy_index"] = "0"
        balanced_rows.append(row)
    copy_summary["Neutral"] = {
        "original_kept": len(sel_hard) + len(sel_norm),
        "hard_neutral_kept": len(sel_hard),
        "normal_neutral_kept": len(sel_norm),
        "upsampled_copies": 0,
        "total": len(sel_hard) + len(sel_norm),
    }

    # 2. Resample the 4 minority classes to target_k
    for lbl in ["Panic", "Fight", "Congestion", "Abnormal"]:
        cls_clips = sorted(by_class[lbl], key=lambda x: x["clip_id"])
        n_orig = len(cls_clips)
        if n_orig >= target_k:
            chosen = stratified_downsample(cls_clips, target_k, rng)
            for c in chosen:
                row = dict(c)
                row["is_upsampled_copy"] = "0"
                row["copy_index"] = "0"
                balanced_rows.append(row)
            copy_summary[lbl] = {
                "original_kept": len(chosen),
                "upsampled_copies": 0,
                "total": len(chosen),
            }
        else:
            # Keep 1 clean original of every clip
            for c in cls_clips:
                row = dict(c)
                row["is_upsampled_copy"] = "0"
                row["copy_index"] = "0"
                balanced_rows.append(row)
            needed = target_k - n_orig
            full_cycles = needed // n_orig
            rem = needed % n_orig
            copy_idx = 1
            for _ in range(full_cycles):
                for c in cls_clips:
                    row = dict(c)
                    row["is_upsampled_copy"] = "1"
                    row["copy_index"] = str(copy_idx)
                    balanced_rows.append(row)
                copy_idx += 1
            if rem > 0:
                rem_clips = list(cls_clips)
                rng.shuffle(rem_clips)
                for c in rem_clips[:rem]:
                    row = dict(c)
                    row["is_upsampled_copy"] = "1"
                    row["copy_index"] = str(copy_idx)
                    balanced_rows.append(row)
            copy_summary[lbl] = {
                "original_kept": n_orig,
                "upsampled_copies": needed,
                "duplication_factor": round(target_k / n_orig, 2),
                "total": target_k,
            }

    stats = {
        "target_k_per_class": target_k,
        "total_balanced_clips": len(balanced_rows),
        "raw_valid_train_counts": raw_counts,
        "balanced_breakdown": copy_summary,
    }
    return balanced_rows, stats


class BalancedResampleDataset(Dataset):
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

        # Safe mild visual jitter (brightness/contrast only, no horizontal flip)
        if self.is_training:
            b_range = 0.15 if is_copy else 0.10
            c_range = 0.15 if is_copy else 0.10
            brightness_factor = 1.0 + random.uniform(-b_range, b_range)
            contrast_factor = 1.0 + random.uniform(-c_range, c_range)
        else:
            brightness_factor = 1.0
            contrast_factor = 1.0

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
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
                        if self.is_training:
                            rgb = np.clip(rgb * contrast_factor + (brightness_factor - 1.0) * 128.0, 0, 255)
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


def compute_full_metrics(logits: np.ndarray, targets: np.ndarray, loss: float | None = None) -> dict:
    preds = np.argmax(logits, axis=-1)
    acc = float(np.mean(preds == targets))
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(targets, preds, average="weighted", zero_division=0))
    clf_rep = classification_report(targets, preds, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    conf_mat = confusion_matrix(targets, preds, labels=list(range(5)))

    bin_targets = (targets > 0).astype(int)
    bin_preds = (preds > 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(bin_targets, bin_preds, labels=[0, 1]).ravel()
    far = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
    bin_rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    bin_prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0

    per_class = {
        cname: {
            "precision": float(clf_rep[cname]["precision"]),
            "recall": float(clf_rep[cname]["recall"]),
            "f1": float(clf_rep[cname]["f1-score"]),
            "support": int(clf_rep[cname]["support"]),
        }
        for cname in CLASS_NAMES
    }

    res = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "neutral_false_alarm_rate": far,
        "binary_non_neutral_recall": bin_rec,
        "binary_non_neutral_precision": bin_prec,
        "per_class": per_class,
        "confusion_matrix": conf_mat.tolist(),
    }
    if loss is not None:
        res["loss"] = float(loss)
    return res


def evaluate_model(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    all_logits = []
    all_targets = []
    with torch.no_grad():
        for batch in loader:
            b_v = batch["visual"].to(device)
            b_n = batch["numerical"].to(device)
            b_m = batch["mask"].to(device)
            b_y = batch["label"].to(device)
            logits = model(b_v, b_n, b_m)
            loss = criterion(logits, b_y)
            total_loss += loss.item() * len(b_y)
            all_logits.append(logits.cpu().numpy())
            all_targets.append(b_y.cpu().numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    metrics = compute_full_metrics(logits_np, targets_np, loss=total_loss / len(targets_np))
    return metrics, logits_np, targets_np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_k", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--phase1_epochs", type=int, default=5)
    parser.add_argument("--phase2_epochs", type=int, default=4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--phase1_lr", type=float, default=2e-4)
    parser.add_argument("--phase2_backbone_lr", type=float, default=1e-5)
    parser.add_argument("--phase2_heads_lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--noise_std", type=float, default=0.015)
    args = parser.parse_args()

    set_seed(42)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 80)
    print(f"STEP 1 EXPERIMENT: BALANCED RESAMPLE (K={args.target_k}/class) ON {device}")
    print("=" * 80)

    # Verify norm stats strictly from training split
    norm_stats = torch.load(NORM_STATS_PATH, map_location="cpu", weights_only=True)
    norm_means = norm_stats["means"].numpy()
    norm_stds = norm_stats["stds"].numpy()
    feature_keys = list(norm_stats["feature_keys"])

    # Load frozen 20/5/5 manifest
    train_clips, val_clips, test_clips = [], [], []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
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

    assert len(val_clips) == 7191, f"Expected 7191 val clips, got {len(val_clips)}"
    assert len(test_clips) == 7187, f"Expected 7187 test clips, got {len(test_clips)}"

    balanced_train, ds_stats = build_balanced_training_set(train_clips, target_k=args.target_k, seed=42)
    print("Raw valid training counts:", json.dumps(ds_stats["raw_valid_train_counts"], indent=2))
    print("Balanced training breakdown:", json.dumps(ds_stats["balanced_breakdown"], indent=2))

    # Save balanced manifest & summary
    with open(EXP_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(ds_stats, f, indent=2)

    fieldnames = list(balanced_train[0].keys())
    with open(EXP_DIR / "balanced_train_manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(balanced_train)

    train_ds = BalancedResampleDataset(balanced_train, norm_means, norm_stds, feature_keys, is_training=True, upsample_noise_std=args.noise_std)
    val_ds = BalancedResampleDataset(val_clips, norm_means, norm_stds, feature_keys, is_training=False, upsample_noise_std=0.0)
    test_ds = BalancedResampleDataset(test_clips, norm_means, norm_stds, feature_keys, is_training=False, upsample_noise_std=0.0)

    # Uniform shuffling (WeightedRandomSampler OFF)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

    # Exact existing CrowdMultimodalNetwork
    model = CrowdMultimodalNetwork(num_classes=5, num_numerical_features=len(feature_keys), mode="fusion", pretrained_visual=True, dropout=0.3).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"CrowdMultimodalNetwork total parameters: {total_params:,}")

    # Standard unweighted CrossEntropyLoss
    criterion = nn.CrossEntropyLoss()

    # Phase 1: Freeze MobileNetV3-Small backbone
    for p in model.visual_branch.features.parameters():
        p.requires_grad = False
    model.visual_branch.features.eval()

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.phase1_lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.phase1_epochs, eta_min=1e-5)

    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    total_epochs = args.phase1_epochs + args.phase2_epochs
    best_val_f1 = -1.0
    best_epoch = 0
    best_val_metrics = None
    best_val_logits = None
    best_val_targets = None
    patience_counter = 0
    training_log = []
    phase_name = "Phase 1 (Frozen Backbone)"
    ckpt_path = EXP_DIR / "best_checkpoint.pt"

    for epoch in range(1, total_epochs + 1):
        if epoch == args.phase1_epochs + 1:
            phase_name = "Phase 2 (Selective Fine-tuning)"
            for block in model.visual_branch.features[-3:]:
                for p in block.parameters():
                    p.requires_grad = True
            bb_params = [p for p in model.visual_branch.features.parameters() if p.requires_grad]
            hd_params = [p for n, p in model.named_parameters() if not n.startswith("visual_branch.features") and p.requires_grad]
            optimizer = torch.optim.AdamW([
                {"params": bb_params, "lr": args.phase2_backbone_lr},
                {"params": hd_params, "lr": args.phase2_heads_lr},
            ], weight_decay=args.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.phase2_epochs, eta_min=1e-6)

        model.train()
        model.visual_branch.features.eval()
        if epoch > args.phase1_epochs:
            for block in model.visual_branch.features[-3:]:
                block.train()

        running_loss = 0.0
        steps = 0
        t0 = time.time()
        for batch in train_loader:
            b_v = batch["visual"].to(device)
            b_n = batch["numerical"].to(device)
            b_m = batch["mask"].to(device)
            b_y = batch["label"].to(device)

            optimizer.zero_grad()
            if scaler is not None:
                with torch.amp.autocast("cuda"):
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
            steps += len(b_y)

        scheduler.step()
        train_loss = running_loss / steps
        dur = time.time() - t0

        val_metrics, val_logits, val_targets = evaluate_model(model, val_loader, criterion, device)
        val_f1 = val_metrics["macro_f1"]
        print(f"[Epoch {epoch:02d}/{total_epochs:02d}] {phase_name} ({dur:.1f}s) | Train Loss={train_loss:.4f} | Val Loss={val_metrics['loss']:.4f} | Val Acc={val_metrics['accuracy']*100:.2f}% | Val Macro-F1={val_f1:.4f} | FAR={val_metrics['neutral_false_alarm_rate']*100:.2f}%", flush=True)

        training_log.append({
            "epoch": epoch,
            "phase": phase_name,
            "duration_sec": round(dur, 1),
            "train_loss": train_loss,
            "val_metrics": val_metrics,
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_val_metrics = val_metrics
            best_val_logits = val_logits
            best_val_targets = val_targets
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "phase": phase_name,
                "model_state_dict": model.state_dict(),
                "macro_f1": best_val_f1,
                "val_metrics": best_val_metrics,
                "target_k": args.target_k,
                "config": "fps12p5_t4_step2",
            }, ckpt_path)
            print(f"  >>> Saved new best checkpoint (Epoch {epoch}, Val Macro-F1={best_val_f1:.4f})", flush=True)
        else:
            patience_counter += 1
            print(f"  --- No improvement ({patience_counter}/{args.patience})", flush=True)
            if patience_counter >= args.patience:
                print(f"[Early Stopping] Triggered at Epoch {epoch}", flush=True)
                break

    # Load best checkpoint and evaluate on frozen Test set (tau = 0.0)
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_metrics, test_logits, test_targets = evaluate_model(model, test_loader, criterion, device)

    print("\n" + "=" * 80)
    print(f"FINAL EVALUATION (Best Epoch {best_epoch}, tau=0.0)")
    print(f"VAL : Acc={best_val_metrics['accuracy']*100:.2f}% | Macro-F1={best_val_metrics['macro_f1']:.4f} | Weighted-F1={best_val_metrics['weighted_f1']:.4f} | FAR={best_val_metrics['neutral_false_alarm_rate']*100:.2f}% | BinRec={best_val_metrics['binary_non_neutral_recall']*100:.2f}% | BinPrec={best_val_metrics['binary_non_neutral_precision']*100:.2f}%")
    print(f"TEST: Acc={test_metrics['accuracy']*100:.2f}% | Macro-F1={test_metrics['macro_f1']:.4f} | Weighted-F1={test_metrics['weighted_f1']:.4f} | FAR={test_metrics['neutral_false_alarm_rate']*100:.2f}% | BinRec={test_metrics['binary_non_neutral_recall']*100:.2f}% | BinPrec={test_metrics['binary_non_neutral_precision']*100:.2f}%")
    print("=" * 80)

    with open(EXP_DIR / "training_log.json", "w", encoding="utf-8") as f:
        json.dump(training_log, f, indent=2)
    with open(EXP_DIR / "val_metrics.json", "w", encoding="utf-8") as f:
        json.dump(best_val_metrics, f, indent=2)
    with open(EXP_DIR / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)
    np.save(EXP_DIR / "val_logits.npy", best_val_logits)
    np.save(EXP_DIR / "val_targets.npy", best_val_targets)
    np.save(EXP_DIR / "test_logits.npy", test_logits)
    np.save(EXP_DIR / "test_targets.npy", test_targets)

    comparison = {
        "best_epoch": best_epoch,
        "total_parameters": total_params,
        "step1_val": best_val_metrics,
        "step1_test": test_metrics,
        "candidate_b_reference": CANDIDATE_B_REF,
    }
    with open(EXP_DIR / "comparison_vs_candidate_b.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)


if __name__ == "__main__":
    main()
