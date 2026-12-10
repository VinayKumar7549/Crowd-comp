#!/usr/bin/env python3
"""
Stage 7 — Phase 6 Standalone Numerical-Only Verification & Feature Separability Audit
=====================================================================================
Trains an INDEPENDENT Numerical-Only network (exact NumericalEncoder + MLP head, NO visual
input during training!) on the Phase 6B K=4000 entity-balanced dataset (6 epochs, Focal Loss),
plus evaluates class-wise AUC / LogisticRegression probe on all 21 V1 numerical features.
Runs 100% on CPU using cached features.csv so GPU Phase 3 training is undisturbed.
"""

from collections import defaultdict
import csv
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from experiments.step1_balanced_resample.run_step1_experiment import compute_full_metrics
from experiments.step5_best_model.model_step5 import CrowdMultimodalStep5
from experiments.step5_best_model.run_step5_experiment import FocalLossWithLabelSmoothing
from experiments.step6b_entity_sampling.run_step6b_experiment import build_entity_epoch_clips

OUT_DIR = PROJECT_ROOT / "experiments" / "step7_scale_and_context"
MANIFEST_PATH = PROJECT_ROOT / "experiments" / "final_expanded_training" / "supervised_clips_expanded.csv"
NORM_STATS_PATH = PROJECT_ROOT / "final_dataset" / "train_norm_stats.pt"
CLASS_NAMES = ["Neutral", "Panic", "Fight", "Congestion", "Abnormal"]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_needed_features(clips: list[dict], feature_keys: list[str]) -> dict[str, dict[int, np.ndarray]]:
    eids = sorted(set(c["entity_id"] for c in clips))
    cache = {}
    for eid in eids:
        fpath = PROJECT_ROOT / "entities" / eid / "features.csv"
        if not fpath.exists():
            continue
        fmap = {}
        with open(fpath, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                fr = int(float(r["frame"]))
                vals = []
                for k in feature_keys:
                    try:
                        v = float(r.get(k, 0.0) or 0.0)
                        if not np.isfinite(v):
                            v = 0.0
                    except ValueError:
                        v = 0.0
                    vals.append(v)
                fmap[fr] = np.array(vals, dtype=np.float32)
        cache[eid] = fmap
    return cache


def build_tensors(clips, feat_cache, norm_means, norm_stds, upsample_noise_std=0.0):
    N = len(clips)
    X = np.zeros((N, 4, len(norm_means)), dtype=np.float32)
    M = np.zeros((N, 4), dtype=np.float32)
    Y = np.zeros((N,), dtype=np.int64)
    for i, c in enumerate(clips):
        eid = c["entity_id"]
        frames = json.loads(c["sampled_frames"])
        mask = json.loads(c["observed_mask"])
        Y[i] = int(c["class_id"])
        is_copy = int(c.get("is_upsampled_copy", 0)) == 1
        fmap = feat_cache.get(eid, {})
        for t, (fn, mv) in enumerate(zip(frames, mask)):
            M[i, t] = mv
            if mv > 0.5 and fn in fmap:
                v = (fmap[fn] - norm_means) / norm_stds
                if upsample_noise_std > 0 and is_copy:
                    v = v + np.random.normal(0.0, upsample_noise_std, size=v.shape).astype(np.float32)
                X[i, t] = v
    return torch.from_numpy(X), torch.from_numpy(M), torch.from_numpy(Y)


class StandaloneNumericalNet(nn.Module):
    def __init__(self, num_features=21, num_classes=5):
        super().__init__()
        base = CrowdMultimodalStep5(num_classes=num_classes, num_numerical_features=num_features, pretrained_visual=False)
        self.encoder = base.numerical_branch
        self.classifier = nn.Sequential(
            nn.LayerNorm(128),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(128, num_classes),
        )

    def forward(self, num, mask):
        h = self.encoder(num, mask)
        return self.classifier(h)


def main():
    t_start = time.time()
    set_seed(42)
    ns = torch.load(NORM_STATS_PATH, map_location="cpu", weights_only=True)
    norm_means = ns["means"].numpy()
    norm_stds = ns["stds"].numpy()
    feature_keys = list(ns["feature_keys"])

    train_clips, val_clips = [], []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["is_supervised_valid"]) != 1:
                continue
            if r["partition"] == "train":
                train_clips.append(r)
            elif r["partition"] == "val" and int(r["is_historical_eval"]) == 1:
                val_clips.append(r)

    print("Caching numerical CSVs for train+val...")
    feat_cache = load_needed_features(train_clips + val_clips, feature_keys)
    print(f"Cached {len(feat_cache)} entities in {time.time() - t_start:.1f}s")

    X_val, M_val, Y_val = build_tensors(val_clips, feat_cache, norm_means, norm_stds, 0.0)
    val_loader = DataLoader(TensorDataset(X_val, M_val, Y_val), batch_size=128, shuffle=False)

    # 1. Linear LogisticRegression probe on temporal mean of 21-D features
    ep1_clips, _ = build_entity_epoch_clips(train_clips, target_k_per_class=4000, max_per_entity=12, seed=101)
    X_tr1, M_tr1, Y_tr1 = build_tensors(ep1_clips, feat_cache, norm_means, norm_stds, 0.0)
    def pool_mean(X, M):
        w = M.unsqueeze(-1)
        return (X * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)

    X_tr_pool = pool_mean(X_tr1, M_tr1).numpy()
    X_val_pool = pool_mean(X_val, M_val).numpy()
    clf = LogisticRegression(max_iter=500, C=1.0)
    clf.fit(X_tr_pool, Y_tr1.numpy())
    lr_logits = clf.decision_function(X_val_pool)
    lr_probs = clf.predict_proba(X_val_pool)
    lr_metrics = compute_full_metrics(lr_logits, Y_val.numpy())
    one_vs_rest_auc = {}
    for cid, cname in enumerate(CLASS_NAMES):
        y_bin = (Y_val.numpy() == cid).astype(int)
        one_vs_rest_auc[cname] = round(float(roc_auc_score(y_bin, lr_probs[:, cid])), 4)

    # 2. Standalone NumericalEncoder neural network trained on 6 entity-balanced epochs (CPU)
    model = StandaloneNumericalNet(num_features=len(feature_keys), num_classes=5)
    crit = FocalLossWithLabelSmoothing(gamma=1.5, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=6, eta_min=1e-5)

    best_f1 = -1.0
    best_ep = 0
    best_metrics = None
    best_logits = None
    for ep in range(1, 7):
        ep_clips, _ = build_entity_epoch_clips(train_clips, target_k_per_class=4000, max_per_entity=12, seed=100 + ep)
        X_tr, M_tr, Y_tr = build_tensors(ep_clips, feat_cache, norm_means, norm_stds, 0.015)
        tr_loader = DataLoader(TensorDataset(X_tr, M_tr, Y_tr), batch_size=64, shuffle=True)
        model.train()
        for bx, bm, by in tr_loader:
            opt.zero_grad()
            out = model(bx, bm)
            loss = crit(out, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        all_l = []
        with torch.no_grad():
            for bx, bm, by in val_loader:
                all_l.append(model(bx, bm).numpy())
        v_logits = np.concatenate(all_l, axis=0)
        m = compute_full_metrics(v_logits, Y_val.numpy())
        print(
            f"[StandaloneNum Ep {ep}/6] ValAcc={m['accuracy']*100:.2f}% | ValMF1={m['macro_f1']:.4f} | "
            f"FAR={m['neutral_false_alarm_rate']*100:.2f}% | PanicF1={m['per_class']['Panic']['f1']:.4f} | "
            f"FightF1={m['per_class']['Fight']['f1']:.4f} | CongF1={m['per_class']['Congestion']['f1']:.4f} | "
            f"AbnF1={m['per_class']['Abnormal']['f1']:.4f}"
        )
        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_ep = ep
            best_metrics = m
            best_logits = v_logits

    # Also test calibrated operating point (val_prior shift on standalone num)
    val_prior = np.bincount(Y_val.numpy(), minlength=5).astype(np.float64)
    val_prior /= np.sum(val_prior)
    best_cal_m = None
    best_cal_tau = 0.0
    for tau in [round(0.05 * i, 2) for i in range(0, 25)]:
        adj = best_logits + tau * np.log(val_prior + 1e-12)
        mc = compute_full_metrics(adj, Y_val.numpy())
        if mc["neutral_false_alarm_rate"] <= 0.08:
            if best_cal_m is None or mc["macro_f1"] > best_cal_m["macro_f1"]:
                best_cal_m = mc
                best_cal_tau = tau

    res = {
        "linear_probe_21d": {
            "val_metrics": lr_metrics,
            "one_vs_rest_roc_auc": one_vs_rest_auc,
        },
        "standalone_numerical_net": {
            "best_epoch": best_ep,
            "total_params": sum(p.numel() for p in model.parameters()),
            "raw_val_metrics": best_metrics,
            "calibrated_hp_tau": best_cal_tau,
            "calibrated_hp_val_metrics": best_cal_m,
        },
    }
    np.save(OUT_DIR / "phase6_standalone_num_val_logits.npy", best_logits)
    with open(OUT_DIR / "phase6_standalone_num_audit.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("\nLinear Probe OvR ROC-AUC:", one_vs_rest_auc)
    print(f"Saved {OUT_DIR / 'phase6_standalone_num_audit.json'} in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
