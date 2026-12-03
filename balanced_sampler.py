"""
balanced_sampler.py
===================
Utilities for constructing a source-aware balanced training pool and
configurable class-aware WeightedRandomSampler for Multimodal DNN training.
"""

import json
import csv
from pathlib import Path
from collections import Counter, defaultdict
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler


CLASS_NAMES = {
    0: "Neutral",
    1: "Panic",
    2: "Fight",
    3: "Congestion",
    4: "Abnormal",
}


def build_balanced_training_pool(
    train_clips: List[Dict[str, Any]],
    target_neutral: int = 2700,
    seed: int = 42,
    output_csv_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Constructs a balanced training pool retaining 100% of minority clips (Panic, Fight,
    Congestion, Abnormal) and selecting target_neutral Neutral clips using a source-aware,
    entity-diverse policy across training videos.
    """
    minority_clips = [r for r in train_clips if int(r["class_id"]) != 0]
    neutral_clips = [r for r in train_clips if int(r["class_id"]) == 0]

    # Group neutral clips by video -> entity_id -> list of clips
    neutral_by_vid_eid = defaultdict(lambda: defaultdict(list))
    for r in neutral_clips:
        neutral_by_vid_eid[r["video_id"]][r["entity_id"]].append(r)

    total_neutral_entities = sum(len(eids) for eids in neutral_by_vid_eid.values())
    vids_sorted = sorted(neutral_by_vid_eid.keys())

    rng = np.random.RandomState(seed)

    # Determine quota per video proportional to its number of entities
    video_quotas = {}
    for vid in vids_sorted:
        n_ent = len(neutral_by_vid_eid[vid])
        q = int(round(target_neutral * (n_ent / total_neutral_entities)))
        video_quotas[vid] = q

    # Adjust rounding difference to hit exactly target_neutral
    diff = target_neutral - sum(video_quotas.values())
    if diff != 0:
        largest_vid = max(video_quotas.keys(), key=lambda v: video_quotas[v])
        video_quotas[largest_vid] += diff

    assert sum(video_quotas.values()) == target_neutral, "Sum of video quotas must equal target_neutral"

    # Select exactly 1 clip per chosen entity, taking the median clip in time
    selected_neutral = []
    selected_entities = set()
    for vid in vids_sorted:
        q = video_quotas[vid]
        eids = sorted(neutral_by_vid_eid[vid].keys())
        chosen_eids_idx = rng.choice(len(eids), q, replace=False)
        for idx in sorted(chosen_eids_idx):
            eid = eids[idx]
            e_clips = neutral_by_vid_eid[vid][eid]
            # Sort by first sampled frame to select temporal midpoint
            e_clips.sort(key=lambda x: json.loads(x["sampled_frames"])[0])
            mid_idx = len(e_clips) // 2
            chosen_clip = e_clips[mid_idx]
            selected_neutral.append(chosen_clip)
            selected_entities.add(eid)

    assert len(selected_neutral) == target_neutral

    balanced_pool = minority_clips + selected_neutral

    # Compute comprehensive audit statistics
    before_counts = Counter(int(r["class_id"]) for r in train_clips)
    after_counts = Counter(int(r["class_id"]) for r in balanced_pool)

    stats = {
        "target_neutral": target_neutral,
        "seed": seed,
        "total_available_train_clips": len(train_clips),
        "total_selected_train_pool": len(balanced_pool),
        "minority_available": len(minority_clips),
        "minority_retained": len(minority_clips),
        "neutral_available": len(neutral_clips),
        "neutral_retained": len(selected_neutral),
        "unique_neutral_entities_selected": len(selected_entities),
        "before_distribution": {CLASS_NAMES[c]: before_counts[c] for c in range(5)},
        "after_distribution": {CLASS_NAMES[c]: after_counts[c] for c in range(5)},
        "provenance_breakdown": {
            "all_pool": dict(Counter(r["label_provenance"] for r in balanced_pool)),
            "neutral_selected": dict(Counter(r["label_provenance"] for r in selected_neutral)),
            "minority": dict(Counter(r["label_provenance"] for r in minority_clips)),
        },
        "video_distribution": dict(Counter(r["video_id"] for r in balanced_pool)),
        "neutral_video_quotas": video_quotas,
    }

    if output_csv_path:
        out_p = Path(output_csv_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if balanced_pool:
            fieldnames = list(balanced_pool[0].keys())
            with open(out_p, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(balanced_pool)

    return balanced_pool, stats


def create_class_aware_sampler(
    clips: List[Dict[str, Any]],
    alpha: float = 1.0,
    seed: int = 42,
    num_samples: Optional[int] = None,
) -> Tuple[WeightedRandomSampler, Dict[str, Any]]:
    """
    Creates a PyTorch WeightedRandomSampler over the balanced training pool.
    sample_weight_i = 1.0 / (count_of_class_i ** alpha)
    alpha=1.0: Full inverse frequency (equal class exposure: 20% each).
    alpha=0.7: Smooth inverse frequency (gentle oversampling for rare classes).
    """
    labels = [int(r["class_id"]) for r in clips]
    class_counts = Counter(labels)
    total_clips = len(clips)
    draw_count = num_samples or total_clips

    class_weights = {}
    for c in range(5):
        cnt = class_counts.get(c, 1)
        class_weights[c] = 1.0 / (cnt ** alpha)

    sample_weights = [class_weights[y] for y in labels]

    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=draw_count,
        replacement=True,
        generator=generator,
    )

    # Theoretical expected class exposure
    total_weight_per_class = {c: class_counts.get(c, 0) * class_weights[c] for c in range(5)}
    sum_total_weight = sum(total_weight_per_class.values())
    expected_prob = {c: total_weight_per_class[c] / sum_total_weight for c in range(5)}
    expected_samples = {c: expected_prob[c] * draw_count for c in range(5)}

    stats = {
        "alpha": alpha,
        "seed": seed,
        "pool_size": total_clips,
        "num_samples_drawn_per_epoch": draw_count,
        "class_counts_in_pool": {CLASS_NAMES[c]: class_counts.get(c, 0) for c in range(5)},
        "computed_class_weights": {CLASS_NAMES[c]: class_weights[c] for c in range(5)},
        "expected_class_probabilities": {CLASS_NAMES[c]: expected_prob[c] for c in range(5)},
        "expected_samples_per_epoch": {CLASS_NAMES[c]: expected_samples[c] for c in range(5)},
    }

    return sampler, stats


class MulticlassFocalLoss(nn.Module):
    """
    Numerically stable Multiclass Focal Loss with gamma focusing parameter:
    FL(p_t) = - (1 - p_t)^gamma * log(p_t)
    """
    def __init__(self, gamma: float = 2.0, weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # log_softmax is numerically stable
        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)

        # Gather target probabilities
        target_log_probs = log_probs.gather(dim=1, index=targets.unsqueeze(1)).squeeze(1)
        target_probs = probs.gather(dim=1, index=targets.unsqueeze(1)).squeeze(1)

        focal_weight = (1.0 - target_probs) ** self.gamma
        loss = -focal_weight * target_log_probs

        if self.weight is not None:
            class_weights = self.weight.to(logits.device)
            target_weights = class_weights.gather(dim=0, index=targets)
            loss = loss * target_weights

        return loss.mean()
