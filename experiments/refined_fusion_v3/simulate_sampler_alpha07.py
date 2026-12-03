import csv
import json
import sys
from pathlib import Path
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from balanced_sampler import CLASS_NAMES, create_class_aware_sampler

exp_dir = Path("experiments/refined_fusion_v3")
exp_dir.mkdir(parents=True, exist_ok=True)

# 1. Verify selected_train_samples.csv against supervised_clips_manifest.csv and split_manifest.json
with open("final_dataset/split_manifest.json", "r", encoding="utf-8") as f:
    split_meta = json.load(f)
train_videos = set(split_meta["video_level_splits"]["train_videos"])
val_videos = set(split_meta["video_level_splits"]["val_videos"])
test_videos = set(split_meta["video_level_splits"]["test_videos"])

assert "V30" not in train_videos and "V30" not in val_videos and "V30" not in test_videos
assert len(train_videos) == 20 and len(val_videos) == 5 and len(test_videos) == 5
assert len(train_videos & val_videos) == 0 and len(train_videos & test_videos) == 0 and len(val_videos & test_videos) == 0

manifest_by_id = {}
val_clips = []
with open("final_dataset/supervised_clips_manifest.csv", "r", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["config_name"] == "fps5_t4_step5" and int(r["is_supervised_valid"]) == 1:
            manifest_by_id[r["clip_id"]] = r
            if r["video_id"] in val_videos and r["label_provenance"] == "manual_verified":
                val_clips.append(r)

selected_csv = Path("experiments/balanced_fusion_v2/selected_train_samples.csv")
with open(selected_csv, "r", encoding="utf-8") as f:
    train_clips = list(csv.DictReader(f))

mismatches = sum(1 for r in train_clips if manifest_by_id.get(r["clip_id"]) != r or r["video_id"] not in train_videos)
assert mismatches == 0, f"Found {mismatches} mismatches between selected_train_samples.csv and manifest!"

print(f"Verified selected_train_samples.csv: {len(train_clips)} clips, 0 mismatches, all in 20 train_videos.")
print(f"Verified val_clips: {len(val_clips)} manually verified clips across 5 val_videos.")

# 2. Initialize sampler with alpha = 0.70 and seed = 42
alpha = 0.70
seed = 42
num_epochs = 8

sampler, sampler_stats = create_class_aware_sampler(
    train_clips,
    alpha=alpha,
    seed=seed,
    num_samples=len(train_clips),
)

# 3. Simulate 8 epochs exactly using sampler iterator
labels = [int(r["class_id"]) for r in train_clips]
clip_ids = [r["clip_id"] for r in train_clips]
pool_size = len(train_clips)

epoch_summaries = []
cumulative_visited = set()
clip_visit_counts = Counter()
class_visit_counts = Counter()

for ep in range(1, num_epochs + 1):
    indices = list(sampler)
    ep_classes = Counter(labels[i] for i in indices)
    ep_unique = len(set(indices))
    cumulative_visited.update(indices)
    clip_visit_counts.update(indices)
    class_visit_counts.update(labels[i] for i in indices)

    epoch_summaries.append({
        "epoch": ep,
        "sampled_class_counts": {CLASS_NAMES[c]: ep_classes.get(c, 0) for c in range(5)},
        "sampled_class_pct": {CLASS_NAMES[c]: round(ep_classes.get(c, 0) / pool_size * 100, 2) for c in range(5)},
        "unique_clips_visited": ep_unique,
        "unique_coverage_pct": round(ep_unique / pool_size * 100, 2),
        "cumulative_unique_clips": len(cumulative_visited),
        "cumulative_coverage_pct": round(len(cumulative_visited) / pool_size * 100, 2),
    })

per_class_stats = {}
for c in range(5):
    c_indices = [i for i, y in enumerate(labels) if y == c]
    c_visits = [clip_visit_counts[i] for i in c_indices]
    c_visited_8ep = sum(1 for v in c_visits if v > 0)
    per_class_stats[CLASS_NAMES[c]] = {
        "pool_count": len(c_indices),
        "expected_draws_per_epoch": round(sampler_stats["expected_samples_per_epoch"][CLASS_NAMES[c]], 2),
        "expected_pct_per_epoch": round(sampler_stats["expected_class_probabilities"][CLASS_NAMES[c]] * 100, 2),
        "mean_sampled_per_epoch": round(class_visit_counts[c] / num_epochs, 2),
        "expected_reps_per_epoch": round(sampler_stats["expected_samples_per_epoch"][CLASS_NAMES[c]] / len(c_indices), 2),
        "actual_mean_reps_over_8ep": round(float(np.mean(c_visits)), 2),
        "actual_min_reps_over_8ep": int(min(c_visits)),
        "actual_max_reps_over_8ep": int(max(c_visits)),
        "visited_after_8ep": c_visited_8ep,
        "coverage_after_8ep_pct": round(c_visited_8ep / len(c_indices) * 100, 2),
    }

sim_report = {
    "alpha": alpha,
    "seed": seed,
    "num_epochs_simulated": num_epochs,
    "pool_size": pool_size,
    "sampler_stats": sampler_stats,
    "per_class_8epoch_summary": per_class_stats,
    "epoch_1_actual_counts": epoch_summaries[0],
    "all_epochs": epoch_summaries,
}

with open(exp_dir / "sampler_simulation_alpha07.json", "w", encoding="utf-8") as f:
    json.dump(sim_report, f, indent=2)

print("\n=== SAMPLER SIMULATION (alpha=0.70, 8 epochs) ===")
for cname, st in per_class_stats.items():
    print(f"  {cname:<10} | Pool={st['pool_count']:>4} | Exp/ep={st['expected_draws_per_epoch']:>7.1f} ({st['expected_pct_per_epoch']:>5.2f}%) | "
          f"ActMean/ep={st['mean_sampled_per_epoch']:>7.1f} | MeanReps(8ep)={st['actual_mean_reps_over_8ep']:>5.2f} "
          f"[min={st['actual_min_reps_over_8ep']}, max={st['actual_max_reps_over_8ep']}] | Cov(8ep)={st['visited_after_8ep']}/{st['pool_count']} ({st['coverage_after_8ep_pct']}%)")
print(f"Overall cumulative unique clip coverage after 8 epochs: {len(cumulative_visited)}/{pool_size} ({len(cumulative_visited)/pool_size*100:.2f}%)")
