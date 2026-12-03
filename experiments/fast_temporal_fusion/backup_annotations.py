import os
import shutil
import hashlib
import json
import time
from pathlib import Path

PROJECT_ROOT = Path(".").resolve()
timestamp = time.strftime("%Y%m%d_%H%M%S")
backup_dir = PROJECT_ROOT / "backups" / f"annotations_backup_{timestamp}"
backup_dir.mkdir(parents=True, exist_ok=True)
per_vid_dir = backup_dir / "per_video_annotations"
per_vid_dir.mkdir(parents=True, exist_ok=True)

# 1. Find all behaviour_annotations.csv
ann_files = []
for p in PROJECT_ROOT.glob("**/behaviour_annotations.csv"):
    if "backups" in p.parts:
        continue
    ann_files.append(p)

file_hashes = {}

for p in ann_files:
    rel_p = str(p.relative_to(PROJECT_ROOT))
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    file_hashes[rel_p] = h
    dest_name = f"{p.parent.name}__behaviour_annotations.csv"
    shutil.copy2(p, per_vid_dir / dest_name)

# 2. Backup core dataset files
core_files = [
    "final_dataset/annotation_segments.csv",
    "final_dataset/supervised_clips_manifest.csv",
    "final_dataset/split_manifest.json",
    "annotate_behaviour.py",
]

for cf in core_files:
    p = PROJECT_ROOT / cf
    if p.exists():
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        file_hashes[cf] = h
        shutil.copy2(p, backup_dir / p.name)

# Save hashes to backup_dir and to experiments/fast_temporal_fusion
with open(backup_dir / "sha256_manifest.json", "w", encoding="utf-8") as f:
    json.dump(file_hashes, f, indent=2)

exp_hashes_path = PROJECT_ROOT / "experiments" / "fast_temporal_fusion" / f"annotation_hashes_pre_audit_{timestamp}.json"
with open(exp_hashes_path, "w", encoding="utf-8") as f:
    json.dump(file_hashes, f, indent=2)

print(f"Backup created at: {backup_dir}")
print(f"Backed up {len(ann_files)} per-video annotation files and {len(core_files)} core files.")
print(f"Recorded SHA256 hashes for {len(file_hashes)} files.")
for k, v in list(file_hashes.items())[:5]:
    print(f"  {k}: {v[:16]}...")
