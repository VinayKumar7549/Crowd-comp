#!/usr/bin/env python3
"""
backup_post_annotation.py
Creates a timestamped backup of all current authoritative behaviour_annotations.csv files,
manifests, and review progress metadata after the user's manual annotation campaign.
Computes SHA-256 hashes and compares against the pre-annotation backup.
"""

import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_ROOT = PROJECT_ROOT / "outputs" / "Frame"
FINAL_DATASET_ROOT = PROJECT_ROOT / "final_dataset"
PRE_BACKUP_DIR = PROJECT_ROOT / "backups" / "annotations_backup_20261125_085541"
PRE_MANIFEST_FILE = PRE_BACKUP_DIR / "sha256_manifest.json"

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
BACKUP_DIR = PROJECT_ROOT / "backups" / f"annotations_backup_post_annotation_{timestamp}"
BACKUP_DIR.mkdir(parents=True, exist_ok=True)

def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

# Load pre-annotation hashes if available
pre_hashes = {}
if PRE_MANIFEST_FILE.exists():
    with open(PRE_MANIFEST_FILE, "r", encoding="utf-8") as f:
        pre_hashes = json.load(f)

current_hashes = {}
copied_files = []
changed_files = []

# 1. Backup per-video behaviour_annotations.csv
for v_dir in sorted(OUTPUTS_ROOT.iterdir()):
    if v_dir.is_dir():
        ba_file = v_dir / "behaviour_annotations.csv"
        if ba_file.exists():
            rel_path = ba_file.relative_to(PROJECT_ROOT).as_posix()
            dest_file = BACKUP_DIR / rel_path
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ba_file, dest_file)
            
            sha = compute_sha256(ba_file)
            current_hashes[rel_path] = sha
            copied_files.append(rel_path)
            
            if rel_path in pre_hashes:
                if pre_hashes[rel_path] != sha:
                    changed_files.append(rel_path)
            else:
                changed_files.append(rel_path)

# 2. Backup key manifests and metadata
manifest_files = [
    FINAL_DATASET_ROOT / "annotation_segments.csv",
    FINAL_DATASET_ROOT / "supervised_clips_manifest.csv",
    FINAL_DATASET_ROOT / "metadata" / "review_progress.json",
    PROJECT_ROOT / "split_manifest.json",
    FINAL_DATASET_ROOT / "split_manifest.json",
    PROJECT_ROOT / "experiments" / "fast_temporal_fusion" / "annotation_eligibility_audit.json",
]

for mf in manifest_files:
    if mf.exists():
        rel_path = mf.relative_to(PROJECT_ROOT).as_posix()
        dest_file = BACKUP_DIR / rel_path
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mf, dest_file)
        
        sha = compute_sha256(mf)
        current_hashes[rel_path] = sha
        copied_files.append(rel_path)
        
        if rel_path in pre_hashes:
            if pre_hashes[rel_path] != sha:
                changed_files.append(rel_path)

# Write manifest
manifest_path = BACKUP_DIR / "sha256_manifest.json"
with open(manifest_path, "w", encoding="utf-8") as f:
    json.dump(current_hashes, f, indent=2)

print(f"Backup created at: {BACKUP_DIR}")
print(f"Total files backed up: {len(copied_files)}")
print(f"Files changed compared to pre-annotation backup ({len(changed_files)}):")
for cf in changed_files:
    print(f"  * {cf}")
