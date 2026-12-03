#!/usr/bin/env python3
"""
package_expanded_evidence.py
============================
Packages all verified research evidence, manifests, metrics, comparison tables,
and demonstration artifacts into docs/Crowd_Behaviour_Research_Evidence_Package_Expanded_12p5FPS.zip
while keeping the historical evidence zip intact.
"""

import json
from pathlib import Path
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_DIR = PROJECT_ROOT / "experiments" / "final_expanded_training"
DOCS_DIR = PROJECT_ROOT / "docs"
ZIP_PATH = DOCS_DIR / "Crowd_Behaviour_Research_Evidence_Package_Expanded_12p5FPS.zip"

def main():
    print("=" * 80)
    print("PACKAGING EXPANDED 12.5 FPS RESEARCH EVIDENCE PACKAGE")
    print("=" * 80)

    files_to_pack = {
        # Annotation Audit
        "annotation_audit/annotation_delta_report.json": EXP_DIR / "annotation_delta_report.json",
        "annotation_audit/new_annotation_counts.csv": EXP_DIR / "new_annotation_counts.csv",
        "annotation_audit/feature_schema.json": EXP_DIR / "feature_schema.json",
        "annotation_audit/training_distribution.json": EXP_DIR / "training_distribution.json",

        # Parity & Baseline
        "parity_and_baselines/preprocessing_parity_report.md": EXP_DIR / "preprocessing_parity_report.md",
        "parity_and_baselines/epoch_zero_reference_metrics.json": EXP_DIR / "epoch_zero_reference_metrics.json",

        # Training Evidence
        "training_evidence/sampler_exposure_statistics.json": EXP_DIR / "sampler_exposure_statistics.json",
        "training_evidence/candidate_b_log.json": EXP_DIR / "candidate_b_log.json",
        "training_evidence/candidate_b_val_metrics.json": EXP_DIR / "candidate_b_val_metrics.json",
        "training_evidence/candidate_b_confusion_matrix.json": EXP_DIR / "candidate_b_confusion_matrix.json",
        "training_evidence/model_selection_comparison.csv": EXP_DIR / "model_selection_comparison.csv",
        "training_evidence/selected_calibration.json": EXP_DIR / "selected_calibration.json",
        "training_evidence/selected_operating_point.json": EXP_DIR / "selected_operating_point.json",

        # Evaluation Evidence
        "evaluation_evidence/validation_calibrated_metrics.json": EXP_DIR / "validation_calibrated_metrics.json",
        "evaluation_evidence/validation_calibrated_confusion_matrix.json": EXP_DIR / "validation_calibrated_confusion_matrix.json",
        "evaluation_evidence/test_metrics.json": EXP_DIR / "test_metrics.json",
        "evaluation_evidence/test_confusion_matrix.json": EXP_DIR / "test_confusion_matrix.json",

        # Reports
        "reports/FINAL_EXPANDED_TRAINING_REPORT.md": EXP_DIR / "FINAL_EXPANDED_TRAINING_REPORT.md",
    }

    # Add demos if available
    demos_dir = EXP_DIR / "demos"
    if demos_dir.exists():
        for f in demos_dir.glob("*.*"):
            files_to_pack[f"demonstrations/{f.name}"] = f

    print(f"Creating zip package at {ZIP_PATH}...")
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, src_path in files_to_pack.items():
            if src_path.exists():
                zf.write(src_path, arcname=arcname)
                print(f"  + Added: {arcname} ({src_path.stat().st_size:,} bytes)")
            else:
                print(f"  ! Missing: {src_path} (skipped)")

    print(f"\nFinal Package Size: {ZIP_PATH.stat().st_size:,} bytes")
    print("Packaging Complete.")

if __name__ == "__main__":
    main()
