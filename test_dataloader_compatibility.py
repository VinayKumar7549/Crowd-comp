#!/usr/bin/env python3
"""
test_dataloader_compatibility.py

Verifies DNN DataLoader compatibility for the crowd multimodal dataset:
1. Masked sequence support under Config B:
   - 16 frames
   - Maximum 4 missing observations
   - Maximum 2 consecutive missing frames
   - Missing observation has validity_mask = 0.0 with zero-padded tensors
   - Evaluates V01-C034 masked sample from frames 365-380
2. Complete label support:
   - 5 single-label supervised classes: Neutral (0), Panic (1), Fight (2), Congestion (3), Obstacle (4)
   - Non-supervised classes: Mixed (-1), Unknown (-1), Conflicting (-1), Unlabelled (-1), Unannotated (-1)
   - Saved and verified in supervised_label_mapping.json
3. Verification deliverable on 3 specific sequences:
   - Sequence 1: Fully observed valid sequence (V01-C030, frames 325-340)
   - Sequence 2: Valid masked sequence (V01-C034, frames 365-380)
   - Sequence 3: Non-supervised sequence rejected from single-label training (V01-C059, frames 672-687)
4. PyTorch DataLoader batch collation check
"""

import json
from pathlib import Path
import sys
import torch
from torch.utils.data import DataLoader

from export_annotated_entities import EntityMultimodalDataset


def test_label_mapping_json():
    print("=" * 80)
    print("STEP 1: VERIFYING SUPERVISED LABEL MAPPING JSON")
    print("=" * 80)

    mapping_path = Path("supervised_label_mapping.json")
    assert mapping_path.exists(), "supervised_label_mapping.json does not exist!"

    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    expected_supervised = {
        "Neutral": 0,
        "Panic": 1,
        "Fight": 2,
        "Congestion": 3,
        "Obstacle": 4,
        "Abnormal": 4,
    }

    expected_non_supervised = {
        "Mixed": -1,
        "Unknown": -1,
        "Conflicting": -1,
        "Unlabelled": -1,
        "Unannotated": -1,
    }

    assert mapping["supervised_classes"] == expected_supervised, (
        f"Mismatch in supervised_classes: {mapping['supervised_classes']} != {expected_supervised}"
    )
    assert mapping["non_supervised_classes"] == expected_non_supervised, (
        f"Mismatch in non_supervised_classes: {mapping['non_supervised_classes']} != {expected_non_supervised}"
    )

    print(f"[OK] Label mapping configuration verified: {mapping_path.resolve()}")
    print(f"     Supervised classes ({len(expected_supervised)}): {list(expected_supervised.keys())}")
    print(f"     Non-supervised classes ({len(expected_non_supervised)}): {list(expected_non_supervised.keys())}")
    print(f"     Config B policy: {mapping['sequence_configuration_policy']}")
    return mapping


def test_three_sequences():
    print("\n" + "=" * 80)
    print("STEP 2: TESTING 3 TARGET SEQUENCES IN DATALOADER")
    print("=" * 80)

    results = {}

    # -------------------------------------------------------------------------
    # SEQUENCE 1: Fully Observed Valid Sequence (V01-C030, frames 325-340)
    # -------------------------------------------------------------------------
    print("\n>>> Testing Sequence 1: Fully Observed Valid Sequence (V01-C030)")
    ds_c030 = EntityMultimodalDataset(
        "entities/V01-C030",
        sequence_length=16,
        stride=16,
        exclude_non_supervised_windows=True,
        max_missing=4,
        max_consecutive_missing=2,
    )
    assert len(ds_c030) == 1, f"Expected 1 valid window for V01-C030, got {len(ds_c030)}"
    seq1 = ds_c030[0]
    meta1 = seq1["metadata"]

    assert meta1["start_frame"] == 325 and meta1["end_frame"] == 340
    assert meta1["supervised_training_valid"] is True
    assert meta1["archive_valid"] is True
    assert meta1["behaviour_label"] == "Neutral"
    assert seq1["label"].item() == 0
    assert seq1["mask"].sum().item() == 16.0
    assert seq1["visual"].shape == torch.Size([16, 3, 160, 160])
    assert seq1["numerical"].shape == torch.Size([16, 21])
    assert seq1["mask"].shape == torch.Size([16])

    results["sequence_1"] = {
        "entity_id": meta1["entity_id"],
        "start_frame": meta1["start_frame"],
        "end_frame": meta1["end_frame"],
        "behaviour_label": meta1["behaviour_label"],
        "label_id": seq1["label"].item(),
        "observed_frames": meta1["observed_count"],
        "missing_frames": meta1["missing_count"],
        "validity_mask": [int(v) for v in seq1["mask"].tolist()],
        "archive_valid": seq1["archive_valid"].item(),
        "supervised_training_valid": seq1["supervised_training_valid"].item(),
        "validity_reason": meta1["validity_reason"],
        "visual_tensor_shape": list(seq1["visual"].shape),
        "numerical_tensor_shape": list(seq1["numerical"].shape),
        "mask_tensor_shape": list(seq1["mask"].shape),
    }
    print("  [PASS] Sequence 1 passed all assertions:")
    print(f"         Entity: {meta1['entity_id']}, Frames: {meta1['start_frame']}..{meta1['end_frame']}")
    print(f"         Label: {meta1['behaviour_label']} (ID={seq1['label'].item()})")
    print(f"         Observed: {meta1['observed_count']}/16, Missing: {meta1['missing_count']}/16")
    print(f"         Validity Mask: {results['sequence_1']['validity_mask']}")
    print(f"         supervised_training_valid: {results['sequence_1']['supervised_training_valid']}")
    print(f"         archive_valid: {results['sequence_1']['archive_valid']}")

    # -------------------------------------------------------------------------
    # SEQUENCE 2: Valid Masked Sequence under Config B (V01-C034, frames 365-380)
    # -------------------------------------------------------------------------
    print("\n>>> Testing Sequence 2: Valid Masked Sequence under Config B (V01-C034, frames 365-380)")
    ds_c034_all = EntityMultimodalDataset(
        "entities/V01-C034",
        sequence_length=16,
        stride=1,
        exclude_non_supervised_windows=False,
        max_missing=4,
        max_consecutive_missing=2,
    )
    # Locate window 365..380
    c034_sample_idx = None
    for idx, s in enumerate(ds_c034_all):
        if s["metadata"]["start_frame"] == 365 and s["metadata"]["end_frame"] == 380:
            c034_sample_idx = idx
            break
    assert c034_sample_idx is not None, "Window 365..380 not found in V01-C034 sliding windows!"
    seq2 = ds_c034_all[c034_sample_idx]
    meta2 = seq2["metadata"]

    assert meta2["start_frame"] == 365 and meta2["end_frame"] == 380
    assert meta2["supervised_training_valid"] is True, f"Expected supervised_training_valid=True, got {meta2}"
    assert meta2["archive_valid"] is True
    assert meta2["behaviour_label"] == "Neutral"
    assert seq2["label"].item() == 0
    assert meta2["missing_count"] == 1
    assert meta2["observed_count"] == 15
    expected_mask = [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    actual_mask = [int(v) for v in seq2["mask"].tolist()]
    assert actual_mask == expected_mask, f"Mask mismatch: {actual_mask} != {expected_mask}"

    # Verify zero-padding on missing frame 0 (frame 365)
    assert torch.all(seq2["visual"][0] == 0.0), "Frame 0 visual patch not zero-padded!"
    assert torch.all(seq2["numerical"][0] == 0.0), "Frame 0 numerical features not zero-padded!"
    # Verify observed frames have non-zero features
    assert torch.any(seq2["visual"][1] > 0.0), "Observed frame 1 visual patch is all zeros!"
    assert torch.any(seq2["numerical"][1] != 0.0), "Observed frame 1 numerical features are all zeros!"

    results["sequence_2"] = {
        "entity_id": meta2["entity_id"],
        "start_frame": meta2["start_frame"],
        "end_frame": meta2["end_frame"],
        "behaviour_label": meta2["behaviour_label"],
        "label_id": seq2["label"].item(),
        "observed_frames": meta2["observed_count"],
        "missing_frames": meta2["missing_count"],
        "validity_mask": actual_mask,
        "archive_valid": seq2["archive_valid"].item(),
        "supervised_training_valid": seq2["supervised_training_valid"].item(),
        "validity_reason": meta2["validity_reason"],
        "visual_tensor_shape": list(seq2["visual"].shape),
        "numerical_tensor_shape": list(seq2["numerical"].shape),
        "mask_tensor_shape": list(seq2["mask"].shape),
        "zero_padding_verified": True,
    }
    print("  [PASS] Sequence 2 passed all assertions:")
    print(f"         Entity: {meta2['entity_id']}, Frames: {meta2['start_frame']}..{meta2['end_frame']}")
    print(f"         Label: {meta2['behaviour_label']} (ID={seq2['label'].item()})")
    print(f"         Observed: {meta2['observed_count']}/16, Missing: {meta2['missing_count']}/16 (frame 365 missing)")
    print(f"         Validity Mask: {actual_mask}")
    print(f"         supervised_training_valid: {results['sequence_2']['supervised_training_valid']}")
    print(f"         archive_valid: {results['sequence_2']['archive_valid']}")
    print(f"         Zero-padding on missing frame 365: VERIFIED")

    # -------------------------------------------------------------------------
    # SEQUENCE 3: Non-Supervised Mixed Sequence (V01-C059, frames 672-687)
    # -------------------------------------------------------------------------
    print("\n>>> Testing Sequence 3: Non-Supervised Mixed Sequence (V01-C059, frames 672-687)")
    ds_c059_archival = EntityMultimodalDataset(
        "entities/V01-C059",
        sequence_length=16,
        stride=16,
        exclude_non_supervised_windows=False,
        max_missing=4,
        max_consecutive_missing=2,
    )
    assert len(ds_c059_archival) >= 1, f"Expected at least 1 archival window for V01-C059, got {len(ds_c059_archival)}"
    seq3 = ds_c059_archival[0]
    meta3 = seq3["metadata"]

    assert meta3["start_frame"] == 672 and meta3["end_frame"] == 687
    assert meta3["behaviour_label"] == "Mixed"
    assert seq3["label"].item() == -1, f"Expected label=-1 for Mixed, got {seq3['label'].item()}"
    assert meta3["archive_valid"] is True
    assert meta3["supervised_training_valid"] is False
    assert seq3["supervised_training_valid"].item() == 0
    assert "non_supervised_label" in meta3["validity_reason"]

    # Verify that supervised DataLoader correctly excludes this sample
    ds_c059_supervised = EntityMultimodalDataset(
        "entities/V01-C059",
        sequence_length=16,
        stride=16,
        exclude_non_supervised_windows=True,
    )
    assert len(ds_c059_supervised) == 0, (
        f"Expected 0 supervised windows for Mixed entity V01-C059, got {len(ds_c059_supervised)}"
    )

    results["sequence_3"] = {
        "entity_id": meta3["entity_id"],
        "start_frame": meta3["start_frame"],
        "end_frame": meta3["end_frame"],
        "behaviour_label": meta3["behaviour_label"],
        "label_id": seq3["label"].item(),
        "observed_frames": meta3["observed_count"],
        "missing_frames": meta3["missing_count"],
        "validity_mask": [int(v) for v in seq3["mask"].tolist()],
        "archive_valid": seq3["archive_valid"].item(),
        "supervised_training_valid": seq3["supervised_training_valid"].item(),
        "validity_reason": meta3["validity_reason"],
        "visual_tensor_shape": list(seq3["visual"].shape),
        "numerical_tensor_shape": list(seq3["numerical"].shape),
        "mask_tensor_shape": list(seq3["mask"].shape),
        "excluded_from_supervised_training": True,
    }
    print("  [PASS] Sequence 3 passed all assertions:")
    print(f"         Entity: {meta3['entity_id']}, Frames: {meta3['start_frame']}..{meta3['end_frame']}")
    print(f"         Label: {meta3['behaviour_label']} (ID={seq3['label'].item()})")
    print(f"         Observed: {meta3['observed_count']}/16, Missing: {meta3['missing_count']}/16")
    print(f"         archive_valid: {results['sequence_3']['archive_valid']}")
    print(f"         supervised_training_valid: {results['sequence_3']['supervised_training_valid']}")
    print(f"         Rejection Reason: {meta3['validity_reason']}")
    print(f"         Excluded from supervised training DataLoader: VERIFIED (len=0)")

    return results, [seq1, seq2]


def test_batch_dataloader(valid_samples):
    print("\n" + "=" * 80)
    print("STEP 3: TESTING PYTORCH DATALOADER BATCH COLLATION")
    print("=" * 80)

    class InMemoryDataset(torch.utils.data.Dataset):
        def __init__(self, samples):
            self.samples = samples
        def __len__(self):
            return len(self.samples)
        def __getitem__(self, idx):
            return self.samples[idx]

    loader = DataLoader(InMemoryDataset(valid_samples), batch_size=2, shuffle=False)
    batch = next(iter(loader))

    print(f"Batch visual tensor: shape = {batch['visual'].shape}, dtype = {batch['visual'].dtype}")
    print(f"Batch numerical tensor: shape = {batch['numerical'].shape}, dtype = {batch['numerical'].dtype}")
    print(f"Batch mask tensor: shape = {batch['mask'].shape}, dtype = {batch['mask'].dtype}")
    print(f"Batch label tensor: values = {batch['label'].tolist()}, shape = {batch['label'].shape}")
    print(f"Batch archive_valid: values = {batch['archive_valid'].tolist()}")
    print(f"Batch supervised_training_valid: values = {batch['supervised_training_valid'].tolist()}")

    assert batch["visual"].shape == torch.Size([2, 16, 3, 160, 160])
    assert batch["numerical"].shape == torch.Size([2, 16, 21])
    assert batch["mask"].shape == torch.Size([2, 16])
    assert batch["label"].shape == torch.Size([2])
    assert batch["archive_valid"].shape == torch.Size([2])
    assert batch["supervised_training_valid"].shape == torch.Size([2])
    assert batch["supervised_training_valid"].tolist() == [1, 1]

    print("[PASS] PyTorch DataLoader successfully batched supervised sequences with valid masking!")


def main():
    test_label_mapping_json()
    results, valid_samples = test_three_sequences()
    test_batch_dataloader(valid_samples)

    report_path = Path("dataloader_compatibility_audit_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 80)
    print(f"ALL COMPATIBILITY CHECKS PASSED. Summary saved to {report_path.resolve()}")
    print("=" * 80)


if __name__ == "__main__":
    main()
