#!/usr/bin/env python3
"""
consolidate_demo_metrics.py
===========================
Consolidates demonstration metrics for V03, V13, V02, and V26,
comparing pure 5 FPS baseline vs. Dual-Rate Temporal Cascade.
"""

import json
from pathlib import Path

PROJECT_ROOT = Path(".").resolve()

comparisons = [
    {
        "video": "V03 (Test - Avenue Seq 03)",
        "frames": 60,
        "theme": "Benign walking & entrance pedestrians",
        "baseline_5fps": {
            "canonical_entities": 32,
            "classified_entities": 11,
            "insufficient_evidence": 21,
            "valid_windows": 152,
            "neutral_fa_count": 0,
            "coverage_pct": 34.38,
        },
        "dual_rate_cascade": {
            "canonical_entities": 32,
            "classified_entities": 20,
            "insufficient_evidence": 12,
            "valid_windows": 361,
            "neutral_fa_count": 0,
            "coverage_pct": 62.50,
        },
        "delta": {
            "additional_entities": 9,
            "coverage_gain_pct": 28.12,
            "window_density_gain": 209,
        }
    },
    {
        "video": "V13 (Val - Avenue Seq 13)",
        "frames": 351,
        "theme": "Neutral walking + physical altercation",
        "baseline_5fps": {
            "canonical_entities": 118,
            "classified_entities": 55,
            "insufficient_evidence": 63,
            "valid_windows": 1412,
            "neutral_fa_count": 2,
            "coverage_pct": 46.61,
        },
        "dual_rate_cascade": {
            "canonical_entities": 118,
            "classified_entities": 72,
            "insufficient_evidence": 46,
            "valid_windows": 1972,
            "neutral_fa_count": 2,
            "coverage_pct": 61.02,
        },
        "delta": {
            "additional_entities": 17,
            "coverage_gain_pct": 14.41,
            "window_density_gain": 560,
        }
    },
    {
        "video": "V02 (Val - Avenue Seq 02)",
        "frames": 421,
        "theme": "Neutral flow + anomalous intrusion",
        "baseline_5fps": {
            "canonical_entities": 155,
            "classified_entities": 67,
            "insufficient_evidence": 88,
            "valid_windows": 1228,
            "neutral_fa_count": 0,
            "coverage_pct": 43.23,
        },
        "dual_rate_cascade": {
            "canonical_entities": 155,
            "classified_entities": 99,
            "insufficient_evidence": 56,
            "valid_windows": 2382,
            "neutral_fa_count": 0,
            "coverage_pct": 63.87,
        },
        "delta": {
            "additional_entities": 32,
            "coverage_gain_pct": 20.64,
            "window_density_gain": 1154,
        }
    },
    {
        "video": "V26 (Val - Avenue Seq 26)",
        "frames": 451,
        "theme": "Dense campus walkway + localized congestion",
        "baseline_5fps": {
            "canonical_entities": 167,
            "classified_entities": 59,
            "insufficient_evidence": 108,
            "valid_windows": 2751,
            "neutral_fa_count": 2,
            "coverage_pct": 35.33,
        },
        "dual_rate_cascade": {
            "canonical_entities": 167,
            "classified_entities": 84,
            "insufficient_evidence": 83,
            "valid_windows": 3161,
            "neutral_fa_count": 4,
            "coverage_pct": 50.30,
        },
        "delta": {
            "additional_entities": 25,
            "coverage_gain_pct": 14.97,
            "window_density_gain": 410,
        }
    },
]

out_path = PROJECT_ROOT / "experiments" / "fast_temporal_fusion" / "consolidated_demo_comparison.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(comparisons, f, indent=2)

print(f"Saved consolidated demo metrics to {out_path}")
