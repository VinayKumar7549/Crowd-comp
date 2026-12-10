# Stage 7 Verification Report — Controlled Training Sample Scale, Congestion Root-Cause Audit, Multimodal Verification & Context-Crop Selection

**Project:** Crowd Behaviour Detection and Analysis Using Deep Neural Networks  
**Branch:** `exp/stage7-scale-and-context-audit` (branched from verified remote Stage 6 commit `c5b396c376cc0fc7b9e6a161fc24afee82852464` on `exp/next-stage-audit-and-improvement`; `main` untouched at `97544bc046b0889ada5b2e2eb4ae30bb364cde65`)  
**Hardware:** NVIDIA GeForce GTX 1650 (4 GB VRAM)  

---

## 1. Phase 0 — Git Preservation & Checkpoint Inventory

- **Stage 6 Remote Verification:** `git push -u origin exp/next-stage-audit-and-improvement` succeeded and `git ls-remote origin` verified `c5b396c376cc0fc7b9e6a161fc24afee82852464`.
- **Stage 7 Isolated Branch:** `exp/stage7-scale-and-context-audit` (no modifications to `main`, `Candidate B`, `Step 1–5`, `Phase 6B`, or `FINAL_ACADEMIC_SUBMISSION/`).
- **Verified Checkpoints & SHA256 Hashes:**
  - Historical `Candidate B`: `CF33CE79DFB2764878F54ED6B3507C6C1A4FE973BADFF6B5CEA7D6C0D8853D0B`
  - `Phase 6B (4k x 6ep)`: `EDCA7AE8A9B1A49588DB31A6A03BE19A7D2A7B9D0289E0B6E73371ACAB9692CA`
  - `Stage 7 exp_k5000_ep6 (5k x 6ep)`: `3546D742E6085CC0D715507D77146E3183A03117F29BA92B38BE8E2ECDB6E004`
  - `Stage 7 exp_k10000_ep3_matched (10k x 3ep)`: `8364C3E699E3AEAAF88FF697203AB0D43AC2BF8D67108E9DC4C03D794675D0D7`
  - `Stage 7 exp_k10000_ep6_full (10k x 6ep)`: `A6E9DBFAFE33CBF42075E2CC605F075AD399698003298CC46B40B3DCD4E8588B`
  - `Stage 7 exp_context_crop_175 (5k x 6ep, 1.75x crop)`: `6554C6491F514EA78833AD03D24F049B195E66550180DA17F42B18A15EE0C770`

---

## 2. Phase 1 & Phase 2 — Verified Raw Counts & Scale Configurations

Audit source: [phase1_phase2_audit.json](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/experiments/step7_scale_and_context/phase1_phase2_audit.json) built from `supervised_clips_expanded.csv` (`is_supervised_valid == 1`).

### Raw Supervised Splits
- **Training (20 videos):** `124,664` valid clips (`Neutral: 110,948 [29,150 manual_verified + 81,798 accepted_matlab_normal]`, `Panic: 4,889`, `Fight: 2,847`, `Congestion: 778`, `Abnormal: 5,202`).
- **Frozen Historical Validation (`N = 7,191`):** 5 videos (`V02, V13, V25, V26, V28`), plus `334` expanded-only Validation clips.
- **Frozen Historical Test (`N = 7,187`):** 5 videos (`V03, V12, V18, V27, V29`), plus `530` expanded-only Test clips.

### Unique Source Diversity per Training Class
| Class | Raw Valid Clips | Unique Entities | Unique Annotation Intervals | Contributing Videos | Entity Breakdown (`iso / sg / cc`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Neutral** | 110,948 | 5,512 | 5,604 | 20 | `70,972 / 24,514 / 15,462` |
| **Panic** | 4,889 | 397 | 397 | 11 | `3,907 / 626 / 356` |
| **Fight** | 2,847 | 246 | 246 | 5 | `1,624 / 575 / 648` |
| **Congestion** | **778** | **65** | **65** | **6** | `388 / 159 / 231` |
| **Abnormal** | 5,202 | 208 | 170 (+319 unmatched) | 9 | `3,655 / 881 / 666` |

### Critical Phase 1 Code Finding & Matched Scale Controls
Code inspection of `experiments/step6b_entity_sampling/run_step6b_experiment.py` confirmed that **Phase 6B actually trained with `target_k = 4,000` per class (`20,000` clips/epoch, `625` updates/epoch, `3,750` total updates)** rather than `5,000` per class. All Stage 7 scale experiments preserved identical `CrowdMultimodalStep5` (`3,796,122` params, `blocks[0..3]` frozen, `3,137,432` trainable), `FocalLossWithLabelSmoothing(gamma=1.5, ls=0.05)`, `Step5GentleDataset` gentle augmentation, `max_per_entity=12`, `hard_neutral_ratio=0.60`, and `batch_size=16, grad_accum=2` (`eff_bs=32`):

| Config | Clips/Epoch | Updates/Ep | Total Updates | Cum. Unique `Neutral` Clips | Ep1 Mean `Congestion` Repeat | Cum. Max `Congestion` Exposure |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `phase6b_k4000_ep6` | 20,000 | 625 | 3,750 | 6,751 | 5.74x | 330x |
| `exp_k5000_ep6` | 25,000 | 782 | **4,692** | 7,431 | 6.87x | 423x |
| `exp_k10000_ep3_matched` | 50,000 | 1,563 | **4,689** | 10,163 | **13.02x** | 442x |
| `exp_k10000_ep6_full` | 50,000 | 1,563 | **9,378** | 10,163 | **13.02x** | **884x** |

Because Pass 1 of `build_entity_epoch_clips(..., max_per_entity=12)` caps at 12 clips per entity (`491` unique `Congestion` clips), scaling to `10,000`/class draws **`9,509` replacement copies per epoch** for `Congestion` (`148x` max in 1 epoch, **`884x`** max over 6 epochs).

---

## 3. Phase 3 & Phase 4 — Controlled `4k` vs `5k` vs `10k` & Phase 7 Context Results

### A. Frozen Validation (`N = 7,191`, Used Strictly for Calibration & Selection)
Source: [phase4_validation_comparison.json](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/experiments/step7_scale_and_context/phase4_validation_comparison.json)

| Model | Best Ep | Raw Acc / MF1 / FAR | Temp `T` / ECE / Brier (`tau=0`) | HP (`FAR<=8%`) `tau` / Acc / MF1 / FAR / BinRec / ECE | HP `Fight F1` / `Panic F1` / `Cong F1` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `phase6b_k4000_ep6` | 6 | 72.05% / 0.3849 / 9.02% | 2.251 / 0.0505 / 0.4402 | `+0.44` / 75.96% / **0.4354** / 2.36% / 17.65% / 0.0746 | 0.4118 / **0.8165** / 0.0000 |
| `exp_k5000_ep6` | 5 | **74.19% / 0.4048 / 5.67%** | **2.168 / 0.0445 / 0.4152** | `+0.36` / **76.29%** / 0.4335 / **1.80%** / 18.01% / 0.0732 | 0.4068 / 0.8073 / 0.0000 |
| `exp_k10000_ep3_matched` | 3 | 71.46% / 0.3616 / 9.44% | 2.278 / 0.0666 / 0.4385 | `+0.46` / 76.10% / 0.4122 / 1.82% / 16.86% / — | 0.3815 / 0.7643 / 0.0000 |
| `exp_k10000_ep6_full` | 4 | 73.02% / 0.3706 / 6.90% | 2.174 / 0.0458 / 0.4209 | `+0.48` / **76.80%** / 0.4202 / **0.61%** / 15.60% / — | 0.3778 / 0.8008 / 0.0000 |
| **`exp_context_crop_175`** | 1 | 70.14% / **0.4137** / 13.69% | 1.668 / 0.0585 / 0.4482 | `+0.32` / 75.54% / **0.4353** / 3.65% / **21.53%** / **0.0368** | **0.4484** / 0.7452 / **0.0025** |

### B. Locked Confirmatory Frozen Test (`N = 7,187`, Evaluated Once After Freezing Selection)
Source: [phase4_confirmatory_test_results.json](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/experiments/step7_scale_and_context/phase4_confirmatory_test_results.json)

| Model | Raw Acc / MF1 / FAR / CongRec | HP Acc / MF1 / FAR / BinRec / ECE / Brier | HP `Panic F1` / `Fight F1` / `Cong F1` / `Abn F1` |
| :--- | :---: | :---: | :---: |
| `phase6b_k4000_ep6` | 72.85% / 0.4857 / 17.01% / 36.55% | **79.53%** / 0.5112 / 5.44% / 30.84% / **0.0213** / **0.3207** | 0.6889 / 0.3802 / 0.4332 / **0.1715** |
| `exp_k5000_ep6` | **74.95% / 0.4908 / 13.38%** / 29.72% | 79.44% / 0.5076 / 5.60% / 32.71% / 0.0347 / 0.3248 | 0.7179 / **0.3977** / 0.3869 / 0.1521 |
| `exp_k10000_ep3_matched` | 74.04% / 0.4719 / 14.45% / 36.55% | **81.06%** / 0.4959 / **2.61%** / 29.21% / 0.0306 / **0.3133** | 0.6756 / 0.3688 / 0.4264 / 0.1140 |
| `exp_k10000_ep6_full` | 74.62% / 0.4415 / 12.66% / 33.33% | 80.63% / 0.4610 / 2.01% / 25.59% / 0.0373 / 0.3185 | 0.7135 / 0.2980 / 0.3646 / 0.0352 |
| **`exp_context_crop_175`** | 69.12% / 0.4875 / 22.51% / **81.53%** | 78.41% / **0.5329** / 8.59% / **40.14%** / 0.0709 / 0.3369 | **0.7245** / 0.3548 / **0.6691** / 0.0394 |

- **Expanded-Only Splits (HP Mode):** `exp_k5000_ep6` got `74.85% / 0.4266` (`Val 334`) and `86.04% / 0.5010` (`Test 530`); `exp_context_crop_175` got `71.86% / 0.3868` (`Val 334`) and `83.21% / 0.5032` (`Test 530`).

---

## 4. Phase 5 — Root-Cause Audit of Validation `Congestion` (`0/785` in Tight-Crop Models)

Source: [phase5_congestion_root_cause_audit.json](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/experiments/step7_scale_and_context/phase5_congestion_root_cause_audit.json) and visual sheets ([congestion_patch_comparison.png](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/experiments/step7_scale_and_context/visual_audit/congestion_patch_comparison.png), [congestion_context_comparison.png](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/experiments/step7_scale_and_context/visual_audit/congestion_context_comparison.png)).

1. **Extreme Training Concentration:** `778` clips from `65` entities in only `6` videos (`81.0%` from `V19` [407] + `V20` [223]).
2. **85.0% Isolated-Person Composition in Validation:** `667 / 785` historical Val `Congestion` clips (`V25`: 327, `V26`: 340) are `isolated_person` tracks where:
   - The `1.08x` tight visual crop strips all neighbors and fills ~40–50% of image width with black pillarbox padding.
   - Single-person numerical kinematics reduce to `group_size = 1.0`, `directional_coherence = 1.0`, `std_individual_speed = 0.0`, and `density = 1 / bbox_area` (`0.000145` in Val Congestion vs **`0.000241`** in Val Neutral of the exact same `V25/V26` cameras!).
3. **Cross-Scene Behavioural Definition Shift:** Train (`V19/V20/V11`) and Test (`V18`, `mean speed = 39.5 px/s`) depict slow/stationary gathering clusters (`coherence = 0.46–0.74`), whereas Validation (`V25/V26`) depicts fast unidirectional protest marching (`mean speed = 70.7–105.3 px/s`, `coherence = 0.94`). This explains why `1.75x` square context cropping dramatically boosted **Test `V18` `Congestion` F1 from `0.4332` (`Phase 6B`) to `0.6691` (`81.53%` raw recall)**, while Val `V25/V26` remained near-zero (`0.38%–1.40%`).

---

## 5. Phase 6 — Multimodal Effectiveness Verification

Source: [phase6_standalone_num_audit.json](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/experiments/step7_scale_and_context/phase6_standalone_num_audit.json), [stage7_auxiliary_audits.json](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/experiments/step7_scale_and_context/stage7_auxiliary_audits.json).

- **21-D Linear Probe OvR ROC-AUC (`N=7,191`):** `Panic = 0.9026`, `Fight = 0.8154`, `Neutral = 0.7141`, `Congestion = 0.5783`, `Abnormal = 0.5761`.
- **Independent Standalone Numerical Net (`81,094` params, trained from scratch 6 ep):**
  - Raw: `41.50%` Acc, `0.2802` MF1, `51.90%` FAR (`Panic = 0.5838`, `Fight = 0.0610`, `Congestion = 0.0170`, `Abnormal = 0.1281`).
  - Calibrated HP (`tau=0.70`, `FAR=6.53%`): `71.63%` Acc, `0.3222` MF1 (`Panic F1 = 0.7283` at `88.94%` prec; `Fight = 0.0000`; `Congestion = 0.0360`; `Abnormal = 0.0052`).
- **Inference-Time Ablation on `exp_context_crop_175` (Val `N=7,191`):**
  - Under **calibrated HP mode**, Full Multimodal (`0.4353` MF1, `Fight 0.4484`, `Abnormal 0.1223`) **outperforms** Visual-Only `zero_num` (`0.4264` MF1, `Fight 0.4444`, `Abnormal 0.0581`) and Numerical-Only `zero_vis` (`0.2730` MF1, `Fight 0.0000`, `Abnormal 0.0000`).
- **Adaptive GMU Gate Behaviour (`alpha_num`):**
  - `exp_k5000_ep6`: `Panic = 0.6276` vs `Fight = 0.3649` (`overall = 0.4212`).
  - `exp_context_crop_175`: `Panic = 0.3882` vs `Fight = 0.1454` (`overall = 0.2094`, reflecting richer `1.75x` visual context).

---

## 6. Phase 8 — Operating Modes, Video Inference Parity & Demo Verification

`predict_video.py` now supports `--visual_context_scale` (`-1.0` auto-detects `visual_context_scale` from checkpoint metadata). Verified on 4 sequences using `exp_context_crop_175` (`T=1.668, tau=+0.32`, Policy C `alert_threshold=0.48, alert_margin=0.15`, `peak_vram_mb=369.2 MB`):

| Sequence | Frames | Throughput | Valid Windows | Entity Final Summary |
| :--- | :---: | :---: | :---: | :--- |
| `V13_fight` | 200 | 6.30 FPS | 1,208 | `Neutral: 39, insufficient: 26, Fight: 4, Uncertain: 2` (`101` Fight instances) |
| `V02_panic` | 170 | 7.74 FPS | 687 | `Panic: 25, Neutral: 9, Uncertain: 1, insufficient: 24` (`538` Panic instances) |
| `V18_congestion_test` | 200 | 7.94 FPS | 829 | `Congestion: 14, Neutral: 16, insufficient: 8` (`247` Congestion instances) |
| `V26_congestion` | 200 | 6.65 FPS | 1,149 | `Neutral: 35, insufficient: 20, Fight: 2, Uncertain: 1` (confirms Val semantic shift) |

Visual verification grid: [stage7_demos_preview.png](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/experiments/step7_scale_and_context/visual_audit/stage7_demos_preview.png).

### Exact Reproduction Command (`exp_context_crop_175` Video Inference)
```powershell
.\venv\Scripts\python.exe predict_video.py `
  --input "datasets/Frame/Frame/13" `
  --start_frame 320 --max_frames 200 `
  --temporal_config fps12p5_t4_step2 `
  --model_type auto `
  --fast_checkpoint "experiments/step7_scale_and_context/exp_context_crop_175/best_checkpoint.pt" `
  --fast_calibration "experiments/step7_scale_and_context/exp_context_crop_175/selected_calibration.json" `
  --inference_mode causal_reliable `
  --alert_threshold 0.48 --alert_margin 0.15 `
  --output_dir "outputs/demos_stage7_context175/V13_fight"
```
