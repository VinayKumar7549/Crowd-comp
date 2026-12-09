# Stage 6 Verification Report: Production Fixes, Entity-Balanced Sampling, Feature Schema V2 & Controlled Calibration

**Project:** Crowd Behaviour Detection and Analysis Using Deep Neural Networks  
**Branch:** `exp/next-stage-audit-and-improvement` (base commit on `main`: `97544bc046b0889ada5b2e2eb4ae30bb364cde65`)  
**Hardware / Runtime:** NVIDIA GeForce GTX 1650 (4 GB VRAM), Python 3.11.9, PyTorch 2.5.1+cu121  
**Stage 6 Selected Champion:** **Phase 6B** (`X3D-XS` + Adaptive GMU + Focal Loss + Entity-Balanced Sampling, `v1` schema, `3,796,122` params) with Validation-fitted Temperature Scaling + Prior Shift (`T = 2.251`, `tau = 0.44`)

---

## 1. Executive Summary

Stage 6 resolved critical production bugs in `predict_video.py`, executed two controlled single-factor training experiments under strict whole-video split hygiene (`Train = 20`, `Val = 5` / `7,191` historical clips, `Test = 5` / `7,187` historical clips), verified probability calibration reliability (`ECE` and `Brier` score), and benchmarked end-to-end GPU video inference:

1. **Phase 6A (Production Inference & Throughput):** Fixed the checkpoint banner (`active_ckpt_path`), dynamic temporal metadata (`step_frames = 2`, `min_span = 7` for `fps12p5_t4_step2`), and Policy C calibration support for `step5`/`step6` (`logits / T + tau * log(val_empirical_prior)`), and implemented GPU mini-batch window evaluation (`batch_size = 32` + `torch.amp.autocast`). Sequential vs. batched parity on `V13` (50 frames, `325` sliding windows) achieved **`325/325` exact raw and Policy C decision agreement** (`max_abs_logit_diff = 0.007800`) while lifting full pipeline throughput from `1.73–3.58 FPS` to **`6.34–9.55 FPS`** at `369.2 MB` peak VRAM.
2. **Phase 6B (Entity-Balanced Sampling + Phase-1-Only Convergence):** Kept `v1` features and `CrowdMultimodalStep5` fixed while capping repeated static clips per entity (`max_per_entity = 12`, `K = 4,000`/class) and running clean Phase-1-only training (6 epochs, `blocks[0..3]` frozen, `220.9 MB` VRAM). Phase 6B improved Frozen Validation (`7,191`) over Step 5 in both raw (`0.3849` vs. `0.3814` Macro-F1; `9.02%` vs. `11.39%` FAR) and High-Precision operating mode (`0.4354` Macro-F1 at `2.36%` FAR vs. Step 5 `0.4292` at `4.39%` FAR).
3. **Phase 6C (Feature Schema V2 — Negative/Mixed Result & Disciplined Rollback):** Implemented a shared 26-feature schema (`small_group` unit/dt fixes + 5 `120 px` local neighborhood context features, fitted strictly on `480,674` training observations) with an auxiliary numerical Focal Loss head (`0.30 * L_num`). Verified exact offline-vs-live V2 parity on `V13` (`5,704` vectors, `max_abs_diff = 0.00500000`). Although the auxiliary loss lifted standalone Numerical-Only Macro-F1 on `Fight/Congestion/Abnormal` (`0.000 -> 0.076/0.023/0.100`, overall `0.2333` vs. `0.2400`) and shifted gate reliance toward kinematics (`mean alpha_num = 0.519` Val / `0.544` Test), Phase 6C failed the pre-registered Validation acceptance criteria (`0.3673 < 0.3849` Raw MF1; `0.4226 < 0.4348` HP MF1; `0/785` Val `Congestion` recall; `0.2333 < 0.33` Num-Only target). Per rule, we **rolled back to Phase 6B (`v1` schema)** as the Stage 6 Champion.
4. **Phase 6D (Probability Calibration & Confirmatory Test Evaluation):** Fitting Temperature Scaling on Validation logits (`T = 2.251`, `tau = 0.44`) reduced 15-bin **ECE by >60%** (Val: `0.1993 -> 0.0746`; Frozen Test: `0.1357 -> 0.0213`) and achieved **`79.53%` Accuracy, `0.5112` Macro-F1, `0.7610` Weighted-F1, `5.44%` Neutral FAR, `0.0213` ECE, and `0.3207` Brier Score** on Frozen Test (`7,187`) — compared to Candidate B (`67.40%` Acc, `0.4145` Macro-F1, `22.54%` FAR, `0.0358` ECE, `0.4648` Brier).
5. **Live Demo Calibration–Gate Discovery:** Temperature Scaling softens top-1 probabilities (`max calibrated Fight p = 0.5717` on `V13`), causing Policy C's untempered `--alert_threshold 0.65` to suppress `73` raw `Fight` windows into `Uncertain`. Adjusting Policy C to `--alert_threshold 0.48 --alert_margin 0.15` restores `V13 Fight` (`1` entity, `54` frames) and `V02 Panic` (`20` entities, `510` frames) while maintaining **`0` false Fight frames on `V26`** (down from `35` in Step 5).

---

## 2. Phase 6A: Production Fixes & Sequential-vs-Batched Parity

### 2.1 Changes Implemented in `predict_video.py` and Artifacts
- Exported `experiments/step5_best_model/selected_calibration.json` (`selected_tau = 0.40`, `T = 1.0`, `adjustment_sign = "add"`, `val_empirical_prior`).
- Fixed startup banner in `predict_video.py` to log resolved `active_ckpt_path` (`--fast_checkpoint` when `--temporal_config fps12p5_t4_step2`), `--model_type`, `--feature_schema`, and `--batch_size`.
- Fixed temporal metadata & sliding-window eligibility check so `fps12p5_t4_step2` uses `step_frames = 2` and `cur_min_span = 7` (not hardcoded `5` / `16`) and writes accurate `fps_metadata` to `event_summary.json`.
- Implemented `evaluate_windows_batched(..., batch_size=32)` with an in-memory `(eid, frame) -> tensor` patch cache and `torch.amp.autocast("cuda")` for `step2_x3d`, `step3_adaptive_x3d`, and `step6c_adaptive_x3d`.
- Updated `parse_calibration_file()` and window evaluation to support temperature scaling (`logits / T + sign * tau * log(prior)`).

### 2.2 Verified Parity Proofs
| Parity Check | Scope | Result | Tolerance |
|---|---|---|---|
| **Phase 6A Batch vs. Sequential** (`predict_video.py`, `Step 5`, `batch_size=1` vs. `32`) | `V13` first 50 frames (`325` valid windows) | `325/325` raw decision match; `325/325` final Policy C match | `max_abs_logit_diff = 0.007800` (FP16 autocast) |
| **Phase 6C Offline Cache vs. Live V2 Helper** (`v2_cache/V13.json` vs. `build_v2_entity_features_lookup`) | `V13` (`5,704` entity-frame feature vectors, 26 dims) | Identical vector alignment | `max_abs_diff = 0.00500000` (raw px CSV rounding) |

---

## 3. Controlled Stage 6 Training Progression (Phase 6B vs. Phase 6C)

Both runs reused `CrowdMultimodalStep5` (`X3D-XS` + 2-layer `NumericalEncoder` + `AdaptiveMultimodalFusionStep4`, `FocalLoss gamma=1.5, label_smoothing=0.05`) and kept `blocks[0..3]` frozen across 6 Phase-1 epochs (`220.9–221.0 MB` peak VRAM, avoiding prior Phase-2 collapse).

### 3.1 Epoch-by-Epoch Validation Trajectory (Raw `tau = 0.0`, `N = 7,191`)

| Experiment | Ep | Train Loss | Val Loss | Val Acc (%) | Val MF1 | Val FAR (%) | Val BinRec (%) | Val Fight F1 | Val CongRec (%) | AuxNum MF1 | Duration (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Phase 6B (`v1`, Entity-Bal)** | 1 | 0.4032 | 0.8489 | 69.50 | 0.3677 | 13.77 | 46.17 | 0.2468 | 1.40 | — | 496.9 |
| | 2 | 0.1966 | 0.9547 | 68.81 | 0.3841 | 14.43 | 36.97 | 0.2484 | 0.76 | — | 439.8 |
| | 3 | 0.1388 | 1.0679 | 69.04 | 0.3664 | 13.75 | 36.13 | 0.2487 | 0.13 | — | 397.6 |
| | 4 | 0.1090 | 1.1907 | 66.19 | 0.3830 | 19.46 | 46.53 | 0.2506 | 0.25 | — | 392.2 |
| | 5 | 0.0912 | 1.2482 | 71.78 | 0.3755 | 9.15 | 31.14 | 0.3183 | 0.13 | — | 462.2 |
| | **6\*** | **0.0796** | **1.2808** | **72.05** | **0.3849** | **9.02** | **30.36** | **0.2939** | **0.00** | — | **403.3** |
| **Phase 6C (`v2`, +AuxNum)** | 1 | 0.6263 | 1.2229 | 48.67 | 0.2560 | 42.08 | 62.29 | 0.0793 | 1.27 | 0.2675 | 384.8 |
| | 2 | 0.3543 | 1.0817 | 63.93 | 0.3519 | 22.28 | 45.64 | 0.2293 | 0.13 | 0.2392 | 373.1 |
| | 3 | 0.2806 | 1.1884 | 62.79 | 0.3032 | 22.34 | 42.54 | 0.1822 | 0.25 | 0.2118 | 366.6 |
| | 4 | 0.2380 | 1.2040 | 71.20 | 0.3600 | 9.95 | 28.20 | 0.2455 | 0.25 | 0.2193 | 388.5 |
| | 5 | 0.2110 | 1.2823 | 69.27 | 0.3562 | 13.43 | 35.87 | 0.1892 | 0.00 | 0.2286 | 368.0 |
| | **6\*** | **0.1949** | **1.3169** | **71.52** | **0.3673** | **9.68** | **29.52** | **0.2323** | **0.00** | **0.2275** | **384.4** |

### 3.2 Zero-Training Causal Modality Ablation (Validation `N = 7,191`, Raw `tau = 0.0`)

| Model / Input Ablation | Acc (%) | Macro-F1 | FAR (%) | BinRec (%) | Panic F1 | Fight F1 | Cong F1 | Abnormal F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Phase 6B — Full Multimodal** | 72.05 | 0.3849 | 9.02 | 30.36 | 0.6296 | 0.2939 | 0.0000 | 0.1586 |
| **Phase 6B — Visual-Only (Zero Num)** | 72.87 | 0.3904 | 6.88 | 24.32 | 0.6867 | 0.3014 | 0.0000 | 0.1188 |
| **Phase 6B — Numerical-Only (Zero Vis)** | 70.30 | 0.2400 | 8.91 | 32.35 | 0.3493 | 0.0000 | 0.0049 | 0.0000 |
| **Phase 6C V2 — Full Multimodal** | 71.52 | 0.3673 | 9.68 | 29.52 | 0.5905 | 0.2323 | 0.0000 | 0.1764 |
| **Phase 6C V2 — Visual-Only (Zero Num)** | 70.94 | 0.3633 | 10.06 | 26.42 | 0.5722 | 0.2369 | 0.0076 | 0.1689 |
| **Phase 6C V2 — Numerical-Only (Zero Vis)** | 39.42 | 0.2333 | 54.40 | 73.90 | 0.3788 | 0.0761 | 0.0235 | 0.0998 |
| **Phase 6C V2 — Aux Numerical Head** | 35.21 | 0.2275 | 60.77 | 77.84 | — | — | — | — |

### 3.3 Adaptive Modality Gate Weights (`alpha_vis` vs. `alpha_num`)

| Class | Phase 6B Val `(alpha_vis / alpha_num)` | Phase 6B Test `(alpha_vis / alpha_num)` | Phase 6C Val `(alpha_vis / alpha_num)` | Phase 6C Test `(alpha_vis / alpha_num)` |
|---|---|---|---|---|
| **Overall** | `0.6440 / 0.3560` | `0.6669 / 0.3331` | `0.4812 / 0.5188` | `0.4559 / 0.5441` |
| **Neutral** | `0.6649 / 0.3351` | `0.6843 / 0.3157` | `0.5149 / 0.4851` | `0.4802 / 0.5198` |
| **Panic** | `0.3594 / 0.6406` | `0.3991 / 0.6009` | `0.1962 / 0.8038` | `0.1921 / 0.8079` |
| **Fight** | `0.7095 / 0.2905` | `0.6992 / 0.3008` | `0.3642 / 0.6358` | `0.3716 / 0.6284` |
| **Congestion** | `0.6098 / 0.3902` | `0.5919 / 0.4081` | `0.3517 / 0.6483` | `0.3440 / 0.6560` |
| **Abnormal** | `0.6339 / 0.3661` | `0.6616 / 0.3384` | `0.5164 / 0.4836` | `0.4448 / 0.5552` |

**Rollback Justification:** Phase 6C achieved its mechanistic goal of forcing numerical branch usage (`alpha_num` rose from `0.33–0.36` to `0.52–0.54` overall and `0.65` on Congestion; standalone Numerical-Only learned non-zero `Fight`/`Congestion`/`Abnormal` boundaries). However, noisy/low-separability kinematics on crowded isolated tracks (`FAR = 54.40%` Numerical-Only) diluted the stronger 3D visual signal when fused, lowering Validation Macro-F1 (`0.3673 < 0.3849` Raw; `0.4226 < 0.4348` HP) and failing to improve Test Macro-F1 (`0.5019 < 0.5132`). Per pre-defined rollback criteria, **Phase 6B (`v1` schema)** is retained.

---

## 4. Phase 6D: Calibration, Reliability & Confirmatory Evaluation

### 4.1 Model Comparison Across Frozen Validation (`7,191`) & Frozen Test (`7,187`)

| Model Configuration | Val Acc (%) | Val MF1 | Val FAR (%) | Val ECE | Val Brier | Test Acc (%) | Test MF1 | Test WF1 | Test FAR (%) | Test BinRec (%) | Test BinPrec (%) | Test ECE | Test Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Candidate B (Raw `tau=0.0`)** | 68.11 | 0.3836 | 16.17 | 0.0531 | 0.4372 | 66.97 | 0.4264 | 0.6931 | 23.62 | 59.24 | 41.84 | 0.0334 | 0.4539 |
| **Candidate B (Cal `tau=0.90`)** | 70.89 | 0.4224 | 13.37 | 0.0296 | 0.4075 | 67.40 | 0.4145 | 0.6938 | 22.54 | 58.36 | 42.62 | 0.0358 | 0.4648 |
| **Step 5 (Raw `tau=0.0`)** | 70.94 | 0.3814 | 11.39 | 0.1337 | 0.4489 | 70.04 | 0.4837 | — | 20.84 | 57.37 | — | 0.1042 | 0.4323 |
| **Step 5 (HP `T=1.0, tau=0.40`)** | 75.41 | 0.4292 | 4.39 | 0.1381 | 0.4137 | 77.92 | 0.5118 | 0.7575 | 8.83 | 43.70 | 58.68 | 0.0721 | 0.3369 |
| **Phase 6B (Raw `tau=0.0`)** | 72.05 | 0.3849 | 9.02 | 0.1879 | 0.4792 | 72.85 | 0.4857 | 0.7318 | 17.01 | 52.93 | 47.16 | 0.1594 | 0.4383 |
| **Phase 6B (HP `T=1.0, tau=0.98`)** | 75.94 | 0.4348 | 2.40 | 0.1993 | 0.4494 | **79.55** | **0.5132** | — | 5.50 | — | — | 0.1357 | 0.3462 |
| **Phase 6B (Selected `T=2.251, tau=0.44`)** | **75.96** | **0.4354** | **2.36** | **0.0746** | **0.4062** | **79.53** | **0.5112** | **0.7610** | **5.44** | **30.84** | **61.90** | **0.0213** | **0.3207** |
| **Phase 6C V2 (Raw `tau=0.0`)** | 71.52 | 0.3673 | 9.68 | 0.2096 | 0.4908 | 75.16 | 0.4950 | 0.7390 | 13.38 | 48.13 | 50.79 | 0.1479 | 0.4052 |
| **Phase 6C V2 (HP `T=1.0, tau=0.92`)** | 75.87 | 0.4226 | 2.69 | 0.2009 | 0.4503 | 80.28 | 0.5019 | 0.7585 | 4.03 | 29.96 | 68.09 | 0.1391 | 0.3389 |

### 4.2 Stage 6 Champion (`Phase 6B, T=2.251, tau=0.44`) Per-Class Metrics & Confusion Matrices

**Frozen Validation (`N = 7,191`):** Accuracy `75.96%`, Macro-F1 `0.4354`, FAR `2.36%`, ECE `0.0746`, Brier `0.4062`
- Confusion Matrix (`rows = true [Neutral, Panic, Fight, Congestion, Abnormal]`, `cols = pred`):
  `[[5162, 17, 1, 5, 102], [60, 227, 0, 0, 13], [94, 1, 35, 0, 0], [768, 6, 4, 0, 7], [646, 5, 0, 0, 38]]`

**Frozen Test (`N = 7,187`, Single Confirmatory Evaluation):**

| Class | Support | Precision | Recall | F1-Score | Candidate B Test F1 (`tau=0.90`) |
|---|---:|---:|---:|---:|---:|
| **Neutral** | 5,585 | 0.8266 | 0.9456 | **0.8821** | 0.8179 |
| **Panic** | 303 | 0.7368 | 0.6469 | **0.6889** | 0.6137 |
| **Fight** | 220 | 0.4825 | 0.3136 | **0.3802** | 0.1835 |
| **Congestion** | 249 | 0.8295 | 0.2932 | **0.4332** | 0.3237 |
| **Abnormal** | 830 | 0.3223 | 0.1169 | **0.1715** | 0.1339 |
| **Macro Avg / Total** | **7,187** | — | — | **0.5112** | **0.4145** |

- Test Confusion Matrix (`Phase 6B, T=2.251, tau=0.44`):
  ```
  [[5281,  55,  61,   6, 182],
   [ 100, 196,   4,   0,   3],
   [ 131,   5,  69,   3,  12],
   [ 166,   3,   0,  73,   7],
   [ 711,   7,   9,   6,  97]]
  ```

### 4.3 Per-Video Breakdown (`Phase 6B`, `T=2.251, tau=0.44` vs. Raw on Test)

| Split / Video | Clips | Acc (%) | Macro-F1 (5-cls) | FAR (%) | BinRec (%) | Panic Rec (%) | Fight Rec (%) | Cong Rec (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Val `V02` (Cal)** | 2,288 | 76.09 | 0.3742 | 5.14 | 37.07 | 86.97 | 0.00 | 0.00 |
| **Val `V13` (Cal)** | 649 | 67.80 | 0.2457 | 5.15 | 21.17 | 0.00 | 26.92 | 0.00 |
| **Val `V25` (Cal)** | 2,320 | 82.72 | 0.1814 | 0.26 | 2.02 | 0.00 | 0.00 | 0.00 |
| **Val `V26` (Cal)** | 1,696 | 68.16 | 0.1653 | 0.77 | 1.88 | 0.00 | 0.00 | 0.00 |
| **Val `V28` (Cal)** | 238 | 86.55 | 0.1856 | 4.19 | 0.00 | 0.00 | 0.00 | 0.00 |
| **Test `V03` (Cal / Raw)** | 1,892 | 74.05 / 69.93 | 0.3717 / 0.3734 | 7.90 / 20.77 | 41.57 / 59.94 | 67.59 / 81.03 | 0.00 / 0.00 | 0.00 / 0.00 |
| **Test `V12` (Cal / Raw)** | 1,834 | 73.56 / 66.96 | 0.2780 / 0.2923 | 6.80 / 20.25 | 24.12 / 48.02 | 0.00 / 0.00 | 31.36 / 52.27 | 0.00 / 0.00 |
| **Test `V18` (Cal / Raw)** | 1,053 | 79.49 / 76.26 | 0.2669 / 0.2805 | 3.90 / 10.44 | 32.17 / 48.84 | 0.00 / 0.00 | 0.00 / 0.00 | 29.32 / 36.55 |
| **Test `V27` (Cal / Raw)** | 1,743 | 88.07 / 75.50 | 0.1976 / 0.2045 | 4.67 / 18.74 | 8.03 / 40.15 | 0.00 / 15.38 | 0.00 / 0.00 | 0.00 / 0.00 |
| **Test `V29` (Cal / Raw)** | 665 | 89.32 / 85.11 | 0.1899 / 0.1898 | 1.49 / 6.14 | 12.90 / 61.29 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |

### 4.4 Separate Expanded-Only Partition (`334` Val / `530` Test, `Phase 6B`)

Kept strictly separate from historical `7,191` / `7,187` metrics:
- **Val Expanded-Only (`N = 334`):** Raw `73.65%` Acc / `0.4118` MF1 / `5.49%` FAR (`Panic F1 = 0.8163`, `N=22`; `Fight F1 = 0.3333`, `N=3`) | Calibrated (`T=2.251, tau=0.44`): `73.65%` Acc / `0.3021` MF1 / `0.84%` FAR / `0.1138` ECE.
- **Test Expanded-Only (`N = 530`):** Raw `83.02%` Acc / `0.5137` MF1 / `7.88%` FAR (`Congestion F1 = 0.7692`, `5/8` recalled; `Fight F1 = 0.5507`, `19/39`) | Calibrated (`T=2.251, tau=0.44`): **`86.23%` Acc / `0.5087` MF1 / `1.13%` FAR / `0.0426` ECE / `0.2317` Brier** (`Neutral F1 = 0.9271`, `Congestion F1 = 0.7692`, `Panic F1 = 0.5217`).

---

## 5. End-to-End Causal Live Video Benchmarks (`fps12p5_t4_step2`, `batch_size = 32`)

All demos ran end-to-end (YOLOv8s + ByteTrack + DBSCAN + Entity Construction + X3D-XS + Policy C + OpenCV MP4 rendering) on GTX 1650 (`369.2 MB` peak VRAM).

| Sequence | Run Config | Throughput (FPS) | Entity Summary | Frame-Instance Alert Summary |
|---|---|---:|---|---|
| **`V13_fight`** (`200f`, start `320`) | Step 5 (`tau=0.40, T=1.0`, gate `0.65/0.20`) | 6.98 | `Neutral: 40, Fight: 3, Panic: 1, Abnormal: 1` | `Fight: 93, Neutral: 1077, Uncertain: 74, Panic: 7, Abn: 2` |
| **`V13_fight`** (`200f`, start `320`) | Stage 6 Default Gate (`T=2.251, tau=0.44`, gate `0.65/0.20`) | 7.18 | `Neutral: 44, Abnormal: 1` (`Fight: 0` masked!) | `Uncertain: 148, Neutral: 1076, Abnormal: 29` (`73` raw `Fight` masked, `max p=0.5717`) |
| **`V13_fight`** (`200f`, start `320`) | **Stage 6 Calibrated Gate (`T=2.251, tau=0.44`, gate `0.48/0.15`)** | **7.41** | **`Neutral: 42, Fight: 1, Abnormal: 2`** | **`Fight: 54, Abnormal: 69, Neutral: 1076, Uncertain: 54`** |
| **`V26_congestion`** (`200f`, start `1150`) | Step 5 (`tau=0.40, T=1.0`, gate `0.65/0.20`) | 6.34 | `Neutral: 32, Fight: 3, Abnormal: 1, Uncertain: 2` | `Fight: 35 (FP), Neutral: 1100, Uncertain: 63, Abn: 6` |
| **`V26_congestion`** (`200f`, start `1150`) | Stage 6 Default Gate (`T=2.251, tau=0.44`, gate `0.65/0.20`) | 7.21 | `Neutral: 37, Uncertain: 1` (**`0` false Fight**) | `Neutral: 1187, Uncertain: 17` (**`0` false Fight frames**) |
| **`V26_congestion`** (`200f`, start `1150`) | **Stage 6 Calibrated Gate (`T=2.251, tau=0.44`, gate `0.48/0.15`)** | **7.89** | **`Neutral: 37, Uncertain: 1` (`0` false Fight)** | **`Neutral: 1187, Uncertain: 14, Panic: 3` (`0` false Fight)** |
| **`V02_panic`** (`170f`, start `1150`) | Step 5 (`tau=0.40, T=1.0`, gate `0.65/0.20`) | 7.53 | `Panic: 23, Neutral: 10, Uncertain: 2` | `Panic: 533, Neutral: 131, Uncertain: 81, Abn: 4` |
| **`V02_panic`** (`170f`, start `1150`) | Stage 6 Default Gate (`T=2.251, tau=0.44`, gate `0.65/0.20`) | 9.27 | `Panic: 5, Neutral: 20, Uncertain: 10` | `Panic: 74, Neutral: 198, Uncertain: 477` |
| **`V02_panic`** (`170f`, start `1150`) | **Stage 6 Calibrated Gate (`T=2.251, tau=0.44`, gate `0.48/0.15`)** | **9.55** | **`Panic: 20, Neutral: 15`** | **`Panic: 510, Neutral: 198, Uncertain: 41`** |

---

## 6. Remaining Limitations & Recommendations
1. **Whole-Video `Congestion` Domain Gap:** With only `65` unique training entities (`81%` in `V19/V20`), `X3D-XS` generalizes well to dense cluster views (`Test V18` `29.32%` calibrated / `36.55%` raw; `Test Expanded-Only` `62.5%`), but scores `0%` on unseen `V25/V26` scenes where Stage-1 labels dense queues as `isolated_person` tracks. Collecting/annotating multi-view slow-moving crowd sequences is required to resolve this.
2. **Numerical Branch Representation:** Even with entity balancing (Phase 6B), visual `X3D-XS` dominates (`Val Visual-Only MF1 = 0.3904` vs `0.3849` Multimodal). Scene-invariant relational graph features or scene-level density pooling at cluster formation time are more promising than raw 120-px per-person offsets.
3. **Policy C Calibration Coupling:** Always adjust `--alert_threshold` downward (`0.48` at `T=2.251` vs `0.65` at `T=1.0`) whenever applying temperature scaling to live `predict_video.py` inference.
