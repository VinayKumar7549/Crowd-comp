# Master Project Audit & Root-Cause Analysis (Steps 1–5)

**Project:** Crowd Behaviour Detection and Analysis Using Deep Neural Networks  
**Workspace Root:** `C:\Users\sayin\OneDrive\Desktop\Projects\Crowd comp`  
**Audit Branch:** `exp/next-stage-audit-and-improvement` (branched from verified `main` backup `97544bc046b0889ada5b2e2eb4ae30bb364cde65`)  
**Remote Repository:** `https://github.com/VinayKumar7549/Crowd-comp.git`  
**Runtime Environment:** Python 3.11.9 (`.\venv\Scripts\python.exe`), `torch==2.5.1+cu121`, `torchvision==0.20.1+cu121`, `pytorchvideo==0.1.5`, `ultralytics==8.4.115`, `opencv-python==5.0.0.93`, `scikit-learn==1.9.0`, GPU: `NVIDIA GeForce GTX 1650` (4 GB VRAM, CUDA available).

---

## 1. Phase 1 GitHub Preservation & Checkpoint Inventory

All active source files, `.gitignore` updates, and Steps 1–5 experiment scripts/JSON metrics were committed cleanly to `main` and verified against `origin/main`:
- **Commit Hash:** `97544bc046b0889ada5b2e2eb4ae30bb364cde65` (`Preserve working Steps 1-5 crowd behaviour recognition framework`, 36 files changed, +10,004 / -36 lines).
- **Remote Verification:** `git ls-remote origin refs/heads/main` returned `97544bc046b0889ada5b2e2eb4ae30bb364cde65`.
- **Excluded Artifacts (`.gitignore`):** `FINAL_ACADEMIC_SUBMISSION/` (~238 MB local LaTeX/PDF/ZIP archive), `experiments/**/balanced_train_manifest.csv` (4.6 MB generated sample manifest), `venv/`, `datasets/`, `entities/`, `multimodal_dataset/`, `outputs/`, `*.pt`, `*.npy`, `*.mp4`, `__pycache__/`, `.env`.
- **Lightweight Sanity Checks Passed Before Commit:**
  - `python -m py_compile` passed with exit code 0 on `predict_video.py` and all Steps 1–5 `.py` modules.
  - `predict_video.py --help` exited cleanly.
  - `load_behaviour_model(..., 'auto', 21, 'fusion', cuda)` loaded all 5 trained checkpoints (`Candidate B`, `Step 2`, `Step 3`, `Step 4`, `Step 5`) and produced valid `(2, 5)` logit outputs on GTX 1650.

### Saved Checkpoints & Exact SHA256 Checksums
| Model ID | Architecture / Role | Path | Total Params | SHA256 Checksum |
| :--- | :--- | :--- | :---: | :--- |
| **Candidate B** | Historical 2D `CrowdMultimodalNetwork` (MobileNetV3-Small + 21-D MLP concat) | `experiments/final_expanded_training/candidate_b_checkpoint.pt` | 1,500,775 | `CF33CE79DFB2764878F54ED6B3507C6C1A4FE973BADFF6B5CEA7D6C0D8853D0B` |
| **Step 1** | MobileNetV3-Small on balanced `K=5,000` data | `experiments/step1_balanced_resample/best_checkpoint.pt` | 1,500,775 | `621398CCA9B5BF5E5EE8EB0D25C091E46B837087EFEB3151769742ED867CF606` |
| **Step 2** | `CrowdMultimodalX3DXS` (Kinetics-400 X3D-XS + 21-D MLP concat) | `experiments/step2_3dcnn_backbone/best_checkpoint.pt` | 3,614,104 | `FA7F3AAEBFC70581A7D82CD9DA9633F2EF5C242B8F362252C05EC0EBFAC31624` |
| **Step 3** | `CrowdMultimodalAdaptiveX3DXS` (X3D-XS + GMU + Modality Attention) | `experiments/step3_adaptive_fusion/best_checkpoint.pt` | 3,796,122 | `2F9DB1CC2BCE0672102528707063363EDE6270A12AE5D1AD3E0E1400A8C6CB00` |
| **Step 4** | `CrowdMultimodalStep4` (Step 3 + `modality_drop_p=0.20`, heavy aug, `hd=0.45`) | `experiments/step4_generalization_fix/best_checkpoint.pt` | 3,796,122 | `3D793F9E98653814970C38E9DF1AF6780F27BD9069AE347F994DA8E83BE42FD0` |
| **Step 5** | `CrowdMultimodalStep5` (X3D-XS + Adaptive GMU + Focal Loss `gamma=1.5`, `modality_drop_p=0.10`) | `experiments/step5_best_model/best_checkpoint.pt` | 3,796,122 | `164392E6D7022FD6F4662072BD67B8D2DDEDF464F4F2DBC58EA466BCC62B2598` |

---

## 2. Reconstructed Active Pipeline vs. Legacy Code

| Component | Active Production / Training Implementation | Deprecated / Historical Code |
| :--- | :--- | :--- |
| **Stage 1 Detection, Tracking & Grouping** | `run_pipeline.py` (YOLOv8, ByteTrack two-stage IoU `0.15/0.50`, bottom-centre foot-point projection, 3-tier DBSCAN `eps=60.0` px clusters `min=3` & dyads `min=2` + isolated singletons, Hungarian tracking `dist*(1-0.5*J)`, `max_gap=5`), `cluster_spatial.py`, `track_clusters.py`, `extract_cluster_features.py` | Legacy `detect.py`, `detect_video.py`, `extract_features.py` |
| **Canonical Entity & Annotation Builder** | `build_annotation_dataset.py` (`Vxx-Cxxx`, `Vxx-SGxxx`, `Vxx-Pxxx`), `annotate_behaviour.py`, `export_annotated_entities.py` (`160x160` letterboxed patch `pad=0.10`, `INTER_AREA`, 21-D features), `canonical_multimodal_dataset.py` | Legacy `build_training_features.py` (34 cluster-only CSV schema) |
| **Temporal Config & Frozen Stats** | `experiments/final_expanded_training/supervised_clips_expanded.csv` (`fps12p5_t4_step2`: `T=4`, stride `2`, span `7` frames = `0.24s` at 25 FPS, `sum(mask)>=3`), `final_dataset/train_norm_stats.pt` | `fps5_t4_step5` (`T=4`, stride `5`, span `16`, `0.60s`), `models/best_multimodal_balanced_fusion_fps5_t4_step5.pt` |
| **Stage 2 Neural Network** | `multimodal_network.py` (Candidate B / Step 1), `model_step2_3dcnn.py` (Step 2), `model_step3_adaptive.py` (Step 3), `model_step4.py` (Step 4), `model_step5.py` (Step 5) | `train_multimodal.py`, `evaluate_multimodal.py`, `experiments/balanced_fusion_v2/`, `experiments/refined_fusion_v3/` |
| **End-to-End Video Inference** | `predict_video.py` (`--model_type auto`, supports `mobilenet`, `step2_x3d`, `step3_adaptive_x3d`, `causal_reliable` with EMA `alpha=0.40`, Policy C `top>=0.65`, `margin>=0.20`, `neutral>=0.50`, `stale_max=10`) | `--inference_mode legacy` branch inside `predict_video.py` |

**Note on Currently Loaded Defaults in `predict_video.py`:** By default, `predict_video.py` STILL points `--checkpoint` / `--fast_checkpoint` to legacy 5 FPS / historical MobileNet paths (`models/best_multimodal_fast_fusion_fps12p5_t4_step2.pt`) unless explicitly overridden on CLI; **Candidate B** (`candidate_b_checkpoint.pt`) and **Steps 2–5** (`best_checkpoint.pt`) must be passed via `--fast_checkpoint` (and `Step 5` does not yet have an exported `selected_calibration.json` compatible with `parse_calibration_file`).

---

## 3. Independently Recalculated Experimental Progression

Verified directly from saved `val_logits.npy` (`N=7,191`) and `test_logits.npy` (`N=7,187`) after confirming `val_targets.npy` and `test_targets.npy` are 100% element-wise identical across Candidate B and Steps 1–5 (`True` on all checks). Class order: `[Neutral, Panic, Fight, Congestion, Abnormal]`.  
Validation empirical prior vector: `[0.735225, 0.041719, 0.018078, 0.109164, 0.095814]`.

| Configuration | Eval Protocol | Val Acc | Val MF1 | Val FAR | Val BinRec | Test Acc | Test MF1 | Test WF1 | Test FAR | Test BinRec / Prec | Test F1 `[N / P / F / C / A]` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Cand. B (Raw)** | `logits` ($\tau=0$) | 68.11% | 0.3836 | 16.17% | 42.80% | 66.97% | 0.4264 | 0.6932 | 23.62% | 59.24% / 41.84% | `0.8123 / 0.5747 / 0.2140 / 0.3733 / 0.1579` |
| **Cand. B (Cal.)** | `logits - 0.90*log(pool_prior)` | 70.89% | 0.4224 | 13.37% | 45.85% | 67.40% | 0.4145 | 0.6938 | 22.54% | 58.36% / 42.62% | `0.8179 / 0.6137 / 0.1835 / 0.3237 / 0.1339` |
| **Step 1 (Raw)** | Balanced `K=5,000`, `tau=0` | 63.34% | 0.3854 | 24.65% | 46.74% | 65.08% | 0.4445 | 0.6851 | 27.25% | **62.42%** / 39.65% | `0.7928 / 0.5885 / 0.2477 / 0.3949 / 0.1985` |
| **Step 2 (Raw)** | `X3D-XS`, `tau=0` | 74.09% | 0.4039 | 6.30% | 28.31% | 76.53% | 0.4934 | 0.7420 | 10.94% | 45.26% / 54.27% | `0.8699 / 0.5797 / 0.3652 / 0.5564 / 0.0960` |
| **Step 2 (HP)** | `logits + 0.62*log(val_prior)` | 75.02% | 0.4177 | 4.90% | 26.05% | 77.86% | 0.5031 | 0.7492 | 8.90% | 42.51% / 57.81% | `0.8777 / 0.6185 / 0.3643 / 0.5661 / 0.0891` |
| **Step 3 (Raw)** | Adaptive GMU, `tau=0` | 74.27% | 0.3934 | 5.77% | 29.57% | 75.18% | 0.4805 | 0.7318 | 12.53% | 42.45% / 49.28% | `0.8576 / 0.5825 / 0.3035 / 0.5519 / 0.1072` |
| **Step 3 (HP)** | `logits + 0.98*log(val_prior)` | 76.43% | **0.4361** | **2.31%** | 21.53% | 78.92% | 0.4948 | 0.7480 | 6.23% | 32.15% / 59.68% | `0.8795 / 0.6686 / 0.3357 / 0.5205 / 0.0696` |
| **Step 4 (Raw)** | `ModDrop=0.20`, `tau=0` | 70.53% | 0.3735 | 12.62% | 41.96% | 70.47% | 0.4585 | 0.7125 | 20.20% | 56.74% / 44.62% | `0.8304 / 0.4646 / 0.2702 / 0.5525 / 0.1746` |
| **Step 4 (Cal)** | `logits + 0.85*log(val_prior)` | 75.98% | 0.4152 | 3.16% | 23.42% | 80.02% | 0.4978 | 0.7567 | **4.96%** | 33.90% / 66.22% | `0.8882 / 0.6522 / 0.2969 / 0.5608 / 0.0907` |
| **Step 5 (Raw)** | Focal (`gamma=1.5`), `tau=0` | 70.94% | 0.3814 | 11.39% | 40.91% | 70.04% | 0.4837 | 0.7172 | 20.84% | 57.37% / 44.12% | `0.8272 / 0.5561 / 0.2390 / 0.5979 / 0.1984` |
| **Step 5 (HP)** | `logits + 0.40*log(val_prior)` | 75.41% | 0.4292 | 4.39% | 27.99% | **77.92%** | **0.5118** | **0.7575** | **8.83%** | **43.70% / 58.68%** | `0.8795 / 0.6241 / 0.3182 / 0.5829 / 0.1541` |
| **Ens (S2+S4)** | `0.5*S2 + 0.5*S4 + 0.98*log(p)` | **76.51%** | 0.4245 | 2.33% | 22.85% | **80.08%** | **0.5170** | **0.7592** | **5.39%** | 37.02% / **66.33%** | `0.8897 / 0.6729 / 0.3843 / 0.5691 / 0.0693` |

*(Note: Why sign convention differs: Candidate B trained on a skewed 47,816-clip pool and subtracted `0.90*log(pool_prior)` to boost rare Congestion (`0.0431`), whereas Steps 2–5 trained on uniform `K=5,000` (`0.20`/class) and added `+tau*log(val_prior)` toward Bayes empirical priors. Neither is formally probability-calibrated via ECE/temperature scaling yet.)*

---

## 4. Evidence-Backed Root Causes & Verified Bugs

### A. Dataset Diversity, Single-Video Benchmarks & Entity-Type Skew
From `supervised_clips_expanded.csv` (`229,201` total rows; `139,906` valid rows):
- **Train (`124,664` valid clips across 20 videos):**
  - `Neutral`: `110,948` (`29,150` `manual_verified` + `81,798` `accepted_matlab_normal`), `5,512` unique entities, `20` videos (`15,462` cluster / `24,514` small_group / `70,972` isolated_person).
  - `Panic`: `4,889` (`397` entities, `11` videos).
  - `Fight`: `2,847` (`246` entities, `5` videos: `V14, V15, V16, V17, V31`).
  - `Congestion`: `778` (`65` entities across **6 videos**, with **81.0% (`630/778`) in just `V19` (`407`) + `V20` (`223`)**). Resampling to `5,000` repeats **65 entities ~77 clips/entity** on average!
  - `Abnormal`: `5,202` (`208` entities, `9` videos).
- **Frozen Validation (`val_hist = 7,191` clips) & Expanded Val (`val_exp_only = 334` clips):**
  - `Fight` (`130` clips) comes from **1 video (`V13`, `7` entities)**. `Congestion` (`785` clips) comes from **2 videos (`V25`: `396`, `V26`: `389`, `34` entities)**. `Panic` (`300`) from **2 videos (`V02, V13`, `19` entities)**.
- **Frozen Test (`test_hist = 7,187` clips) & Expanded Test (`test_exp_only = 530` clips):**
  - `Fight` (`220` clips) comes from **1 video (`V12`, `16` entities)**. `Congestion` (`249` clips) comes from **1 video (`V18`, `15` entities)**. `Panic` (`303`) from **2 videos (`V03, V27`, `28` entities)**.
- **Entity Dominance by `isolated_person`:** `74.4%` of Val (`5,348/7,191`) and `70.3%` of Test (`5,062/7,187`) are `isolated_person` (`-P`), where Val accuracy (`71.35%–72.53%`) lags `crowd_cluster` (`84.50%–87.13%`) by **~13–15 pp**.

### B. Root Cause of Validation `Congestion` Collapse (`0–6 / 785` clips across Steps 2–5)
Per-video feature audit directly on `entities/*/features.csv` reveals **why `V25/V26` fails while `V18` (`Test`) hits `43–49%` recall**:
1. **85.0% (`667/785`) of Validation `Congestion` clips are `isolated_person` (`V25`: `327/396`, `V26`: `340/389`; mean `group_size = 1.15–1.26`).**
2. For `isolated_person`, `directional_coherence` is **hardcoded to `1.0`**, `spatial_dispersion` is **`0.0`**, and `density` is **`1 / bbox_area`** (carrying zero information about nearby pedestrians!). Thus `0.941` coherence on `V25/V26` is mostly an **artifact of `85%` solo tracks (`coherence=1.0`) + coherent queue motion** (`V26 speed = 80.90 px/s` vs `V18 speed = 37.34 px/s`).
3. A `160x160` RGB crop with `10%` padding around one pedestrian moving at `71–81 px/s` hides the surrounding crowded walkway both visually and numerically—making `V25/V26` Congestion virtually indistinguishable from `Neutral` in `0.24s` solo crops.

### C. Confirmed Numerical Feature Bugs (Training + Inference Together)
Audit of `export_annotated_entities.py:L637-690`, `predict_video.py:L362-422`, and `train_norm_stats.pt`:
- `crowd_cluster` (`-C`) and `isolated_person` (`-P`) compute:
  - `acceleration` in `px/s^2` (`divide by dt = df/25.0`), `direction` in `deg` (`[-180, 180]`), `direction_change` in wrapped `deg` (`[0, 180]`), `area_change` in `px^2/s`, `density_change` in `cnt/(px^2*s)`.
- **`small_group` (`-SG` dyads, ~19% of clips) has 6 unit/math mismatches in BOTH `export_annotated_entities.py` and `predict_video.py`:**
  1. `acceleration = spd - prev_spd` (missing `/ dt` and scalar instead of 2D vector norm; dyad `mean=-1.47, std=44.6` vs cluster `mean=3256.6, std=5918.1`).
  2. `direction = math.atan2(vy, vx)` (**radians `[-3.14, 3.14]`** instead of degrees `[-180, 180]`, squashed ~57× by `train_norm_stats` `std=84.61`).
  3. `direction_change = direction - prev_direction` (**unwrapped signed radians `[-6.23, 6.28]`** instead of `[0, 180]` wrapped degrees).
  4. `area_change` & `density_change` are **not divided by `dt`** (~25× off on consecutive frames).
  5. `velocity_dispersion` copies `std_individual_speed`, hiding counter-directional pairs (`v1 = -v2`).
  6. `spatial_dispersion = bw / 4.0` instead of foot-point RMS spread.
  *(Because training and inference share this bug, fixing it requires rebuilding entity numerical stats + retraining in a versioned v2 pipeline—never change `predict_video.py` alone for v1 checkpoints.)*

### D. Zero-Training Causal Modality Ablation (`N = 7,191` Validation)
Controlled forward passes with either modality zeroed proved:
- **Step 2 (`X3D-XS + Concat`):** Full Multimodal `Macro-F1 = 0.4039` (`FAR = 6.30%`), **Visual-Only (`num=0`) `Macro-F1 = 0.4132` (`FAR = 6.09%`, `Fight F1 = 0.3803`)**, `Numerical-Only (vis=0)` `Macro-F1 = 0.2538` (`Fight=0, Cong=0, Abn=0`). Without modality dropout, static concatenation slightly degraded `X3D-XS`!
- **Step 5 (`X3D-XS + Adaptive GMU + ModDrop 0.10`):** Full Multimodal `Macro-F1 = 0.3814` (`Fight F1 = 0.2532`), **`Visual-Only (num=0)` drops to `Macro-F1 = 0.3700` (`Fight F1 = 0.1840`, `FAR` rises to `12.90%`)**, `Numerical-Only (vis=0)` `Macro-F1 = 0.2397`. Adaptive GMU + Modality Dropout made the model genuinely rely on numerical kinematics (`+0.0692 Fight F1`), yet the numerical branch alone remains weak without dyad unit fixes and local neighborhood features.

### E. Optimization & `predict_video.py` Production Bugs
1. **Phase 2 Unfreezing Collapse:** Across Steps 1, 2, 3, 4, and 5, best validation Macro-F1 **always occurred in Phase 1 (Epoch 2 or 4)** while Phase 2 unfreezing (`blocks[0..3]`) degraded validation Macro-F1 in every single run.
2. **`predict_video.py` Bugs Found:**
   - `lines 634–639 & 852`: `min_span=16, step_frames=5` remain hardcoded for `fps_metadata` in `event_summary.json` and for the `observing` vs `insufficient_evidence` branch at line 852 even when `--temporal_config fps12p5_t4_step2` (`min_span=7, step=2`) is active.
   - `line 558`: banner prints `args.checkpoint` instead of `active_ckpt_path`.
   - `Step 5` (`tau=0.40`) lacks an exported `selected_calibration.json` compatible with `parse_calibration_file` (passing `operating_points.json` silently falls back to `tau=0.0`).
   - Window-by-window `batch_size=1` execution runs `X3D-XS` at `1.73–3.58 FPS` on GTX 1650 while using only `82–83 MB` VRAM (`<2.1%` of 4 GB).
3. **`V27` False Fights (`Test`):** `Step 5 (tau=0.40)` triggers `165` false `Fight` predictions on `V27` (`0` true Fights, `1743` clips) vs `54` in `Step 4 (tau=0.85)`, indicating sensitivity of `Fight` boundary logits without hard-negative mining or neighborhood context.

---

## 5. Ranked Next-Stage Research Plan (Controlled Single-Factor Sequence)

1. **Stage 6.0 (Zero-Risk Engineering Bugfix & Batched Inference Parity):** Fix `predict_video.py` (`cur_min_span` / `fps_metadata` / banner bug, export `experiments/step5_best_model/selected_calibration.json`, add batched per-frame GPU window inference with `batch_size=1` equivalence tests), run Step 5 (`tau=0.40`) on `V13, V26, V02` demos as the verified Stage-6 baseline.
2. **Stage 6.1 (Entity/Interval-Balanced Sampling + Longer Phase-1 Schedule, Compatible with v1 Features):** Eliminate ~77× entity over-sampling correlation by sampling balanced entities/intervals first (or capping windows/entity) and keeping `blocks[0..3]` frozen cleanly on a dev-val internal split of the 20 training videos + checking `7,191` Val (`Step 6A`).
3. **Stage 6.2 (Versioned Feature Schema v2 — Fix Dyad Units + Local Crowd Context for `isolated_person`):** Without breaking v1 checkpoints (`--feature_schema v1|v2`), create `v2` features from existing Stage-1 CSVs (`person_tracking.csv` + `person_motion_features.csv`) that: (a) unify dyad `acceleration`, `direction (deg)`, wrapped `direction_change`, `area_change`, `density_change`, and true 2D `velocity_dispersion`; and (b) replace hardcoded `0/1` defaults on `isolated_person` with **k-NN neighborhood crowd context** (`local_neighbor_count_120px`, `local_mean_speed`, `local_speed_ratio`, `local_coherence`, `local_spatial_density`) computable directly from frame detections (`Step 6B`).
4. **Stage 6.3 (Auxiliary Numerical Supervision + Calibration Verification):** Add auxiliary linear classification head loss on `h_num` (`L_total = L_fused + 0.3 * L_num`) during training so `NumericalEncoder` cannot atrophy, and evaluate proper temperature/prior calibration (ECE, Brier score, Macro-F1, FAR, BinRec) selected via training-video internal cross-validation + frozen Val (`7,191`) before **one** single confirmatory check on frozen Test (`7,187`) + separate expanded eval (`334` Val / `530` Test).
