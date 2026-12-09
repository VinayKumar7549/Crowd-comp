# REFINED NEXT-STAGE IMPLEMENTATION PROMPT (STAGE 6: INFERENCE FIXES, ENTITY SAMPLING, FEATURE SCHEMA V2 & CALIBRATION)

Paste this entire self-contained prompt into a new Antigravity chat to execute the next stage cleanly on branch `exp/next-stage-audit-and-improvement`.

---

```markdown
# STAGE 6 IMPLEMENTATION: PRODUCTION FIXES, ENTITY-BALANCED SAMPLING, FEATURE SCHEMA V2 & CONTROLLED CALIBRATION

You are taking over the M.Tech research project **"Crowd Behaviour Detection and Analysis Using Deep Neural Networks"** at a verified checkpoint state.
Read `docs/audit/PROJECT_STATE_AND_ROOT_CAUSE_AUDIT.md` in full before editing any files.

## 1. VERIFIED WORKSPACE, ENVIRONMENT & GIT BASELINE
- **Project Root:** `C:\Users\sayin\OneDrive\Desktop\Projects\Crowd comp`
- **Python Environment:** `.\venv\Scripts\python.exe` (Python 3.11.9, `torch==2.5.1+cu121`, `torchvision==0.20.1+cu121`, `pytorchvideo==0.1.5`, `ultralytics==8.4.115`, `opencv-python==5.0.0.93`, `scikit-learn==1.9.0`, GPU: NVIDIA GeForce GTX 1650 4 GB VRAM).
  - *Sandbox Note:* When running scripts touching Ultralytics inside sandboxed PowerShell, set `$env:YOLO_CONFIG_DIR` inside the workspace (`scratch\ultralytics`) to avoid `AppData\Roaming\Ultralytics\settings.json` permission errors.
- **Verified Git State:**
  - Remote `origin`: `https://github.com/VinayKumar7549/Crowd-comp.git`
  - Clean `main` backup commit: `97544bc046b0889ada5b2e2eb4ae30bb364cde65` (`Preserve working Steps 1-5 crowd behaviour recognition framework`)
  - **Current Active Experiment Branch:** `exp/next-stage-audit-and-improvement` (verify via `git branch --show-current` before starting; NEVER push to `main` or force-push).

## 2. CURRENT VERIFIED MODELS, BENCHMARKS & FROZEN PARTITIONS
- **Whole-Video Disjoint Split (30 Active MED Videos, 25 FPS, Video 30 Excluded):**
  - Train (20): `V01, V04, V05, V06, V07, V08, V09, V10, V11, V14, V15, V16, V17, V19, V20, V21, V22, V23, V24, V31` (`124,664` valid `fps12p5_t4_step2` clips; Step 1–5 balanced pool `25,000` clips, `K=5,000`/class).
  - Frozen Validation (5): `V02, V13, V25, V26, V28` (`7,191` historical clips + `334` expanded-only clips).
  - Frozen Test (5): `V03, V12, V18, V27, V29` (`7,187` historical clips + `530` expanded-only clips).
- **Selected Current Best Standalone Checkpoint (`Step 5`):**
  - `experiments/step5_best_model/best_checkpoint.pt` (SHA256 `164392E6D7022FD6F4662072BD67B8D2DDEDF464F4F2DBC58EA466BCC62B2598`)
  - Architecture: `CrowdMultimodalStep5` (`experiments/step5_best_model/model_step5.py`), `3,796,122` params (`X3D-XS` 256-D Kinetics-400 + `NumericalEncoder` 21->128-D + `AdaptiveMultimodalFusionStep4` with `modality_drop_p=0.10`, `head_dropout=0.30`, `FocalLoss gamma=1.5`).
  - Raw (`tau=0.0`): Val `70.94%` Acc / `0.3814` MF1 / `11.39%` FAR | Test `70.04%` Acc / `0.4837` MF1 / `20.84%` FAR / `57.37%` BinRec.
  - High-Prec (`logits + 0.40 * log(val_prior)`): Val `75.41%` Acc / `0.4292` MF1 / `4.39%` FAR | Test `77.92%` Acc / `0.5118` MF1 / `0.7575` WF1 / `8.83%` FAR / `43.70%` BinRec / `58.68%` BinPrec.
- **Historical & Prior Checkpoints (Preserve Untouched):**
  - `Candidate B`: `experiments/final_expanded_training/candidate_b_checkpoint.pt` (`CF33CE79...`, `1,500,775` params, Test `67.40%` Acc / `0.4145` MF1 / `22.54%` FAR).
  - `Step 2`: `experiments/step2_3dcnn_backbone/best_checkpoint.pt` (`FA7F3AAE...`, Test raw `0.4934` MF1, `tau=0.62` `0.5031` MF1).
  - `Step 4`: `experiments/step4_generalization_fix/best_checkpoint.pt` (`3D793F9E...`, Test `tau=0.85` `80.02%` Acc / `0.4978` MF1 / `4.96%` FAR; `0.5*Step2 + 0.5*Step4` @ `tau=0.98` reaches Test `80.08%` Acc / `0.5170` MF1 / `5.39%` FAR).

## 3. EVIDENCE-BASED BUGS & ROOT CAUSES TO ADDRESS
1. **`predict_video.py` Production Bugs & Speed Bottleneck:**
   - **Temporal Config Metadata Bug:** Lines `634-639` hardcode `step_frames=5, min_span=16` even when `--temporal_config fps12p5_t4_step2` (`step=2, min_span=7`). Line `852` (`if elapsed_span < min_span:`) mistakenly checks `min_span=16` instead of `cur_min_span=7`, and `event_summary.json["fps_metadata"]` records wrong `5/16` values.
   - **Banner Bug:** Line `558` prints `args.checkpoint` before resolving `--fast_checkpoint` (`active_ckpt_path`).
   - **Missing Step 5 Calibration Artifact:** `experiments/step5_best_model/operating_points.json` uses nested keys and is silently ignored by `parse_calibration_file()`, reverting Step 5 video inference to `tau=0.0`.
   - **Inference Throughput:** `predict_video.py` evaluates `model(...)` one window at a time (`batch_size=1`), restricting X3D-XS to `1.73–3.58 FPS` while using only `82–83 MB` of `4,096 MB` VRAM.
2. **Entity Sampling Over-Correlation & Phase 2 Collapse:**
   - `Congestion` has only `65` unique training entities (`81%` from `V19/V20`) repeated ~77 clips/entity to `5,000`; Phase 2 full unfreezing degraded Val Macro-F1 in **all 5 prior runs**.
3. **`small_group` (`-SG`) Unit Mismatch & `isolated_person` (`-P`) Context Blindness (CRITICAL PARITY CONSTRAINT):**
   - In BOTH `export_annotated_entities.py:L677-690` and `predict_video.py:L390-421`, dyads compute `acceleration` without `/dt`, `direction` in radians `[-pi, pi]` (vs. degrees `[-180, 180]` for clusters/persons), unwrapped `direction_change` in radians, `area_change`/`density_change` without `/dt`, and `velocity_dispersion = std_individual_speed`.
   - `isolated_person` accounts for `74.4%` (`5,348/7,191`) of Val and `85.0%` (`667/785`) of Val `Congestion` (`V25/V26`), yet hardcodes `spatial_dispersion=0`, `directional_coherence=1.0`, and `density = 1/bbox_area` with zero neighboring-crowd visibility—causing `0–6 / 785` Val `Congestion` recall even when Test `Congestion` (`V18`) reaches `0.598` F1.
   - Zero-training modality ablation proved `Step 2` ignores numerical features (`Visual-Only Macro-F1 0.4132 > Multimodal 0.4039`), and even in `Step 5` (`Visual-Only` drops `0.3814 -> 0.3700`), `Numerical-Only` scores `0.000` F1 on Fight/Congestion/Abnormal.

## 4. STRICT EXPERIMENTAL & COMPATIBILITY RULES
- **DO NOT** overwrite `FINAL_ACADEMIC_SUBMISSION/`, `experiments/final_expanded_training/`, `experiments/step1*..step5*/`, `final_dataset/train_norm_stats.pt`, or `multimodal_network.py`.
- **DO NOT** break v1 checkpoint parity: if implementing corrected dyad formulas or neighborhood features (`feature_schema_v2`), **keep v1 feature extraction 100% intact for v1 checkpoints** (`Candidate B`, `Steps 1–5`) and gate all new features behind an explicit `--feature_schema v1|v2` + `ckpt["feature_schema"]` metadata check!
- **STRICT SPLIT HYGIENE:** Never tune thresholds, priors, or hyperparameters on Test (`7,187` clips). Keep frozen Test (`7,187`) for **one** final confirmatory check after selecting winning Stage 6 models using Validation (`7,191`) and an **internal training-only 4-video dev-val split** (e.g., holding out 4 train videos covering Panic+Fight+Congestion+Abnormal).
- Report BOTH raw (`tau=0.0`) and adjusted metrics, plus **ECE / Brier score**, per-class P/R/F1, Confusion Matrices, Macro-F1, Weighted-F1, FAR, BinRec, BinPrec, and per-video breakdown.

---

## 5. PHASED IMPLEMENTATION PLAN (CONTROLLED ONE-FACTOR EXPERIMENTS)

### Phase 6A — Zero-Risk Inference Fixes, Step 5 Calibration JSON & Batched GPU Inference
**Files to create/edit:**
- Export `experiments/step5_best_model/selected_calibration.json` (`selected_tau = 0.40`, `val_empirical_prior`, `adjustment_sign = "add"`, `class_names`) in exact `parse_calibration_file()` schema.
- Update `predict_video.py`:
  1. Fix line `558` to print resolved `active_ckpt_path` and `--feature_schema` (`v1`/`v2`).
  2. Fix lines `634-639`, `852`, and `fps_metadata` so `fps12p5_t4_step2` uses `cur_min_span = 7, step_frames = 2` everywhere.
  3. Implement **batched per-frame / chunked GPU window evaluation** (batch size `32`–`64` windows with `torch.amp.autocast` for X3D-XS) while producing **identical logits/predictions** (`max |diff| < 1e-3`) to sequential execution.
- **Regression Test:** Run an automated parity test on `Step 5` (`V13_fight` 50 frames) confirming sequential vs. batched predictions match, and run full 200-frame demos (`V13`, `V26`, `V02`) with Step 5 (`tau=0.40`) saved to `outputs/demos_step5_calibrated/`. Report end-to-end FPS speedup and VRAM.

### Phase 6B — Entity/Interval-Balanced Sampling & Clean Phase-1 Convergence (`experiments/step6b_entity_sampling/`)
**Single Principal Change (v1 Features Fixed):**
- Keep `CrowdMultimodalStep5` (`X3D-XS + Adaptive GMU + FocalLoss`) and `v1` features fixed so we isolate sampling & training dynamics.
- Build an entity-aware training dataset (`max_windows_per_entity_per_epoch` or entity-first uniform sampling over unique `(entity_id, label)` spans, capping over-represented static tracks and mining **hard Negative Neutral** windows from training videos only) + keep `blocks[0..3]` frozen cleanly for 5–6 epochs (only unfreeze `blocks[4]` + test whether skipping Phase 2 full unfreezing prevents validation collapse).
- Validate using an **internal 4-video train-dev fold** + Frozen Val (`7,191`). Acceptance: must beat Step 5 raw/HP Validation Macro-F1 (`0.3814 / 0.4292`) without raising FAR > `8%`. Rollback: retain Step 5 weights if Phase 6B underperforms on Val.

### Phase 6C — Versioned Feature Schema V2: Fix Dyad Units + Local Neighborhood Context (`experiments/step6c_feature_v2/`)
**Single Principal Change (Migrated Clean Schema):**
- Create `experiments/step6c_feature_v2/build_v2_features.py` (do NOT overwrite `final_dataset/train_norm_stats.pt` or `entities/*/features.csv`—store cached v2 features or compute deterministically from `entities/*/features.csv` + `stage1_pipeline/person_tracking.csv` / `person_motion_features.csv` + video-level `train_norm_stats_v2.pt` fitted on the 20 training videos ONLY!).
- **Mathematical V2 Fixes:**
  1. Fix `small_group` (`N=2`) unit mismatches: convert `direction` to `degrees` (`[-180, 180]`), `direction_change` to wrapped `[0, 180]` deg, divide `acceleration` (vector `||v_t - v_{t-1}||/dt`), `area_change`, and `density_change` by `dt = df / 25.0`, and compute true 2D vector `velocity_dispersion`.
  2. Add **5 Local Neighborhood Context Features (`21 -> 26` dims)** computed per observation `(frame, entity)` from Stage-1 foot points within radius `R = 120 px` around the entity's centroid (available for ALL 3 tiers including `isolated_person`!):
     - `local_neighbor_count`: count of other tracked persons within `120 px` (`0` if truly isolated).
     - `local_crowd_density`: `(1 + local_neighbor_count) / (pi * 120^2)` scaled cleanly (`* 1e4`).
     - `local_mean_speed`: mean speed (`px/s`) of neighbors + entity.
     - `local_speed_ratio`: `entity_speed / max(1.0, local_mean_speed)` (flags counter-speed anomalies vs surrounding stagnation).
     - `local_directional_coherence`: Vicsek polar order across entity + neighbors within `120 px` (bounded `[0, 1]`; breaks hardcoded `1.0` for `isolated_person` in chaotic scenes!).
- Implement identical `v2` extraction helper shared by BOTH offline evaluation and `predict_video.py --feature_schema v2` (assert numerical vector parity `< 1e-5` between dataset loader and `predict_video.py`!).
- Add **auxiliary numerical loss** (`L = L_focal_fused + 0.30 * L_focal_num_head`) so `NumericalEncoder` learns strong standalone discrimination (`target: Num-Only Macro-F1 > 0.33` on Val, rescuing Fight/Congestion/Abnormal!).
- **Acceptance & Rollback:** Compare against Step 5 & Phase 6B strictly on Validation (`7,191`, specifically checking `isolated_person` & `small_group` Macro-F1 and `V25/V26` Congestion recall). If v2 improves Val Macro-F1 and Num-Only F1, keep v2; otherwise log as a negative result and roll back to v1.

### Phase 6D — Controlled Calibration, Probability Reliability & Single Confirmatory Evaluation
- On Validation (`7,191`) ONLY (comparing against dev-val stability): evaluate Temperature Scaling + Prior Shift (`logits / T + tau * log(prior)`), compute **ECE (Expected Calibration Error)** and **Brier Score** alongside Macro-F1, FAR, BinRec, BinPrec.
- Perform **ONE** locked evaluation on Frozen Test (`7,187`) + separate reporting on Expanded-Only (`334` Val / `530` Test, never mixed with historical counts!).
- Compare final Stage 6 champion vs. Candidate B and Step 5, and update `predict_video.py` defaults/demos (`V13, V26, V02`) ONLY if Stage 6 beats Step 5 cleanly on Validation.

## 6. FINAL DELIVERABLES REQUIRED
Save everything cleanly under `experiments/stage6_summary/` (leaving `main` and `FINAL_ACADEMIC_SUBMISSION/` untouched):
1. `docs/audit/STAGE6_VERIFICATION_REPORT.md` with per-step Validation + final Test metrics, Confusion Matrices, ECE/Brier scores, Numerical-Only & Visual-Only causal ablation confirming numerical branch gain, parity test proof (`train` vs `predict_video.py`), and batched inference FPS benchmarks.
2. Verified causal demo outputs for the winning checkpoint in `outputs/demos_stage6/`.
3. Commit all clean code & summary JSONs/MDs onto branch `exp/next-stage-audit-and-improvement` (never touching `main` without user confirmation).
```
