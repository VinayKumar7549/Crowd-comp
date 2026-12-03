# Inference Reliability Investigation & Controlled Correction Report

**Project:** Crowd Behaviour Detection and Analysis Using Deep Neural Networks  
**Experiment Directory:** `experiments/final_inference_reliability/`  
**Locked Model Checkpoint:** `models/best_multimodal_balanced_fusion_fps5_t4_step5.pt` (unchanged; SHA256 `40e7be7db319e900...`)  
**Calibration File:** `experiments/balanced_fusion_v2/selected_calibration.json` ($\tau = 0.75$, `balanced_pool` prior; SHA256 `a0bfc732e4235c91...`)  
**Backup of Original Inference Script:** [`predict_video_backup.py`](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/experiments/final_inference_reliability/predict_video_backup.py)

---

## 1. Executive Summary of Confirmed Root Causes
Deep audit of [`inference_output/calibrated_smoke_test/run_20261124_214513/`](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/inference_output/calibrated_smoke_test/run_20261124_214513/) and raw-video inference preprocessing across Validation entities (`V02`) uncovered **four genuine engineering defects** in the original `predict_video.py` pipeline (none requiring retraining or model modification):

1. **Severe Training-vs-Inference Numerical & Visual Preprocessing Mismatch:**
   - Legacy `predict_video.py` looked up `feature_keys` (`velocity_x`, `speed`, `centroid_x`, `bbox_width`, etc.) directly inside raw Stage 1 CSVs (`cluster_spatiotemporal_features.csv` and `person_motion_features.csv`).
   - Because `cluster_spatiotemporal_features.csv` names cluster kinematics `cluster_velocity_x`, `cluster_speed`, `cluster_width`, etc., **9 / 21 features** were silently defaulted to `0.0` before Z-score normalization for `crowd_cluster`.
   - Because `cluster_spatiotemporal_features.csv` contains **no `small_group` rows**, **21 / 21 features** were silently defaulted to `0.0` for every `small_group` (e.g., producing `-1.63 sigma` to `-1.97 sigma` phantom shifts in density and directional coherence).
   - Because `person_motion_features.csv` omits `centroid_x/y`, `density`, `mean_individual_speed`, and `directional_coherence`, **12–13 / 21 features** were silently defaulted to `0.0` for every `isolated_person`.
   - Visual cropping also used `pad_frac=0.08` + `cv2.INTER_LINEAR` instead of training's `padding_ratio=0.10` + `cv2.INTER_AREA`.
2. **Whole-Lifetime Label Collapse & Future Backfilling:**
   - Legacy `predict_video.py` ran all windows across an entity trajectory, collapsed them via whole-lifetime majority vote + average confidence, and stamped one static label across `[first_frame .. last_frame]`—backfilling Frame 1 using future observations up to Frame 60.
3. **Off-By-One Sliding-Window Exclusion:**
   - Legacy `range(first_f, last_f - min_span + 1, step_frames)` missed valid boundary spans (`last_f - min_span + 2` in training manifest), dropping entities such as `V_INF-P018` (`first=45, last=60, span=16, 4/4 obs`).
4. **Uncalibrated Over-Alerting Without Temporal Smoothing or Uncertainty Abstention:**
   - Raw calibrated Softmax argmax (`Policy B`) produced a `15.32%` Neutral false-alarm rate on Validation (`18.90%` on Test), flagging low-margin ambiguous detections instead of outputting `Uncertain`.

---

## 2. Investigation of Legacy Video 3 Demonstration (`run_20261124_214513`)
Matching `V_INF-*` smoke-test entities (`frames 1–60` of Video 3) by frame-level IoU to `outputs/Frame/3/` and `final_dataset/annotation_segments.csv` established:
- Video 3 frames `1–60` contain **`0` `manual_verified` test clips**; all `32` overlapping annotation segments carry `status='weak_scene_label'` (`Neutral` from MATLAB scene vector `video03(1,1:550)=5`, contextual only).
- **Entity Audit (Legacy Smoke Test):**
  - `V_INF-C000` (spans `1..60`, matches `V03-C000` IoU sum `58.99/60`): Legacy `Abnormal (0.9761)`, `distinct=1` across all `60` frames.
  - `V_INF-P002` (spans `19..51`, matches `V03-P3972` IoU sum `31.0/31`): Legacy `Abnormal (0.9721)`, `distinct=1` across all `31` frames.
  - `V_INF-SG004` (spans `12..42`, matches `V03-SG004` IoU sum `25.99/26`): Legacy `Panic (0.6850)`, `distinct=1` across all `26` frames (corrupted by `21/21` zeroed numerical features).
  - `V_INF-SG005` (spans `19..52`, matches `V03-SG005` IoU sum `25.99/26`): Legacy `Panic (0.7067)`, `distinct=1` across all `26` frames (corrupted by `21/21` zeroed numerical features).
  - **`21 / 32` `insufficient_evidence` entities (`65.6%`):** `12` short mid-video tracklet fragments (`<16` fr), `4` disappeared early (`<16` fr), `4` still collecting/truncated near frame `58–60`, and `1` valid `16`-frame entity (`V_INF-P018`) dropped solely by the `+1` loop off-by-one bug.

---

## 3. Training vs Inference Input Parity Verification (`Validation V02`)
Measured directly on `6` `manual_verified` Validation clips from `V02` (two per entity type):

| Clip ID | Entity Type | True Label | Missing Keys (Legacy PV) | Num $L_\infty$ (Before $\to$ After) | Calib Logit $L_\infty$ (Before $\to$ After) | Pred: Offline Train vs Legacy PV vs Parity-Fixed PV |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `V02-C080` | `crowd_cluster` | Neutral | `9 / 21` | `5.9728 -> 0.000001` | `6.8038 -> 0.7180` | `Neutral (0.973)` \| `Neutral (0.961)` \| **`Neutral (0.980)`** |
| `V02-C087` | `crowd_cluster` | Abnormal | `9 / 21` | `6.8382 -> 0.000001` | `8.1864 -> 0.7818` | `Neutral (0.981)` \| **`Fight (0.863)`** \| **`Neutral (0.978)`** |
| `V02-SG122` | `small_group` | Neutral | `21 / 21` | `4.7517 -> 0.001999` | `5.2322 -> 0.6035` | `Neutral (1.000)` \| `Neutral (0.511)` \| **`Neutral (1.000)`** |
| `V02-SG145` | `small_group` | Abnormal | `21 / 21` | `5.5495 -> 0.003961` | `4.0866 -> 1.5161` | `Neutral (1.000)` \| `Neutral (0.973)` \| **`Neutral (1.000)`** |
| `V02-P2844` | `isolated_person` | Neutral | `12 / 21` | `7.9365 -> 0.003316` | `6.5442 -> 1.4426` | `Neutral (0.955)` \| **`Panic (0.997)`** \| **`Neutral (0.749)`** |
| `V02-P3157` | `isolated_person` | Abnormal | `13 / 21` | `6.1789 -> 0.004117` | `6.1195 -> 0.8559` | `Neutral (0.954)` \| **`Abnormal (0.655)`** \| **`Neutral (0.982)`** |

*(Residual post-fix `Num L_inf <= 0.0041` comes solely from `features.csv` `.4f` text formatting; residual `Vis L_inf` of `0.02–0.15` comes from JPEG Q=95 disk compression on offline patches vs uncompressed PNG source frames.)*

---

## 4. Validation Coverage & Window Recovery Audit (`V02, V13, V25, V26, V28`)
Across all `1,766` canonical entities tracked in the `5` Validation videos:
- **Entities with lifetime `span >= 16` frames:** **`774 / 1,766` (`43.83%`)** (`126/425` crowd clusters, `266/774` small groups, `382/567` isolated persons).
- **Legacy windowing (`last_f - 16 + 1`, `step=5`):** Classified `684 / 1,766` (`38.73%`).
- **Fixed step-5 (`last_f - 16 + 2`, `step=5`):** Classified `711 / 1,766` (`40.26%`, **`+27` recovered**).
- **Causal frame-by-frame anchor (`[t-15, t-10, t-5, t]`, `>=3/4` observed, no synthetic patches):** Classified **`735 / 1,766` (`41.62%`, `+51` legitimate entities recovered**—`100%` of span $\ge 16$ crowd clusters and `264/266` small groups; remaining `39` have genuine tracking gaps leaving $<3$ observations inside every `0.64 s` window).

---

## 5. Validation Decision-Policy & Temporal Consistency Comparison (`N = 2,543` Clips)
Full table in [`val_policy_comparison.csv`](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/experiments/final_inference_reliability/val_policy_comparison.csv) & [`val_temporal_delay_analysis.csv`](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/experiments/final_inference_reliability/val_temporal_delay_analysis.csv):

| Policy (Evaluated Strictly on Val `N = 2,543`) | Acc (%) | Macro-F1 | Neut FA (%) | Bin Det Rec (%) | Bin Det Prec (%) | Cov (%) | Unc (%) | Mean Onset Delay |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Policy A:** Unadjusted ($\tau=0.0$) | 69.88 | 0.3906 | 13.46 | 36.43 | 48.48 | 100.00 | 0.00 | 9.59 fr (`0.38s`) |
| **Policy B:** Calibrated ($\tau=0.75$) [Old Default] | 68.78 | 0.3861 | 15.32 | **38.11** | 46.38 | 100.00 | 0.00 | **8.43 fr (`0.34s`)** |
| **Policy C-Calib:** `C3_strict` ($p_1 \ge 0.75, \Delta p \ge 0.25$) | 68.11 | 0.3943 | 11.82 | 32.01 | 48.50 | 95.71 | 4.29 | — |
| **Policy C-Calib:** `C3_ultra` ($p_1 \ge 0.85, \Delta p \ge 0.35$) | 67.75 | **0.3972** | **9.80** | 28.66 | **50.40** | 93.35 | 6.65 | — |
| **Calib + 2-Win Consec (gap $\le 5$)** | 66.85 | 0.3681 | 9.86 | 23.02 | 44.81 | 91.94 | 8.06 | 25.53 fr (`1.02s`) |
| **Selected: Calib + EMA($0.4$) + Mod Gate ($0.65, m0.20$)** ★ | **69.13** | 0.3879 | **10.28** | 29.73 | **50.13** | **95.60** | 4.40 | 12.72 fr (`0.51s`) |
| *Alternative:* Unadj + EMA($0.4$) + Mod Gate ($0.65, m0.20$) | 69.76 | 0.3776 | **9.43** | 27.13 | 50.00 | 95.95 | 4.05 | 13.67 fr (`0.55s`) |

**Why Selected Operating Point ★ Was Chosen:**
- Cuts Neutral false alarms from **`15.32%` (`289`)** down to **`10.28%` (`194`, `-32.9%` relative)** while actually **improving** Validation `Macro-F1` (`0.3861 -> 0.3879`), `Accuracy` (`68.78% -> 69.13%`), and `Binary Precision` (`46.38% -> 50.13%`) at `95.60%` coverage.
- Smooths transient single-window flicker via within-entity causal EMA (`alpha=0.4`, gap reset $>15$ frames, stale expiry $>10$ frames) with only `0.51 s` mean detection delay (`46/90` abnormal segments detected vs `51/90` unsmoothed Policy B), avoiding the severe brief-event attrition of `2-Win Consec` (`40/45` brief segments missed and `>1.0 s` delay).

---

## 6. Longer Validation Demos & Video 3 Before-vs-After Results

| Run | Frames (FPS / Dur) | Entities | Entity Summary (Causal Reliable) | Throughput | Annotated MP4 |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **Val `V13`** (`200..550`, Neutral + Fight) | 351 (`14.04s`) | 118 | `Neutral: 43, Fight: 4, Abnormal: 2, insuf: 69` | `6.04 FPS` | [`val_V13.../annotated_behaviour_video.mp4`](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/experiments/final_inference_reliability/demos/val_V13_neutral_fight/run_20261125_012641/annotated_behaviour_video.mp4) |
| **Val `V02`** (`850..1270`, Abnormal + Panic) | 421 (`16.84s`) | 155 | `Neutral: 45, Abnormal: 9, Panic: 15, insuf: 86` | `6.57 FPS` | [`val_V02.../annotated_behaviour_video.mp4`](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/experiments/final_inference_reliability/demos/val_V02_abnormal_panic/run_20261125_012751/annotated_behaviour_video.mp4) |
| **Val `V26`** (`800..1250`, Neutral + Cong.) | 451 (`18.04s`) | 167 | `Neutral: 57, Abnormal: 1, Fight: 1, insuf: 108` | `5.43 FPS` | [`val_V26.../annotated_behaviour_video.mp4`](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/experiments/final_inference_reliability/demos/val_V26_neutral_congestion/run_20261125_012907/annotated_behaviour_video.mp4) |
| **Test `V03` After** (`1..60`, comparison only) | 60 (`2.40s`) | 32 | `Neutral: 9, Abnormal: 3, Panic: 0, insuf: 20` | `5.18 FPS` | [`v03_improved.../annotated_behaviour_video.mp4`](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/experiments/final_inference_reliability/demos/v03_improved_after/run_20261125_013041/annotated_behaviour_video.mp4) |
| **V03 Side-by-Side Comparison** | 60 (`2.40s`) | 32 | Before (`Neut:5, Abn:4, Panic:2, Insuf:21`) vs After (`Neut:9, Abn:3, Panic:0, Insuf:20`) | — | [`v03_before_vs_after_comparison.mp4`](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/experiments/final_inference_reliability/demos/v03_before_vs_after_comparison.mp4) |

*(Honest Remaining Limitations Visible in Output: `V03` still flags `V_INF-C000`, `V_INF-P002`, and `V_INF-P005` as `Abnormal` and temporarily `V_INF-C001` as `Fight` on frames 28–44 before returning to Neutral; `V26` misses stationary `Congestion` and logs 1 `Fight` and 1 `Abnormal` false positive. Over half of tracked canonical entities remain `insufficient_evidence` due to short ByteTrack/DBSCAN lifetimes `<16` frames.)*

---

## 7. Exact Reproducibility Command
```powershell
.\venv\Scripts\python.exe predict_video.py `
  --input "datasets/Frame/Frame/13" `
  --start_frame 200 `
  --max_frames 351 `
  --checkpoint "models/best_multimodal_balanced_fusion_fps5_t4_step5.pt" `
  --calibration "experiments/balanced_fusion_v2/selected_calibration.json" `
  --inference_mode causal_reliable `
  --output_dir "inference_output/final_reliable_demo" `
  --device cuda
```
*(Legacy retrospective behaviour remains preserved via `--inference_mode legacy`.)*
