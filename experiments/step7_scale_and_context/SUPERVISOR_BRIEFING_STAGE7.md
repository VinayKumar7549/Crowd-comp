# Supervisor Technical Briefing — Stage 7 Investigation & Final Model Recommendation

**Project:** Crowd Behaviour Detection and Analysis Using Deep Neural Networks  
**Prepared from:** Frozen Validation (`N=7,191`), Locked Confirmatory Test (`N=7,187`), and Controlled GTX 1650 Experiments (`experiments/step7_scale_and_context/`)

---

## Direct Answers to the 8 Core Research Questions

### 1. Does expanding balanced training from `4k`/`5k` per class to `10,000` per class improve generalization?
**No — expanding to `10,000` clips per class consistently degraded validation and test generalization under both matched-update (`3 epochs = 4,689 updates`) and full-epoch (`6 epochs = 9,378 updates`) protocols:**
- On Frozen Validation (`N=7,191`): Raw Macro-F1 dropped from **`0.4048` (`5k x 6ep`)** to **`0.3616` (`10k x 3ep`)** and **`0.3706` (`10k x 6ep`)**; Calibrated High-Precision Macro-F1 dropped from **`0.4335` (`5k`)** / **`0.4354` (`4k`)** to **`0.4122` (`10k x 3ep`)** and **`0.4202` (`10k x 6ep`)**.
- On Confirmatory Test (`N=7,187`): High-Precision Macro-F1 dropped from **`0.5112` (`4k`)** / **`0.5076` (`5k`)** to **`0.4959` (`10k x 3ep`)** and **`0.4610` (`10k x 6ep`, where `Fight` F1 collapsed to `0.2980`)**.
- **Mechanism:** `Congestion` only contains **`778` valid training clips across `65` entities (`6` videos)**. Under `max_per_entity=12`, `10,000`/class draws **`9,509` duplicated/jittered replacement samples per epoch (`13.02x` mean, `148x` single-epoch max, `884x` 6-epoch cumulative max)**, accelerating memorization (`Train Loss -> 0.0580`, `Val Loss -> 1.4942`) without adding real scene diversity.

### 2. Was Phase 6B actually a `5,000`-per-class baseline?
**No.** Code inspection of `experiments/step6b_entity_sampling/run_step6b_experiment.py` confirmed that Phase 6B trained at **`target_k = 4,000`/class** (`20,000` clips/epoch, `3,750` optimizer updates). Stage 7 added the exact **`5,000`/class control (`exp_k5000_ep6`, `25,000` clips/epoch, `4,692` updates)**, which outperformed `4,000`/class on raw validation (`74.19%` Acc / `0.4048` MF1 / `5.67%` FAR vs `72.05%` / `0.3849` / `9.02%`) and probability calibration (`ECE 0.0445`, `Brier 0.4152` vs `0.0505`, `0.4402`).

### 3. Why did Validation `Congestion` recall sit at `0/785` (`0%`) while Test `Congestion` succeeded?
Three concrete root causes verified in [phase5_congestion_root_cause_audit.json](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/experiments/step7_scale_and_context/phase5_congestion_root_cause_audit.json):
1. **85.0% Isolated-Person Composition (`667/785` clips):** In `V25` and `V26`, most `Congestion` clips are single-person tracks cropped at `1.08x`, filling ~40–50% of the patch with black pillarbox bars and hiding all neighboring pedestrians.
2. **Degenerate Single-Person Numerical Features:** For `isolated_person`, `group_size=1.0`, `directional_coherence=1.0`, `std_individual_speed=0.0`, and `density = 1/bbox_area` — making Val `Congestion` (`0.000145`) *less dense numerically* than Val `Neutral` in the exact same `V25/V26` scenes (`0.000241`).
3. **Cross-Scene Semantic Shift:** Training `Congestion` (`81%` from `V19/V20`, plus `V10/V11`) and Test `Congestion` (`V18`, `mean speed 39.5 px/s`) depict dense slow/stationary gathering clusters, whereas Validation `Congestion` (`V25/V26`) depicts fast unidirectional protest marching (`mean speed 70.7–105.3 px/s`, `coherence 0.94`).

### 4. Did expanding visual context (`1.75x` square crop) solve what tight crops missed?
**Substantially on Test `Congestion` (`V18`) and overall Validation Macro-F1 / Fight / Calibration, though `V25/V26` semantic shift remains a dataset boundary:**
- Replacing black-letterboxed `1.08x` crops with `1.75x` square crops (`exp_context_crop_175`, identical `5k/class` schedule & architecture) produced:
  - **Highest Raw Val Macro-F1 (`0.4137`)**, **best High-Precision Val calibration (`ECE = 0.0368`, `Brier = 0.3936`)**, **highest HP Val `Fight` F1 (`0.4484`)** and **HP Binary Threat Recall (`21.53%` at `3.65%` FAR)**.
  - **Highest Confirmatory Test Macro-F1 (`0.5329`)**, lifting **`Test Congestion F1` from `0.4332` (`Phase 6B`) / `0.3869` (`5k tight`) to `0.6691` (`81.53%` raw recall)** and **Binary Threat Recall from `30.84%` to `40.14%`**.
  - On `V25/V26` (`Val Congestion`), recall remained low (`0.38%–1.40%`) because two static-gathering training scenes (`V19/V20`) cannot define fast street marching as `Congestion`.

### 5. Is our Multimodal DNN genuinely beneficial vs. single-modality baselines?
**Yes — specifically for calibrated fusion and cross-class disambiguation, with distinct class roles:**
- **Independent Numerical Probe / Net (`81k` params):** Strongly separates **`Panic` (`OvR ROC-AUC = 0.9026`, calibrated `F1 = 0.7283` at `88.9%` precision)**, provides noisy ranking for `Fight` (`AUC = 0.8154`, but `0.0000` F1 at `FAR<=8%`), and carries near-random standalone signal for `Congestion` (`AUC = 0.5783`) and `Abnormal` (`AUC = 0.5761`).
- **Visual Branch (`X3D-XS`):** Drives `Fight` (`0.4444` F1) and scene-level `Congestion` (`0.6691` Test F1 at `1.75x`).
- **Joint Calibrated Multimodal Fusion (`exp_context_crop_175`):** In High-Precision mode, full multimodal (`0.4353` Val MF1, `Abnormal F1 = 0.1223`, `Fight F1 = 0.4484`) beats Visual-Only zeroed (`0.4264` MF1, `Abnormal F1 = 0.0581`) and Numerical-Only zeroed (`0.2730` MF1), while Adaptive GMU gates dynamically allocate higher numerical weight to `Panic` (`0.388–0.628`) than `Fight` (`0.145–0.365`).

### 6. Are probabilities actually calibrated (not merely shifted for argmax)?
**Yes.** Temperature scaling (`T=1.668` for `exp_context_crop_175`, `T=2.168` for `exp_k5000_ep6`) fitted strictly on Validation lowered 15-bin ECE from `0.1009–0.1879` (raw Focal logits) down to **`0.0368`** (`exp_context_crop_175` HP) and **`0.0445`** (`exp_k5000_ep6` Temp-only), with Brier scores improving from `0.450–0.479` down to **`0.3936`** (Val) and **`0.3207–0.3369`** (Test).

### 7. What operating modes are supported without retraining?
All calibrated checkpoints support three Validation-locked operating modes via `(T, tau)` plus Policy C hysteresis:
- **High-Precision (Recommended Deployment):** `exp_context_crop_175` (`T=1.668, tau=+0.32`: Val FAR `3.65%`, Test MF1 `0.5329`, BinRec `40.14%`) or tight-crop `exp_k5000_ep6` (`T=2.168, tau=+0.36`: Val FAR `1.80%`, `Panic` F1 `0.8073`, Test MF1 `0.5076`).
- **Balanced (`6–15%` Val FAR):** `exp_context_crop_175` (`tau=-0.02`: Val MF1 `0.4125`, BinRec `37.50%`) or `exp_k5000_ep6` (`tau=-0.04`: Val FAR `6.37%`, BinRec `27.99%`).
- **High-Sensitivity (`FAR <= 25%`):** `exp_context_crop_175` (`tau=-0.20`: Val BinRec `49.32%`, `Fight` F1 `0.3548`; Test BinRec `66.79%`).

### 8. Final Recommendation: Which model should be frozen for the M.Tech thesis & deployment?
1. **Primary Stage 7 Champion — `exp_context_crop_175` (`experiments/step7_scale_and_context/exp_context_crop_175/best_checkpoint.pt`):** Best overall Raw Val MF1 (`0.4137`), best HP calibration (`ECE 0.0368`), best Val `Fight` (`0.4484`) & `Abnormal` (`0.1223`), highest Confirmatory Test Macro-F1 (**`0.5329`** vs `0.4145` Candidate B and `0.5112` Phase 6B), highest Test `Congestion` F1 (**`0.6691`**), and clean `6.30–7.94 FPS` end-to-end video inference in `predict_video.py`.
2. **Tight-Crop Baseline Reference — `exp_k5000_ep6`:** Retained as the validated `5,000`/class tight-crop optimal point (`74.19%` raw Acc, `0.4048` raw MF1, `1.80%` HP Val FAR, `0.8073` Val `Panic` F1) when `1.08x` legacy patches are required.
