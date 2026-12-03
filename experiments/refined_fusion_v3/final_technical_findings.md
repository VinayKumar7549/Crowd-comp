# Experiment V3 — Controlled Fine-Tuning with Reduced Sampler Aggressiveness ($\alpha = 0.70$)

## Experimental Setup
- **Starting Checkpoint:** `models/best_multimodal_balanced_fusion_fps5_t4_step5.pt` (`SHA256: 40e7be7db319e9003ab8ab54a0428674225a1eacaeacff5e1af87544414ece76`)
- **Architecture:** Unchanged `CrowdMultimodalNetwork` (`multimodal_network.py`, `1,500,775` trainable parameters, MobileNetV3-Small + 21-feature MLP + 1D temporal conv + masked attention + concatenation fusion)
- **Dataset & Split:** Exact 20/5/5 video-level split (`split_manifest.json`, Video 30 excluded), 7,150-clip balanced training pool (`selected_train_samples.csv`), 2,543 manually verified validation clips
- **Sampler Change:** `WeightedRandomSampler` exponent reduced from $\alpha = 1.00$ to $\alpha = 0.70$
- **Optimization:** Fresh `AdamW(weight_decay=1e-2)` with differential learning rates: `1e-5` on `visual_branch.features` (unfrozen) and `4e-5` on numerical, temporal, and fusion head; `CosineAnnealingLR(T_max=8, eta_min=1e-6)`; standard unweighted `CrossEntropyLoss`; AMP enabled; batch size 16; early stopping patience 4

## Sampler Exposure Shift ($\alpha = 1.0 \to \alpha = 0.70$)
- **Expected per-epoch class shares:** Neutral `25.50%` (1,823.5), Panic `21.83%` (1,560.7), Fight `18.09%` (1,293.8), Congestion `12.17%` (869.9), Abnormal `22.41%` (1,602.2).
- **Congestion repetition reduction:** Expected Congestion draws dropped from `1,430/epoch` (6.24×/clip/epoch) to `869.9/epoch` (3.80×/clip/epoch); in an 8-epoch simulation (`sampler_simulation_alpha07.json`), mean Congestion repetitions over 8 epochs are `30.41` (`[min=18, max=47]`) vs `93.1` (`[min=68, max=128]`) over 15 epochs at $\alpha = 1.0$. Overall pool coverage after 8 simulated epochs is `7,139 / 7,150` (`99.85%`), with `100.0%` coverage for Congestion, Fight, and Abnormal.

## Fine-Tuning Results (Validation Set, $N = 2,543$)
- **Best Epoch:** Epoch 2 (`early stopping` triggered at Epoch 6 after 4 non-improving epochs).
- **Overfitting Trajectory:** Training accuracy rose from `97.66%` (Ep 1) to `99.03%` (Ep 4) while validation loss climbed monotonically from `2.9115` (Ep 0 / v2 Ep 13) to `2.9535` (Ep 1) $\to$ `3.0045` (Ep 2) $\to$ `3.4207` (Ep 6).
- **Direct Validation Comparison (All Precisions Matched):**
  - **Baseline Balanced Fusion v2 (AMP Unadjusted):** `Acc = 69.72%`, **`Macro-F1 = 0.3858`**, `FA = 13.67%` (`258/1887`)
  - **Baseline Balanced Fusion v2 (AMP Calibrated, `balanced_pool`, $\tau=0.75$):** `Acc = 68.97%`, **`Macro-F1 = 0.3888`**, `FA = 15.16%` (`286/1887`), `Minority Mean Recall = 30.29%`
  - **Baseline Balanced Fusion v2 (FP32 Unadjusted, matching inference precision):** `Acc = 69.88%`, **`Macro-F1 = 0.3906`**, `FA = 13.46%` (`254/1887`)
  - **Baseline Balanced Fusion v2 (FP32 Calibrated, $\tau=0.75$):** `Acc = 68.78%`, **`Macro-F1 = 0.3861`**, `FA = 15.32%` (`289/1887`)
  - **Refined Balanced Fusion v3 (Epoch 2, FP32 Unadjusted):** `Acc = 68.62%`, **`Macro-F1 = 0.3627`**, `FA = 14.36%` (`271/1887`)
  - **Refined Balanced Fusion v3 (Epoch 2, FP32 Calibrated, `balanced_pool`, $\tau=0.75$):** `Acc = 67.87%`, **`Macro-F1 = 0.3712`**, `FA = 15.95%` (`301/1887`), `Minority Mean Recall = 29.95%`
  - **Refined Balanced Fusion v3 (Epoch 2, AMP Calibrated, `effective_sampler_alpha07`, $\tau=1.00$):** `Acc = 68.34%`, **`Macro-F1 = 0.3700`**, `FA = 15.16%` (`286/1887`)

## Per-Class Validation Shifts (Refined v3 FP32 Calibrated vs Baseline v2 AMP Calibrated)
- **Panic Recall:** `76.47%` vs `72.55%` (+3.92 pp), **but Panic Precision fell from `61.67%` to `47.85%`** (Panic F1 fell `0.6667` $\to$ `0.5887`).
- **Fight Recall:** `21.95%` (9/41) vs `19.51%` (8/41) (+1 clip); Fight F1 rose `0.1509` $\to$ `0.2022`.
- **Congestion Recall:** `6.47%` (18/278) vs `6.12%` (17/278) (+1 clip); Congestion Precision fell `80.95%` $\to$ `72.00%` (F1 `0.1188` vs `0.1137` — negligible difference).
- **Abnormal Recall:** Dropped sharply from **`22.98%`** (54/235) down to **`14.89%`** (35/235) (Abnormal F1 fell `0.1895` $\to$ `0.1346`).
- **Neutral False Alarms:** Increased from `15.16%` (`286/1887`) to `15.95%` (`301/1887`).
- **Binary Non-Neutral Detection Recall:** Dropped from `38.87%` to `33.54%`.

## Decision
**KEEP EXISTING BALANCED FUSION** (`models/best_multimodal_balanced_fusion_fps5_t4_step5.pt` + `experiments/balanced_fusion_v2/selected_calibration.json`).  
Consistent with the locked validation protocol, no test evaluation or inference modification was performed for the rejected refined checkpoint.
