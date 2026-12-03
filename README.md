# Crowd Behaviour Detection and Analysis Using Deep Neural Networks

An end-to-end multimodal surveillance video analytics system that detects and tracks individuals and crowd groupings, extracts spatiotemporal motion and spatial-density descriptors alongside RGB entity patches, and classifies crowd behaviours into five categories: **Neutral**, **Panic**, **Fight**, **Congestion**, and **Abnormal**.

---

## 1. Project Objective & Scope

The objective of this M.Tech research project is to recognize localized and group-level crowd behaviours directly from raw surveillance footage (`25 FPS`) using a unified two-stage pipeline:
1. **Stage 1 (Perception, Tracking & Grouping):** YOLOv8n person detection $\rightarrow$ ByteTrack multi-object tracking $\rightarrow$ Ground-plane foot-point DBSCAN clustering $\rightarrow$ Canonical entity construction (`isolated_person`, `small_group`, `crowd_cluster`) + 21 spatiotemporal features and $160 \times 160$ visual patches.
2. **Stage 2 (Multimodal Classification):** Synchronized 4-frame sequence modeling combining a **MobileNetV3-Small** visual encoder and a **21-feature Numerical MLP** via separate **mask-aware 1D temporal convolutions** and **masked temporal attention pooling**, fused via **384-dimensional feature concatenation** (`256` visual + `128` numerical) into a five-class classifier.

---

## 2. Architecture & Final Selected Model

- **Architecture Definition:** [`multimodal_network.py`](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/multimodal_network.py) (`CrowdMultimodalNetwork`, `1,500,775` trainable parameters).
- **Final Selected Model:** **Balanced Multimodal Fusion v2**
  - Checkpoint: [`models/best_multimodal_balanced_fusion_fps5_t4_step5.pt`](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/models/best_multimodal_balanced_fusion_fps5_t4_step5.pt)
  - Validation-Selected Logit Adjustment: [`experiments/balanced_fusion_v2/selected_calibration.json`](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/experiments/balanced_fusion_v2/selected_calibration.json) (`balanced_pool` prior, $\tau = 0.75$)
  - Feature Normalization Stats: [`final_dataset/train_norm_stats.pt`](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/final_dataset/train_norm_stats.pt) (fitted exclusively on training observations)
- **Temporal Sampling Policy (`fps5_t4_step5`):** 4 frames sampled every 5 source frames ($5\,\text{Hz}$, $0.64\,\text{s}$ span at `25 FPS`).

*(Note: A subsequent controlled fine-tuning refinement, `experiments/refined_fusion_v3/`, tested $\alpha = 0.70$ sampling but scored lower validation Macro-F1 (`0.3712` vs `0.3888`) and was rejected.)*

---

## 3. Environment & Hardware

- **Operating System:** Windows 64-bit
- **GPU:** NVIDIA GeForce GTX 1650 (4 GB VRAM)
- **Environment:** Python `3.11.9` (`.\venv\Scripts\python.exe`), PyTorch `2.5.1+cu121`, `torchvision==0.20.1+cu121`, `ultralytics==8.4.115`, `opencv-python==5.0.0.93`, `scikit-learn==1.9.0`.
- Full dependency lockfile: [`requirements.txt`](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/requirements.txt) and setup notes in [`docs/environment_setup.md`](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/docs/environment_setup.md).

---

## 4. Dataset, Provenance & Split Protocol

- **Active Supervised Dataset:** **30 videos** from the MED/surveillance frame corpus (`datasets/Frame/`). **Video 30 (`V30`) is permanently excluded** from supervised model training and evaluation due to invalid source MATLAB scene boundary truncation.
- **Video-Level Disjoint Split (`final_dataset/split_manifest.json`):**
  - **Training:** `20` videos (`42,706` total valid clips; `7,150`-clip balanced pool consisting of `2,700` diverse Neutral clips and all `4,450` minority clips). Training Neutral samples include approved `accepted_matlab_normal` scene annotations alongside `manual_verified` labels with explicit provenance tracking.
  - **Validation:** `5` videos (`2,543` strictly `manual_verified` clips).
  - **Test:** `5` videos (`V03, V12, V18, V27, V29`; `2,502` strictly `manual_verified` clips).

---

## 5. Final Evaluation Summary (Held-Out 2,502 Test Clips)

| Model Configuration | Accuracy | Macro-F1 | Weighted-F1 | Binary Non-Neutral Recall | Congestion Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Numerical-Only Baseline | 58.67% | 0.3030 | 0.6247 | 55.33% | 0.00% |
| Visual-Only Baseline | 67.83% | 0.3191 | 0.6887 | 46.32% | 13.64% |
| Original Multimodal Fusion | 77.42% | 0.2959 | 0.7154 | 17.83% | 6.82% |
| Balanced Fusion v2 (Uncalibrated) | 70.62% | 0.3541 | 0.7078 | 47.79% | 1.14% |
| **Balanced Fusion v2 (Calibrated, $\tau=0.75$)** | **69.42%** | **0.3587** | **0.7026** | **51.10%** | **2.27%** |

> **Critical Metric Distinction:** The reported **51.10%** metric is **binary non-Neutral detection recall** (fraction of true abnormal/non-Neutral clips flagged as any non-Neutral class rather than missed as Neutral), **NOT** five-class exact classification accuracy (**69.42%**). Because the original baseline test results were inspected prior to designing Balanced Fusion v2, the balanced test comparison represents an exploratory follow-up evaluation.

Full experiment history and metrics paths are indexed in [`docs/experiment_index.md`](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/docs/experiment_index.md).

---

## 6. Running Calibrated Video Inference

Run the end-to-end pipeline on a video file (`.mp4`, `.avi`) or ordered directory of 25 FPS frames:

```powershell
.\venv\Scripts\python.exe predict_video.py `
  --input "datasets/Frame/Frame/3" `
  --checkpoint "models/best_multimodal_balanced_fusion_fps5_t4_step5.pt" `
  --calibration "experiments/balanced_fusion_v2/selected_calibration.json" `
  --output_dir "inference_output/final_demo" `
  --device cuda
```

Outputs saved under a timestamped folder inside `--output_dir`: `annotated_behaviour_video.mp4`, `predictions.csv`, `event_summary.json`, and `stage1_pipeline/`. See [`docs/demo/DEMO_GUIDE.md`](file:///C:/Users/sayin/OneDrive/Desktop/Projects/Crowd%20comp/docs/demo/DEMO_GUIDE.md) for usage details.

---

## 7. Reproducibility Key Paths

- **Core Inference & Pipeline:** `predict_video.py`, `run_pipeline.py`, `build_annotation_dataset.py`, `multimodal_network.py`, `yolov8n.pt`
- **Dataset & Annotations:** `batch_pipeline_orchestrator.py`, `annotate_behaviour.py`, `apply_matlab_neutral_suggestions.py`, `generate_annotation_segments.py`, `export_annotated_entities.py`, `generate_supervised_clips_manifest.py`, `final_dataset/`, `entities/`, `outputs/Frame/`
- **Training & Evaluation:** `train_multimodal.py`, `balanced_sampler.py`, `evaluate_multimodal.py`, `models/`, `results/`, `experiments/balanced_fusion_v2/`, `experiments/refined_fusion_v3/`, `scratch/evaluate_logit_adjustment.py`, `scratch/evaluate_test_comparison.py`

---

## 8. Known Limitations

1. **Short Temporal Window:** The `fps5_t4_step5` window spans only $0.64\,\text{s}$ (16 frames at 25 FPS), making slow or stationary group phenomena (notably **Congestion**) difficult to separate from normal standing pedestrians.
2. **Track Fragmentation:** ByteTrack tracklets shorter than 16 frames cannot form valid 4-frame temporal sequences and are reported as `insufficient_evidence`.
3. **Rare Classes & Single-Video Test Coverage:** `Congestion` recall on test remains **2.27%** (`2/88`), and both `Fight` (`64` clips in `V12`) and `Congestion` (`88` clips in `V18`) come from a single test video each (correlated sliding windows rather than independent events).
4. **False-Alarm Trade-Off:** Calibration raises `Binary Non-Neutral Recall` to `51.10%`, but increases the Neutral false-alarm rate to `18.90%` (`370 / 1,958` Neutral test clips).
5. **Frame-Rate Assumption:** Detection, tracking, and windowing were benchmarked strictly at **25 FPS**. This system is an academic research prototype and should not be claimed as production-ready without domain adaptation and expanded multi-camera testing.
