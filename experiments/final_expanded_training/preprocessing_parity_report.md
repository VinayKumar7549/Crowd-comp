# Preprocessing & DataLoader Parity Report

**Date:** 2026-11-25 17:45:59
**Device:** cuda

## Tensor Dimensions Verification
- **Visual Tensor:** `[32, 4, 3, 160, 160]` (Expected `[B, 4, 3, 160, 160]`) — Value range `[0.000, 1.000]` (RGB in [0, 1]).
- **Numerical Tensor:** `[32, 4, 21]` (Expected `[B, 4, 21]`) — Normalized with training mean/std.
- **Observation Mask:** `[32, 4]` (Expected `[B, 4]`) — Float32 indicator (1.0 = observed, 0.0 = missing).
- **Labels:** `[32]` — Integers in `[0, 4]` (Neutral, Panic, Fight, Congestion, Abnormal).

## Train-Inference Parity
- **Visual Preprocessing:** Both `predict_video.py` and DataLoader use `cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)`, transpose to `(C, H, W)`, and divide by `255.0`.
- **ImageNet Normalization:** MobileNetV3-Small `VisualEncoder` applies ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]` internally.
- **Numerical Features:** Both pipelines load the identical 21 feature keys in exact order: `['centroid_x', 'centroid_y', 'velocity_x', 'velocity_y', 'speed', 'acceleration', 'direction', 'direction_change', 'bbox_width', 'bbox_height', 'bbox_area', 'density', 'spatial_dispersion', 'mean_distance_to_centroid', 'max_distance_to_centroid', 'mean_individual_speed', 'std_individual_speed', 'velocity_dispersion', 'directional_coherence', 'area_change', 'density_change']`.
- **NaN/Inf Guardrails:** `np.nan_to_num` safely handles missing measurements with zero-masking.
