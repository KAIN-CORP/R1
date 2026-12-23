# Tomorrow's Top 3 Actions (Next 9:00 AM Start — Day 02)

1. **Fix `p99` sample-size calibration (≥50 healthy val seeds) + sliding causal `R_est` change-point detector** (`src/d03_calibrated_threshold_and_causal_R.py`) to convert `AUC = 1.0000` into verified `≤2%` LoadFA / `100%` DriftDet at `p99`.
2. **Push non-ideal `HybridResidualNet` (`V_f = 0.7 V, l_sat_k = 0.08`) down toward the noise floor** (longer training / cosine LR / `hidden=64` / normalized physics features) across 3 seeds (`42, 123, 999`) to see if DriftDet jumps from `3.33%` → `>80%`.
3. **Generate publication-ready diagnostic figures in `figures/`** (install or use PIL/SVG if `matplotlib` is absent — check `pip install matplotlib` availability) plotting: (a) startup `R_est` bias vs. charge balance, (b) 10-seed ROC/score separation, (c) `(C, r_C, R_load)` parameter recovery bar chart.
