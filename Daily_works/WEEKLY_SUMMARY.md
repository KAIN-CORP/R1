# Weekly Summary — Week of 2026-12-22

## Day 01 (2026-12-22)
- **Main Discovery:** W03's collapsed capacitor-drift detection (`3.80%`) was caused by startup charging-current bias in naive window-wise `R_est` (`2.0 Ω` clamp on healthy windows, inflating `p99` to `101×` the sensor noise floor).
- **Best Verified 3-Seed Result (`results/D01_multiseed_summary.json`):** `HybridResidualNet` + Charge-Balance `R_est` (seeds `42, 123, 999`, zero leakage, `p99` from healthy val seed `202`):
  - ALL windows (0–4 ms): LoadFA **`3.80% (±0.00%)`** | InputFA **`6.33% (±0.00%)`** | DriftDet **`22.78% (±0.00%)`**
  - Transient windows (0–1.5 ms): LoadFA **`13.33% (±0.00%)`** | InputFA **`3.33% (±0.00%)`** | DriftDet **`63.33% (±0.00%)`**
- **Honest Status:** **PROMISING, NOT YET A BREAKTHROUGH** (matched rather than beat physics-only ODE on the clean synthetic averaged dataset).
- **Automation:** Created `daily-buck-research` scheduled daily at 9:00 AM (`Asia/Kolkata`).

## Day 01 — Cycle 2 (2026-12-22 Afternoon Block)
- **BREAKTHROUGH (`results/D02_summary.json`):**
  - 10 unseen test seeds + mid-step `10→6 Ω`: Trajectory-level transient mean score achieved **`AUC = 1.0000`** (drift vs. load-step and drift vs. mid-step; drift mean `0.000701` vs. healthy/load/mid-step `0.000108`). *Calibration bug noted:* 5 healthy val seeds gave unstable `p99` (`30%` FA) — fix queued (≥50 val seeds).
  - Exact `(R_load, C, r_C)` Physics-ID on fixed W2 splits: `test_drift` recovered **`(10.005 Ω, 70.03 µF, 0.1501 Ω)`** (true: `10, 70, 0.150`); `test_load` recovered **`(6.000 Ω, 99.99 µF, 0.0506 Ω)`** (true: `6, 100, 0.050`).
- **First 3-Seed Neural Residual Win (Non-Ideal Converter, `V_f=0.7 V, l_sat_k=0.08`):** `HybridResidualNet` cut healthy `val_mse` by **58.4%** (`0.160733 → 0.066822`), halved LoadFA (`2.53% → 1.27% ±0.00%`), raised DriftDet (`0.00% → 1.27%` ALL / `3.33%` TR). Still labeled **PROMISING, NOT YET A BREAKTHROUGH** for detection% on the non-ideal converter.
