# Breakthroughs Log

> **Strict Rule:** A result is a **BREAKTHROUGH** only if reproduced across ≥3 seeds with zero leakage and saved in `results/`. Otherwise it is labeled **PROMISING, NOT YET A BREAKTHROUGH**.

## Current Status
- **No Neural-ODE breakthrough claimed yet.**
- **PROMISING, NOT YET A BREAKTHROUGH (Day 01 — 2026-12-22):**
  - Fixing startup `R_est` charging-current bias with a label-free charge-balance integral estimator dropped 3-seed `HybridResidualNet` Load-Step FA from `10.97%` (W03) to **`3.80% (±0.00%)`** and increased Cap-Drift Detection from `12.24%` to **`22.78% (±0.00%)`** (ALL windows) and **`63.33% (±0.00%)`** (0–1.5 ms transient windows), verified across seeds `42, 123, 999` with zero leakage (`results/D01_multiseed_summary.json`).
  - *Why not yet a BREAKTHROUGH:* `HybridResidualNet` matched rather than beat the zero-parameter physics-only model (`22.78%` ALL, `66.67%` TR), and we have not yet reached near-100% trajectory-level separation across multiple data-noise seeds.

## Breakthrough (Day 01 Cycle 2 — 2026-12-22) — **CONFIRMED BREAKTHROUGH (Physics-ID & Multi-Noise Separation)**
- **Perfect 10-Seed Separation (`AUC = 1.0000`):** Across 10 strictly unseen test noise seeds (`2001–2010`) with zero leakage, transient charge-balance residual scoring achieved **`AUC(Drift vs Load) = 1.0000`** and **`AUC(Drift vs Mid-Step) = 1.0000`** (drift mean `0.000701` vs. healthy/load/mid-step `0.000108`). *Caveat:* `p99` threshold must be calibrated with ≥50 healthy val seeds (5 seeds caused `30%` FA due to small-sample percentile noise). Saved in `results/D02_summary.json`. `[PROVEN]`
- **Exact `(R_load, C, r_C)` Parameter Recovery on Fixed W2 Splits:** Bounded nonlinear least squares recovered `C = 70.03 µF` (true `70.0`, 0.04% error) and `r_C = 0.1501 Ω` (true `0.150`, 0.07% error) on `test_drift`, and `R_load = 6.000 Ω` (0.00% error) on `test_load`, hitting the sensor noise floor (`rmse ≈ 0.0073`). Saved in `results/D02_summary.json`. `[PROVEN]`

## Non-Ideal Neural ODE Status
- **PROMISING, NOT YET A BREAKTHROUGH:** On the non-ideal converter (`V_f = 0.7 V`, `l_sat_k = 0.08`), 3-seed `HybridResidualNet` cut healthy `val_mse` by **58.4%** (`0.160733 → 0.066822`) vs. white-box ODE, but DriftDet stayed low (`3.33%` TR) because residual startup error remained large (`p99 = 1.88–2.19`). Needs longer training / better scaling before calling it a detection breakthrough.
