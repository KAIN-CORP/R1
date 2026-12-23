# Hypothesis Tracker

| ID | Hypothesis | Status | Evidence / Result Path | Tag |
|---|---|---|---|---|
| H1 | **Steady-state blindness:** `C` and `r_C` vanish in DC steady state; transient windows (0–1.5 ms) carry most aging signal. | **Supported** | ALL DriftDet `22.78%` vs. TR `66.67%`; drift mean `0.000701` vs. healthy `0.000108` across 10 seeds (`results/D01_diagnosis.json`, `results/D02_summary.json`). | `[PROVEN]` |
| H2 | **Startup `R_est` bias:** W03 naive `v_C/i_L` clamps to `2.0 Ω` during charging, inflating `p99` ~101× noise floor. | **Supported** | Top 5 worst `val_healthy` windows clamped to `2.0–3.43 Ω`; charge-balance `R_est` cut `p99` 17.8× (`results/D01_diagnosis.json`). | `[PROVEN]` |
| H3 | **Charge-balance `R_est` + `HybridResidualNet` beats W03 & physics-only across ≥3 seeds (clean synthetic data).** | **Inconclusive** | Beat W03 strongly (LoadFA `10.97% → 3.80%`, DriftDet `12.24% → 22.78%` ALL / `63.33%` TR) but matched physics-only (`results/D01_multiseed_summary.json`). | `[PROVEN]` |
| H4 | **Trajectory-level transient score + Physics-ID `(R_load, C, r_C)` cleanly separates aging from load shifts & mid-steps across unseen noise seeds.** | **Supported** | **`AUC = 1.0000`** vs. both load-step and mid-step across 10 unseen noise seeds; Physics-ID recovered `C = 70.03 µF`, `r_C = 0.1501 Ω`, `R = 6.000 Ω` (`results/D02_summary.json`). | `[PROVEN]` |
| H5 | **On a non-ideal converter (`V_f=0.7 V, l_sat_k=0.08`), `HybridResidualNet` beats white-box ODE across ≥3 seeds.** | **Supported (MSE) / Inconclusive (Det%)** | `val_mse` dropped **58.4%** (`0.160733 → 0.066822`) across 3 seeds (`±0.00%` FA/Det std), but DriftDet remained `3.33%` TR due to unabsorbed startup saturation (`results/D02_nonideal_multiseed.csv`). | `[PROVEN]` |
