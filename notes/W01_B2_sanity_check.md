# Week 1 Step 5 Sanity Check (2026-12-15)
- Val-Healthy W-step RMSE (norm): 0.0101
- Load-Step W-step RMSE (norm): 0.0161 | False alarm @ p99: 24.05%
- Cap-Drift W-step RMSE (norm): 0.0186 | Detect rate @ p99: 22.78%
- Leakage check: PASS (thresh computed only on s_val_h; seeds 101, 202, 303, 404 are separate).
- Key finding: Benign load shift (R_load = 6 Ohm) causes a 24.05% false-alarm rate at p99—confirming why separating load changes from capacitor aging is the core benchmark challenge.
