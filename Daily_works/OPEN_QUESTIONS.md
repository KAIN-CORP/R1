# Open Questions

1. **Multi-seed `p99` threshold sample size:** With 50–100 healthy validation seeds, does `HealthyFA` drop to `≤1–2%` while keeping `DriftDet = 100%` on the transient mean score (`AUC = 1.0000`)?
2. **Improving `HybridResidualNet` on the non-ideal converter (`V_f = 0.7 V, l_sat_k = 0.08`):** Why did `val_mse` stop at `0.0668` instead of hitting the noise floor `~5.3e-5`? Hypothesis: `d_rate_scale` or `epochs=180` / `lr=2e-3` was too small for the steep `L(i_L)` saturation current spike. Test 500–1000 epochs + cosine LR + larger `hidden=64` + residual output scaling!
3. **Can `HybridResidualNet` + Physics-ID `(R_load, C, r_C)` work jointly on the non-ideal converter?** Once the neural residual absorbs healthy `(V_f, L(i_L))`, does joint `(C, r_C)` recovery stay accurate on aged non-ideal hardware?
4. **Online / streaming mid-step load change detection:** Half-split charge balance assumed knowing the midpoint `t = 2 ms`. Replace with a sliding causal change-point detector (CUSUM / rolling charge balance).
