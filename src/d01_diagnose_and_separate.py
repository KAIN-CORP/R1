"""Day 01 (2026-12-22): Fast vectorized diagnostic & separation benchmark.

Tests three Day 01 hypotheses on fixed zero-leakage splits (data/buck_week2_splits.npz):
- H1 (Steady-state blindness): Aging (C, r_C) error is concentrated in transient windows (0-1.5 ms).
- H2 (Startup R_est bias): W03 naive window-wise R_est = mean(v_C)/mean(i_L) clamps to 2.0 Ohm
  during startup charging, inflating p99 threshold >100x above the sensor noise floor.
- H3 (Charge-balance R_est + Hybrid Residual ODE): Integral charge-balance R_est eliminates
  startup charging bias (100% label-free, single-trajectory) and separates capacitor aging
  from benign load shifts & input steps across 3 seeds (42, 123, 999).

Zero-leakage rule:
- Train/val/test seeds strictly disjoint: 101 / 202 / 303, 404, 505.
- p99 anomaly thresholds computed ONLY from healthy validation data (seed 202).
"""

import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

NOMINAL = {"L": 220e-6, "C": 100e-6, "r_L": 0.08, "r_C": 0.05, "R_load": 10.0}
DATA_PATH = Path("data") / "buck_week2_splits.npz"
META_PATH = Path("data") / "buck_week2_meta.json"
RESULTS_DIR = Path("results")


def nom_rhs_R(x, u, R_est, p=NOMINAL):
    i_L, v_C = x[..., 0:1], x[..., 1:2]
    v_in, d = u[..., 0:1], u[..., 1:2]
    v_out = R_est * (v_C + p["r_C"] * i_L) / (R_est + p["r_C"])
    return torch.cat(
        [
            (d * v_in - v_out - p["r_L"] * i_L) / p["L"],
            (i_L - v_out / R_est) / p["C"],
        ],
        dim=-1,
    )


def rk4_step_batched(x, u0, u1, R_est, dt, model=None, scale=None, d_rate_scale=None, r_norm=None):
    umid = 0.5 * (u0 + u1)
    if model is None:
        f = lambda s, uv: nom_rhs_R(s, uv, R_est)
    else:
        f = lambda s, uv: nom_rhs_R(s, uv, R_est) + model(s / scale, uv, r_norm) * d_rate_scale
    k1 = f(x, u0)
    k2 = f(x + 0.5 * dt * k1, umid)
    k3 = f(x + 0.5 * dt * k2, umid)
    k4 = f(x + dt * k3, u1)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def estimate_R_naive_window(seg):
    i_mean = float(np.mean(seg[:, 0]))
    v_mean = float(np.mean(seg[:, 1]))
    if i_mean > 0.25 and v_mean > 1.0:
        return float(np.clip(v_mean / i_mean, 2.0, 50.0))
    return NOMINAL["R_load"]


def estimate_R_steady_state(y_np, dt, W=10, dv_thresh=500.0):
    ss_ratios = []
    for idx in range(0, len(y_np) - W - 1, W):
        seg = y_np[idx : idx + W + 1]
        i_mean = float(np.mean(seg[:, 0]))
        v_mean = float(np.mean(seg[:, 1]))
        dv_dt = float(abs(seg[-1, 1] - seg[0, 1]) / (W * dt))
        if i_mean > 0.25 and v_mean > 2.0 and dv_dt < dv_thresh:
            ss_ratios.append(v_mean / i_mean)
    if not ss_ratios:
        return NOMINAL["R_load"], 0
    return float(np.clip(np.median(ss_ratios), 2.0, 50.0)), len(ss_ratios)


def estimate_R_charge_balance(y_np, dt, C_nom=NOMINAL["C"]):
    """Exact integral charge-balance load estimator over a single trajectory:
        integral(i_L dt) = C * (v_C(T) - v_C(0)) + (1/R_load) * integral(v_C dt)
    Uses only C_nom (known nominal) and raw noisy measurements [i_L, v_C].
    100% label-free, zero cross-split leakage.
    """
    i_int = float(np.trapezoid(y_np[:, 0], dx=dt))
    v_int = float(np.trapezoid(y_np[:, 1], dx=dt))
    # Use mean of first/last 5 samples to reduce endpoint sensor noise
    dv = float(np.mean(y_np[-5:, 1]) - np.mean(y_np[:5, 1]))
    denom = i_int - C_nom * dv
    if denom <= 1e-9:
        return NOMINAL["R_load"]
    return float(np.clip(v_int / denom, 2.0, 50.0))


def make_batched_windows(y_np, u_np, W=10, r_scalar=None, r_mode="fixed"):
    starts = list(range(0, len(y_np) - W - 1, W))
    x0 = np.stack([y_np[i] for i in starts], axis=0)                  # (B, 2)
    y_targ = np.stack([y_np[i + 1 : i + W + 1] for i in starts], 0)   # (B, W, 2)
    u0 = np.stack([u_np[i : i + W] for i in starts], axis=0)          # (B, W, 2)
    u1 = np.stack([u_np[i + 1 : i + W + 1] for i in starts], axis=0)  # (B, W, 2)
    if r_mode == "naive":
        rs = np.array([[estimate_R_naive_window(y_np[i : i + W + 1])] for i in starts], dtype=np.float32)
    else:
        rs = np.full((len(starts), 1), float(r_scalar), dtype=np.float32)
    return {
        "starts": starts,
        "x0": torch.tensor(x0, dtype=torch.float32),
        "y_targ": torch.tensor(y_targ, dtype=torch.float32),
        "u0": torch.tensor(u0, dtype=torch.float32),
        "u1": torch.tensor(u1, dtype=torch.float32),
        "R_est": torch.tensor(rs, dtype=torch.float32),
        "r_norm": torch.tensor(rs / 10.0, dtype=torch.float32),
    }


def eval_physics_only(batch, dt, scale, W=10):
    with torch.no_grad():
        pred = batch["x0"]
        errs = []
        for s in range(W):
            pred = rk4_step_batched(pred, batch["u0"][:, s], batch["u1"][:, s], batch["R_est"], dt)
            diff = (pred - batch["y_targ"][:, s]) / scale
            errs.append(torch.mean(diff ** 2, dim=-1))
        return torch.stack(errs, dim=1).mean(dim=1).numpy()


class HybridResidualNet(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x_norm, u, r_norm):
        return self.net(torch.cat([x_norm, u, r_norm], dim=-1))


def run_hybrid_seed(seed, tr_b, eval_batches, dt, scale, d_rate_scale, W=10, epochs=150, lr=1.5e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = HybridResidualNet(hidden=32)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    for _ in range(epochs):
        opt.zero_grad()
        pred = tr_b["x0"]
        loss = 0.0
        for s in range(W):
            pred = rk4_step_batched(
                pred, tr_b["u0"][:, s], tr_b["u1"][:, s], tr_b["R_est"], dt,
                model=model, scale=scale, d_rate_scale=d_rate_scale, r_norm=tr_b["r_norm"],
            )
            loss = loss + torch.mean(((pred - tr_b["y_targ"][:, s]) / scale) ** 2)
        res_out = model(
            tr_b["y_targ"][:, :-1] / scale,
            tr_b["u0"][:, :-1],
            tr_b["r_norm"].unsqueeze(1).expand(-1, W - 1, -1),
        )
        loss = loss / W + 1e-4 * torch.mean(res_out ** 2)
        loss.backward()
        opt.step()

    def score(b):
        with torch.no_grad():
            pred = b["x0"]
            errs = []
            for s in range(W):
                pred = rk4_step_batched(
                    pred, b["u0"][:, s], b["u1"][:, s], b["R_est"], dt,
                    model=model, scale=scale, d_rate_scale=d_rate_scale, r_norm=b["r_norm"],
                )
                errs.append(torch.mean(((pred - b["y_targ"][:, s]) / scale) ** 2, dim=-1))
            return torch.stack(errs, dim=1).mean(dim=1).numpy()

    s_val = score(eval_batches["val"])
    s_load = score(eval_batches["load"])
    s_instep = score(eval_batches["instep"])
    s_drift = score(eval_batches["drift"])

    # Strictly from healthy validation data (seed 202)
    th_all = float(np.percentile(s_val, 99))
    th_tr = float(np.percentile(s_val[:30], 99))
    return {
        "seed": seed,
        "thresh_p99_all": round(th_all, 6),
        "load_fa_all_pct": round(float(np.mean(s_load > th_all) * 100.0), 2),
        "instep_fa_all_pct": round(float(np.mean(s_instep > th_all) * 100.0), 2),
        "drift_det_all_pct": round(float(np.mean(s_drift > th_all) * 100.0), 2),
        "thresh_p99_tr": round(th_tr, 6),
        "load_fa_tr_pct": round(float(np.mean(s_load[:30] > th_tr) * 100.0), 2),
        "instep_fa_tr_pct": round(float(np.mean(s_instep[:30] > th_tr) * 100.0), 2),
        "drift_det_tr_pct": round(float(np.mean(s_drift[:30] > th_tr) * 100.0), 2),
        "val_max": round(float(np.max(s_val)), 6),
        "load_max": round(float(np.max(s_load)), 6),
        "drift_max": round(float(np.max(s_drift)), 6),
    }


def metrics_block(s_val, s_load, s_instep, s_drift, noise_floor):
    th_all = float(np.percentile(s_val, 99))
    th_tr = float(np.percentile(s_val[:30], 99))
    return {
        "all_windows": {
            "thresh_p99": round(th_all, 6),
            "ratio_to_noise_floor": round(th_all / noise_floor, 2),
            "load_step_fa_pct": round(float(np.mean(s_load > th_all) * 100.0), 2),
            "input_step_fa_pct": round(float(np.mean(s_instep > th_all) * 100.0), 2),
            "cap_drift_det_pct": round(float(np.mean(s_drift > th_all) * 100.0), 2),
        },
        "transient_0_to_1p5ms": {
            "thresh_p99": round(th_tr, 6),
            "ratio_to_noise_floor": round(th_tr / noise_floor, 2),
            "load_step_fa_pct": round(float(np.mean(s_load[:30] > th_tr) * 100.0), 2),
            "input_step_fa_pct": round(float(np.mean(s_instep[:30] > th_tr) * 100.0), 2),
            "cap_drift_det_pct": round(float(np.mean(s_drift[:30] > th_tr) * 100.0), 2),
        },
        "val_max": round(float(np.max(s_val)), 6),
        "load_max": round(float(np.max(s_load)), 6),
        "drift_max": round(float(np.max(s_drift)), 6),
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(DATA_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    dt = float(d["dt"])
    W = 10
    scale = torch.tensor([2.0, 20.0], dtype=torch.float32)
    d_rate_scale = torch.tensor([1.0 / 2e-4, 10.0 / 2e-4], dtype=torch.float32)

    noise_i, noise_v = meta["noise_std"]
    noise_floor = float(0.5 * ((noise_i / 2.0) ** 2 + (noise_v / 20.0) ** 2))

    # 1. Compare R_est estimators (zero learned params)
    r_ss = {}
    r_cb = {}
    for k in ["train", "val_healthy", "test_load", "test_instep", "test_drift"]:
        rv, n_ss = estimate_R_steady_state(d[f"{k}_y"], dt, W=W)
        r_ss[k] = round(rv, 4)
        r_cb[k] = round(estimate_R_charge_balance(d[f"{k}_y"], dt), 4)

    # Naive window-wise R_est
    b_naive = {
        k: make_batched_windows(d[f"{k}_y"], d[f"{k}_u"], W=W, r_mode="naive")
        for k in ["val_healthy", "test_load", "test_instep", "test_drift"]
    }
    res_naive = metrics_block(
        eval_physics_only(b_naive["val_healthy"], dt, scale, W),
        eval_physics_only(b_naive["test_load"], dt, scale, W),
        eval_physics_only(b_naive["test_instep"], dt, scale, W),
        eval_physics_only(b_naive["test_drift"], dt, scale, W),
        noise_floor,
    )

    # Steady-state median R_est
    b_ss = {
        k: make_batched_windows(d[f"{k}_y"], d[f"{k}_u"], W=W, r_scalar=r_ss[k])
        for k in ["val_healthy", "test_load", "test_instep", "test_drift"]
    }
    res_ss = metrics_block(
        eval_physics_only(b_ss["val_healthy"], dt, scale, W),
        eval_physics_only(b_ss["test_load"], dt, scale, W),
        eval_physics_only(b_ss["test_instep"], dt, scale, W),
        eval_physics_only(b_ss["test_drift"], dt, scale, W),
        noise_floor,
    )

    # Charge-balance integral R_est
    b_cb = {
        k: make_batched_windows(d[f"{k}_y"], d[f"{k}_u"], W=W, r_scalar=r_cb[k])
        for k in ["train", "val_healthy", "test_load", "test_instep", "test_drift"]
    }
    res_cb = metrics_block(
        eval_physics_only(b_cb["val_healthy"], dt, scale, W),
        eval_physics_only(b_cb["test_load"], dt, scale, W),
        eval_physics_only(b_cb["test_instep"], dt, scale, W),
        eval_physics_only(b_cb["test_drift"], dt, scale, W),
        noise_floor,
    )

    ablation = {
        "noise_floor_norm_mse": round(noise_floor, 8),
        "seeds_verified_disjoint": len(set(meta["seeds"].values())) == len(meta["seeds"]),
        "R_est_steady_state_ohm": r_ss,
        "R_est_charge_balance_ohm": r_cb,
        "true_R_load_ohm": {"train": 10.0, "val_healthy": 10.0, "test_load": 6.0, "test_instep": 10.0, "test_drift": 10.0},
        "physics_only_naive_R": res_naive,
        "physics_only_steady_state_R": res_ss,
        "physics_only_charge_balance_R": res_cb,
    }
    (RESULTS_DIR / "D01_decoupled_ablation.json").write_text(json.dumps(ablation, indent=2), encoding="utf-8")

    # 2. 3-Seed HybridResidualNet with Charge-Balance R_est
    seeds = [42, 123, 999]
    eval_batches = {
        "val": b_cb["val_healthy"],
        "load": b_cb["test_load"],
        "instep": b_cb["test_instep"],
        "drift": b_cb["test_drift"],
    }
    per_seed = [run_hybrid_seed(s, b_cb["train"], eval_batches, dt, scale, d_rate_scale, W=W, epochs=150) for s in seeds]

    with (RESULTS_DIR / "D01_multiseed_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_seed[0].keys()))
        writer.writeheader()
        writer.writerows(per_seed)

    ms_summary = {
        "method": "HybridResidualNet_ChargeBalance_R_est",
        "seeds": seeds,
        "all_windows": {
            "load_fa_mean_pct": round(float(np.mean([r["load_fa_all_pct"] for r in per_seed])), 2),
            "load_fa_std_pct": round(float(np.std([r["load_fa_all_pct"] for r in per_seed])), 2),
            "instep_fa_mean_pct": round(float(np.mean([r["instep_fa_all_pct"] for r in per_seed])), 2),
            "drift_det_mean_pct": round(float(np.mean([r["drift_det_all_pct"] for r in per_seed])), 2),
            "drift_det_std_pct": round(float(np.std([r["drift_det_all_pct"] for r in per_seed])), 2),
        },
        "transient_0_to_1p5ms": {
            "load_fa_mean_pct": round(float(np.mean([r["load_fa_tr_pct"] for r in per_seed])), 2),
            "load_fa_std_pct": round(float(np.std([r["load_fa_tr_pct"] for r in per_seed])), 2),
            "instep_fa_mean_pct": round(float(np.mean([r["instep_fa_tr_pct"] for r in per_seed])), 2),
            "drift_det_mean_pct": round(float(np.mean([r["drift_det_tr_pct"] for r in per_seed])), 2),
            "drift_det_std_pct": round(float(np.std([r["drift_det_tr_pct"] for r in per_seed])), 2),
        },
        "runs": per_seed,
    }
    (RESULTS_DIR / "D01_multiseed_summary.json").write_text(json.dumps(ms_summary, indent=2), encoding="utf-8")

    print("=== DAY 01 FAST BENCHMARK (ZERO-LEAKAGE, p99 FROM VAL SEED 202) ===")
    print(f"Charge-balance R_est (true=10/10/6/10/10 Ohm): {r_cb}")
    print(f"Steady-state   R_est (true=10/10/6/10/10 Ohm): {r_ss}")
    print("--- Physics-Only (Zero Learned Params) ---")
    for label, res in [
        ("Naive window R_est ", res_naive),
        ("Steady-state R_est ", res_ss),
        ("Charge-bal.  R_est ", res_cb),
    ]:
        a = res["all_windows"]
        t = res["transient_0_to_1p5ms"]
        print(f"{label} | ALL: p99={a['thresh_p99']:.6f} LoadFA={a['load_step_fa_pct']:5.2f}% InputFA={a['input_step_fa_pct']:5.2f}% DriftDet={a['cap_drift_det_pct']:5.2f}% | "
              f"TR(0-1.5ms): LoadFA={t['load_step_fa_pct']:5.2f}% InputFA={t['input_step_fa_pct']:5.2f}% DriftDet={t['cap_drift_det_pct']:5.2f}%")
    print("--- 3-Seed HybridResidualNet + Charge-Balance R_est ---")
    for r in per_seed:
        print(f"Seed {r['seed']:3d} | ALL: p99={r['thresh_p99_all']:.6f} LoadFA={r['load_fa_all_pct']:5.2f}% InputFA={r['instep_fa_all_pct']:5.2f}% DriftDet={r['drift_det_all_pct']:5.2f}% | "
              f"TR: LoadFA={r['load_fa_tr_pct']:5.2f}% InputFA={r['instep_fa_tr_pct']:5.2f}% DriftDet={r['drift_det_tr_pct']:5.2f}%")
    ma, mt = ms_summary["all_windows"], ms_summary["transient_0_to_1p5ms"]
    print(f"MEAN ALL | LoadFA={ma['load_fa_mean_pct']:.2f}% (±{ma['load_fa_std_pct']:.2f}) InputFA={ma['instep_fa_mean_pct']:.2f}% DriftDet={ma['drift_det_mean_pct']:.2f}% (±{ma['drift_det_std_pct']:.2f})")
    print(f"MEAN TR  | LoadFA={mt['load_fa_mean_pct']:.2f}% (±{mt['load_fa_std_pct']:.2f}) InputFA={mt['instep_fa_mean_pct']:.2f}% DriftDet={mt['drift_det_mean_pct']:.2f}% (±{mt['drift_det_std_pct']:.2f})")


if __name__ == "__main__":
    main()
