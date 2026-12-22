import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp

NOMINAL = {"L": 220e-6, "C": 100e-6, "r_L": 0.08, "r_C": 0.05, "R_load": 10.0}


def buck_rhs(t, x, u_fn, p):
    i_L, v_C = x
    v_in, d = u_fn(t)
    v_out = p["R_load"] * (v_C + p["r_C"] * i_L) / (p["R_load"] + p["r_C"])
    di_dt = (d * v_in - v_out - p["r_L"] * i_L) / p["L"]
    dv_dt = (i_L - v_out / p["R_load"]) / p["C"]
    return np.array([di_dt, dv_dt], dtype=float)


def sim_case(p, t_eval, u_fn, noise_std=(0.02, 0.05), seed=0):
    rng = np.random.default_rng(seed)
    sol = solve_ivp(
        fun=lambda t, y: buck_rhs(t, y, u_fn, p),
        t_span=(t_eval[0], t_eval[-1]),
        y0=[0.0, 0.0],
        t_eval=t_eval,
        method="RK45",
        rtol=1e-7,
        atol=1e-9,
    )
    x_clean = sol.y.T.astype(np.float32)
    y_meas = x_clean.copy()
    y_meas[:, 0] += rng.normal(0.0, noise_std[0], size=len(t_eval)).astype(np.float32)
    y_meas[:, 1] += rng.normal(0.0, noise_std[1], size=len(t_eval)).astype(np.float32)
    u_arr = np.array([u_fn(t) for t in t_eval], dtype=np.float32)
    return x_clean, y_meas, u_arr


def main():
    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)

    t_eval = np.linspace(0.0, 4e-3, 801)
    dt = float(t_eval[1] - t_eval[0])

    u_const = lambda _t: (24.0, 0.5)
    u_input_step = lambda t: (27.0 if t > 1.5e-3 else 24.0, 0.42 if t > 2.5e-3 else 0.5)

    p_healthy = dict(NOMINAL)
    p_load_step = dict(NOMINAL, R_load=6.0)
    p_cap_drift = dict(NOMINAL, C=70e-6, r_C=0.15)

    tr_clean, tr_y, tr_u = sim_case(p_healthy, t_eval, u_const, seed=101)
    val_clean, val_y, val_u = sim_case(p_healthy, t_eval, u_const, seed=202)
    load_clean, load_y, load_u = sim_case(p_load_step, t_eval, u_const, seed=303)
    drift_clean, drift_y, drift_u = sim_case(p_cap_drift, t_eval, u_const, seed=404)
    instep_clean, instep_y, instep_u = sim_case(p_healthy, t_eval, u_input_step, seed=505)

    np.savez_compressed(
        out_dir / "buck_week2_splits.npz",
        t_eval=t_eval.astype(np.float32),
        dt=np.float32(dt),
        train_clean=tr_clean, train_y=tr_y, train_u=tr_u,
        val_healthy_clean=val_clean, val_healthy_y=val_y, val_healthy_u=val_u,
        test_load_clean=load_clean, test_load_y=load_y, test_load_u=load_u,
        test_drift_clean=drift_clean, test_drift_y=drift_y, test_drift_u=drift_u,
        test_instep_clean=instep_clean, test_instep_y=instep_y, test_instep_u=instep_u,
    )

    meta = {
        "nominal": NOMINAL,
        "load_step_params": p_load_step,
        "cap_drift_params": p_cap_drift,
        "seeds": {"train": 101, "val_healthy": 202, "test_load": 303, "test_drift": 404, "test_instep": 505},
        "noise_std": [0.02, 0.05],
        "n_samples": len(t_eval),
        "dt": dt,
    }
    (out_dir / "buck_week2_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Saved data/buck_week2_splits.npz and data/buck_week2_meta.json")


if __name__ == "__main__":
    main()
