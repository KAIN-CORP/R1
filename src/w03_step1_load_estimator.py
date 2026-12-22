import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

NOMINAL = {"L": 220e-6, "C": 100e-6, "r_L": 0.08, "r_C": 0.05, "R_load": 10.0}


def nom_rhs_adaptive_R(x, u, R_est, p=NOMINAL):
    i_L, v_C = x[:, 0:1], x[:, 1:2]
    v_in, d = u[:, 0:1], u[:, 1:2]
    v_out = R_est * (v_C + p["r_C"] * i_L) / (R_est + p["r_C"])
    return torch.cat([
        (d * v_in - v_out - p["r_L"] * i_L) / p["L"],
        (i_L - v_out / R_est) / p["C"],
    ], dim=-1)


def rk4_step_R(x, u0, u1, R_est, dt):
    umid = 0.5 * (u0 + u1)
    k1 = nom_rhs_adaptive_R(x, u0, R_est)
    k2 = nom_rhs_adaptive_R(x + 0.5 * dt * k1, umid, R_est)
    k3 = nom_rhs_adaptive_R(x + 0.5 * dt * k2, umid, R_est)
    k4 = nom_rhs_adaptive_R(x + dt * k3, u1, R_est)
    return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def adaptive_window_scores(y_np, u_np, dt, scale, W=10):
    yt = torch.tensor(y_np, dtype=torch.float32)
    ut = torch.tensor(u_np, dtype=torch.float32)
    scores = []
    with torch.no_grad():
        for idx in range(0, len(y_np) - W - 1, W):
            seg = yt[idx : idx + W + 1]
            # Estimate local R_load from window mean v_C / i_L (clamped for startup safety)
            i_mean = float(torch.mean(seg[:, 0]).item())
            v_mean = float(torch.mean(seg[:, 1]).item())
            if i_mean > 0.25 and v_mean > 1.0:
                r_val = float(np.clip(v_mean / i_mean, 2.0, 50.0))
            else:
                r_val = NOMINAL["R_load"]
            R_est = torch.tensor([[r_val]], dtype=torch.float32)

            pred = yt[idx].unsqueeze(0)
            w_err = 0.0
            for s in range(W):
                pred = rk4_step_R(pred, ut[idx + s : idx + s + 1], ut[idx + s + 1 : idx + s + 2], R_est, dt)
                w_err += float(torch.mean(((pred - yt[idx + s + 1 : idx + s + 2]) / scale) ** 2).item())
            scores.append(w_err / W)
    return np.array(scores, dtype=float)


def main():
    d = np.load(Path("data") / "buck_week2_splits.npz")
    dt = float(d["dt"])
    scale = torch.tensor([2.0, 20.0], dtype=torch.float32)
    W = 10

    s_val = adaptive_window_scores(d["val_healthy_y"], d["val_healthy_u"], dt, scale, W)
    s_load = adaptive_window_scores(d["test_load_y"], d["test_load_u"], dt, scale, W)
    s_instep = adaptive_window_scores(d["test_instep_y"], d["test_instep_u"], dt, scale, W)
    s_drift = adaptive_window_scores(d["test_drift_y"], d["test_drift_u"], dt, scale, W)

    # Threshold strictly from healthy validation scores
    th = float(np.percentile(s_val, 99))
    res = {
        "thresh_p99": round(th, 6),
        "load_step_fa_pct": round(float(np.mean(s_load > th) * 100.0), 2),
        "input_step_fa_pct": round(float(np.mean(s_instep > th) * 100.0), 2),
        "cap_drift_det_pct": round(float(np.mean(s_drift > th) * 100.0), 2),
    }

    Path("results").mkdir(parents=True, exist_ok=True)
    (Path("results") / "W03_step1_adaptive_R.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(f"[Load-Adaptive Physics] Load-Step FA @ p99:  {res['load_step_fa_pct']:6.2f}%")
    print(f"[Load-Adaptive Physics] Input-Step FA @ p99: {res['input_step_fa_pct']:6.2f}%")
    print(f"[Load-Adaptive Physics] Cap-Drift Det @ p99: {res['cap_drift_det_pct']:6.2f}%")


if __name__ == "__main__":
    main()
