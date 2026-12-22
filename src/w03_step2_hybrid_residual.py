import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

NOMINAL = {"L": 220e-6, "C": 100e-6, "r_L": 0.08, "r_C": 0.05, "R_load": 10.0}


class HybridResidualNet(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x_norm, u, r_norm):
        return self.net(torch.cat([x_norm, u, r_norm], dim=-1))


def nom_rhs_R(x, u, R_est, p=NOMINAL):
    i_L, v_C = x[:, 0:1], x[:, 1:2]
    v_in, d = u[:, 0:1], u[:, 1:2]
    v_out = R_est * (v_C + p["r_C"] * i_L) / (R_est + p["r_C"])
    return torch.cat([
        (d * v_in - v_out - p["r_L"] * i_L) / p["L"],
        (i_L - v_out / R_est) / p["C"],
    ], dim=-1)


def rk4_step_hybrid(model, x, u0, u1, R_est, r_norm, dt, scale, d_rate_scale):
    umid = 0.5 * (u0 + u1)
    f = lambda s, uv: nom_rhs_R(s, uv, R_est) + model(s / scale, uv, r_norm) * d_rate_scale
    k1 = f(x, u0)
    k2 = f(x + 0.5 * dt * k1, umid)
    k3 = f(x + 0.5 * dt * k2, umid)
    k4 = f(x + dt * k3, u1)
    return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def estimate_R_window(seg):
    i_mean = float(torch.mean(seg[:, 0]).item())
    v_mean = float(torch.mean(seg[:, 1]).item())
    if i_mean > 0.25 and v_mean > 1.0:
        return float(np.clip(v_mean / i_mean, 2.0, 50.0))
    return NOMINAL["R_load"]


def main():
    torch.manual_seed(42)
    d = np.load(Path("data") / "buck_week2_splits.npz")
    dt = float(d["dt"])
    scale = torch.tensor([2.0, 20.0], dtype=torch.float32)
    d_rate_scale = torch.tensor([1.0 / 2e-4, 10.0 / 2e-4], dtype=torch.float32)
    W = 10

    y_tr = torch.tensor(d["train_y"], dtype=torch.float32)
    u_tr = torch.tensor(d["train_u"], dtype=torch.float32)
    n_pts = len(y_tr)

    model = HybridResidualNet(hidden=32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    for _ in range(200):
        opt.zero_grad()
        loss, n_steps, res_pen = 0.0, 0, 0.0
        for idx in range(0, n_pts - W - 1, W):
            r_val = estimate_R_window(y_tr[idx : idx + W + 1])
            R_est = torch.tensor([[r_val]], dtype=torch.float32)
            r_norm = torch.tensor([[r_val / 10.0]], dtype=torch.float32)
            r_win = r_norm.expand(W, 1)

            pred = y_tr[idx].unsqueeze(0)
            for s in range(W):
                pred = rk4_step_hybrid(model, pred, u_tr[idx + s : idx + s + 1], u_tr[idx + s + 1 : idx + s + 2], R_est, r_norm, dt, scale, d_rate_scale)
                loss = loss + torch.mean(((pred - y_tr[idx + s + 1 : idx + s + 2]) / scale) ** 2)
                n_steps += 1
            res_pen = res_pen + torch.mean(model(y_tr[idx : idx + W] / scale, u_tr[idx : idx + W], r_win) ** 2)
        loss = loss / max(n_steps, 1) + 1e-4 * (res_pen / max((n_pts - W - 1) // W, 1))
        loss.backward()
        opt.step()

    def eval_scores(y_np, u_np):
        yt = torch.tensor(y_np, dtype=torch.float32)
        ut = torch.tensor(u_np, dtype=torch.float32)
        scores = []
        with torch.no_grad():
            for idx in range(0, len(y_np) - W - 1, W):
                r_val = estimate_R_window(yt[idx : idx + W + 1])
                R_est = torch.tensor([[r_val]], dtype=torch.float32)
                r_norm = torch.tensor([[r_val / 10.0]], dtype=torch.float32)

                pred = yt[idx].unsqueeze(0)
                w_err = 0.0
                for s in range(W):
                    pred = rk4_step_hybrid(model, pred, ut[idx + s : idx + s + 1], ut[idx + s + 1 : idx + s + 2], R_est, r_norm, dt, scale, d_rate_scale)
                    w_err += float(torch.mean(((pred - yt[idx + s + 1 : idx + s + 2]) / scale) ** 2).item())
                scores.append(w_err / W)
        return np.array(scores, dtype=float)

    s_val = eval_scores(d["val_healthy_y"], d["val_healthy_u"])
    s_load = eval_scores(d["test_load_y"], d["test_load_u"])
    s_instep = eval_scores(d["test_instep_y"], d["test_instep_u"])
    s_drift = eval_scores(d["test_drift_y"], d["test_drift_u"])

    th = float(np.percentile(s_val, 99))
    out = {
        "thresh_p99": round(th, 6),
        "load_step_fa_pct": round(float(np.mean(s_load > th) * 100.0), 2),
        "input_step_fa_pct": round(float(np.mean(s_instep > th) * 100.0), 2),
        "cap_drift_det_pct": round(float(np.mean(s_drift > th) * 100.0), 2),
    }
    Path("results").mkdir(parents=True, exist_ok=True)
    (Path("results") / "W03_step2_hybrid_residual.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"[Hybrid Load-Aware Residual] Load-Step FA @ p99:  {out['load_step_fa_pct']:6.2f}%")
    print(f"[Hybrid Load-Aware Residual] Input-Step FA @ p99: {out['input_step_fa_pct']:6.2f}%")
    print(f"[Hybrid Load-Aware Residual] Cap-Drift Det @ p99: {out['cap_drift_det_pct']:6.2f}%")


if __name__ == "__main__":
    main()
