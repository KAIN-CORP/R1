import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

NOMINAL = {"L": 220e-6, "C": 100e-6, "r_L": 0.08, "r_C": 0.05, "R_load": 10.0}


class BlackBoxNet(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x_norm, u):
        return self.net(torch.cat([x_norm, u], dim=-1))


def nom_rhs_t(x, u, p=NOMINAL):
    i_L, v_C = x[:, 0:1], x[:, 1:2]
    v_in, d = u[:, 0:1], u[:, 1:2]
    v_out = p["R_load"] * (v_C + p["r_C"] * i_L) / (p["R_load"] + p["r_C"])
    return torch.cat([
        (d * v_in - v_out - p["r_L"] * i_L) / p["L"],
        (i_L - v_out / p["R_load"]) / p["C"],
    ], dim=-1)


def rk4_step_fn(rhs_fn, x, u0, u1, dt):
    umid = 0.5 * (u0 + u1)
    k1 = rhs_fn(x, u0)
    k2 = rhs_fn(x + 0.5 * dt * k1, umid)
    k3 = rhs_fn(x + 0.5 * dt * k2, umid)
    k4 = rhs_fn(x + dt * k3, u1)
    return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def eval_model(rhs_fn, y_np, u_np, dt, scale, W=10):
    yt = torch.tensor(y_np, dtype=torch.float32)
    ut = torch.tensor(u_np, dtype=torch.float32)
    errs = []
    scores = []
    n_pts = len(y_np)
    with torch.no_grad():
        for idx in range(0, n_pts - W - 1, W):
            pred = yt[idx].unsqueeze(0)
            w_err = 0.0
            for s in range(W):
                pred = rk4_step_fn(rhs_fn, pred, ut[idx + s : idx + s + 1], ut[idx + s + 1 : idx + s + 2], dt)
                sq = torch.mean(((pred - yt[idx + s + 1 : idx + s + 2]) / scale) ** 2)
                errs.append(sq)
                w_err += float(sq.item())
            scores.append(w_err / W)
    rmse = float(torch.sqrt(torch.mean(torch.stack(errs))).item())
    return rmse, np.array(scores)


def main():
    torch.manual_seed(42)
    d = np.load(Path("data") / "buck_week2_splits.npz")
    dt = float(d["dt"])
    scale = torch.tensor([2.0, 20.0], dtype=torch.float32)
    W = 10

    # 1. Nominal White-Box ODE (zero learned parameters)
    nom_rmse_val, s_nom_val = eval_model(nom_rhs_t, d["val_healthy_y"], d["val_healthy_u"], dt, scale, W)
    nom_rmse_load, s_nom_load = eval_model(nom_rhs_t, d["test_load_y"], d["test_load_u"], dt, scale, W)
    nom_rmse_drift, s_nom_drift = eval_model(nom_rhs_t, d["test_drift_y"], d["test_drift_u"], dt, scale, W)
    th_nom = np.percentile(s_nom_val, 99)

    # 2. Pure Black-Box Neural ODE (trained on train_y, train_u only)
    bb_net = BlackBoxNet(hidden=32)
    opt = torch.optim.Adam(bb_net.parameters(), lr=1e-3, weight_decay=1e-5)
    y_tr = torch.tensor(d["train_y"], dtype=torch.float32)
    u_tr = torch.tensor(d["train_u"], dtype=torch.float32)
    n_pts = len(y_tr)

    # Scale black-box derivative output roughly like nominal state rates
    d_rate_scale = torch.tensor([1.0 / 2e-4, 10.0 / 2e-4], dtype=torch.float32)
    bb_rhs = lambda x, u: bb_net(x / scale, u) * d_rate_scale

    for _ in range(200):
        opt.zero_grad()
        loss, n_steps = 0.0, 0
        for idx in range(0, n_pts - W - 1, W):
            pred = y_tr[idx].unsqueeze(0)
            for s in range(W):
                pred = rk4_step_fn(bb_rhs, pred, u_tr[idx + s : idx + s + 1], u_tr[idx + s + 1 : idx + s + 2], dt)
                loss = loss + torch.mean(((pred - y_tr[idx + s + 1 : idx + s + 2]) / scale) ** 2)
                n_steps += 1
        (loss / max(n_steps, 1)).backward()
        opt.step()

    bb_rmse_val, s_bb_val = eval_model(bb_rhs, d["val_healthy_y"], d["val_healthy_u"], dt, scale, W)
    bb_rmse_load, s_bb_load = eval_model(bb_rhs, d["test_load_y"], d["test_load_u"], dt, scale, W)
    bb_rmse_drift, s_bb_drift = eval_model(bb_rhs, d["test_drift_y"], d["test_drift_u"], dt, scale, W)
    th_bb = np.percentile(s_bb_val, 99)

    summary = {
        "nominal_white_box": {
            "val_rmse": round(nom_rmse_val, 4),
            "load_rmse": round(nom_rmse_load, 4),
            "load_fa_p99": round(float(np.mean(s_nom_load > th_nom) * 100.0), 2),
            "drift_rmse": round(nom_rmse_drift, 4),
            "drift_det_p99": round(float(np.mean(s_nom_drift > th_nom) * 100.0), 2),
        },
        "pure_black_box_node": {
            "val_rmse": round(bb_rmse_val, 4),
            "load_rmse": round(bb_rmse_load, 4),
            "load_fa_p99": round(float(np.mean(s_bb_load > th_bb) * 100.0), 2),
            "drift_rmse": round(bb_rmse_drift, 4),
            "drift_det_p99": round(float(np.mean(s_bb_drift > th_bb) * 100.0), 2),
        },
    }
    Path("results").mkdir(parents=True, exist_ok=True)
    (Path("results") / "W02_baselines_tmp.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[Nominal ODE]   Val={nom_rmse_val:.4f} | Load={nom_rmse_load:.4f} (FA={np.mean(s_nom_load > th_nom):.2%}) | Drift={nom_rmse_drift:.4f} (Det={np.mean(s_nom_drift > th_nom):.2%})")
    print(f"[Black-Box ODE] Val={bb_rmse_val:.4f} | Load={bb_rmse_load:.4f} (FA={np.mean(s_bb_load > th_bb):.2%}) | Drift={bb_rmse_drift:.4f} (Det={np.mean(s_bb_drift > th_bb):.2%})")


if __name__ == "__main__":
    main()
