import numpy as np
from scipy.integrate import solve_ivp
import torch
import torch.nn as nn

NOMINAL = {"L": 220e-6, "C": 100e-6, "r_L": 0.08, "r_C": 0.05, "R_load": 10.0}


def buck_rhs(t, x, u_fn, p):
    i_L, v_C = x
    v_in, d = u_fn(t)
    v_out = p["R_load"] * (v_C + p["r_C"] * i_L) / (p["R_load"] + p["r_C"])
    di_dt = (d * v_in - v_out - p["r_L"] * i_L) / p["L"]
    dv_dt = (i_L - v_out / p["R_load"]) / p["C"]
    return np.array([di_dt, dv_dt], dtype=float)


def sim_traj(p, t_eval, v_in=24.0, d=0.5, noise_std=(0.02, 0.05), seed=0):
    rng = np.random.default_rng(seed)
    u_fn = lambda _t: (v_in, d)
    sol = solve_ivp(
        lambda t, y: buck_rhs(t, y, u_fn, p),
        (t_eval[0], t_eval[-1]),
        [0.0, 0.0],
        t_eval=t_eval,
        method="RK45",
        rtol=1e-7,
        atol=1e-9,
    )
    y = sol.y.T.copy()
    y[:, 0] += rng.normal(0.0, noise_std[0], size=len(t_eval))
    y[:, 1] += rng.normal(0.0, noise_std[1], size=len(t_eval))
    u = np.tile(np.array([v_in, d], dtype=np.float32), (len(t_eval), 1))
    return y, u


class ResidualNet(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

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


def rk4_step(model, x, u0, u1, dt, scale):
    umid = 0.5 * (u0 + u1)
    f = lambda s, uv: nom_rhs_t(s, uv) + model(s / scale, uv)
    k1 = f(x, u0)
    k2 = f(x + 0.5 * dt * k1, umid)
    k3 = f(x + 0.5 * dt * k2, umid)
    k4 = f(x + dt * k3, u1)
    return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def run_benchmark():
    torch.manual_seed(42)
    t_eval = np.linspace(0.0, 4e-3, 801)
    dt = float(t_eval[1] - t_eval[0])
    scale = torch.tensor([2.0, 20.0], dtype=torch.float32)

    y_tr, u_tr = sim_traj(NOMINAL, t_eval, seed=101)
    y_val_h, u_val_h = sim_traj(NOMINAL, t_eval, seed=202)
    y_test_load, u_test_load = sim_traj(dict(NOMINAL, R_load=6.0), t_eval, seed=303)
    y_test_drift, u_test_drift = sim_traj(dict(NOMINAL, C=70e-6, r_C=0.15), t_eval, seed=404)

    model = ResidualNet(hidden=32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    u_tr_t = torch.tensor(u_tr, dtype=torch.float32)
    W = 10

    for _ in range(200):
        opt.zero_grad()
        loss, n_steps = 0.0, 0
        for idx in range(0, len(t_eval) - W - 1, W):
            pred = y_tr_t[idx].unsqueeze(0)
            for s in range(W):
                pred = rk4_step(model, pred, u_tr_t[idx + s : idx + s + 1], u_tr_t[idx + s + 1 : idx + s + 2], dt, scale)
                loss = loss + torch.mean(((pred - y_tr_t[idx + s + 1 : idx + s + 2]) / scale) ** 2)
                n_steps += 1
        loss = loss / max(n_steps, 1) + 1e-4 * torch.mean(model(y_tr_t[:-1] / scale, u_tr_t[:-1]) ** 2)
        loss.backward()
        opt.step()

    def rollout_rmse(y_np, u_np):
        yt = torch.tensor(y_np, dtype=torch.float32)
        ut = torch.tensor(u_np, dtype=torch.float32)
        errs = []
        with torch.no_grad():
            for idx in range(0, len(t_eval) - W - 1, W):
                pred = yt[idx].unsqueeze(0)
                for s in range(W):
                    pred = rk4_step(model, pred, ut[idx + s : idx + s + 1], ut[idx + s + 1 : idx + s + 2], dt, scale)
                    errs.append(((pred - yt[idx + s + 1 : idx + s + 2]) / scale) ** 2)
        return float(torch.sqrt(torch.mean(torch.stack(errs))).item())

    def step_scores(y_np, u_np):
        yt = torch.tensor(y_np, dtype=torch.float32)
        ut = torch.tensor(u_np, dtype=torch.float32)
        scores = []
        with torch.no_grad():
            for idx in range(0, len(t_eval) - W - 1, W):
                pred = yt[idx].unsqueeze(0)
                w_err = 0.0
                for s in range(W):
                    pred = rk4_step(model, pred, ut[idx + s : idx + s + 1], ut[idx + s + 1 : idx + s + 2], dt, scale)
                    w_err += float(torch.mean(((pred - yt[idx + s + 1 : idx + s + 2]) / scale) ** 2).item())
                scores.append(w_err / W)
        return np.array(scores)

    s_val_h = step_scores(y_val_h, u_val_h)
    s_load = step_scores(y_test_load, u_test_load)
    s_drift = step_scores(y_test_drift, u_test_drift)
    thresh = np.percentile(s_val_h, 99)

    print(f"Val-Healthy W-step RMSE (norm): {rollout_rmse(y_val_h, u_val_h):.4f}")
    print(f"Load-Step   W-step RMSE (norm): {rollout_rmse(y_test_load, u_test_load):.4f} | False alarm @ p99: {np.mean(s_load > thresh):.2%}")
    print(f"Cap-Drift   W-step RMSE (norm): {rollout_rmse(y_test_drift, u_test_drift):.4f} | Detect rate @ p99: {np.mean(s_drift > thresh):.2%}")


if __name__ == "__main__":
    run_benchmark()
