import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

NOMINAL = {"L": 220e-6, "C": 100e-6, "r_L": 0.08, "r_C": 0.05, "R_load": 10.0}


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


def ema_1d(arr, alpha):
    out = np.empty_like(arr, dtype=float)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def main():
    torch.manual_seed(42)
    d = np.load(Path("data") / "buck_week2_splits.npz")
    dt = float(d["dt"])
    scale = torch.tensor([2.0, 20.0], dtype=torch.float32)
    W = 10

    y_tr = torch.tensor(d["train_y"], dtype=torch.float32)
    u_tr = torch.tensor(d["train_u"], dtype=torch.float32)
    n_pts = len(y_tr)

    model = ResidualNet(hidden=32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    for _ in range(200):
        opt.zero_grad()
        loss, n_steps = 0.0, 0
        for idx in range(0, n_pts - W - 1, W):
            pred = y_tr[idx].unsqueeze(0)
            for s in range(W):
                pred = rk4_step(model, pred, u_tr[idx + s : idx + s + 1], u_tr[idx + s + 1 : idx + s + 2], dt, scale)
                loss = loss + torch.mean(((pred - y_tr[idx + s + 1 : idx + s + 2]) / scale) ** 2)
                n_steps += 1
        loss = loss / max(n_steps, 1) + 1e-4 * torch.mean(model(y_tr[:-1] / scale, u_tr[:-1]) ** 2)
        loss.backward()
        opt.step()

    def raw_scores(y_np, u_np):
        yt = torch.tensor(y_np, dtype=torch.float32)
        ut = torch.tensor(u_np, dtype=torch.float32)
        scores = []
        with torch.no_grad():
            for idx in range(0, len(y_np) - W - 1, W):
                pred = yt[idx].unsqueeze(0)
                w_err = 0.0
                for s in range(W):
                    pred = rk4_step(model, pred, ut[idx + s : idx + s + 1], ut[idx + s + 1 : idx + s + 2], dt, scale)
                    w_err += float(torch.mean(((pred - yt[idx + s + 1 : idx + s + 2]) / scale) ** 2).item())
                scores.append(w_err / W)
        return np.array(scores, dtype=float)

    s_val_raw = raw_scores(d["val_healthy_y"], d["val_healthy_u"])
    s_load_raw = raw_scores(d["test_load_y"], d["test_load_u"])
    s_drift_raw = raw_scores(d["test_drift_y"], d["test_drift_u"])

    results = {}
    for alpha in [1.0, 0.5, 0.25]:
        v_sm = ema_1d(s_val_raw, alpha)
        l_sm = ema_1d(s_load_raw, alpha)
        d_sm = ema_1d(s_drift_raw, alpha)
        th = float(np.percentile(v_sm, 99))
        fa = float(np.mean(l_sm > th) * 100.0)
        det = float(np.mean(d_sm > th) * 100.0)
        results[f"alpha_{alpha}"] = {"thresh_p99": round(th, 6), "load_fa_pct": round(fa, 2), "drift_det_pct": round(det, 2)}
        print(f"alpha={alpha:.2f} | Load FA @ p99: {fa:6.2f}% | Cap-Drift Detect @ p99: {det:6.2f}%")

    Path("results").mkdir(parents=True, exist_ok=True)
    (Path("results") / "W02_ema_ablation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
