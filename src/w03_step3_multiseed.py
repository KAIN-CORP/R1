import csv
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


def precompute_windows(y_np, u_np, W=10):
    yt = torch.tensor(y_np, dtype=torch.float32)
    ut = torch.tensor(u_np, dtype=torch.float32)
    windows = []
    for idx in range(0, len(y_np) - W - 1, W):
        seg = yt[idx : idx + W + 1]
        i_mean = float(torch.mean(seg[:, 0]).item())
        v_mean = float(torch.mean(seg[:, 1]).item())
        if i_mean > 0.25 and v_mean > 1.0:
            r_val = float(np.clip(v_mean / i_mean, 2.0, 50.0))
        else:
            r_val = NOMINAL["R_load"]
        R_est = torch.tensor([[r_val]], dtype=torch.float32)
        r_norm = torch.tensor([[r_val / 10.0]], dtype=torch.float32)
        windows.append((yt[idx].unsqueeze(0), yt[idx + 1 : idx + W + 1], ut[idx : idx + W], ut[idx + 1 : idx + W + 1], R_est, r_norm))
    return windows


def run_one_seed(seed, tr_wins, eval_sets, dt, scale, d_rate_scale, W=10, epochs=120):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = HybridResidualNet(hidden=32)
    opt = torch.optim.Adam(model.parameters(), lr=1.5e-3, weight_decay=1e-5)

    for _ in range(epochs):
        opt.zero_grad()
        loss = 0.0
        n_steps = 0
        for x0, y_targ, u_seq0, u_seq1, R_est, r_norm in tr_wins:
            pred = x0
            for s in range(W):
                pred = rk4_step_hybrid(model, pred, u_seq0[s : s + 1], u_seq1[s : s + 1], R_est, r_norm, dt, scale, d_rate_scale)
                loss = loss + torch.mean(((pred - y_targ[s : s + 1]) / scale) ** 2)
                n_steps += 1
            loss = loss + 1e-4 * torch.mean(model(y_targ[:-1] / scale, u_seq0[:-1], r_norm.expand(W - 1, 1)) ** 2)
        (loss / max(n_steps, 1)).backward()
        opt.step()

    def score_wins(wins):
        scores = []
        with torch.no_grad():
            for x0, y_targ, u_seq0, u_seq1, R_est, r_norm in wins:
                pred = x0
                w_err = 0.0
                for s in range(W):
                    pred = rk4_step_hybrid(model, pred, u_seq0[s : s + 1], u_seq1[s : s + 1], R_est, r_norm, dt, scale, d_rate_scale)
                    w_err += float(torch.mean(((pred - y_targ[s : s + 1]) / scale) ** 2).item())
                scores.append(w_err / W)
        return np.array(scores, dtype=float)

    s_val = score_wins(eval_sets["val"])
    s_load = score_wins(eval_sets["load"])
    s_instep = score_wins(eval_sets["instep"])
    s_drift = score_wins(eval_sets["drift"])

    th = float(np.percentile(s_val, 99))
    return {
        "seed": seed,
        "thresh_p99": round(th, 6),
        "load_step_fa_pct": round(float(np.mean(s_load > th) * 100.0), 2),
        "input_step_fa_pct": round(float(np.mean(s_instep > th) * 100.0), 2),
        "cap_drift_det_pct": round(float(np.mean(s_drift > th) * 100.0), 2),
    }


def main():
    d = np.load(Path("data") / "buck_week2_splits.npz")
    dt = float(d["dt"])
    scale = torch.tensor([2.0, 20.0], dtype=torch.float32)
    d_rate_scale = torch.tensor([1.0 / 2e-4, 10.0 / 2e-4], dtype=torch.float32)
    W = 10

    tr_wins = precompute_windows(d["train_y"], d["train_u"], W)
    eval_sets = {
        "val": precompute_windows(d["val_healthy_y"], d["val_healthy_u"], W),
        "load": precompute_windows(d["test_load_y"], d["test_load_u"], W),
        "instep": precompute_windows(d["test_instep_y"], d["test_instep_u"], W),
        "drift": precompute_windows(d["test_drift_y"], d["test_drift_u"], W),
    }

    seeds = [42, 123, 999]
    per_seed = [run_one_seed(s, tr_wins, eval_sets, dt, scale, d_rate_scale, W=W, epochs=120) for s in seeds]

    res_dir = Path("results")
    res_dir.mkdir(parents=True, exist_ok=True)

    csv_path = res_dir / "W03_multiseed_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_seed[0].keys()))
        writer.writeheader()
        writer.writerows(per_seed)

    means = {
        "load_step_fa_mean_pct": round(float(np.mean([r["load_step_fa_pct"] for r in per_seed])), 2),
        "input_step_fa_mean_pct": round(float(np.mean([r["input_step_fa_pct"] for r in per_seed])), 2),
        "cap_drift_det_mean_pct": round(float(np.mean([r["cap_drift_det_pct"] for r in per_seed])), 2),
        "seeds": seeds,
        "runs": per_seed,
    }
    (res_dir / "W03_multiseed_summary.json").write_text(json.dumps(means, indent=2), encoding="utf-8")

    for r in per_seed:
        print(f"Seed {r['seed']:3d} | Load FA: {r['load_step_fa_pct']:6.2f}% | Input FA: {r['input_step_fa_pct']:6.2f}% | Drift Det: {r['cap_drift_det_pct']:6.2f}%")
    print(f"3-Seed Mean | Load FA: {means['load_step_fa_mean_pct']:6.2f}% | Input FA: {means['input_step_fa_mean_pct']:6.2f}% | Drift Det: {means['cap_drift_det_mean_pct']:6.2f}%")


if __name__ == "__main__":
    main()
