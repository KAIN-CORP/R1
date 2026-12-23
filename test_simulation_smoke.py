import numpy as np
import torch
from week1_starter_split import NOMINAL, buck_rhs, sim_traj, nom_rhs_t, rk4_step, ResidualNet

def test_simulation_and_integrator():
    t = np.linspace(0, 0.0005, 25)
    y, u = sim_traj(NOMINAL, t, noise_std=(0, 0))
    assert y.shape == u.shape == (25, 2)
    assert np.isfinite(y).all() and np.isfinite(u).all()
    x = torch.tensor(y[:1], dtype=torch.float32)
    control = torch.tensor(u[:1])
    assert torch.isfinite(nom_rhs_t(x, control)).all()
    result = rk4_step(ResidualNet(), x, control, control, 1e-6, torch.tensor([2., 20.]))
    assert result.shape == x.shape and torch.isfinite(result).all()
