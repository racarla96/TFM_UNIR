from __future__ import annotations

import torch
import torch.nn as nn

def rk4_step(func, t, y, dt):
    k1 = func(t, y)
    k2 = func(t + dt / 2, y + dt * k1 / 2)
    k3 = func(t + dt / 2, y + dt * k2 / 2)
    k4 = func(t + dt, y + dt * k3)
    return y + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def odeint_rk4(func, y0, t_eval):
    y = y0
    ys = [y0]
    for i in range(len(t_eval) - 1):
        dt = t_eval[i + 1] - t_eval[i]
        y = rk4_step(func, t_eval[i], y, dt)
        ys.append(y)
    return torch.stack(ys, dim=1)


class ODEFunc(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, t, y):
        return self.net(y)


def load_checkpoint(model, checkpoint_path, device):
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded checkpoint: {checkpoint_path}")
        return checkpoint
    return None


def save_checkpoint(model, checkpoint_path, history=None, metadata=None):
    payload = {"model_state_dict": model.state_dict()}
    if history is not None:
        payload["history"] = history
    if metadata is not None:
        payload["metadata"] = metadata
    torch.save(payload, checkpoint_path)
    print(f"Saved checkpoint: {checkpoint_path}")