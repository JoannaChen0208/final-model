import torch
import torch.nn as nn


class FixedEffectNet(nn.Module):
    def __init__(
        self,
        p,
        output_dim=2,
        hidden_dims=(100, 50, 25, 12),
        dropout=0.25,
    ):
        super().__init__()

        layers = []
        in_dim = p

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(p=dropout),
            ])
            in_dim = hidden_dim

        layers.append(nn.Linear(in_dim, output_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# ---------------- shared by every neural-network model in the comparison ----------------

def y_scale(data, split="train"):
    """Training SD of the outcome (ddof 0). Every network model fits y / s and maps its outputs
    back (means x s, variances x s^2). Scale only, no centering: the proposed model's fixed
    effect f(x)'psi(t) has no free constant, so centering would change its structure."""
    import numpy as np
    return max(float(np.std(np.asarray(data[f"{split}/obs_y"], float))), 1e-10)


def scaled_y(data, s, splits=("train", "val")):
    """Shallow copy of the data dict with obs_y divided by s on the given splits."""
    import numpy as np
    out = dict(data)
    for sp in splits:
        out[f"{sp}/obs_y"] = np.asarray(data[f"{sp}/obs_y"], float) / s
    return out


def decay_groups(module, weight_decay):
    """AdamW parameter groups: weight decay on weight matrices only; biases (1-d) are not decayed."""
    decay = [p for p in module.parameters() if p.ndim >= 2]
    no_decay = [p for p in module.parameters() if p.ndim < 2]
    return [{"params": decay, "weight_decay": float(weight_decay)},
            {"params": no_decay, "weight_decay": 0.0}]
