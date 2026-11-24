import math

import torch
import torch.nn.functional as F
from torch import nn


def self_replicating_quotient(loss, n):
    """Paper's quotient: -ln(MSE), i.e. log-odds vs. a Uniform[-0.5, 0.5] output landing in a width-MSE window.

    Reproduces the paper's 6.44 (loss 32.10) and 10.06 (loss 0.86) for n = 20,100.
    """
    return -math.log(loss / n)


class VanillaQuine(nn.Module):
    """One-hot coordinate -> fixed random projection -> 100 -> 100 -> 1, SELU, no biases.

    Trainable: two 100x100 matrices and a 100x1 output = 20,100 params, matching the paper.
    """

    def __init__(self, hidden=100, init="he_uniform", proj_std=0.1):
        super().__init__()
        self.shapes = [(hidden, hidden), (hidden, hidden), (1, hidden)]
        self.sizes = [r * c for r, c in self.shapes]
        self.n = sum(self.sizes)
        self.theta = nn.Parameter(torch.empty(self.n))
        self.register_buffer("proj", torch.randn(self.n, hidden) * proj_std)
        self.reset(init)

    @torch.no_grad()
    def reset(self, init):
        for w in self.weights():
            if init == "he":
                nn.init.kaiming_normal_(w, nonlinearity="linear" if w.shape[0] == 1 else "relu")
            elif init == "lecun":
                nn.init.normal_(w, std=1 / math.sqrt(w.shape[1]))
            elif init == "he_uniform":
                nn.init.kaiming_uniform_(w, a=math.sqrt(5))
            else:
                raise ValueError(init)

    def weights(self, theta=None):
        theta = self.theta if theta is None else theta
        return [p.view(s) for p, s in zip(theta.split(self.sizes), self.shapes)]

    def forward(self, idx, theta=None):
        w1, w2, w3 = self.weights(theta)
        x = F.selu(self.proj[idx])
        x = F.selu(x @ w1.T)
        x = F.selu(x @ w2.T)
        return (x @ w3.T).squeeze(-1)

    def predict_all(self, theta=None, chunk=4096):
        idx = torch.arange(self.n, device=self.theta.device)
        return torch.cat([self(i, theta) for i in idx.split(chunk)])

    @torch.no_grad()
    def metrics(self):
        pred, theta = self.predict_all(), self.theta
        diff = pred - theta
        loss = diff.pow(2).sum().item()
        zero_loss = theta.pow(2).sum().item()
        return {
            "loss": loss,
            "rel_loss": loss / zero_loss,
            "corr": torch.corrcoef(torch.stack([pred, theta]))[0, 1].item(),
            "quotient": self_replicating_quotient(loss, self.n),
            "quotient_zero": self_replicating_quotient(zero_loss, self.n),
            "rms_margin": math.sqrt(loss / self.n),
            "margin": diff.abs().mean().item(),
            "mean_abs_w": theta.abs().mean().item(),
            "pred_std": pred.std().item(),
            "w_std": theta.std().item(),
        }

    @torch.no_grad()
    def regenerate(self):
        self.theta.copy_(self.predict_all())
