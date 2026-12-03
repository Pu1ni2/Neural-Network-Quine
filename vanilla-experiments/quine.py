import math

import torch
import torch.nn.functional as F
from torch import nn


def self_replicating_quotient(loss, n):
    """Paper's quotient: -ln(MSE), i.e. log-odds vs. a Uniform[-0.5, 0.5] output landing in a width-MSE window.

    Reproduces the paper's 6.44 (loss 32.10) and 10.06 (loss 0.86) for n = 20,100.
    """
    return -math.log(loss / n) if loss > 0 else math.inf


def quantized_quotient(acc, bits):
    """Discrete analogue: log-odds of an exact code match vs. a uniformly random b-bit code (p = 2^-b).

    0 = chance, ln(2^b) (2.77 for 4 bits) = every weight reproduced exactly.
    """
    return math.log(acc * 2 ** bits) if acc > 0 else -math.inf


def proj_dim_for(params, hidden, layers=3):
    """Projection width d giving the closest parameter count to `params`: n = h*d + h*h + h (3 layers),
    h*d + h (2 layers) or d (1 layer)."""
    if layers == 1:
        return params
    rest = hidden * hidden + hidden if layers == 3 else hidden
    return max(1, round((params - rest) / hidden))


def fake_quant(x, scale, bits):
    """Round to a signed `bits`-bit grid {-2^(b-1), ..., 2^(b-1) - 1} * scale; straight-through gradient."""
    qmax = 2 ** (bits - 1)
    q = torch.clamp(torch.round(x / scale), -qmax, qmax - 1) * scale
    return x + (q - x).detach()


def exact_quine_alpha(P, lo=0.01, hi=2.0, steps=400):
    """Smallest projection scale alpha in [lo, hi] at which S = SELU(alpha P) has eigenvalue exactly 1.

    For a single linear readout f(c) = w . S_c, a quine is S w = w, so this is where an exact
    non-trivial quine exists. Scans det(S - I) for a sign change, then bisects. None if no crossing.
    """
    P = P.double().cpu()
    eye = torch.eye(len(P), dtype=P.dtype)
    sign = lambda a: torch.linalg.slogdet(F.selu(a * P) - eye)[0].item()
    grid = torch.linspace(lo, hi, steps).tolist()
    for a, b in zip(grid, grid[1:]):
        if sign(a) != sign(b):
            sa = sign(a)
            while b - a > 1e-12:
                m = (a + b) / 2
                a, b = (m, b) if sign(m) == sa else (a, m)
            return (a + b) / 2
    return None


class VanillaQuine(nn.Module):
    """One-hot coordinate -> fixed random projection (width d) -> h -> h -> 1, SELU, no biases.

    Trainable: h x d, h x h and 1 x h matrices, n = h*d + h*h + h params. Defaults (h = d = 100)
    give 20,100 params, matching the paper.

    With `layers=1` the only trainable layer is the 1 x d readout of SELU(projection), so n = d and
    f(c) = w . SELU(P_c): linear in w, a quine is an eigenvector of SELU(P) with eigenvalue 1.
    With `layers=2` it is projection -> h -> 1, n = h*d + h.

    With `bits`, the network runs on fake-quantized weights (latent float weights, straight-through
    gradient) and its outputs are rounded to the same grid, so a quine must reproduce the integer codes.
    `quant_scale` is "fixed" (grid step frozen at init) or "dynamic" (max |w| maps to the top code).
    """

    def __init__(self, hidden=100, proj_dim=None, init="he_uniform", proj_std=0.1, bits=None,
                 quant_scale="fixed", layers=3):
        super().__init__()
        proj_dim = proj_dim or hidden
        self.config = dict(hidden=hidden, proj_dim=proj_dim, init=init, proj_std=proj_std, bits=bits,
                           quant_scale=quant_scale, layers=layers)
        self.bits, self.quant_scale, self.layers = bits, quant_scale, layers
        if layers == 1:
            self.shapes = [(1, proj_dim)]
        elif layers == 2:
            self.shapes = [(hidden, proj_dim), (1, hidden)]
        elif layers == 3:
            self.shapes = [(hidden, proj_dim), (hidden, hidden), (1, hidden)]
        else:
            raise ValueError(layers)
        self.sizes = [r * c for r, c in self.shapes]
        self.n = sum(self.sizes)
        self.theta = nn.Parameter(torch.empty(self.n))
        self.register_buffer("proj", torch.randn(self.n, proj_dim) * proj_std)
        self.register_buffer("fixed_scale", torch.ones(()))
        self.reset(init)

    @classmethod
    def load(cls, path):
        ckpt = torch.load(path, map_location="cpu")
        model = cls(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        return model

    def checkpoint(self):
        return {"config": self.config, "state_dict": self.state_dict()}

    @torch.no_grad()
    def set_proj_std(self, std):
        self.proj.mul_(std / self.config["proj_std"])
        self.config["proj_std"] = std

    @torch.no_grad()
    def reset(self, init):
        for w in self.weights(self.theta, quantize=False):
            if init == "he":
                nn.init.kaiming_normal_(w, nonlinearity="linear" if w.shape[0] == 1 else "relu")
            elif init == "lecun":
                nn.init.normal_(w, std=1 / math.sqrt(w.shape[1]))
            elif init == "he_uniform":
                nn.init.kaiming_uniform_(w, a=math.sqrt(5))
            else:
                raise ValueError(init)
        if self.bits:
            self.fixed_scale.copy_(self._max_scale(self.theta))

    def _max_scale(self, theta):
        return theta.detach().abs().max().clamp_min(1e-12) / (2 ** (self.bits - 1) - 1)

    def scale(self, theta=None):
        theta = self.theta if theta is None else theta
        return self.fixed_scale if self.quant_scale == "fixed" else self._max_scale(theta)

    def quantize(self, x, scale):
        return fake_quant(x, scale, self.bits) if self.bits else x

    def weights(self, theta=None, quantize=True):
        theta = self.theta if theta is None else theta
        if quantize and self.bits:
            theta = self.quantize(theta, self.scale(theta))
        return [p.view(s) for p, s in zip(theta.split(self.sizes), self.shapes)]

    def target(self, detach=True):
        """What the network should output: its own (quantized) weights."""
        theta = self.theta.detach() if detach else self.theta
        return self.quantize(theta, self.scale(theta))

    def forward(self, idx, theta=None):
        theta = self.theta if theta is None else theta
        *hidden, readout = self.weights(theta)
        x = F.selu(self.proj[idx])
        for w in hidden:
            x = F.selu(x @ w.T)
        out = (x @ readout.T).squeeze(-1)
        return self.quantize(out, self.scale(theta))

    def predict_all(self, theta=None, chunk=4096):
        idx = torch.arange(self.n, device=self.theta.device)
        return torch.cat([self(i, theta) for i in idx.split(chunk)])

    @torch.no_grad()
    def metrics(self):
        pred, theta = self.predict_all(), self.target()
        diff = pred - theta
        loss = diff.pow(2).sum().item()
        zero_loss = theta.pow(2).sum().item()
        m = {
            "loss": loss,
            "rel_loss": loss / zero_loss if zero_loss > 0 else math.nan,
            "corr": torch.corrcoef(torch.stack([pred, theta]))[0, 1].nan_to_num().item(),
            "quotient": self_replicating_quotient(loss, self.n),
            "quotient_zero": self_replicating_quotient(zero_loss, self.n),
            "rms_margin": math.sqrt(loss / self.n),
            "margin": diff.abs().mean().item(),
            "mean_abs_w": theta.abs().mean().item(),
            "pred_std": pred.std().item(),
            "w_std": theta.std().item(),
        }
        if self.bits:
            s = self.scale()
            codes, pred_codes = torch.round(theta / s), torch.round(pred / s)
            acc, acc_zero = (codes == pred_codes).float().mean().item(), (codes == 0).float().mean().item()
            m.update({
                "quotient_mse": m["quotient"],
                "quotient": quantized_quotient(acc, self.bits),
                "quotient_zero": quantized_quotient(acc_zero, self.bits),
                "scale": s.item(),
                "acc": acc,
                "acc_zero": acc_zero,
                "acc_mode": (codes == codes.mode().values).float().mean().item(),
                "code_err": (codes - pred_codes).abs().mean().item(),
                "distinct_codes": codes.unique().numel(),
            })
        if self.layers == 1:
            # Best possible non-trivial readout: smallest right singular vector of S - I. When S has
            # eigenvalue 1 this is the exact quine and min_rel_loss = 0.
            S = F.selu(self.proj.double())
            _, sv, vh = torch.linalg.svd(S - torch.eye(self.n, dtype=S.dtype, device=S.device))
            v = vh[-1].to(theta.dtype)
            m.update({
                "min_rel_loss": sv[-1].pow(2).item(),
                "cos_exact": (theta @ v).abs().item() / theta.norm().clamp_min(1e-30).item(),
            })
        return m

    @torch.no_grad()
    def regenerate(self):
        self.theta.copy_(self.predict_all())
