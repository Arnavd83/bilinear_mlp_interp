import torch
from torch import nn

from transformers import PretrainedConfig, PreTrainedModel
from einops import einsum


class Config(PretrainedConfig):
    def __init__(
        self,
        rank: int = 64,
        d_input: int = 784,
        d_hidden: int = 256,
        d_output: int = 10,
        seed: int = 42,
        **kwargs,
    ):
        self.rank = rank
        self.d_input = d_input
        self.d_hidden = d_hidden
        self.d_output = d_output
        self.seed = seed
        super().__init__(**kwargs)


class Model(PreTrainedModel):
    config_class = Config

    def __init__(self, config):
        super().__init__(config)
        torch.manual_seed(config.seed)

        # Symmetric (P, N) parametrization: each component contributes
        # (P·x)^2 - (N·x)^2 to the bilinear form.
        self.P = nn.Parameter(torch.randn(config.d_hidden, config.rank) / config.d_hidden**0.5)
        self.N = nn.Parameter(torch.randn(config.d_hidden, config.rank) / config.d_hidden**0.5)
        self.down = nn.Parameter(torch.randn(config.d_output, config.rank) / config.d_output**0.5)
        self.register_buffer("w_e", torch.zeros(config.d_hidden, config.d_input))

    @classmethod
    def from_config(cls, *args, **kwargs):
        return cls(Config(*args, **kwargs))

    def bind(self, original):
        self.w_e = original.w_e.detach().clone().to(self.P.device)
        return self

    def forward(self, x):
        x = x.flatten(start_dim=1) @ self.w_e.T
        return ((x @ self.P) ** 2 - (x @ self.N) ** 2) @ self.down.T

    def tensor(self):
        """Symmetric-by-construction CPD tensor: B[c,i,j] = Σ_r D[c,r] (P[i,r]P[j,r] - N[i,r]N[j,r])."""
        pos = einsum(self.down, self.P, self.P, "c r, i r, j r -> c i j")
        neg = einsum(self.down, self.N, self.N, "c r, i r, j r -> c i j")
        return pos - neg

    def similarity(self, original):
        wl, wr = original.w_lr[0].unbind()
        target = einsum(original.w_u, wl, wr, "c o, o i, o j -> c i j")
        target = 0.5 * (target + target.mT)  # original tensor isn't symmetric — must project
        pred = self.tensor()                  # already symmetric
        return einsum(target, pred, "c i j, c i j ->") / (target.norm() * pred.norm())

    def decompose(self):
        """Return (P_pix, N_pix, down, sigma) sorted by sigma — patterns projected to pixel space."""
        sigma = (self.P.norm(dim=0) ** 2 + self.N.norm(dim=0) ** 2) * self.down.norm(dim=0)
        idx = sigma.argsort(descending=True)
        P_pix = self.w_e.T @ self.P.data
        N_pix = self.w_e.T @ self.N.data
        P_pix = P_pix[:, idx] / P_pix[:, idx].norm(dim=0, keepdim=True).clamp(min=1e-8)
        N_pix = N_pix[:, idx] / N_pix[:, idx].norm(dim=0, keepdim=True).clamp(min=1e-8)
        down = self.down.data[:, idx] / self.down.data[:, idx].norm(dim=0, keepdim=True).clamp(min=1e-8)
        return P_pix, N_pix, down, sigma[idx]
