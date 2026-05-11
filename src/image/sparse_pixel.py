"""Pixel-space variant of image/sparse.py.

Symmetric (P, N) parametrization with parameters living directly in
[d_input, rank] pixel space. No embedding projection — L1/TV gradients
land directly on each pixel rather than diffusing through w_e.T.
"""
import torch
from torch import nn

from transformers import PretrainedConfig, PreTrainedModel
from einops import einsum


class Config(PretrainedConfig):
    def __init__(
        self,
        rank: int = 64,
        d_input: int = 784,
        d_output: int = 10,
        seed: int = 42,
        **kwargs,
    ):
        self.rank = rank
        self.d_input = d_input
        self.d_output = d_output
        self.seed = seed
        super().__init__(**kwargs)


class Model(PreTrainedModel):
    config_class = Config

    def __init__(self, config):
        super().__init__(config)
        torch.manual_seed(config.seed)

        self.P = nn.Parameter(torch.randn(config.d_input, config.rank) / config.d_input**0.5)
        self.N = nn.Parameter(torch.randn(config.d_input, config.rank) / config.d_input**0.5)
        self.down = nn.Parameter(torch.randn(config.d_output, config.rank) / config.d_output**0.5)

    @classmethod
    def from_config(cls, *args, **kwargs):
        return cls(Config(*args, **kwargs))

    def forward(self, x):
        x = x.flatten(start_dim=1)  # [batch, d_input], no embedding
        return ((x @ self.P) ** 2 - (x @ self.N) ** 2) @ self.down.T

    def tensor(self):
        """Symmetric pixel-space CPD tensor: [c, d_input, d_input]."""
        pos = einsum(self.down, self.P, self.P, "c r, i r, j r -> c i j")
        neg = einsum(self.down, self.N, self.N, "c r, i r, j r -> c i j")
        return pos - neg

    def similarity(self, original):
        """Cosine vs original tensor lifted to pixel space via w_e."""
        wl, wr = original.w_lr[0].unbind()
        wl = wl @ original.w_e          # [d_hidden, d_input]
        wr = wr @ original.w_e
        target = einsum(original.w_u, wl, wr, "c o, o i, o j -> c i j")
        target = 0.5 * (target + target.mT)
        pred = self.tensor()
        return einsum(target, pred, "c i j, c i j ->") / (target.norm() * pred.norm())

    def decompose(self):
        """No projection needed — P, N already in pixel space."""
        sigma = (self.P.norm(dim=0) ** 2 + self.N.norm(dim=0) ** 2) * self.down.norm(dim=0)
        idx = sigma.argsort(descending=True)
        P_pix = self.P.data[:, idx]
        N_pix = self.N.data[:, idx]
        down = self.down.data[:, idx]
        P_pix = P_pix / P_pix.norm(dim=0, keepdim=True).clamp(min=1e-8)
        N_pix = N_pix / N_pix.norm(dim=0, keepdim=True).clamp(min=1e-8)
        down = down / down.norm(dim=0, keepdim=True).clamp(min=1e-8)
        return P_pix, N_pix, down, sigma[idx]
