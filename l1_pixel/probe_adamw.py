"""Probe: does L1 induce spatial sparsity if we use AdamW instead of Muon?

Single run, λ=0.05 (functional), λ_l1=10.0 (the value where Muon was already
shrinking magnitudes hard but not creating structural sparsity).
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from image import Model, MNIST  # noqa: E402
from image.sparse import Model as Sparse  # noqa: E402
from image.model import _collator  # noqa: E402

OUT = REPO / "l1_pixel" / "probe_adamw"
OUT.mkdir(parents=True, exist_ok=True)
BASELINE = REPO / "baseline"

device = "mps" if torch.backends.mps.is_available() else "cpu"
import os
os.chdir(REPO / "exercises")
train = MNIST(train=True, device=device); test = MNIST(train=False, device=device)
model = Model.from_config(epochs=20).to(device)
model.load_state_dict(torch.load(BASELINE / "model.pt", map_location=device))
model.eval()


def effective_support(P_pix):
    abs_p = P_pix.abs()
    return ((abs_p.sum(dim=0).pow(2)) /
            abs_p.pow(2).sum(dim=0).clamp(min=1e-12)).mean().item()


def frac_below_5pct(P_pix):
    col_max = P_pix.abs().max(dim=0, keepdim=True).values.clamp(min=1e-12)
    return ((P_pix.abs() / col_max) < 0.05).float().mean().item()


# AdamW with smaller lr — Adam typically needs ~10× smaller than Muon for stability
LAMBDA_F = 0.05
LAMBDA_L1 = 10.0
LR = 3e-3
STEPS = 800  # AdamW converges slower; give it more steps

sparse = Sparse.from_config(rank=64).to(device).bind(model)
optimizer = torch.optim.AdamW(sparse.parameters(), lr=LR, weight_decay=0.0)
scheduler = CosineAnnealingLR(optimizer, T_max=STEPS)

loader = DataLoader(train, batch_size=2048, shuffle=True, drop_last=True,
                    collate_fn=_collator(transform=None))
batch_iter = iter(loader)

torch.set_grad_enabled(True)
for _ in tqdm(range(STEPS), desc=f"AdamW λ_l1={LAMBDA_L1}"):
    try:
        x, _ = next(batch_iter)
    except StopIteration:
        batch_iter = iter(loader); x, _ = next(batch_iter)

    w_loss = 1 - sparse.similarity(model)
    with torch.no_grad():
        target = model(x)
    pred = sparse(x)
    mse = (pred - target).pow(2).mean()
    f_loss = mse / target.detach().pow(2).mean().clamp(min=1e-8)

    P_pix = sparse.w_e.T @ sparse.P
    N_pix = sparse.w_e.T @ sparse.N
    l1_term = 0.5 * (P_pix.abs().mean() + N_pix.abs().mean())

    loss = (1 - LAMBDA_F) * w_loss + LAMBDA_F * f_loss + LAMBDA_L1 * l1_term
    optimizer.zero_grad(); loss.backward()
    optimizer.step(); scheduler.step()
torch.set_grad_enabled(False)

with torch.no_grad():
    ol = model(test.x); sl = sparse(test.x)
    sparse_acc = (sl.argmax(-1) == test.y).float().mean().item()
    agreement = (sl.argmax(-1) == ol.argmax(-1)).float().mean().item()
    cos = sparse.similarity(model).item()
    Pp = sparse.w_e.T @ sparse.P
    Np = sparse.w_e.T @ sparse.N
    es_p = effective_support(Pp)
    es_n = effective_support(Np)
    zp = frac_below_5pct(Pp)

    P, N = sparse.P.data, sparse.N.data
    sigma = ((P.norm(dim=0) ** 2 + N.norm(dim=0) ** 2)
             * sparse.down.norm(dim=0)).cpu()
    sigma, idx = sigma.sort(descending=True)
    Pp_s = Pp[:, idx].cpu(); Np_s = Np[:, idx].cpu()
    down_s = sparse.down.data[:, idx].cpu()
    down_s = down_s / down_s.norm(dim=0, keepdim=True).clamp(min=1e-8)

print(f"sparse_acc={sparse_acc:.4f} agree={agreement:.4f} cos={cos:.4f}")
print(f"eff_supp P/N = {es_p:.0f}/{es_n:.0f}  zero%(P) = {zp*100:.1f}%")

# top-8 viz
K = 8
fig, axes = plt.subplots(3, K, figsize=(K * 1.4, 4.4),
                         gridspec_kw=dict(hspace=0.15, wspace=0.1))
for i in range(K):
    p = Pp_s[:, i].view(28, 28).flip(0).numpy()
    n = Np_s[:, i].view(28, 28).flip(0).numpy()
    axes[0, i].imshow(p, cmap="RdBu_r",
                      vmin=-np.abs(p).max() - 1e-8, vmax=np.abs(p).max() + 1e-8,
                      origin="lower")
    axes[1, i].imshow(n, cmap="RdBu_r",
                      vmin=-np.abs(n).max() - 1e-8, vmax=np.abs(n).max() + 1e-8,
                      origin="lower")
    axes[2, i].bar(np.arange(10), down_s[:, i].numpy(), color="gray")
    axes[2, i].set_xticks(np.arange(10))
    axes[2, i].set_xticklabels(np.arange(10), fontsize=6)
    axes[2, i].set_ylim(-1, 1)
    for r in (0, 1):
        axes[r, i].set_xticks([]); axes[r, i].set_yticks([])
    axes[0, i].set_title(f"σ={sigma[i].item():.2f}", fontsize=7)
axes[0, 0].set_ylabel("P (+)", fontsize=8)
axes[1, 0].set_ylabel("N (−)", fontsize=8)
axes[2, 0].set_ylabel("logits", fontsize=8)
fig.suptitle(
    f"PROBE AdamW λ_l1={LAMBDA_L1}: acc={sparse_acc:.3f}, agree={agreement:.3f}, "
    f"cos={cos:.3f}, eff_supp={es_p:.0f}", fontsize=10)
fig.savefig(OUT / "probe_components.png", dpi=140, bbox_inches="tight")
plt.close(fig)

(OUT / "probe_metrics.json").write_text(json.dumps({
    "optimizer": "AdamW", "lr": LR, "steps": STEPS,
    "lambda_f": LAMBDA_F, "lambda_l1": LAMBDA_L1,
    "sparse_acc": sparse_acc, "agreement": agreement, "cosine": cos,
    "eff_support_P": es_p, "eff_support_N": es_n,
    "frac_below_5pct_P": zp,
}, indent=2))
print(f"saved → {OUT}")
