"""λ_l1 sweep for pixel-space L1 regularization.

Same recipe as functional run (λ=0.05) plus:
    + λ_l1 · 0.5 · (mean(|w_e^T P|) + mean(|w_e^T N|))

Goal: find a λ_l1 that produces visibly localized patterns without
collapsing reconstruction (agreement_rate ≥ 0.99, cosine ≥ 0.85).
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

OUT = REPO / "l1_pixel" / "sweep"
OUT.mkdir(parents=True, exist_ok=True)
BASELINE = REPO / "baseline"

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device={device}")

import os
os.chdir(REPO / "exercises")
train = MNIST(train=True, device=device)
test = MNIST(train=False, device=device)

model = Model.from_config(epochs=20).to(device)
model.load_state_dict(torch.load(BASELINE / "model.pt", map_location=device))
model.eval()

LAMBDA_F = 0.05
L1_VALUES = [0.0, 1.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
BATCH = 2048
STEPS = 200


def effective_support(P_pix):
    """Inverse participation ratio per column → mean over components.
    Returns mean # of pixels effectively in support. Range [1, n_pixels]."""
    abs_p = P_pix.abs()
    num = abs_p.sum(dim=0).pow(2)
    den = abs_p.pow(2).sum(dim=0).clamp(min=1e-12)
    return (num / den).mean().item()


def frac_below_5pct(P_pix):
    """Per-column fraction of pixels with |P_pix| < 5% of column max, then mean."""
    col_max = P_pix.abs().max(dim=0, keepdim=True).values.clamp(min=1e-12)
    return ((P_pix.abs() / col_max) < 0.05).float().mean().item()


results = []
canonical_components = {}  # for visualization grid

for l1 in L1_VALUES:
    sparse = Sparse.from_config(rank=64).to(device).bind(model)
    optimizer = torch.optim.Muon(sparse.parameters(), lr=0.02, momentum=0.95)
    scheduler = CosineAnnealingLR(optimizer, T_max=STEPS)

    loader = DataLoader(train, batch_size=BATCH, shuffle=True,
                        drop_last=True, collate_fn=_collator(transform=None))
    batch_iter = iter(loader)

    torch.set_grad_enabled(True)
    final_l1_term = 0.0
    for _ in tqdm(range(STEPS), desc=f"λ_l1={l1}"):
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

        loss = (1 - LAMBDA_F) * w_loss + LAMBDA_F * f_loss + l1 * l1_term
        optimizer.zero_grad(); loss.backward()
        optimizer.step(); scheduler.step()
        final_l1_term = l1_term.item()
    torch.set_grad_enabled(False)

    with torch.no_grad():
        ol = model(test.x); sl = sparse(test.x)
        oa = ol.argmax(-1); sa = sl.argmax(-1)
        sparse_acc = (sa == test.y).float().mean().item()
        agreement = (sa == oa).float().mean().item()
        cos = sparse.similarity(model).item()
        mse = (sl - ol).pow(2).mean().item()
        kl = F.kl_div(F.log_softmax(sl, -1), F.softmax(ol, -1),
                      reduction="batchmean").item()

        P, N = sparse.P.data, sparse.N.data
        Pp = sparse.w_e.T @ P; Np = sparse.w_e.T @ N
        ovl_pix = ((Pp * Np).sum(dim=0).abs()
                   / (Pp.norm(dim=0) * Np.norm(dim=0)).clamp(min=1e-8)).cpu()

        eff_supp_p = effective_support(Pp)
        eff_supp_n = effective_support(Np)
        zero_p = frac_below_5pct(Pp)
        zero_n = frac_below_5pct(Np)

        sigma = ((P.norm(dim=0) ** 2 + N.norm(dim=0) ** 2)
                 * sparse.down.norm(dim=0)).cpu()
        sigma, idx = sigma.sort(descending=True)

        # save top-8 pixel-space patterns for the viz grid
        Pp_sorted = Pp[:, idx].cpu()
        Np_sorted = Np[:, idx].cpu()
        canonical_components[l1] = (Pp_sorted, Np_sorted)

    print(f"λ_l1={l1:<6} acc={sparse_acc:.4f} agree={agreement:.4f} "
          f"mse={mse:.5f} cos={cos:.4f} "
          f"eff_supp(P/N)={eff_supp_p:.0f}/{eff_supp_n:.0f} "
          f"zero%(P/N)={zero_p*100:.0f}/{zero_n*100:.0f} "
          f"PN_ovl={ovl_pix.mean():.3f} l1_term={final_l1_term:.5f}")

    results.append({
        "lambda_l1": l1,
        "lambda_f": LAMBDA_F,
        "sparse_acc": sparse_acc,
        "agreement": agreement,
        "logit_mse": mse,
        "logit_kl": kl,
        "cosine": cos,
        "eff_support_P": eff_supp_p,
        "eff_support_N": eff_supp_n,
        "frac_below_5pct_P": zero_p,
        "frac_below_5pct_N": zero_n,
        "PN_overlap_pix_mean": ovl_pix.mean().item(),
        "PN_overlap_pix_p90": ovl_pix.quantile(0.9).item(),
        "PN_overlap_pix_max": ovl_pix.max().item(),
        "sigma_top8_share": float(sigma[:8].sum() / sigma.sum()),
        "sigma_sum": float(sigma.sum()),
        "l1_term_final": final_l1_term,
    })

(OUT / "sweep_l1_metrics.json").write_text(json.dumps(results, indent=2))

# ---------- trade-off curves vs λ_l1 ----------
l1s = np.array([r["lambda_l1"] for r in results])
acc = np.array([r["sparse_acc"] for r in results])
agree = np.array([r["agreement"] for r in results])
mse = np.array([r["logit_mse"] for r in results])
cos = np.array([r["cosine"] for r in results])
es_p = np.array([r["eff_support_P"] for r in results])
es_n = np.array([r["eff_support_N"] for r in results])
zp = np.array([r["frac_below_5pct_P"] for r in results])
zn = np.array([r["frac_below_5pct_N"] for r in results])
ovl = np.array([r["PN_overlap_pix_mean"] for r in results])
top8 = np.array([r["sigma_top8_share"] for r in results])

# x-axis: use symlog so 0 shows
x = l1s.copy()
x_label_pos = np.arange(len(l1s))
x_labels = [f"{v:g}" for v in l1s]

fig, axes = plt.subplots(2, 2, figsize=(11, 7))

ax = axes[0, 0]
ax.plot(x_label_pos, es_p, "o-", color="#36c", label="P")
ax.plot(x_label_pos, es_n, "s-", color="#c64", label="N")
ax.set_xticks(x_label_pos); ax.set_xticklabels(x_labels)
ax.set_xlabel("λ_l1"); ax.set_ylabel("effective support (# pixels)")
ax.set_title("Locality: effective support (lower = more local)")
ax.axhline(784, color="gray", linestyle=":", alpha=0.5, label="full image")
ax.legend(); ax.grid(alpha=0.3)

ax = axes[0, 1]
ax.plot(x_label_pos, zp * 100, "o-", color="#36c", label="P")
ax.plot(x_label_pos, zn * 100, "s-", color="#c64", label="N")
ax.set_xticks(x_label_pos); ax.set_xticklabels(x_labels)
ax.set_xlabel("λ_l1"); ax.set_ylabel("% pixels below 5% of max")
ax.set_title("Sparsity: pixels effectively zero")
ax.legend(); ax.grid(alpha=0.3); ax.set_ylim(0, 100)

ax = axes[1, 0]
ax.plot(x_label_pos, cos, "o-", color="#3a7", label="cosine(B, B̂)")
ax.plot(x_label_pos, agree, "s-", color="#c64", label="agreement")
ax.plot(x_label_pos, acc, "^-", color="#36c", label="sparse_acc", alpha=0.6)
ax.set_xticks(x_label_pos); ax.set_xticklabels(x_labels)
ax.set_xlabel("λ_l1"); ax.set_ylabel("")
ax.set_title("Reconstruction quality")
ax.set_ylim(0, 1.05); ax.legend(); ax.grid(alpha=0.3)

ax = axes[1, 1]
ax.plot(x_label_pos, ovl, "o-", color="#36c", label="PN overlap (mean)")
ax.plot(x_label_pos, top8, "s-", color="#888", label="σ top-8 share")
ax.set_xticks(x_label_pos); ax.set_xticklabels(x_labels)
ax.set_xlabel("λ_l1"); ax.set_ylabel("")
ax.set_title("Side effects: overlap & spectrum sharpness")
ax.legend(); ax.grid(alpha=0.3)

fig.suptitle("λ_l1 sweep — pixel-space L1 trade-offs", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "sweep_l1_curves.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# ---------- visualization grid: top-4 components × all λ_l1 ----------
K = 4
fig, axes = plt.subplots(2 * len(L1_VALUES), K, figsize=(K * 1.4, 2 * len(L1_VALUES) * 1.4),
                         gridspec_kw=dict(hspace=0.05, wspace=0.05))
for row, l1 in enumerate(L1_VALUES):
    Pp, Np = canonical_components[l1]
    for i in range(K):
        p = Pp[:, i].view(28, 28).flip(0).numpy()
        n = Np[:, i].view(28, 28).flip(0).numpy()
        vmax_p = np.abs(p).max() + 1e-8
        vmax_n = np.abs(n).max() + 1e-8
        axes[2 * row, i].imshow(p, cmap="RdBu_r", vmin=-vmax_p, vmax=vmax_p, origin="lower")
        axes[2 * row + 1, i].imshow(n, cmap="RdBu_r", vmin=-vmax_n, vmax=vmax_n, origin="lower")
        axes[2 * row, i].set_xticks([]); axes[2 * row, i].set_yticks([])
        axes[2 * row + 1, i].set_xticks([]); axes[2 * row + 1, i].set_yticks([])
    axes[2 * row, 0].set_ylabel(f"λ_l1={l1:g}\nP", fontsize=7)
    axes[2 * row + 1, 0].set_ylabel("N", fontsize=7)
fig.suptitle("Top-4 components × λ_l1", fontsize=10, y=0.995)
fig.savefig(OUT / "sweep_l1_components_grid.png", dpi=140, bbox_inches="tight")
plt.close(fig)

print(f"\nsaved → {OUT}")
