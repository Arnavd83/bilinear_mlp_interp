"""Combined (λ_l1, λ_tv) mini-grid sweep with scale constraint.

Tests whether L1 (locality) and TV (smoothness) compose constructively as
the suggestion predicts: "smooth localized patterns" instead of just
"slightly more local" or "slightly smoother."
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

OUT = REPO / "tv_pixel" / "sweep_l1_tv"
OUT.mkdir(parents=True, exist_ok=True)
BASELINE = REPO / "baseline"

device = "mps" if torch.backends.mps.is_available() else "cpu"
import os; os.chdir(REPO / "exercises")
train = MNIST(train=True, device=device); test = MNIST(train=False, device=device)
model = Model.from_config(epochs=20).to(device)
model.load_state_dict(torch.load(BASELINE / "model.pt", map_location=device))
model.eval()

LAMBDA_F = 0.05
TARGET_NORM = 4.5
GRID = [
    (0.0, 0.0),    # baseline (functional + scale only)
    (10.0, 0.0),   # L1 only
    (0.0, 10.0),   # TV only
    (1.0, 1.0),
    (1.0, 10.0),
    (10.0, 1.0),
    (10.0, 10.0),  # full combined
]
BATCH = 2048; STEPS = 200


def to_image(P_pix, rank):
    return P_pix.T.view(rank, 28, 28)


def tv_term(P_img):
    dh = (P_img[..., 1:, :] - P_img[..., :-1, :]).abs().mean()
    dw = (P_img[..., :, 1:] - P_img[..., :, :-1]).abs().mean()
    return dh + dw


def effective_support(P_pix):
    abs_p = P_pix.abs()
    return ((abs_p.sum(dim=0).pow(2)) /
            abs_p.pow(2).sum(dim=0).clamp(min=1e-12)).mean().item()


def frac_below_5pct(P_pix):
    col_max = P_pix.abs().max(dim=0, keepdim=True).values.clamp(min=1e-12)
    return ((P_pix.abs() / col_max) < 0.05).float().mean().item()


def roughness(P_pix, rank):
    img = to_image(P_pix, rank)
    return (tv_term(img) / img.abs().mean().clamp(min=1e-8)).item()


results = []
canonical = {}

for (l1, tv) in GRID:
    sparse = Sparse.from_config(rank=64).to(device).bind(model)
    rank = sparse.config.rank
    optimizer = torch.optim.Muon(sparse.parameters(), lr=0.02, momentum=0.95)
    scheduler = CosineAnnealingLR(optimizer, T_max=STEPS)

    loader = DataLoader(train, batch_size=BATCH, shuffle=True, drop_last=True,
                        collate_fn=_collator(transform=None))
    batch_iter = iter(loader)

    torch.set_grad_enabled(True)
    for _ in tqdm(range(STEPS), desc=f"l1={l1} tv={tv}"):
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

        Ppix = sparse.w_e.T @ sparse.P
        Npix = sparse.w_e.T @ sparse.N
        l1_term = 0.5 * (Ppix.abs().mean() + Npix.abs().mean())
        Pimg = to_image(Ppix, rank); Nimg = to_image(Npix, rank)
        tv_total = 0.5 * (tv_term(Pimg) + tv_term(Nimg))

        loss = (1 - LAMBDA_F) * w_loss + LAMBDA_F * f_loss + l1 * l1_term + tv * tv_total
        optimizer.zero_grad(); loss.backward()
        optimizer.step()

        with torch.no_grad():
            sparse.P.data.mul_(TARGET_NORM / sparse.P.data.norm().clamp(min=1e-8))
            sparse.N.data.mul_(TARGET_NORM / sparse.N.data.norm().clamp(min=1e-8))
        scheduler.step()
    torch.set_grad_enabled(False)

    with torch.no_grad():
        ol = model(test.x); sl = sparse(test.x)
        sparse_acc = (sl.argmax(-1) == test.y).float().mean().item()
        agreement = (sl.argmax(-1) == ol.argmax(-1)).float().mean().item()
        cos = sparse.similarity(model).item()
        mse_v = (sl - ol).pow(2).mean().item()
        kl_v = F.kl_div(F.log_softmax(sl, -1), F.softmax(ol, -1),
                        reduction="batchmean").item()

        P, N = sparse.P.data, sparse.N.data
        Pp = sparse.w_e.T @ P; Np = sparse.w_e.T @ N
        ovl = ((Pp * Np).sum(dim=0).abs()
               / (Pp.norm(dim=0) * Np.norm(dim=0)).clamp(min=1e-8)).cpu()

        rough_p = roughness(Pp, rank); rough_n = roughness(Np, rank)
        es_p = effective_support(Pp); es_n = effective_support(Np)
        zp = frac_below_5pct(Pp); zn = frac_below_5pct(Np)

        sigma = ((P.norm(dim=0) ** 2 + N.norm(dim=0) ** 2)
                 * sparse.down.norm(dim=0)).cpu()
        sigma, idx = sigma.sort(descending=True)
        canonical[(l1, tv)] = (Pp[:, idx].cpu(), Np[:, idx].cpu())

    print(f"l1={l1:<5} tv={tv:<5} acc={sparse_acc:.4f} agree={agreement:.4f} mse={mse_v:.4f} "
          f"cos={cos:.4f} rough={rough_p:.3f} eff_supp={es_p:.0f} "
          f"zero%={zp*100:.0f} PN_ovl={ovl.mean():.3f}")

    results.append({
        "lambda_l1": l1, "lambda_tv": tv, "lambda_f": LAMBDA_F,
        "sparse_acc": sparse_acc, "agreement": agreement,
        "logit_mse": mse_v, "logit_kl": kl_v, "cosine": cos,
        "roughness_P": rough_p, "roughness_N": rough_n,
        "eff_support_P": es_p, "eff_support_N": es_n,
        "frac_below_5pct_P": zp, "frac_below_5pct_N": zn,
        "PN_overlap_pix_mean": ovl.mean().item(),
        "sigma_top8_share": float(sigma[:8].sum() / sigma.sum()),
    })

(OUT / "sweep_metrics.json").write_text(json.dumps(results, indent=2))

# component grid — one row per config
K = 4
fig, axes = plt.subplots(2 * len(GRID), K,
                         figsize=(K * 1.4, 2 * len(GRID) * 1.4),
                         gridspec_kw=dict(hspace=0.05, wspace=0.05))
for row, (l1, tv) in enumerate(GRID):
    Pp, Np = canonical[(l1, tv)]
    for i in range(K):
        p = Pp[:, i].view(28, 28).flip(0).numpy()
        n = Np[:, i].view(28, 28).flip(0).numpy()
        axes[2 * row, i].imshow(p, cmap="RdBu_r",
                                vmin=-np.abs(p).max() - 1e-8,
                                vmax=np.abs(p).max() + 1e-8, origin="lower")
        axes[2 * row + 1, i].imshow(n, cmap="RdBu_r",
                                    vmin=-np.abs(n).max() - 1e-8,
                                    vmax=np.abs(n).max() + 1e-8, origin="lower")
        axes[2 * row, i].set_xticks([]); axes[2 * row, i].set_yticks([])
        axes[2 * row + 1, i].set_xticks([]); axes[2 * row + 1, i].set_yticks([])
    axes[2 * row, 0].set_ylabel(f"l1={l1:g} tv={tv:g}\nP", fontsize=7)
    axes[2 * row + 1, 0].set_ylabel("N", fontsize=7)
fig.suptitle("Top-4 components × (λ_l1, λ_tv) — fixed ‖P‖_F", fontsize=10, y=0.995)
fig.savefig(OUT / "components_grid.png", dpi=140, bbox_inches="tight")
plt.close(fig)

print(f"\nsaved → {OUT}")
