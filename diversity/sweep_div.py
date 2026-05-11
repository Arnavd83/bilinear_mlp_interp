"""λ_div sweep: diversity penalty against duplicate components.

Built on top of class_sparsity canonical (λ_w=0.1, l1=1, tv=1, d=1). Adds:

    div(P) = mean((P_norm.T @ P_norm − I)²)
    + λ_div · 0.5 · (div(P) + div(N))

Tracks pair-cosine statistics on normalized P, N. Goal: drop the worst
near-duplicate pair (max off-diagonal cosine) without forcing
orthogonality (which would defeat the purpose).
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
from image.sparse_pixel import Model as SparsePixel  # noqa: E402
from image.model import _collator  # noqa: E402

OUT = REPO / "diversity" / "sweep"
OUT.mkdir(parents=True, exist_ok=True)
BASELINE = REPO / "baseline"

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device={device}")

import os; os.chdir(REPO / "exercises")
train = MNIST(train=True, device=device); test = MNIST(train=False, device=device)
model = Model.from_config(epochs=20).to(device)
model.load_state_dict(torch.load(BASELINE / "model.pt", map_location=device))
model.eval()

LAMBDA_W = 0.10
LAMBDA_L1 = 1.0
LAMBDA_TV = 1.0
LAMBDA_D = 1.0
LAMBDA_DIV_VALUES = [0.0, 1e-3, 1e-2, 1e-1, 1.0]
BATCH = 2048; STEPS = 200


def to_image(P_pix, rank): return P_pix.T.view(rank, 28, 28)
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


def diversity_penalty(P, rank):
    P_norm = P / P.norm(dim=0, keepdim=True).clamp(min=1e-8)
    gram = P_norm.T @ P_norm
    eye = torch.eye(rank, device=P.device)
    return (gram - eye).pow(2).mean()


def pair_cosine_stats(P):
    """Off-diagonal absolute cosine: mean, p90, max."""
    P_norm = P / P.norm(dim=0, keepdim=True).clamp(min=1e-8)
    gram = (P_norm.T @ P_norm).abs()
    rank = gram.shape[0]
    mask = ~torch.eye(rank, dtype=torch.bool, device=gram.device)
    off = gram[mask]
    return off.mean().item(), off.quantile(0.9).item(), off.max().item(), gram.cpu()


results = []
canonical = {}
gram_matrices = {}

for lam_div in LAMBDA_DIV_VALUES:
    sparse = SparsePixel.from_config(rank=64).to(device)
    rank = sparse.config.rank
    optimizer = torch.optim.Muon(sparse.parameters(), lr=0.02, momentum=0.95)
    scheduler = CosineAnnealingLR(optimizer, T_max=STEPS)
    loader = DataLoader(train, batch_size=BATCH, shuffle=True, drop_last=True,
                        collate_fn=_collator(transform=None))
    batch_iter = iter(loader)

    torch.set_grad_enabled(True)
    for _ in tqdm(range(STEPS), desc=f"λ_div={lam_div}", leave=False):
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

        l1_t = 0.5 * (sparse.P.abs().mean() + sparse.N.abs().mean())
        Pi = to_image(sparse.P, rank); Ni = to_image(sparse.N, rank)
        tv_t = 0.5 * (tv_term(Pi) + tv_term(Ni))
        d_l1 = sparse.down.abs().mean()
        div_t = 0.5 * (diversity_penalty(sparse.P, rank)
                       + diversity_penalty(sparse.N, rank))

        loss = (LAMBDA_W * w_loss + (1 - LAMBDA_W) * f_loss
                + LAMBDA_L1 * l1_t + LAMBDA_TV * tv_t + LAMBDA_D * d_l1
                + lam_div * div_t)
        optimizer.zero_grad(); loss.backward()
        optimizer.step(); scheduler.step()
    torch.set_grad_enabled(False)

    with torch.no_grad():
        ol = model(test.x); sl = sparse(test.x)
        sparse_acc = (sl.argmax(-1) == test.y).float().mean().item()
        agreement = (sl.argmax(-1) == ol.argmax(-1)).float().mean().item()
        cos = sparse.similarity(model).item()
        mse_v = (sl - ol).pow(2).mean().item()
        kl_v = F.kl_div(F.log_softmax(sl, -1), F.softmax(ol, -1),
                        reduction="batchmean").item()

        P, N, D = sparse.P.data, sparse.N.data, sparse.down.data
        ovl = ((P * N).sum(dim=0).abs()
               / (P.norm(dim=0) * N.norm(dim=0)).clamp(min=1e-8)).cpu()
        rough_p = roughness(P, rank); rough_n = roughness(N, rank)
        es_p = effective_support(P); es_n = effective_support(N)
        zp = frac_below_5pct(P); zn = frac_below_5pct(N)

        abs_d = D.abs()
        eff_classes = (abs_d.sum(dim=0).pow(2)
                       / abs_d.pow(2).sum(dim=0).clamp(min=1e-12)).cpu()

        # diversity stats
        pc_mean_P, pc_p90_P, pc_max_P, gram_P = pair_cosine_stats(P)
        pc_mean_N, pc_p90_N, pc_max_N, gram_N = pair_cosine_stats(N)

        sigma = ((P.norm(dim=0) ** 2 + N.norm(dim=0) ** 2)
                 * D.norm(dim=0)).cpu()
        sigma_sorted, idx = sigma.sort(descending=True)
        Pn = P.cpu()[:, idx] / P.cpu()[:, idx].norm(dim=0, keepdim=True).clamp(min=1e-8)
        Nn = N.cpu()[:, idx] / N.cpu()[:, idx].norm(dim=0, keepdim=True).clamp(min=1e-8)
        Dn = D.cpu()[:, idx] / D.cpu()[:, idx].norm(dim=0, keepdim=True).clamp(min=1e-8)
        canonical[lam_div] = (Pn, Nn, Dn, sigma_sorted)
        # gram in sigma-sorted order for the heatmap
        gram_matrices[lam_div] = (gram_P[idx][:, idx], gram_N[idx][:, idx])

    print(f"λ_div={lam_div:<6} acc={sparse_acc:.4f} agree={agreement:.4f} mse={mse_v:.4f} "
          f"cos={cos:.4f} pair_cos P(mean/p90/max)={pc_mean_P:.3f}/{pc_p90_P:.3f}/{pc_max_P:.3f} "
          f"eff_cls={eff_classes.mean():.2f} eff_supp={es_p:.0f}")

    results.append({
        "lambda_div": lam_div,
        "lambda_w": LAMBDA_W, "lambda_l1": LAMBDA_L1,
        "lambda_tv": LAMBDA_TV, "lambda_d": LAMBDA_D,
        "sparse_acc": sparse_acc, "agreement": agreement,
        "logit_mse": mse_v, "logit_kl": kl_v, "cosine": cos,
        "pair_cos_mean_P": pc_mean_P, "pair_cos_p90_P": pc_p90_P, "pair_cos_max_P": pc_max_P,
        "pair_cos_mean_N": pc_mean_N, "pair_cos_p90_N": pc_p90_N, "pair_cos_max_N": pc_max_N,
        "eff_classes_mean": eff_classes.mean().item(),
        "roughness_P": rough_p,
        "eff_support_P": es_p, "eff_support_N": es_n,
        "frac_below_5pct_P": zp, "frac_below_5pct_N": zn,
        "PN_overlap_pix_mean": ovl.mean().item(),
        "sigma_top8_share": float(sigma_sorted[:8].sum() / sigma_sorted.sum()),
    })

(OUT / "sweep_metrics.json").write_text(json.dumps(results, indent=2))

# trade-off curves
xs = np.arange(len(LAMBDA_DIV_VALUES))
xlab = [f"{v:g}" for v in LAMBDA_DIV_VALUES]

fig, axes = plt.subplots(2, 3, figsize=(13, 7))

ax = axes[0, 0]
ax.plot(xs, [r["pair_cos_mean_P"] for r in results], "o-", color="#36c", label="P mean")
ax.plot(xs, [r["pair_cos_p90_P"] for r in results], "s-", color="#36c", alpha=0.6, label="P p90")
ax.plot(xs, [r["pair_cos_max_P"] for r in results], "^-", color="#36c", alpha=0.4, label="P max")
ax.plot(xs, [r["pair_cos_mean_N"] for r in results], "o-", color="#c64", label="N mean")
ax.plot(xs, [r["pair_cos_p90_N"] for r in results], "s-", color="#c64", alpha=0.6, label="N p90")
ax.plot(xs, [r["pair_cos_max_N"] for r in results], "^-", color="#c64", alpha=0.4, label="N max")
ax.set_xticks(xs); ax.set_xticklabels(xlab)
ax.set_xlabel("λ_div"); ax.set_ylabel("|⟨P_r, P_s⟩| off-diag")
ax.set_title("Headline: pair cosine (lower=more diverse)")
ax.legend(fontsize=7); ax.grid(alpha=0.3); ax.set_ylim(0, 1)

ax = axes[0, 1]
ax.plot(xs, [r["agreement"] for r in results], "s-", color="#c64", label="agreement")
ax.plot(xs, [r["sparse_acc"] for r in results], "^-", color="#36c", alpha=0.6, label="sparse_acc")
ax.plot(xs, [r["cosine"] for r in results], "o-", color="#3a7", label="cosine")
ax.set_xticks(xs); ax.set_xticklabels(xlab)
ax.set_xlabel("λ_div"); ax.set_ylim(0, 1.05)
ax.set_title("Reconstruction"); ax.legend(); ax.grid(alpha=0.3)

ax = axes[0, 2]
ax.plot(xs, [r["logit_mse"] for r in results], "o-", color="#c64")
ax.set_xticks(xs); ax.set_xticklabels(xlab)
ax.set_yscale("log"); ax.set_xlabel("λ_div"); ax.set_ylabel("logit MSE (log)")
ax.set_title("Behavioral faithfulness"); ax.grid(alpha=0.3)

ax = axes[1, 0]
ax.plot(xs, [r["eff_support_P"] for r in results], "o-", color="#36c", label="eff_supp P")
ax.plot(xs, [r["frac_below_5pct_P"] * 100 for r in results], "s-", color="#c64", label="zero%")
ax.set_xticks(xs); ax.set_xticklabels(xlab)
ax.set_xlabel("λ_div")
ax.set_title("Side: P locality (should not change)")
ax.legend(); ax.grid(alpha=0.3)

ax = axes[1, 1]
ax.plot(xs, [r["roughness_P"] for r in results], "o-", color="#36c", label="rough P")
ax.plot(xs, [r["PN_overlap_pix_mean"] for r in results], "s-", color="#c64", label="PN ovl")
ax.set_xticks(xs); ax.set_xticklabels(xlab)
ax.set_xlabel("λ_div")
ax.set_title("Side: smoothness, overlap")
ax.legend(); ax.grid(alpha=0.3)

ax = axes[1, 2]
ax.plot(xs, [r["eff_classes_mean"] for r in results], "o-", color="#36c", label="eff_classes")
ax.plot(xs, [r["sigma_top8_share"] for r in results], "s-", color="#888", label="σ top-8 share")
ax.set_xticks(xs); ax.set_xticklabels(xlab)
ax.set_xlabel("λ_div")
ax.set_title("Side: class structure")
ax.legend(); ax.grid(alpha=0.3)

fig.suptitle(
    f"λ_div sweep on top of class_sparsity canonical (l1={LAMBDA_L1}, tv={LAMBDA_TV}, d={LAMBDA_D})",
    fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "sweep_curves.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# gram matrix heatmaps (off-diag only)
fig, axes = plt.subplots(1, len(LAMBDA_DIV_VALUES),
                         figsize=(2.6 * len(LAMBDA_DIV_VALUES), 2.8))
for i, lam_div in enumerate(LAMBDA_DIV_VALUES):
    g, _ = gram_matrices[lam_div]
    g_off = g.abs().clone()
    g_off.fill_diagonal_(0)
    im = axes[i].imshow(g_off.numpy(), cmap="viridis", vmin=0, vmax=0.6)
    axes[i].set_title(f"λ_div={lam_div:g}", fontsize=9)
    axes[i].set_xticks([]); axes[i].set_yticks([])
    plt.colorbar(im, ax=axes[i], shrink=0.7)
fig.suptitle("|P-pair cosine| off-diagonal (sigma-sorted)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "gram_heatmaps.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# component grid
K = 8
fig, axes = plt.subplots(2 * len(LAMBDA_DIV_VALUES), K,
                         figsize=(K * 1.4, 2 * len(LAMBDA_DIV_VALUES) * 1.4),
                         gridspec_kw=dict(hspace=0.05, wspace=0.05))
for row, lam_div in enumerate(LAMBDA_DIV_VALUES):
    Pp, Np, _, _ = canonical[lam_div]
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
    axes[2 * row, 0].set_ylabel(f"λ_div={lam_div:g}\nP", fontsize=7)
    axes[2 * row + 1, 0].set_ylabel("N", fontsize=7)
fig.suptitle("Top-8 components × λ_div", fontsize=10, y=0.995)
fig.savefig(OUT / "components_grid.png", dpi=140, bbox_inches="tight")
plt.close(fig)

print(f"\nsaved → {OUT}")
