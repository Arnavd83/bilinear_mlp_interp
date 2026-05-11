"""Sweep the cosine blend weight at fixed (l1=1, tv=1) in pixel-space.

Loss = λ_w · (1 - cos(B, B̂)) + (1 - λ_w) · MSE/signal²
     + λ_l1 · mean(|P|) + λ_tv · TV(P)

λ_w = 0 reproduces the current canonical. Higher values reintroduce
the cosine prior. Question: does cosine help (clean reconstruction,
manifold prior) or hurt (scale-invariance fights L1)?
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

OUT = REPO / "pixel_space" / "sweep_cosine_blend"
OUT.mkdir(parents=True, exist_ok=True)
BASELINE = REPO / "baseline"

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device={device}")

import os; os.chdir(REPO / "exercises")
train = MNIST(train=True, device=device); test = MNIST(train=False, device=device)
model = Model.from_config(epochs=20).to(device)
model.load_state_dict(torch.load(BASELINE / "model.pt", map_location=device))
model.eval()

LAMBDA_L1 = 1.0
LAMBDA_TV = 1.0
LAMBDA_W_VALUES = [0.0, 0.05, 0.1, 0.3, 0.5, 0.9, 1.0]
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


results = []
canonical = {}

for lam_w in LAMBDA_W_VALUES:
    sparse = SparsePixel.from_config(rank=64).to(device)
    rank = sparse.config.rank
    optimizer = torch.optim.Muon(sparse.parameters(), lr=0.02, momentum=0.95)
    scheduler = CosineAnnealingLR(optimizer, T_max=STEPS)
    loader = DataLoader(train, batch_size=BATCH, shuffle=True, drop_last=True,
                        collate_fn=_collator(transform=None))
    batch_iter = iter(loader)

    torch.set_grad_enabled(True)
    for _ in tqdm(range(STEPS), desc=f"λ_w={lam_w}", leave=False):
        try:
            x, _ = next(batch_iter)
        except StopIteration:
            batch_iter = iter(loader); x, _ = next(batch_iter)

        # weight-space cosine loss
        if lam_w > 0:
            w_loss = 1 - sparse.similarity(model)
        else:
            w_loss = torch.zeros((), device=device)

        # functional loss
        if lam_w < 1:
            with torch.no_grad():
                target = model(x)
            pred = sparse(x)
            mse = (pred - target).pow(2).mean()
            f_loss = mse / target.detach().pow(2).mean().clamp(min=1e-8)
        else:
            f_loss = torch.zeros((), device=device)

        l1_t = 0.5 * (sparse.P.abs().mean() + sparse.N.abs().mean())
        Pi = to_image(sparse.P, rank); Ni = to_image(sparse.N, rank)
        tv_t = 0.5 * (tv_term(Pi) + tv_term(Ni))

        loss = lam_w * w_loss + (1 - lam_w) * f_loss + LAMBDA_L1 * l1_t + LAMBDA_TV * tv_t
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

        P, N = sparse.P.data, sparse.N.data
        ovl = ((P * N).sum(dim=0).abs()
               / (P.norm(dim=0) * N.norm(dim=0)).clamp(min=1e-8)).cpu()
        rough_p = roughness(P, rank); rough_n = roughness(N, rank)
        es_p = effective_support(P); es_n = effective_support(N)
        zp = frac_below_5pct(P); zn = frac_below_5pct(N)
        norm_P = P.norm().item()

        sigma = ((P.norm(dim=0) ** 2 + N.norm(dim=0) ** 2)
                 * sparse.down.norm(dim=0)).cpu()
        sigma_sorted, idx = sigma.sort(descending=True)
        Pn = P.cpu()[:, idx] / P.cpu()[:, idx].norm(dim=0, keepdim=True).clamp(min=1e-8)
        Nn = N.cpu()[:, idx] / N.cpu()[:, idx].norm(dim=0, keepdim=True).clamp(min=1e-8)
        canonical[lam_w] = (Pn, Nn)

    print(f"λ_w={lam_w:<5} acc={sparse_acc:.4f} agree={agreement:.4f} mse={mse_v:.4f} "
          f"cos={cos:.4f} rough={rough_p:.3f} eff_supp={es_p:.0f} "
          f"zero%={zp*100:.0f} PN_ovl={ovl.mean():.3f} ||P||={norm_P:.2f}")

    results.append({
        "lambda_w": lam_w, "lambda_l1": LAMBDA_L1, "lambda_tv": LAMBDA_TV,
        "sparse_acc": sparse_acc, "agreement": agreement,
        "logit_mse": mse_v, "logit_kl": kl_v, "cosine": cos,
        "roughness_P": rough_p, "roughness_N": rough_n,
        "eff_support_P": es_p, "eff_support_N": es_n,
        "frac_below_5pct_P": zp, "frac_below_5pct_N": zn,
        "PN_overlap_pix_mean": ovl.mean().item(),
        "PN_overlap_pix_max": ovl.max().item(),
        "norm_P": norm_P,
        "sigma_top8_share": float(sigma_sorted[:8].sum() / sigma_sorted.sum()),
    })

(OUT / "sweep_metrics.json").write_text(json.dumps(results, indent=2))

# trade-off curves
xs = np.arange(len(LAMBDA_W_VALUES))
xlab = [f"{v:g}" for v in LAMBDA_W_VALUES]

fig, axes = plt.subplots(2, 3, figsize=(13, 7))

ax = axes[0, 0]
ax.plot(xs, [r["cosine"] for r in results], "o-", color="#3a7", label="final_cosine")
ax.plot(xs, [r["agreement"] for r in results], "s-", color="#c64", label="agreement")
ax.plot(xs, [r["sparse_acc"] for r in results], "^-", color="#36c", alpha=0.6, label="sparse_acc")
ax.set_xticks(xs); ax.set_xticklabels(xlab)
ax.set_xlabel("λ_w (cosine weight)")
ax.set_title("Reconstruction quality")
ax.set_ylim(0, 1.05); ax.legend(); ax.grid(alpha=0.3)

ax = axes[0, 1]
ax.plot(xs, [r["logit_mse"] for r in results], "o-", color="#c64")
ax.set_xticks(xs); ax.set_xticklabels(xlab)
ax.set_yscale("log"); ax.set_xlabel("λ_w"); ax.set_ylabel("logit MSE (log)")
ax.set_title("Behavioral faithfulness")
ax.grid(alpha=0.3)

ax = axes[0, 2]
ax.plot(xs, [r["norm_P"] for r in results], "o-", color="#888")
ax.set_xticks(xs); ax.set_xticklabels(xlab)
ax.set_xlabel("λ_w"); ax.set_ylabel("‖P‖_F")
ax.set_title("Parameter scale")
ax.grid(alpha=0.3)

ax = axes[1, 0]
ax.plot(xs, [r["eff_support_P"] for r in results], "o-", color="#36c", label="P")
ax.plot(xs, [r["eff_support_N"] for r in results], "s-", color="#c64", label="N")
ax.set_xticks(xs); ax.set_xticklabels(xlab)
ax.set_xlabel("λ_w"); ax.set_ylabel("effective support (# pixels)")
ax.set_title("Locality (lower = more local)")
ax.legend(); ax.grid(alpha=0.3)

ax = axes[1, 1]
ax.plot(xs, [r["frac_below_5pct_P"] * 100 for r in results], "o-", color="#36c", label="P")
ax.plot(xs, [r["frac_below_5pct_N"] * 100 for r in results], "s-", color="#c64", label="N")
ax.set_xticks(xs); ax.set_xticklabels(xlab)
ax.set_xlabel("λ_w"); ax.set_ylabel("% pixels < 5% of column max")
ax.set_title("Sparsity")
ax.legend(); ax.grid(alpha=0.3); ax.set_ylim(0, 100)

ax = axes[1, 2]
ax.plot(xs, [r["roughness_P"] for r in results], "o-", color="#36c", label="roughness")
ax2 = ax.twinx()
ax2.plot(xs, [r["PN_overlap_pix_mean"] for r in results], "s-", color="#c64", label="PN ovl")
ax.set_xticks(xs); ax.set_xticklabels(xlab)
ax.set_xlabel("λ_w"); ax.set_ylabel("roughness", color="#36c")
ax2.set_ylabel("PN overlap", color="#c64")
ax.set_title("Smoothness & overlap")
ax.grid(alpha=0.3)

fig.suptitle(f"Cosine blend sweep at fixed (l1={LAMBDA_L1}, tv={LAMBDA_TV}) in pixel space",
             fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "sweep_curves.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# component grid
K = 4
fig, axes = plt.subplots(2 * len(LAMBDA_W_VALUES), K,
                         figsize=(K * 1.4, 2 * len(LAMBDA_W_VALUES) * 1.4),
                         gridspec_kw=dict(hspace=0.05, wspace=0.05))
for row, lam_w in enumerate(LAMBDA_W_VALUES):
    Pp, Np = canonical[lam_w]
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
    axes[2 * row, 0].set_ylabel(f"λ_w={lam_w:g}\nP", fontsize=7)
    axes[2 * row + 1, 0].set_ylabel("N", fontsize=7)
fig.suptitle("Top-4 components × cosine weight (l1=1, tv=1)", fontsize=10, y=0.995)
fig.savefig(OUT / "components_grid.png", dpi=140, bbox_inches="tight")
plt.close(fig)

print(f"\nsaved → {OUT}")
