"""Canonical Option A run: pure functional + L1 + TV in pixel space.

No cosine, no scale constraint. The functional loss anchors scale; L1
pushes pixels toward zero; TV smooths neighbors. (λ_l1, λ_tv) = (1, 1)
identified as Pareto-balanced point in option_a/sweep_l1_tv_no_cos/.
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

OUT = REPO / "option_a"
OUT.mkdir(exist_ok=True)
BASELINE = REPO / "baseline"
FUNCTIONAL = REPO / "functional"

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device={device}")

import os; os.chdir(REPO / "exercises")
train = MNIST(train=True, device=device); test = MNIST(train=False, device=device)
model = Model.from_config(epochs=20).to(device)
model.load_state_dict(torch.load(BASELINE / "model.pt", map_location=device))
model.eval()

LAMBDA_L1 = 1.0
LAMBDA_TV = 1.0
BATCH = 2048
STEPS = 200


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


sparse = Sparse.from_config(rank=64).to(device).bind(model)
rank = sparse.config.rank
optimizer = torch.optim.Muon(sparse.parameters(), lr=0.02, momentum=0.95)
scheduler = CosineAnnealingLR(optimizer, T_max=STEPS)

loader = DataLoader(train, batch_size=BATCH, shuffle=True, drop_last=True,
                    collate_fn=_collator(transform=None))
batch_iter = iter(loader)

torch.set_grad_enabled(True)
losses = {"f": [], "l1": [], "tv": [], "total": []}
for _ in (pbar := tqdm(range(STEPS))):
    try:
        x, _ = next(batch_iter)
    except StopIteration:
        batch_iter = iter(loader); x, _ = next(batch_iter)

    with torch.no_grad():
        target = model(x)
    pred = sparse(x)
    mse = (pred - target).pow(2).mean()
    f_loss = mse / target.detach().pow(2).mean().clamp(min=1e-8)

    Ppix = sparse.w_e.T @ sparse.P
    Npix = sparse.w_e.T @ sparse.N
    l1_t = 0.5 * (Ppix.abs().mean() + Npix.abs().mean())
    Pi = to_image(Ppix, rank); Ni = to_image(Npix, rank)
    tv_t = 0.5 * (tv_term(Pi) + tv_term(Ni))

    loss = f_loss + LAMBDA_L1 * l1_t + LAMBDA_TV * tv_t
    optimizer.zero_grad(); loss.backward()
    optimizer.step(); scheduler.step()

    losses["f"].append(f_loss.item())
    losses["l1"].append(l1_t.item())
    losses["tv"].append(tv_t.item())
    losses["total"].append(loss.item())
    pbar.set_description(f"f={f_loss.item():.3f} l1={l1_t.item():.3f} tv={tv_t.item():.3f}")
torch.set_grad_enabled(False)

# ---------- evaluation ----------
with torch.no_grad():
    ol = model(test.x); sl = sparse(test.x)
    oa = ol.argmax(-1); sa = sl.argmax(-1)
    orig_acc = (oa == test.y).float().mean().item()
    sparse_acc = (sa == test.y).float().mean().item()
    agreement_rate = (sa == oa).float().mean().item()

    agreement_per_class = []
    for c in range(10):
        mask = oa == c
        agreement_per_class.append(
            (sa[mask] == c).float().mean().item() if mask.sum() else float("nan"))

    cos = sparse.similarity(model).item()
    logit_mse = (sl - ol).pow(2).mean().item()
    logit_kl = F.kl_div(F.log_softmax(sl, -1), F.softmax(ol, -1),
                        reduction="batchmean").item()

    P, N = sparse.P.data, sparse.N.data
    Pp = sparse.w_e.T @ P; Np = sparse.w_e.T @ N
    ovl_pix = ((Pp * Np).sum(dim=0).abs()
               / (Pp.norm(dim=0) * Np.norm(dim=0)).clamp(min=1e-8)).cpu()

    rough_p = roughness(Pp, rank); rough_n = roughness(Np, rank)
    es_p = effective_support(Pp); es_n = effective_support(Np)
    zp = frac_below_5pct(Pp); zn = frac_below_5pct(Np)
    norm_P = P.norm().item(); norm_N = N.norm().item()

print(f"\norig_acc={orig_acc:.4f} sparse_acc={sparse_acc:.4f} agreement={agreement_rate:.4f}")
print(f"cos={cos:.4f} logit_mse={logit_mse:.4f} logit_kl={logit_kl:.4f}")
print(f"eff_supp(P/N)={es_p:.0f}/{es_n:.0f} zero%={zp*100:.0f}/{zn*100:.0f} "
      f"rough(P/N)={rough_p:.3f}/{rough_n:.3f} PN_ovl={ovl_pix.mean():.3f}")

# ---------- decompose + viz ----------
P_pix_v, N_pix_v, down, sigma = sparse.decompose()
P_pix_v, N_pix_v, down, sigma = (
    P_pix_v.cpu(), N_pix_v.cpu(), down.cpu(), sigma.cpu())

K = 8
fig, axes = plt.subplots(3, K, figsize=(K * 1.4, 4.4),
                         gridspec_kw=dict(hspace=0.15, wspace=0.1))
for i in range(K):
    p = P_pix_v[:, i].view(28, 28).flip(0).numpy()
    n = N_pix_v[:, i].view(28, 28).flip(0).numpy()
    axes[0, i].imshow(p, cmap="RdBu_r",
                      vmin=-np.abs(p).max() - 1e-8, vmax=np.abs(p).max() + 1e-8,
                      origin="lower")
    axes[1, i].imshow(n, cmap="RdBu_r",
                      vmin=-np.abs(n).max() - 1e-8, vmax=np.abs(n).max() + 1e-8,
                      origin="lower")
    axes[2, i].bar(np.arange(10), down[:, i].numpy(), color="gray")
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
    f"OPTION A canonical (l1={LAMBDA_L1}, tv={LAMBDA_TV}, no cosine): "
    f"agreement={agreement_rate:.3f}, eff_supp={es_p:.0f}, rough={rough_p:.2f}",
    fontsize=10)
fig.savefig(OUT / "option_a_components.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# sigma spectrum
fig, ax = plt.subplots(figsize=(6, 3))
ax.bar(np.arange(len(sigma)), sigma.numpy())
ax.set_xlabel("component"); ax.set_ylabel("sigma")
ax.set_title("OPTION A sigma spectrum")
fig.savefig(OUT / "option_a_sigma.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# loss curves
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(losses["f"], label="f_loss (rel MSE)", color="#c64")
ax.plot([LAMBDA_L1 * v for v in losses["l1"]], label=f"λ_l1·l1 (l1={LAMBDA_L1})", color="#36c")
ax.plot([LAMBDA_TV * v for v in losses["tv"]], label=f"λ_tv·tv (tv={LAMBDA_TV})", color="#3a7")
ax.plot(losses["total"], label="total", color="#222", linestyle="--", alpha=0.6)
ax.set_xlabel("step"); ax.set_ylabel("loss"); ax.legend()
ax.set_title("Option A canonical: per-term losses")
fig.tight_layout()
fig.savefig(OUT / "loss_curves.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# per-class agreement
fig, ax = plt.subplots(figsize=(6, 3))
ax.bar(np.arange(10), agreement_per_class, color="#3a7")
ax.axhline(agreement_rate, linestyle="--", color="black",
           label=f"overall = {agreement_rate:.3f}")
ax.set_xlabel("class predicted by model"); ax.set_ylabel("P(sparse agrees)")
ax.set_xticks(np.arange(10)); ax.set_ylim(0, 1.02); ax.legend()
ax.set_title("Per-class agreement")
fig.tight_layout()
fig.savefig(OUT / "agreement_per_class.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# A/B vs functional canonical
from PIL import Image
fn_png = Image.open(FUNCTIONAL / "functional_components.png")
oa_png = Image.open(OUT / "option_a_components.png")
w = max(fn_png.width, oa_png.width)
h = fn_png.height + oa_png.height + 20
canvas = Image.new("RGB", (w, h), "white")
canvas.paste(fn_png, (0, 0))
canvas.paste(oa_png, (0, fn_png.height + 20))
canvas.save(OUT / "ab_compare.png")

# ---------- save metrics + checkpoint ----------
metrics = {
    "device": device, "rank": 64,
    "lambda_l1": LAMBDA_L1, "lambda_tv": LAMBDA_TV,
    "lambda_w_cosine": 0.0, "scale_constraint": False,
    "batch": BATCH, "steps": STEPS,
    "muon_lr": 0.02, "muon_momentum": 0.95,
    "orig_acc": orig_acc, "sparse_acc": sparse_acc,
    "agreement_rate": agreement_rate, "agreement_per_class": agreement_per_class,
    "final_cosine": cos,
    "logit_mse_test": logit_mse, "logit_kl_test": logit_kl,
    "f_loss_first_5": losses["f"][:5], "f_loss_last_5": losses["f"][-5:],
    "l1_term_first_5": losses["l1"][:5], "l1_term_last_5": losses["l1"][-5:],
    "tv_term_first_5": losses["tv"][:5], "tv_term_last_5": losses["tv"][-5:],
    "sigma_top8": sigma[:8].tolist(),
    "sigma_sum": float(sigma.sum().item()),
    "sigma_top8_share": float(sigma[:8].sum().item() / sigma.sum().item()),
    "eff_support_P": es_p, "eff_support_N": es_n,
    "frac_below_5pct_P": zp, "frac_below_5pct_N": zn,
    "roughness_P": rough_p, "roughness_N": rough_n,
    "PN_overlap_pix_mean": ovl_pix.mean().item(),
    "PN_overlap_pix_p90": ovl_pix.quantile(0.9).item(),
    "PN_overlap_pix_max": ovl_pix.max().item(),
    "norm_P": norm_P, "norm_N": norm_N,
}
(OUT / "option_a_metrics.json").write_text(json.dumps(metrics, indent=2))
torch.save(sparse.state_dict(), OUT / "sparse_option_a.pt")
print(json.dumps(metrics, indent=2))
print(f"saved → {OUT}")
