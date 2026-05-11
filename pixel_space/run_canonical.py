"""Canonical pixel-space run: cosine blend + functional + L1 + TV.

Pixel-space P, N parameters (sparse_pixel.Model). λ_w = 0.10 cosine
blend (chosen via sweep_cosine_blend) gives a free win on both
final_cosine (+0.11) and logit_mse (halved) at modest locality cost.
(λ_l1, λ_tv) = (1, 1) from sweep_fine.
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

OUT = REPO / "pixel_space"
OUT.mkdir(exist_ok=True)
BASELINE = REPO / "baseline"
OPTION_A = REPO / "option_a"

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device={device}")

import os; os.chdir(REPO / "exercises")
train = MNIST(train=True, device=device); test = MNIST(train=False, device=device)
model = Model.from_config(epochs=20).to(device)
model.load_state_dict(torch.load(BASELINE / "model.pt", map_location=device))
model.eval()

LAMBDA_W = 0.10  # cosine blend weight (sweep_cosine_blend pick)
LAMBDA_L1 = 1.0
LAMBDA_TV = 1.0
BATCH = 2048
STEPS = 200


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


sparse = SparsePixel.from_config(rank=64).to(device)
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

    w_loss = 1 - sparse.similarity(model)
    with torch.no_grad():
        target = model(x)
    pred = sparse(x)
    mse = (pred - target).pow(2).mean()
    f_loss = mse / target.detach().pow(2).mean().clamp(min=1e-8)

    l1_t = 0.5 * (sparse.P.abs().mean() + sparse.N.abs().mean())
    Pi = to_image(sparse.P, rank); Ni = to_image(sparse.N, rank)
    tv_t = 0.5 * (tv_term(Pi) + tv_term(Ni))

    loss = (LAMBDA_W * w_loss + (1 - LAMBDA_W) * f_loss
            + LAMBDA_L1 * l1_t + LAMBDA_TV * tv_t)
    optimizer.zero_grad(); loss.backward()
    optimizer.step(); scheduler.step()

    losses.setdefault("w", []).append(w_loss.item())
    losses["f"].append(f_loss.item())
    losses["l1"].append(l1_t.item())
    losses["tv"].append(tv_t.item())
    losses["total"].append(loss.item())
    pbar.set_description(f"w={w_loss.item():.3f} f={f_loss.item():.3f} "
                         f"l1={l1_t.item():.3f} tv={tv_t.item():.3f}")
torch.set_grad_enabled(False)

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
    ovl_pix = ((P * N).sum(dim=0).abs()
               / (P.norm(dim=0) * N.norm(dim=0)).clamp(min=1e-8)).cpu()
    rough_p = roughness(P, rank); rough_n = roughness(N, rank)
    es_p = effective_support(P); es_n = effective_support(N)
    zp = frac_below_5pct(P); zn = frac_below_5pct(N)

print(f"\norig_acc={orig_acc:.4f} sparse_acc={sparse_acc:.4f} agreement={agreement_rate:.4f}")
print(f"cos={cos:.4f} logit_mse={logit_mse:.4f} logit_kl={logit_kl:.5f}")
print(f"eff_supp(P/N)={es_p:.0f}/{es_n:.0f} zero%={zp*100:.0f}/{zn*100:.0f} "
      f"rough(P/N)={rough_p:.3f}/{rough_n:.3f} PN_ovl={ovl_pix.mean():.3f}")

P_pix_v, N_pix_v, down, sigma = sparse.decompose()
P_pix_v, N_pix_v, down, sigma = (P_pix_v.cpu(), N_pix_v.cpu(),
                                  down.cpu(), sigma.cpu())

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
    f"PIXEL-SPACE canonical (λ_w={LAMBDA_W}, l1={LAMBDA_L1}, tv={LAMBDA_TV}): "
    f"agreement={agreement_rate:.3f}, cos={cos:.3f}, eff_supp={es_p:.0f}, "
    f"zero%={zp*100:.0f}, rough={rough_p:.2f}", fontsize=10)
fig.savefig(OUT / "pixel_space_components.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# sigma spectrum
fig, ax = plt.subplots(figsize=(6, 3))
ax.bar(np.arange(len(sigma)), sigma.numpy())
ax.set_xlabel("component"); ax.set_ylabel("sigma")
ax.set_title("PIXEL-SPACE canonical sigma spectrum")
fig.savefig(OUT / "pixel_space_sigma.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# loss curves
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot([LAMBDA_W * v for v in losses["w"]], label=f"λ_w·(1-cos)", color="#a3a")
ax.plot([(1 - LAMBDA_W) * v for v in losses["f"]], label=f"(1-λ_w)·f_loss", color="#c64")
ax.plot([LAMBDA_L1 * v for v in losses["l1"]], label=f"λ_l1·l1", color="#36c")
ax.plot([LAMBDA_TV * v for v in losses["tv"]], label=f"λ_tv·tv", color="#3a7")
ax.plot(losses["total"], label="total", color="#222", linestyle="--", alpha=0.6)
ax.set_xlabel("step"); ax.set_ylabel("loss"); ax.legend()
ax.set_title("Pixel-space canonical: per-term losses")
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

# A/B vs embedding-space Option A canonical
from PIL import Image
oa_png = Image.open(OPTION_A / "option_a_components.png")
px_png = Image.open(OUT / "pixel_space_components.png")
w = max(oa_png.width, px_png.width)
h = oa_png.height + px_png.height + 20
canvas = Image.new("RGB", (w, h), "white")
canvas.paste(oa_png, (0, 0))
canvas.paste(px_png, (0, oa_png.height + 20))
canvas.save(OUT / "ab_compare.png")

metrics = {
    "device": device, "rank": 64,
    "lambda_w_cosine": LAMBDA_W,
    "lambda_l1": LAMBDA_L1, "lambda_tv": LAMBDA_TV,
    "scale_constraint": False,
    "parametrization": "pixel_space",
    "batch": BATCH, "steps": STEPS,
    "muon_lr": 0.02, "muon_momentum": 0.95,
    "orig_acc": orig_acc, "sparse_acc": sparse_acc,
    "agreement_rate": agreement_rate, "agreement_per_class": agreement_per_class,
    "final_cosine": cos,
    "logit_mse_test": logit_mse, "logit_kl_test": logit_kl,
    "w_loss_first_5": losses["w"][:5], "w_loss_last_5": losses["w"][-5:],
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
}
(OUT / "pixel_space_metrics.json").write_text(json.dumps(metrics, indent=2))
torch.save(sparse.state_dict(), OUT / "sparse_pixel_space.pt")
print(json.dumps(metrics, indent=2))
print(f"saved → {OUT}")
