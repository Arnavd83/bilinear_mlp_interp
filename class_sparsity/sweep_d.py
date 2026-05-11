"""λ_d sweep: L1 on D for class-attribution sparsity.

Built on top of pixel-space canonical (λ_w=0.10, λ_l1=1, λ_tv=1). Adds:

    + λ_d · mean(|D|)

Metric: effective_classes_r = ‖D_r‖₁² / ‖D_r‖₂² per component.
Target ≈ 2–4 (each component's "verbal story" reads as a small set of
classes pushed up/down).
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

OUT = REPO / "class_sparsity" / "sweep"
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
LAMBDA_D_VALUES = [0.0, 0.01, 0.1, 1.0, 10.0]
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


def effective_classes(D):
    """‖D_r‖₁² / ‖D_r‖₂² per component → tensor of length rank."""
    abs_d = D.abs()
    return (abs_d.sum(dim=0).pow(2) /
            abs_d.pow(2).sum(dim=0).clamp(min=1e-12))


def top_class_share(D):
    """max(|D_r|) / sum(|D_r|) per component → tensor of length rank."""
    abs_d = D.abs()
    return abs_d.max(dim=0).values / abs_d.sum(dim=0).clamp(min=1e-12)


results = []
canonical = {}
eff_class_distributions = {}

for lam_d in LAMBDA_D_VALUES:
    sparse = SparsePixel.from_config(rank=64).to(device)
    rank = sparse.config.rank
    optimizer = torch.optim.Muon(sparse.parameters(), lr=0.02, momentum=0.95)
    scheduler = CosineAnnealingLR(optimizer, T_max=STEPS)
    loader = DataLoader(train, batch_size=BATCH, shuffle=True, drop_last=True,
                        collate_fn=_collator(transform=None))
    batch_iter = iter(loader)

    torch.set_grad_enabled(True)
    for _ in tqdm(range(STEPS), desc=f"λ_d={lam_d}", leave=False):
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

        loss = (LAMBDA_W * w_loss + (1 - LAMBDA_W) * f_loss
                + LAMBDA_L1 * l1_t + LAMBDA_TV * tv_t + lam_d * d_l1)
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

        eff_cls = effective_classes(D).cpu()
        top_share = top_class_share(D).cpu()

        sigma = ((P.norm(dim=0) ** 2 + N.norm(dim=0) ** 2)
                 * D.norm(dim=0)).cpu()
        sigma_sorted, idx = sigma.sort(descending=True)
        Pn = P.cpu()[:, idx] / P.cpu()[:, idx].norm(dim=0, keepdim=True).clamp(min=1e-8)
        Nn = N.cpu()[:, idx] / N.cpu()[:, idx].norm(dim=0, keepdim=True).clamp(min=1e-8)
        Dn = D.cpu()[:, idx] / D.cpu()[:, idx].norm(dim=0, keepdim=True).clamp(min=1e-8)
        canonical[lam_d] = (Pn, Nn, Dn, sigma_sorted)
        eff_class_distributions[lam_d] = eff_cls.numpy()

    print(f"λ_d={lam_d:<5} acc={sparse_acc:.4f} agree={agreement:.4f} mse={mse_v:.4f} "
          f"cos={cos:.4f} eff_cls(mean/p90)={eff_cls.mean():.2f}/{eff_cls.quantile(0.9):.2f} "
          f"top_share={top_share.mean():.3f} eff_supp={es_p:.0f} zero%={zp*100:.0f}")

    results.append({
        "lambda_d": lam_d,
        "lambda_w": LAMBDA_W, "lambda_l1": LAMBDA_L1, "lambda_tv": LAMBDA_TV,
        "sparse_acc": sparse_acc, "agreement": agreement,
        "logit_mse": mse_v, "logit_kl": kl_v, "cosine": cos,
        "eff_classes_mean": eff_cls.mean().item(),
        "eff_classes_p90": eff_cls.quantile(0.9).item(),
        "eff_classes_max": eff_cls.max().item(),
        "eff_classes_min": eff_cls.min().item(),
        "top_class_share_mean": top_share.mean().item(),
        "roughness_P": rough_p, "roughness_N": rough_n,
        "eff_support_P": es_p, "eff_support_N": es_n,
        "frac_below_5pct_P": zp, "frac_below_5pct_N": zn,
        "PN_overlap_pix_mean": ovl.mean().item(),
        "sigma_top8_share": float(sigma_sorted[:8].sum() / sigma_sorted.sum()),
    })

(OUT / "sweep_metrics.json").write_text(json.dumps(results, indent=2))

# trade-off curves
xs = np.arange(len(LAMBDA_D_VALUES))
xlab = [f"{v:g}" for v in LAMBDA_D_VALUES]

fig, axes = plt.subplots(2, 3, figsize=(13, 7))

ax = axes[0, 0]
ax.plot(xs, [r["eff_classes_mean"] for r in results], "o-", color="#36c", label="mean")
ax.plot(xs, [r["eff_classes_p90"] for r in results], "s-", color="#c64", label="p90")
ax.plot(xs, [r["eff_classes_max"] for r in results], "^-", color="#888", alpha=0.5, label="max")
ax.axhspan(2, 4, alpha=0.15, color="green", label="target [2, 4]")
ax.set_xticks(xs); ax.set_xticklabels(xlab)
ax.set_xlabel("λ_d"); ax.set_ylabel("effective classes per component")
ax.set_title("Headline: effective classes")
ax.set_ylim(0, 11); ax.legend(); ax.grid(alpha=0.3)

ax = axes[0, 1]
ax.plot(xs, [r["top_class_share_mean"] for r in results], "o-", color="#3a7")
ax.set_xticks(xs); ax.set_xticklabels(xlab)
ax.set_xlabel("λ_d"); ax.set_ylabel("|max D_r| / sum |D_r|")
ax.set_title("Top-class dominance")
ax.set_ylim(0, 1.0); ax.grid(alpha=0.3)

ax = axes[0, 2]
ax.plot(xs, [r["agreement"] for r in results], "s-", color="#c64", label="agreement")
ax.plot(xs, [r["sparse_acc"] for r in results], "^-", color="#36c", alpha=0.6, label="sparse_acc")
ax.plot(xs, [r["cosine"] for r in results], "o-", color="#3a7", label="cosine")
ax.set_xticks(xs); ax.set_xticklabels(xlab)
ax.set_xlabel("λ_d"); ax.set_ylim(0, 1.05)
ax.set_title("Reconstruction"); ax.legend(); ax.grid(alpha=0.3)

ax = axes[1, 0]
ax.plot(xs, [r["logit_mse"] for r in results], "o-", color="#c64")
ax.set_xticks(xs); ax.set_xticklabels(xlab)
ax.set_yscale("log"); ax.set_xlabel("λ_d"); ax.set_ylabel("logit MSE (log)")
ax.set_title("Behavioral faithfulness"); ax.grid(alpha=0.3)

ax = axes[1, 1]
ax.plot(xs, [r["eff_support_P"] for r in results], "o-", color="#36c", label="eff_supp P")
ax.plot(xs, [r["frac_below_5pct_P"] * 100 for r in results], "s-", color="#c64", label="zero%")
ax.set_xticks(xs); ax.set_xticklabels(xlab)
ax.set_xlabel("λ_d"); ax.set_title("Side: P locality (should not change)")
ax.legend(); ax.grid(alpha=0.3)

ax = axes[1, 2]
ax.plot(xs, [r["roughness_P"] for r in results], "o-", color="#36c", label="rough P")
ax.plot(xs, [r["PN_overlap_pix_mean"] for r in results], "s-", color="#c64", label="PN ovl")
ax.set_xticks(xs); ax.set_xticklabels(xlab)
ax.set_xlabel("λ_d"); ax.set_title("Side: smoothness, overlap")
ax.legend(); ax.grid(alpha=0.3)

fig.suptitle(f"λ_d sweep on top of pixel-space canonical (λ_w={LAMBDA_W}, l1={LAMBDA_L1}, tv={LAMBDA_TV})",
             fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "sweep_curves.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# histogram of effective classes per λ_d
fig, axes = plt.subplots(1, len(LAMBDA_D_VALUES),
                         figsize=(2.4 * len(LAMBDA_D_VALUES), 3),
                         sharey=True)
for i, lam_d in enumerate(LAMBDA_D_VALUES):
    arr = eff_class_distributions[lam_d]
    axes[i].hist(arr, bins=np.linspace(1, 10, 19),
                 color="#3a7", edgecolor="black", alpha=0.7)
    axes[i].axvline(arr.mean(), color="red", linestyle="--",
                    label=f"mean={arr.mean():.2f}")
    axes[i].axvspan(2, 4, alpha=0.15, color="green")
    axes[i].set_xlabel("effective classes")
    axes[i].set_xlim(1, 10); axes[i].legend(fontsize=7)
    axes[i].set_title(f"λ_d={lam_d:g}", fontsize=10)
axes[0].set_ylabel("# components")
fig.suptitle("Distribution of effective classes per component", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "effclass_histograms.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# component grid focused on logits row
K = 8
fig, axes = plt.subplots(3 * len(LAMBDA_D_VALUES), K,
                         figsize=(K * 1.4, 3 * len(LAMBDA_D_VALUES) * 1.2),
                         gridspec_kw=dict(hspace=0.15, wspace=0.05))
for row, lam_d in enumerate(LAMBDA_D_VALUES):
    Pp, Np, Dn, sigma = canonical[lam_d]
    eff_cls = eff_class_distributions[lam_d]
    # find idx ordering by sigma (already sorted in canonical) — sigma[i] corresponds to idx
    # eff_cls is in original order — need to re-sort
    # Actually we sorted Pn, Nn, Dn already by sigma; eff_cls was computed before sort
    # Re-compute eff_cls on the sorted Dn for display
    abs_d = Dn.abs()
    eff_cls_sorted = (abs_d.sum(dim=0).pow(2)
                      / abs_d.pow(2).sum(dim=0).clamp(min=1e-12)).numpy()
    for i in range(K):
        p = Pp[:, i].view(28, 28).flip(0).numpy()
        n = Np[:, i].view(28, 28).flip(0).numpy()
        d = Dn[:, i].numpy()
        axes[3 * row, i].imshow(p, cmap="RdBu_r",
                                vmin=-np.abs(p).max() - 1e-8,
                                vmax=np.abs(p).max() + 1e-8, origin="lower")
        axes[3 * row + 1, i].imshow(n, cmap="RdBu_r",
                                    vmin=-np.abs(n).max() - 1e-8,
                                    vmax=np.abs(n).max() + 1e-8, origin="lower")
        # color logits bars: positive=green, negative=red, near-zero=gray
        colors = ["#3a7" if v > 0.05 else ("#c64" if v < -0.05 else "#ddd") for v in d]
        axes[3 * row + 2, i].bar(np.arange(10), d, color=colors)
        axes[3 * row + 2, i].set_xticks(np.arange(10))
        axes[3 * row + 2, i].set_xticklabels(np.arange(10), fontsize=6)
        axes[3 * row + 2, i].set_ylim(-1, 1)
        axes[3 * row + 2, i].axhline(0, color="black", lw=0.5)
        for r in (0, 1):
            axes[3 * row + r, i].set_xticks([]); axes[3 * row + r, i].set_yticks([])
        axes[3 * row, i].set_title(f"σ={sigma[i].item():.2f} | eff_cls={eff_cls_sorted[i]:.1f}",
                                    fontsize=6)
    axes[3 * row, 0].set_ylabel(f"λ_d={lam_d:g}\nP", fontsize=7)
    axes[3 * row + 1, 0].set_ylabel("N", fontsize=7)
    axes[3 * row + 2, 0].set_ylabel("logits", fontsize=7)
fig.suptitle("Top-8 components × λ_d (focus on logits row sparsification)",
             fontsize=10, y=0.995)
fig.savefig(OUT / "components_grid.png", dpi=140, bbox_inches="tight")
plt.close(fig)

print(f"\nsaved → {OUT}")
