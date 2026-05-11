"""Finer pixel-space sweep around the (1, 1) sweet spot.

Grid: λ_l1 ∈ {0.3, 1, 3, 10} × λ_tv ∈ {0, 0.3, 1, 3}.

Generates: heatmaps + component grid + full 8-component viz for the top
3 candidates (best locality, best smoothness, best balanced — all with
agreement >= 0.99).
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

OUT = REPO / "pixel_space" / "sweep_fine"
OUT.mkdir(parents=True, exist_ok=True)
BASELINE = REPO / "baseline"

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device={device}")

import os; os.chdir(REPO / "exercises")
train = MNIST(train=True, device=device); test = MNIST(train=False, device=device)
model = Model.from_config(epochs=20).to(device)
model.load_state_dict(torch.load(BASELINE / "model.pt", map_location=device))
model.eval()

L1_VALS = [0.3, 1.0, 3.0, 10.0]
TV_VALS = [0.0, 0.3, 1.0, 3.0]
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

for l1 in L1_VALS:
    for tv in TV_VALS:
        sparse = SparsePixel.from_config(rank=64).to(device)
        rank = sparse.config.rank
        optimizer = torch.optim.Muon(sparse.parameters(), lr=0.02, momentum=0.95)
        scheduler = CosineAnnealingLR(optimizer, T_max=STEPS)
        loader = DataLoader(train, batch_size=BATCH, shuffle=True, drop_last=True,
                            collate_fn=_collator(transform=None))
        batch_iter = iter(loader)

        torch.set_grad_enabled(True)
        for _ in tqdm(range(STEPS), desc=f"l1={l1} tv={tv}", leave=False):
            try:
                x, _ = next(batch_iter)
            except StopIteration:
                batch_iter = iter(loader); x, _ = next(batch_iter)

            with torch.no_grad():
                target = model(x)
            pred = sparse(x)
            mse = (pred - target).pow(2).mean()
            f_loss = mse / target.detach().pow(2).mean().clamp(min=1e-8)

            l1_t = 0.5 * (sparse.P.abs().mean() + sparse.N.abs().mean())
            Pi = to_image(sparse.P, rank); Ni = to_image(sparse.N, rank)
            tv_t = 0.5 * (tv_term(Pi) + tv_term(Ni))

            loss = f_loss + l1 * l1_t + tv * tv_t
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

            sigma_unsorted = ((P.norm(dim=0) ** 2 + N.norm(dim=0) ** 2)
                              * sparse.down.norm(dim=0))
            sigma_sorted, idx = sigma_unsorted.cpu().sort(descending=True)
            P_pix_n = P.cpu()[:, idx] / P.cpu()[:, idx].norm(dim=0, keepdim=True).clamp(min=1e-8)
            N_pix_n = N.cpu()[:, idx] / N.cpu()[:, idx].norm(dim=0, keepdim=True).clamp(min=1e-8)
            down_n = sparse.down.data.cpu()[:, idx]
            down_n = down_n / down_n.norm(dim=0, keepdim=True).clamp(min=1e-8)
            canonical[(l1, tv)] = (P_pix_n, N_pix_n, down_n, sigma_sorted)

        print(f"l1={l1:<5} tv={tv:<5} acc={sparse_acc:.4f} agree={agreement:.4f} mse={mse_v:.4f} "
              f"cos={cos:.4f} rough={rough_p:.3f} eff_supp={es_p:.0f} "
              f"zero%={zp*100:.0f} PN_ovl={ovl.mean():.3f}")

        results.append({
            "lambda_l1": l1, "lambda_tv": tv,
            "sparse_acc": sparse_acc, "agreement": agreement,
            "logit_mse": mse_v, "logit_kl": kl_v, "cosine": cos,
            "roughness_P": rough_p, "roughness_N": rough_n,
            "eff_support_P": es_p, "eff_support_N": es_n,
            "frac_below_5pct_P": zp, "frac_below_5pct_N": zn,
            "PN_overlap_pix_mean": ovl.mean().item(),
            "sigma_top8_share": float(sigma_sorted[:8].sum() / sigma_sorted.sum()),
        })

(OUT / "sweep_metrics.json").write_text(json.dumps(results, indent=2))


def grid_heatmap(metric_key, ax, title, fmt=".3f", invert_cmap=False):
    M = np.zeros((len(L1_VALS), len(TV_VALS)))
    for i, l1 in enumerate(L1_VALS):
        for j, tv in enumerate(TV_VALS):
            r = next(r for r in results if r["lambda_l1"] == l1 and r["lambda_tv"] == tv)
            M[i, j] = r[metric_key]
    cmap = "RdYlGn_r" if invert_cmap else "RdYlGn"
    im = ax.imshow(M, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(TV_VALS))); ax.set_xticklabels([f"{v:g}" for v in TV_VALS])
    ax.set_yticks(range(len(L1_VALS))); ax.set_yticklabels([f"{v:g}" for v in L1_VALS])
    ax.set_xlabel("λ_tv"); ax.set_ylabel("λ_l1")
    ax.set_title(title)
    for i in range(len(L1_VALS)):
        for j in range(len(TV_VALS)):
            ax.text(j, i, f"{M[i,j]:{fmt}}", ha="center", va="center",
                    color="black", fontsize=8)
    plt.colorbar(im, ax=ax)


fig, axes = plt.subplots(2, 3, figsize=(13, 8))
grid_heatmap("eff_support_P", axes[0, 0], "Effective support (P)", ".0f", invert_cmap=True)
grid_heatmap("frac_below_5pct_P", axes[0, 1], "Zero fraction (P)", ".2f")
grid_heatmap("roughness_P", axes[0, 2], "Roughness (P)", ".2f", invert_cmap=True)
grid_heatmap("agreement", axes[1, 0], "Agreement", ".4f")
grid_heatmap("logit_mse", axes[1, 1], "Logit MSE", ".3f", invert_cmap=True)
grid_heatmap("PN_overlap_pix_mean", axes[1, 2], "PN overlap", ".3f", invert_cmap=True)
fig.suptitle("Pixel-space + Option A: 4×4 fine sweep", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "grid_heatmaps.png", dpi=140, bbox_inches="tight")
plt.close(fig)


# 4x4 components grid (mini, top-3 per cell)
K = 3
fig, axes = plt.subplots(2 * len(L1_VALS) * len(TV_VALS), K,
                         figsize=(K * 1.4, 2 * len(L1_VALS) * len(TV_VALS) * 1.4),
                         gridspec_kw=dict(hspace=0.05, wspace=0.05))
row = 0
for l1 in L1_VALS:
    for tv in TV_VALS:
        Pp, Np, _, _ = canonical[(l1, tv)]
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
        row += 1
fig.suptitle("Top-3 components × (λ_l1, λ_tv) — fine sweep", fontsize=10, y=0.995)
fig.savefig(OUT / "components_grid.png", dpi=140, bbox_inches="tight")
plt.close(fig)


# Pick candidates: filter by agreement >= 0.99
viable = [r for r in results if r["agreement"] >= 0.99]
if not viable:
    viable = sorted(results, key=lambda r: -r["agreement"])[:3]

best_local = min(viable, key=lambda r: r["eff_support_P"])
best_smooth = min(viable, key=lambda r: r["roughness_P"])

# balanced: rank by (normalized eff_support + roughness)
es_min = min(r["eff_support_P"] for r in viable); es_max = max(r["eff_support_P"] for r in viable)
rh_min = min(r["roughness_P"] for r in viable); rh_max = max(r["roughness_P"] for r in viable)
def balance_score(r):
    es_n = (r["eff_support_P"] - es_min) / max(es_max - es_min, 1e-8)
    rh_n = (r["roughness_P"] - rh_min) / max(rh_max - rh_min, 1e-8)
    return es_n + rh_n
best_balanced = min(viable, key=balance_score)

picks = [
    ("BEST LOCALITY", best_local),
    ("BEST SMOOTHNESS", best_smooth),
    ("BEST BALANCED", best_balanced),
]
print("\n=== TOP CANDIDATES (agreement >= 0.99) ===")
for label, p in picks:
    print(f"{label:<20} l1={p['lambda_l1']} tv={p['lambda_tv']}  "
          f"eff_supp={p['eff_support_P']:.0f} rough={p['roughness_P']:.2f} "
          f"zero%={p['frac_below_5pct_P']*100:.0f} agree={p['agreement']:.4f} "
          f"mse={p['logit_mse']:.3f}")

# full 8-component viz for each pick
for label, p in picks:
    key = (p["lambda_l1"], p["lambda_tv"])
    Pp, Np, down, sigma = canonical[key]
    K8 = 8
    fig, axes = plt.subplots(3, K8, figsize=(K8 * 1.4, 4.4),
                             gridspec_kw=dict(hspace=0.15, wspace=0.1))
    for i in range(K8):
        p_im = Pp[:, i].view(28, 28).flip(0).numpy()
        n_im = Np[:, i].view(28, 28).flip(0).numpy()
        axes[0, i].imshow(p_im, cmap="RdBu_r",
                          vmin=-np.abs(p_im).max() - 1e-8,
                          vmax=np.abs(p_im).max() + 1e-8, origin="lower")
        axes[1, i].imshow(n_im, cmap="RdBu_r",
                          vmin=-np.abs(n_im).max() - 1e-8,
                          vmax=np.abs(n_im).max() + 1e-8, origin="lower")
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
        f"{label}: l1={p['lambda_l1']}, tv={p['lambda_tv']} | "
        f"agree={p['agreement']:.3f}, eff_supp={p['eff_support_P']:.0f}, "
        f"zero%={p['frac_below_5pct_P']*100:.0f}, rough={p['roughness_P']:.2f}",
        fontsize=10)
    safe_label = label.lower().replace(" ", "_")
    fig.savefig(OUT / f"candidate_{safe_label}.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

print(f"\nsaved → {OUT}")
