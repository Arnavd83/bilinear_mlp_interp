"""Suggestion 1: symmetric (P, N) parametrization of the Sparse decomposition.

Adds:
  * Forward symmetry by construction (no manual 0.5*(t+t.mT)).
  * Retroactive analysis of the embedding-space checkpoint to quantify the
    optimizer slack the new parametrization eliminates.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from einops import einsum
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from image import Model, MNIST  # noqa: E402
from image.sparse import Model as Sparse  # noqa: E402

OUT = REPO / "symmetric"
OUT.mkdir(exist_ok=True)
BASELINE = REPO / "baseline"
EMB = REPO / "embedding_space"

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device={device}")

# ---------- data ----------
import os
os.chdir(REPO / "exercises")

test = MNIST(train=False, device=device)

# ---------- original model ----------
model = Model.from_config(epochs=20).to(device)
model.load_state_dict(torch.load(BASELINE / "model.pt", map_location=device))
model.eval()
print(f"loaded original model from {BASELINE / 'model.pt'}")

# ---------- retroactive analysis on embedding-space (L,R) checkpoint ----------
# We can't load the old state_dict into the new Sparse class (key mismatch),
# so we read the tensors directly.
emb_sd = torch.load(EMB / "sparse_embedding.pt", map_location=device)
L = emb_sd["left"]    # [d_hidden, rank]
R = emb_sd["right"]   # [d_hidden, rank]
D_old = emb_sd["down"]  # [d_output, rank]

# Asymmetry of the raw (un-symmetrized) embedding-space tensor.
t_raw = einsum(D_old, L, R, "c r, i r, j r -> c i j")
asym_pre = ((t_raw - t_raw.mT).norm() / t_raw.norm()).item()

# ‖L‖ vs ‖R‖ imbalance per component — a measure of optimizer slack between
# the two factors that doesn't change the function but changes the post-hoc
# (L+R)/(L-R) view.
nL, nR = L.norm(dim=0), R.norm(dim=0)
LR_imbal = ((nL - nR).abs() / (nL + nR)).cpu()

# ---------- train symmetric Sparse ----------
sparse = Sparse.from_config(rank=64).to(device).bind(model)

optimizer = torch.optim.Muon(sparse.parameters(), lr=0.02, momentum=0.95)
scheduler = CosineAnnealingLR(optimizer, T_max=200)

torch.set_grad_enabled(True)
losses = []
for _ in (pbar := tqdm(range(200))):
    loss = 1 - sparse.similarity(model)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()
    losses.append(loss.item())
    pbar.set_description(f"loss: {loss.item():.4f}")
torch.set_grad_enabled(False)

with torch.no_grad():
    orig_acc = (model(test.x).argmax(-1) == test.y).float().mean().item()
    sparse_acc = (sparse(test.x).argmax(-1) == test.y).float().mean().item()
    final_cos = sparse.similarity(model).item()

    # Sanity: tensor should be symmetric by construction.
    t_new = sparse.tensor()
    asym_post = ((t_new - t_new.mT).norm() / t_new.norm()).item()

    # Per-component overlap between P and N (in both spaces).
    P_emb, N_emb = sparse.P.data, sparse.N.data
    overlap_emb = ((P_emb * N_emb).sum(dim=0).abs()
                   / (P_emb.norm(dim=0) * N_emb.norm(dim=0)).clamp(min=1e-8)).cpu()
    P_pix = sparse.w_e.T @ P_emb
    N_pix = sparse.w_e.T @ N_emb
    overlap_pix = ((P_pix * N_pix).sum(dim=0).abs()
                   / (P_pix.norm(dim=0) * N_pix.norm(dim=0)).clamp(min=1e-8)).cpu()

print(f"orig_acc={orig_acc:.4f} sparse_acc={sparse_acc:.4f} final_cos={final_cos:.4f}")
print(f"asym_pre (embedding L,R)={asym_pre:.4f}  asym_post (P,N)={asym_post:.2e}")
print(f"LR imbalance: mean={LR_imbal.mean():.3f} p90={LR_imbal.quantile(0.9):.3f} max={LR_imbal.max():.3f}")
print(f"PN overlap (emb): mean={overlap_emb.mean():.3f} p90={overlap_emb.quantile(0.9):.3f} max={overlap_emb.max():.3f}")
print(f"PN overlap (pix): mean={overlap_pix.mean():.3f} p90={overlap_pix.quantile(0.9):.3f} max={overlap_pix.max():.3f}")

# ---------- decompose + visualize ----------
P_pix, N_pix, down, sigma = sparse.decompose()
P_pix, N_pix, down, sigma = P_pix.cpu(), N_pix.cpu(), down.cpu(), sigma.cpu()

K = 8
fig, axes = plt.subplots(3, K, figsize=(K * 1.4, 4.4),
                         gridspec_kw=dict(hspace=0.15, wspace=0.1))
for i in range(K):
    p = P_pix[:, i].view(28, 28).flip(0).numpy()
    n = N_pix[:, i].view(28, 28).flip(0).numpy()
    vmax_p = np.abs(p).max() + 1e-8
    vmax_n = np.abs(n).max() + 1e-8
    axes[0, i].imshow(p, cmap="RdBu_r", vmin=-vmax_p, vmax=vmax_p, origin="lower")
    axes[1, i].imshow(n, cmap="RdBu_r", vmin=-vmax_n, vmax=vmax_n, origin="lower")
    axes[2, i].bar(np.arange(10), down[:, i].numpy(), color="gray")
    axes[2, i].set_xticks(np.arange(10))
    axes[2, i].set_xticklabels(np.arange(10), fontsize=6)
    axes[2, i].set_ylim(-1, 1)
    for r in (0, 1):
        axes[r, i].set_xticks([])
        axes[r, i].set_yticks([])
    axes[0, i].set_title(f"σ={sigma[i].item():.2f}", fontsize=7)
axes[0, 0].set_ylabel("P (+)", fontsize=8)
axes[1, 0].set_ylabel("N (−)", fontsize=8)
axes[2, 0].set_ylabel("logits", fontsize=8)
fig.suptitle(
    f"SYMMETRIC (P, N): rank=64, sparse_acc={sparse_acc:.3f}, "
    f"cos={final_cos:.3f}", fontsize=10)
fig.savefig(OUT / "symmetric_components.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# sigma spectrum
fig, ax = plt.subplots(figsize=(6, 3))
ax.bar(np.arange(len(sigma)), sigma.numpy())
ax.set_xlabel("component")
ax.set_ylabel("sigma = (‖P‖²+‖N‖²)·‖D‖")
ax.set_title("SYMMETRIC sigma spectrum")
fig.savefig(OUT / "symmetric_sigma.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# ---------- A/B against embedding-space ----------
from PIL import Image
emb_png = Image.open(EMB / "embedding_components.png")
sym_png = Image.open(OUT / "symmetric_components.png")
w = max(emb_png.width, sym_png.width)
h = emb_png.height + sym_png.height + 20
canvas = Image.new("RGB", (w, h), "white")
canvas.paste(emb_png, (0, 0))
canvas.paste(sym_png, (0, emb_png.height + 20))
canvas.save(OUT / "ab_compare.png")

# ---------- LR-imbalance / PN-overlap distribution figure ----------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
axes[0].hist(LR_imbal.numpy(), bins=20, color="#888", edgecolor="black")
axes[0].axvline(LR_imbal.mean().item(), color="red", linestyle="--",
                label=f"mean={LR_imbal.mean():.3f}")
axes[0].set_xlabel("|‖L‖−‖R‖| / (‖L‖+‖R‖)")
axes[0].set_ylabel("# components")
axes[0].set_title("L/R imbalance (embedding-space run)")
axes[0].set_xlim(0, 1)
axes[0].legend()

axes[1].hist(overlap_pix.numpy(), bins=20, color="#888", edgecolor="black",
             alpha=0.7, label="pixel-space")
axes[1].hist(overlap_emb.numpy(), bins=20, color="#3a7", edgecolor="black",
             alpha=0.5, label="embedding-space")
axes[1].set_xlabel("|⟨P, N⟩| / (‖P‖·‖N‖)")
axes[1].set_ylabel("# components")
axes[1].set_title("P/N overlap (symmetric run)")
axes[1].set_xlim(0, 1)
axes[1].legend()
fig.tight_layout()
fig.savefig(OUT / "slack_metrics.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# ---------- save metrics ----------
metrics = {
    "device": device,
    "rank": 64,
    "muon_lr": 0.02,
    "muon_momentum": 0.95,
    "steps": 200,
    "orig_acc": orig_acc,
    "sparse_acc": sparse_acc,
    "final_cosine": final_cos,
    "loss_curve_first_5": losses[:5],
    "loss_curve_last_5": losses[-5:],
    "sigma_top8": sigma[:8].tolist(),
    "sigma_sum": float(sigma.sum().item()),
    "sigma_top8_share": float(sigma[:8].sum().item() / sigma.sum().item()),
    "tensor_asymmetry_pre_embedding": asym_pre,
    "tensor_asymmetry_post_symmetric": asym_post,
    "LR_imbalance_mean": LR_imbal.mean().item(),
    "LR_imbalance_p90": LR_imbal.quantile(0.9).item(),
    "LR_imbalance_max": LR_imbal.max().item(),
    "PN_overlap_emb_mean": overlap_emb.mean().item(),
    "PN_overlap_emb_p90": overlap_emb.quantile(0.9).item(),
    "PN_overlap_emb_max": overlap_emb.max().item(),
    "PN_overlap_pix_mean": overlap_pix.mean().item(),
    "PN_overlap_pix_p90": overlap_pix.quantile(0.9).item(),
    "PN_overlap_pix_max": overlap_pix.max().item(),
}
(OUT / "symmetric_metrics.json").write_text(json.dumps(metrics, indent=2))
torch.save(sparse.state_dict(), OUT / "sparse_symmetric.pt")
print(json.dumps(metrics, indent=2))
print(f"saved → {OUT}")
