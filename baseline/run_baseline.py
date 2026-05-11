"""Baseline: train original Model + pixel-space Sparse decomposition.

Mirrors exercises/0_decomposition.ipynb. Saves metrics and a top-K
component visualization for later A/B comparison against the
embedding-space variant.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from kornia.augmentation import RandomGaussianNoise
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from image import Model, MNIST  # noqa: E402
from image.sparse import Model as Sparse  # noqa: E402

OUT = REPO / "baseline"
OUT.mkdir(exist_ok=True)

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device={device}")

# ---------- data ----------
# datasets.MNIST writes to ./data — point cwd at exercises/ so it reuses the
# already-downloaded copy at exercises/data/MNIST.
import os
os.chdir(REPO / "exercises")

train = MNIST(train=True, device=device)
test = MNIST(train=False, device=device)

# ---------- original model ----------
model = Model.from_config(epochs=20).to(device)
hist = model.fit(train, test, RandomGaussianNoise(std=0.4))
print(hist.tail(3))

# ---------- sparse decomposition (pixel space, current behavior) ----------
sparse = Sparse.from_config(rank=64).to(device)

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

print(f"orig_acc={orig_acc:.4f} sparse_acc={sparse_acc:.4f} final_cos={final_cos:.4f}")

# ---------- decompose + visualize ----------
plus, minus, down, sigma = sparse.decompose()
plus, minus, down, sigma = plus.cpu(), minus.cpu(), down.cpu(), sigma.cpu()

K = 8
fig, axes = plt.subplots(3, K, figsize=(K * 1.4, 4.4),
                         gridspec_kw=dict(hspace=0.15, wspace=0.1))
for i in range(K):
    p = plus[:, i].view(28, 28).flip(0).numpy()
    m = minus[:, i].view(28, 28).flip(0).numpy()
    vmax_p = np.abs(p).max() + 1e-8
    vmax_m = np.abs(m).max() + 1e-8
    axes[0, i].imshow(p, cmap="RdBu_r", vmin=-vmax_p, vmax=vmax_p, origin="lower")
    axes[1, i].imshow(m, cmap="RdBu_r", vmin=-vmax_m, vmax=vmax_m, origin="lower")
    axes[2, i].bar(np.arange(10), down[:, i].numpy(), color="gray")
    axes[2, i].set_xticks(np.arange(10))
    axes[2, i].set_xticklabels(np.arange(10), fontsize=6)
    axes[2, i].set_ylim(-1, 1)
    for r in (0, 1):
        axes[r, i].set_xticks([])
        axes[r, i].set_yticks([])
    axes[0, i].set_title(f"σ={sigma[i].item():.2f}", fontsize=7)
axes[0, 0].set_ylabel("l+r", fontsize=8)
axes[1, 0].set_ylabel("l-r", fontsize=8)
axes[2, 0].set_ylabel("logits", fontsize=8)
fig.suptitle(
    f"BASELINE (pixel-space): rank=64, sparse_acc={sparse_acc:.3f}, "
    f"cos={final_cos:.3f}", fontsize=10)
fig.savefig(OUT / "baseline_components.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# sigma spectrum
fig, ax = plt.subplots(figsize=(6, 3))
ax.bar(np.arange(len(sigma)), sigma.numpy())
ax.set_xlabel("component")
ax.set_ylabel("sigma")
ax.set_title("BASELINE sigma spectrum (pixel space)")
fig.savefig(OUT / "baseline_sigma.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# ---------- save metrics ----------
metrics = {
    "device": device,
    "rank": 64,
    "muon_lr": 0.02,
    "muon_momentum": 0.95,
    "steps": 200,
    "model_epochs": 20,
    "orig_acc": orig_acc,
    "sparse_acc": sparse_acc,
    "final_cosine": final_cos,
    "loss_curve_first_5": losses[:5],
    "loss_curve_last_5": losses[-5:],
    "sigma_top8": sigma[:8].tolist(),
    "sigma_sum": float(sigma.sum().item()),
    "sigma_top8_share": float(sigma[:8].sum().item() / sigma.sum().item()),
}
(OUT / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2))
torch.save(model.state_dict(), OUT / "model.pt")
torch.save(sparse.state_dict(), OUT / "sparse_pixel.pt")
print(json.dumps(metrics, indent=2))
print(f"saved → {OUT}")
