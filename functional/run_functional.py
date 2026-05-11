"""Suggestion 6: behavioral / functional loss on real data.

Adds a relative-MSE-on-logits term to the weight-space cosine objective:

    loss = (1 - λ) · (1 - sparse.similarity(model))
         + λ · mean((sparse(x) - model(x))^2) / mean(model(x)^2)

The functional term is normalized by signal power so both losses start near
1 and decay toward 0; λ is a clean dimensionless blend.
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

OUT = REPO / "functional"
OUT.mkdir(exist_ok=True)
BASELINE = REPO / "baseline"
SYM = REPO / "symmetric"

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device={device}")

# ---------- data ----------
import os
os.chdir(REPO / "exercises")

train = MNIST(train=True, device=device)
test = MNIST(train=False, device=device)

# ---------- original model ----------
model = Model.from_config(epochs=20).to(device)
model.load_state_dict(torch.load(BASELINE / "model.pt", map_location=device))
model.eval()
print(f"loaded original model from {BASELINE / 'model.pt'}")

# ---------- training loop ----------
LAMBDA = 0.05  # Pareto knee from sweep_lambda.py — see functional/sweep/.
BATCH = 2048
STEPS = 200

sparse = Sparse.from_config(rank=64).to(device).bind(model)
optimizer = torch.optim.Muon(sparse.parameters(), lr=0.02, momentum=0.95)
scheduler = CosineAnnealingLR(optimizer, T_max=STEPS)

loader = DataLoader(train, batch_size=BATCH, shuffle=True,
                    drop_last=True, collate_fn=_collator(transform=None))
batch_iter = iter(loader)

torch.set_grad_enabled(True)
w_losses, f_losses, total_losses = [], [], []
for _ in (pbar := tqdm(range(STEPS))):
    try:
        x, _ = next(batch_iter)
    except StopIteration:
        batch_iter = iter(loader)
        x, _ = next(batch_iter)

    w_loss = 1 - sparse.similarity(model)
    with torch.no_grad():
        target_logits = model(x)
    pred_logits = sparse(x)
    mse = (pred_logits - target_logits).pow(2).mean()
    sig = target_logits.detach().pow(2).mean().clamp(min=1e-8)
    f_loss = mse / sig

    loss = (1 - LAMBDA) * w_loss + LAMBDA * f_loss

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()

    w_losses.append(w_loss.item())
    f_losses.append(f_loss.item())
    total_losses.append(loss.item())
    pbar.set_description(f"w={w_loss.item():.3f} f={f_loss.item():.3f}")
torch.set_grad_enabled(False)

# ---------- evaluation ----------
with torch.no_grad():
    orig_logits = model(test.x)
    sparse_logits = sparse(test.x)
    orig_argmax = orig_logits.argmax(-1)
    sparse_argmax = sparse_logits.argmax(-1)

    orig_acc = (orig_argmax == test.y).float().mean().item()
    sparse_acc = (sparse_argmax == test.y).float().mean().item()
    final_cos = sparse.similarity(model).item()

    agreement_rate = (sparse_argmax == orig_argmax).float().mean().item()

    # per-class agreement, grouped by what the model predicted
    agreement_per_class = []
    for c in range(10):
        mask = orig_argmax == c
        if mask.sum() == 0:
            agreement_per_class.append(float("nan"))
        else:
            agreement_per_class.append(
                (sparse_argmax[mask] == c).float().mean().item())

    logit_mse = (sparse_logits - orig_logits).pow(2).mean().item()
    logit_kl = F.kl_div(
        F.log_softmax(sparse_logits, dim=-1),
        F.softmax(orig_logits, dim=-1),
        reduction="batchmean",
    ).item()

    # carry-over slack diagnostics from Suggestion 1
    P_emb, N_emb = sparse.P.data, sparse.N.data
    overlap_emb = ((P_emb * N_emb).sum(dim=0).abs()
                   / (P_emb.norm(dim=0) * N_emb.norm(dim=0)).clamp(min=1e-8)).cpu()
    P_pix = sparse.w_e.T @ P_emb
    N_pix = sparse.w_e.T @ N_emb
    overlap_pix = ((P_pix * N_pix).sum(dim=0).abs()
                   / (P_pix.norm(dim=0) * N_pix.norm(dim=0)).clamp(min=1e-8)).cpu()

print(f"\norig_acc={orig_acc:.4f} sparse_acc={sparse_acc:.4f} agreement={agreement_rate:.4f}")
print(f"final_cos={final_cos:.4f} logit_mse={logit_mse:.4f} logit_kl={logit_kl:.4f}")
print(f"PN overlap (pix) mean={overlap_pix.mean():.3f} max={overlap_pix.max():.3f}")

# ---------- decompose + visualize ----------
P_pix_v, N_pix_v, down, sigma = sparse.decompose()
P_pix_v, N_pix_v, down, sigma = P_pix_v.cpu(), N_pix_v.cpu(), down.cpu(), sigma.cpu()

K = 8
fig, axes = plt.subplots(3, K, figsize=(K * 1.4, 4.4),
                         gridspec_kw=dict(hspace=0.15, wspace=0.1))
for i in range(K):
    p = P_pix_v[:, i].view(28, 28).flip(0).numpy()
    n = N_pix_v[:, i].view(28, 28).flip(0).numpy()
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
    f"FUNCTIONAL (λ={LAMBDA}): rank=64, sparse_acc={sparse_acc:.3f}, "
    f"agreement={agreement_rate:.3f}, cos={final_cos:.3f}", fontsize=10)
fig.savefig(OUT / "functional_components.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# sigma spectrum
fig, ax = plt.subplots(figsize=(6, 3))
ax.bar(np.arange(len(sigma)), sigma.numpy())
ax.set_xlabel("component")
ax.set_ylabel("sigma = (‖P‖²+‖N‖²)·‖D‖")
ax.set_title("FUNCTIONAL sigma spectrum")
fig.savefig(OUT / "functional_sigma.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# loss curves — separate w and f
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(w_losses, label="w_loss = 1 − cos(B, B̂)", color="#3a7")
ax.plot(f_losses, label="f_loss = MSE / signal²", color="#c64")
ax.plot(total_losses, label=f"total = (1−λ)·w + λ·f, λ={LAMBDA}",
        color="#222", linestyle="--", alpha=0.6)
ax.set_xlabel("step"); ax.set_ylabel("loss"); ax.legend()
ax.set_title("Functional run: per-term losses")
fig.tight_layout()
fig.savefig(OUT / "loss_curves.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# per-class agreement bar
fig, ax = plt.subplots(figsize=(6, 3))
ax.bar(np.arange(10), agreement_per_class, color="#3a7")
ax.axhline(agreement_rate, linestyle="--", color="black",
           label=f"overall = {agreement_rate:.3f}")
ax.set_xlabel("class predicted by model")
ax.set_ylabel("P(sparse agrees)")
ax.set_xticks(np.arange(10))
ax.set_ylim(0, 1.02)
ax.legend()
ax.set_title("Per-class agreement (sparse vs model on test)")
fig.tight_layout()
fig.savefig(OUT / "agreement_per_class.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# A/B against symmetric
from PIL import Image
sym_png = Image.open(SYM / "symmetric_components.png")
fun_png = Image.open(OUT / "functional_components.png")
w = max(sym_png.width, fun_png.width)
h = sym_png.height + fun_png.height + 20
canvas = Image.new("RGB", (w, h), "white")
canvas.paste(sym_png, (0, 0))
canvas.paste(fun_png, (0, sym_png.height + 20))
canvas.save(OUT / "ab_compare.png")

# ---------- save metrics ----------
metrics = {
    "device": device,
    "rank": 64,
    "lambda": LAMBDA,
    "batch": BATCH,
    "steps": STEPS,
    "muon_lr": 0.02,
    "muon_momentum": 0.95,
    "orig_acc": orig_acc,
    "sparse_acc": sparse_acc,
    "agreement_rate": agreement_rate,
    "agreement_per_class": agreement_per_class,
    "final_cosine": final_cos,
    "logit_mse_test": logit_mse,
    "logit_kl_test": logit_kl,
    "w_loss_first_5": w_losses[:5],
    "w_loss_last_5": w_losses[-5:],
    "f_loss_first_5": f_losses[:5],
    "f_loss_last_5": f_losses[-5:],
    "sigma_top8": sigma[:8].tolist(),
    "sigma_sum": float(sigma.sum().item()),
    "sigma_top8_share": float(sigma[:8].sum().item() / sigma.sum().item()),
    "PN_overlap_pix_mean": overlap_pix.mean().item(),
    "PN_overlap_pix_p90": overlap_pix.quantile(0.9).item(),
    "PN_overlap_pix_max": overlap_pix.max().item(),
    "PN_overlap_emb_mean": overlap_emb.mean().item(),
    "PN_overlap_emb_p90": overlap_emb.quantile(0.9).item(),
    "PN_overlap_emb_max": overlap_emb.max().item(),
}
(OUT / "functional_metrics.json").write_text(json.dumps(metrics, indent=2))
torch.save(sparse.state_dict(), OUT / "sparse_functional.pt")
print(json.dumps(metrics, indent=2))
print(f"saved → {OUT}")
