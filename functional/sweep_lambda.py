"""λ sweep for the weight/functional blend.

Loss:  (1 - λ) · (1 - cos(B, B̂)) + λ · MSE / signal²

Goal: find the Pareto-optimal point that maximizes faithfulness (logit MSE,
agreement) while minimizing PN-overlap regression. Reuses the same baseline
model checkpoint and seed across all runs so curves are directly comparable.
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

OUT = REPO / "functional" / "sweep"
OUT.mkdir(parents=True, exist_ok=True)
BASELINE = REPO / "baseline"

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device={device}")

import os
os.chdir(REPO / "exercises")
train = MNIST(train=True, device=device)
test = MNIST(train=False, device=device)

model = Model.from_config(epochs=20).to(device)
model.load_state_dict(torch.load(BASELINE / "model.pt", map_location=device))
model.eval()

LAMBDAS = [0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0]
BATCH = 2048
STEPS = 200

results = []
for lam in LAMBDAS:
    sparse = Sparse.from_config(rank=64).to(device).bind(model)
    optimizer = torch.optim.Muon(sparse.parameters(), lr=0.02, momentum=0.95)
    scheduler = CosineAnnealingLR(optimizer, T_max=STEPS)

    loader = DataLoader(train, batch_size=BATCH, shuffle=True,
                        drop_last=True, collate_fn=_collator(transform=None))
    batch_iter = iter(loader)

    torch.set_grad_enabled(True)
    for _ in tqdm(range(STEPS), desc=f"λ={lam}"):
        try:
            x, _ = next(batch_iter)
        except StopIteration:
            batch_iter = iter(loader); x, _ = next(batch_iter)

        w_loss = 1 - sparse.similarity(model)
        if lam > 0:
            with torch.no_grad():
                target = model(x)
            pred = sparse(x)
            mse = (pred - target).pow(2).mean()
            f_loss = mse / target.detach().pow(2).mean().clamp(min=1e-8)
        else:
            f_loss = torch.zeros((), device=device)

        loss = (1 - lam) * w_loss + lam * f_loss
        optimizer.zero_grad(); loss.backward()
        optimizer.step(); scheduler.step()
    torch.set_grad_enabled(False)

    with torch.no_grad():
        ol = model(test.x); sl = sparse(test.x)
        oa = ol.argmax(-1); sa = sl.argmax(-1)
        sparse_acc = (sa == test.y).float().mean().item()
        agreement = (sa == oa).float().mean().item()
        cos = sparse.similarity(model).item()
        mse = (sl - ol).pow(2).mean().item()
        kl = F.kl_div(F.log_softmax(sl, -1), F.softmax(ol, -1),
                      reduction="batchmean").item()

        P, N = sparse.P.data, sparse.N.data
        ovl_emb = ((P * N).sum(dim=0).abs()
                   / (P.norm(dim=0) * N.norm(dim=0)).clamp(min=1e-8)).cpu()
        Pp = sparse.w_e.T @ P; Np = sparse.w_e.T @ N
        ovl_pix = ((Pp * Np).sum(dim=0).abs()
                   / (Pp.norm(dim=0) * Np.norm(dim=0)).clamp(min=1e-8)).cpu()

        sigma = ((P.norm(dim=0) ** 2 + N.norm(dim=0) ** 2) * sparse.down.norm(dim=0)).cpu()
        sigma, _ = sigma.sort(descending=True)

    print(f"λ={lam:.2f}  acc={sparse_acc:.4f}  agree={agreement:.4f}  "
          f"mse={mse:.4f}  kl={kl:.4f}  cos={cos:.4f}  "
          f"PN_pix(mean/p90/max)={ovl_pix.mean():.3f}/{ovl_pix.quantile(0.9):.3f}/{ovl_pix.max():.3f}")

    results.append({
        "lambda": lam,
        "sparse_acc": sparse_acc,
        "agreement": agreement,
        "logit_mse": mse,
        "logit_kl": kl,
        "cosine": cos,
        "PN_pix_mean": ovl_pix.mean().item(),
        "PN_pix_p90": ovl_pix.quantile(0.9).item(),
        "PN_pix_max": ovl_pix.max().item(),
        "PN_emb_mean": ovl_emb.mean().item(),
        "PN_emb_p90": ovl_emb.quantile(0.9).item(),
        "sigma_top8_share": float(sigma[:8].sum() / sigma.sum()),
        "sigma_top8": sigma[:8].tolist(),
        "sigma_sum": float(sigma.sum()),
    })

(OUT / "sweep_metrics.json").write_text(json.dumps(results, indent=2))

# ---------- plots ----------
lams = np.array([r["lambda"] for r in results])
agree = np.array([r["agreement"] for r in results])
mse = np.array([r["logit_mse"] for r in results])
kl = np.array([r["logit_kl"] for r in results])
cos = np.array([r["cosine"] for r in results])
ovl_mean = np.array([r["PN_pix_mean"] for r in results])
ovl_max = np.array([r["PN_pix_max"] for r in results])
ovl_p90 = np.array([r["PN_pix_p90"] for r in results])
top8 = np.array([r["sigma_top8_share"] for r in results])

# trade-off curves vs λ
fig, axes = plt.subplots(2, 2, figsize=(11, 7))

ax = axes[0, 0]
ax.plot(lams, mse, "o-", color="#c64", label="logit MSE")
ax.set_yscale("log"); ax.set_xlabel("λ"); ax.set_ylabel("logit MSE (log)")
ax.set_title("Faithfulness: logit MSE")
ax.grid(alpha=0.3)

ax = axes[0, 1]
ax.plot(lams, 1 - agree, "o-", color="#c64", label="1 − agreement")
ax.plot(lams, kl, "s--", color="#3a7", label="logit KL", alpha=0.7)
ax.set_yscale("log"); ax.set_xlabel("λ"); ax.set_ylabel("(log)")
ax.set_title("Faithfulness: 1−agreement & KL")
ax.legend(); ax.grid(alpha=0.3)

ax = axes[1, 0]
ax.plot(lams, ovl_mean, "o-", color="#36c", label="mean")
ax.plot(lams, ovl_p90, "s--", color="#36c", alpha=0.6, label="p90")
ax.plot(lams, ovl_max, "^:", color="#36c", alpha=0.4, label="max")
ax.set_xlabel("λ"); ax.set_ylabel("|⟨P, N⟩| / (‖P‖·‖N‖)")
ax.set_title("Regression: PN overlap (pixel space)")
ax.legend(); ax.grid(alpha=0.3); ax.set_ylim(0, 1)

ax = axes[1, 1]
ax.plot(lams, cos, "o-", color="#3a7", label="cosine(B, B̂)")
ax.plot(lams, top8, "s--", color="#888", label="σ top-8 share")
ax.set_xlabel("λ"); ax.set_ylabel("")
ax.set_title("Side metrics")
ax.legend(); ax.grid(alpha=0.3)

fig.suptitle("λ sweep — trade-off curves", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "tradeoff_curves.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# Pareto: faithfulness vs PN overlap
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

ax = axes[0]
ax.plot(ovl_mean, mse, "o-", color="#222")
for x, y, l in zip(ovl_mean, mse, lams):
    ax.annotate(f"λ={l}", (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8)
ax.set_xlabel("PN overlap (mean, pixel space)")
ax.set_ylabel("logit MSE (log)")
ax.set_yscale("log")
ax.set_title("Pareto: faithfulness ↔ PN overlap")
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(ovl_mean, 1 - agree, "o-", color="#222")
for x, y, l in zip(ovl_mean, 1 - agree, lams):
    ax.annotate(f"λ={l}", (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8)
ax.set_xlabel("PN overlap (mean, pixel space)")
ax.set_ylabel("1 − agreement (log)")
ax.set_yscale("log")
ax.set_title("Pareto: agreement ↔ PN overlap")
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(OUT / "pareto.png", dpi=140, bbox_inches="tight")
plt.close(fig)

print(f"\nsaved → {OUT}")
