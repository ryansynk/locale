"""PCA whitening: every encoder vector is centred, rotated onto the top
pca_dim eigenvectors of a sample's covariance, scaled by eigenvalue ** -alpha
on each and renormalised to unit length; then the same exact scan as
ExactEngine. Queries go through the same map, so a score is the cosine of
query and index vector in the whitened space.

    y = normalize(((normalize(x) - mu) @ U_k) * lam_k ** -alpha)

alpha 0 only centres and rotates (the centred cosine when pca_dim is the full
dimension), 0.5 is full whitening (identity covariance before the
renormalisation), values between are partial. The largest eigenvalues are the
directions every vector shares; scaling them down spreads the vectors out.

Everything but the fit and the map is PCAEngine (src/pca.py): the sample, the
multi-node, multi-GPU build with its resume markers, the fp32 / fp16 / bf16
storage and the scan. projector.pt holds the map as {"proj": (d, k), "bias":
(k,)} with y = normalize(normalize(x) @ proj + bias). The stored rows are
unit-norm and keep their encoder-fbin ids."""

import time

import torch

from .config import WhitenIndex
from .pca import PCAEngine

# Eigenvalues are floored at this fraction of the largest before the power
# (experiments/whitening/sweep.py's floor): a direction with next to no
# variance in the sample would otherwise be scaled up without bound.
EIG_FLOOR = 1e-4


class WhitenEngine(PCAEngine):
    def __init__(self, cfg: WhitenIndex):
        super().__init__(cfg)

    def _fit(self, sample: torch.Tensor) -> dict[str, torch.Tensor]:
        d = sample.shape[1]
        k, alpha = self.cfg.pca_dim, self.cfg.alpha
        t0 = time.time()
        x = torch.nn.functional.normalize(sample.double(), dim=1)
        mu = x.mean(0) if self.cfg.center else torch.zeros(d, dtype=x.dtype, device=x.device)
        xc = x - mu
        # Covariance when centred, second moment otherwise; fp64 eigh of the
        # d x d matrix, as PCAEngine.
        cov = xc.T @ xc / max(len(x) - 1, 1)
        evals, evecs = torch.linalg.eigh(cov)  # ascending
        lam = evals.flip(0).clamp(min=0)[:k]
        u = evecs.flip(1)[:, :k]
        below = int((lam < EIG_FLOOR * lam[0]).sum())
        scale = lam.clamp(min=EIG_FLOOR * lam[0]) ** -alpha
        proj = u * scale  # (d, k)
        total = evals.clamp(min=0)
        print(
            f"whitening {d} -> {k}, alpha {alpha:g}, "
            f"{'centred' if self.cfg.center else 'uncentred'}, from {len(x):,} "
            f"sampled rows: |mu| {mu.norm().item():.3f}, "
            f"{(lam.sum() / total.sum()).item():.4f} of the variance kept, "
            f"participation ratio {(total.sum() ** 2 / (total**2).sum()).item():.0f}, "
            f"top/median eigenvalue {(lam[0] / lam.median()).item():.0f}, "
            f"{below} kept eigenvalue(s) below the floor ({time.time() - t0:.1f}s)"
        )
        return {
            "proj": proj.float().contiguous().cpu(),
            "bias": (-(mu @ proj)).float().contiguous().cpu(),
        }

    def _projector_shape(self) -> tuple[int, int]:
        return tuple(self.projector["proj"].shape)

    def _make_apply(self, device: str):
        proj = self.projector["proj"].to(device)
        bias = self.projector["bias"].to(device)
        normalize = torch.nn.functional.normalize
        return lambda x: normalize(normalize(x, dim=1) @ proj + bias, dim=1)
