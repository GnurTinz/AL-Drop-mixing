"""Drop-Mixing active learning query strategy.

For every unlabeled sample ``u`` with deterministic embedding ``z_u`` and ``m`` cached
internal-encoder dropout embeddings ``z_u^(k)`` (extracted offline via the Last-Block
Split-Encoder in ``ALFM.src.models.internal_dropout``):

1. Compute the classifier's pseudo-label ``y*_u = argmax f_c(z_u)`` and input-embedding
   gradient ``g_u = grad_{z_u} CE(f_c(z_u), y*_u)`` in ``eval()`` mode (no classifier
   dropout). Project the ``m`` cached dropout embeddings through the same ``eval()``
   feature extractor.
2. For each branch ``k`` with perturbation ``Delta^(k) = z_u^(k) - z_u``, define the
   convex gradient-guided mixing path:
       ``alpha^(k)_j(eps) = clip(eps * ||Delta^(k)|| / (||g_u|| + delta) * g_{u,j} / Delta^(k)_j, 0, 1 - delta)``
       ``z~^(k)(eps) = alpha^(k)(eps) * z_u^(k) + (1 - alpha^(k)(eps)) * z_u``
   and find the per-sample critical mixing budget:
       ``eps*(u) = min_k inf { eps > 0 : argmax f_c(z~^(k)(eps)) != y*_u }``
   via a coarse log-grid bracket followed by vectorized GPU bisection (``+inf`` if
   sample ``u`` never flips).
3. Determine the adaptive candidate pool size without query hyperparameters using the
   parameter-free L2 epistemic decay ``p_t = 1 / sqrt(1 + s_t^2)`` where
   ``s_t = |D_l| / C`` is the mean number of labeled samples per class:
       ``K_t = min(|D_u|, max(B, ceil(p_t * |D_u|)))``
   and keep the ``K_t`` finite-``eps*`` unlabeled points with smallest ``eps*(u)``.
4. Select ``B`` diverse representatives from the candidate pool via Faiss K-Means
   (closest unique point per centroid) on L2-normalized main embeddings ``z_u``.
   If fewer than ``B`` unlabeled points have finite ``eps*(u)``, fill the remainder
   uniformly at random from the non-candidate unlabeled pool.
"""

import logging
import time
from typing import Any
from typing import Dict
from typing import List
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from ALFM.src.clustering.kmeans import select_unique_nearest_to_centroids
from ALFM.src.models.internal_dropout import load_dropout_features
from ALFM.src.query_strategies.base_query import BaseQuery


DELTA = 1e-8


def compute_alpha_star(
    z: torch.Tensor,
    z_drop: torch.Tensor,
    grad: torch.Tensor,
    eps: float,
    delta: float = DELTA,
) -> torch.Tensor:
    """Convex gradient-guided mixing weights towards each internal-dropout branch.

    Args:
        z: main embeddings, shape ``(B, D)``.
        z_drop: internal-dropout embeddings, shape ``(B, m, D)``.
        grad: CE-loss gradients w.r.t. ``z`` (pseudo-labels), shape ``(B, D)``.
        eps: mixing budget ``epsilon > 0``.
        delta: numerical stability / zero-guard constant.

    Returns:
        ``alpha*`` of shape ``(B, m, D)`` satisfying ``0 <= alpha* < 1``.
    """
    diff = z_drop - z.unsqueeze(1)
    diff_norm = torch.linalg.vector_norm(diff, dim=-1, keepdim=True)
    grad_norm = torch.linalg.vector_norm(grad, dim=-1, keepdim=True).unsqueeze(1)

    valid = diff.abs() > delta
    safe_diff = torch.where(valid, diff, torch.ones_like(diff))
    alpha_hat = eps * diff_norm / (grad_norm + delta) * (grad.unsqueeze(1) / safe_diff)
    alpha_hat = torch.where(valid, alpha_hat, torch.zeros_like(alpha_hat))

    upper = 1.0 - max(delta, torch.finfo(alpha_hat.dtype).eps)
    return alpha_hat.clamp(min=0.0, max=upper)


def mix_features(
    z: torch.Tensor, z_drop: torch.Tensor, alpha: torch.Tensor
) -> torch.Tensor:
    """``z~^(k) = alpha * z^(k) + (1 - alpha) * z`` -> shape ``(B, m, D)``."""
    return alpha * z_drop + (1.0 - alpha) * z.unsqueeze(1)


@torch.no_grad()
def compute_critical_eps(
    z: torch.Tensor,
    z_drop: torch.Tensor,
    grad: torch.Tensor,
    y_star: torch.Tensor,
    linear: torch.nn.Module,
    delta: float = DELTA,
    log10_lo: float = -5.0,
    log10_hi: float = 2.0,
    n_steps: int = 6,
) -> torch.Tensor:
    """Compute per-sample critical mixing budget ``eps*(u)`` via bracket + log-bisection.

    ``eps*(u)`` is the smallest mixing budget ``eps > 0`` at which at least one of the
    ``m`` internal-encoder dropout branches flips the linear classifier away from
    ``y_star``. Scanning a coarse 0.5-decade log-grid before bisection guarantees finding
    the *first* crossing even when coordinate clamping makes the mixed trajectory
    non-monotonic at large ``eps``. Samples that never flip receive ``+inf``.
    """
    b, m, _ = z_drop.shape
    diff = z_drop - z.unsqueeze(1)
    d_norm = torch.linalg.vector_norm(diff, dim=-1, keepdim=True)
    g_norm = torch.linalg.vector_norm(grad, dim=-1, keepdim=True).unsqueeze(1)
    valid = diff.abs() > delta
    safe_d = torch.where(valid, diff, torch.ones_like(diff))
    coeff = (d_norm / (g_norm + delta)) * (grad.unsqueeze(1) / safe_d)
    coeff = torch.where(valid & (coeff > 0), coeff, torch.zeros_like(coeff))

    upper = 1.0 - max(delta, torch.finfo(diff.dtype).eps)
    eps_star = torch.full((b,), float("inf"), dtype=z.dtype, device=z.device)

    # 1. Coarse log10 scan (0.5-decade spacing) to bracket the first prediction flip
    n_grid = int(round((log10_hi - log10_lo) * 2)) + 1
    grid = torch.linspace(log10_lo, log10_hi, n_grid, dtype=z.dtype, device=z.device)
    first_idx = torch.full((b,), -1, dtype=torch.long, device=z.device)

    for g_idx in range(n_grid):
        rem = torch.nonzero(first_idx < 0, as_tuple=False).flatten()
        if len(rem) == 0:
            break
        eps_g = float(10.0 ** grid[g_idx].item())
        alpha_g = (eps_g * coeff[rem]).clamp(min=0.0, max=upper)
        z_g = mix_features(z[rem], z_drop[rem], alpha_g)
        y_g = linear(z_g.reshape(len(rem) * m, -1)).argmax(dim=1).reshape(len(rem), m)
        flipped = (y_g != y_star[rem].unsqueeze(1)).any(dim=1)
        first_idx[rem[flipped]] = g_idx

    eps_star[first_idx == 0] = 10.0 ** log10_lo

    # 2. Refine inside the narrow 0.5-decade bracket [grid[idx - 1], grid[idx]]
    sub = torch.nonzero(first_idx > 0, as_tuple=False).flatten()
    if len(sub) == 0:
        return eps_star

    zs, zds, cs, yss = z[sub], z_drop[sub], coeff[sub], y_star[sub]
    hi = grid[first_idx[sub]].clone()
    lo = grid[first_idx[sub] - 1].clone()

    for _ in range(n_steps):
        mid = 0.5 * (lo + hi)
        eps_mid = (10.0 ** mid).view(-1, 1, 1)
        alpha_m = (eps_mid * cs).clamp(min=0.0, max=upper)
        z_m = mix_features(zs, zds, alpha_m)
        y_m = linear(z_m.reshape(len(sub) * m, -1)).argmax(dim=1).reshape(len(sub), m)
        flipped = (y_m != yss.unsqueeze(1)).any(dim=1)
        hi = torch.where(flipped, mid, hi)
        lo = torch.where(flipped, lo, mid)

    eps_star[sub] = 10.0 ** hi
    return eps_star


class DropMixing(BaseQuery):
    """Parameter-free Drop-Mixing active learning query strategy."""

    def __init__(
        self,
        drop_mixing_m: int = 5,
        encoder_drop_rate: float = 0.3,
        last_k_blocks: Optional[int] = 1,
        batch_size: int = 4096,
        vector_file: Optional[str] = None,
        drop_features: Optional[NDArray[Any]] = None,
        **params: Any,
    ) -> None:
        """Create the Drop-Mixing sampler.

        Args:
            drop_mixing_m: number ``m`` of internal-encoder dropout branches.
            encoder_drop_rate: dropout rate ``rho`` used during offline extraction.
            last_k_blocks: Split-Encoder depth ``K`` (default ``1``; ``None`` = full encoder).
            batch_size: unlabeled samples per vectorized GPU chunk.
            vector_file: main HDF feature file; the dropout cache sits next to it.
            drop_features: pre-loaded ``(N, m, D)`` dropout embeddings (for tests).
        """
        super().__init__(**params)
        num_samples, D = self.features.shape

        self.m = int(drop_mixing_m)
        self.rho = float(encoder_drop_rate)
        self.last_k_blocks = None if last_k_blocks is None else int(last_k_blocks)
        self.batch_size = int(batch_size)
        self.num_classes = max(1, int(len(np.unique(self.labels))))
        self.history: List[Dict[str, Any]] = []

        if drop_features is None:
            if vector_file is None:
                raise ValueError("drop_mixing requires 'vector_file' or 'drop_features'")
            drop_features = load_dropout_features(
                vector_file,
                self.m,
                self.rho,
                expected_shape=(num_samples, D),
                last_k_blocks=self.last_k_blocks,
            )

        if tuple(drop_features.shape) != (num_samples, self.m, D):
            raise ValueError(
                f"drop_features has shape {tuple(drop_features.shape)}, "
                + f"expected {(num_samples, self.m, D)}"
            )

        self.drop_features = drop_features
        logging.info(
            f"drop_mixing: m={self.m}, rho={self.rho}, "
            + f"last_k_blocks={self.last_k_blocks}, D={D}"
        )

    def _pool_ratio(self) -> float:
        """Parameter-free L2 epistemic decay ``p_t = 1 / sqrt(1 + s_t^2)``."""
        samples_per_class = float(np.count_nonzero(self.labeled_pool)) / self.num_classes
        return float(1.0 / np.sqrt(1.0 + samples_per_class * samples_per_class))

    def meta_dict(self) -> Dict[str, Any]:
        return {
            "eps": None,
            "num_candidates": None,
            "candidate_ratio": None,
            "num_fallback": None,
            "query_time_s": None,
        }

    def _amp_dtype(self, device: torch.device) -> Optional[torch.dtype]:
        """Autocast dtype matching the trainer precision used for ``z_u``."""
        trainer_cfg = getattr(self.model, "trainer_cfg", None)
        precision = str(getattr(trainer_cfg, "precision", "32")) if trainer_cfg else "32"

        if device.type != "cuda":
            return None
        if "bf16" in precision:
            return torch.bfloat16
        if "16" in precision:
            return torch.float16
        return None

    @torch.no_grad()
    def _compute_all_critical_eps(
        self,
        unlabeled_indices: NDArray[np.int64],
        z_u: torch.Tensor,
        grads: torch.Tensor,
        y_star: torch.Tensor,
    ) -> torch.Tensor:
        """Compute critical mixing budget ``eps*(u)`` for every unlabeled sample."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        classifier = self.model.classifier
        feature_extractor, linear = classifier.feature_extractor, classifier.linear

        modes = {mod: mod.training for mod in classifier.modules()}
        params = list(classifier.parameters()) + list(classifier.buffers())
        orig_device = params[0].device if params else torch.device("cpu")
        classifier.eval()  # BatchNorm running stats, no classifier dropout
        classifier.to(device)

        amp_dtype = self._amp_dtype(device)
        eps_star = torch.full((len(unlabeled_indices),), float("inf"), dtype=torch.float32)

        try:
            for start in range(0, len(unlabeled_indices), self.batch_size):
                end = start + self.batch_size
                idx = unlabeled_indices[start:end]

                raw = np.asarray(self.drop_features[idx], dtype=np.float32)
                raw_t = torch.from_numpy(raw).to(device)
                b, m, D = raw_t.shape

                with torch.autocast(
                    device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None
                ):
                    z_drop = feature_extractor(raw_t.reshape(b * m, D))
                z_drop = z_drop.float().reshape(b, m, -1)

                z = z_u[start:end].to(device).float()
                g = grads[start:end].to(device).float()
                ys = y_star[start:end].to(device)

                eps_star[start:end] = compute_critical_eps(z, z_drop, g, ys, linear).cpu()
        finally:
            classifier.to(orig_device)
            for mod, mode in modes.items():
                mod.train(mode)

        return eps_star

    def query(self, num_samples: int) -> NDArray[np.bool_]:
        """Select ``num_samples`` unlabeled datapoints to label next."""
        start_time = time.perf_counter()
        self.meta_data = self.meta_dict()
        unlabeled_indices = np.flatnonzero(~self.labeled_pool)
        num_unlabeled = len(unlabeled_indices)

        if num_samples > num_unlabeled:
            raise ValueError(
                f"num_samples ({num_samples}) is greater than unlabeled pool size ({num_unlabeled})"
            )

        probs, z_u, grads = self.model.get_alpha_grad(self.features[unlabeled_indices])
        y_star = probs.argmax(dim=1)

        # Stage 1 & 2: rank by critical budget eps*(u), keep top p_t = 1 / sqrt(1 + s_t^2)
        eps_star = self._compute_all_critical_eps(unlabeled_indices, z_u, grads, y_star)
        p_t = self._pool_ratio()
        target_k = min(num_unlabeled, max(num_samples, int(np.ceil(p_t * num_unlabeled))))
        finite_idx = torch.nonzero(torch.isfinite(eps_star), as_tuple=False).flatten()

        if len(finite_idx) >= target_k:
            _, top_pos = torch.topk(eps_star[finite_idx], k=target_k, largest=False)
            candidates, _ = torch.sort(finite_idx[top_pos])
        else:
            candidates = finite_idx

        num_candidates = len(candidates)
        eps_t = (
            float(eps_star[candidates].max().item()) if num_candidates > 0 else float("inf")
        )
        num_fallback = 0

        # Stage 3: diverse batch selection via Unique-Nearest Faiss K-Means
        if num_candidates >= num_samples:
            candidate_vectors = F.normalize(z_u[candidates]).numpy()
            selected = select_unique_nearest_to_centroids(candidate_vectors, num_samples)
            chosen = candidates[selected]
        else:
            num_fallback = num_samples - num_candidates
            logging.warning(
                f"drop_mixing: only |I|={num_candidates} candidates for budget "
                + f"B={num_samples}; filling {num_fallback} slots uniformly at random"
            )
            in_cand = torch.zeros(num_unlabeled, dtype=torch.bool)
            in_cand[candidates] = True
            remaining = torch.nonzero(~in_cand, as_tuple=False).flatten()
            idx = np.random.choice(len(remaining), num_fallback, replace=False)
            chosen = torch.cat([candidates, remaining[torch.from_numpy(idx)]])

        mask = np.zeros(len(self.features), dtype=bool)
        mask[unlabeled_indices[chosen.numpy()]] = True

        if mask.sum() != num_samples or (mask & self.labeled_pool).any():
            raise RuntimeError("drop_mixing selection violated uniqueness / pool invariants")

        elapsed = time.perf_counter() - start_time
        self.meta_data = {
            "iteration": int(self.iteration),
            "eps": float(eps_t),
            "num_unlabeled": int(num_unlabeled),
            "budget": int(num_samples),
            "num_candidates": int(num_candidates),
            "candidate_ratio": num_candidates / num_unlabeled,
            "num_fallback": int(num_fallback),
            "query_time_s": elapsed,
        }
        self.history.append(dict(self.meta_data))

        logging.info(
            f"drop_mixing [iter {self.iteration}] eps={eps_t:.4f}, |I|={num_candidates} "
            + f"(|I|/|D_u|={num_candidates / num_unlabeled:.4f}), B={num_samples}, "
            + f"fallback={num_fallback}, query time={elapsed:.2f}s"
        )
        return mask
