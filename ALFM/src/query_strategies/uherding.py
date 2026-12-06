"""Uncertainty Herding (UHerding, ICLR 2025) active learning query strategy.

Matches the official BorealisAI/uherding formulation on frozen foundation-model
embeddings while replacing the dense O(N^2) kernel materialization with exact
chunked matmul + Lazy Greedy (CELF) optimization:

1. L2-normalize cached frozen embeddings g(x) without mutating shared arrays.
2. Temperature scaling (optional, default on):
   - Split L_t into (L_t^train, L_t^val) using ``val_ratio`` (stratified when
     feasible, else random via the run RNG).
   - Train a fresh, isolated temporary copy of the classifier on L_t^train
     (main classifier weights are never mutated).
   - Select tau* = argmin_{tau in T} ECE(softmax(f^temp(x) / tau), L_t^val)
     over the official grid T = np.arange(1.0, 20.0, 0.1).
   - Evaluate calibrated probabilities on U_t using the main classifier in
     eval() mode: p_hat(x) = softmax(f^main(x) / tau*).
   - Compute uncertainty U(x) (default margin: 1 - (p_1(x) - p_2(x))).
   - Fallback to U(x) = 1 (MaxHerding) if |L_t| < 5 or L_t^val is empty.
3. Adaptive RBF bandwidth (optional, default on):
   - sigma* = min_{u, v in L_t, u != v} ||g(u) - g(v)||_2, ignoring duplicate
     pairs (distance <= 1e-6), clamped to max(sigma*, sigma_min), falling back
     to ``default_sigma`` if |L_t| < 2 or all pairs are duplicates.
4. Exact chunked Lazy Greedy (CELF) maximization of the monotone submodular
   uncertainty-weighted RBF coverage objective using
   k_{sigma*}(x, x') = exp(-||g(x) - g(x')||_2^2 / (sigma*)^2).
"""

import copy
import heapq
import logging
import tempfile
import time
from typing import Any
from typing import Callable
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from omegaconf import OmegaConf

from ALFM.src.query_strategies.base_query import BaseQuery


DUPLICATE_DIST_TOL = 1e-6
DEFAULT_TEMP_GRID = np.arange(1.0, 20.0, 0.1)


def l2_normalize_features(features: NDArray[np.float32]) -> NDArray[np.float32]:
    """Return an L2-normalized float32 copy without mutating ``features``."""
    feats = np.asarray(features, dtype=np.float32)
    norms = np.linalg.norm(feats, axis=-1, keepdims=True)
    safe_norms = np.maximum(norms, 1e-12)
    return (feats / safe_norms).astype(np.float32, copy=False)


def compute_ece(
    logits: torch.Tensor,
    labels: torch.Tensor,
    n_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error matching official BorealisAI/uherding."""
    if logits.numel() == 0:
        return 0.0

    probs = F.softmax(logits.float(), dim=1)
    confidences, predictions = torch.max(probs, dim=1)
    accuracies = predictions.eq(labels.long().reshape(-1))

    bin_boundaries = torch.linspace(0.0, 1.0, n_bins + 1, device=logits.device)
    ece = torch.zeros(1, device=logits.device, dtype=torch.float32)
    for bin_lower, bin_upper in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        in_bin = confidences.gt(bin_lower.item()) & confidences.le(bin_upper.item())
        prop_in_bin = in_bin.float().mean()
        if prop_in_bin.item() > 0.0:
            accuracy_in_bin = accuracies[in_bin].float().mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return float(ece.item())


def find_optimal_temperature(
    val_logits: torch.Tensor,
    val_labels: torch.Tensor,
    temp_grid: Optional[NDArray[np.floating[Any]]] = None,
    ece_bins: int = 15,
) -> float:
    """Select tau* minimizing validation ECE over ``temp_grid``."""
    grid = DEFAULT_TEMP_GRID if temp_grid is None else np.asarray(temp_grid, dtype=np.float64)
    best_ece = float("inf")
    best_temp = 1.0

    logits_f = val_logits.detach().float()
    labels_l = val_labels.detach().long().reshape(-1).to(logits_f.device)

    for tau in grid:
        tau_f = float(tau)
        ece = compute_ece(logits_f / tau_f, labels_l, n_bins=ece_bins)
        if ece < best_ece:
            best_ece = ece
            best_temp = tau_f

    return best_temp


def compute_uncertainty(
    logits: torch.Tensor,
    tau: float = 1.0,
    uncertainty_type: str = "margin",
) -> torch.Tensor:
    """Compute per-sample uncertainty U(x) (higher = more uncertain)."""
    probs = F.softmax(logits.detach().float() / float(tau), dim=1)
    u_type = uncertainty_type.lower()

    if u_type == "margin":
        if probs.shape[1] < 2:
            return torch.ones(probs.shape[0], dtype=torch.float32, device=probs.device)
        top2 = torch.topk(probs, k=2, dim=-1, largest=True).values
        return 1.0 - (top2[:, 0] - top2[:, 1])
    if u_type == "entropy":
        return -torch.sum(probs * torch.log(probs + 1e-8), dim=1)
    if u_type in ("confidence", "conf"):
        top1 = torch.max(probs, dim=-1).values
        return 1.0 - top1

    raise ValueError(
        f"Unsupported uncertainty_type '{uncertainty_type}'. "
        "Expected one of: 'margin', 'entropy', 'confidence'."
    )


def split_labeled_indices(
    labeled_indices: NDArray[np.int64],
    labels: NDArray[np.int64],
    val_ratio: float,
) -> Tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Split ``labeled_indices`` into (train_indices, val_indices).

    Uses a stratified split whenever all present classes have >= 2 samples and
    both splits can hold at least one sample per class; otherwise falls back to
    a random split using the active NumPy RNG.
    """
    n = len(labeled_indices)
    if n == 0 or val_ratio <= 0.0:
        return labeled_indices.copy(), np.empty(0, dtype=np.int64)

    n_val = int(round(n * val_ratio))
    if n_val <= 0 or n_val >= n:
        return labeled_indices.copy(), np.empty(0, dtype=np.int64)

    y_l = np.asarray(labels[labeled_indices]).reshape(-1)
    classes, counts = np.unique(y_l, return_counts=True)
    n_classes = len(classes)

    can_stratify = (
        n_classes > 1
        and bool(np.all(counts >= 2))
        and n_val >= n_classes
        and (n - n_val) >= n_classes
    )

    if can_stratify:
        exact = counts.astype(np.float64) * (n_val / float(n))
        val_per_class = np.clip(np.floor(exact).astype(np.int64), 1, counts - 1)
        diff = n_val - int(val_per_class.sum())

        if diff > 0:
            remainders = exact - np.floor(exact)
            order = np.argsort(-remainders)
            for idx in order:
                if diff == 0:
                    break
                if val_per_class[idx] < counts[idx] - 1:
                    val_per_class[idx] += 1
                    diff -= 1
        elif diff < 0:
            remainders = exact - np.floor(exact)
            order = np.argsort(remainders)
            for idx in order:
                if diff == 0:
                    break
                if val_per_class[idx] > 1:
                    val_per_class[idx] -= 1
                    diff += 1

        train_parts: List[NDArray[np.int64]] = []
        val_parts: List[NDArray[np.int64]] = []
        for cls, k_val in zip(classes, val_per_class):
            cls_indices = labeled_indices[y_l == cls]
            perm = cls_indices[np.random.permutation(len(cls_indices))]
            val_parts.append(perm[:k_val])
            train_parts.append(perm[k_val:])

        train_idx = np.concatenate(train_parts).astype(np.int64, copy=False)
        val_idx = np.concatenate(val_parts).astype(np.int64, copy=False)
        return train_idx, val_idx

    perm = np.random.permutation(n)
    val_idx = labeled_indices[perm[:n_val]].astype(np.int64, copy=False)
    train_idx = labeled_indices[perm[n_val:]].astype(np.int64, copy=False)
    return train_idx, val_idx


@torch.no_grad()
def compute_adaptive_sigma(
    normed_labeled_features: NDArray[np.float32],
    default_sigma: float = 1.0,
    sigma_min: float = 1e-4,
    chunk_size: int = 2048,
    device: Optional[torch.device] = None,
) -> float:
    """Compute sigma* = min_{u != v in L_t} ||g(u) - g(v)||_2 safely in chunks.

    Ignores duplicate pairs with distance <= 1e-6, clamps to ``sigma_min``,
    and falls back to ``default_sigma`` if |L_t| < 2 or all pairs are duplicates.
    """
    n_l = len(normed_labeled_features)
    if n_l < 2:
        return float(default_sigma)

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_l = torch.from_numpy(np.ascontiguousarray(normed_labeled_features, dtype=np.float32)).to(dev)
    step = max(1, int(chunk_size))
    min_dist = float("inf")

    for start in range(0, n_l, step):
        end = min(start + step, n_l)
        # Avoid mm-based Euclidean distance here so exact duplicates give 0.0 cleanly
        dist = torch.cdist(
            x_l[start:end], x_l, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
        )
        local_rows = torch.arange(end - start, device=dev)
        global_cols = torch.arange(start, end, device=dev)
        dist[local_rows, global_cols] = float("inf")

        valid = dist > DUPLICATE_DIST_TOL
        if valid.any():
            chunk_min = float(dist[valid].min().item())
            if chunk_min < min_dist:
                min_dist = chunk_min

    if not np.isfinite(min_dist):
        return float(default_sigma)

    return max(min_dist, float(sigma_min))


@torch.no_grad()
def lazy_greedy_uherding(
    normed_u: NDArray[np.float32],
    normed_l: NDArray[np.float32],
    uncertainties: torch.Tensor,
    sigma: float,
    num_samples: int,
    chunk_size: int = 2048,
    device: Optional[torch.device] = None,
) -> NDArray[np.int64]:
    """Exact chunked Lazy Greedy (CELF) selection for Uncertainty Herding.

    Never materializes an N x N dense kernel matrix. Returns local indices into
    ``normed_u`` in exact greedy selection order.
    """
    n_u = len(normed_u)
    if num_samples > n_u:
        raise ValueError(
            f"num_samples ({num_samples}) is greater than unlabeled pool size ({n_u})"
        )
    if num_samples == 0:
        return np.empty(0, dtype=np.int64)

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    step_chunk = max(1, int(chunk_size))
    inv_sigma2 = 1.0 / (float(sigma) ** 2)

    x_u = torch.from_numpy(np.ascontiguousarray(normed_u, dtype=np.float32)).to(dev)
    u_weights = uncertainties.detach().to(device=dev, dtype=torch.float32).reshape(-1)
    if len(u_weights) != n_u:
        raise ValueError(
            f"uncertainties length ({len(u_weights)}) != unlabeled pool size ({n_u})"
        )

    prev_matmul_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        # 1. Initialize k_n = max_{x' in L_t} k_{sigma*}(x_n, x') for x_n in U_t
        k_max = torch.zeros(n_u, dtype=torch.float32, device=dev)
        n_l = len(normed_l)
        if n_l > 0:
            x_l = torch.from_numpy(
                np.ascontiguousarray(normed_l, dtype=np.float32)
            ).to(dev)
            for u0 in range(0, n_u, step_chunk):
                u1 = min(u0 + step_chunk, n_u)
                xu_chunk = x_u[u0:u1]
                k_chunk_max = torch.zeros(u1 - u0, dtype=torch.float32, device=dev)
                for l0 in range(0, n_l, step_chunk):
                    l1 = min(l0 + step_chunk, n_l)
                    sim = torch.matmul(xu_chunk, x_l[l0:l1].T)
                    sq_dist = torch.clamp(2.0 - 2.0 * sim, min=0.0)
                    k_block = torch.exp(-sq_dist * inv_sigma2)
                    k_chunk_max = torch.maximum(k_chunk_max, k_block.max(dim=1).values)
                k_max[u0:u1] = k_chunk_max

        # 2. Step b = 1: exact marginal gains for all candidates in chunked passes
        gains_step1 = torch.zeros(n_u, dtype=torch.float64, device=dev)
        for c0 in range(0, n_u, step_chunk):
            c1 = min(c0 + step_chunk, n_u)
            xc = x_u[c0:c1]  # (C, D)
            acc = torch.zeros(c1 - c0, dtype=torch.float64, device=dev)
            for r0 in range(0, n_u, step_chunk):
                r1 = min(r0 + step_chunk, n_u)
                sim = torch.matmul(x_u[r0:r1], xc.T)  # (R, C)
                sq_dist = torch.clamp(2.0 - 2.0 * sim, min=0.0)

                # Enforce exact zero self-distance on overlapping diagonal
                ov_lo = max(r0, c0)
                ov_hi = min(r1, c1)
                if ov_lo < ov_hi:
                    diag = torch.arange(ov_lo, ov_hi, device=dev)
                    sq_dist[diag - r0, diag - c0] = 0.0

                k_block = torch.exp(-sq_dist * inv_sigma2)
                delta_k = torch.clamp(k_block - k_max[r0:r1].unsqueeze(1), min=0.0)
                acc += torch.sum(
                    u_weights[r0:r1].unsqueeze(1) * delta_k, dim=0, dtype=torch.float64
                )
            gains_step1[c0:c1] = acc / float(n_u)

        gains_cpu = gains_step1.cpu().tolist()
        heap: List[Tuple[float, int, int]] = [
            (-float(g), idx, 1) for idx, g in enumerate(gains_cpu)
        ]
        heapq.heapify(heap)

        selected: List[int] = []
        selected_mask = np.zeros(n_u, dtype=bool)
        cur_step = 1

        while len(selected) < num_samples:
            neg_gain, cand_idx, last_step = heapq.heappop(heap)
            if selected_mask[cand_idx]:
                continue

            if last_step == cur_step:
                selected.append(cand_idx)
                selected_mask[cand_idx] = True
                if len(selected) < num_samples:
                    sim_sel = torch.matmul(x_u, x_u[cand_idx : cand_idx + 1].T).squeeze(1)
                    sq_dist_sel = torch.clamp(2.0 - 2.0 * sim_sel, min=0.0)
                    sq_dist_sel[cand_idx] = 0.0
                    k_sel = torch.exp(-sq_dist_sel * inv_sigma2)
                    k_max = torch.maximum(k_max, k_sel)
                cur_step += 1
            else:
                sim_cand = torch.matmul(x_u, x_u[cand_idx : cand_idx + 1].T).squeeze(1)
                sq_dist_cand = torch.clamp(2.0 - 2.0 * sim_cand, min=0.0)
                sq_dist_cand[cand_idx] = 0.0
                k_cand = torch.exp(-sq_dist_cand * inv_sigma2)
                delta_k = torch.clamp(k_cand - k_max, min=0.0)
                new_gain = float(
                    (torch.sum(u_weights * delta_k, dtype=torch.float64) / float(n_u)).item()
                )
                heapq.heappush(heap, (-new_gain, cand_idx, cur_step))

        return np.asarray(selected, dtype=np.int64)
    finally:
        torch.set_float32_matmul_precision(prev_matmul_prec)


@torch.no_grad()
def _extract_logits(
    model_wrapper: Any,
    features: NDArray[np.float32],
    batch_size: int = 4096,
    load_best_ckpt: bool = False,
) -> torch.Tensor:
    """Compute raw logits in eval() mode without mutating the main classifier."""
    if hasattr(model_wrapper, "get_logits") and callable(model_wrapper.get_logits):
        return model_wrapper.get_logits(features).detach().float().cpu()

    clf = model_wrapper.classifier
    if load_best_ckpt:
        trainer = getattr(model_wrapper, "trainer", None)
        ckpt_cb = getattr(trainer, "checkpoint_callback", None) if trainer is not None else None
        best_path = getattr(ckpt_cb, "best_model_path", "") if ckpt_cb is not None else ""
        if best_path:
            ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
            if "state_dict" in ckpt:
                clf.load_state_dict(ckpt["state_dict"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modes = {mod: mod.training for mod in clf.modules()}
    params = list(clf.parameters()) + list(clf.buffers())
    orig_device = params[0].device if params else torch.device("cpu")

    clf.eval()
    clf.to(device)
    outputs: List[torch.Tensor] = []
    step = max(1, int(batch_size))
    try:
        n = len(features)
        for start in range(0, n, step):
            end = min(start + step, n)
            batch_x = torch.from_numpy(
                np.ascontiguousarray(features[start:end], dtype=np.float32)
            ).to(device)
            logits = clf(batch_x)
            outputs.append(logits.detach().float().cpu())
    finally:
        clf.to(orig_device)
        for mod, mode in modes.items():
            mod.train(mode)

    return torch.cat(outputs, dim=0) if outputs else torch.empty((0, 0), dtype=torch.float32)


def _train_isolated_classifier_copy(
    main_classifier: torch.nn.Module,
    x_train: NDArray[np.float32],
    y_train: NDArray[np.int64],
    max_epochs: int = 200,
    patience: int = 20,
    min_delta: float = 1e-3,
    batch_size: int = 4096,
) -> torch.nn.Module:
    """Train a fresh, randomly reinitialized deep copy of ``main_classifier``."""
    temp_clf = copy.deepcopy(main_classifier)
    for mod in temp_clf.modules():
        if hasattr(mod, "reset_parameters"):
            mod.reset_parameters()
        if hasattr(mod, "reset_running_stats"):
            mod.reset_running_stats()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    temp_clf.to(device)
    temp_clf.train()

    lr = float(getattr(temp_clf, "lr", 1e-2))
    weight_decay = float(getattr(temp_clf, "weight_decay", 1e-2))
    optimizer = torch.optim.AdamW(temp_clf.parameters(), lr=lr, weight_decay=weight_decay)

    x_t = torch.from_numpy(np.ascontiguousarray(x_train, dtype=np.float32)).to(device)
    y_t = torch.from_numpy(np.ascontiguousarray(y_train.reshape(-1), dtype=np.int64)).to(device)
    n_train = len(x_t)

    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in temp_clf.state_dict().items()}
    stale_epochs = 0

    eff_bs = min(max(2, int(batch_size)), n_train)
    for _ in range(max_epochs):
        perm = torch.randperm(n_train, device=device)
        epoch_loss = 0.0
        seen = 0
        for start in range(0, n_train, eff_bs):
            end = min(start + eff_bs, n_train)
            # Avoid BatchNorm1d error on a trailing singleton batch
            if end - start == 1 and start > 0:
                continue
            idx = perm[start:end]
            optimizer.zero_grad()
            logits = temp_clf(x_t[idx])
            loss = F.cross_entropy(logits, y_t[idx])
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * (end - start)
            seen += end - start

        avg_loss = epoch_loss / max(1, seen)
        if avg_loss < best_loss - min_delta:
            best_loss = avg_loss
            best_state = {k: v.detach().cpu().clone() for k, v in temp_clf.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    temp_clf.load_state_dict(best_state)
    temp_clf.eval()
    temp_clf.to("cpu")
    return temp_clf


class UHerding(BaseQuery):
    """Uncertainty Herding (ICLR 2025) query strategy."""

    def __init__(
        self,
        uncertainty_type: str = "margin",
        use_temp_scaling: bool = True,
        use_radius_adaptation: bool = True,
        default_sigma: float = 1.0,
        val_ratio: float = 0.2,
        ece_bins: int = 15,
        chunk_size: int = 2048,
        sigma_min: float = 1e-4,
        classifier_factory: Optional[Callable[[], Any]] = None,
        **params: Any,
    ) -> None:
        super().__init__(**params)
        u_type = str(uncertainty_type).lower()
        if u_type not in ("margin", "entropy", "confidence", "conf"):
            raise ValueError(
                f"Unsupported uncertainty_type '{uncertainty_type}'. "
                "Expected one of: 'margin', 'entropy', 'confidence'."
            )

        self.uncertainty_type = u_type
        self.use_temp_scaling = bool(use_temp_scaling)
        self.use_radius_adaptation = bool(use_radius_adaptation)
        self.default_sigma = float(default_sigma)
        self.val_ratio = float(val_ratio)
        self.ece_bins = int(ece_bins)
        self.chunk_size = int(chunk_size)
        self.sigma_min = float(sigma_min)
        self.classifier_factory = classifier_factory

        # L2-normalize once into an internal copy; shared self.features is untouched
        self._normed_features = l2_normalize_features(self.features)
        self.last_selected_indices: NDArray[np.int64] = np.empty(0, dtype=np.int64)
        self.meta_data: Dict[str, Any] = self.meta_dict()
        self.history: List[Dict[str, Any]] = []

    def meta_dict(self) -> Dict[str, Any]:
        return {
            "iteration": None,
            "tau_star": None,
            "sigma_star": None,
            "mean_uncertainty": None,
            "query_time_s": None,
        }

    def _estimate_temperature(
        self,
        train_indices: NDArray[np.int64],
        val_indices: NDArray[np.int64],
    ) -> float:
        """Train an isolated temporary classifier on train_indices and fit tau* on val_indices."""
        val_labels = torch.from_numpy(
            np.ascontiguousarray(self.labels[val_indices].reshape(-1), dtype=np.int64)
        )

        if self.classifier_factory is not None:
            with tempfile.TemporaryDirectory() as tmp_dir:
                temp_model = self.classifier_factory()
                if hasattr(temp_model, "trainer_cfg") and temp_model.trainer_cfg is not None:
                    if OmegaConf.is_config(temp_model.trainer_cfg):
                        cfg_copy = copy.deepcopy(temp_model.trainer_cfg)
                        cfg_copy.default_root_dir = tmp_dir
                        temp_model.trainer_cfg = cfg_copy
                    elif hasattr(temp_model.trainer_cfg, "default_root_dir"):
                        temp_model.trainer_cfg = copy.deepcopy(temp_model.trainer_cfg)
                        temp_model.trainer_cfg.default_root_dir = tmp_dir

                train_mask = np.zeros(len(self.features), dtype=bool)
                train_mask[train_indices] = True
                temp_model.fit(self.features, self.labels, train_mask)
                val_logits = _extract_logits(
                    temp_model,
                    self.features[val_indices],
                    batch_size=self.chunk_size,
                    load_best_ckpt=True,
                )
        else:
            temp_clf = _train_isolated_classifier_copy(
                self.model.classifier,
                self.features[train_indices],
                self.labels[train_indices],
                batch_size=self.chunk_size,
            )

            class _TempWrapper:
                def __init__(self, clf: torch.nn.Module) -> None:
                    self.classifier = clf

            val_logits = _extract_logits(
                _TempWrapper(temp_clf),
                self.features[val_indices],
                batch_size=self.chunk_size,
                load_best_ckpt=False,
            )

        return find_optimal_temperature(
            val_logits,
            val_labels,
            temp_grid=DEFAULT_TEMP_GRID,
            ece_bins=self.ece_bins,
        )

    def _compute_uncertainties(
        self,
        labeled_indices: NDArray[np.int64],
        unlabeled_indices: NDArray[np.int64],
    ) -> Tuple[torch.Tensor, float]:
        """Compute (U_unlabeled, tau_star) with MaxHerding fallback when needed."""
        n_l = len(labeled_indices)
        n_u = len(unlabeled_indices)

        if n_l == 0:
            return torch.ones(n_u, dtype=torch.float32), 1.0

        tau_star = 1.0
        if self.use_temp_scaling:
            if n_l < 5:
                return torch.ones(n_u, dtype=torch.float32), 1.0

            train_idx, val_idx = split_labeled_indices(
                labeled_indices, self.labels, self.val_ratio
            )
            if len(val_idx) == 0 or len(train_idx) < 2:
                return torch.ones(n_u, dtype=torch.float32), 1.0

            tau_star = self._estimate_temperature(train_idx, val_idx)

        logits_u = _extract_logits(
            self.model,
            self.features[unlabeled_indices],
            batch_size=self.chunk_size,
            load_best_ckpt=False,
        )
        uncertainties = compute_uncertainty(
            logits_u, tau=tau_star, uncertainty_type=self.uncertainty_type
        )
        return uncertainties, tau_star

    def query(self, num_samples: int) -> NDArray[np.bool_]:
        """Select ``num_samples`` unlabeled datapoints to label next."""
        start_time = time.perf_counter()
        self.meta_data = self.meta_dict()

        labeled_indices = np.flatnonzero(self.labeled_pool)
        unlabeled_indices = np.flatnonzero(~self.labeled_pool)
        num_unlabeled = len(unlabeled_indices)

        if num_samples > num_unlabeled:
            raise ValueError(
                f"num_samples ({num_samples}) is greater than unlabeled pool size ({num_unlabeled})"
            )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Calibrated uncertainty U(x) on U_t
        uncertainties, tau_star = self._compute_uncertainties(
            labeled_indices, unlabeled_indices
        )

        # 2. Adaptive RBF radius sigma* on L_t
        if self.use_radius_adaptation:
            sigma_star = compute_adaptive_sigma(
                self._normed_features[labeled_indices],
                default_sigma=self.default_sigma,
                sigma_min=self.sigma_min,
                chunk_size=self.chunk_size,
                device=device,
            )
        else:
            sigma_star = float(self.default_sigma)

        # 3. Exact chunked Lazy Greedy (CELF) selection
        selected_local = lazy_greedy_uherding(
            normed_u=self._normed_features[unlabeled_indices],
            normed_l=self._normed_features[labeled_indices],
            uncertainties=uncertainties,
            sigma=sigma_star,
            num_samples=num_samples,
            chunk_size=self.chunk_size,
            device=device,
        )
        selected_global = unlabeled_indices[selected_local]
        self.last_selected_indices = selected_global.astype(np.int64, copy=False)

        mask = np.zeros(len(self.features), dtype=bool)
        mask[selected_global] = True

        if int(mask.sum()) != num_samples or bool((mask & self.labeled_pool).any()):
            raise RuntimeError("uherding selection violated uniqueness / pool invariants")

        elapsed = time.perf_counter() - start_time
        mean_u = float(uncertainties.mean().item()) if len(uncertainties) > 0 else 0.0

        self.meta_data = {
            "iteration": int(self.iteration),
            "tau_star": float(tau_star),
            "sigma_star": float(sigma_star),
            "mean_uncertainty": mean_u,
            "query_time_s": float(elapsed),
        }
        self.history.append(dict(self.meta_data))

        logging.info(
            f"uherding [iter {self.iteration}] tau*={tau_star:.3f}, "
            + f"sigma*={sigma_star:.5f}, mean_U={mean_u:.4f}, "
            + f"B={num_samples}, query time={elapsed:.2f}s"
        )
        return mask
