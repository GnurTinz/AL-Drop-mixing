"""Regression and edge-case tests for DropQuery and CentroidInit.

Run from the repository root:
    python -m pytest tests/test_drop_query.py -v
"""

import sys
from pathlib import Path
from typing import List

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ALFM.src.init_strategies.centroid_init import CentroidInit  # noqa: E402
from ALFM.src.query_strategies.drop_query import DropQuery  # noqa: E402


class StubDropQueryModel:
    """Deterministic stub returning scripted logits/probs for DropQuery tests."""

    def __init__(
        self,
        base_preds: torch.Tensor,
        dropout_preds_list: List[torch.Tensor],
        embeddings: torch.Tensor,
        num_classes: int = 5,
    ) -> None:
        self.base_preds = base_preds
        self.dropout_preds_list = dropout_preds_list
        self.embeddings = embeddings
        self.num_classes = num_classes
        self._call_idx = 0

    def _to_probs(self, preds: torch.Tensor) -> torch.Tensor:
        probs = torch.full((len(preds), self.num_classes), 0.01, dtype=torch.float32)
        probs[torch.arange(len(preds)), preds] = 1.0 - 0.01 * (self.num_classes - 1)
        return probs

    def get_probs_and_embedding(self, features: np.ndarray):
        assert len(features) == len(self.base_preds)
        return self._to_probs(self.base_preds), self.embeddings

    def get_probs(self, features: np.ndarray, dropout: bool = False):
        assert dropout is True
        assert len(features) == len(self.base_preds)
        preds = self.dropout_preds_list[self._call_idx]
        self._call_idx += 1
        return self._to_probs(preds)


def _make_sampler(
    n_total: int,
    n_labeled: int,
    embeddings: torch.Tensor,
    base_preds: torch.Tensor,
    dropout_preds_list: List[torch.Tensor],
    num_iter: int = 3,
):
    rng = np.random.default_rng(0)
    features = rng.normal(size=(n_total, embeddings.shape[1])).astype(np.float32)
    labels = rng.integers(0, 5, size=(n_total, 1)).astype(np.int64)
    labeled = np.zeros(n_total, dtype=bool)
    labeled[:n_labeled] = True

    sampler = DropQuery(
        num_iter=num_iter, features=features, labels=labels, init_sampler=None
    )
    model = StubDropQueryModel(base_preds, dropout_preds_list, embeddings)
    sampler.update_state(18, labeled, model)
    return sampler, labeled


def test_bincount_when_max_mismatch_below_num_iter():
    """Regression for Pets/DINOv2-L14 seed 100 crash when no point flips 3/3 times."""
    np.random.seed(0)
    torch.manual_seed(0)
    n_total, n_labeled, B = 200, 50, 15
    n_unl = n_total - n_labeled
    embeddings = torch.randn(n_unl, 16)
    base = torch.zeros(n_unl, dtype=torch.long)

    # Max mismatch across the entire pool is 2 (< num_iter=3)
    d1 = base.clone()
    d2 = base.clone()
    d3 = base.clone()
    d1[:25] = 1
    d2[:10] = 2  # indices 0..9 flip 2 times, 10..24 flip 1 time, none flips 3 times

    sampler, labeled = _make_sampler(n_total, n_labeled, embeddings, base, [d1, d2, d3])
    mask = sampler.query(B)

    assert mask.dtype == bool
    assert mask.sum() == B
    assert not (mask & labeled).any()
    assert set(sampler.meta_data.keys()) == {"frac_0", "frac_1", "frac_2", "frac_3"}
    assert sampler.meta_data["frac_3"] == 0.0


@pytest.mark.parametrize("n_cands,B", [(15, 15), (17, 15), (12, 15), (0, 15), (0, 1)])
def test_edge_candidate_counts_and_duplicates(n_cands: int, B: int):
    """Ensure exact B unique samples when |Z_c| is 0, <B, ==B, or barely >B with duplicates."""
    np.random.seed(42)
    torch.manual_seed(42)
    n_total, n_labeled = 120, 20
    n_unl = n_total - n_labeled

    # Heavy duplication in embeddings to stress K-Means++ and empty-cluster / collision handling
    unique_vecs = torch.randn(5, 12)
    embeddings = unique_vecs[torch.arange(n_unl) % 5].clone()

    base = torch.zeros(n_unl, dtype=torch.long)
    d1, d2, d3 = base.clone(), base.clone(), base.clone()
    if n_cands > 0:
        d1[:n_cands] = 1
        d2[:n_cands] = 1  # mismatch == 2 for first n_cands points

    sampler, labeled = _make_sampler(n_total, n_labeled, embeddings, base, [d1, d2, d3])
    mask = sampler.query(B)

    assert mask.dtype == bool
    assert mask.sum() == B
    assert not (mask & labeled).any()
    if 0 < n_cands < B:
        # All finite-mismatch candidates must be included before random fill
        unl_idx = np.flatnonzero(~labeled)
        assert mask[unl_idx[:n_cands]].all()


def test_threshold_relaxation_includes_single_mismatch():
    """When (mismatch > 1) < 25*B, DropQuery relaxes threshold to 0 (mismatch >= 1)."""
    np.random.seed(1)
    torch.manual_seed(1)
    n_total, n_labeled, B = 150, 30, 10
    n_unl = n_total - n_labeled
    embeddings = torch.randn(n_unl, 8)
    base = torch.zeros(n_unl, dtype=torch.long)

    d1, d2, d3 = base.clone(), base.clone(), base.clone()
    # Only 3 points flip >=2 times (< 25*10), 15 points flip 1 time -> total 18 >= B
    d1[:18] = 1
    d2[:3] = 2

    sampler, labeled = _make_sampler(n_total, n_labeled, embeddings, base, [d1, d2, d3])
    mask = sampler.query(B)

    assert mask.sum() == B
    assert not (mask & labeled).any()
    # Every selected sample must come from the 18 relaxed candidates (no random fallback)
    unl_idx = np.flatnonzero(~labeled)
    selected_unl = np.flatnonzero(mask[unl_idx])
    assert set(selected_unl).issubset(set(range(18)))


def test_centroid_init_unique_with_duplicates():
    """CentroidInit must return exactly B unique samples even with duplicated features."""
    np.random.seed(7)
    torch.manual_seed(7)
    base = np.random.default_rng(7).normal(size=(8, 16)).astype(np.float32)
    features = np.repeat(base, 5, axis=0)  # 40 points, only 8 distinct vectors
    labels = np.zeros((len(features), 1), dtype=np.int64)

    init = CentroidInit(features=features, labels=labels)
    for B in (1, 8, 20, 40):
        mask = init.query(B)
        assert mask.dtype == bool
        assert mask.sum() == B
