"""Verification tests for the uherding (Uncertainty Herding, ICLR 2025) strategy.

Run from the repository root:
    python -m pytest tests/test_uherding.py -v
"""

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
import torch.nn.functional as F
import torchmetrics
from hydra import compose
from hydra import initialize_config_dir

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ALFM.src.classifiers.linear_classifier import LinearClassifier  # noqa: E402
from ALFM.src.init_strategies.random_init import RandomInit  # noqa: E402
from ALFM.src.query_strategies.registry import QueryType  # noqa: E402
from ALFM.src.query_strategies.uherding import DEFAULT_TEMP_GRID  # noqa: E402
from ALFM.src.query_strategies.uherding import UHerding  # noqa: E402
from ALFM.src.query_strategies.uherding import compute_adaptive_sigma  # noqa: E402
from ALFM.src.query_strategies.uherding import compute_ece  # noqa: E402
from ALFM.src.query_strategies.uherding import compute_uncertainty  # noqa: E402
from ALFM.src.query_strategies.uherding import find_optimal_temperature  # noqa: E402
from ALFM.src.query_strategies.uherding import l2_normalize_features  # noqa: E402
from ALFM.src.query_strategies.uherding import lazy_greedy_uherding  # noqa: E402


# --------------------------------------------------------------------------- #
# Helpers & direct dense reference mirroring .tmp_uherding_ref
# --------------------------------------------------------------------------- #
class FakeWrapper:
    """Minimal stand-in for ClassifierWrapper wrapping a real LinearClassifier."""

    def __init__(self, classifier: LinearClassifier) -> None:
        self.classifier = classifier
        self.trainer_cfg = SimpleNamespace(precision="32")


def make_classifier(D: int, C: int, seed: int = 0) -> LinearClassifier:
    torch.manual_seed(seed)
    metric = torchmetrics.Accuracy(task="multiclass", num_classes=C)
    clf = LinearClassifier(
        D, num_classes=C, dropout_p=0.75, lr=1e-2, weight_decay=1e-2, metrics=[metric]
    )
    with torch.no_grad():
        clf.feature_extractor.running_mean.normal_()
        clf.feature_extractor.running_var.uniform_(0.5, 2.0)
    return clf.eval()


def make_synthetic_data(N: int = 120, D: int = 16, C: int = 5, seed: int = 42):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(C, D)) * 2.5
    y = rng.integers(0, C, size=N).astype(np.int64)
    x = (centers[y] + rng.normal(size=(N, D))).astype(np.float32)
    return x, y.reshape(-1, 1)


def official_dense_uherding_reference(
    all_features: np.ndarray,
    l_indices: np.ndarray,
    u_indices: np.ndarray,
    u_uncertainties: torch.Tensor,
    budget: int,
    sigma: float,
) -> np.ndarray:
    """Direct dense implementation of .tmp_uherding_ref/deep-al/pycls/al/uherding.py."""
    normed = all_features / np.linalg.norm(all_features, axis=-1, keepdims=True)
    rel_idx = np.concatenate([l_indices, u_indices]).astype(np.int64)
    rel_feats = torch.from_numpy(normed[rel_idx].astype(np.float32))

    # Official RBFKernel: exp(-1.0 * (cdist / h) ** 2) with exact zero diagonal
    dist_all = torch.cdist(rel_feats, rel_feats, p=2.0)
    dist_all.fill_diagonal_(0.0)
    kernel_all = torch.exp(-1.0 * (dist_all / sigma) ** 2)

    n_l = len(l_indices)
    n_total = len(rel_idx)

    # Official orig_uncertainties: labeled entries = 0, unlabeled = U(x)
    unc = torch.zeros(1, n_total, dtype=torch.float32)
    unc[0, n_l:] = u_uncertainties.detach().float().cpu()

    if n_l > 0:
        dist_la = torch.cdist(rel_feats[:n_l], rel_feats, p=2.0)
        kernel_la = torch.exp(-1.0 * (dist_la / sigma) ** 2)
        max_emb = kernel_la.max(dim=0, keepdim=True).values
    else:
        max_emb = torch.zeros(1, n_total, dtype=torch.float32)

    inner_l = list(range(n_l))
    selected_rel = []
    for _ in range(budget):
        updated = torch.clamp(kernel_all - max_emb, min=0.0)
        gains = (unc * updated).mean(dim=-1)
        gains[inner_l] = -float("inf")
        sel = int(torch.argmax(gains).item())
        inner_l.append(sel)
        selected_rel.append(sel)
        max_emb = updated[sel].unsqueeze(0) + max_emb

    return rel_idx[selected_rel]


def naive_dense_greedy_u(
    normed_u: np.ndarray,
    normed_l: np.ndarray,
    uncertainties: torch.Tensor,
    sigma: float,
    budget: int,
) -> np.ndarray:
    """Naive dense greedy over U_t using exact 2 - 2 g(x)^T g(x') RBF kernel."""
    x_u = torch.from_numpy(normed_u.astype(np.float32))
    u_w = uncertainties.detach().float().cpu()
    n_u = len(x_u)
    inv_s2 = 1.0 / (sigma ** 2)

    if len(normed_l) > 0:
        x_l = torch.from_numpy(normed_l.astype(np.float32))
        sim_ul = x_u @ x_l.T
        k_ul = torch.exp(-torch.clamp(2.0 - 2.0 * sim_ul, min=0.0) * inv_s2)
        k_max = k_ul.max(dim=1).values
    else:
        k_max = torch.zeros(n_u, dtype=torch.float32)

    sim_uu = x_u @ x_u.T
    sq_uu = torch.clamp(2.0 - 2.0 * sim_uu, min=0.0)
    sq_uu.fill_diagonal_(0.0)
    k_uu = torch.exp(-sq_uu * inv_s2)

    selected = []
    chosen = np.zeros(n_u, dtype=bool)
    for _ in range(budget):
        delta = torch.clamp(k_uu - k_max.unsqueeze(0), min=0.0)  # (cand, n)
        gains = (delta * u_w.unsqueeze(0)).sum(dim=1, dtype=torch.float64) / float(n_u)
        gains[chosen] = -float("inf")
        best = int(torch.argmax(gains).item())
        selected.append(best)
        chosen[best] = True
        k_max = torch.maximum(k_max, k_uu[best])

    return np.asarray(selected, dtype=np.int64)


# --------------------------------------------------------------------------- #
# 1. Official parity with .tmp_uherding_ref
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("uncertainty_type", ["margin", "entropy", "confidence"])
@pytest.mark.parametrize("use_radius_adaptation", [True, False])
def test_official_parity(uncertainty_type: str, use_radius_adaptation: bool):
    x, y = make_synthetic_data(N=110, D=16, C=5, seed=7)
    clf = make_classifier(D=16, C=5, seed=3)
    wrapper = FakeWrapper(clf)

    labeled_pool = np.zeros(len(x), dtype=bool)
    labeled_pool[:15] = True
    l_idx = np.flatnonzero(labeled_pool)
    u_idx = np.flatnonzero(~labeled_pool)

    budget = 10
    sampler = UHerding(
        features=x,
        labels=y,
        init_sampler=RandomInit(features=x, labels=y),
        uncertainty_type=uncertainty_type,
        use_temp_scaling=False,  # fixed tau=1.0 for exact deterministic parity
        use_radius_adaptation=use_radius_adaptation,
        default_sigma=0.8,
        chunk_size=23,
    )
    sampler.update_state(iteration=1, labeled_pool=labeled_pool, model=wrapper)
    mask = sampler.query(budget)

    with torch.no_grad():
        logits_u = clf.eval()(torch.from_numpy(x[u_idx]))
    u_ref = compute_uncertainty(logits_u, tau=1.0, uncertainty_type=uncertainty_type)

    if use_radius_adaptation:
        normed_l = torch.from_numpy(l2_normalize_features(x[l_idx]))
        dists = torch.cdist(normed_l, normed_l, p=2.0)
        tril = torch.tril(dists, diagonal=-1)
        sigma_ref = float(tril[tril > 1e-6].min().item())
    else:
        sigma_ref = 0.8

    assert np.isclose(sampler.meta_data["sigma_star"], sigma_ref, rtol=1e-5, atol=1e-6)

    expected_seq = official_dense_uherding_reference(
        all_features=x,
        l_indices=l_idx,
        u_indices=u_idx,
        u_uncertainties=u_ref,
        budget=budget,
        sigma=sigma_ref,
    )
    assert np.array_equal(sampler.last_selected_indices, expected_seq)
    assert int(mask.sum()) == budget
    assert set(np.flatnonzero(mask)) == set(expected_seq)


# --------------------------------------------------------------------------- #
# 2. Lazy Greedy equivalence (chunk_size=17 vs naive dense greedy)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n_l", [0, 12, 35])
@pytest.mark.parametrize("sigma", [0.3, 1.0, 2.5])
def test_lazy_greedy_equivalence(n_l: int, sigma: float):
    rng = np.random.default_rng(123 + n_l)
    n_u, D, budget = 130, 24, 15
    x_u = l2_normalize_features(rng.normal(size=(n_u, D)).astype(np.float32))
    x_l = (
        l2_normalize_features(rng.normal(size=(n_l, D)).astype(np.float32))
        if n_l > 0
        else np.empty((0, D), dtype=np.float32)
    )
    unc = torch.from_numpy(rng.uniform(0.05, 1.0, size=n_u).astype(np.float32))

    seq_lazy = lazy_greedy_uherding(
        normed_u=x_u,
        normed_l=x_l,
        uncertainties=unc,
        sigma=sigma,
        num_samples=budget,
        chunk_size=17,
    )
    seq_dense = naive_dense_greedy_u(
        normed_u=x_u,
        normed_l=x_l,
        uncertainties=unc,
        sigma=sigma,
        budget=budget,
    )
    assert np.array_equal(seq_lazy, seq_dense)


# --------------------------------------------------------------------------- #
# 3. Math invariants
# --------------------------------------------------------------------------- #
def test_uncertainty_invariants_and_ece_temp_scaling():
    uniform_logits = torch.zeros(4, 5)
    confident_logits = torch.tensor(
        [
            [10.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 8.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 9.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 12.0, 0.0],
        ]
    )

    for u_type in ("margin", "entropy", "confidence"):
        u_unif = compute_uncertainty(uniform_logits, tau=1.0, uncertainty_type=u_type)
        u_conf = compute_uncertainty(confident_logits, tau=1.0, uncertainty_type=u_type)
        assert (u_unif > u_conf).all(), f"{u_type}: uniform should exceed confident"

    u_margin_unif = compute_uncertainty(uniform_logits, tau=1.0, uncertainty_type="margin")
    u_margin_conf = compute_uncertainty(confident_logits, tau=1.0, uncertainty_type="margin")
    assert torch.allclose(u_margin_unif, torch.ones_like(u_margin_unif))
    assert (u_margin_conf >= 0.0).all() and (u_margin_conf <= 1.0).all()

    # Overconfident logits (50% accuracy, ~99.9% confidence) -> tau* > 1 lowers ECE
    val_logits = torch.tensor(
        [
            [10.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 10.0],
            [0.0, 0.0, 10.0],
        ]
    )
    val_labels = torch.tensor([0, 1, 1, 2, 2, 0])
    ece_unscaled = compute_ece(val_logits, val_labels, n_bins=15)
    tau_star = find_optimal_temperature(
        val_logits, val_labels, temp_grid=DEFAULT_TEMP_GRID, ece_bins=15
    )
    ece_scaled = compute_ece(val_logits / tau_star, val_labels, n_bins=15)
    assert tau_star > 1.0
    assert ece_scaled <= ece_unscaled


def test_uniform_uncertainty_matches_maxherding_and_small_pool_fallback():
    x, y = make_synthetic_data(N=80, D=12, C=4, seed=19)
    clf = make_classifier(D=12, C=4, seed=1)
    wrapper = FakeWrapper(clf)

    # |L_t| = 3 < 5 triggers fallback U(x) = 1 (MaxHerding)
    labeled_pool = np.zeros(len(x), dtype=bool)
    labeled_pool[:3] = True
    l_idx = np.flatnonzero(labeled_pool)
    u_idx = np.flatnonzero(~labeled_pool)

    budget = 8
    sampler = UHerding(
        features=x,
        labels=y,
        init_sampler=RandomInit(features=x, labels=y),
        use_temp_scaling=True,
        use_radius_adaptation=False,
        default_sigma=1.0,
        chunk_size=19,
    )
    sampler.update_state(iteration=1, labeled_pool=labeled_pool, model=wrapper)
    sampler.query(budget)

    assert np.isclose(sampler.meta_data["mean_uncertainty"], 1.0)
    assert np.isclose(sampler.meta_data["tau_star"], 1.0)

    expected_maxherding = official_dense_uherding_reference(
        all_features=x,
        l_indices=l_idx,
        u_indices=u_idx,
        u_uncertainties=torch.ones(len(u_idx), dtype=torch.float32),
        budget=budget,
        sigma=1.0,
    )
    assert np.array_equal(sampler.last_selected_indices, expected_maxherding)


def test_tiny_sigma_selects_top_b_by_uncertainty():
    x, y = make_synthetic_data(N=90, D=16, C=5, seed=31)
    clf = make_classifier(D=16, C=5, seed=9)
    wrapper = FakeWrapper(clf)

    labeled_pool = np.zeros(len(x), dtype=bool)
    labeled_pool[:10] = True
    u_idx = np.flatnonzero(~labeled_pool)

    budget = 10
    sampler = UHerding(
        features=x,
        labels=y,
        init_sampler=RandomInit(features=x, labels=y),
        uncertainty_type="margin",
        use_temp_scaling=False,
        use_radius_adaptation=False,
        default_sigma=1e-4,
        chunk_size=17,
    )
    sampler.update_state(iteration=1, labeled_pool=labeled_pool, model=wrapper)
    mask = sampler.query(budget)

    with torch.no_grad():
        logits_u = clf.eval()(torch.from_numpy(x[u_idx]))
    u_scores = compute_uncertainty(logits_u, tau=1.0, uncertainty_type="margin").numpy()
    expected_top_local = np.argsort(-u_scores, kind="stable")[:budget]
    expected_top_global = u_idx[expected_top_local]

    assert np.array_equal(sampler.last_selected_indices, expected_top_global)
    assert set(np.flatnonzero(mask)) == set(expected_top_global)


# --------------------------------------------------------------------------- #
# 4. Safety, non-mutation, duplicates, edge cases, registry & Hydra config
# --------------------------------------------------------------------------- #
def test_main_classifier_weights_and_shared_arrays_unchanged():
    np.random.seed(0)
    torch.manual_seed(0)
    x, y = make_synthetic_data(N=100, D=16, C=4, seed=5)
    x_orig = x.copy()
    y_orig = y.copy()

    clf = make_classifier(D=16, C=4, seed=2)
    # Leave clf in train() mode on purpose to verify mode restoration & eval during query
    clf.train()
    state_before = {k: v.detach().cpu().clone() for k, v in clf.state_dict().items()}
    modes_before = {name: mod.training for name, mod in clf.named_modules()}

    wrapper = FakeWrapper(clf)
    labeled_pool = np.zeros(len(x), dtype=bool)
    labeled_pool[:20] = True
    labeled_before = labeled_pool.copy()

    sampler = UHerding(
        features=x,
        labels=y,
        init_sampler=RandomInit(features=x, labels=y),
        use_temp_scaling=True,
        use_radius_adaptation=True,
        val_ratio=0.2,
        ece_bins=15,
        chunk_size=17,
    )
    sampler.update_state(iteration=2, labeled_pool=labeled_pool, model=wrapper)
    mask = sampler.query(10)

    # Main classifier weights & buffers bit-for-bit identical
    for k, v_after in clf.state_dict().items():
        assert torch.equal(state_before[k], v_after.detach().cpu()), f"Mutated {k}"

    # Module training modes restored
    for name, mod in clf.named_modules():
        assert mod.training == modes_before[name], f"Mode changed for {name}"

    # Shared arrays untouched
    assert np.array_equal(x, x_orig)
    assert np.array_equal(y, y_orig)
    assert np.array_equal(labeled_pool, labeled_before)

    # Valid output invariants & diagnostics
    assert mask.dtype == bool and int(mask.sum()) == 10
    assert not bool((mask & labeled_pool).any())
    for key in ("tau_star", "sigma_star", "mean_uncertainty", "query_time_s"):
        assert np.isfinite(sampler.meta_data[key]), f"Non-finite {key}"
    assert sampler.meta_data["tau_star"] >= 1.0
    assert sampler.meta_data["sigma_star"] >= 1e-4


def test_duplicate_embeddings_in_labeled_pool_no_nan_or_inf():
    x, y = make_synthetic_data(N=60, D=12, C=3, seed=11)
    # Case A: some exact duplicates in L_t alongside distinct points
    x[1] = x[0].copy()
    x[2] = x[0].copy()

    labeled_pool = np.zeros(len(x), dtype=bool)
    labeled_pool[:10] = True
    clf = make_classifier(D=12, C=3, seed=4)
    wrapper = FakeWrapper(clf)

    sampler = UHerding(
        features=x,
        labels=y,
        init_sampler=RandomInit(features=x, labels=y),
        use_temp_scaling=True,
        use_radius_adaptation=True,
        chunk_size=11,
    )
    sampler.update_state(iteration=1, labeled_pool=labeled_pool, model=wrapper)
    mask = sampler.query(8)
    assert int(mask.sum()) == 8
    assert not bool((mask & labeled_pool).any())
    assert np.isfinite(sampler.meta_data["sigma_star"])
    assert sampler.meta_data["sigma_star"] >= 1e-4

    # Case B: ALL embeddings in L_t are exact duplicates -> falls back to default_sigma
    dup_l = np.tile(l2_normalize_features(x[:1]), (6, 1))
    sigma_all_dup = compute_adaptive_sigma(
        dup_l, default_sigma=1.25, sigma_min=1e-4, chunk_size=4
    )
    assert np.isclose(sigma_all_dup, 1.25)

    # Case C: |L_t| < 2 -> falls back to default_sigma
    sigma_single = compute_adaptive_sigma(dup_l[:1], default_sigma=1.25, sigma_min=1e-4)
    assert np.isclose(sigma_single, 1.25)


def test_budget_validation_and_registry_and_hydra_config():
    assert QueryType["uherding"].value is UHerding

    x, y = make_synthetic_data(N=30, D=8, C=3, seed=0)
    labeled_pool = np.zeros(len(x), dtype=bool)
    labeled_pool[:25] = True
    sampler = UHerding(features=x, labels=y, init_sampler=RandomInit(features=x, labels=y))
    sampler.update_state(iteration=1, labeled_pool=labeled_pool, model=FakeWrapper(make_classifier(8, 3)))
    with pytest.raises(ValueError, match="greater than unlabeled pool size"):
        sampler.query(6)

    conf_dir = str((REPO_ROOT / "ALFM" / "conf").resolve())
    with initialize_config_dir(version_base="1.1", config_dir=conf_dir):
        cfg = compose(
            config_name="al_train.yaml",
            overrides=["query_strategy=uherding", "dataset=cifar100", "model=dino_vit_g14"],
        )
        assert cfg.query_strategy.name == "uherding"
        assert cfg.init_strategy.name == "random_init"
        assert cfg.query_strategy.params.uncertainty_type == "margin"
        assert cfg.query_strategy.params.use_temp_scaling is True
        assert cfg.query_strategy.params.use_radius_adaptation is True
        assert cfg.query_strategy.params.default_sigma == 1.0
        assert cfg.query_strategy.params.val_ratio == 0.2
        assert cfg.query_strategy.params.ece_bins == 15
        assert cfg.query_strategy.params.chunk_size == 2048
        assert cfg.query_strategy.params.sigma_min == 1e-4

        # Verify init_strategy remains overridable via Hydra CLI
        cfg_override = compose(
            config_name="al_train.yaml",
            overrides=["query_strategy=uherding", "init_strategy=typiclust_init"],
        )
        assert cfg_override.init_strategy.name == "typiclust_init"


def test_al_train_end_to_end_with_uherding():
    """Smoke-test al_train() with uherding, ClassifierWrapper factory, and query CSV logging."""
    from ALFM.src.run.al_train import al_train

    x_train, y_train = make_synthetic_data(N=40, D=12, C=4, seed=21)
    x_test, y_test = make_synthetic_data(N=20, D=12, C=4, seed=22)

    conf_dir = str((REPO_ROOT / "ALFM" / "conf").resolve())
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        vec_file = tmp_path / "toy.hdf"
        with h5py.File(vec_file, "w") as fh:
            fh.create_dataset("train/features", data=x_train)
            fh.create_dataset("train/labels", data=y_train)
            fh.create_dataset("test/features", data=x_test)
            fh.create_dataset("test/labels", data=y_test)

        log_dir = tmp_path / "logs"
        ckpt_dir = tmp_path / "ckpts"

        with initialize_config_dir(version_base="1.1", config_dir=conf_dir):
            cfg = compose(
                config_name="al_train.yaml",
                overrides=[
                    "query_strategy=uherding",
                    "dataset=cifar10",
                    "model=dino_vit_S14",
                    "dataset.num_classes=4",
                    "model.num_features=12",
                    "iterations.n=2",
                    "budget.init=2",
                    "budget.step=1",
                    "dataloader.num_workers=0",
                    "dataloader.pin_memory=false",
                    "trainer.max_epochs=3",
                    "trainer.precision=32",
                    f"trainer.default_root_dir={ckpt_dir.as_posix()}",
                    "query_strategy.params.chunk_size=11",
                    "force_exp=true",
                ],
            )
        # Drop RichProgressBar in tests to avoid terminal overhead
        cfg.trainer.callbacks = [cb for cb in cfg.trainer.callbacks if "ProgressBar" not in cb._target_]
        al_train(str(vec_file), str(log_dir), cfg)

        query_csvs = list((log_dir / "results").rglob("*_query.csv"))
        assert len(query_csvs) == 1
        header = query_csvs[0].read_text().splitlines()[0]
        for col in ("tau_star", "sigma_star", "mean_uncertainty", "query_time_s"):
            assert col in header

