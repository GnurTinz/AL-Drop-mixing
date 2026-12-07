"""Visualize and compare Active Learning experiment results across strategies and seeds.

Reads experiment configs from ``{LOG_DIR}/configs/{dataset}/{model}/*.yaml`` and
results from ``{LOG_DIR}/results/{dataset}/{model}/*.csv``, aggregates metrics
across seeds (mean +/- std), prints a summary table, and saves plots to
``{LOG_DIR}/plots/{dataset}/{model}/``.

Automatically separates multiple ``drop_mixing`` configuration variants by
``(rho, m, last_k_blocks)`` so different ablations are never merged together.

Usage:
    python -m ALFM.plot_results --dataset food101 --model dino_vit_S14
    python -m ALFM.plot_results --dataset food101 --model dino_vit_S14 \
        --strategies alfamix drop_query drop_mixing --seeds 1 10 100 \
        --iterations 20 --budget-init 1 --budget-step 1 \
        --rho 0.3 --drop-mixing-m 5 --last-k 1 --tag food101_dinoS14
"""

import argparse
from pathlib import Path
from typing import Any
from typing import Dict
from typing import List
from typing import Optional

import matplotlib
import numpy as np
import pandas as pd
import yaml
from dotenv import dotenv_values
from numpy.typing import NDArray


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DISPLAY_NAMES: Dict[str, str] = {
    "alfamix": "ALFA-Mix",
    "drop_query": "DropQuery",
    "drop_mixing": "Drop-Mixing",
    "random": "Random",
    "uncertainty": "Uncertainty",
    "entropy": "Entropy",
    "margins": "Margins",
    "coreset": "Coreset",
    "bald": "BALD",
    "powerbald": "PowerBALD",
    "badge": "BADGE",
    "probcover": "ProbCover",
    "typiclust": "TypiClust",
    "uherding": "UHerding",
}

STRATEGY_COLORS: Dict[str, str] = {
    "alfamix": "#1f77b4",
    "drop_query": "#ff7f0e",
    "drop_mixing": "#d62728",
    "random": "#7f7f7f",
    "probcover": "#17becf",
    "typiclust": "#8c564b",
    "badge": "#9467bd",
    "margins": "#bcbd22",
    "entropy": "#e377c2",
    "coreset": "#2ca02c",
    "uherding": "#393b79",
}

DROP_MIXING_PALETTE: List[str] = [
    "#d62728",  # crimson red
    "#2ca02c",  # forest green
    "#9467bd",  # purple
    "#e377c2",  # magenta
    "#8c564b",  # brown
    "#17becf",  # teal
]

VARIANT_MARKERS: List[str] = ["o", ">", "*", "s", "^", "v", "<", "D"]

PRETTY_DATASETS: Dict[str, str] = {
    "food101": "Food-101",
    "cifar100": "CIFAR-100",
    "cifar10": "CIFAR-10",
    "imagenet100": "ImageNet-100",
    "pets": "Oxford-Pets",
    "cars": "Stanford Cars",
    "aircraft": "FGVC-Aircraft",
    "domainnetreal": "DomainNet-Real",
    "dtd": "DTD",
    "ham10000": "HAM10000",
    "places365": "Places365",
}

PRETTY_MODELS: Dict[str, str] = {
    "dino_vit_S14": "DINOv2 ViT-S/14",
    "dino_vit_B14": "DINOv2 ViT-B/14",
    "dino_vit_L14": "DINOv2 ViT-L/14",
    "dino_vit_g14": "DINOv2 ViT-g/14",
    "openclip_vit_B16": "OpenCLIP ViT-B/16",
    "openclip_vit_L14": "OpenCLIP ViT-L/14",
    "openclip_vit_H14": "OpenCLIP ViT-H/14",
}

METRICS = [
    ("TEST_MulticlassAccuracy", "Test Accuracy"),
    ("TEST_MulticlassF1Score", "Test F1-Score"),
    ("TEST_MulticlassAUROC", "Test AUROC"),
]


def resolve_log_dir(cli_log_dir: Optional[str]) -> Path:
    if cli_log_dir:
        return Path(cli_log_dir).expanduser().resolve()

    repo_root = Path(__file__).resolve().parents[1]
    for env_path in (Path.cwd() / ".env", repo_root / ".env", repo_root / "ALFM" / ".env"):
        if env_path.is_file():
            val = dotenv_values(env_path).get("LOG_DIR")
            if val:
                return Path(val).expanduser().resolve()

    return (repo_root / "ALFM" / "logs").resolve()


def _parse_int_or_none_filter(raw: Optional[List[str]]) -> Optional[List[Optional[int]]]:
    if not raw:
        return None
    out: List[Optional[int]] = []
    for item in raw:
        if item.lower() in ("null", "none", "full"):
            out.append(None)
        else:
            out.append(int(item))
    return out


def _format_variant_label(strategy: str, params: Dict[str, Any]) -> str:
    if strategy != "drop_mixing":
        return DISPLAY_NAMES.get(strategy, strategy)

    rho = float(params.get("encoder_drop_rate", 0.3))
    m = int(params.get("drop_mixing_m", 5))
    last_k = params.get("last_k_blocks", 1)

    # Clean short label for the default configuration (rho=0.3, m=5, last1)
    extras: List[str] = []
    if not np.isclose(rho, 0.3):
        extras.append(f"rho={rho:g}")
    if m != 5:
        extras.append(f"m={m}")
    if last_k is None:
        extras.append("full")
    elif int(last_k) != 1:
        extras.append(f"last{int(last_k)}")

    return f"Drop-Mixing ({', '.join(extras)})" if extras else "Drop-Mixing"


def load_experiments(
    log_dir: Path,
    dataset: str,
    model: str,
    strategies: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    max_iterations: Optional[int] = None,
    budget_init: Optional[int] = None,
    budget_step: Optional[int] = None,
    rhos: Optional[List[float]] = None,
    drop_mixing_ms: Optional[List[int]] = None,
    last_ks: Optional[List[Optional[int]]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg_dir = log_dir / "configs" / dataset / model
    res_dir = log_dir / "results" / dataset / model

    if not res_dir.is_dir():
        raise FileNotFoundError(f"Results directory not found: {res_dir}")

    rows: List[pd.DataFrame] = []
    diag_rows: List[pd.DataFrame] = []

    for yaml_path in sorted(cfg_dir.glob("*.yaml")):
        with open(yaml_path, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)

        strategy = cfg["query_strategy"]["name"]
        params = cfg["query_strategy"].get("params") or {}
        seed = int(cfg["seed"])
        n_iter = int(cfg["iterations"]["n"])
        b_init = int(cfg["budget"]["init"])
        b_step = int(cfg["budget"]["step"])

        if strategies and strategy not in strategies:
            continue
        if seeds and seed not in seeds:
            continue
        if max_iterations is not None and n_iter != max_iterations:
            continue
        if budget_init is not None and b_init != budget_init:
            continue
        if budget_step is not None and b_step != budget_step:
            continue

        if strategy == "drop_mixing":
            rho = float(params.get("encoder_drop_rate", 0.3))
            m_val = int(params.get("drop_mixing_m", 5))
            lk_raw = params.get("last_k_blocks", 1)
            lk_val = None if lk_raw is None else int(lk_raw)

            if rhos and not any(np.isclose(rho, r) for r in rhos):
                continue
            if drop_mixing_ms and m_val not in drop_mixing_ms:
                continue
            if last_ks and lk_val not in last_ks:
                continue

        csv_path = res_dir / f"{yaml_path.stem}.csv"
        if not csv_path.is_file():
            continue

        variant = _format_variant_label(strategy, params)
        df = pd.read_csv(csv_path)
        df["strategy"] = strategy
        df["variant"] = variant
        df["seed"] = seed
        df["run_id"] = yaml_path.stem
        rows.append(df)

        query_csv = res_dir / f"{yaml_path.stem}_query.csv"
        if query_csv.is_file():
            qdf = pd.read_csv(query_csv)
            qdf["strategy"] = strategy
            qdf["variant"] = variant
            qdf["seed"] = seed
            diag_rows.append(qdf)

    if not rows:
        raise RuntimeError(
            f"No matching experiment CSVs found under {res_dir} "
            f"(strategies={strategies}, seeds={seeds}, iterations={max_iterations}, "
            f"rhos={rhos}, m={drop_mixing_ms}, last_k={last_ks})"
        )

    results_df = pd.concat(rows, ignore_index=True)
    diag_df = pd.concat(diag_rows, ignore_index=True) if diag_rows else pd.DataFrame()
    return results_df, diag_df


def _order_and_color_variants(
    df: pd.DataFrame, strategy_order: Optional[List[str]] = None
) -> tuple[List[str], Dict[str, str]]:
    strat_rank = {s: i for i, s in enumerate(strategy_order or [])}
    pairs = (
        df[["strategy", "variant"]]
        .drop_duplicates()
        .assign(_rank=lambda d: d["strategy"].map(lambda s: strat_rank.get(s, 999)))
        .sort_values(["_rank", "strategy", "variant"])
    )

    ordered: List[str] = []
    colors: Dict[str, str] = {}
    da_idx = 0

    for _, row in pairs.iterrows():
        strat, var = row["strategy"], row["variant"]
        ordered.append(var)
        if strat == "drop_mixing":
            colors[var] = DROP_MIXING_PALETTE[da_idx % len(DROP_MIXING_PALETTE)]
            da_idx += 1
        elif strat in STRATEGY_COLORS:
            colors[var] = STRATEGY_COLORS[strat]

    return ordered, colors


def _pick_reference_variant(
    df: pd.DataFrame, ordered: List[str], ref_baseline: Optional[str] = None
) -> str:
    """Choose the baseline variant used for relative delta plots."""
    strat_by_var = {v: str(df[df["variant"] == v]["strategy"].iloc[0]) for v in ordered}
    if ref_baseline:
        key = ref_baseline.strip().lower()
        for v in ordered:
            if strat_by_var[v].lower() == key or v.lower() == key:
                return v
    for preferred in ("alfamix", "drop_query", "random"):
        for v in ordered:
            if strat_by_var[v] == preferred:
                return v
    return ordered[0]


def _phase_ranges(iters: NDArray[Any]) -> List[tuple[str, NDArray[Any]]]:
    """Split sorted iteration numbers into Early / Mid / Late phases."""
    n = len(iters)
    if n <= 3:
        return [("All", iters)]
    # Exclude shared iter 1 from Early when n >= 4
    al_iters = iters[1:]
    m = len(al_iters)
    if m <= 4:
        return [(f"Early ({int(al_iters[0])}-{int(al_iters[-1])})", al_iters)]
    early_end = max(1, min(4, m // 4 + 1))  # iters 2..5 for n=20
    mid_end = max(early_end + 1, (m * 3) // 5)  # iters 6..12 for n=20
    early = al_iters[:early_end]
    mid = al_iters[early_end:mid_end]
    late = al_iters[mid_end:]
    phases: List[tuple[str, NDArray[Any]]] = [
        (f"Early\n({int(early[0])}-{int(early[-1])})", early),
    ]
    if len(mid) > 0:
        phases.append((f"Mid\n({int(mid[0])}-{int(mid[-1])})", mid))
    if len(late) > 0:
        phases.append((f"Late\n({int(late[0])}-{int(late[-1])})", late))
    return phases


def _style_axes(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.7)


def plot_comparison(
    df: pd.DataFrame,
    dataset: str,
    model: str,
    out_path: Path,
    strategy_order: Optional[List[str]] = None,
    ref_baseline: Optional[str] = None,
) -> Dict[str, str]:
    """Publication-grade 2x2 Test Accuracy dashboard with zoomed views and delta gains."""
    ordered, colors = _order_and_color_variants(df, strategy_order)
    ref_var = _pick_reference_variant(df, ordered, ref_baseline)
    markers = {v: VARIANT_MARKERS[i % len(VARIANT_MARKERS)] for i, v in enumerate(ordered)}

    # Pre-aggregate Test Accuracy per variant (in %)
    agg_by_var: Dict[str, pd.DataFrame] = {}
    strat_by_var: Dict[str, str] = {}
    for variant in ordered:
        sub = df[df["variant"] == variant]
        strat_by_var[variant] = str(sub["strategy"].iloc[0])
        agg = (
            sub.groupby(["iteration", "num_samples"])["TEST_MulticlassAccuracy"]
            .agg(["mean", "std", "count"])
            .reset_index()
            .sort_values("iteration")
        )
        agg["mean_pct"] = agg["mean"] * 100.0
        agg["std_pct"] = agg["std"].fillna(0.0) * 100.0
        agg_by_var[variant] = agg

    iters_all = np.sort(df["iteration"].unique())
    has_shared_init = len(iters_all) >= 3
    start_iter = int(iters_all[1]) if has_shared_init else int(iters_all[0])
    zoom_start = int(iters_all[len(iters_all) // 2]) if len(iters_all) >= 6 else start_iter

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6))
    ax_full, ax_zoom, ax_delta, ax_bar = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Shared Iter-1 note
    init_acc = float(agg_by_var[ordered[0]]["mean_pct"].iloc[0])

    # --- Panel (A): Active Learning Curve (Iter 2 -> End) ---
    legend_handles = []
    legend_labels = []
    for variant in ordered:
        agg = agg_by_var[variant]
        sub_agg = agg[agg["iteration"] >= start_iter]
        x = sub_agg["num_samples"].to_numpy()
        y = sub_agg["mean_pct"].to_numpy()
        s = sub_agg["std_pct"].to_numpy()
        n_seeds = int(agg["count"].max())
        is_ours = strat_by_var[variant] == "drop_mixing"
        color = colors.get(variant)
        mk = markers[variant]

        (line,) = ax_full.plot(
            x,
            y,
            marker=mk,
            markersize=5.0 if is_ours else 4.5,
            markeredgecolor="white",
            markeredgewidth=0.6,
            linewidth=2.4 if is_ours else 1.9,
            linestyle="-" if is_ours else "--",
            color=color,
            zorder=4 if is_ours else 3,
        )
        if n_seeds > 1:
            ax_full.fill_between(x, y - s, y + s, alpha=0.11, color=color, zorder=1)
        legend_handles.append(line)
        legend_labels.append(f"{variant} (n={n_seeds})")

    ax_full.set_title(
        f"(A) Test Accuracy — Active Rounds (Iter {start_iter}–{int(iters_all[-1])})",
        fontsize=11.5,
        fontweight="bold",
        pad=8,
    )
    ax_full.set_xlabel("Labeled Samples", fontsize=10.5)
    ax_full.set_ylabel("Test Accuracy (%)", fontsize=10.5)
    if has_shared_init:
        ax_full.text(
            0.98,
            0.05,
            f"Shared Iter 1 (random_init): {init_acc:.2f}%",
            transform=ax_full.transAxes,
            ha="right",
            va="bottom",
            fontsize=9.0,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f7f7f7", edgecolor="#cccccc"),
        )
    _style_axes(ax_full)

    # --- Panel (B): High-Budget / Late-Stage Zoom ---
    for variant in ordered:
        agg = agg_by_var[variant]
        sub_agg = agg[agg["iteration"] >= zoom_start]
        x = sub_agg["num_samples"].to_numpy()
        y = sub_agg["mean_pct"].to_numpy()
        s = sub_agg["std_pct"].to_numpy()
        n_seeds = int(agg["count"].max())
        is_ours = strat_by_var[variant] == "drop_mixing"
        color = colors.get(variant)
        mk = markers[variant]

        ax_zoom.plot(
            x,
            y,
            marker=mk,
            markersize=5.5 if is_ours else 5.0,
            markeredgecolor="white",
            markeredgewidth=0.6,
            linewidth=2.4 if is_ours else 1.9,
            linestyle="-" if is_ours else "--",
            color=color,
            zorder=4 if is_ours else 3,
        )
        if n_seeds > 1:
            ax_zoom.fill_between(x, y - s, y + s, alpha=0.11, color=color, zorder=1)

    ax_zoom.set_title(
        f"(B) Late-Stage Zoom (Iter {zoom_start}–{int(iters_all[-1])})",
        fontsize=11.5,
        fontweight="bold",
        pad=8,
    )
    ax_zoom.set_xlabel("Labeled Samples", fontsize=10.5)
    ax_zoom.set_ylabel("Test Accuracy (%)", fontsize=10.5)
    _style_axes(ax_zoom)

    # --- Panel (C): Relative Gain (Delta pp vs Reference Baseline) ---
    ref_agg = agg_by_var[ref_var].set_index("iteration")["mean_pct"]
    ax_delta.axhline(0.0, color="#333333", linestyle=":", linewidth=1.3, zorder=2)

    for variant in ordered:
        agg = agg_by_var[variant]
        sub_agg = agg[agg["iteration"] >= start_iter].copy()
        common = sub_agg["iteration"].isin(ref_agg.index)
        sub_agg = sub_agg[common]
        x = sub_agg["num_samples"].to_numpy()
        delta = sub_agg["mean_pct"].to_numpy() - ref_agg.loc[sub_agg["iteration"]].to_numpy()
        is_ours = strat_by_var[variant] == "drop_mixing"
        color = colors.get(variant)
        mk = markers[variant]

        ax_delta.plot(
            x,
            delta,
            marker=mk,
            markersize=5.0 if is_ours else 4.5,
            markeredgecolor="white",
            markeredgewidth=0.6,
            linewidth=2.4 if is_ours else 1.9,
            linestyle="-" if is_ours else "--",
            color=color,
            zorder=4 if is_ours else 3,
        )

    ax_delta.set_title(
        f"(C) Relative Gain vs. {ref_var} (percentage points)",
        fontsize=11.5,
        fontweight="bold",
        pad=8,
    )
    ax_delta.set_xlabel("Labeled Samples", fontsize=10.5)
    ax_delta.set_ylabel("Δ Test Accuracy (pp)", fontsize=10.5)
    _style_axes(ax_delta)

    # --- Panel (D): Grouped Bar Chart of Phase Gains vs Reference Baseline ---
    phases = _phase_ranges(iters_all)
    phases.append((f"Final\n(Iter {int(iters_all[-1])})", np.array([iters_all[-1]])))
    phases.append(("Overall\nALC", iters_all))

    non_ref = [v for v in ordered if v != ref_var]
    plot_vars = non_ref if non_ref else ordered
    n_groups = len(phases)
    n_bars = len(plot_vars)
    group_x = np.arange(n_groups, dtype=float)
    total_width = 0.82
    bar_w = total_width / max(1, n_bars)

    ax_bar.axhline(0.0, color="#333333", linewidth=1.1, zorder=2)
    all_vals: List[float] = [0.0]

    for b_idx, variant in enumerate(plot_vars):
        agg_idx = agg_by_var[variant].set_index("iteration")["mean_pct"]
        vals = []
        for _, p_iters in phases:
            valid_p = [i for i in p_iters if i in agg_idx.index and i in ref_agg.index]
            diff_val = float(agg_idx.loc[valid_p].mean() - ref_agg.loc[valid_p].mean())
            vals.append(diff_val)
        all_vals.extend(vals)

        offsets = group_x - total_width / 2.0 + (b_idx + 0.5) * bar_w
        color = colors.get(variant)
        bars = ax_bar.bar(
            offsets,
            vals,
            width=bar_w * 0.82,
            color=color,
            alpha=0.88,
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        for rect, val in zip(bars, vals):
            va = "bottom" if val >= 0 else "top"
            pad = 0.08 if val >= 0 else -0.08
            ax_bar.text(
                rect.get_x() + rect.get_width() / 2.0,
                val + pad,
                f"{val:+.2f}",
                ha="center",
                va=va,
                fontsize=7.2 if n_bars >= 3 else 8.4,
                fontweight="bold" if strat_by_var[variant] == "drop_mixing" else "normal",
                color="#222222",
            )

    y_min, y_max = min(all_vals), max(all_vals)
    span = max(0.5, y_max - y_min)
    ax_bar.set_ylim(y_min - 0.18 * span, y_max + 0.22 * span)
    ax_bar.set_xticks(group_x)
    ax_bar.set_xticklabels([p[0] for p in phases], fontsize=9.5)
    ax_bar.set_title(
        f"(D) Phase-by-Phase Gain vs. {ref_var} (pp)",
        fontsize=11.5,
        fontweight="bold",
        pad=8,
    )
    ax_bar.set_ylabel("Δ Accuracy vs. Baseline (pp)", fontsize=10.5)
    _style_axes(ax_bar)

    # Single shared legend at top — never overlaps any curve
    ncol = min(len(ordered), 3)
    n_legend_rows = int(np.ceil(len(ordered) / max(1, ncol)))
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=ncol,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=9.3,
    )
    fig.suptitle(
        f"Active Learning Comparison — {dataset} ({model})",
        fontsize=14.5,
        fontweight="bold",
        y=0.995,
    )
    top_rect = 0.915 if n_legend_rows == 1 else max(0.82, 0.92 - 0.032 * n_legend_rows)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, top_rect), h_pad=2.2, w_pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparison plot: {out_path}")
    return colors


def plot_metrics_detail(
    df: pd.DataFrame,
    dataset: str,
    model: str,
    out_path: Path,
    colors: Dict[str, str],
    strategy_order: Optional[List[str]] = None,
) -> None:
    """Clean 1x3 zoomed view of Accuracy, F1-Score, and AUROC (from Iter 2 onward)."""
    available = [m for m in METRICS if m[0] in df.columns]
    if not available:
        return

    ordered, _ = _order_and_color_variants(df, strategy_order)
    markers = {v: VARIANT_MARKERS[i % len(VARIANT_MARKERS)] for i, v in enumerate(ordered)}
    iters_all = np.sort(df["iteration"].unique())
    start_iter = int(iters_all[1]) if len(iters_all) >= 3 else int(iters_all[0])

    fig, axes = plt.subplots(1, len(available), figsize=(6.0 * len(available), 4.8), squeeze=False)
    axes = axes[0]
    legend_handles = []
    legend_labels = []

    for ax_idx, (ax, (col, title)) in enumerate(zip(axes, available)):
        for variant in ordered:
            sub = df[(df["variant"] == variant) & (df["iteration"] >= start_iter)]
            strat = str(sub["strategy"].iloc[0])
            agg = (
                sub.groupby("num_samples")[col]
                .agg(["mean", "std", "count"])
                .reset_index()
                .sort_values("num_samples")
            )
            x = agg["num_samples"].to_numpy()
            y = agg["mean"].to_numpy() * 100.0
            s = agg["std"].fillna(0.0).to_numpy() * 100.0
            n_seeds = int(agg["count"].max())
            is_ours = strat == "drop_mixing"
            color = colors.get(variant)

            (line,) = ax.plot(
                x,
                y,
                marker=markers[variant],
                markersize=4.5,
                markeredgecolor="white",
                markeredgewidth=0.5,
                linewidth=2.3 if is_ours else 1.8,
                linestyle="-" if is_ours else "--",
                color=color,
                zorder=4 if is_ours else 3,
            )
            if n_seeds > 1:
                ax.fill_between(x, y - s, y + s, alpha=0.11, color=color, zorder=1)
            if ax_idx == 0:
                legend_handles.append(line)
                legend_labels.append(f"{variant} (n={n_seeds})")

        ax.set_title(f"{title} (Iter {start_iter}–{int(iters_all[-1])})", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Labeled Samples", fontsize=10.5)
        ax.set_ylabel(f"{title} (%)", fontsize=10.5)
        _style_axes(ax)

    ncol = min(len(ordered), 3)
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=ncol,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=9.2,
    )
    fig.suptitle(
        f"Zoomed Metrics — {dataset} ({model})",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.85 if len(ordered) <= 3 else 0.80))
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved zoomed metrics plot: {out_path}")


def plot_drop_mixing_diagnostics(
    diag_df: pd.DataFrame,
    dataset: str,
    model: str,
    out_path: Path,
    colors: Optional[Dict[str, str]] = None,
) -> None:
    if diag_df.empty:
        return

    variants = sorted(diag_df["variant"].unique())
    markers = {v: VARIANT_MARKERS[i % len(VARIANT_MARKERS)] for i, v in enumerate(variants)}
    specs = [
        ("candidate_ratio", "Candidate Ratio |I| / |D_u| (%)", 100.0),
        ("eps", "Effective Mixing Budget ε_t", 1.0),
        ("num_fallback", "Random Fallback Count", 1.0),
        ("query_time_s", "Query Time per Round (s)", 1.0),
    ]
    specs = [sp for sp in specs if sp[0] in diag_df.columns and diag_df[sp[0]].notna().any()]

    nrows, ncols = (2, 2) if len(specs) == 4 else (1, len(specs))
    fig, axes_arr = plt.subplots(nrows, ncols, figsize=(6.8 * ncols, 4.3 * nrows), squeeze=False)
    axes = axes_arr.flatten()
    legend_handles = []
    legend_labels = []

    for ax_idx, (ax, (col, title, scale)) in enumerate(zip(axes, specs)):
        for idx, variant in enumerate(variants):
            sub = diag_df[diag_df["variant"] == variant]
            agg = (
                sub.groupby("iteration")[col]
                .agg(["mean", "std", "count"])
                .reset_index()
                .sort_values("iteration")
            )
            x = agg["iteration"].to_numpy()
            mean = agg["mean"].to_numpy() * scale
            std = agg["std"].fillna(0.0).to_numpy() * scale
            color = (colors or {}).get(variant, DROP_MIXING_PALETTE[idx % len(DROP_MIXING_PALETTE)])

            (line,) = ax.plot(
                x,
                mean,
                marker=markers[variant],
                markersize=4.8,
                markeredgecolor="white",
                markeredgewidth=0.5,
                linewidth=2.2,
                color=color,
            )
            if int(agg["count"].max()) > 1:
                ax.fill_between(x, np.maximum(0, mean - std), mean + std, alpha=0.13, color=color)
            if ax_idx == 0:
                legend_handles.append(line)
                legend_labels.append(variant)

        ax.set_title(title, fontsize=11.2, fontweight="bold")
        ax.set_xlabel("AL Query Round", fontsize=10)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        if col == "num_fallback":
            ymax = float(diag_df[col].max()) if col in diag_df.columns else 0.0
            ax.set_ylim(-0.1, max(1.0, ymax * 1.15))
        _style_axes(ax)

    ncol = min(len(variants), 3)
    n_legend_rows = int(np.ceil(len(variants) / max(1, ncol)))
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.95),
        ncol=ncol,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=9.2,
    )
    fig.suptitle(
        f"Drop-Mixing Per-Round Diagnostics — {dataset} ({model})",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    top_rect = 0.91 if n_legend_rows == 1 else max(0.82, 0.91 - 0.035 * n_legend_rows)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, top_rect), h_pad=2.0, w_pad=1.8)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved diagnostics plot: {out_path}")


def _style_paper_axes(ax: Any) -> None:
    """Clean boxed serif-font paper style matching CVPR/ICLR/NeurIPS plots."""
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#222222")
        spine.set_linewidth(0.9)
    ax.grid(True, linestyle="-", color="#cccccc", linewidth=0.7, alpha=0.85)
    ax.tick_params(axis="both", which="major", labelsize=12.5, direction="out", length=3.5)


def _draw_paper_panel(
    ax: Any,
    df: pd.DataFrame,
    ordered: List[str],
    colors: Dict[str, str],
    markers: Dict[str, str],
    iter_min: int,
    iter_max: int,
    col: str = "TEST_MulticlassAccuracy",
    ymin: Optional[float] = None,
    ymax: Optional[float] = None,
) -> tuple[List[Any], List[str]]:
    handles: List[Any] = []
    labels: List[str] = []
    for variant in ordered:
        sub = df[
            (df["variant"] == variant)
            & (df["iteration"] >= iter_min)
            & (df["iteration"] <= iter_max)
        ]
        if sub.empty:
            continue
        agg = (
            sub.groupby("num_samples")[col]
            .agg(["mean", "std", "count"])
            .reset_index()
            .sort_values("num_samples")
        )
        x = agg["num_samples"].to_numpy()
        y = agg["mean"].to_numpy() * 100.0
        s = agg["std"].fillna(0.0).to_numpy() * 100.0
        n_seeds = int(agg["count"].max())
        strat = str(sub["strategy"].iloc[0])
        is_ours = strat == "drop_mixing"
        color = colors.get(variant)

        (line,) = ax.plot(
            x,
            y,
            marker=markers[variant],
            markersize=4.8,
            linewidth=1.8 if is_ours else 1.5,
            linestyle="-",
            color=color,
            zorder=4 if is_ours else 3,
        )
        if n_seeds > 1:
            ax.fill_between(x, y - s, y + s, alpha=0.14, color=color, linewidth=0, zorder=1)
        handles.append(line)
        labels.append(variant)

    _style_paper_axes(ax)
    if ymin is not None or ymax is not None:
        ax.set_ylim(bottom=ymin, top=ymax)
    ax.set_xlabel("#Labels", fontsize=13.0, labelpad=4)
    return handles, labels


def plot_paper_figures(
    df: pd.DataFrame,
    dataset: str,
    model: str,
    out_dir: Path,
    suffix: str,
    colors: Dict[str, str],
    strategy_order: Optional[List[str]] = None,
    start_iter: Optional[int] = None,
    ymin: Optional[float] = None,
    ymax: Optional[float] = None,
) -> None:
    """Save clean serif-font boxed square paper figures (2-panel split + single square)."""
    ordered, _ = _order_and_color_variants(df, strategy_order)
    markers = {v: VARIANT_MARKERS[i % len(VARIANT_MARKERS)] for i, v in enumerate(ordered)}
    iters = np.sort(df["iteration"].unique())
    ds_name = PRETTY_DATASETS.get(dataset, dataset)
    mdl_name = PRETTY_MODELS.get(model, model)

    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "dejavuserif"}):
        # 1) 1x2 square paper figure: Low-Budget + High-Budget (crisp vertical separation)
        if len(iters) >= 6:
            low_start = int(iters[1])  # skip shared iter 1 random_init
            low_end = int(iters[min(len(iters) - 1, max(4, len(iters) // 3 + 1))])
            high_start = int(iters[max(1, len(iters) // 4)])
            high_end = int(iters[-1])

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.9))
            handles, labels = _draw_paper_panel(
                ax1, df, ordered, colors, markers, low_start, low_end
            )
            _draw_paper_panel(ax2, df, ordered, colors, markers, high_start, high_end)

            ax1.set_ylabel("Test Accuracy (%)", fontsize=13.0)
            ax1.text(
                0.5,
                -0.23,
                f"(a) {ds_name} Low-Budget ({mdl_name})",
                transform=ax1.transAxes,
                ha="center",
                va="top",
                fontsize=13.0,
            )
            ax2.text(
                0.5,
                -0.23,
                f"(b) {ds_name} High-Budget ({mdl_name})",
                transform=ax2.transAxes,
                ha="center",
                va="top",
                fontsize=13.0,
            )

            ncol = min(len(ordered), 2)
            n_rows = int(np.ceil(len(ordered) / max(1, ncol)))
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 1.01),
                ncol=ncol,
                frameon=True,
                facecolor="white",
                edgecolor="#bbbbbb",
                fontsize=10.5,
            )
            top_rect = 0.89 if n_rows == 1 else max(0.78, 0.90 - 0.055 * n_rows)
            fig.tight_layout(rect=(0.0, 0.06, 1.0, top_rect), w_pad=2.2)
            out_pair = out_dir / f"paper_curves{suffix}.png"
            fig.savefig(out_pair, dpi=240, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved paper 2-panel plot: {out_pair}")

        # 2) Single square paper figure (matches classic MiniImageNet single-panel style)
        if start_iter is not None:
            s_iter = int(start_iter)
        elif len(iters) >= 10:
            # Start around 20% in (e.g. iter 4 for 20 rounds) so Y-axis spans ~12-14% crisply
            s_iter = int(iters[min(3, len(iters) // 5)])
        else:
            s_iter = int(iters[1]) if len(iters) >= 3 else int(iters[0])

        fig_s, ax_s = plt.subplots(1, 1, figsize=(5.3, 5.1))
        h_s, l_s = _draw_paper_panel(
            ax_s,
            df,
            ordered,
            colors,
            markers,
            s_iter,
            int(iters[-1]),
            ymin=ymin,
            ymax=ymax,
        )
        ax_s.set_ylabel("Test Accuracy (%)", fontsize=13.0)
        ax_s.text(
            0.5,
            -0.21,
            f"(a) {ds_name} ({mdl_name})",
            transform=ax_s.transAxes,
            ha="center",
            va="top",
            fontsize=13.5,
        )
        ax_s.legend(
            h_s,
            l_s,
            loc="lower right",
            frameon=True,
            facecolor="white",
            framealpha=0.92,
            edgecolor="#bbbbbb",
            fontsize=8.6,
        )
        fig_s.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
        out_single = out_dir / f"paper_single{suffix}.png"
        fig_s.savefig(out_single, dpi=240, bbox_inches="tight")
        plt.close(fig_s)
        print(f"Saved paper single plot: {out_single}")


def print_summary_table(df: pd.DataFrame, strategy_order: Optional[List[str]] = None) -> None:
    ordered, _ = _order_and_color_variants(df, strategy_order)
    iters_all = np.sort(df["iteration"].unique())
    phases = _phase_ranges(iters_all)

    print("\n=== Phase Leaderboard (Test Accuracy %, mean +/- std across seeds) ===")
    phase_cols = " | ".join(f"{p[0].replace(chr(10), ' '):>13s}" for p in phases)
    hdr = f"{'Method':42s} | {'ALC':>12s} | {phase_cols} | {'Final Acc':>12s}"
    print(hdr)
    print("-" * len(hdr))

    ranked = []
    for variant in ordered:
        sub = df[df["variant"] == variant]
        alc = sub.groupby("seed")["TEST_MulticlassAccuracy"].mean() * 100.0
        alc_mean = float(alc.mean())
        alc_std = 0.0 if len(alc) <= 1 else float(alc.std())
        per_iter = sub.groupby("iteration")["TEST_MulticlassAccuracy"].mean() * 100.0
        p_vals = [float(per_iter.loc[per_iter.index.isin(p[1])].mean()) for p in phases]
        final_s = sub[sub["iteration"] == iters_all[-1]]["TEST_MulticlassAccuracy"] * 100.0
        f_mean = float(final_s.mean())
        f_std = 0.0 if len(final_s) <= 1 else float(final_s.std())
        ranked.append((alc_mean, alc_std, variant, p_vals, f_mean, f_std))

    for alc_mean, alc_std, variant, p_vals, f_mean, f_std in sorted(ranked, key=lambda r: -r[0]):
        p_str = " | ".join(f"{v:12.2f}%" for v in p_vals)
        print(
            f"{variant:42s} | {alc_mean:5.2f}+/-{alc_std:4.2f} | {p_str} | {f_mean:5.2f}+/-{f_std:4.2f}"
        )

    print("\n=== Per-Iteration Detail (Test Accuracy: mean +/- std across seeds) ===")
    summary = (
        df.groupby(["variant", "iteration", "num_samples"])["TEST_MulticlassAccuracy"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    for variant in ordered:
        grp = summary[summary["variant"] == variant].sort_values("iteration")
        alc = df[df["variant"] == variant].groupby("seed")["TEST_MulticlassAccuracy"].mean()
        alc_std = 0.0 if len(alc) <= 1 else float(alc.std())
        print(f"\n[{variant}]  (ALC={alc.mean():.4f} +/- {alc_std:.4f})")
        for _, r in grp.iterrows():
            std_val = 0.0 if pd.isna(r["std"]) else r["std"]
            print(
                f"  iter {int(r['iteration']):>2d} | labeled={int(r['num_samples']):>5d} | "
                f"Acc={r['mean']:.4f} +/- {std_val:.4f} (n={int(r['count'])})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot ALFM Active Learning comparison charts.")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name (e.g. food101)")
    parser.add_argument("--model", type=str, required=True, help="Backbone name (e.g. dino_vit_S14)")
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["alfamix", "drop_query", "drop_mixing"],
        help="Strategies to include (default: alfamix drop_query drop_mixing)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional seed filter (e.g. --seeds 1 10 100)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
        help="Optional filter matching cfg.iterations.n (e.g. --iterations 10)",
    )
    parser.add_argument(
        "--budget-init",
        type=int,
        default=None,
        help="Optional filter matching cfg.budget.init (e.g. --budget-init 2)",
    )
    parser.add_argument(
        "--budget-step",
        type=int,
        default=None,
        help="Optional filter matching cfg.budget.step (e.g. --budget-step 2)",
    )
    parser.add_argument(
        "--rho",
        nargs="+",
        type=float,
        default=None,
        help="Optional filter on drop_mixing encoder_drop_rate (e.g. --rho 0.3)",
    )
    parser.add_argument(
        "--drop-mixing-m",
        nargs="+",
        type=int,
        default=None,
        help="Optional filter on drop_mixing_m (e.g. --drop-mixing-m 5)",
    )
    parser.add_argument(
        "--last-k",
        nargs="+",
        type=str,
        default=None,
        help="Optional filter on drop_mixing last_k_blocks (e.g. --last-k 1 or --last-k full 1)",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="",
        help="Optional suffix for output PNG filenames so previous plots are not overwritten",
    )
    parser.add_argument(
        "--ref-baseline",
        type=str,
        default=None,
        help="Reference baseline strategy for delta gain panels (default: alfamix -> drop_query -> random)",
    )
    parser.add_argument(
        "--start-iter",
        type=int,
        default=None,
        help="Starting iteration for paper_single plot (default: auto for crisp ~12-14%% Y-span)",
    )
    parser.add_argument("--ymin", type=float, default=None, help="Optional Y-axis min (%%) for paper_single")
    parser.add_argument("--ymax", type=float, default=None, help="Optional Y-axis max (%%) for paper_single")
    parser.add_argument("--log-dir", type=str, default=None, help="Override LOG_DIR from .env")
    args = parser.parse_args()

    log_dir = resolve_log_dir(args.log_dir)
    df, diag_df = load_experiments(
        log_dir,
        args.dataset,
        args.model,
        args.strategies,
        args.seeds,
        args.iterations,
        args.budget_init,
        args.budget_step,
        args.rho,
        args.drop_mixing_m,
        _parse_int_or_none_filter(args.last_k),
    )
    print_summary_table(df, args.strategies)

    out_dir = log_dir / "plots" / args.dataset / args.model
    suffix = f"_{args.tag}" if args.tag else ""
    colors = plot_comparison(
        df,
        args.dataset,
        args.model,
        out_dir / f"comparison{suffix}.png",
        args.strategies,
        ref_baseline=args.ref_baseline,
    )
    plot_paper_figures(
        df,
        args.dataset,
        args.model,
        out_dir,
        suffix,
        colors=colors,
        strategy_order=args.strategies,
        start_iter=args.start_iter,
        ymin=args.ymin,
        ymax=args.ymax,
    )
    plot_metrics_detail(
        df,
        args.dataset,
        args.model,
        out_dir / f"metrics_detail{suffix}.png",
        colors=colors,
        strategy_order=args.strategies,
    )
    plot_drop_mixing_diagnostics(
        diag_df,
        args.dataset,
        args.model,
        out_dir / f"drop_mixing_diagnostics{suffix}.png",
        colors=colors,
    )


if __name__ == "__main__":
    main()
