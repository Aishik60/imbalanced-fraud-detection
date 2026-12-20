"""All figures, in one consistent light style (white surface, recessive axes,
thin marks, a fixed categorical colour order and a single-hue sequential scale)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

# No matplotlib.use() here: the CLI selects the file-only Agg backend itself, and
# notebooks keep their inline backend so figures drawn with path=None are shown.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER = "#c2c2c2"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = LinearSegmentedColormap.from_list("blues", ["#eef5fd", "#9cc4f2", "#257de0", "#0c3f80"])


def style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "sans-serif",
            "font.size": 10,
            "text.color": INK,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "lines.linewidth": 2,
            "legend.frameon": False,
        }
    )


def save(fig: plt.Figure, path: str | Path | None) -> plt.Figure:
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


# --------------------------------------------------------------------- EDA
def class_balance(y: np.ndarray, path=None):
    style()
    counts = np.bincount(y, minlength=2)
    fig, ax = plt.subplots(figsize=(6, 2.2))
    ax.barh(["fraud", "legitimate"], counts[::-1], color=SERIES[0], height=0.5)
    for i, c in enumerate(counts[::-1]):
        ax.text(
            c, i, f"  {c:,} ({100 * c / counts.sum():.2f}%)", va="center", fontsize=9, color=INK
        )
    ax.set_xscale("log")
    ax.set_xlabel("transactions (log scale)")
    ax.set_title("Class balance")
    ax.grid(axis="y", visible=False)
    return save(fig, path)


def amount_by_class(amount: np.ndarray, y: np.ndarray, path=None):
    style()
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    bins = np.logspace(-1, np.log10(max(amount.max(), 10)), 50)
    for cls, name, color in ((0, "legitimate", SERIES[0]), (1, "fraud", SERIES[1])):
        a = np.clip(amount[y == cls], 0.1, None)
        ax.hist(a, bins=bins, density=True, histtype="step", linewidth=2, color=color, label=name)
    ax.set_xscale("log")
    ax.set_xlabel("transaction amount (EUR, log scale)")
    ax.set_ylabel("density")
    ax.set_title("Amount distribution by class")
    ax.legend()
    return save(fig, path)


def fraud_rate_by_hour(hour: np.ndarray, y: np.ndarray, path=None):
    style()
    df = pd.DataFrame({"hour": hour, "y": y}).groupby("hour")["y"].mean() * 100
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.bar(df.index, df.values, color=SERIES[0], width=0.7)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("hour of day (hours since recording start, mod 24)")
    ax.set_ylabel("fraud rate (%)")
    ax.set_title("Fraud rate by hour of day")
    ax.grid(axis="x", visible=False)
    return save(fig, path)


# ------------------------------------------------------------- benchmark
def heatmap(table: pd.DataFrame, title: str, path=None, fmt: str = "{:.3f}"):
    """Strategies (rows) x models (columns), one sequential hue."""
    style()
    fig, ax = plt.subplots(figsize=(1.35 * table.shape[1] + 2.6, 0.42 * table.shape[0] + 1.3))
    vals = table.to_numpy(dtype=float)
    im = ax.imshow(vals, cmap=BLUES, aspect="auto", vmin=np.nanmin(vals), vmax=np.nanmax(vals))
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if np.isnan(v):
                continue
            dark = (v - lo) / (hi - lo + 1e-12) > 0.6
            ax.text(
                j,
                i,
                fmt.format(v),
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if dark else INK,
            )
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=0)
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, colors=INK_2)
    fig.tight_layout()
    return save(fig, path)


def cd_diagram(avg_ranks: pd.Series, cd: float, title: str, path=None):
    """Critical-difference diagram: average rank per strategy (1 = best); strategies
    joined by a thick bar are NOT significantly different (Nemenyi, alpha 0.05)."""
    style()
    names, ranks = list(avg_ranks.index), avg_ranks.to_numpy()
    k = len(names)
    half = (k + 1) // 2
    fig_h = 0.32 * half + 1.6
    fig, ax = plt.subplots(figsize=(8.2, fig_h))
    ax.set_xlim(1, k)
    ax.set_ylim(0, 1)
    ax.axis("off")
    axis_y = 0.85
    ax.plot([1, k], [axis_y, axis_y], color=INK_2, linewidth=1)
    for r in range(1, k + 1):
        ax.plot([r, r], [axis_y, axis_y + 0.03], color=INK_2, linewidth=1)
        ax.text(r, axis_y + 0.05, str(r), ha="center", va="bottom", fontsize=8, color=INK_2)
    step = (axis_y - 0.12) / max(half, 1)
    for i, (n, r) in enumerate(zip(names, ranks)):
        left = i < half
        row = i if left else k - 1 - i
        y = axis_y - 0.08 - row * step
        x_text = 1 - 0.05 * k if left else k + 0.05 * k
        ax.plot([r, r, x_text], [axis_y, y, y], color=INK_2, linewidth=0.8)
        ax.text(
            x_text,
            y,
            f"{n}  {r:.2f}" if left else f"{r:.2f}  {n}",
            ha="right" if left else "left",
            va="center",
            fontsize=8.5,
            color=INK,
        )
    # cliques: maximal runs whose rank span <= CD
    cliques, last_end = [], -1
    for i in range(k):
        j = i
        while j + 1 < k and ranks[j + 1] - ranks[i] <= cd:
            j += 1
        if j > i and j > last_end:
            cliques.append((i, j))
            last_end = j
    for c, (i, j) in enumerate(cliques):
        y = axis_y - 0.04 - 0.035 * (c % 4)
        ax.plot(
            [ranks[i] - 0.03, ranks[j] + 0.03],
            [y, y],
            color=INK,
            linewidth=3,
            solid_capstyle="round",
        )
    ax.plot([1, 1 + cd], [0.02, 0.02], color=INK, linewidth=1.5)
    ax.text(1 + cd / 2, 0.035, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=8, color=INK_2)
    ax.set_title(title, loc="left", pad=6)
    fig.tight_layout()
    return save(fig, path)


def pr_curves(
    curves: dict[str, tuple[np.ndarray, np.ndarray]], fraud_rate: float, title: str, path=None
):
    from sklearn.metrics import average_precision_score, precision_recall_curve

    style()
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for (label, (y, s)), color in zip(curves.items(), SERIES):
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(
            r,
            p,
            color=color,
            linewidth=2,
            label=f"{label} (AP {average_precision_score(y, s):.3f})",
        )
    ax.axhline(fraud_rate, color=INK_2, linewidth=1, linestyle="--")
    ax.text(0.01, fraud_rate + 0.015, "chance (fraud rate)", fontsize=8, color=INK_2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("recall (share of frauds caught)")
    ax.set_ylabel("precision (share of alerts that are fraud)")
    ax.set_title(title)
    # Below the axes: any spot inside the plot hides part of some curve.
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), fontsize=8, frameon=False)
    return save(fig, path)


def grouped_bars(
    df: pd.DataFrame,
    value_cols: Sequence[str],
    labels: Sequence[str],
    title: str,
    xlabel: str,
    path=None,
    facet: str | None = None,
    xlim: tuple | None = None,
):
    """Horizontal grouped bars; one panel per ``facet`` value. Max 3 series."""
    style()
    facets = [None] if facet is None else list(dict.fromkeys(df[facet]))
    n_rows = df.shape[0] // len(facets)
    fig, axes = plt.subplots(
        1,
        len(facets),
        figsize=(4.4 * len(facets) + 1.6, 0.36 * n_rows + 1.4),
        squeeze=False,
        sharex=True,
    )
    h = 0.8 / len(value_cols)
    for ax, f in zip(axes[0], facets):
        d = df if f is None else df[df[facet] == f]
        y = np.arange(len(d))
        for i, (col, lab) in enumerate(zip(value_cols, labels)):
            ax.barh(
                y + (i - (len(value_cols) - 1) / 2) * h,
                d[col],
                height=h * 0.92,
                color=SERIES[i],
                label=lab,
            )
        ax.set_yticks(y, d.index if facet is None else d["row"])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(xlabel)
        if f is not None:
            ax.set_title(str(f), fontsize=10)
        if xlim:
            ax.set_xlim(*xlim)
    handles, labs = axes[0][0].get_legend_handles_labels()
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    h_in = fig.get_figheight()  # fixed spacing in inches: title, then legend, then plots
    fig.legend(
        handles,
        labs,
        loc="upper left",
        bbox_to_anchor=(0.01, 1 - 0.30 / h_in),
        ncol=len(labs),
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / h_in), pad=0.6)
    return save(fig, path)


def lines(
    x: Sequence[float],
    series: dict[str, Sequence[float]],
    title: str,
    xlabel: str,
    ylabel: str,
    path=None,
    refs: dict[str, float] | None = None,
    logx: bool = False,
    errors: dict | None = None,
):
    style()
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for (label, ys), color in zip(series.items(), SERIES):
        ax.plot(x, ys, color=color, marker="o", markersize=5, label=label)
        if errors and label in errors:
            e = np.asarray(errors[label])
            ax.fill_between(
                x, np.asarray(ys) - e, np.asarray(ys) + e, color=color, alpha=0.12, linewidth=0
            )
    for (label, v), color in zip((refs or {}).items(), SERIES):
        ax.axhline(v, color=color, linewidth=1, linestyle="--")
        ax.text(x[0], v, f" {label}", va="bottom", fontsize=8, color=INK_2)
    if logx:
        ax.set_xscale("log")
        ax.set_xticks(list(x), [f"{v:g}" for v in x])
        ax.minorticks_off()
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8, loc="best")
    return save(fig, path)


def reliability(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    title: str,
    path=None,
    n_bins: int = 12,
    floor: float = 1e-4,
    min_count: int = 20,
):
    """Reliability diagram on log-log axes.

    With 0.2% fraud, linear axes and quantile bins put every bin's observed rate below
    about 2%, so all curves collapse into one corner. Log-spaced bins of the predicted
    probability on log axes show both the bulk (P around 1e-4) and the high-risk tail.
    Bins with fewer than ``min_count`` rows are skipped; bins with no fraud at all are
    drawn as hollow markers on the bottom edge.
    """
    style()
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    bottom = floor / 2
    ax.plot(
        [floor, 1],
        [floor, 1],
        color=INK_2,
        linewidth=1,
        linestyle="--",
        label="perfectly calibrated",
    )
    edges = np.geomspace(floor, 1, n_bins + 1)
    any_zero = False
    for (label, (y, p)), color in zip(curves.items(), SERIES):
        y = np.asarray(y)
        p = np.clip(np.asarray(p, dtype=float), floor, 1.0)  # below the floor -> first bin
        idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
        xs, ys, zeros = [], [], []
        for b in range(n_bins):
            m = idx == b
            if m.sum() < min_count:
                continue
            rate, mean_p = y[m].mean(), p[m].mean()
            if rate > 0:
                xs.append(mean_p)
                ys.append(rate)
            else:
                zeros.append(mean_p)
        ax.plot(xs, ys, color=color, marker="o", markersize=5, linewidth=2, label=label)
        if zeros:
            any_zero = True
            ax.scatter(
                zeros,
                [bottom * 1.25] * len(zeros),
                s=28,
                facecolors="white",
                edgecolors=color,
                linewidths=1.5,
                zorder=3,
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(floor, 1)
    ax.set_ylim(bottom, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("predicted P(fraud) (log scale)")
    ax.set_ylabel("observed fraud rate (log scale)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left")
    if any_zero:
        ax.text(
            0.99,
            0.02,
            "hollow: bins with no fraud",
            transform=ax.transAxes,
            ha="right",
            fontsize=7.5,
            color=INK_2,
        )
    return save(fig, path)


def dumbbell(
    df: pd.DataFrame, a: str, b: str, labels: tuple[str, str], title: str, xlabel: str, path=None
):
    style()
    fig, ax = plt.subplots(figsize=(6.8, 0.42 * len(df) + 1.3))
    y = np.arange(len(df))
    ax.hlines(y, df[[a, b]].min(axis=1), df[[a, b]].max(axis=1), color=AXIS, linewidth=2)
    ax.scatter(df[a], y, color=SERIES[0], s=46, zorder=3, label=labels[0])
    ax.scatter(df[b], y, color=SERIES[1], s=46, zorder=3, label=labels[1])
    ax.set_yticks(y, df.index)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    return save(fig, path)


def scatter_labeled(
    x,
    y,
    labels,
    title: str,
    xlabel: str,
    ylabel: str,
    path=None,
    logx: bool = True,
    annotate: Sequence[str] | None = None,
):
    style()
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    x, y, labels = np.asarray(x, dtype=float), np.asarray(y, dtype=float), list(labels)
    ax.scatter(x, y, s=30, color=SERIES[0], alpha=0.85, edgecolor="white", linewidth=0.8)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    _place_labels(fig, ax, x, y, labels, annotate)
    return save(fig, path)


def _place_labels(fig, ax, x, y, labels, annotate=None) -> None:
    """Label points, trying a few offsets per label to avoid overlapping other labels
    and points (greedy; falls back to the least crowded position)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.column_stack([x, y]))
    candidates = [
        (5, 3, "left"),
        (5, -11, "left"),
        (-5, 3, "right"),
        (-5, -11, "right"),
        (0, 8, "center"),
        (0, -16, "center"),
    ]
    placed = []
    for xi, yi, (px, py), lab in zip(x, y, pts, labels):
        if annotate is not None and lab not in annotate:
            continue
        best, best_score = None, None
        for dx, dy, ha in candidates:
            t = ax.annotate(
                lab,
                (xi, yi),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.5,
                color=INK_2,
                ha=ha,
            )
            bb = t.get_window_extent(renderer).expanded(1.04, 1.15)
            score = sum(bb.overlaps(o) for o in placed) + sum(
                bb.contains(qx, qy) for qx, qy in pts if (qx, qy) != (px, py)
            )
            if best is None or score < best_score:
                if best is not None:
                    best.remove()
                best, best_score, best_bb = t, score, bb
            else:
                t.remove()
            if score == 0:
                break
        placed.append(best_bb)


def resampling_demo(path=None, seed: int = 0):
    """What each strategy does, on a 2-D toy problem (majority, minority, synthetic minority)."""
    from sklearn.datasets import make_classification

    from .strategies import STRATEGIES, make_sampler

    style()
    X, y = make_classification(
        n_samples=1500,
        n_features=2,
        n_informative=2,
        n_redundant=0,
        n_clusters_per_class=1,
        weights=[0.95],
        class_sep=0.8,
        flip_y=0.02,
        random_state=seed,
    )
    names = [
        "none",
        "random_over",
        "smote",
        "borderline_smote",
        "adasyn",
        "random_under",
        "near_miss",
        "tomek",
        "enn",
        "smote_enn",
    ]
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.2), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, names):
        sampler = make_sampler(name, 1.0, seed, 1)
        Xr, yr = (X, y) if sampler is None else sampler.fit_resample(X, y)
        n_orig_min = int((y == 1).sum())
        orig = {tuple(np.round(p, 8)) for p in X[y == 1]}
        is_syn = np.array(
            [yr_i == 1 and tuple(np.round(p, 8)) not in orig for p, yr_i in zip(Xr, yr)]
        )
        maj = yr == 0
        ax.scatter(
            Xr[maj, 0], Xr[maj, 1], s=6, color=SERIES[0], alpha=0.35, linewidths=0, label="majority"
        )
        ax.scatter(
            Xr[(yr == 1) & ~is_syn, 0],
            Xr[(yr == 1) & ~is_syn, 1],
            s=12,
            color=SERIES[1],
            linewidths=0,
            label="minority",
        )
        if is_syn.any():
            ax.scatter(
                Xr[is_syn, 0],
                Xr[is_syn, 1],
                s=7,
                color=SERIES[2],
                alpha=0.6,
                linewidths=0,
                label="synthetic minority",
            )
        ax.set_title(
            f"{STRATEGIES[name].label}\n{int(maj.sum())} maj / {int((yr == 1).sum())} min"
            + (f" ({n_orig_min} real)" if is_syn.any() else ""),
            fontsize=9,
            loc="center",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    handles, labels = [], []
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    fig.legend(handles, labels, loc="lower center", ncol=3, markerscale=2.5, fontsize=9)
    fig.suptitle(
        "What each resampling strategy does to the training data (2-D toy example)",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return save(fig, path)
