"""Comparison tables and matplotlib figures over results/<model>.json (notebook 04)."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .conditions import GROUPS
from .evaluate import load_results

# Fixed colour per model (colour follows the model, never its rank). The first three slots of
# the reference categorical palette, which stay distinguishable for colour-blind readers.
MODEL_COLORS = {"custom_cnn": "#257de0", "facenet_centroid": "#f47230",
                "facenet_cosine": "#00b894"}
EXTRA_COLORS = ["#6a4ce2", "#008a17", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
METRICS = ["top1", "top5", "top1_ci", "kept", "coverage", "self_sim", "auc", "tar", "top1_drop"]


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def colors_for(models):
    out, extra = {}, iter(EXTRA_COLORS)
    for m in models:
        out[m] = MODEL_COLORS.get(m) or next(extra, "#999999")
    return out


def table(results=None, metric="top1"):
    """Conditions x models DataFrame of one metric."""
    results = results or load_results()
    frames = []
    for m, r in results.items():
        frames.append(pd.DataFrame(r["conditions"]).set_index("name")[[metric]]
                      .rename(columns={metric: m}))
    df = pd.concat(frames, axis=1)
    groups = {row["name"]: row["group"] for r in results.values() for row in r["conditions"]}
    df.insert(0, "group", [groups[n] for n in df.index])
    return df


def summary(results=None):
    """One row per model: clean accuracy and average damage per condition group."""
    results = results or load_results()
    rows = []
    for m, r in results.items():
        c = pd.DataFrame(r["conditions"])
        base = c.iloc[0]
        row = {"model": m, "n_images": r["n_images"], "clean top1": base["top1"],
               "clean top5": base["top5"], "clean auc": base["auc"]}
        for g in GROUPS:
            if g != "baseline" and (c["group"] == g).any():
                row[f"mean drop: {g}"] = c.loc[c["group"] == g, "top1_drop"].mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def plot_metric(results=None, metric="top1", title=None):
    """Horizontal grouped bars: one row per condition, one bar per model."""
    results = results or load_results()
    df = table(results, metric)
    models = [c for c in df.columns if c != "group"]
    cols = colors_for(models)
    n, k = len(df), len(models)
    fig, ax = plt.subplots(figsize=(9, 0.32 * n * max(k, 2) / 2 + 1.5))
    h = 0.8 / k
    y = np.arange(n)
    for i, m in enumerate(models):
        ax.barh(y + (i - (k - 1) / 2) * h, df[m].values, height=h * 0.85, color=cols[m],
                label=m)
    ax.set_yticks(y, [f"{df['group'].iloc[j][:4]} | {name}" for j, name in enumerate(df.index)],
                  fontsize=8)
    ax.set_ylim(n - 0.5, -0.5)   # first condition at the top, no empty margins
    prev = None
    for j, g in enumerate(df["group"]):
        if prev is not None and g != prev:
            ax.axhline(j - 0.5, color=INK2, linewidth=0.6)
        prev = g
    _style(ax)
    ax.set_xlabel(metric, color=INK)
    ax.set_title(title or f"{metric} per condition", color=INK, loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_drop_vs_coverage(results=None):
    """How much accuracy each filter costs against how much of the face it hides."""
    results = results or load_results()
    cols = colors_for(results)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m, r in results.items():
        c = pd.DataFrame(r["conditions"])
        c = c[c["group"].isin(["single", "scale", "combo"])]
        ax.scatter(c["coverage"], c["top1_drop"], s=40, color=cols[m], label=m,
                   edgecolor="white", linewidth=1.5)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_xlabel("share of the face outline covered", color=INK)
    ax.set_ylabel("top-1 drop vs no filter", color=INK)
    ax.set_title("Accuracy lost vs face covered (emoji conditions)", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def plot_fill_controls(results=None):
    """For each emoji shape: emoji vs the same silhouette filled black / mean / blurred."""
    results = results or load_results()
    shapes = ["sunglasses", "nose", "mouth", "grin"]
    fills = ["emoji", "black", "mean", "blur"]
    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 3.6), sharey=True,
                             squeeze=False)
    shades = ["#0d366b", "#257de0", "#86b6ef", "#c8dcf7"]   # one hue, dark -> light
    for ax, (m, r) in zip(axes[0], results.items()):
        by = {row["name"]: row["top1"] for row in r["conditions"]}
        x = np.arange(len(shapes))
        for i, f in enumerate(fills):
            vals = [by.get(s if f == "emoji" else f"{s}/{f}", np.nan) for s in shapes]
            ax.bar(x + (i - 1.5) * 0.2, vals, width=0.18, color=shades[i], label=f)
        ax.set_xticks(x, shapes, fontsize=8)
        ax.set_title(m, color=INK, loc="left", fontsize=10)
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("top-1", color=INK)
    axes[0][-1].legend(frameon=False, fontsize=8, title="inside the shape", title_fontsize=8)
    fig.suptitle("Is it the missing pixels or the emoji's content?", color=INK, x=0.01,
                 ha="left")
    fig.tight_layout()
    return fig


def plot_training_curves(name="custom_cnn", cfg=None):
    from .train import plot_curves
    cfg = cfg or config.get()
    path = cfg.model_dir(name) / "history.json"
    if not path.exists():
        print(f"no {path}")
        return None
    return plot_curves(json.loads(path.read_text()))


def save_all(results=None, cfg=None):
    """Write every figure as PNG and every metric table as CSV next to the results."""
    cfg = cfg or config.get()
    results = results or load_results(cfg)
    out = cfg.results_dir / "figures"
    out.mkdir(exist_ok=True)
    for name, fig in (("top1", plot_metric(results, "top1")),
                      ("kept", plot_metric(results, "kept")),
                      ("auc", plot_metric(results, "auc")),
                      ("drop_vs_coverage", plot_drop_vs_coverage(results)),
                      ("fill_controls", plot_fill_controls(results))):
        fig.savefig(out / f"{name}.png", dpi=130)
        plt.close(fig)
    for metric in METRICS:
        table(results, metric).to_csv(out / f"{metric}.csv")
    summary(results).to_csv(out / "summary.csv")
    print(f"saved figures and tables to {out}")
