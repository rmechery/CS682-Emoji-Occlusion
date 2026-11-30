"""Poster and paper figures + tables from results/<model>.json (notebook 06).

    from facefilter import figures
    figures.make_poster()      # results/figures/poster/*.png|pdf   (big type, 5 figures)
    figures.make_paper()       # results/figures/paper/*.png|pdf + tables/*.csv|tex

Each figure function takes the results dict ({model: results}) and returns a matplotlib
figure, so any of them can also be shown on its own in a notebook. Figures whose models or
conditions are missing are skipped with a message (e.g. before the ablations are run).
"""
import json
from contextlib import contextmanager

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .conditions import (BY_NAME, CONDITIONS, GROUPS, HEART_COLOURS, OPACITIES, SHAPES)
from .evaluate import load_results

# ---- identity: fixed colour + display name per model (colour follows the model) ----------
MODELS = ["custom_cnn", "custom_cnn_erase", "facenet_centroid", "facenet_cosine"]
NAMES = {"custom_cnn": "CNN", "custom_cnn_erase": "CNN + solid-mask training",
         "facenet_centroid": "FaceNet (centroid)", "facenet_cosine": "FaceNet (cosine head)"}
COLORS = {"custom_cnn": "#257de0", "custom_cnn_erase": "#0d366b",
          "facenet_centroid": "#f47230", "facenet_cosine": "#00b894"}
MARKERS = {"custom_cnn": "o", "custom_cnn_erase": "D", "facenet_centroid": "s",
           "facenet_cosine": "^"}   # second cue besides colour (and visible when lines overlap)
MAIN = ["custom_cnn", "facenet_centroid", "facenet_cosine"]   # the three models under test
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
FILL_SHADES = {"emoji": "#0d366b", "black": "#257de0", "mean": "#86b6ef", "blur": "#c8dcf7",
               "random place": "#bdbdbd"}

STYLES = {
    "paper": {"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
              "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 110},
    "poster": {"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15,
               "legend.fontsize": 13, "xtick.labelsize": 13, "ytick.labelsize": 13,
               "figure.dpi": 80},
}
WIDTH = {"paper": 7.0, "poster": 12.0}   # inches: two-column paper width / poster panel


@contextmanager
def style(kind):
    base = {"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
            "axes.labelcolor": INK, "axes.titlecolor": INK, "xtick.color": INK2,
            "ytick.color": INK2, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
            "axes.titlelocation": "left", "legend.frameon": False, "axes.axisbelow": True,
            "pdf.fonttype": 42, "font.family": "DejaVu Sans"}
    with plt.rc_context({**base, **STYLES[kind]}):
        yield


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)


def _legend_below(fig, ax, ncol=None, title=None):
    """One legend under the whole figure, so it never covers data."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0),
               ncol=ncol or len(labels), title=title)


CAPTIONS = {"clean": "no filter", "sunglasses/black": "sunglasses shape,\nblack",
            "sunglasses/blur": "sunglasses shape,\nblurred", "sunglasses/random": "sunglasses,\nrandom place",
            "mouth/random": "mouth,\nrandom place", "sunglasses@alpha0.5": "sunglasses,\n50% opaque",
            "grin@alpha0.25": "grin, 25% opaque", "grin@alpha0.75": "grin, 75% opaque",
            "shape_triangle": "triangles\n(equal area)", "shape_circle": "circles\n(equal area)",
            "shape_square": "squares\n(equal area)", "heart_red": "red hearts",
            "heart_purple": "purple hearts", "sunglasses@1.5": "sunglasses x1.5",
            "sunglasses+nose+mouth": "sunglasses +\nnose + mouth", "nose+mouth": "nose + mouth",
            "eyes": "eye emojis", "grin": "grin"}


def caption(name):
    import textwrap
    if name in CAPTIONS:
        return CAPTIONS[name]
    return textwrap.fill(BY_NAME[name].label.replace(" over face", "").lower(), 16)


# ---- data helpers ----------------------------------------------------------------------------
def rows(results, model):
    return {r["name"]: r for r in results[model]["conditions"]} if model in results else {}


def val(results, model, name, metric="top1"):
    r = rows(results, model).get(name)
    return np.nan if r is None or r.get(metric) is None else r[metric]


def present(results, models, names=()):
    """Models of `models` that have results containing every condition in `names`."""
    return [m for m in models if m in results and all(n in rows(results, m) for n in names)]


class Skip(Exception):
    pass


def need(models, what):
    if not models:
        raise Skip(f"no results with {what} yet")
    return models


# ---- figures ------------------------------------------------------------------------------------
def fig_examples(cfg=None, names=None, key=None, kind="paper", ncols=None):
    """What the filters look like on one test face."""
    from . import split as split_mod
    from .data import load_image, load_records
    from .evaluate import apply_condition
    cfg = cfg or config.get()
    names = names or ["clean", "sunglasses", "grin", "sunglasses/black", "sunglasses/random",
                      "heart_red", "shape_triangle", "sunglasses@alpha0.5"]
    split = split_mod.load(cfg)
    keys, _ = split_mod.part(split, split_mod.TEST)
    key = key or keys[len(keys) // 3]
    record = load_records()[key]
    img = load_image(key)
    ncols = ncols or len(names)
    nrows = int(np.ceil(len(names) / ncols))
    w = WIDTH[kind]
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, w / ncols * nrows * 1.25), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, name in zip(axes.flat, names):
        cond = BY_NAME[name]
        out, _ = apply_condition(cond, img, record, key)
        ax.imshow(out)
        ax.set_title(caption(name), fontsize=plt.rcParams["xtick.labelsize"], loc="center")
    fig.tight_layout()
    return fig


def fig_emoji_vs_solid(results, kind="paper"):
    """Headline: an emoji vs a solid mask of exactly the same shape, and vs a random spot."""
    shapes = ["sunglasses", "nose", "mouth", "grin"]
    models = need(present(results, MAIN, ["sunglasses/black"]), "the fill controls")
    variants = ["emoji", "black", "mean", "blur", "random place"]
    fig, axes = plt.subplots(1, len(models), figsize=(WIDTH[kind], WIDTH[kind] * 0.36),
                             sharey=True, squeeze=False)
    x = np.arange(len(shapes))
    wbar = 0.8 / len(variants)
    for ax, m in zip(axes[0], models):
        for i, v in enumerate(variants):
            names = [s if v == "emoji" else (f"{s}/random" if v == "random place" else f"{s}/{v}")
                     for s in shapes]
            drops = [val(results, m, n, "top1_drop") for n in names]
            ax.bar(x + (i - (len(variants) - 1) / 2) * wbar, drops, width=wbar * 0.9,
                   color=FILL_SHADES[v], label=v)
        ax.set_xticks(x, shapes)
        ax.set_title(NAMES[m])
        ax.axhline(0, color=INK2, linewidth=0.8)
        _grid(ax)
    axes[0][0].set_ylabel("top-1 accuracy lost")
    fig.suptitle("Emoji vs a solid mask of the same shape", x=0.01, ha="left",
                 fontsize=plt.rcParams["axes.titlesize"] + 1)
    fig.tight_layout()
    _legend_below(fig, axes[0][0], title="inside the shape")
    return fig


def fig_single(results, kind="paper"):
    """Which facial feature matters most: one emoji on its own region."""
    names = [c.name for c in CONDITIONS if c.group == "single"]
    models = need(present(results, MAIN, names), "the single-emoji conditions")
    fig, ax = plt.subplots(figsize=(WIDTH[kind] * 0.6, WIDTH[kind] * 0.33))
    x = np.arange(len(names))
    wbar = 0.8 / len(models)
    for i, m in enumerate(models):
        ax.bar(x + (i - (len(models) - 1) / 2) * wbar,
               [val(results, m, n, "top1_drop") for n in names], width=wbar * 0.9,
               color=COLORS[m], label=NAMES[m],
               yerr=[val(results, m, n, "top1_ci") for n in names], error_kw={"lw": 0.6,
                                                                              "color": INK2})
    ax.set_xticks(x, [BY_NAME[n].label.replace(" over face", "").replace(" on each eye", "")
                      for n in names], rotation=20, ha="right")
    ax.set_ylabel("top-1 accuracy lost")
    ax.set_title("One emoji on its facial region")
    _grid(ax)
    fig.tight_layout()
    _legend_below(fig, ax)
    return fig


def fig_scale(results, kind="paper"):
    """How much margin a filter needs: accuracy vs emoji size."""
    sweeps = {"sunglasses": [0.75, 1.0, 1.25, 1.5], "eyes": [0.75, 1.0, 1.25, 1.5],
              "nose": [0.75, 1.0, 1.25, 1.5], "mouth": [0.75, 1.0, 1.25, 1.5],
              "grin": [0.5, 0.75, 1.0]}
    models = need(present(results, MAIN, ["sunglasses@1.5"]), "the scale sweep")
    fig, axes = plt.subplots(1, len(sweeps), figsize=(WIDTH[kind], WIDTH[kind] * 0.25),
                             sharey=True)
    for ax, (short, scales) in zip(axes, sweeps.items()):
        for m in models:
            ys = [val(results, m, short if s == 1.0 else f"{short}@{s}") for s in scales]
            ax.plot(scales, ys, marker=MARKERS[m], markersize=4, linewidth=2, color=COLORS[m],
                    label=NAMES[m])
        ax.set_title(short)
        ax.set_xlabel("emoji size (x region)")
        _grid(ax)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("top-1")
    fig.tight_layout()
    _legend_below(fig, axes[0])
    return fig


def fig_combo(results, kind="paper"):
    """Do filters add up? Observed accuracy vs what independent effects would predict.

    Prediction: clean top-1 x product of each part's `kept` rate (the share of correct faces
    a filter leaves correct), i.e. as if each filter knocked out faces independently."""
    combos = [c for c in CONDITIONS if c.group == "combo"]
    models = need(present(results, MAIN, [c.name for c in combos]), "the combo conditions")
    fig, axes = plt.subplots(1, len(models), figsize=(WIDTH[kind], WIDTH[kind] * 0.32),
                             sharey=True, squeeze=False)
    x = np.arange(len(combos))
    for ax, m in zip(axes[0], models):
        observed = [val(results, m, c.name) for c in combos]
        predicted = [val(results, m, "clean") * np.prod(
            [val(results, m, p, "kept") for p in c.name.split("+")]) for c in combos]
        ax.bar(x - 0.2, observed, 0.38, color=COLORS[m], label="observed")
        ax.bar(x + 0.2, predicted, 0.38, color="white", edgecolor=COLORS[m], hatch="///",
               linewidth=1, label="independent effects")
        ax.set_xticks(x, [c.name.replace("sunglasses", "sung.").replace("+", "\n+")
                          for c in combos], fontsize=plt.rcParams["xtick.labelsize"] - 1)
        ax.set_title(NAMES[m])
        _grid(ax)
    axes[0][0].set_ylabel("top-1")
    fig.tight_layout()
    _legend_below(fig, axes[0][0])
    return fig


def fig_placement(results, kind="paper"):
    """Does it matter that the emoji covers *that feature*? Landmark vs random spot."""
    shapes = ["sunglasses", "nose", "mouth"]
    models = need(present(results, MAIN, ["sunglasses/random"]), "the placement controls")
    fig, ax = plt.subplots(figsize=(WIDTH[kind] * 0.5, WIDTH[kind] * 0.3))
    x = np.arange(len(shapes))
    wbar = 0.8 / len(models)
    for i, m in enumerate(models):
        off = (i - (len(models) - 1) / 2) * wbar
        ax.bar(x + off, [val(results, m, s, "top1_drop") for s in shapes], wbar * 0.9,
               color=COLORS[m], label=f"{NAMES[m]}")
        ax.bar(x + off, [val(results, m, f"{s}/random", "top1_drop") for s in shapes],
               wbar * 0.9, color="white", edgecolor=INK2, hatch="..", linewidth=0.6,
               alpha=0.9)
    ax.set_xticks(x, shapes)
    ax.set_ylabel("top-1 accuracy lost")
    ax.set_title("On the feature (solid) vs random spot (dotted)")
    _grid(ax)
    fig.tight_layout()
    _legend_below(fig, ax, ncol=1)
    return fig


def fig_appearance(results, kind="paper"):
    """Colour and shape ablations side by side (same eye placement, one emoji per eye)."""
    colour_names = [f"heart_{c}" for c in HEART_COLOURS]
    shape_names = [f"shape_{s}" for s in SHAPES]
    models = need(present(results, MAIN, colour_names + shape_names), "the colour/shape ablations")
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH[kind], WIDTH[kind] * 0.34), sharey=True)
    for ax, names, labels, title in (
            (a, colour_names, HEART_COLOURS, "Heart colour (same shape)"),
            (b, shape_names, SHAPES, "Red shape (same area)")):
        x = np.arange(len(names))
        wbar = 0.8 / len(models)
        for i, m in enumerate(models):
            ax.bar(x + (i - (len(models) - 1) / 2) * wbar, [val(results, m, n) for n in names],
                   wbar * 0.9, color=COLORS[m], label=NAMES[m],
                   yerr=[val(results, m, n, "top1_ci") for n in names],
                   error_kw={"lw": 0.6, "color": INK2})
        ax.set_xticks(x, labels)
        ax.set_title(title)
        _grid(ax)
    # mark the matched coverage under the shape labels
    cov = [val(results, models[0], n, "coverage") for n in shape_names]
    b.set_xticks(np.arange(len(SHAPES)), [f"{s}\n{c:.0%} of face" for s, c in zip(SHAPES, cov)])
    a.set_ylabel("top-1")
    fig.tight_layout()
    _legend_below(fig, a)
    return fig


def fig_colour_detail(results, kind="paper"):
    """Colour ablation with the embedding view: accuracy and how far the embedding moves."""
    names = [f"heart_{c}" for c in HEART_COLOURS]
    models = need(present(results, MAIN, names), "the colour ablation")
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH[kind] * 0.75, WIDTH[kind] * 0.28))
    for ax, metric, label in ((a, "top1", "top-1"), (b, "self_sim", "similarity to own clean embedding")):
        for m in models:
            ax.plot(HEART_COLOURS, [val(results, m, n, metric) for n in names], marker=MARKERS[m],
                    linewidth=2, color=COLORS[m], label=NAMES[m])
        ax.set_ylabel(label)
        _grid(ax)
    a.set_title("Heart colour")
    fig.tight_layout()
    _legend_below(fig, a)
    return fig


def fig_opacity(results, kind="paper"):
    """Can a model see through a semi-transparent filter? 0% = no filter, 100% = solid."""
    models = need(present(results, MAIN, ["sunglasses@alpha0.5", "grin@alpha0.5"]),
                  "the opacity ablation")
    xs = [0.0] + OPACITIES + [1.0]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH[kind] * 0.75, WIDTH[kind] * 0.3), sharey=True)
    for ax, short in zip(axes, ["sunglasses", "grin"]):
        for m in models:
            ys = [val(results, m, "clean" if o == 0 else (short if o == 1 else f"{short}@alpha{o}"))
                  for o in xs]
            ax.plot([o * 100 for o in xs], ys, marker=MARKERS[m], linewidth=2, color=COLORS[m],
                    label=NAMES[m])
        ax.set_title({"sunglasses": "Sunglasses", "grin": "Grin over face"}[short])
        ax.set_xlabel("emoji opacity (%)")
        ax.set_ylim(0, 1)
        _grid(ax)
    axes[0].set_ylabel("top-1")
    fig.tight_layout()
    _legend_below(fig, axes[0])
    return fig


def fig_defense(results, kind="paper"):
    """Does training on solid masks protect against emojis? Plain vs solid-mask-trained CNN."""
    pair = need(present(results, ["custom_cnn", "custom_cnn_erase"], ["sunglasses"]),
                "both CNNs")
    if len(pair) < 2:
        raise Skip("custom_cnn_erase has no results yet (notebook 05)")
    names = ["clean", "sunglasses", "eyes", "nose", "mouth", "grin",
             "sunglasses/black", "nose/black", "mouth/black", "grin/black",
             "sunglasses+nose+mouth", "heart_red", "sunglasses@alpha0.5"]
    names = [n for n in names if n in rows(results, "custom_cnn") and n in rows(results, "custom_cnn_erase")]
    y = np.arange(len(names))[::-1]
    fig, ax = plt.subplots(figsize=(WIDTH[kind] * 0.55, 0.26 * len(names) * WIDTH[kind] / 7 + 0.8))
    a = [val(results, "custom_cnn", n) for n in names]
    b = [val(results, "custom_cnn_erase", n) for n in names]
    for yi, ai, bi in zip(y, a, b):
        ax.plot([ai, bi], [yi, yi], color=GRID, linewidth=3, zorder=1)
    ax.scatter(a, y, s=40, marker=MARKERS["custom_cnn"], color=COLORS["custom_cnn"], label=NAMES["custom_cnn"], zorder=2,
               edgecolor="white", linewidth=1.5)
    ax.scatter(b, y, s=40, marker=MARKERS["custom_cnn_erase"], color=COLORS["custom_cnn_erase"], label=NAMES["custom_cnn_erase"],
               zorder=2, edgecolor="white", linewidth=1.5)
    ax.set_yticks(y, [BY_NAME[n].label for n in names])
    ax.set_xlabel("top-1")
    ax.set_xlim(0, 1)
    ax.set_title("Training on solid masks vs emoji filters")
    _grid(ax, "x")
    fig.tight_layout()
    _legend_below(fig, ax, ncol=1)
    return fig


def fig_defense_groups(results, kind="paper"):
    """Mean top-1 drop per condition group: plain CNN vs solid-mask-trained CNN."""
    pair = present(results, ["custom_cnn", "custom_cnn_erase"])
    if len(pair) < 2:
        raise Skip("custom_cnn_erase has no results yet (notebook 05)")
    groups = [g for g in GROUPS if g not in ("baseline", "placement")]
    fig, ax = plt.subplots(figsize=(WIDTH[kind] * 0.6, WIDTH[kind] * 0.3))
    x = np.arange(len(groups))
    for i, m in enumerate(pair):
        r = pd.DataFrame(results[m]["conditions"])
        ax.bar(x + (i - 0.5) * 0.38, [r.loc[r.group == g, "top1_drop"].mean() for g in groups],
               0.36, color=COLORS[m], label=NAMES[m])
    ax.set_xticks(x, groups)
    ax.set_ylabel("mean top-1 accuracy lost")
    ax.set_title("Accuracy lost per condition group")
    _grid(ax)
    fig.tight_layout()
    _legend_below(fig, ax)
    return fig


def fig_coverage(results, kind="paper"):
    """Accuracy lost vs share of the face covered, for every emoji condition."""
    models = need(present(results, MAIN), "results")
    fig, ax = plt.subplots(figsize=(WIDTH[kind] * 0.55, WIDTH[kind] * 0.38))
    for m in models:
        r = pd.DataFrame(results[m]["conditions"])
        r = r[r.group.isin(["single", "scale", "combo", "colour", "shape"])]
        ax.scatter(r.coverage, r.top1_drop, s=30, marker=MARKERS[m], color=COLORS[m], label=NAMES[m],
                   edgecolor="white", linewidth=1.2)
        if len(r) > 2:
            k = np.polyfit(r.coverage, r.top1_drop, 1)
            xs = np.linspace(0, r.coverage.max(), 20)
            ax.plot(xs, np.polyval(k, xs), color=COLORS[m], linewidth=1, alpha=0.6)
    ax.set_xlabel("share of the face outline covered")
    ax.set_ylabel("top-1 accuracy lost")
    ax.set_title("Accuracy lost vs face covered")
    _grid(ax)
    _grid(ax, "x")
    fig.tight_layout()
    _legend_below(fig, ax, ncol=min(len(models), 2))
    return fig


def fig_heatmap(results, metric="top1", kind="paper"):
    """Every condition x model, one metric (appendix overview)."""
    models = need(present(results, MODELS), "results")
    names = [c.name for c in CONDITIONS if any(c.name in rows(results, m) for m in models)]
    data = np.array([[val(results, m, n, metric) for m in models] for n in names])
    fig, ax = plt.subplots(figsize=(WIDTH[kind] * 0.5, 0.15 * len(names) + 1.2))
    im = ax.imshow(data, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(models)), [NAMES[m] for m in models], rotation=25, ha="right")
    ax.set_yticks(range(len(names)), names, fontsize=plt.rcParams["ytick.labelsize"] - 1)
    for i in range(len(names)):
        for j in range(len(models)):
            if not np.isnan(data[i, j]):
                ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=5,
                        color="white" if data[i, j] > 0.6 else INK)
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.05, label=metric)
    ax.set_title(f"{metric} for every condition")
    fig.tight_layout()
    return fig


def fig_wrong_identity(results, kind="paper", top=10):
    """Do emojis push different people toward the same wrong identity?

    A share is only shown when it rests on enough wrong answers (>= 1% of the test images,
    at least 5); with one wrong answer the share is trivially 100%."""
    models = need([m for m in present(results, MAIN)
                   if "n_wrong" in results[m]["conditions"][0]], "wrong_top_share")
    base = models[0]
    min_wrong = max(5, round(0.01 * results[base]["n_images"]))
    # conditions that cost some model > 5 points, ranked by the mean share across models
    frames = [pd.DataFrame(results[m]["conditions"]).set_index("name") for m in models]
    for f in frames:
        f.loc[f.n_wrong < min_wrong, "wrong_top_share"] = np.nan
    drop = pd.concat([f.top1_drop for f in frames], axis=1).max(axis=1)
    share = pd.concat([f.wrong_top_share for f in frames], axis=1).mean(axis=1).dropna()
    share = share[(share.index != "clean") & (drop > 0.05)]
    names = share.sort_values(ascending=False).index[:top].tolist()
    if not names:
        raise Skip("no condition drops accuracy by more than 5 points")
    fig, ax = plt.subplots(figsize=(WIDTH[kind] * 0.6, WIDTH[kind] * 0.35))
    y = np.arange(len(names))[::-1]
    h = 0.8 / len(models)
    for i, m in enumerate(models):
        f = frames[i]
        ax.barh(y + (len(models) / 2 - i - 0.5) * h,
                [f.wrong_top_share.get(n, np.nan) for n in names], h * 0.9,
                color=COLORS[m], label=NAMES[m])
    ax.set_yticks(y, [BY_NAME[n].label for n in names])
    n_classes = results[base]["num_classes"]
    chance = 1 / (n_classes - 1)
    ax.axvline(chance, color=INK2, linestyle="--", linewidth=0.8)
    ax.text(chance, len(names) - 0.4, " if wrong answers were random", color=INK2,
            fontsize=plt.rcParams["legend.fontsize"], va="bottom")
    ax.set_xlabel("share of wrong answers going to the single most common wrong identity")
    ax.set_title("Do filters collapse faces onto one wrong person?", pad=14)
    _grid(ax, "x")
    fig.tight_layout()
    _legend_below(fig, ax)
    return fig


def fig_training(cfg=None, kind="paper"):
    """Training curves: the CNN(s) and the FaceNet cosine head."""
    cfg = cfg or config.get()
    runs = [(m, cfg.model_dir(m) / "history.json") for m in ("custom_cnn", "custom_cnn_erase")]
    runs = [(m, p) for m, p in runs if p.exists()]
    head = cfg.model_dir("facenet_cosine") / "history.json"
    if not runs and not head.exists():
        raise Skip("no training histories yet")
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH[kind] * 0.8, WIDTH[kind] * 0.28))
    for m, p in runs:
        h = json.loads(p.read_text())
        ep = np.arange(1, len(h["val_top1"]) + 1)
        a.plot(ep, h["train_top1"], color=COLORS[m], linestyle="--", linewidth=1.2,
               label=f"{NAMES[m]} train")
        a.plot(ep, h["val_top1"], color=COLORS[m], linewidth=2, label=f"{NAMES[m]} val")
    a.set(title="Group CNN", xlabel="epoch", ylabel="top-1")
    a.legend()
    _grid(a)
    if head.exists():
        h = pd.DataFrame(json.loads(head.read_text()))
        b.plot(h.epoch, h.train_top1, color=COLORS["facenet_cosine"], linestyle="--",
               linewidth=1.2, label="train")
        b.plot(h.epoch, h.val_top1, color=COLORS["facenet_cosine"], linewidth=2, label="val")
        b.set(title="FaceNet cosine head", xlabel="epoch")
        b.legend()
        _grid(b)
    fig.tight_layout()
    return fig


# ---- tables ---------------------------------------------------------------------------------------
def table_clean(results):
    """Unfiltered accuracy and verification per model."""
    out = []
    for m in MODELS:
        if m in results:
            r = rows(results, m)["clean"]
            out.append({"model": NAMES[m], "top-1": r["top1"], "top-5": r["top5"],
                        "95% CI": r["top1_ci"], "AUC": r["auc"], "TAR@1%FAR": r["tar"],
                        "test images": results[m]["n_images"]})
    return pd.DataFrame(out).set_index("model")


def table_conditions(results, metric="top1"):
    """Every condition x model (appendix)."""
    models = [m for m in MODELS if m in results]
    names = [c.name for c in CONDITIONS if any(c.name in rows(results, m) for m in models)]
    df = pd.DataFrame({NAMES[m]: [val(results, m, n, metric) for n in names] for m in models},
                      index=names)
    df.insert(0, "group", [BY_NAME[n].group for n in names])
    df.insert(1, "coverage", [val(results, models[0], n, "coverage") for n in names])
    return df


def table_ablations(results):
    """Colour / shape / opacity ablations: top-1 per model."""
    df = table_conditions(results)
    return df[df.group.isin(["colour", "shape", "opacity"])]


def table_groups(results):
    """Mean top-1 drop per condition group per model."""
    out = {}
    for m in MODELS:
        if m in results:
            r = pd.DataFrame(results[m]["conditions"])
            out[NAMES[m]] = r[r.group != "baseline"].groupby("group")["top1_drop"].mean()
    return pd.DataFrame(out)


def _save_table(df, path):
    df.to_csv(path.with_suffix(".csv"))
    try:
        path.with_suffix(".tex").write_text(df.to_latex(float_format="%.3f"))
    except Exception as e:  # pandas needs jinja2 for LaTeX
        print(f"  (no .tex for {path.name}: {e})")


# ---- drivers ----------------------------------------------------------------------------------------
def _save(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _run(jobs, out, show=False):
    out.mkdir(parents=True, exist_ok=True)
    made = []
    for name, make in jobs:
        try:
            fig = make()
        except Skip as e:
            print(f"  skipped {name}: {e}")
            continue
        if show:
            plt.show()
        _save(fig, out / name)
        made.append(name)
    print(f"saved {len(made)} figures to {out}: {made}")
    return made


def make_poster(results=None, cfg=None, show=False):
    """The 5 poster figures (large type)."""
    cfg = cfg or config.get()
    results = results or load_results(cfg)
    k = "poster"
    with style(k):
        return _run([
            ("1_examples", lambda: fig_examples(cfg, kind=k)),
            ("2_emoji_vs_solid_mask", lambda: fig_emoji_vs_solid(results, k)),
            ("3_colour_and_shape", lambda: fig_appearance(results, k)),
            ("4_solid_mask_training", lambda: fig_defense(results, k)),
            ("5_coverage", lambda: fig_coverage(results, k)),
        ], cfg.results_dir / "figures" / "poster", show)


def make_paper(results=None, cfg=None, show=False):
    """Every paper figure plus tables (CSV and LaTeX)."""
    cfg = cfg or config.get()
    results = results or load_results(cfg)
    k = "paper"
    out = cfg.results_dir / "figures" / "paper"
    with style(k):
        made = _run([
            ("fig01_examples", lambda: fig_examples(cfg, names=[
                "clean", "sunglasses", "eyes", "nose", "mouth", "grin",
                "sunglasses@1.5", "nose+mouth", "sunglasses/black", "sunglasses/blur",
                "mouth/random", "heart_purple", "shape_circle", "shape_square",
                "shape_triangle", "grin@alpha0.25", "grin@alpha0.75", "sunglasses+nose+mouth"],
                kind=k, ncols=6)),
            ("fig02_training", lambda: fig_training(cfg, k)),
            ("fig03_single_region", lambda: fig_single(results, k)),
            ("fig04_scale", lambda: fig_scale(results, k)),
            ("fig05_combinations", lambda: fig_combo(results, k)),
            ("fig06_emoji_vs_solid_mask", lambda: fig_emoji_vs_solid(results, k)),
            ("fig07_placement", lambda: fig_placement(results, k)),
            ("fig08_colour_and_shape", lambda: fig_appearance(results, k)),
            ("fig09_colour_embedding", lambda: fig_colour_detail(results, k)),
            ("fig10_opacity", lambda: fig_opacity(results, k)),
            ("fig11_solid_mask_training", lambda: fig_defense(results, k)),
            ("fig12_solid_mask_training_groups", lambda: fig_defense_groups(results, k)),
            ("fig13_coverage", lambda: fig_coverage(results, k)),
            ("fig14_wrong_identity", lambda: fig_wrong_identity(results, k)),
            ("figA1_heatmap_top1", lambda: fig_heatmap(results, "top1", k)),
            ("figA2_heatmap_auc", lambda: fig_heatmap(results, "auc", k)),
        ], out, show)
    tables = out / "tables"
    tables.mkdir(exist_ok=True)
    if results:
        _save_table(table_clean(results), tables / "table1_clean_accuracy")
        _save_table(table_groups(results), tables / "table2_mean_drop_per_group")
        _save_table(table_ablations(results), tables / "table3_ablations")
        _save_table(table_conditions(results), tables / "tableA1_all_conditions_top1")
        _save_table(table_conditions(results, "auc"), tables / "tableA2_all_conditions_auc")
        print(f"saved tables to {tables}")
    return made
