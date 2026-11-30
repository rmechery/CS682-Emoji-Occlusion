"""The test suite: every way a test image is modified before it is shown to a model.

Each condition is applied to the original 250x250 image using the saved landmark boxes, then
the image is resized / cropped for the model. Groups:

  baseline   the untouched image
  single     one Apple emoji on its own region, emoji exactly as large as the region
  scale      the same emojis smaller and larger (how much margin does a filter need?)
  combo      several emojis at once
  fill       control: same silhouette, but black / the image's mean colour / blurred pixels
             (is it the missing pixels that hurt, or the emoji's bright new content?)
  placement  control: same emoji and size at a random spot (does covering *that feature*
             matter, or would any sticker of that size do the same damage?)

Ablation groups (notebook 05):

  colour     a heart on each eye in red / purple / blue / black: same shape, only the colour
             changes (black links to the solid "black" fill control)
  shape      a red heart / circle / square / triangle on each eye, each scaled so it covers
             the same area as the heart: only the shape changes
  opacity    sunglasses and the grin emoji at 25 / 50 / 75% opacity (100% = `single`):
             can a model see the face through a see-through filter?
"""
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .occlude import Layer, load_emoji

GROUPS = {
    "baseline": "No filter",
    "single": "One emoji on its region",
    "scale": "Emoji size sweep",
    "combo": "Several emojis",
    "fill": "Control: same shape, other content",
    "placement": "Control: same emoji, random place",
    "colour": "Ablation: heart colour",
    "shape": "Ablation: shape at equal area",
    "opacity": "Ablation: emoji opacity",
}
CORE_GROUPS = ["baseline", "single", "scale", "combo", "fill", "placement"]
ABLATION_GROUPS = ["colour", "shape", "opacity"]


@dataclass(frozen=True)
class Condition:
    name: str
    group: str
    label: str
    layers: tuple = field(default_factory=tuple)
    fill: str = "emoji"
    placement: str = "landmark"
    opacity: float = 1.0


# short name -> (region, emoji file stem)
EMOJIS = {
    "sunglasses": ("eyes", "eyes_sunglasses"),
    "eyes": ("eyes_each", "eyes_each_eyes"),
    "nose": ("nose", "nose_nose"),
    "mouth": ("mouth", "mouth_mouth"),
    "tongue": ("mouth", "mouth_tongue"),
    "grin": ("face", "face_grin"),
    "exploding": ("face", "face_exploding"),
    # ablation emojis (one on each eye)
    "heart_red": ("eyes_each", "eyes_each_heart_red"),
    "heart_purple": ("eyes_each", "eyes_each_heart_purple"),
    "heart_blue": ("eyes_each", "eyes_each_heart_blue"),
    "heart_black": ("eyes_each", "eyes_each_heart_black"),
    "circle_red": ("eyes_each", "eyes_each_circle_red"),
    "square_red": ("eyes_each", "eyes_each_square_red"),
    "triangle_red": ("eyes_each", "eyes_each_triangle_red"),
}
CORE_EMOJIS = ["sunglasses", "eyes", "nose", "mouth", "tongue", "grin", "exploding"]
HEART_COLOURS = ["red", "purple", "blue", "black"]
SHAPES = ["heart", "circle", "square", "triangle"]
OPACITIES = [0.25, 0.5, 0.75]
PRETTY = {"sunglasses": "Sunglasses", "eyes": "Eyes on each eye", "nose": "Nose",
          "mouth": "Mouth", "tongue": "Tongue", "grin": "Grin over face",
          "exploding": "Exploding head over face",
          **{f"heart_{c}": f"{c.title()} heart on each eye" for c in HEART_COLOURS},
          "circle_red": "Red circle on each eye", "square_red": "Red square on each eye",
          "triangle_red": "Red triangle on each eye"}


def layer(short, scale=1.0):
    region, emoji = EMOJIS[short]
    return Layer(region, emoji, scale)


@lru_cache(maxsize=None)
def fill_fraction(short):
    """Share of the emoji's square its opaque pixels cover (alpha > 127)."""
    return float((np.asarray(load_emoji(EMOJIS[short][1]))[..., 3] > 127).mean())


def equal_area_scale(short, reference="heart_red"):
    """Scale at which `short` covers the same area as `reference` at scale 1."""
    return round((fill_fraction(reference) / fill_fraction(short)) ** 0.5, 3)


def build_conditions():
    out = [Condition("clean", "baseline", "No filter")]
    for short in CORE_EMOJIS:
        out.append(Condition(short, "single", PRETTY[short], (layer(short),)))
    for short, scales in (("sunglasses", (0.75, 1.25, 1.5)), ("eyes", (0.75, 1.25, 1.5)),
                          ("nose", (0.75, 1.25, 1.5)), ("mouth", (0.75, 1.25, 1.5)),
                          ("grin", (0.5, 0.75))):
        for s in scales:
            out.append(Condition(f"{short}@{s}", "scale", f"{PRETTY[short]} x{s}",
                                 (layer(short, s),)))
    for parts in (("sunglasses", "mouth"), ("sunglasses", "nose"), ("nose", "mouth"),
                  ("sunglasses", "nose", "mouth"), ("eyes", "nose", "mouth")):
        out.append(Condition("+".join(parts), "combo",
                             " + ".join(PRETTY[p].split(" ")[0] for p in parts),
                             tuple(layer(p) for p in parts)))
    for short in ("sunglasses", "nose", "mouth", "grin"):
        for fill in ("black", "mean", "blur"):
            out.append(Condition(f"{short}/{fill}", "fill",
                                 f"{PRETTY[short]} shape, {fill}", (layer(short),), fill=fill))
    for short in ("sunglasses", "nose", "mouth"):
        out.append(Condition(f"{short}/random", "placement",
                             f"{PRETTY[short]}, random place", (layer(short),),
                             placement="random"))
    # ---- ablations ----
    for c in HEART_COLOURS:
        out.append(Condition(f"heart_{c}", "colour", f"{c.title()} hearts",
                             (layer(f"heart_{c}"),)))
    for shape in SHAPES:
        short = f"{shape}_red"
        out.append(Condition(f"shape_{shape}", "shape", f"{shape.title()} (equal area)",
                             (layer(short, equal_area_scale(short)),)))
    for short in ("sunglasses", "grin"):
        for o in OPACITIES:
            out.append(Condition(f"{short}@alpha{o}", "opacity",
                                 f"{PRETTY[short]}, {int(o * 100)}% opaque", (layer(short),),
                                 opacity=o))
    return out


CONDITIONS = build_conditions()
BY_NAME = {c.name: c for c in CONDITIONS}


def select(groups=None):
    """Conditions of the given groups; "baseline" is always included (drops need it).

    groups=None: the core suite (the 42 conditions); "all": core + ablations."""
    if not groups:
        groups = CORE_GROUPS
    elif groups == "all":
        return list(CONDITIONS)
    return [c for c in CONDITIONS if c.group == "baseline" or c.group in groups]
