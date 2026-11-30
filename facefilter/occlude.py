"""Place emoji "filters" on saved face/feature coordinates (targeted erasure).

Apply this to the original 250x250 image *before* any resize/crop; coordinates are
normalized, so any image size works.

    occ = EmojiOccluder(coords, region="eyes", emoji="eyes_sunglasses")
    occluded = occ(pil_image, "0000045/0000045_001.jpg")

    # several emojis at once, or a control (same footprint, different content / place)
    layers = [Layer("eyes", "eyes_sunglasses"), Layer("mouth", "mouth_mouth")]
    occluded, coverage = occlude(pil_image, record, layers, fill="black")

Emojis are assets/emoji_apple/<region>_<name>.png (e.g. eyes_sunglasses.png,
eyes_each_eyes.png), so each region has its own emojis.
"""
import zlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .config import ASSETS

EMOJI_SETS = ["emoji_apple"]
DEFAULT_SET = "emoji_apple"
DEFAULT_SCALE = 1.0
DEFAULT_MODE = "square"
# "eyes_each" puts one emoji on each eye; the rest cover a single region box.
REGIONS = ["face", "eyes", "eyes_each", "left_eye", "right_eye", "nose", "mouth"]
MODES = ["square", "stretch"]
# What goes inside the emoji's silhouette. Everything but "emoji" is a control that keeps
# the covered pixels identical and changes only what replaces them.
FILLS = ["emoji", "black", "mean", "blur"]
# Where the silhouette goes: on the feature, or (control) the same size somewhere random.
PLACEMENTS = ["landmark", "random"]
# Regions with no emojis of their own borrow from another region's files.
EMOJI_REGION = {"left_eye": "eyes_each", "right_eye": "eyes_each"}


@dataclass(frozen=True)
class Layer:
    """One emoji on one region."""
    region: str
    emoji: str
    scale: float = DEFAULT_SCALE
    mode: str = DEFAULT_MODE


def emoji_region(name):
    """Region prefix of an emoji file stem ("eyes_each_eyes" -> "eyes_each"), or None."""
    # Longest prefix first so "eyes_each_..." doesn't match "eyes".
    for region in sorted(REGIONS, key=len, reverse=True):
        if name.startswith(region + "_"):
            return region
    return None


def list_emojis(emoji_set=DEFAULT_SET, region=None):
    """Emoji names in a set; with `region`, only that region's emojis (all if it has none)."""
    names = sorted(p.stem for p in (ASSETS / emoji_set).glob("*.png"))
    if region is None:
        return names
    matching = [n for n in names if emoji_region(n) == EMOJI_REGION.get(region, region)]
    return matching or names


@lru_cache(maxsize=None)
def load_emoji(name, emoji_set=DEFAULT_SET):
    return Image.open(ASSETS / emoji_set / f"{name}.png").convert("RGBA")


@lru_cache(maxsize=512)
def _sized_emoji(name, emoji_set, w, h):
    return load_emoji(name, emoji_set).resize((w, h), Image.LANCZOS)


def placements(record, region, scale=1.0, mode="square"):
    """Pixel boxes [x0, y0, x1, y1] where emojis go for `region` of one image record.

    scale  -- multiplier on the tight landmark box (1.0 = exactly the feature, 1.3 = 30% margin)
    mode   -- "square": square emoji, side = scale * longest side of the box (keeps emoji shape)
              "stretch": emoji stretched to scale * box (e.g. a bar over both eyes)
    """
    w, h = record["width"], record["height"]
    names = ["left_eye", "right_eye"] if region == "eyes_each" else [region]
    boxes = []
    for name in names:
        x0, y0, x1, y1 = record["regions"][name]
        cx, cy = (x0 + x1) / 2 * w, (y0 + y1) / 2 * h
        bw, bh = (x1 - x0) * w * scale, (y1 - y0) * h * scale
        if mode == "square":
            bw = bh = max(bw, bh)
        boxes.append([round(cx - bw / 2), round(cy - bh / 2),
                      round(cx + bw / 2), round(cy + bh / 2)])
    return boxes


def face_mask(record):
    """Boolean HxW mask of the face oval."""
    w, h = record["width"], record["height"]
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).polygon([(x * w, y * h) for x, y in record["face_oval"]], fill=1)
    return np.asarray(mask, dtype=bool)


def occlude(img, record, layers, fill="emoji", placement="landmark", seed=0,
            emoji_set=DEFAULT_SET, opacity=1.0):
    """Return (occluded image, fraction of the face oval covered).

    layers     -- list of Layer; later layers are drawn on top
    fill       -- "emoji", or a control with the same silhouette: "black", "mean" (the
                  image's mean colour) or "blur" (the covered pixels, heavily blurred)
    placement  -- "landmark" (on the feature) or "random" (control: same size, random spot;
                  deterministic given `seed`)
    opacity    0-1: how opaque the emojis are (1 = solid, as pasted). Coverage counts the
               footprint, so it does not depend on opacity. Only used with fill="emoji".
    Images with no detected face are returned unchanged with coverage None.
    """
    if not record["detected"]:
        return img, None
    base = img.convert("RGBA")
    if base.size != (record["width"], record["height"]):
        # Coordinates are normalized, so rescale the record to this image size.
        record = {**record, "width": base.width, "height": base.height}
    rng = np.random.default_rng(seed) if placement == "random" else None
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    for spec in layers:
        for x0, y0, x1, y1 in placements(record, spec.region, spec.scale, spec.mode):
            bw, bh = x1 - x0, y1 - y0
            if bw < 1 or bh < 1:
                continue
            if rng is not None:
                x0 = int(rng.integers(0, max(base.width - bw, 0) + 1))
                y0 = int(rng.integers(0, max(base.height - bh, 0) + 1))
            sized = _sized_emoji(spec.emoji, emoji_set, bw, bh)
            layer.paste(sized, (x0, y0), sized)  # paste clips emojis that run off the image
    alpha = layer.getchannel("A")
    if fill == "emoji":
        if opacity < 1:
            layer.putalpha(alpha.point(lambda a: round(a * opacity)))
        out = Image.alpha_composite(base, layer)
    else:
        rgb = base.convert("RGB")
        if fill == "black":
            content = Image.new("RGB", base.size, (0, 0, 0))
        elif fill == "mean":
            mean = tuple(int(v) for v in np.asarray(rgb).reshape(-1, 3).mean(0))
            content = Image.new("RGB", base.size, mean)
        elif fill == "blur":
            content = rgb.filter(ImageFilter.GaussianBlur(base.width / 12))
        else:
            raise ValueError(f"fill must be one of {FILLS}")
        out = Image.composite(content, rgb, alpha.point(lambda a: 255 if a > 127 else 0))
    covered = np.asarray(alpha) > 0
    face = face_mask(record)
    return out.convert(img.mode), float((covered & face).sum() / max(face.sum(), 1))


def key_seed(key):
    """Stable per-image seed (Python's hash() changes between runs)."""
    return zlib.crc32(key.encode())


class EmojiOccluder:
    """One emoji on one region, looked up by image key (convenience wrapper over occlude)."""

    def __init__(self, coords, region="eyes", emoji="eyes_sunglasses", scale=DEFAULT_SCALE,
                 mode=DEFAULT_MODE, emoji_set=DEFAULT_SET):
        if region not in REGIONS:
            raise ValueError(f"region must be one of {REGIONS}")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.images = coords["images"] if "images" in coords else coords
        self.layers = [Layer(region, emoji, scale, mode)]
        self.emoji_set = emoji_set

    def __call__(self, img, key, return_coverage=False):
        out, coverage = occlude(img, self.images[key], self.layers, emoji_set=self.emoji_set)
        return (out, coverage) if return_coverage else out


BOX_COLORS = {"face": "lime", "left_eye": "cyan", "right_eye": "magenta", "nose": "yellow",
              "mouth": "red"}


def draw_boxes(img, record):
    """Draw the face oval, region boxes and face centre on a copy of `img`."""
    img = img.convert("RGB")
    d = ImageDraw.Draw(img)
    w, h = img.size
    if record["detected"]:
        d.polygon([(x * w, y * h) for x, y in record["face_oval"]], outline="white")
        for name, color in BOX_COLORS.items():
            x0, y0, x1, y1 = record["regions"][name]
            d.rectangle([x0 * w, y0 * h, x1 * w, y1 * h], outline=color, width=2)
        cx, cy = record["face"]["center"]
        d.ellipse([cx * w - 3, cy * h - 3, cx * w + 3, cy * h + 3], fill="lime")
    return img
