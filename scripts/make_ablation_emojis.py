"""Render the ablation-study emojis from macOS's Apple Color Emoji font (run on a Mac).

    python scripts/make_ablation_emojis.py

Writes 160x160 RGBA PNGs to assets/emoji_apple/ (same size and style as the existing ones).
The PNGs are committed, so teammates and Colab never need to run this.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/Apple Color Emoji.ttc"
OUT = Path(__file__).resolve().parent.parent / "assets" / "emoji_apple"
SIZE = 160  # the font's native bitmap size

EMOJIS = {
    # colour study: same heart, different colour (one on each eye)
    "eyes_each_heart_red": "❤️",
    "eyes_each_heart_purple": "\U0001F49C",
    "eyes_each_heart_blue": "\U0001F499",
    "eyes_each_heart_black": "\U0001F5A4",
    # shape study: same red, different shape
    "eyes_each_circle_red": "\U0001F534",
    "eyes_each_square_red": "\U0001F7E5",
    "eyes_each_triangle_red": "\U0001F53A",
}


def render(char):
    font = ImageFont.truetype(FONT, SIZE)
    canvas = Image.new("RGBA", (SIZE * 2, SIZE * 2), (0, 0, 0, 0))
    ImageDraw.Draw(canvas).text((SIZE // 2, SIZE // 2), char, font=font, embedded_color=True)
    box = canvas.getchannel("A").getbbox()
    glyph = canvas.crop(box)
    # centre the glyph on a SIZE x SIZE canvas, scaled to fit, like the existing assets
    glyph.thumbnail((SIZE, SIZE), Image.LANCZOS)
    out = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    out.paste(glyph, ((SIZE - glyph.width) // 2, (SIZE - glyph.height) // 2), glyph)
    return out


if __name__ == "__main__":
    for name, char in EMOJIS.items():
        im = render(char)
        im.save(OUT / f"{name}.png")
        fill = (np.asarray(im)[..., 3] > 127).mean()
        print(f"{name:26s} {im.size}  covers {fill:.0%} of its square")
