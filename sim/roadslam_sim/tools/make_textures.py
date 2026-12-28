#!/usr/bin/env python3
"""生成 Gazebo 走廊世界所需的贴图（无需联网、可重复生成）。

用法（任意装了 Pillow 的 Python）：
    python3 tools/make_textures.py
默认输出到 ../materials/textures/。
"""
from __future__ import annotations

import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).resolve().parent.parent / "materials" / "textures"
SIZE = 512


def _font(size: int):
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:  # noqa: BLE001
            continue
    return ImageFont.load_default()


def _noise(image: Image.Image, amount: int = 12) -> Image.Image:
    pixels = image.load()
    width, height = image.size
    for y in range(height):
        for x in range(width):
            shift = random.randint(-amount, amount)
            r, g, b = pixels[x, y][:3]
            pixels[x, y] = (max(0, min(255, r + shift)),
                            max(0, min(255, g + shift)),
                            max(0, min(255, b + shift)))
    return image


def wall_texture() -> Image.Image:
    image = Image.new("RGB", (SIZE, SIZE), (226, 222, 210))
    draw = ImageDraw.Draw(image)
    rows, cols = 16, 8
    brick_h = SIZE // rows
    brick_w = SIZE // cols
    for row in range(rows):
        offset = (brick_w // 2) if row % 2 else 0
        for col in range(-1, cols + 1):
            x0 = col * brick_w + offset
            y0 = row * brick_h
            shade = random.randint(-10, 8)
            color = (222 + shade, 214 + shade, 198 + shade)
            draw.rectangle([x0 + 2, y0 + 2, x0 + brick_w - 2, y0 + brick_h - 2], fill=color)
    for y in range(0, SIZE, brick_h):
        draw.line([(0, y), (SIZE, y)], fill=(196, 190, 176), width=3)
    # 竖向污渍
    for _ in range(14):
        x = random.randint(0, SIZE)
        length = random.randint(40, 200)
        y = random.randint(0, SIZE - length)
        draw.line([(x, y), (x + random.randint(-4, 4), y + length)],
                  fill=(205, 198, 182), width=random.randint(1, 3))
    image = image.filter(ImageFilter.GaussianBlur(0.6))
    return _noise(image, 6)


def floor_texture() -> Image.Image:
    image = Image.new("RGB", (SIZE, SIZE), (150, 148, 140))
    draw = ImageDraw.Draw(image)
    tiles = 4
    step = SIZE // tiles
    for ty in range(tiles):
        for tx in range(tiles):
            base = random.randint(-8, 8)
            color = (158 + base, 156 + base, 148 + base)
            draw.rectangle([tx * step + 3, ty * step + 3,
                            (tx + 1) * step - 3, (ty + 1) * step - 3], fill=color)
            for _ in range(260):
                px = random.randint(tx * step + 4, (tx + 1) * step - 5)
                py = random.randint(ty * step + 4, (ty + 1) * step - 5)
                speck = random.randint(-18, 18)
                draw.point((px, py), fill=(color[0] + speck, color[1] + speck, color[2] + speck))
    for i in range(0, SIZE + 1, step):
        draw.line([(0, i), (SIZE, i)], fill=(110, 108, 102), width=4)
        draw.line([(i, 0), (i, SIZE)], fill=(110, 108, 102), width=4)
    return _noise(image, 5)


def door_texture() -> Image.Image:
    image = Image.new("RGB", (256, 512), (122, 82, 52))
    draw = ImageDraw.Draw(image)
    for x in range(0, 256, 32):
        shade = random.randint(-12, 12)
        draw.rectangle([x + 2, 0, x + 30, 512], fill=(120 + shade, 82 + shade, 54 + shade))
        draw.line([(x, 0), (x, 512)], fill=(88, 58, 36), width=2)
    draw.rectangle([180, 230, 200, 268], fill=(210, 200, 170))
    draw.rectangle([180, 230, 200, 268], outline=(150, 140, 110), width=3)
    draw.rectangle([16, 460, 240, 500], fill=(96, 96, 100))
    image = image.filter(ImageFilter.GaussianBlur(0.5))
    return _noise(image, 5)


def poster_texture(style: int) -> Image.Image:
    palettes = [
        ((232, 88, 64), (255, 214, 90), (40, 32, 30)),
        ((32, 118, 160), (236, 246, 255), (12, 34, 52)),
        ((34, 150, 108), (240, 255, 236), (12, 48, 34)),
    ]
    back, accent, ink = palettes[style % len(palettes)]
    image = Image.new("RGB", (256, 384), back)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, 255, 90], fill=accent)
    draw.text((18, 18), ["SLAM", "LAB 302", "MAP"][style % 3], font=_font(52), fill=ink)
    for i in range(3):
        draw.rectangle([24, 130 + i * 60, 232, 172 + i * 60],
                       fill=accent if i % 2 else back,
                       outline=ink, width=3)
    draw.ellipse([70, 300, 186, 372], fill=accent, outline=ink, width=4)
    draw.line([(30, 336), (226, 336)], fill=ink, width=6)
    return _noise(image, 4)


def wood_texture() -> Image.Image:
    image = Image.new("RGB", (256, 256), (150, 106, 66))
    draw = ImageDraw.Draw(image)
    for i in range(0, 256, 6):
        shade = random.randint(-14, 14)
        draw.line([(i, 0), (i + random.randint(-3, 3), 256)],
                  fill=(150 + shade, 106 + shade, 66 + shade), width=random.randint(1, 3))
    return _noise(image, 4)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    random.seed(20261203)
    wall_texture().save(OUT / "corridor_wall.png")
    floor_texture().save(OUT / "corridor_floor.png")
    door_texture().save(OUT / "door.png")
    wood_texture().save(OUT / "wood.png")
    for index, name in enumerate(("poster_a.png", "poster_b.png", "poster_c.png")):
        poster_texture(index).save(OUT / name)
    print(f"已生成 {len(list(OUT.glob('*.png')))} 张贴图 → {OUT}")


if __name__ == "__main__":
    main()
