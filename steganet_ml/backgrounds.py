"""Fast procedural enterprise UI patches generated entirely on the target device.

These are randomized layout/text-stroke approximations, not rendered fonts or
screenshots. No Pillow/OpenCV/NumPy work or disk IO occurs in the batch path.
"""

from __future__ import annotations

import torch
from torch import Tensor


def generate_ui_batch(
    batch_size: int,
    height: int = 256,
    width: int = 256,
    theme: str = "mixed",
    device: torch.device | str = torch.device("cpu"),
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Return diverse float32 BCHW RGB UI patches bounded by [0,1].

    A mixed batch of two or more always contains both themes, with shuffled
    order. A generator on the chosen device provides reproducible sampling.
    The function does not change process-wide thread counts or random seeds.
    """
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (batch_size, height, width)):
        raise TypeError("batch size and dimensions must be integers")
    if batch_size < 1 or min(height, width) < 8:
        raise ValueError("batch_size must be positive; height and width must be at least 8")
    if theme not in {"light", "dark", "mixed"}:
        raise ValueError("theme must be light, dark, or mixed")
    device = torch.device(device)
    b = batch_size

    def rand(low: float = 0, high: float = 1, channels: int = 1) -> Tensor:
        return low + (high - low) * torch.rand((b, channels, 1, 1), device=device, generator=generator)

    if theme == "mixed":
        if b == 1:
            dark = rand() < 0.5
        else:
            order = torch.randperm(b, device=device, generator=generator)
            dark = ((torch.arange(b, device=device) % 2)[order] == 1).view(b, 1, 1, 1)
    else:
        dark = torch.full((b, 1, 1, 1), theme == "dark", device=device, dtype=torch.bool)
    y = torch.arange(height, device=device, dtype=torch.float32).view(1, 1, height, 1)
    x = torch.arange(width, device=device, dtype=torch.float32).view(1, 1, 1, width)
    yn, xn = y / height, x / width
    background = torch.where(dark, rand(0.025, 0.10), rand(0.88, 0.96))
    panel = torch.where(dark, rand(0.10, 0.19), rand(0.96, 1.0))
    foreground = torch.where(dark, rand(0.70, 0.96), rand(0.06, 0.25))
    border = torch.where(dark, rand(0.22, 0.34), rand(0.68, 0.84))
    tint = rand(-0.012, 0.012, 3)
    image = (background + tint + rand(-0.012, 0.012) * xn + rand(-0.012, 0.012) * yn).expand(b, 3, height, width)

    def paint(mask: Tensor, color: Tensor) -> None:
        nonlocal image
        image = torch.where(mask, color, image)

    header = rand(0.065, 0.12)
    sidebar = rand(0.10, 0.23)
    paint(yn < header, rand(0.04, 0.16, 3))
    paint((xn < sidebar) & (yn >= header), panel + tint)
    # Summary cards vary in position and height, rather than being one fixed UI.
    cards_bottom = rand(0.26, 0.34)
    for column in range(3):
        left = sidebar + 0.025 + (1 - sidebar - 0.05) * column / 3
        right = left + (1 - sidebar - 0.08) / 3
        mask = (xn > left) & (xn < right) & (yn > header + 0.025) & (yn < cards_bottom)
        paint(mask, panel + tint)
        paint(mask & (yn > header + 0.055) & (yn < header + 0.065) & (xn < left + 0.12), foreground)
        paint(mask & (yn > header + 0.10) & (yn < header + 0.13) & (xn < left + rand(0.08, 0.16)), foreground)

    chart_top, chart_bottom = cards_bottom + 0.025, rand(0.55, 0.64)
    content = (xn > sidebar + 0.025) & (xn < 0.97)
    chart = content & (yn > chart_top) & (yn < chart_bottom)
    paint(chart, panel + tint)
    accent = rand(0.20, 0.80, 3)
    bar_width = rand(0.035, 0.07) * width
    bar_index = torch.floor(x / bar_width)
    bar_height = 0.025 + 0.16 * torch.frac(torch.sin(bar_index * rand(1.1, 4.5) + rand(0, 6)) * 43758.5453)
    bars = chart & (yn > chart_bottom - bar_height) & (torch.remainder(x, bar_width) < bar_width * 0.65)
    paint(bars, accent * (0.72 + 0.28 * yn))
    curve = chart_top + (chart_bottom - chart_top) * (0.50 + 0.25 * torch.sin(xn * rand(9, 20) + rand(0, 6)))
    paint(chart & ((yn - curve).abs() < 1.0 / height), 1 - accent * 0.65)

    # Tables/spreadsheets, alternating rows, and high-contrast cell boundaries.
    table = content & (yn >= chart_bottom + 0.025) & (yn < 0.98)
    paint(table, panel + tint)
    row_pitch, column_pitch = rand(11, 22), rand(30, 70)
    row = torch.floor(y / row_pitch)
    paint(table & (torch.remainder(row, 2) == 0), panel - torch.where(dark, 0.015, 0.025) + tint)
    grid = (torch.remainder(y, row_pitch) < 1) | (torch.remainder(x, column_pitch) < 1)
    paint(table & grid, border)

    # Pseudo glyphs: short horizontal strokes and vertical stems, separated
    # into random word lengths. This creates text-like high-frequency edges.
    char_pitch = rand(4, 8)
    gx = torch.remainder(x, char_pitch)
    gy = torch.remainder(y, row_pitch)
    char_index = torch.floor(x / char_pitch)
    word_gate = torch.remainder(char_index + row * 3, rand(5, 12).floor()) > 1
    horizontal = ((gy > 3) & (gy < 4.2)) | ((gy > 5.5) & (gy < 6.6)) | ((gy > 8) & (gy < 9.1))
    vertical = (gx > 0.8) & (gx < 1.8) & (gy > 3) & (gy < 9)
    glyph = ((horizontal & (gx > 0.8) & (gx < char_pitch - 1)) | vertical) & word_gate
    paint(table & glyph, foreground)
    nav_text = (xn > 0.015) & (xn < sidebar - 0.015) & (yn > header + 0.04)
    paint(nav_text & glyph & (torch.remainder(row, 2) == 0), foreground)
    # Sparse colored status/code tokens add opponent-channel variation.
    paint(table & glyph & (torch.remainder(char_index + row, 17) < 2), accent)
    return image.clamp(0, 1).contiguous()
