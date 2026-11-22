"""PIL-drawn overlay panels (MuJoCo's own overlay font does not scale on high-DPI screens)."""

from __future__ import annotations

import math
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = (22, 24, 28)
LABEL = (150, 160, 175)
VALUE = (240, 240, 240)
KEY = (110, 200, 255)
DESC = (175, 180, 190)
GRID = (60, 66, 76)
GREEN, RED, YELLOW, GREY = (130, 220, 130), (255, 110, 100), (255, 210, 90), (150, 150, 150)


def auto_font_size() -> int:
    """~15 px at 96 dpi, scaled by the desktop's Xft.dpi."""
    dpi = 96.0
    try:
        out = subprocess.run(["xrdb", "-query"], capture_output=True, text=True, timeout=2, check=False).stdout
        for line in out.splitlines():
            if line.startswith("Xft.dpi:"):
                dpi = float(line.split(":", 1)[1])
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return max(12, round(15 * dpi / 96))


def fmt(v: float | None, spec: str = ".3f") -> str:
    """A number for a panel; '-' when unavailable."""
    return "-" if v is None or math.isnan(v) else format(v, spec)


def rgb255(c) -> tuple[int, int, int]:
    return tuple(int(round(255 * min(max(v, 0.0), 1.0))) for v in c[:3])


class Panels:
    def __init__(self, size: int):
        self.size = size
        self.pad = max(6, size // 2)
        self.gap = max(4, size // 4)
        self.font = self.font_of(size)
        self._cache: dict[tuple, np.ndarray] = {}

    @staticmethod
    def font_of(size: int):
        for name in ("DejaVuSansMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"):
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                pass
        return ImageFont.load_default(size=size)

    def _w(self, t: str, f=None) -> int:
        return (f or self.font).getbbox(t)[2] if t else 0

    def _line_h(self) -> int:
        a, d = self.font.getmetrics()
        return a + d + self.gap

    def _cached(self, key, fn) -> np.ndarray:
        img = self._cache.get(key)
        if img is None:
            if len(self._cache) > 512:
                self._cache.clear()
            img = self._cache[key] = fn()
        return img

    def rows(self, rows: list[tuple]) -> np.ndarray:
        """(label, value[, colour]) rows; a row with an empty value is a heading."""

        def draw():
            lh = self._line_h()
            wl = max(self._w(r[0]) for r in rows)
            wv = max(self._w(r[1]) for r in rows)
            col = self.size if wv else 0
            im = Image.new("RGB", (2 * self.pad + wl + col + wv, 2 * self.pad + len(rows) * lh - self.gap), BG)
            d = ImageDraw.Draw(im)
            for i, r in enumerate(rows):
                y = self.pad + i * lh
                d.text((self.pad, y), r[0], font=self.font, fill=LABEL if r[1] else VALUE)
                if r[1]:
                    d.text((self.pad + wl + col, y), r[1], font=self.font, fill=r[2] if len(r) > 2 else VALUE)
            return np.asarray(im)

        return self._cached(("rows", tuple(rows)), draw)

    def table(self, header: list[str], rows: list[tuple[tuple, list[tuple[str, tuple]]]]) -> np.ndarray:
        """Header + rows of (row colour swatch, [(text, colour), ...])."""

        def draw():
            lh = self._line_h()
            ncol = len(header)
            sw = self.size  # colour swatch
            widths = [max([self._w(header[c])] + [self._w(r[1][c][0]) for r in rows]) for c in range(ncol)]
            sep = self.size
            W = 2 * self.pad + sw + sep // 2 + sum(widths) + sep * (ncol - 1)
            H = 2 * self.pad + (len(rows) + 1) * lh - self.gap
            im = Image.new("RGB", (W, H), BG)
            d = ImageDraw.Draw(im)
            x0 = self.pad + sw + sep // 2
            x = x0
            for c in range(ncol):
                d.text((x, self.pad), header[c], font=self.font, fill=LABEL)
                x += widths[c] + sep
            for i, (swatch, cells) in enumerate(rows):
                y = self.pad + (i + 1) * lh
                a, _ = self.font.getmetrics()
                d.rectangle((self.pad, y + a // 6, self.pad + sw - 2, y + a), fill=swatch)
                x = x0
                for c, (t, colr) in enumerate(cells):
                    d.text((x, y), t, font=self.font, fill=colr)
                    x += widths[c] + sep
            return np.asarray(im)

        return self._cached(("table", tuple(header), tuple((s, tuple(c)) for s, c in rows)), draw)

    def keys(self, grid: list[list[tuple[str, str]]]) -> np.ndarray:
        def draw():
            f = self.font
            lh = self._line_h()
            ncol = max(len(r) for r in grid)
            wk = [max((self._w(r[c][0]) for r in grid if c < len(r)), default=0) for c in range(ncol)]
            wd = [max((self._w(r[c][1]) for r in grid if c < len(r)), default=0) for c in range(ncol)]
            inner, outer = self.size // 2, 2 * self.size
            xs, x = [], self.pad
            for c in range(ncol):
                xs.append(x)
                x += wk[c] + inner + wd[c] + outer
            im = Image.new("RGB", (x - outer + self.pad, 2 * self.pad + len(grid) * lh - self.gap), BG)
            d = ImageDraw.Draw(im)
            for i, row in enumerate(grid):
                for c, (k, t) in enumerate(row):
                    d.text((xs[c], self.pad + i * lh), k, font=f, fill=KEY)
                    d.text((xs[c] + wk[c] + inner, self.pad + i * lh), t, font=f, fill=DESC)
            return np.asarray(im)

        return self._cached(("keys", tuple(tuple(r) for r in grid)), draw)

    def plots(self, panels: list[tuple[str, list[tuple[np.ndarray, tuple]], tuple[float, float]]], width: int, height: int, cols: int = 1) -> np.ndarray:
        """Small multiples: (title, [(values oldest->newest, rgb), ...], (lo, hi)); one line per agent."""
        im = Image.new("RGB", (width, height), BG)
        d = ImageDraw.Draw(im)
        rows = (len(panels) + cols - 1) // cols
        cw, ch = width // cols, height // max(rows, 1)
        ft = self.font_of(max(10, round(self.size * 0.8)))
        fs = self.font_of(max(9, round(self.size * 0.6)))
        at, dt_ = ft.getmetrics()
        lw = max(1, self.size // 10)
        p = max(4, self.size // 4)
        for n, (title, lines, (lo, hi)) in enumerate(panels):
            x0, y0 = (n % cols) * cw, (n // cols) * ch
            d.rectangle((x0 + 1, y0 + 1, x0 + cw - 2, y0 + ch - 2), outline=GRID)
            d.text((x0 + p, y0 + p), title, font=ft, fill=VALUE)
            hi_s, lo_s = f"{hi:.3g}", f"{lo:.3g}"
            lab_w = max(self._w(hi_s, fs), self._w(lo_s, fs))
            px0, px1 = x0 + p + lab_w + p, x0 + cw - p
            py0, py1 = y0 + p + at + dt_ + p, y0 + ch - p
            if px1 - px0 < 10 or py1 - py0 < 10:
                continue
            for yv, lab in ((py0, hi_s), (py1, lo_s)):
                d.line((px0, yv, px1, yv), fill=GRID)
                d.text((x0 + p, yv - fs.getmetrics()[0] // 2 - 2), lab, font=fs, fill=LABEL)
            for vals, colr in lines:
                vals = np.asarray(vals, dtype=float)
                if len(vals) < 2:
                    continue
                v = np.clip((vals - lo) / ((hi - lo) or 1.0), 0.0, 1.0)
                xs = px1 - (len(vals) - 1 - np.arange(len(vals))) * (px1 - px0) / max(len(vals) - 1, 1)
                ys = py1 - v * (py1 - py0)
                d.line(list(zip(xs.tolist(), ys.tolist())), fill=colr, width=lw)
        return np.asarray(im)
