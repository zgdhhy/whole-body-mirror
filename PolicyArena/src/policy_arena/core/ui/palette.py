"""Scene colours shared by every view of a stage: the native MuJoCo window (display.BASE_XML), the browser scene
(core/ui/scene.py) and the page behind the scene (static/base.css ``--scene-*``).

The sky keeps its light, neutral base (pale top, near-white horizon) with a soft aqua -> mint -> teal -> blue band
blended in: strongest at the top, fading towards the horizon, with a faint diagonal sheen. The floor stays a neutral
checker with only a trace of the same tint, so the robots keep the strongest colour on screen.
"""

from __future__ import annotations

import numpy as np

# Left-to-right colour stops of the band (position 0..1, sRGB hex).
SKY_STOPS = ((0.00, "#b1dee4"), (0.22, "#b2dcdc"), (0.40, "#c3e4cd"), (0.55, "#acddbe"), (0.76, "#9ad9cd"), (1.00, "#a0dce3"))
SKY_BASE_TOP = (0.85, 0.88, 0.92)  # the neutral sky the band is blended into
SKY_BASE_HORIZON = (0.98, 0.98, 0.99)
BAND_TOP, BAND_HORIZON = 0.62, 0.16  # how much of the band shows at the top / at the horizon
NATIVE_HORIZON_BAND, NATIVE_TOP_BAND = 0.55, 0.95  # see sky_pair
SHEEN = 0.22  # brightening of the diagonal light streak
FLOOR_TINT = 0.10  # share of the band's mean colour in the floor checker

_FLOOR_BASE = ((0.90, 0.91, 0.93), (0.76, 0.78, 0.82), (0.68, 0.70, 0.74))  # light square, dark square, grid line


def rgb(hex_colour: str) -> np.ndarray:
    h = hex_colour.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def _band(x: np.ndarray) -> np.ndarray:
    """The band's colour at horizontal positions x (0..1), smoothly interpolated between the stops."""
    pos = np.array([p for p, _ in SKY_STOPS])
    cols = np.array([rgb(c) for _, c in SKY_STOPS])
    i = np.clip(np.searchsorted(pos, x, side="right") - 1, 0, len(pos) - 2)
    t = np.clip((x - pos[i]) / (pos[i + 1] - pos[i]), 0.0, 1.0)
    t = t * t * (3 - 2 * t)  # smoothstep: no visible kinks at the stops
    return (1 - t)[..., None] * cols[i] + t[..., None] * cols[i + 1]


def band_mean() -> np.ndarray:
    return _band(np.linspace(0, 1, 64)).mean(0)


def sky_image(width: int = 512, height: int = 256) -> np.ndarray:
    """(height, width, 3) uint8 sky, top row first: the band blended into the neutral gradient."""
    x = np.linspace(0, 1, width)[None, :]
    y = np.linspace(0, 1, height)[:, None]  # 0 top, 1 horizon
    ease = y ** 1.4  # the band thins out towards the horizon
    base = (1 - ease)[..., None] * np.array(SKY_BASE_TOP) + ease[..., None] * np.array(SKY_BASE_HORIZON)
    amount = BAND_TOP + (BAND_HORIZON - BAND_TOP) * ease
    colour = (1 - amount)[..., None] * base + amount[..., None] * _band(np.broadcast_to(x, (height, width)))
    streak = np.exp(-(((x - (0.34 + 0.14 * y)) / 0.07) ** 2)) * (1 - 0.6 * y)  # leans right going down
    colour = colour + SHEEN * streak[..., None] * (1 - colour)
    return (255 * np.clip(colour, 0, 1)).round().astype(np.uint8)


def sky_pair(horizon_band: float = BAND_HORIZON, top_band: float = BAND_TOP) -> tuple[np.ndarray, np.ndarray]:
    """(zenith, horizon) colours for a two-colour gradient. MuJoCo's skybox spreads its gradient over the whole
    sphere, so only the part just above the horizon is on screen: the native window asks for more band there
    (``NATIVE_HORIZON_BAND``) to show the same colours."""
    mean = band_mean()
    top = (1 - top_band) * np.array(SKY_BASE_TOP) + top_band * mean
    horizon = (1 - horizon_band) * np.array(SKY_BASE_HORIZON) + horizon_band * mean
    return top, horizon


def floor_colours() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(light square, dark square, grid line) of the checker floor, lightly tinted."""
    mean = band_mean()
    return tuple((1 - FLOOR_TINT) * np.array(c) + FLOOR_TINT * mean for c in _FLOOR_BASE)


def css(colour) -> str:
    return "#" + "".join(f"{round(255 * float(v)):02x}" for v in colour)


def mj(colour) -> str:
    return " ".join(f"{float(v):.3f}" for v in colour)
