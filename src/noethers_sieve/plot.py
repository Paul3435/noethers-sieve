"""Generate a self-contained SVG from held-out samples. No plotting stack."""

from html import escape

import numpy as np

from .core import Law
from .examples import Experiment

PALETTE = ("#cc4c32", "#2662a3", "#14846c", "#8763bc", "#cb841c", "#09768f")
INK = "#162d37"


def _text(x, y, value, size=17, *, color=INK, face="monospace", align="start"):
    return (
        f'<text x="{x}" y="{y}" text-anchor="{align}" fill="{color}" '
        f'font-size="{size}" font-family="{face}">{escape(str(value))}</text>'
    )


def _path(x, y, color, width=1.6):
    points = " ".join(f"{u:.2f},{v:.2f}" for u, v in zip(x, y))
    return (
        f'<polyline points="{points}" fill="none" stroke="{color}" '
        f'stroke-width="{width}" stroke-linejoin="round"/>'
    )


def figure(system: str, heldout: Experiment, laws: list[Law]) -> str:
    """Compare changing coordinates with approximately fixed learned values."""
    states = heldout.states[: len(PALETTE)]
    features = heldout.features[: len(PALETTE)]
    labels = heldout.labels
    height = max(584, 184 + 101 * len(laws))
    svg = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="{height}" '
            f'viewBox="0 0 1180 {height}" role="img">'
        ),
        f"<title>Held-out trajectories and fitted candidates for {escape(system)}</title>",
        '<rect width="100%" height="100%" fill="#f8f6ef"/>',
        _text(38, 51, "Noether’s Sieve", 36, face="Georgia,serif"),
        _text(1140, 46, f"{system.upper()}    /    HELD-OUT TRAJECTORIES", 16, align="end"),
        '<path d="M38 74H1142" stroke="#b6bfbb"/>',
        _text(38, 112, f"Observed coordinates    ({labels[0]}, {labels[1]})", 18),
        _text(518, 112, "Learned expression", 18),
        _text(1140, 112, "Test drift", 18, align="end"),
    ]
    coordinates = np.vstack(states)[:, :2]
    center = (coordinates.max(axis=0) + coordinates.min(axis=0)) / 2
    scale = 381 / max(np.ptp(coordinates, axis=0).max(), 1e-12)
    at = np.array([245, 333]) - center * [scale, -scale]
    svg.append(f'<path d="M38 {at[1]}H461 M{at[0]} 132V532" stroke="#d4d7cc"/>')
    for s, color in zip(states, PALETTE):
        x, y = (s[:, :2] * [scale, -scale] + at).T
        svg.extend(
            [_path(x, y, color, 2.2), f'<circle cx="{x[0]}" cy="{y[0]}" r="4" fill="{color}"/>']
        )
    if system == "kepler":
        svg.append(f'<circle cx="{at[0]}" cy="{at[1]}" r="7" fill="{INK}"/>')
    for i, law in enumerate(laws):
        y = 154 + 101 * i
        values = [law.evaluate(p) for p in features]
        low, high = min(map(np.min, values)), max(map(np.max, values))
        svg.extend(
            [
                _text(518, y, law, 17),
                _text(1140, y, f"{law.drift(heldout.features):.3%}", 18, align="end"),
            ]
        )
        for v, color in zip(values, PALETTE):
            level = (v - low) / max(high - low, 1e-12)
            svg.append(_path(np.linspace(518, 1140, len(v)), y + 67 - 49 * level, color))
    if not laws:
        svg.append(_text(518, 230, "No candidate passed the training threshold.", 18))
    svg.extend(
        [
            f'<path d="M38 {height - 47}H1142" stroke="#b6bfbb"/>',
            _text(38, height - 18, f"Showing {len(states)} paths in matching colors", 15),
            _text(
                518,
                height - 18,
                f"Each strip spans one path cycle or window  /  {len(heldout.states)} test paths",
                15,
            ),
            "</svg>",
        ]
    )
    return "\n".join(svg) + "\n"
