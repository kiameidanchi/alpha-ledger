"""Charts for the README, drawn twice: once for GitHub's light theme and once for
its dark theme, then shown with a <picture> element so each viewer gets the
version that matches their theme."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

THEMES = {
    "light": {
        "fg": "#1f2328",
        "muted": "#656d76",
        "grid": "#d0d7de",
        "bg": "#ffffff",
        "shade": "#f6f8fa",
    },
    "dark": {
        "fg": "#e6edf3",
        "muted": "#9198a1",
        "grid": "#30363d",
        "bg": "#0d1117",
        "shade": "#161b22",
    },
}
# Okabe-Ito palette: readable for colour-blind viewers on both backgrounds.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442"]


def _style(ax, t):
    ax.set_facecolor(t["bg"])
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(t["grid"])
    ax.tick_params(colors=t["muted"], labelsize=9)
    ax.grid(axis="y", color=t["grid"], linewidth=0.6)
    ax.title.set_color(t["fg"])
    ax.yaxis.label.set_color(t["muted"])


def line_chart(
    series: dict[str, pd.Series],
    path_stem: Path,
    title: str,
    ylabel: str,
    live_start: pd.Timestamp | None = None,
    hline: float | None = None,
    pct: bool = False,
) -> list[Path]:
    paths = []
    for theme, t in THEMES.items():
        fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
        fig.patch.set_facecolor(t["bg"])
        _style(ax, t)
        if live_start is not None:
            lo = min(s.index.min() for s in series.values() if len(s))
            ax.axvspan(lo, live_start, color=t["shade"], zorder=0)
            ax.text(
                live_start,
                1.0,
                "  live ->",
                transform=ax.get_xaxis_transform(),
                color=t["muted"],
                fontsize=8,
                va="top",
            )
            ax.text(
                lo,
                1.0,
                " backtest",
                transform=ax.get_xaxis_transform(),
                color=t["muted"],
                fontsize=8,
                va="top",
            )
        if hline is not None:
            ax.axhline(hline, color=t["muted"], linewidth=0.8, linestyle="--")
        for i, (name, s) in enumerate(series.items()):
            if len(s):
                ax.plot(
                    s.index,
                    s.to_numpy(),
                    label=name,
                    color=PALETTE[i % len(PALETTE)],
                    linewidth=1.4,
                )
        if pct:
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=t["fg"])
        ax.set_ylabel(ylabel, fontsize=9)
        leg = ax.legend(
            frameon=False,
            fontsize=8,
            ncol=min(4, len(series)),
            loc="upper left",
            bbox_to_anchor=(0, -0.12),
        )
        for txt in leg.get_texts():
            txt.set_color(t["fg"])
        fig.tight_layout()
        p = path_stem.with_name(f"{path_stem.name}-{theme}.png")
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, facecolor=t["bg"])
        plt.close(fig)
        paths.append(p)
    return paths


def picture_tag(stem_rel: str, alt: str) -> str:
    """Markdown-safe HTML that picks the light or dark chart."""
    return (
        "<picture>"
        f'<source media="(prefers-color-scheme: dark)" srcset="{stem_rel}-dark.png">'
        f'<img alt="{alt}" src="{stem_rel}-light.png" width="100%">'
        "</picture>"
    )
