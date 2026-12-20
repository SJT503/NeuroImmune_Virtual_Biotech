"""Shared Genome Biology (EPIC-unmix & BLEND aligned) visual grammar for ChronoSpec v4.2."""
import sys
sys.dont_write_bytecode = True
import json
import re
from itertools import combinations
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.text import Text

W_MM = 180.0
W_PT = W_MM * 72.0 / 25.4  # 510.236 pt (Genome Biology full double-column width)

# 80/20 Spotlight Palette aligned with EPIC-unmix (emerald protagonist) & BLEND (framed crisp cards)
INK = "#1E293B"         # Slate-800 crisp borders & titles
MUTED = "#475569"       # Slate-600 subtitles & secondary ticks
SLATE = "#64748B"       # Slate-500 baseline / static reference
SLATE_LIGHT = "#94A3B8" # Slate-400 subtle whiskers / background
GRID = "#E2E8F0"        # Slate-200 interior major grid
STRIP_BG = "#EDF2F7"    # Facet strip header fill (ggplot2 / Genome Biology signature)
STRIP_EDGE = "#CBD5E1"  # Facet strip border
PALE_TEAL = "#E6F5F2"
PALE_CORAL = "#FDF0EA"
PALE_BLUE = "#EBF2FA"

TEAL = "#008577"        # ChronoSpec protagonist dark stroke
TEAL_FILL = "#2AB09C"   # ChronoSpec violin/ribbon fill (EPIC-unmix emerald)
CORAL = "#C84B15"       # Spotlight / swap / warning stroke
CORAL_FILL = "#EE7744"  # Spotlight / swap / warning fill
BLUE = "#1D5B9B"        # Primary comparator (edgeR / human) stroke
BLUE_FILL = "#5289C7"   # Primary comparator fill
PURPLE = "#6C469C"      # Neo-specialization / LightGBM / ashr stroke
PURPLE_FILL = "#9B72CF" # Purple fill
AMBER = "#B4690E"       # Dominant loss / limma-voom stroke
AMBER_FILL = "#F0A22E"  # Amber fill
OLIVE = "#4D7C2B"       # Secondary baseline stroke
OLIVE_FILL = "#82B356"  # Secondary baseline fill

MECH_COLS = [
    "n_ectopic_spillover_gain",
    "n_dominant_lineage_loss",
    "n_subacute_neospecialization",
    "n_dominant_lineage_swap",
]
MECH_EVENTS = [
    "Ectopic_Spillover_Gain",
    "Dominant_Lineage_Loss",
    "Subacute_NeoSpecialization",
    "Dominant_Lineage_Swap",
]
MECH_TITLES = ["Spillover gain", "Dominant loss", "Neo-specialization", "Lineage swap"]
MECH_STROKES = [BLUE, AMBER, PURPLE, CORAL]
MECH_FILLS = [BLUE_FILL, AMBER_FILL, PURPLE_FILL, CORAL_FILL]
MECH_MARKERS = ["o", "s", "^", "D"]

CM_SEQ_TEAL = LinearSegmentedColormap.from_list("gb_teal", ["#F7FBFA", "#BCE3DC", "#2AB09C", "#00695E", "#0E2A38"])
CM_SEQ_WARM = LinearSegmentedColormap.from_list("gb_warm", ["#FFF9F2", "#FAD3B2", "#EE7744", "#B83D0E", "#5A1A05"])
CM_DIV_BWR = LinearSegmentedColormap.from_list("gb_bwr", ["#1D5B9B", "#6FA3D8", "#F8FAFC", "#F28E63", "#B8390E"])
CM_DIV_TWC = LinearSegmentedColormap.from_list("gb_twc", ["#B8390E", "#F3A07A", "#F8FAFC", "#7CCBC0", "#007568"])


def apply_gb_rcparams():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.8,
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.3,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 7.2,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.default": "regular",
        "axes.edgecolor": INK,
        "axes.linewidth": 0.68,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.axisbelow": True,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "lines.solid_capstyle": "round",
    })


def make_canvas(height_pt: float) -> plt.Figure:
    apply_gb_rcparams()
    return plt.figure(figsize=(W_PT / 72.0, height_pt / 72.0), dpi=600)


def pt_rect(fig: plt.Figure, x_pt: float, y_bot_pt: float, w_pt: float, h_pt: float):
    H_pt = fig.get_figheight() * 72.0
    return [x_pt / W_PT, y_bot_pt / H_pt, w_pt / W_PT, h_pt / H_pt]


def add_pt_axes(fig: plt.Figure, x_pt: float, y_bot_pt: float, w_pt: float, h_pt: float,
                framed: bool = True, grid: str = "both"):
    ax = fig.add_axes(pt_rect(fig, x_pt, y_bot_pt, w_pt, h_pt))
    style_framed_ax(ax, framed=framed, grid=grid)
    return ax


def style_framed_ax(ax, framed: bool = True, grid: str = "both"):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(framed if side in ("top", "right") else True)
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(0.68)
    if grid in ("both", "x", "y"):
        ax.grid(True, axis=grid, color=GRID, lw=0.45, zorder=0)
    else:
        ax.grid(False)
    return ax


def add_facet_strip(fig: plt.Figure, ax, title: str, height_pt: float = 13.0,
                    bg: str = STRIP_BG, fg: str = INK, fontsize: float = 7.6):
    """Draw a crisp ggplot2/EPIC-unmix/BLEND facet header strip directly atop `ax`."""
    H_pt = fig.get_figheight() * 72.0
    pos = ax.get_position()
    x0, y1, w = pos.x0, pos.y1, pos.width
    dh = height_pt / H_pt
    rect = Rectangle((x0, y1), w, dh, transform=fig.transFigure,
                     facecolor=bg, edgecolor=INK, linewidth=0.68, clip_on=False, zorder=5)
    fig.add_artist(rect)
    fig.text(x0 + 0.5 * w, y1 + 0.48 * dh, title, ha="center", va="center",
             fontsize=fontsize, fontweight="bold", color=fg, zorder=6)


def fig_text(fig: plt.Figure, x_pt: float, y_pt: float, s: str, size: float = 7.8,
             color: str = INK, weight: str = "normal", ha: str = "left", va: str = "center", **kw):
    H_pt = fig.get_figheight() * 72.0
    return fig.text(x_pt / W_PT, y_pt / H_pt, s, fontsize=size, color=color,
                    fontweight=weight, ha=ha, va=va, **kw)


def panel_tag(fig: plt.Figure, x_pt: float, y_pt: float, letter: str, title: str,
              subtitle: str = "", right_note: str = "", right_x_pt: float = 504.0):
    """Self-explanatory Genome Biology panel header: bold letter + descriptive title + optional subtitle."""
    fig_text(fig, x_pt, y_pt, letter, size=10.5, color=INK, weight="bold", ha="left")
    fig_text(fig, x_pt + 12.5, y_pt, title, size=8.8, color=INK, weight="bold", ha="left")
    if right_note:
        fig_text(fig, right_x_pt, y_pt, right_note, size=7.4, color=MUTED, weight="normal", ha="right")
    if subtitle:
        fig_text(fig, x_pt + 12.5, y_pt - 11.5, subtitle, size=7.35, color=MUTED, weight="normal", ha="left")


def style_violin_parts(vp: dict, fill_colors, edge_colors=None, alpha: float = 0.76, lw: float = 0.65):
    if isinstance(fill_colors, str):
        fill_colors = [fill_colors] * len(vp["bodies"])
    if edge_colors is None:
        edge_colors = [INK] * len(vp["bodies"])
    elif isinstance(edge_colors, str):
        edge_colors = [edge_colors] * len(vp["bodies"])
    for body, fc, ec in zip(vp["bodies"], fill_colors, edge_colors):
        body.set_facecolor(fc)
        body.set_edgecolor(ec)
        body.set_alpha(alpha)
        body.set_linewidth(lw)
    for k in ("cbars", "cmins", "cmaxes", "cmedians"):
        if k in vp:
            vp[k].set_visible(False)


def box_props(edge: str = INK, fill: str = "white", lw: float = 0.75) -> dict:
    return dict(
        patch_artist=True,
        showfliers=False,
        manage_ticks=False,
        boxprops=dict(facecolor=fill, edgecolor=edge, linewidth=lw, zorder=4),
        medianprops=dict(color=INK, linewidth=1.15, zorder=5),
        whiskerprops=dict(color=edge, linewidth=lw, zorder=3),
        capprops=dict(color=edge, linewidth=lw, zorder=3),
    )


def add_sig_bracket(ax, x1: float, x2: float, y: float, h: float, label_str: str,
                    color: str = INK, fontsize: float = 7.0):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=color, lw=0.65, clip_on=False, zorder=6)
    ax.text(0.5 * (x1 + x2), y + h + 0.15 * abs(h), label_str, ha="center", va="bottom",
            fontsize=fontsize, color=color, fontweight="bold", zorder=6)


def check_geometry_v42(fig: plt.Figure, coupled_axes=()):
    """Verify zero unexpected axis tightbbox overlaps, zero clipped text, and zero forbidden cipher labels."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    coupled = {frozenset(pair) for pair in coupled_axes}
    vis_axes = [a for a in fig.axes if a.get_visible()]
    boxes = [a.get_tightbbox(r) for a in vis_axes]
    overlaps = []
    for i, j in combinations(range(len(vis_axes)), 2):
        if frozenset((vis_axes[i], vis_axes[j])) in coupled:
            continue
        if boxes[i] is not None and boxes[j] is not None:
            dx = min(boxes[i].x1, boxes[j].x1) - max(boxes[i].x0, boxes[j].x0)
            dy = min(boxes[i].y1, boxes[j].y1) - max(boxes[i].y0, boxes[j].y0)
            if dx > 1.5 and dy > 1.5:
                overlaps.append((i, j, round(float(dx), 1), round(float(dy), 1)))

    texts = [
        (t, t.get_text(), t.get_window_extent(r))
        for t in fig.findobj(Text)
        if t.get_visible() and t.get_text().strip()
    ]
    clipped = [
        s for _, s, b in texts
        if (b.x0 < fig.bbox.x0 - 2 or b.y0 < fig.bbox.y0 - 2
            or b.x1 > fig.bbox.x1 + 2 or b.y1 > fig.bbox.y1 + 2)
    ]
    text_clashes = []
    for (ta, sa, ba), (tb, sb, bb) in combinations(texts, 2):
        dx = min(ba.x1, bb.x1) - max(ba.x0, bb.x0)
        dy = min(ba.y1, bb.y1) - max(ba.y0, bb.y0)
        if dx > 2.0 and dy > 1.5:
            text_clashes.append((sa, sb))

    forbidden = [
        s for _, s, _ in texts
        if re.search(r"_|\b(?:[MFS][0-9][a-z]?|H0[a-e]|H1[a-d]|v4\.[012]|v3\.2)\b", re.sub(r"\$[^\$]*\$", " ", s))
    ]
    report = dict(
        axes=len(vis_axes),
        texts=len(texts),
        axes_overlap=len(overlaps),
        text_collisions=len(text_clashes),
        clipped_text=len(clipped),
        forbidden_labels=len(forbidden),
    )
    print(json.dumps(report))
    if overlaps or text_clashes or clipped or forbidden:
        raise ValueError(dict(overlaps=overlaps, text_clashes=text_clashes[:8],
                              clipped=clipped, forbidden=forbidden))
    return report
