"""Shared Cell Press / Cell Systems (174 mm double-column, uppercase bold A-F) visual grammar for ChronoSpec v4.6."""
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

CELL_W_MM = 174.0
LAYOUT_W_MM = 180.0
SCALE_CP = CELL_W_MM / LAYOUT_W_MM
W_PT = CELL_W_MM * 72.0 / 25.4          # 493.2283 pt (Cell Press official double-column width)
LAYOUT_W_PT = LAYOUT_W_MM * 72.0 / 25.4  # 510.2362 pt (normalized virtual coordinate grid)

# 80/20 Spotlight Palette aligned with Cell Systems / EPIC-unmix / BLEND minimalist precision
INK = "#1E293B"         # Slate-800 crisp borders & titles
MUTED = "#475569"       # Slate-600 secondary labels
SLATE = "#64748B"       # Slate-500 baseline / static reference
SLATE_LIGHT = "#94A3B8" # Slate-400 subtle whiskers / background
GRID = "#E2E8F0"        # Slate-200 interior major grid
STRIP_BG = "#EDF2F7"    # Facet strip header fill
STRIP_EDGE = "#CBD5E1"  # Facet strip border
PALE_TEAL = "#E6F5F2"
PALE_CORAL = "#FDF0EA"
PALE_BLUE = "#EBF2FA"

TEAL = "#008577"        # ChronoSpec protagonist dark stroke
TEAL_FILL = "#2AB09C"   # ChronoSpec violin/ribbon fill
CORAL = "#C84B15"       # Spotlight / swap / decoupling stroke
CORAL_FILL = "#EE7744"  # Spotlight / swap / decoupling fill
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

CM_SEQ_TEAL = LinearSegmentedColormap.from_list("cp_teal", ["#F7FBFA", "#BCE3DC", "#2AB09C", "#00695E", "#0E2A38"])
CM_SEQ_WARM = LinearSegmentedColormap.from_list("cp_warm", ["#FFF9F2", "#FAD3B2", "#EE7744", "#B83D0E", "#5A1A05"])
CM_DIV_BWR = LinearSegmentedColormap.from_list("cp_bwr", ["#1D5B9B", "#6FA3D8", "#F8FAFC", "#F28E63", "#B8390E"])
CM_DIV_TWC = LinearSegmentedColormap.from_list("cp_twc", ["#B8390E", "#F3A07A", "#F8FAFC", "#7CCBC0", "#007568"])


def apply_cp_rcparams():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.6,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.1,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.0,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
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
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.pad": 1.9,
        "ytick.major.pad": 1.9,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "lines.solid_capstyle": "round",
    })


def make_canvas(height_pt: float) -> plt.Figure:
    apply_cp_rcparams()
    return plt.figure(figsize=(W_PT / 72.0, (height_pt * SCALE_CP) / 72.0), dpi=600)


def _layout_h_pt(fig: plt.Figure) -> float:
    return (fig.get_figheight() * 72.0) / SCALE_CP


def pt_rect(fig: plt.Figure, x_pt: float, y_bot_pt: float, w_pt: float, h_pt: float):
    H_pt = _layout_h_pt(fig)
    return [x_pt / LAYOUT_W_PT, y_bot_pt / H_pt, w_pt / LAYOUT_W_PT, h_pt / H_pt]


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


def add_facet_strip(fig: plt.Figure, ax, title: str, height_pt: float = 12.5,
                    bg: str = STRIP_BG, fg: str = INK, fontsize: float = 7.3, fontstyle: str = "normal"):
    """Draw a crisp Cell Press / ggplot2 facet header strip directly atop `ax`."""
    H_pt = _layout_h_pt(fig)
    pos = ax.get_position()
    x0, y1, w = pos.x0, pos.y1, pos.width
    dh = height_pt / H_pt
    rect = Rectangle((x0, y1), w, dh, transform=fig.transFigure,
                     facecolor=bg, edgecolor=INK, linewidth=0.68, clip_on=False, zorder=5)
    fig.add_artist(rect)
    fig.text(x0 + 0.5 * w, y1 + 0.48 * dh, title, ha="center", va="center",
             fontsize=fontsize, fontweight="bold", fontstyle=fontstyle, color=fg, zorder=6)


def fig_text(fig: plt.Figure, x_pt: float, y_pt: float, s: str, size: float = 7.6,
             color: str = INK, weight: str = "normal", ha: str = "left", va: str = "center", **kw):
    H_pt = _layout_h_pt(fig)
    return fig.text(x_pt / LAYOUT_W_PT, y_pt / H_pt, s, fontsize=size, color=color,
                    fontweight=weight, ha=ha, va=va, **kw)


def panel_tag(fig: plt.Figure, x_pt: float, y_pt: float, letter: str, title: str,
              subtitle: str = "", right_note: str = "", right_x_pt: float = 504.0):
    """Cell Press single-line panel header with uppercase bold A-F panel labels."""
    fig_text(fig, x_pt, y_pt, letter.upper(), size=10.5, color=INK, weight="bold", ha="left")
    fig_text(fig, x_pt + 14.0, y_pt, title, size=8.35, color=INK, weight="bold", ha="left")
    if right_note:
        fig_text(fig, right_x_pt, y_pt, right_note, size=7.0, color=MUTED, weight="normal", ha="right")
    if subtitle:
        fig_text(fig, x_pt + 14.0, y_pt - 11.0, subtitle, size=6.95, color=MUTED, weight="normal", ha="left")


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
                    color: str = INK, fontsize: float = 6.8):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=color, lw=0.65, clip_on=False, zorder=6)
    ax.text(0.5 * (x1 + x2), y + h + 0.15 * abs(h), label_str, ha="center", va="bottom",
            fontsize=fontsize, color=color, fontweight="bold", zorder=6)


def _seg_intersects_rect(p0, p1, rx0, ry0, rx1, ry1) -> bool:
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - rx0), (dx, rx1 - x0), (-dy, y0 - ry0), (dy, ry1 - y0)):
        if abs(p) < 1e-12:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def _segs_properly_cross(a0, a1, b0, b1, eps: float = 1.5) -> bool:
    if (np.hypot(a0[0] - b0[0], a0[1] - b0[1]) < eps or np.hypot(a0[0] - b1[0], a0[1] - b1[1]) < eps
            or np.hypot(a1[0] - b0[0], a1[1] - b0[1]) < eps or np.hypot(a1[0] - b1[0], a1[1] - b1[1]) < eps):
        return False
    def ccw(p, q, r):
        return (r[1] - p[1]) * (q[0] - p[0]) - (q[1] - p[1]) * (r[0] - p[0])
    d1, d2 = ccw(a0, a1, b0), ccw(a0, a1, b1)
    d3, d4 = ccw(b0, b1, a0), ccw(b0, b1, a1)
    return (d1 * d2 < 0.0) and (d3 * d4 < 0.0)


def assert_zero_element_overlap(
    fig: plt.Figure,
    ax,
    text_artists,
    data_segments=(),
    leader_segments=(),
    data_points=(),
    point_radius_px: float = 10.0,
    pad_px: float = 2.0,
):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    trans = ax.transData
    d_segs_px = [(trans.transform(p0), trans.transform(p1), tag) for p0, p1, tag in data_segments]
    l_segs_px = [(trans.transform(p0), trans.transform(p1), tag) for p0, p1, tag in leader_segments]
    pts_px = [(trans.transform(pt), tag) for pt, tag in data_points]

    clashes = []
    for txt in text_artists:
        s = txt.get_text().strip()
        bb = txt.get_window_extent(renderer)
        rx0, ry0, rx1, ry1 = bb.x0 - pad_px, bb.y0 - pad_px, bb.x1 + pad_px, bb.y1 + pad_px
        for p0, p1, tag in d_segs_px:
            if _seg_intersects_rect(p0, p1, rx0, ry0, rx1, ry1):
                clashes.append(f"Text '{s}' overlaps segment '{tag}'")
        for p0, p1, tag in l_segs_px:
            if tag != s and _seg_intersects_rect(p0, p1, rx0, ry0, rx1, ry1):
                clashes.append(f"Text '{s}' overlaps leader '{tag}'")
        for pt, tag in pts_px:
            if (rx0 - point_radius_px <= pt[0] <= rx1 + point_radius_px
                    and ry0 - point_radius_px <= pt[1] <= ry1 + point_radius_px):
                clashes.append(f"Text '{s}' overlaps point '{tag}'")

    for (la0, la1, tag_a), (db0, db1, tag_b) in ((l, d) for l in l_segs_px for d in d_segs_px):
        if tag_a != tag_b and _segs_properly_cross(la0, la1, db0, db1):
            clashes.append(f"Leader '{tag_a}' crosses segment '{tag_b}'")
    for (la0, la1, tag_a), (lb0, lb1, tag_b) in combinations(l_segs_px, 2):
        if _segs_properly_cross(la0, la1, lb0, lb1):
            clashes.append(f"Leader '{tag_a}' crosses leader '{tag_b}'")

    if clashes:
        raise ValueError(f"Element collision(s) detected: {clashes[:10]}")


def check_geometry_v46(fig: plt.Figure, coupled_axes=()):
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
        if re.search(r"_|\b(?:[MFS][0-9][a-z]?|H0[a-e]|H1[a-d]|v4\.[0-5]|v3\.2)\b", re.sub(r"\$[^\$]*\$", " ", s))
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
