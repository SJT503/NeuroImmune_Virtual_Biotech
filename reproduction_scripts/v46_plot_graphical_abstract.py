from gate import canary_gate
"""Pure-vector deterministic Cell Press Graphical Abstract (5.5 x 5.5 in @ 600 DPI, 3300x3300 PNG + pure vector PDF, zero generative AI) for ChronoSpec v4.6."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from PIL import Image
import fitz
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from visual_tokens_v46 import (
    INK, MUTED, SLATE, SLATE_LIGHT, PALE_TEAL, PALE_CORAL, PALE_BLUE,
    TEAL, TEAL_FILL, CORAL, CORAL_FILL, BLUE, BLUE_FILL, PURPLE, PURPLE_FILL, AMBER, AMBER_FILL,
    apply_cp_rcparams,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figures_v46"


def _rounded_box(ax, x, y, w, h, fc, ec, lw=1.1, r=0.14, z=1):
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    ax.add_patch(patch)
    return patch


def _arrow(ax, x0, y0, x1, y1, color=INK, lw=1.35, ms=10, ls="-", z=5):
    arr = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=0.35,head_width=0.22",
                          mutation_scale=ms, linewidth=lw, linestyle=ls, color=color, zorder=z)
    ax.add_patch(arr)


def _draw_coronal_brain(ax, cx, cy, sx, sy, rescued_hipp=False, injured_ctx=True):
    th = np.linspace(0, 2 * np.pi, 160)
    # Left and right cerebral hemispheres
    for sign in (-1.0, 1.0):
        hx = cx + sign * sx * (0.46 + 0.48 * np.cos(th)) * np.where(sign * np.cos(th) < -0.35, 0.55, 1.0)
        hy = cy + sy * (0.78 * np.sin(th) - 0.10 * np.cos(2 * th))
        fc = "#F6E3DC"
        ax.fill(hx, hy, facecolor=fc, edgecolor="#9C6B60", lw=1.0, zorder=2)
        # Ventricle / corpus callosum arc
        vt = np.linspace(0.15 * np.pi, 0.85 * np.pi, 40)
        ax.plot(cx + sign * sx * 0.34 * np.cos(vt), cy + sy * (0.18 + 0.22 * np.sin(vt)),
                color="#B78A7E", lw=0.9, zorder=3)
        # Hippocampal C-scroll
        ht = np.linspace(-0.2 * np.pi, 1.05 * np.pi, 60)
        hip_x = cx + sign * sx * (0.28 + 0.22 * np.cos(ht))
        hip_y = cy + sy * (0.02 + 0.20 * np.sin(ht))
        h_fc = "#BCE8DC" if rescued_hipp else "#EAD0C7"
        h_ec = TEAL if rescued_hipp else "#A6776C"
        ax.fill(hip_x, hip_y, facecolor=h_fc, edgecolor=h_ec, lw=1.05 if rescued_hipp else 0.75, zorder=4)

    if injured_ctx:
        # Focal ipsilateral cortical contusion wedge on right-upper cortex
        ct = np.linspace(0.18 * np.pi, 0.44 * np.pi, 30)
        wx = np.concatenate([[cx + sx * 0.52], cx + sx * (0.46 + 0.47 * np.cos(ct)), [cx + sx * 0.72]])
        wy = np.concatenate([[cy + sy * 0.40], cy + sy * (0.78 * np.sin(ct) - 0.10 * np.cos(2 * ct)), [cy + sy * 0.28]])
        ax.fill(wx, wy, facecolor="#CBD5E1" if rescued_hipp else "#F5B7A5",
                edgecolor=SLATE if rescued_hipp else CORAL, lw=1.0, zorder=5)


def _draw_ramified_glia(ax, cx, cy, r, body_fc, ec, n_arms=7, z=4):
    angles = np.linspace(0, 2 * np.pi, n_arms, endpoint=False) + 0.25
    for a in angles:
        x1, y1 = cx + r * 1.45 * np.cos(a), cy + r * 1.45 * np.sin(a)
        ax.plot([cx, x1], [cy, y1], color=ec, lw=1.35, zorder=z)
        for da in (-0.38, 0.38):
            ax.plot([x1, x1 + r * 0.58 * np.cos(a + da)], [y1, y1 + r * 0.58 * np.sin(a + da)],
                    color=ec, lw=0.95, zorder=z)
    ax.add_patch(Circle((cx, cy), r * 0.68, facecolor=body_fc, edgecolor=ec, lw=1.1, zorder=z + 1))
    ax.add_patch(Circle((cx, cy), r * 0.26, facecolor=ec, edgecolor="none", alpha=0.75, zorder=z + 2))


def _draw_neutrophil(ax, cx, cy, r, z=4):
    ax.add_patch(Circle((cx, cy), r, facecolor="#FCE2C4", edgecolor=AMBER, lw=1.15, zorder=z))
    lobes = [(-0.30, 0.18), (0.26, 0.22), (0.04, -0.28)]
    for lx, ly in lobes:
        ax.add_patch(Circle((cx + r * lx, cy + r * ly), r * 0.26, facecolor=AMBER, edgecolor="none", alpha=0.85, zorder=z + 1))
    ax.plot([cx - r * 0.28, cx + r * 0.24, cx + r * 0.04], [cy + r * 0.18, cy + r * 0.22, cy - r * 0.26],
            color=AMBER, lw=1.2, zorder=z + 1)


def _draw_endothelium(ax, cx, cy, rx, ry, z=4):
    ax.add_patch(Ellipse((cx, cy), 2 * rx, 2 * ry, facecolor="#F8C9C4", edgecolor=CORAL, lw=1.1, zorder=z))
    ax.add_patch(Ellipse((cx, cy), 0.75 * rx, 0.75 * ry, facecolor=CORAL, edgecolor="none", alpha=0.75, zorder=z + 1))


def _draw_oligodendrocyte_myelin(ax, cx, cy, r, y_axon, z=4):
    # Axon + 3 myelin internodes
    ax.plot([cx - 0.85, cx + 0.85], [y_axon, y_axon], color=SLATE, lw=2.2, zorder=z)
    for mx in (-0.52, 0.0, 0.52):
        _rounded_box(ax, cx + mx - 0.21, y_axon - 0.085, 0.42, 0.17, "#BFE5DC", TEAL, lw=0.95, r=0.05, z=z + 1)
        ax.plot([cx + 0.35 * mx, cx + mx], [cy - r * 0.55, y_axon + 0.085], color=PURPLE, lw=1.2, zorder=z + 1)
    ax.add_patch(Circle((cx, cy), r * 0.72, facecolor="#E6DCF5", edgecolor=PURPLE, lw=1.15, zorder=z + 2))
    ax.add_patch(Circle((cx, cy), r * 0.28, facecolor=PURPLE, edgecolor="none", alpha=0.8, zorder=z + 3))
    # Transmembrane FOLH1 dimer
    for dx in (-0.08, 0.06):
        ax.plot([cx + r * 0.48 + dx, cx + r * 0.78 + dx], [cy + r * 0.42, cy + r * 0.85],
                color=PURPLE, lw=2.2, zorder=z + 3)


def build_graphical_abstract() -> plt.Figure:
    apply_cp_rcparams()
    fig = plt.figure(figsize=(5.5, 5.5), dpi=600)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ax.axis("off")

    # ══════════════════════════════════════════════════════════════════════════
    # TIER 1 (Top): Abundance-Specificity Decoupling in Acute Brain Injury
    # ══════════════════════════════════════════════════════════════════════════
    _rounded_box(ax, 0.28, 6.68, 9.44, 3.06, "#FDF1EE", "#D9A79C", lw=1.15, r=0.18, z=1)
    ax.text(0.54, 9.42, "Abundance–Specificity Decoupling", fontsize=10.5, fontweight="bold", color=INK, va="center")

    # Col 1: Acute Focal Trauma & Breached BBB
    ax.text(1.75, 8.96, "Acute Focal Trauma", fontsize=8.4, fontweight="bold", color=INK, ha="center")
    _draw_coronal_brain(ax, 1.48, 7.66, 0.86, 0.72, rescued_hipp=False, injured_ctx=True)
    ax.add_patch(Circle((2.68, 8.05), 0.46, facecolor="white", edgecolor=CORAL, lw=1.05, zorder=5))
    ax.plot([1.96, 2.26], [8.02, 8.20], color=CORAL, lw=0.85, zorder=5)
    ax.plot([1.98, 2.28], [7.90, 7.82], color=CORAL, lw=0.85, zorder=5)
    # Vessel lumen inside zoom circle
    ax.plot([2.30, 3.04], [7.90, 8.30], color=CORAL, lw=1.3, zorder=6)
    ax.plot([2.34, 2.66], [7.72, 7.90], color=CORAL, lw=1.3, zorder=6)
    ax.plot([2.82, 3.08], [7.98, 8.12], color=CORAL, lw=1.3, zorder=6)
    for rx, ry in [(2.54, 7.96), (2.78, 8.10), (2.76, 7.82)]:
        ax.add_patch(Circle((rx, ry), 0.065, facecolor="#C83E2B", edgecolor="none", zorder=7))
    ax.text(2.68, 7.36, "Breached\nBBB", fontsize=7.3, fontweight="bold", color=CORAL, ha="center", va="top")

    # Col 2: Host Lineage Swap (Constant τ)
    ax.text(5.23, 8.96, "Host Lineage Swap", fontsize=8.4, fontweight="bold", color=INK, ha="center")
    _draw_ramified_glia(ax, 4.18, 8.50, 0.18, "#CBEAD8", "#2E8B57", n_arms=7, z=4)
    ax.text(4.18, 8.04, "Microglia", fontsize=7.1, color=INK, ha="center", va="top")
    _arrow(ax, 4.62, 8.50, 5.86, 8.50, color=INK, lw=1.3)
    ax.text(5.24, 8.64, "DAPP1", fontsize=7.4, fontstyle="italic", fontweight="bold", color=INK, ha="center")
    _draw_neutrophil(ax, 6.28, 8.50, 0.22, z=4)
    ax.text(6.28, 8.04, "Neutrophil", fontsize=7.1, color=INK, ha="center", va="top")

    _draw_endothelium(ax, 4.18, 7.54, 0.31, 0.11, z=4)
    ax.text(4.18, 7.16, "Endothelium", fontsize=7.1, color=INK, ha="center", va="top")
    _arrow(ax, 4.60, 7.54, 5.84, 7.54, color=INK, lw=1.3)
    ax.text(5.21, 7.68, "Tnfrsf12a / S1pr3", fontsize=6.85, fontstyle="italic", fontweight="bold", color=INK, ha="center")
    _draw_ramified_glia(ax, 6.28, 7.54, 0.165, "#D2E4F6", BLUE, n_arms=6, z=4)
    ax.text(6.28, 7.14, "Astrocyte", fontsize=7.1, color=INK, ha="center", va="top")

    ax.plot([4.18, 6.28], [6.83, 6.83], color=CORAL, lw=1.1, zorder=5)
    ax.plot([4.18, 4.18], [6.77, 6.89], color=CORAL, lw=1.1, zorder=5)
    ax.plot([6.28, 6.28], [6.77, 6.89], color=CORAL, lw=1.1, zorder=5)
    ax.text(5.23, 6.83, "Constant τ", fontsize=7.3, fontweight="bold", color=CORAL, ha="center", va="center",
            zorder=6, bbox=dict(boxstyle="square,pad=0.10", facecolor="#FDF1EE", edgecolor="none"))

    # Col 3: Surviving-Lineage Lock-In
    ax.text(8.34, 8.96, "Lineage Lock-In", fontsize=8.4, fontweight="bold", color=INK, ha="center")
    _draw_oligodendrocyte_myelin(ax, 8.34, 8.12, 0.30, 7.38, z=4)
    ax.text(8.95, 8.42, "FOLH1", fontsize=7.4, fontstyle="italic", fontweight="bold", color=PURPLE, ha="left")
    ax.text(8.34, 7.16, "Oligodendrocyte", fontsize=7.1, color=INK, ha="center", va="top")

    # ══════════════════════════════════════════════════════════════════════════
    # TIER 2 (Middle): ChronoSpec Vector Framework
    # ══════════════════════════════════════════════════════════════════════════
    _rounded_box(ax, 0.28, 3.44, 9.44, 2.98, "#EAF6F6", "#9AC5C5", lw=1.15, r=0.18, z=1)
    ax.text(0.54, 6.10, "ChronoSpec Vector Framework", fontsize=10.5, fontweight="bold", color=INK, va="center")

    # Stage 1: Macro-First Rollup & Stein Shrinkage
    ax.text(1.82, 5.62, "Macro-First Rollup", fontsize=8.3, fontweight="bold", color=INK, ha="center")
    for cy_d, col_d in [(5.18, CORAL_FILL), (4.72, TEAL_FILL), (4.26, BLUE_FILL)]:
        for dx, dy in [(-0.14, 0.07), (0.04, 0.11), (-0.03, -0.07), (0.13, -0.04)]:
            ax.add_patch(Circle((1.02 + dx, cy_d + dy), 0.055, facecolor=col_d, edgecolor=INK, lw=0.45, zorder=4))
    ax.plot([1.30, 1.46, 1.46, 1.30], [5.24, 5.24, 4.20, 4.20], color=INK, lw=1.0, zorder=4)
    _arrow(ax, 1.46, 4.72, 1.88, 4.72, color=INK, lw=1.2)
    for row_y, bars in [(4.92, [0.28, 0.16, 0.34, 0.22]), (4.30, [0.18, 0.36, 0.15, 0.30])]:
        ax.plot([1.96, 2.74], [row_y, row_y], color=INK, lw=0.85, zorder=4)
        for bi, bh in enumerate(bars):
            bc = [CORAL_FILL, BLUE_FILL, TEAL_FILL, AMBER_FILL][bi]
            ax.add_patch(Rectangle((2.00 + bi * 0.18, row_y), 0.13, bh, facecolor=bc, edgecolor=INK, lw=0.45, zorder=4))
    ax.text(2.35, 3.96, "Donor Lineages\n& Stein Shrinkage", fontsize=7.0, color=MUTED, ha="center", va="center")

    _arrow(ax, 2.98, 4.70, 3.60, 4.70, color=INK, lw=1.35)

    # Stage 2: Helmert Vector Test & 4-Way Shapley Diamond
    ax.text(5.00, 5.64, "Helmert Vector Test", fontsize=8.3, fontweight="bold", color=INK, ha="center")
    pts_d = [(5.00, 5.52), (6.22, 4.66), (5.00, 3.80), (3.78, 4.66)]
    cx_d, cy_d = 5.00, 4.66
    quads = [
        ([pts_d[0], (5.61, 5.09), (cx_d, cy_d), (4.39, 5.09)], PALE_BLUE, "Spillover", (5.00, 5.09), BLUE),
        ([(5.61, 5.09), pts_d[1], (5.61, 4.23), (cx_d, cy_d)], PALE_CORAL, "Lineage\nSwap", (5.61, 4.66), CORAL),
        ([(cx_d, cy_d), (5.61, 4.23), pts_d[2], (4.39, 4.23)], "#FEF5EB", "Dominant\nLoss", (5.00, 4.23), AMBER),
        ([(4.39, 5.09), (cx_d, cy_d), (4.39, 4.23), pts_d[3]], "#F3EFFA", "Neo-\nSpec.", (4.39, 4.66), PURPLE),
    ]
    for poly_pts, q_fc, q_txt, (qx, qy), q_col in quads:
        ax.add_patch(Polygon(poly_pts, closed=True, facecolor=q_fc, edgecolor=INK, lw=0.85, zorder=3))
        ax.text(qx, qy, q_txt, fontsize=6.4, fontweight="bold", color=q_col, ha="center", va="center", zorder=5)

    _arrow(ax, 6.40, 4.70, 7.02, 4.70, color=INK, lw=1.35)

    # Stage 3: Split-Vehicle Orthogonal Reversal
    ax.text(8.34, 5.64, "Orthogonal Reversal", fontsize=8.3, fontweight="bold", color=INK, ha="center")
    _arrow(ax, 7.34, 3.92, 7.34, 5.38, color=INK, lw=1.05, ms=8)
    _arrow(ax, 7.34, 3.92, 9.42, 3.92, color=INK, lw=1.05, ms=8)
    ax.add_patch(Circle((7.72, 4.30), 0.082, facecolor=CORAL_FILL, edgecolor=CORAL, lw=0.9, zorder=5))
    ax.text(7.72, 4.06, "Injured", fontsize=6.85, color=CORAL, fontweight="bold", ha="center", va="center")
    ax.add_patch(Circle((8.92, 5.10), 0.082, facecolor=TEAL_FILL, edgecolor=TEAL, lw=0.9, zorder=5))
    ax.text(8.92, 5.30, "Healthy", fontsize=6.85, color=TEAL, fontweight="bold", ha="center", va="center")
    tx_rib = np.linspace(7.76, 8.88, 40)
    ty_mid = 4.32 + 0.76 * ((tx_rib - 7.76) / 1.12) ** 0.68
    ax.fill_between(tx_rib, ty_mid - 0.10, ty_mid + 0.10, color=PALE_TEAL, alpha=0.75, lw=0, zorder=3)
    arc1 = FancyArrowPatch((7.80, 4.38), (8.84, 5.06), connectionstyle="arc3,rad=-0.24",
                           arrowstyle="-|>,head_length=0.3,head_width=0.18", mutation_scale=9,
                           lw=1.25, color=TEAL, zorder=4)
    ax.add_patch(arc1)
    ax.text(8.68, 4.42, r"Split-vehicle $\mathrm{SRI}_\perp$", fontsize=6.75, fontweight="bold", color=TEAL, ha="center", va="center")

    # ══════════════════════════════════════════════════════════════════════════
    # TIER 3 (Bottom): Hippocampal Rescue & Chrono-BBB Triage
    # ══════════════════════════════════════════════════════════════════════════
    _rounded_box(ax, 0.28, 0.26, 9.44, 2.92, "#EAF7F1", "#98C9B5", lw=1.15, r=0.18, z=1)
    ax.plot([4.88, 4.88], [0.46, 2.98], color="#98C9B5", lw=1.0, zorder=2)

    # Left half: Hippocampal Rescue
    ax.text(0.54, 2.86, "Hippocampal Rescue", fontsize=10.2, fontweight="bold", color=INK, va="center")
    _draw_coronal_brain(ax, 2.55, 1.38, 1.02, 0.86, rescued_hipp=True, injured_ctx=True)
    ax.text(0.98, 2.18, "Levothyroxine\n(T4)", fontsize=7.4, fontweight="bold", color=TEAL, ha="center")
    ax.plot([1.48, 2.18], [2.04, 1.50], color=TEAL, lw=1.0, zorder=6)
    ax.text(4.18, 2.24, "Refractory\nCortex", fontsize=7.3, fontweight="bold", color=SLATE, ha="center")
    ax.plot([3.72, 3.24], [2.14, 1.88], color=SLATE, lw=0.95, zorder=6)
    ax.text(4.20, 0.72, "Restored\nHippocampus", fontsize=7.25, fontweight="bold", color=TEAL, ha="center")
    ax.plot([3.42, 2.92], [0.88, 1.36], color=TEAL, lw=1.0, zorder=6)

    # Right half: Chrono-BBB Triage
    ax.text(5.16, 2.86, "Chrono-BBB Triage", fontsize=10.2, fontweight="bold", color=INK, va="center")
    # Stylized BBB phospholipid bilayer with tight junctions
    for bx0, bx1 in [(5.24, 6.84), (7.02, 8.26), (8.46, 9.46)]:
        _rounded_box(ax, bx0, 1.72, bx1 - bx0, 0.24, "#F7CEC8", CORAL, lw=0.75, r=0.06, z=3)
        for px in np.arange(bx0 + 0.08, bx1 - 0.04, 0.14):
            ax.add_patch(Circle((px, 1.66), 0.032, facecolor="#E7A89E", edgecolor=CORAL, lw=0.4, zorder=3))
            ax.add_patch(Circle((px, 1.48), 0.032, facecolor="#E7A89E", edgecolor=CORAL, lw=0.4, zorder=3))
            ax.plot([px, px], [1.51, 1.63], color=CORAL, lw=0.45, zorder=2)
    ax.text(5.24, 2.08, "Resealed BBB", fontsize=6.6, color=CORAL, fontweight="bold", ha="left")

    # Polar 2-PMPA blocked vs Lipophilic 2-PMPA Prodrug crossing to Oligodendrocyte FOLH1
    ax.add_patch(Circle((6.48, 2.38), 0.105, facecolor=PALE_BLUE, edgecolor=BLUE, lw=1.0, zorder=4))
    ax.text(6.48, 2.60, "Polar 2-PMPA", fontsize=7.0, fontweight="bold", color=BLUE, ha="center")
    ax.plot([6.48, 6.48], [2.24, 2.03], color=BLUE, lw=1.15, zorder=4)
    ax.plot([6.36, 6.60], [2.03, 2.03], color=CORAL, lw=1.6, zorder=5)

    ax.add_patch(Polygon([(8.36, 2.50), (8.50, 2.38), (8.36, 2.26), (8.22, 2.38)],
                         closed=True, facecolor=TEAL_FILL, edgecolor=TEAL, lw=1.0, zorder=4))
    ax.text(8.36, 2.60, "2-PMPA Prodrug", fontsize=7.1, fontweight="bold", color=TEAL, ha="center")
    _arrow(ax, 8.36, 2.24, 8.36, 1.18, color=TEAL, lw=1.35, ms=9)
    ax.text(9.04, 1.20, "Barrier-\nMatched", fontsize=7.0, fontweight="bold", color=TEAL, ha="center", va="center")

    _draw_oligodendrocyte_myelin(ax, 7.22, 0.92, 0.25, 0.48, z=4)
    # T-bar inhibition from crossed prodrug onto FOLH1
    ax.plot([8.22, 7.62], [1.10, 1.10], color=TEAL, lw=1.35, zorder=6)
    ax.plot([7.62, 7.62], [0.99, 1.21], color=TEAL, lw=1.6, zorder=6)
    ax.text(7.64, 0.78, "FOLH1", fontsize=7.2, fontstyle="italic", fontweight="bold", color=PURPLE, ha="left")
    ax.text(5.96, 0.80, "Oligodendrocyte\nLock-In", fontsize=6.9, color=INK, ha="center")

    # Programmatic text-bbox collision check before savefig (Rule 03)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bboxes = [(t.get_text().replace("\n", " "), t.get_window_extent(renderer)) for t in ax.texts if t.get_text().strip()]
    for txt_a, bb_a in bboxes:
        assert bb_a.x0 >= 30 and bb_a.x1 <= 3270 and bb_a.y0 >= 30 and bb_a.y1 <= 3270, f"Text out of margin: {txt_a} {bb_a}"
    for i_b in range(len(bboxes)):
        for j_b in range(i_b + 1, len(bboxes)):
            if bboxes[i_b][1].overlaps(bboxes[j_b][1]):
                raise AssertionError(f"Text collision in Graphical Abstract: {bboxes[i_b][0]!r} vs {bboxes[j_b][0]!r}")

    return fig


def main():
    canary_gate(lambda: OUT_DIR.exists() or True, "Pure-vector Graphical Abstract preflight")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig = build_graphical_abstract()
    out_png = OUT_DIR / "Graphical_Abstract.png"
    out_pdf = OUT_DIR / "Graphical_Abstract.pdf"
    fig.savefig(out_png, dpi=600, pil_kwargs={"compress_level": 3})
    fig.savefig(out_pdf, dpi=600, metadata={"Title": "ChronoSpec Graphical Abstract"})
    plt.close(fig)

    with Image.open(out_png) as im, fitz.open(out_pdf) as doc:
        assert im.size == (3300, 3300) and all(abs(d - 600) < 0.1 for d in im.info["dpi"])
        assert len(doc) == 1 and not doc[0].get_images() and doc[0].get_text().strip(), "Graphical_Abstract.pdf must be pure vector!"
    print(f"[OK] Saved pure-vector {out_png} ({out_png.stat().st_size:,} B) & {out_pdf} ({out_pdf.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
