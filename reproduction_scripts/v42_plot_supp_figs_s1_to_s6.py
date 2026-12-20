from gate import canary_gate
"""Genome Biology (EPIC-unmix & BLEND aligned) Supplementary Figures S1 to S6 for ChronoSpec v4.2."""
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from PIL import Image
import fitz
import matplotlib as mpl
mpl.use("Agg")
mpl.rcParams.update({"legend.frameon": False, "pdf.fonttype": 42})
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.gridspec import GridSpec

from visual_tokens_v42 import (
    W_PT, INK, MUTED, SLATE, SLATE_LIGHT, GRID, STRIP_BG, PALE_TEAL, PALE_CORAL, PALE_BLUE,
    TEAL, TEAL_FILL, CORAL, CORAL_FILL, BLUE, BLUE_FILL, PURPLE, PURPLE_FILL, AMBER, AMBER_FILL,
    MECH_COLS, MECH_EVENTS, MECH_TITLES, MECH_STROKES, MECH_FILLS, MECH_MARKERS,
    CM_SEQ_TEAL, CM_SEQ_WARM, CM_DIV_BWR,
    make_canvas, pt_rect, style_framed_ax, add_facet_strip, fig_text, panel_tag,
    style_violin_parts, box_props, check_geometry_v42,
)

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "tables"
D = ROOT / "data" / "stage0_tensors"
CACHE_DIR = ROOT / "scratch" / "v42_plot_cache"
OUT = ROOT / "figures_v42"

STEMS = [
    "SuppFig1_PerRegion_Marker_Purity_and_Cohort_QC",
    "SuppFig2_Extended_Simulation_Stratified_and_CI_Calibration",
    "SuppFig3_Causal_LOCO_Negative_Audit_and_Human129_FACS",
    "SuppFig4_Mouse_Bulk_Timecourse_and_Severity_Sensitivity",
    "SuppFig5_All11_Indications_Matched_CV_and_SameInput_Sensitivity",
    "SuppFig6_Clinical_PRISMA_Disposition_and_Target_Exemplars",
]
ATLAS_CSV = T / "v40_Cohort_Atlas_12Cohorts_Summary.csv"
MASTER_JSON = D / "v40_12cohorts_master_summary.json"
SEV = ["24h_rCHI", "24h_CCI_Contra", "24h_CCI_Ipsi", "24h_CCI_HS", "7d_CCI", "6mo_CCI"]
CNS = ["GSE180862", "GSE247339", "GSE226207", "GSE269748", "GSE277487", "GSE209552"]


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def verify_digest(path: Path, expected: str):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path


def swarm_offsets(values, spacing: float, step: float):
    levels = []
    for i, v in enumerate(values):
        used = {levels[j] for j in range(i) if abs(values[j] - v) < spacing}
        level = next(k for k in [0, 1, -1, 2, -2, 3, -3, 4, -4] if k not in used)
        levels.append(level)
    return np.asarray(levels) * step


def build_supp_fig1(master, atlas):
    fig = make_canvas(590.0)
    _gs = GridSpec(3, 2, figure=fig, width_ratios=[1.25, 1.0], height_ratios=[1.1, 1.25, 0.85])

    # ── Panel a: Framed Regional Marker Enrichment Heatmap ──
    panel_tag(
        fig, 8, 576, "a", "Regional canonical marker enrichment",
        subtitle="Target-to-reference CPM ratio across 8 CNS strata (all ≥ 3.0×)",
    )
    values = []
    phases = None
    for cohort in CNS:
        for _, p in master["fits"][cohort]["purity"].items():
            mk = p["region"]["markers"]
            row = []
            for lin in ("ASC", "Resident_MG", "ODC", "NEU"):
                q = mk[lin]
                ratio = sum(q["target_cpm"].values()) / sum(q["reference_cpm"].values())
                np.testing.assert_allclose(ratio, q["ratio"])
                row.append(ratio)
            values.append(row)
            if cohort == "GSE269748":
                phases = p
    val_arr = np.asarray(values, dtype=float)
    assert val_arr.min() >= 3.0

    ax_1a = fig.add_axes(pt_rect(fig, 102, 412, 174, 132))
    style_framed_ax(ax_1a, framed=True, grid="none")
    ln_m = LogNorm(3.0, 260.0)
    ax_1a.pcolormesh(val_arr, cmap=CM_SEQ_TEAL, norm=ln_m, edgecolors="white", lw=0.6)
    ax_1a.plot([0.0, 4.0], [7.0, 7.0], color="white", lw=1.8, zorder=3)
    row_lbls = [
        "180862 cortex", "180862 hipp.", "247339 cortex", "247339 hipp.",
        "226207 cortex", "269748 mixed", "277487 cortex", "209552 human",
    ]
    ax_1a.set_ylim(8, 0)
    ax_1a.set_xticks(np.arange(4) + 0.5, ["Astrocytes\nAQP4/GFAP", "Microglia\nP2RY12/HEXB", "Oligodend.\nPLP1/MBP", "Neurons\nSNAP25/SYT1"])
    ax_1a.set_yticks(np.arange(8) + 0.5, row_lbls)
    ax_1a.tick_params(axis="x", labelsize=6.2, pad=2)
    ax_1a.tick_params(axis="y", labelsize=6.7, pad=2.5)
    ax_1a.get_yticklabels()[-1].set_color(TEAL)
    ax_1a.get_yticklabels()[-1].set_fontweight("bold")
    for (ri, cj), rv in np.ndenumerate(val_arr):
        txt = f"{rv:.2f}" if rv < 10.0 else f"{rv:.1f}"
        ax_1a.text(cj + 0.5, ri + 0.5, txt, ha="center", va="center", fontsize=6.5,
                   color="white" if ln_m(rv) > 0.52 else INK)

    # ── Panel b: GSE269748 Per-Phase Microglial Purity Audit ──
    panel_tag(
        fig, 288, 576, "b", "GSE269748 microglial strata",
        subtitle="4 of 7 injury strata fall below 3.0× gate",
    )
    v_mg = np.array([phases["nat_phase=" + k]["markers"]["Resident_MG"]["ratio"] for k in ["0h_Naive"] + SEV])
    assert (v_mg < 3.0).sum() == 4
    ax_1b = fig.add_axes(pt_rect(fig, 366, 412, 136, 132))
    style_framed_ax(ax_1b, framed=True, grid="x")
    ax_1b.set_xscale("log")
    ax_1b.fill_betweenx([-0.5, 6.5], 1.4, 3.0, color=PALE_CORAL, alpha=0.8, lw=0, zorder=0)
    ax_1b.axvline(3.0, ls="--", lw=0.8, color=CORAL, zorder=2)
    ph_names = ["Naive", "24 h mild CHI", "24 h CCI contra.", "24 h CCI ipsi.", "24 h CCI + shock", "7 d CCI", "6 mo CCI"]
    for i_p, rv in enumerate(v_mg):
        c_p = CORAL if rv < 3.0 else TEAL
        c_pf = CORAL_FILL if rv < 3.0 else TEAL_FILL
        ax_1b.fill_betweenx([i_p - 0.18, i_p + 0.18], 1.4, rv, color=c_pf, alpha=0.30, lw=0, zorder=2)
        ax_1b.scatter([rv], [i_p], s=22, marker="D" if rv < 3.0 else "o", color=c_p, edgecolors="white", lw=0.5, zorder=4)
        ax_1b.text(rv * 1.10, i_p, f"{rv:.2f}×", va="center", fontsize=6.4, color=c_p, fontweight="bold" if rv < 3.0 else "normal")
    ax_1b.set_xlim(1.35, 36.0)
    ax_1b.set_ylim(6.55, -0.55)
    ax_1b.set_xticks([2, 3, 6, 15], ["2×", "3×", "6×", "15×"])
    ax_1b.minorticks_off()
    ax_1b.set_yticks(np.arange(7), ph_names)
    ax_1b.tick_params(axis="y", labelsize=6.6)
    ax_1b.set_xlabel("Microglial enrichment ratio", labelpad=2)

    # ── Panel c: Framed Baseline τ₀ Distribution Across 10 Single-Cell / Sorted Cohorts ──
    panel_tag(
        fig, 8, 376, "c", r"Baseline specificity $\tau_0$ & sample footprint across cohorts",
        subtitle=r"Per-contrast median baseline $\tau_0$ distribution across 10 single-cell/sorted cohorts (+2 bulk validation cohorts: GSE319769, GSE63808)",
    )
    sc_groups = [(c, g) for c, g in atlas.groupby("cohort", sort=False) if g.median_tau_t0.notna().any()]
    assert len(sc_groups) == 10
    ax_1c = fig.add_axes(pt_rect(fig, 152, 168, 350, 178))
    style_framed_ax(ax_1c, framed=True, grid="x")
    y_lbls_c = []
    tau_lists = []
    for i_c, (coh, part) in enumerate(sc_groups):
        vals_t = part.median_tau_t0.dropna().to_numpy()
        tau_lists.append(vals_t)
        cells_tag = f"≤{int(part.n_cells_total.max()):,} cells" if part.n_cells_total.notna().any() else "FACS sorted"
        k_max = int(part.K_lineages.max())
        sp_o = f"{part.species.iat[0]} {part.organ.iat[0].lower()}"
        y_lbls_c.append(f"{coh} ({sp_o}, K={k_max}, {cells_tag})")
        ax_1c.fill_betweenx([i_c - 0.20, i_c + 0.20], float(vals_t.min()), float(vals_t.max()),
                            color=TEAL_FILL if coh == "GSE209552" else BLUE_FILL, alpha=0.25, lw=0, zorder=1)
        ax_1c.scatter(vals_t, np.full(len(vals_t), i_c), s=16, color=BLUE, edgecolors="white", lw=0.4, zorder=4,
                      label=r"Contrast median $\tau_0$" if i_c == 0 else None)
        ax_1c.scatter([float(np.median(vals_t))], [i_c], s=26, marker="D", color=TEAL, edgecolors="white", lw=0.5, zorder=5,
                      label="Cohort median" if i_c == 0 else None)
    ax_1c.boxplot(tau_lists, positions=np.arange(10), vert=False, widths=0.34, **box_props(edge=SLATE, lw=0.55))
    ax_1c.set_xlim(0.39, 0.72)
    ax_1c.set_ylim(9.55, -0.75)
    ax_1c.set_xticks([0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70])
    ax_1c.set_yticks(np.arange(10), y_lbls_c)
    ax_1c.tick_params(axis="y", labelsize=6.55)
    ax_1c.get_yticklabels()[5].set_color(TEAL)
    ax_1c.get_yticklabels()[5].set_fontweight("bold")
    ax_1c.set_xlabel(r"Baseline macro-lineage specificity $\tau_0$", labelpad=2.5)
    ax_1c.legend(loc="upper right", ncol=2, fontsize=6.3, columnspacing=0.6)

    # ── Panel d: GSE209552 Human Surgical Donor Timeline ──
    h_df = pd.read_csv(D / "GSE209552_human_15unique_donors_0_192h_trajectory.csv")
    paired = h_df.n_paired_libraries.eq(2).to_numpy()
    panel_tag(
        fig, 8, 134, "d", "GSE209552 human surgical cortex donor timeline",
        subtitle="15 unique donors across 17 snRNA-seq libraries (shaded band: nuclei IQR; controls 501 & 529 pool paired lobes at 0 h)",
    )
    ax_1d = fig.add_axes(pt_rect(fig, 48, 30, 454, 76))
    style_framed_ax(ax_1d, framed=True, grid="both")
    ax_1d.set_xscale("symlog", linthresh=10)
    q25, q50, q75 = np.percentile(h_df.total_parenchymal_nuclei, [25, 50, 75])
    ax_1d.fill_between([-0.8, 220.0], q25, q75, color=PALE_TEAL, alpha=0.65, lw=0, zorder=0)
    ax_1d.axhline(q50, color=TEAL, ls="--", lw=0.75, zorder=1)
    ax_1d.scatter(h_df.loc[~paired, "hours_post_injury"], h_df.loc[~paired, "total_parenchymal_nuclei"],
                  s=22, marker="o", color=BLUE, edgecolors="white", lw=0.5, zorder=4, label="Single cortical library (n = 13)")
    ax_1d.scatter(h_df.loc[paired, "hours_post_injury"], h_df.loc[paired, "total_parenchymal_nuclei"],
                  s=28, marker="D", color=CORAL, edgecolors="white", lw=0.5, zorder=5, label="Pooled frontal + temporal control (n = 2)")
    for r_p in h_df.loc[paired].itertuples():
        ax_1d.text(0.85, r_p.total_parenchymal_nuclei, f"Ctrl {r_p.donor_id[-3:]}", va="center", fontsize=6.5, color=CORAL, fontweight="bold")
    hrs = [0, 4, 9, 24, 42, 57, 84, 106, 192]
    ax_1d.set_xlim(-0.8, 220.0)
    ax_1d.set_ylim(0, 3300)
    ax_1d.set_xticks(hrs, [str(x) for x in hrs])
    ax_1d.set_yticks([0, 1000, 2000, 3000])
    ax_1d.set_xlabel("Time post-injury (h; linear to 10 h, logarithmic thereafter)", labelpad=2)
    ax_1d.set_ylabel("Parenchymal nuclei", labelpad=2.5)
    ax_1d.legend(loc="upper right", ncol=2, fontsize=6.3, columnspacing=0.7)

    return fig, []


def _draw_9scenario_heatmap(fig, ax, mat, row_names, cmap, norm, fmt_fn):
    mat = np.asarray(mat, dtype=float)
    nr, nc = mat.shape
    ax.pcolormesh(mat, cmap=cmap, norm=norm, edgecolors="white", lw=0.55)
    for j_div in (3.0, 6.0):
        ax.plot([j_div, j_div], [0.0, float(nr)], color=INK, lw=1.1, zorder=4)
    ax.set_xlim(0, nc)
    ax.set_ylim(nr, 0)
    phi_lbls = ["0.05", "0.20", "0.50"] * 3
    ax.set_xticks(np.arange(9) + 0.5, phi_lbls)
    ax.set_yticks(np.arange(nr) + 0.5, row_names)
    ax.tick_params(axis="both", labelsize=6.6, length=1.5, pad=2)
    ax.get_yticklabels()[0].set_color(TEAL)
    ax.get_yticklabels()[0].set_fontweight("bold")
    for (ri, cj), v in np.ndenumerate(mat):
        rgb = cmap(norm(v))[:3]
        lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
        ax.text(cj + 0.5, ri + 0.5, fmt_fn(v), ha="center", va="center", fontsize=6.35,
                color="white" if lum < 0.52 else INK)


def build_supp_fig2():
    raw = pd.read_csv(T / "SimBenchmark_v40_Planted_DeltaTau_ByScenario.csv")
    raw = raw[raw.scenario.str.startswith("Core_")].copy()
    raw["code"] = raw.method.str.split("_").str[0]
    raw = raw.sort_values(["D", "phi_t0"])

    def by_code(c):
        sub = raw[raw.code == c]
        assert len(sub) == 9
        return sub

    fig = make_canvas(646.0)
    _gs = GridSpec(4, 1, figure=fig, height_ratios=[1.1, 0.8, 1.3, 0.95])

    # ── Panel a: Δτ RMSE Across 9 Core Scenarios ──
    panel_tag(
        fig, 8, 632, "a", "Δτ estimation RMSE across nine core D × φ scenarios",
        subtitle="Columns group D = 3, 4, 8 donors/arm across NB dispersion φ = 0.05, 0.20, 0.50 (lower is better)",
    )
    ax_2a = fig.add_axes(pt_rect(fig, 118, 502, 384, 96))
    style_framed_ax(ax_2a, framed=True, grid="none")
    vals_a = np.asarray([by_code(k).dtau_rmse.to_numpy() for k in ("M7b", "M2a", "M1", "M4c", "M3", "M5", "M6")])
    names_a = ["ChronoSpec", "edgeR τ", "Plug-in τ", "limma-voom τ", "edgeR + ashr τ", "seismic", "Prior prototype"]
    ax_2a.pcolormesh(vals_a, cmap=CM_SEQ_WARM, norm=Normalize(0.035, 0.285), edgecolors="white", lw=0.55)
    ax_2a.plot([3.0, 3.0], [0.0, 7.0], color=INK, lw=1.1, zorder=4)
    _draw_9scenario_heatmap(fig, ax_2a, vals_a, names_a, CM_SEQ_WARM, Normalize(0.035, 0.285), lambda v: f"{v:.3f}")
    for j_d, d_n in enumerate((3, 4, 8)):
        fig_text(fig, 118 + (j_d + 0.5) * 128.0, 604, f"D = {d_n} donors/arm (φ = 0.05, 0.20, 0.50)",
                 size=6.8, weight="bold", color=BLUE, ha="center")

    # ── Panel b: ChronoSpec 95% Interval Coverage ──
    panel_tag(
        fig, 8, 474, "b", "ChronoSpec 95% confidence interval coverage (%)",
        subtitle=r"Nominal 95% target across homogeneous null $\tau_0$ and dynamic Δτ",
    )
    ax_2b = fig.add_axes(pt_rect(fig, 118, 386, 384, 62))
    style_framed_ax(ax_2b, framed=True, grid="none")
    cs_df = by_code("M7b")
    cov = 100.0 * cs_df[["tau0_ci95_cov_h0a", "ci95_cov_all", "ci95_cov_h0", "ci95_cov_h1"]].to_numpy().T
    ax_2b.pcolormesh(cov, cmap=CM_DIV_BWR, norm=Normalize(90.0, 100.0), edgecolors="white", lw=0.55)
    ax_2b.plot([3.0, 3.0], [0.0, 4.0], color=INK, lw=1.1, zorder=4)
    _draw_9scenario_heatmap(fig, ax_2b, cov, [r"Homogeneous null $\tau_0$", "All genes Δτ", "Null Δτ", "Remodeled Δτ"],
                            CM_DIV_BWR, Normalize(90.0, 100.0), lambda v: f"{v:.1f}")

    # ── Panel c: 3-Facet Violin + Box + 9-Scenario Power & FDP ──
    panel_tag(
        fig, 8, 356, "c", "Stratified lineage power and realized vector FDP at BH q < 0.05",
        subtitle="9 scenarios per method (color encodes φ = 0.05 / 0.20 / 0.50; shape encodes D = 3 / 4 / 8 donors)",
    )
    codes_c = ["M7b", "M7a", "M4b", "M4d", "M4c", "M2c"]
    names_c = ["ChronoSpec vector", "ChronoSpec scalar", "edgeR-QLF blocked",
               "DESeq2 LRT blocked", "limma-voom blocked", "edgeR τ (VST)"]
    cx2 = [118, 250, 382]
    for j_f, (col_f, f_title) in enumerate([
        ("tpr_q005_rare_h1", "Rare-lineage TPR (%)"),
        ("tpr_q005_abund_h1", "Abundant-lineage TPR (%)"),
        ("realized_fdp_vector", "Realized vector FDP (%)"),
    ]):
        ax_c = fig.add_axes(pt_rect(fig, cx2[j_f], 196, 120, 124))
        style_framed_ax(ax_c, framed=True, grid="x")
        add_facet_strip(fig, ax_c, f_title, height_pt=11.5, bg="#DCEEEB" if j_f == 0 else STRIP_BG, fontsize=6.9)
        mat_c = np.array([by_code(m)[col_f].to_numpy() * 100.0 for m in codes_c])
        vp_c = ax_c.violinplot(list(mat_c), positions=np.arange(6), vert=False, widths=0.58, showextrema=False)
        style_violin_parts(vp_c, [TEAL_FILL] + [BLUE_FILL] * 5, [TEAL] + [BLUE] * 5, alpha=0.35, lw=0.55)
        ax_c.boxplot(list(mat_c), positions=np.arange(6), vert=False, widths=0.22, **box_props(edge=SLATE, lw=0.55))
        if j_f == 2:
            ax_c.axvline(5.0, color=CORAL, ls="--", lw=0.8, zorder=2)
        for k_s in range(9):
            ax_c.scatter(mat_c[:, k_s], np.arange(6) + (k_s // 3 - 1) * 0.16,
                         color=[TEAL, BLUE, CORAL][k_s % 3], marker=["o", "s", "^"][k_s // 3],
                         s=13, edgecolors="white", lw=0.35, zorder=5)
        ax_c.set_ylim(5.55, -0.55)
        ax_c.set_xlim((-3, 103) if j_f < 2 else (-0.8, 21.5))
        ax_c.set_xticks([0, 50, 100] if j_f < 2 else [0, 5, 10, 15, 20])
        ax_c.set_yticks(np.arange(6), names_c if j_f == 0 else [""] * 6)
        ax_c.tick_params(labelsize=6.6, pad=1.8)
        if j_f == 0:
            ax_c.get_yticklabels()[0].set_color(TEAL)
            ax_c.get_yticklabels()[0].set_fontweight("bold")

    # ── Panel d: Vector AUPRC Across 9 Scenarios ──
    panel_tag(
        fig, 8, 166, "d", "Vector remodeling precision–recall AUPRC across nine scenarios",
        subtitle="ChronoSpec vector ranks #1 in 9/9 scenarios (mean AUPRC = 0.7706)",
    )
    ax_2d = fig.add_axes(pt_rect(fig, 118, 34, 384, 102))
    style_framed_ax(ax_2d, framed=True, grid="none")
    vals_d = np.asarray([by_code(k).auprc_vector.to_numpy() for k in codes_c])
    ax_2d.pcolormesh(vals_d, cmap=CM_SEQ_TEAL, norm=Normalize(0.42, 0.95), edgecolors="white", lw=0.55)
    ax_2d.plot([3.0, 3.0], [0.0, 6.0], color=INK, lw=1.1, zorder=4)
    _draw_9scenario_heatmap(fig, ax_2d, vals_d, names_c, CM_SEQ_TEAL, Normalize(0.42, 0.95), lambda v: f"{v:.3f}")
    ax_2d.set_xlabel("NB dispersion φ within D = 3, 4, 8 donor blocks", labelpad=2.5)

    return fig, []


def build_supp_fig3():
    audit = read_json(D / "v40_p2_3_loco_sri_bbb_summary.json")
    files = [T / "v40_Spillover_Causal_LOCO_and_Human.csv", D / "v40_cns_spillover_trajectories.csv"]
    for p in files:
        verify_digest(p, audit["sha256"][p.name])
    table, curves = map(pd.read_csv, files)

    fig = make_canvas(576.0)
    _gs = GridSpec(3, 2, figure=fig, width_ratios=[1.1, 1.0], height_ratios=[1.0, 1.2, 1.0])

    # ── Panel a: Leave-One-Cohort-Out Prediction Error (Honest Negative) ──
    panel_tag(
        fig, 8, 562, "a", "Leave-one-cohort-out glial ODE prediction error",
        subtitle="Self-relaxation null achieves lowest RMSE across 6/6 causal zero-lookahead & trapezoidal comparisons",
    )
    loco = table.loc[table.cohort.eq("LOCO")].pivot(index=["causal_flux", "target_lineage"], columns="model", values="LOCO_RMSE")
    scores = np.array([loco.loc[(mode, lin), ["M0", "M1", "M2"]].values for mode in (True, False) for lin in ("ASC", "Resident_MG", "Pooled")], float)
    assert (scores.argmin(1) == 0).all()
    ax_3a = fig.add_axes(pt_rect(fig, 146, 424, 356, 110))
    style_framed_ax(ax_3a, framed=True, grid="x")
    ax_3a.axhline(2.5, color=INK, lw=0.75, ls="--", zorder=1)
    y_lbls = [
        "Causal flux · Astrocytes", "Causal flux · Microglia", "Causal flux · Pooled glia",
        "Trapezoidal · Astrocytes", "Trapezoidal · Microglia", "Trapezoidal · Pooled glia",
    ]
    for i_r, vals in enumerate(scores):
        ax_3a.fill_betweenx([i_r - 0.18, i_r + 0.18], float(vals.min()), float(vals.max()),
                            color=SLATE_LIGHT, alpha=0.24, lw=0, zorder=1)
        for j_m, (m_lbl, m_col, m_mk) in enumerate([
            ("Self-relaxation null", TEAL, "D"),
            ("Linear spillover ODE", BLUE, "o"),
            ("Hill spillover ODE", CORAL, "^"),
        ]):
            ax_3a.scatter([vals[j_m]], [i_r + (j_m - 1) * 0.16], s=22, marker=m_mk, color=m_col,
                          edgecolors="white", lw=0.45, zorder=4, label=m_lbl if i_r == 0 else None)
        ax_3a.text(float(vals[0]) - 0.014, i_r - 0.12, f"{vals[0]:.3f}", ha="right", va="center",
                   fontsize=6.4, fontweight="bold", color=TEAL)
    ax_3a.set_xlim(0.45, 1.15)
    ax_3a.set_ylim(5.55, -0.85)
    ax_3a.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1])
    ax_3a.set_yticks(np.arange(6), y_lbls)
    ax_3a.tick_params(axis="y", labelsize=6.65)
    ax_3a.set_xlabel("Held-out leave-one-cohort-out RMSE", labelpad=2.5)
    ax_3a.legend(loc="upper right", ncol=3, fontsize=6.3, columnspacing=0.6)

    # ── Panel b: 2-Facet CNS Spillover Flux & Reactive Glial State Trajectories ──
    panel_tag(
        fig, 8, 390, "b", "Longitudinal spillover flux & reactive glial trajectories",
        subtitle="7 murine CNS cohort-regions from 0 h to 6 mo (solid: astrocytes; dashed: microglia)",
    )
    tags = ["GSE180862_Cortex", "GSE180862_Hippocampus", "GSE247339_Cortex",
            "GSE247339_Hippocampus", "GSE226207", "GSE269748_CCI", "GSE277487"]
    short_t = ["180862 ctx", "180862 hip", "247339 ctx", "247339 hip", "226207 SWI", "269748 CCI", "277487 STBI"]
    tints = [BLUE, "#3D7A9E", TEAL, "#4D8E53", PURPLE, CORAL, INK]
    mks = ["o", "s", "^", "v", "D", "P", "X"]
    for k_f, (col_f, f_title, y_lim) in enumerate([
        ("spillover_flux", "Upstream spillover flux", (-0.04, 1.06)),
        ("target_state", "Reactive glial state score", (-0.15, 3.05)),
    ]):
        ax_b = fig.add_axes(pt_rect(fig, 42 + k_f * 248, 212, 212, 136))
        style_framed_ax(ax_b, framed=True, grid="both")
        add_facet_strip(fig, ax_b, f_title, height_pt=11.5, bg=STRIP_BG, fontsize=7.0)
        ax_b.set_xscale("symlog", linthresh=6)
        asc_all = curves[curves.target_lineage == "ASC"].groupby("time_hours")[col_f].max()
        ax_b.fill_between(asc_all.index.to_numpy(), 0, asc_all.to_numpy(), color=PALE_TEAL, alpha=0.35, lw=0, zorder=0)
        for (coh, lin), r_c in curves.groupby(["cohort", "target_lineage"]):
            r_c = r_c.sort_values("time_hours")
            j_c = tags.index(coh)
            is_asc = lin == "ASC"
            ax_b.plot(r_c.time_hours, r_c[col_f], ls="-" if is_asc else "--", lw=0.95, color=tints[j_c],
                      label=short_t[j_c] if (k_f == 0 and is_asc) else None, zorder=3)
            ax_b.scatter(r_c.time_hours, r_c[col_f], s=14, marker=mks[j_c],
                         facecolor=tints[j_c] if is_asc else "white", edgecolor=tints[j_c], lw=0.65, zorder=4)
        ax_b.set_xlim(-0.4, 5600)
        ax_b.set_ylim(*y_lim)
        ax_b.set_xticks([0, 6, 24, 72, 168, 504, 4320], ["0", "6h", "1d", "3d", "7d", "21d", "6m"])
        ax_b.set_xlabel("Time post-injury", labelpad=2)
        if k_f == 0:
            ax_b.legend(loc="upper right", ncol=2, fontsize=5.95, columnspacing=0.45, handletextpad=0.25)

    # ── Panel c: GSE63808 Human Hippocampus Cross-Platform Validation (n = 129) ──
    pts = pd.DataFrame(audit["human"]["hippocampus"]).set_index("gsm", verify_integrity=True)
    x_c, y_c = pts.spillover.to_numpy(), pts.synaptic.to_numpy()
    pear, spr = stats.pearsonr(x_c, y_c), stats.spearmanr(x_c, y_c)
    panel_tag(
        fig, 8, 174, "c", "Human surgical hippocampus (GSE63808)",
        subtitle=f"n = 129 patients (Pearson r = {pear[0]:.3f}, P = {pear[1]:.3f}; Spearman P = {spr[1]:.3f})",
    )
    ax_3c = fig.add_axes(pt_rect(fig, 42, 32, 198, 114))
    style_framed_ax(ax_3c, framed=True, grid="both")
    ax_3c.scatter(x_c, y_c, s=14, color=BLUE, alpha=0.72, edgecolors="white", lw=0.35, zorder=3)
    sl, ic = np.polyfit(x_c, y_c, 1)
    xx = np.linspace(x_c.min(), x_c.max(), 120)
    fit_y = ic + sl * xx
    se_y = np.sqrt(np.sum((y_c - ic - sl * x_c) ** 2) / (len(x_c) - 2) * (1.0 / len(x_c) + (xx - x_c.mean()) ** 2 / np.sum((x_c - x_c.mean()) ** 2)))
    ci_y = stats.t.ppf(0.975, len(x_c) - 2) * se_y
    ax_3c.fill_between(xx, fit_y - ci_y, fit_y + ci_y, color=CORAL_FILL, alpha=0.22, lw=0, zorder=2)
    ax_3c.plot(xx, fit_y, color=CORAL, lw=1.2, zorder=4)
    ax_3c.set_xlim(-0.45, 0.60)
    ax_3c.set_ylim(-1.75, 1.75)
    ax_3c.set_yticks([-1.5, -0.75, 0.0, 0.75, 1.5])
    ax_3c.set_xlabel("Disjoint spillover score (z)", labelpad=2)
    ax_3c.set_ylabel("Synaptic integrity score (z)", labelpad=2.5)

    # ── Panel d: FACS-Sorted Glia vs Droplet Concordance (GSE167459) ──
    panel_tag(
        fig, 256, 174, "d", "Sorted glia vs droplet concordance",
        subtitle="GSE167459 FACS microglia & astrocytes across 3 CNS benchmarks",
    )
    fac = table[(table.cohort == "GSE167459") & (table.method == "spearman")].set_index("metric")
    ax_3d = fig.add_axes(pt_rect(fig, 336, 32, 166, 114))
    style_framed_ax(ax_3d, framed=True, grid="x")
    ax_3d.axvline(0.0, color=SLATE, ls="--", lw=0.75, zorder=1)
    b_rows = ["180862 cortex", "180862 hipp.", "247339 cortex"]
    mat_d = np.array([[fac.loc[f"{q}_{suf}", "estimate"] for suf in ("tau0", "tau7d", "delta")] for q in tags[:3]])
    for i_b in range(3):
        ax_3d.fill_betweenx([i_b - 0.20, i_b + 0.20], float(mat_d[i_b].min()), float(mat_d[i_b].max()),
                            color=PALE_BLUE, alpha=0.8, lw=0, zorder=1)
    for j_s, (s_lbl, s_col, s_mk) in enumerate([(r"Baseline $\tau_0$", BLUE, "o"), ("Day 7 τ", PURPLE, "^"), ("Dynamic Δτ", CORAL, "D")]):
        ax_3d.scatter(mat_d[:, j_s], np.arange(3) + (j_s - 1) * 0.16, s=22, marker=s_mk, color=s_col,
                      edgecolors="white", lw=0.45, zorder=4, label=s_lbl)
    ax_3d.set_xlim(-0.16, 0.68)
    ax_3d.set_ylim(2.55, -1.30)
    ax_3d.set_xticks([0.0, 0.2, 0.4, 0.6])
    ax_3d.set_yticks(np.arange(3), b_rows)
    ax_3d.tick_params(axis="y", labelsize=6.75)
    ax_3d.set_xlabel("Cross-platform Spearman ρ", labelpad=2)
    ax_3d.legend(loc="upper center", ncol=3, fontsize=5.8, columnspacing=0.45, handletextpad=0.2)

    return fig, []


def build_supp_fig4(master, atlas):
    fig = make_canvas(548.0)
    _gs = GridSpec(3, 2, figure=fig, width_ratios=[1.0, 1.15], height_ratios=[1.0, 1.2, 1.05])

    # ── Panel a: Mouse Hippocampal Bulk Timecourse (GSE319769) ──
    bulk = master["bulk"]["GSE319769"]["groups"]
    days = np.array([3, 7, 14])
    r_b = pd.DataFrame([bulk[f"{k}d"] for k in days])
    panel_tag(
        fig, 8, 534, "a", "Mouse hippocampal bulk RNA-seq validation (GSE319769)",
        subtitle="Percentage of remodeled genes differentially expressed at BH q < 0.05 (6 injured vs 6 saline mice per timepoint)",
    )
    ax_4a = fig.add_axes(pt_rect(fig, 44, 404, 458, 102))
    style_framed_ax(ax_4a, framed=True, grid="both")
    tot_pct = 100.0 * r_b.n_practical_shifted.to_numpy() / r_b.n_practical_tested.to_numpy()
    ax_4a.fill_between(days, 0.0, tot_pct, color=PALE_TEAL, alpha=0.55, lw=0, zorder=1)
    for col_k, lbl_k, col_c, mk_k, ls_k in [
        ("n_practical_shifted", "Total DE share", INK, "o", "-"),
        ("n_up", "Upregulated", TEAL, "^", "--"),
        ("n_down", "Downregulated", CORAL, "v", ":"),
    ]:
        pct = 100.0 * r_b[col_k].to_numpy() / r_b.n_practical_tested.to_numpy()
        ax_4a.plot(days, pct, color=col_c, lw=1.25, ls=ls_k, label=lbl_k, zorder=3)
        ax_4a.scatter(days, pct, s=24, marker=mk_k, color=col_c, edgecolors="white", lw=0.5, zorder=4)
    for i_d, row_d in enumerate(r_b.itertuples()):
        ax_4a.text(days[i_d], tot_pct[i_d] + 3.8,
                   f"{row_d.n_practical_shifted:,}/{row_d.n_practical_tested:,} ({tot_pct[i_d]:.1f}%)",
                   ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=INK)
    ax_4a.set_xlim(2.0, 15.2)
    ax_4a.set_ylim(-2.0, 74.0)
    ax_4a.set_xticks(days, ["Day 3", "Day 7", "Day 14"])
    ax_4a.set_yticks([0, 20, 40, 60])
    ax_4a.set_ylabel("DE remodeled genes (%)", labelpad=2.5)
    ax_4a.legend(loc="upper right", ncol=3, fontsize=6.4, columnspacing=0.8)

    # ── Panel b: 4-Facet GSE269748 Multi-Severity & Chronicity Remodeling ──
    panel_tag(
        fig, 8, 370, "b", "GSE269748 remodeling calls across injury severity and chronicity",
        subtitle="6 injury arms vs naive control across the four Shapley remodeling mechanisms",
    )
    sub26 = atlas[atlas.cohort == "GSE269748"].set_index("contrast_t1").loc[SEV]
    rows26 = ["24 h mild CHI", "24 h contra. CCI", "24 h ipsi. CCI", "24 h CCI + shock", "7 d CCI", "6 mo CCI"]
    bx4 = [108, 209, 310, 411]
    for j_m, (mc, m_title, c_st, c_fl, mk_m) in enumerate(zip(MECH_COLS, MECH_TITLES, MECH_STROKES, MECH_FILLS, MECH_MARKERS)):
        ax_b = fig.add_axes(pt_rect(fig, bx4[j_m], 216, 91, 118))
        style_framed_ax(ax_b, framed=True, grid="x")
        add_facet_strip(fig, ax_b, m_title, height_pt=11.5, bg=STRIP_BG, fg=c_st, fontsize=6.8)
        vals_m = sub26[mc].to_numpy()
        for i_r, vm in enumerate(vals_m):
            ax_b.fill_betweenx([i_r - 0.20, i_r + 0.20], 0.0, float(vm), color=c_fl, alpha=0.34, lw=0, zorder=2)
        ax_b.scatter(vals_m, np.arange(6), s=20, marker=mk_m, color=c_st, edgecolors="white", lw=0.45, zorder=4)
        ax_b.set_xlim(-180, 4250)
        ax_b.set_ylim(5.55, -0.55)
        ax_b.set_xticks([0, 2000, 4000], ["0", "2k", "4k"])
        ax_b.set_yticks(np.arange(6), rows26 if j_m == 0 else [""] * 6)
        ax_b.tick_params(labelsize=6.55, pad=1.8)

    # ── Panel c: Human-Mouse Overlap Sensitivity ──
    items = [master["conserved"][k]["n_overlap"] for k in ("mouse_sc_sn", "mouse_sc_sn_without_GSE269748")]
    panel_tag(
        fig, 8, 182, "c", "Human–mouse conserved overlap",
        subtitle="Sensitivity to excluding mixed-region GSE269748",
    )
    ax_4c = fig.add_axes(pt_rect(fig, 102, 34, 134, 118))
    style_framed_ax(ax_4c, framed=True, grid="x")
    for i_o, (ov_lbl, ov_n, c_o) in enumerate([("With GSE269748", items[0], TEAL), ("Excl. GSE269748", items[1], BLUE)]):
        ax_4c.fill_betweenx([i_o - 0.20, i_o + 0.20], 0.0, float(ov_n), color=TEAL_FILL if i_o == 0 else BLUE_FILL, alpha=0.32, lw=0)
        ax_4c.scatter([ov_n], [i_o], s=26, marker="D", color=c_o, edgecolors="white", lw=0.5, zorder=4)
        ax_4c.text(ov_n + 6, i_o, str(ov_n), va="center", fontsize=7.0, fontweight="bold", color=c_o)
    ax_4c.set_xlim(0, 224)
    ax_4c.set_ylim(1.65, -0.65)
    ax_4c.set_xticks([0, 100, 200])
    ax_4c.set_yticks([0, 1], ["With GSE269748", "Excl. GSE269748"])
    ax_4c.tick_params(axis="y", labelsize=6.7)
    ax_4c.set_xlabel("Shared remodeled orthologs", labelpad=2.5)

    # ── Panel d: High-Dimensional 15,551-Gene Human Bulk vs snRNA-seq Concordance ──
    hc = dict(np.load(CACHE_DIR / "suppfig4d_human_concordance.npz", allow_pickle=True))
    bx_raw, sy_h, pr_h = hc["bulk_x"], hc["sc_log10_cpm"], hc["is_practical"]
    bx_h = np.log10(1.0 + np.maximum(bx_raw, 0.0)) if bx_raw.max() > 50.0 else bx_raw
    rho_all, rho_pr = float(hc["rho_all"][0]), float(hc["rho_practical"][0])
    panel_tag(
        fig, 250, 182, "d", "Human bulk vs snRNA-seq concordance",
        subtitle=f"15,551 genes (ρ = {rho_all:.3f}); 243 remodeled (ρ = {rho_pr:.3f})",
    )
    ax_4d = fig.add_axes(pt_rect(fig, 286, 34, 212, 118))
    style_framed_ax(ax_4d, framed=True, grid="both")
    ax_4d.scatter(bx_h[~pr_h], sy_h[~pr_h], s=1.0, color=SLATE_LIGHT, alpha=0.20, linewidths=0, zorder=2, label="All shared (15,551)")
    ax_4d.scatter(bx_h[pr_h], sy_h[pr_h], s=7.5, color=TEAL, alpha=0.78, edgecolors="white", lw=0.25, zorder=4, label="Remodeled (243)")
    gx_d, gy_d = np.meshgrid(np.linspace(np.percentile(bx_h, 1), np.percentile(bx_h, 99), 36),
                             np.linspace(0.05, np.percentile(sy_h, 99), 36))
    kde_d = stats.gaussian_kde(np.vstack([bx_h, sy_h]), bw_method=0.22)(np.vstack([gx_d.ravel(), gy_d.ravel()])).reshape(gx_d.shape)
    ax_4d.contour(gx_d, gy_d, kde_d, levels=np.quantile(kde_d, [0.75, 0.92]), colors=[BLUE], linewidths=0.55, zorder=3)
    sl_d, ic_d = np.polyfit(bx_h[pr_h], sy_h[pr_h], 1)
    xx_d = np.linspace(float(np.percentile(bx_h, 0.5)), float(np.percentile(bx_h, 99.5)), 80)
    ax_4d.plot(xx_d, ic_d + sl_d * xx_d, color=CORAL, lw=1.1, zorder=5)
    x_lo_d, x_hi_d = float(np.percentile(bx_h, 0.2)), float(np.percentile(bx_h, 99.8)) + 0.12
    ax_4d.set_xlim(x_lo_d, x_hi_d)
    ax_4d.set_ylim(-0.05, float(np.percentile(sy_h, 99.9)) + 0.45)
    xt_d = [v for v in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0) if x_lo_d + 0.12 <= v <= x_hi_d - 0.18]
    ax_4d.set_xticks(xt_d)
    ax_4d.set_xlabel(r"GSE63808 hippocampal $\log_{10}(\mathrm{intensity}+1)$", labelpad=2)
    ax_4d.set_ylabel(r"GSE209552 $\log_{10}(\mathrm{CPM}+1)$", labelpad=2)
    ax_4d.legend(loc="upper left", fontsize=6.15, markerscale=1.4, handletextpad=0.25)

    return fig, []


def build_supp_fig5():
    meta = read_json(D / "v40_p2_2_benchmark_summary.json")
    src = T / "v40_Table3_Matched_Translational_Benchmark.csv"
    verify_digest(src, meta["output_sha256"]["tables/" + src.name])
    bench = pd.read_csv(src)
    bench["code"] = bench.feature_set.str.split("_").str[0]
    pure, all11 = sorted(meta["cv"], reverse=True)
    classifiers = ["L2_LogReg", "LR_LGBM_Blend_50_50", "LightGBM"]
    clf_names = ["L2 logistic", "50/50 blend", "LightGBM"]
    sets = [
        "Static covar.", "+ Static Yanai τ", "+ sc seismic",
        "+ DE/hub/path.", "+ edgeR dyn. τ", "+ ChronoSpec", "Full combined",
    ]
    q = bench[bench.benchmark_subset.eq(all11) & bench.code.str.startswith("F")].copy()
    assert len(q) == 21 and q.n_targets.eq(2343).all()

    fig = make_canvas(638.0)
    _gs = GridSpec(4, 2, figure=fig, width_ratios=[1.0, 1.0], height_ratios=[1.15, 1.15, 0.8, 0.8])

    # ── Panel a: 3-Facet Matched Classifiers Across All 11 Indications ──
    panel_tag(
        fig, 8, 624, "a", "Matched classifiers across all 11 neuroimmune indications",
        subtitle="2,343 targets (503 positives, 1,294 paralog families; 95% family-bootstrap CI)",
    )
    ax_x = [104, 238, 372]
    for j_c, (clf, c_lbl, c_st, c_fl, mk_c) in enumerate(zip(
        classifiers, clf_names, [TEAL, BLUE, PURPLE], [TEAL_FILL, BLUE_FILL, PURPLE_FILL], ["o", "s", "D"]
    )):
        ax_a = fig.add_axes(pt_rect(fig, ax_x[j_c], 468, 122, 118))
        style_framed_ax(ax_a, framed=True, grid="x")
        add_facet_strip(fig, ax_a, c_lbl, height_pt=11.5, bg="#DCEEEB" if j_c == 0 else STRIP_BG, fg=c_st if j_c == 0 else INK, fontsize=6.9)
        blk = q[q.classifier == clf].sort_values("code").reset_index(drop=True)
        ax_a.axvline(float(blk.loc[0, "auprc"]), color=SLATE_LIGHT, ls="--", lw=0.65, zorder=1)
        ax_a.fill_betweenx([4.52, 5.48], 0.215, 0.455, color=PALE_TEAL, alpha=0.8, lw=0, zorder=0)
        for i_r, row_r in blk.iterrows():
            ax_a.fill_betweenx([i_r - 0.18, i_r + 0.18], float(row_r.auprc_95ci_low), float(row_r.auprc_95ci_high),
                               color=c_fl, alpha=0.36 if i_r == 5 else 0.24, lw=0, zorder=2)
            ax_a.scatter([row_r.auprc], [i_r], s=22 if i_r == 5 else 15, marker=mk_c, color=c_st,
                         edgecolors="white", lw=0.45, zorder=4)
        ax_a.set_xlim(0.215, 0.455)
        ax_a.set_ylim(6.55, -0.55)
        ax_a.set_xticks([0.25, 0.35, 0.45])
        ax_a.set_yticks(np.arange(7), sets if j_c == 0 else [""] * 7)
        ax_a.tick_params(labelsize=6.55, pad=1.8)
        if j_c == 0:
            ax_a.get_yticklabels()[5].set_color(TEAL)
            ax_a.get_yticklabels()[5].set_fontweight("bold")

    # ── Panel b: 2-Facet Standalone Single-Feature L2 Logistic Models ──
    panel_tag(
        fig, 8, 438, "b", "Standalone single-metric L2 logistic models",
        subtitle="Pure CNS (2,068 targets) vs all 11 indications (2,343 targets)",
    )
    singles = bench[(bench.classifier == classifiers[0]) & bench.code.str.startswith("S")].copy()
    s_names = [
        "Static Yanai τ", "sc seismic (baseline)", "sc seismic |change|",
        r"Pseudobulk $|\log_2\mathrm{FC}|$", "Pathway coupling", "Network hub",
        "edgeR |Δτ|", "ChronoSpec |Δτ|", "Open Targets score",
    ]
    roc_order = None
    for j_m, (met, m_title, x_lim, x_tks) in enumerate([
        ("directional_auroc", "Directional AUROC", (0.32, 0.66), [0.35, 0.45, 0.55, 0.65]),
        ("auprc", "Out-of-fold AUPRC", (0.13, 0.28), [0.15, 0.20, 0.25]),
    ]):
        piv = singles.pivot(index="code", columns="benchmark_subset", values=met).loc[:, [pure, all11]]
        if j_m == 0:
            piv = piv.sort_values(all11, ascending=False)
            roc_order = piv.index
        else:
            piv = piv.reindex(roc_order)
        ax_b = fig.add_axes(pt_rect(fig, 118 + j_m * 198, 282, 180, 122))
        style_framed_ax(ax_b, framed=True, grid="x")
        add_facet_strip(fig, ax_b, m_title, height_pt=11.5, bg=STRIP_BG, fontsize=6.9)
        y_s = [s_names[int(c[1:]) - 1] for c in piv.index]
        for i_s, (_, row_s) in enumerate(piv.iterrows()):
            v_p, v_a = float(row_s.iloc[0]), float(row_s.iloc[1])
            ax_b.fill_betweenx([i_s - 0.16, i_s + 0.16], min(v_p, v_a), max(v_p, v_a), color=SLATE_LIGHT, alpha=0.28, lw=0)
            ax_b.scatter([v_p], [i_s - 0.10], s=18, marker="o", color=BLUE, edgecolors="white", lw=0.4, zorder=4,
                         label="Pure CNS" if (j_m == 0 and i_s == 0) else None)
            ax_b.scatter([v_a], [i_s + 0.10], s=20, marker="D", color=TEAL, edgecolors="white", lw=0.4, zorder=5,
                         label="All 11" if (j_m == 0 and i_s == 0) else None)
        ax_b.set_xlim(*x_lim)
        ax_b.set_ylim(8.55, -0.55)
        ax_b.set_xticks(x_tks)
        ax_b.set_yticks(np.arange(9), y_s if j_m == 0 else [""] * 9)
        ax_b.tick_params(labelsize=6.5, pad=1.8)
        if j_m == 0:
            ax_b.legend(loc="lower right", fontsize=6.15, handletextpad=0.25)

    # ── Panels c & d: Same-Input 15-Feature Scalar Specificity Parity (CNS & All 11) ──
    for j_sub, (subset_k, p_let, y_tag, y_ax, p_title, p_sub) in enumerate([
        (pure, "c", 252, 148, "Same-input scalar specificity parity in pure CNS",
         "15 matched features across 4 cohorts (ChronoSpec same-input vs edgeR dynamic τ)"),
        (all11, "d", 124, 22, "Same-input scalar specificity parity across 11 indications",
         "15 matched features across 2,343 targets (95% CI & paired bootstrap P)"),
    ]):
        if j_sub == 0:
            panel_tag(fig, 8, y_tag, "c", p_title, subtitle=p_sub)
        else:
            panel_tag(fig, 8, y_tag, "d", p_title, subtitle=p_sub)
        matched = pd.DataFrame(meta["cv"][subset_k]["matched_sensitivity"]).set_index("classifier")
        edge = bench[(bench.benchmark_subset == subset_k) & (bench.code == "F4")].set_index("classifier")
        for k_m, (met, f_head, x_lim, x_tks) in enumerate([
            ("auroc", "Directional AUROC", (0.515, 0.835), [0.55, 0.65, 0.75]),
            ("auprc", "Out-of-fold AUPRC", (0.185, 0.495), [0.20, 0.30, 0.40]),
        ]):
            ax_cd = fig.add_axes(pt_rect(fig, 84 + k_m * 218, y_ax, 198, 68))
            style_framed_ax(ax_cd, framed=True, grid="x")
            add_facet_strip(fig, ax_cd, f_head, height_pt=11.0, bg=STRIP_BG, fontsize=6.8)
            val_col = "directional_auroc" if met == "auroc" else "auprc"
            for i_c, clf in enumerate(classifiers):
                for fr, dy, c_st, c_fl, mk, lbl_m in [
                    (matched, -0.17, TEAL, TEAL_FILL, "o", "ChronoSpec (same-input)"),
                    (edge, 0.17, CORAL, CORAL_FILL, "s", "edgeR dynamic τ"),
                ]:
                    r_m = fr.loc[clf]
                    v_m, lo_m, hi_m = float(r_m[val_col]), float(r_m[f"{met}_95ci_low"]), float(r_m[f"{met}_95ci_high"])
                    ax_cd.fill_betweenx([i_c + dy - 0.11, i_c + dy + 0.11], lo_m, hi_m, color=c_fl, alpha=0.34, lw=0, zorder=2)
                    ax_cd.scatter([v_m], [i_c + dy], s=18, marker=mk, color=c_st, edgecolors="white", lw=0.4, zorder=4,
                                  label=lbl_m if (j_sub == 0 and k_m == 0 and i_c == 0) else None)
                pv = float(matched.loc[clf, f"paired_bootstrap_p_{met}_vs_F4"])
                ax_cd.text(x_lim[1] - 0.008, i_c, f"P={pv:.2f}", ha="right", va="center", fontsize=6.25, color=MUTED)
            ax_cd.set_xlim(*x_lim)
            ax_cd.set_ylim(3.25 if j_sub == 0 else 2.55, -0.55)
            ax_cd.set_xticks(x_tks)
            ax_cd.set_yticks(np.arange(3), clf_names if k_m == 0 else ["", "", ""])
            ax_cd.tick_params(labelsize=6.55, pad=1.8)
            if j_sub == 0 and k_m == 0:
                ax_cd.legend(loc="lower left", ncol=2, fontsize=5.8, columnspacing=0.6, handletextpad=0.25)

    return fig, []


def build_supp_fig6():
    ledger = pd.read_csv(T / "v40_ClinicalTrials_Full_PRISMA_Ledger.csv").set_index("NCT_ID", verify_integrity=True)
    audit = pd.read_csv(T / "v40_ClinicalTrials_Target_Audit.csv").set_index("NCT_ID", verify_integrity=True)
    ex = pd.read_csv(T / "v40_Table1_Target_ChronoBBB_Exemplars.csv")
    status = ledger.v40_PRISMA_Disposition
    groups = [ledger[status.str.startswith(k)] for k in ("Descriptive", "Excluded", "Prospective", "Evaluable")]
    counts = list(map(len, groups))
    assert counts == [162, 31, 19, 18]
    score = "v40_MinTau_WithHuman"
    fail = "Scientific_Translational_Failure"
    med = float(audit[score].median())
    low = audit[score] < med
    tests = [audit[low], audit[~low]]
    ct = [[int(g[fail].sum()), int(len(g) - g[fail].sum())] for g in tests]
    fish_p = float(stats.fisher_exact(ct)[1])
    mwu_p = float(stats.mannwhitneyu(audit[audit[fail] == 1][score], audit[audit[fail] == 0][score],
                                     alternative="two-sided", method="asymptotic")[1])

    fig = make_canvas(708.0)
    _gs = GridSpec(3, 2, figure=fig, width_ratios=[1.0, 1.1], height_ratios=[0.65, 0.85, 1.95])

    # ── Panel a: ClinicalTrials.gov PRISMA Screening Disposition ──
    panel_tag(
        fig, 8, 694, "a", "ClinicalTrials.gov PRISMA screening disposition",
        subtitle="230 matched registries partitioned into 4 non-overlapping categories",
    )
    ax_6a = fig.add_axes(pt_rect(fig, 178, 598, 324, 72))
    style_framed_ax(ax_6a, framed=True, grid="x")
    disp_lbls = [
        "Devices, rehab. or non-molecular",
        "Non-ABI, duplicate or excluded",
        "Ongoing censored ABI drug trials",
        "Evaluable completed ABI drug trials",
    ]
    for i_d, (n_d, c_st, c_fl) in enumerate(zip(counts, [SLATE, PURPLE, BLUE, TEAL], [SLATE_LIGHT, PURPLE_FILL, BLUE_FILL, TEAL_FILL])):
        ax_6a.fill_betweenx([i_d - 0.22, i_d + 0.22], 0.0, float(n_d), color=c_fl, alpha=0.36, lw=0, zorder=2)
        ax_6a.scatter([n_d], [i_d], s=24, marker="D", color=c_st, edgecolors="white", lw=0.5, zorder=4)
        ax_6a.text(n_d + 3.5, i_d, f"{n_d} ({100.0 * n_d / len(ledger):.1f}%)", va="center",
                   fontsize=6.5, fontweight="bold", color=c_st)
    ax_6a.set_xlim(0, 206)
    ax_6a.set_ylim(3.55, -0.55)
    ax_6a.set_xticks([0, 50, 100, 150, 200])
    ax_6a.set_yticks(np.arange(4), disp_lbls)
    ax_6a.tick_params(axis="y", labelsize=6.65)

    # ── Panel b: EPIC-unmix-Style Violin + Box + Swarm for 18 Evaluable ABI Trials ──
    panel_tag(
        fig, 8, 568, "b", "Evaluable ABI drug trials",
        subtitle=f"n = 18 (MWU P = {mwu_p:.3f}, Fisher P = {fish_p:.2f})",
    )
    ax_6b = fig.add_axes(pt_rect(fig, 76, 444, 168, 96))
    style_framed_ax(ax_6b, framed=True, grid="x")
    ax_6b.axvline(med, color=SLATE, ls="--", lw=0.75, zorder=1)
    t_arrs = [g[score].to_numpy() for g in tests]
    vp_6b = ax_6b.violinplot(t_arrs, positions=[0, 1], vert=False, widths=0.58, showextrema=False)
    style_violin_parts(vp_6b, [CORAL_FILL, TEAL_FILL], [CORAL, TEAL], alpha=0.35, lw=0.55)
    ax_6b.boxplot(t_arrs, positions=[0, 1], vert=False, widths=0.22, **box_props(edge=SLATE, lw=0.55))
    for i_t, g_t in enumerate(tests):
        vals_t = g_t[score].to_numpy()
        yy = i_t + swarm_offsets(vals_t, 0.020, 0.14)
        for k_f, mk_f, c_f, l_f in [(1, "D", CORAL, "Failure"), (0, "o", TEAL, "Unflagged")]:
            take = g_t[fail].eq(k_f).to_numpy()
            if np.any(take):
                ax_6b.scatter(vals_t[take], yy[take], s=20, marker=mk_f, color=c_f, edgecolors="white", lw=0.4, zorder=5,
                              label=l_f if i_t == 0 else None)
    ax_6b.set_xlim(0.05, 0.86)
    ax_6b.set_ylim(1.58, -0.78)
    ax_6b.set_xticks([0.2, 0.4, 0.6, 0.8])
    ax_6b.set_yticks([0, 1], [f"Low τ\n({ct[0][0]}/{len(tests[0])} fail)", f"High τ\n({ct[1][0]}/{len(tests[1])} fail)"])
    ax_6b.tick_params(axis="y", labelsize=6.65)
    ax_6b.set_xlabel("Min post-injury τ (mouse + human)", labelpad=2)
    ax_6b.legend(loc="upper right", ncol=2, fontsize=6.05, columnspacing=0.45, handletextpad=0.2)

    # ── Panel c: Ongoing Censored ABI Trials (Shaded Specificity-Erosion Scatter) ──
    cens = groups[2]
    assert (cens[score] < cens["v40_Murine_Tau0_NBEB"]).all()
    prof = cens.groupby(["v40_Murine_Tau0_NBEB", score], as_index=False).agg(
        n_trials=("Primary_Target_or_Module", "size"),
        target=("Primary_Target_or_Module", "first"),
    )
    panel_tag(
        fig, 256, 568, "c", "Ongoing censored ABI drug trials",
        subtitle=f"n = {len(cens)} trials across {len(prof)} modules (all below y = x)",
    )
    ax_6c = fig.add_axes(pt_rect(fig, 294, 444, 208, 96))
    style_framed_ax(ax_6c, framed=True, grid="both")
    ax_6c.fill_between([0.24, 0.96], [0.02, 0.02], [0.24, 0.96], color=PALE_CORAL, alpha=0.48, lw=0, zorder=0)
    ax_6c.plot([0.24, 0.96], [0.24, 0.96], ls="--", color=SLATE, lw=0.75, zorder=1)
    ax_6c.scatter(prof["v40_Murine_Tau0_NBEB"], prof[score], s=20 + 18 * (prof["n_trials"] - 1),
                  color=BLUE, alpha=0.86, edgecolors="white", lw=0.6, zorder=4)
    for tgt, lbl, dx, dy, ha in [
        ("EDNRB", "EDNRB", -0.04, -0.09, "right"),
        ("NR3C1", "NR3C1", 0.04, 0.02, "left"),
        ("SCN3A / SCN8A / SCN2A / SV2A", "SV2A/SCN (n=6)", -0.05, -0.10, "right"),
    ]:
        rr = prof[prof.target.eq(tgt)].iloc[0]
        x0, y0 = float(rr["v40_Murine_Tau0_NBEB"]), float(rr[score])
        ax_6c.plot([x0, x0 + dx * 0.8], [y0, y0 + dy * 0.8], color=SLATE, lw=0.55, zorder=3)
        ax_6c.text(x0 + dx, y0 + dy, lbl, fontsize=6.4, color=INK, ha=ha, va="center", fontweight="bold")
    ax_6c.set_xlim(0.24, 0.96)
    ax_6c.set_ylim(0.02, 0.96)
    ax_6c.set_xticks([0.3, 0.5, 0.7, 0.9])
    ax_6c.set_yticks([0.0, 0.3, 0.6, 0.9])
    ax_6c.set_xlabel(r"Baseline murine specificity $\tau_0$", labelpad=2)
    ax_6c.set_ylabel("Min post-injury τ", labelpad=2)

    # ── Panel d: 28 Contrasts x 17 Clinical Targets Post-Injury Specificity & Mechanism Panorama ──
    panel_tag(
        fig, 8, 412, "d", "Post-injury specificity τ and remodeling mechanisms across 17 clinical targets",
        subtitle="28 murine & human CNS contrasts (symbols mark practical BH q < 0.05 remodeling mechanisms; gray: unobservable)",
    )
    genes = "FOLH1 C3 TREM2 S1PR1 S1PR3 TNFRSF12A DAPP1 NLRP3 CSF1R CCR5 MMP9 EDNRB THRB PGRMC1 HDAC1 SV2A NFE2L2".split()
    idx_cols = ["cohort", "region", "contrast_t1", "target_gene"]
    ex_u = ex.drop_duplicates(idx_cols)
    keys, titles = [], []

    def add_blk(coh, reg, nm, ctr, lbls):
        for s_c, t_l in zip(ctr, lbls, strict=True):
            keys.append((coh, reg, s_c))
            titles.append(f"{nm} · {t_l}")

    for i_c in (0, 1):
        for reg in ("Cortex", "Hippocampus"):
            add_blk(CNS[i_c], reg, f"{CNS[i_c]} {reg.lower()[:4]}", ["24h_TBI", "7d_TBI", "21d_TBI"][:2 + i_c], ["24 h", "7 d", "21 d"][:2 + i_c])
    add_blk(CNS[2], "Cortex_SWI", "GSE226207 ctx", ["3d_SWI", "5d_SWI"], ["3 d", "5 d"])
    add_blk(CNS[3], "Cortex_Hippocampus_UpperQuad", "GSE269748", SEV, ["mild CHI", "contra CCI", "ipsi CCI", "CCI+shock", "CCI 7 d", "CCI 6 mo"])
    add_blk(CNS[4], "Cortex", "GSE277487 ctx", ["6h_STBI", "2d_STBI", "4d_STBI"], ["6 h", "2 d", "4 d"])
    add_blk("GSE330624", "Hippocampus", "GSE330624 KA", ["1t_KA", "3m_KA"], ["early", "3 mo"])
    add_blk("GSE167459", "Brain_unspecified", "GSE167459 FACS", ["FPI"], ["FPI"])
    add_blk(CNS[5], "Cortex", "GSE209552 human", ["Hyperacute_4_9h", "Acute_24_57h", "Subacute_84_192h", "TBI"], ["4–9 h", "24–57 h", "84–192 h", "pooled"])

    z_tau = ex_u.pivot(index=idx_cols[:3], columns="target_gene", values="tau_t1").loc[keys, genes].to_numpy(float)
    calls = ex_u.pivot(index=idx_cols[:3], columns="target_gene", values="practical_remodel_call").loc[keys, genes].to_numpy() == True
    mech = ex_u.pivot(index=idx_cols[:3], columns="target_gene", values="mechanism").loc[keys, genes].to_numpy()

    ax_6d = fig.add_axes(pt_rect(fig, 128, 18, 374, 316))
    style_framed_ax(ax_6d, framed=True, grid="none")
    cm_d = CM_SEQ_TEAL.with_extremes(bad="#D8DEE4")
    ax_6d.pcolormesh(np.ma.masked_invalid(z_tau), cmap=cm_d, vmin=0.0, vmax=1.0, edgecolors="white", lw=0.4)
    for y_div in (2, 4, 7, 10, 12, 18, 21, 23, 24):
        ax_6d.axhline(y_div, lw=1.25, color="white", zorder=3)
    for j_e, ev in enumerate(MECH_EVENTS):
        yy, xx = np.where(calls & (mech == ev))
        ax_6d.scatter(xx + 0.5, yy + 0.5, s=16, marker=MECH_MARKERS[j_e], facecolor="white",
                      edgecolor=INK, lw=0.65, zorder=4, label=MECH_TITLES[j_e])
    ax_6d.set_xlim(0, 17)
    ax_6d.set_ylim(28, 0)
    ax_6d.set_yticks(np.arange(28) + 0.5, titles)
    ax_6d.set_xticks(np.arange(17) + 0.5, genes, rotation=90, ha="center", fontstyle="italic")
    ax_6d.tick_params(axis="x", labelsize=6.4, length=0, pad=2, labeltop=True, labelbottom=False)
    ax_6d.tick_params(axis="y", labelsize=6.25, length=0, pad=2.5)
    for yt in ax_6d.get_yticklabels()[-4:]:
        yt.set_color(TEAL)
        yt.set_fontweight("bold")
    ax_6d.legend(loc="upper right", bbox_to_anchor=(1.0, 1.185), ncol=4, fontsize=6.3, columnspacing=0.7, handletextpad=0.25)

    ax_6cb = fig.add_axes(pt_rect(fig, 16, 378, 86, 6))
    style_framed_ax(ax_6cb, framed=True, grid="none")
    ax_6cb.pcolormesh(np.linspace(0, 1, 100)[None, :], cmap=CM_SEQ_TEAL, vmin=0.0, vmax=1.0)
    ax_6cb.plot([0, 100], [0, 0], lw=0)
    ax_6cb.set_xticks([0, 50, 100], ["0", "0.5", "1.0"])
    ax_6cb.set_yticks([])
    ax_6cb.tick_params(labelsize=6.1, length=1.2, pad=1)
    fig_text(fig, 59, 390, "Post-injury τ", size=6.7, weight="bold", ha="center")

    return fig, [(ax_6d, ax_6cb)]


def verify_saved_pair(png: Path, pdf: Path):
    with Image.open(png) as im, fitz.open(pdf) as doc:
        assert abs(im.width - W_PT * 600 / 72) < 2 and all(abs(d - 600) < 0.05 for d in im.info["dpi"])
        assert len(doc) == 1 and abs(doc[0].rect.width - W_PT) < 0.05
        assert doc[0].get_fonts() and not doc[0].get_images(), f"PDF {pdf.name} must be pure vector!"
        im.verify()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--only", default="1,2,3,4,5,6")
    args = parser.parse_args()
    want = {int(x) for x in args.only.split(",") if x.strip()}
    OUT.mkdir(exist_ok=True, parents=True)
    canary_gate(lambda: pd.read_csv(ATLAS_CSV, nrows=1), "SuppFig1-6 CSV")
    master = read_json(MASTER_JSON)
    verify_digest(ATLAS_CSV, master["table_sha256"][ATLAS_CSV.name])
    atlas = pd.read_csv(ATLAS_CSV)

    builders = [build_supp_fig1, build_supp_fig2, build_supp_fig3, build_supp_fig4, build_supp_fig5, build_supp_fig6]
    for i, builder in enumerate(builders, 1):
        if i not in want:
            continue
        stem = STEMS[i - 1]
        fig, coupled = builder(master, atlas) if i in (1, 4) else builder()
        print(stem, end=" -> ")
        check_geometry_v42(fig, coupled_axes=coupled)
        if not args.check:
            png, pdf = OUT / f"{stem}.png", OUT / f"{stem}.pdf"
            fig.savefig(png, dpi=600, pil_kwargs={"compress_level": 3})
            fig.savefig(pdf, dpi=600, metadata={"Title": stem.replace("_", " ")})
            verify_saved_pair(png, pdf)
            print("Saved", png.name, "&", pdf.name)
        plt.close(fig)


if __name__ == "__main__":
    main()
