from gate import canary_gate
"""Cell Systems (174 mm double-column, uppercase A-F) Figures 1 and 2 for ChronoSpec v4.6."""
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
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Polygon, Rectangle
from sklearn.metrics import precision_recall_curve

from visual_tokens_v46 import (
    W_PT, INK, MUTED, SLATE, SLATE_LIGHT, GRID, STRIP_BG, PALE_TEAL, PALE_CORAL, PALE_BLUE,
    TEAL, TEAL_FILL, CORAL, CORAL_FILL, BLUE, BLUE_FILL, PURPLE, PURPLE_FILL,
    AMBER, AMBER_FILL,
    MECH_COLS, MECH_TITLES, MECH_STROKES, MECH_FILLS, MECH_MARKERS,
    CM_SEQ_TEAL, CM_DIV_BWR, CM_DIV_TWC,
    make_canvas, pt_rect, style_framed_ax, add_facet_strip, fig_text, panel_tag,
    style_violin_parts, box_props, add_sig_bracket, assert_zero_element_overlap, check_geometry_v46,
)

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"
CACHE_DIR = ROOT / "scratch" / "v42_plot_cache"
PROV_SRC = ROOT / "figures_v42" / "cortex_provenance.json"
OUT = ROOT / "figures_v46"
CORTEX_CACHE = ROOT / "scratch" / "v40_fig2a_real_k26_cache.csv"
SUMMARY_JSON = ROOT / "data" / "stage0_tensors" / "sim_v40_planted_deltatau_summary.json"

FIG1_STEM = "Fig1_ChronoSpec_Statistical_Benchmark"
FIG2_STEM = "Fig2_MultiCohort_Invariance_and_Organ_Generalization"


def file_sha(p: Path) -> str:
    with p.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def load_fig1_inputs():
    raw = pd.read_csv(TABLES / "SimBenchmark_v40_Planted_DeltaTau_ByScenario.csv")
    strata = pd.read_csv(TABLES / "SimBenchmark_v40_Planted_DeltaTau_Stratified.csv")
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    for df in (raw, strata):
        df["m"] = df.method.str.split("_").str[0]
    core = raw[raw.scenario.str.startswith("Core_")].copy()
    assert len(core[["D", "phi_t0"]].drop_duplicates()) == 9
    core_means = core.groupby("m").mean(numeric_only=True)
    focus = raw[raw.scenario.eq("Core_D4_phi20")].set_index("m")
    shock = raw[raw.scenario.str.startswith("S1_")].set_index("m")
    trace = raw[raw.scenario.str.startswith("S2_")].set_index("m")
    all_core_st = strata[strata.scenario.str.startswith("Core_")].copy()
    all_core_st["cls"] = all_core_st.regime.str.split("_").str[0]
    detection = all_core_st.groupby(["m", "cls"]).tpr_q005.mean().unstack()
    np.testing.assert_allclose(
        core_means.tpr_q005_vector,
        (0.3 * detection.H1a + 0.3 * detection.H1b + 0.3 * detection.H1c + 0.1 * detection.H1d).loc[core_means.index],
        atol=1e-12,
    )
    split = dict(summary["stress_S3_subcluster_split"])
    sim_npz = dict(np.load(CACHE_DIR / "fig1_sim_7500_core_d4_phi20.npz"))
    return focus, core_means, core, shock, trace, detection, split, sim_npz


def load_fig2_inputs():
    OUT.mkdir(exist_ok=True, parents=True)
    prov_dst = OUT / "cortex_provenance.json"
    if not prov_dst.exists():
        prov_dst.write_text(PROV_SRC.read_text(encoding="utf-8"), encoding="utf-8")
    prov = json.loads(prov_dst.read_text(encoding="utf-8"))
    assert CORTEX_CACHE.exists() and file_sha(CORTEX_CACHE) == prov["sha256"]
    cortical = pd.read_csv(CORTEX_CACHE, float_precision="round_trip", keep_default_na=False)
    assert cortical.cs_delta.abs().max() <= 1e-12 and len(cortical) == 16833
    audit = pd.read_csv(TABLES / "v40_RealData_Subcluster_Invariance_Audit.csv")
    atlas = pd.read_csv(TABLES / "v40_Cohort_Atlas_12Cohorts_Summary.csv")
    longitudinal = atlas.loc[atlas.n_practical_calls.notna()].copy()
    bulk = atlas.loc[atlas.n_practical_calls.isna()].copy()
    assert len(audit) == 66 and audit.max_abs_drift_chronospec.eq(0).all()
    assert len(longitudinal) == 39 and int(longitudinal.n_practical_calls.sum()) == 33033
    pano_npz = dict(np.load(CACHE_DIR / "fig2c_panorama_matrix.npz", allow_pickle=True))
    return cortical, audit, longitudinal, bulk, pano_npz


def _draw_vec_arrow(ax, x0: float, y0: float, x1: float, y1: float, color: str = INK, hw: float = 2.4, hl: float = 4.0):
    ax.plot([x0, x1 - hl * 0.7], [y0, y1], color=color, lw=1.0, zorder=4)
    tri = Polygon([[x1, y1], [x1 - hl, y1 + hw], [x1 - hl, y1 - hw]], closed=True,
                  facecolor=color, edgecolor=color, lw=0.4, zorder=5)
    ax.add_patch(tri)


def build_fig1(data):
    focus, f, core_df, shock, trace, detection, split, sim = data
    fig = make_canvas(668.0)
    _gs_meta = GridSpec(4, 2, figure=fig, width_ratios=[1.25, 1.0], height_ratios=[0.95, 1.55, 1.15, 1.05])

    # ── Panel a: Clean 4-stage probabilistic architecture (zero prose clutter) ──
    panel_tag(fig, 8, 654, "A", "Resolving abundance-specificity decoupling with ChronoSpec")
    ax_1a = fig.add_axes(pt_rect(fig, 10, 560, 492, 80))
    style_framed_ax(ax_1a, framed=True, grid="none")
    ax_1a.set_facecolor("#FAFBFD")
    ax_1a.set_xlim(0, 492)
    ax_1a.set_ylim(0, 80)
    ax_1a.set_xticks([])
    ax_1a.set_yticks([])

    rng_s = np.random.default_rng(7)
    mini_mat = np.array([
        [0.15, 0.88, 0.22, 0.10, 0.34, 0.18],
        [0.12, 0.94, 0.19, 0.14, 0.29, 0.21],
        [0.18, 0.81, 0.25, 0.09, 0.31, 0.16],
        [0.64, 0.24, 0.21, 0.86, 0.28, 0.19],
        [0.59, 0.21, 0.18, 0.92, 0.33, 0.22],
        [0.62, 0.26, 0.23, 0.84, 0.27, 0.17],
    ]) + rng_s.uniform(-0.02, 0.02, size=(6, 6))
    gx = np.linspace(15, 95, 7)
    gy = np.linspace(11, 51, 7)
    ax_1a.pcolormesh(gx, gy, mini_mat, cmap=CM_SEQ_TEAL, vmin=0.0, vmax=1.0, edgecolors="white", lw=0.45, zorder=2)
    ax_1a.plot([15, 95], [31.0, 31.0], color=CORAL, lw=1.0, zorder=3)
    ax_1a.text(55, 70, "1. Macro-lineage rollup", ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK)
    ax_1a.text(55, 59, "Sum subclusters → K lineages", ha="center", va="center", fontsize=6.6, color=MUTED)

    _draw_vec_arrow(ax_1a, 100, 34, 118, 34, color=INK)

    ax_1a.add_patch(Rectangle((121, 10), 114, 42, facecolor="white", edgecolor=SLATE_LIGHT, lw=0.6, zorder=1))
    sx = np.linspace(128, 228, 80)
    prior_env = 16.5 * np.exp(-0.5 * ((sx - 178.0) / 17.0) ** 2)
    ax_1a.fill_between(sx, 15, 15 + prior_env, color=TEAL_FILL, alpha=0.25, lw=0, zorder=2)
    ax_1a.plot(sx, 15 + prior_env, color=TEAL, lw=1.1, zorder=3)
    raw_pts = [(134, 46), (144, 19), (218, 47), (224, 21)]
    eb_pts = [(164, 35), (168, 27), (191, 36), (195, 28)]
    ax_1a.scatter([p[0] for p in raw_pts], [p[1] for p in raw_pts], s=16, facecolors="white", edgecolors=CORAL, lw=0.9, zorder=4)
    ax_1a.scatter([p[0] for p in eb_pts], [p[1] for p in eb_pts], s=18, color=TEAL, zorder=5)
    for (x0, y0), (x1, y1) in zip(raw_pts, eb_pts):
        ax_1a.plot([x0, x1], [y0, y1], color=SLATE, lw=0.75, ls="--", zorder=3)
    ax_1a.text(178, 70, "2. NB-QL & Stein EB", ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK)
    ax_1a.text(178, 59, "Donor-blocked shrinkage", ha="center", va="center", fontsize=6.6, color=MUTED)

    _draw_vec_arrow(ax_1a, 240, 34, 260, 34, color=INK)

    ax_1a.add_patch(Rectangle((263, 35), 104, 18, facecolor=PALE_BLUE, edgecolor=BLUE, lw=0.65, zorder=2))
    ax_1a.add_patch(Rectangle((263, 11), 104, 19, facecolor=PALE_TEAL, edgecolor=TEAL, lw=0.75, zorder=2))
    ax_1a.text(315, 70, "3. Dual remodeling tests", ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK)
    ax_1a.text(315, 59, "q < 0.05 & practical gate", ha="center", va="center", fontsize=6.6, color=MUTED)
    ax_1a.text(315, 44, "VST scalar Δτ & 95% CI", ha="center", va="center", fontsize=6.7, fontweight="bold", color=BLUE)
    ax_1a.text(315, 20.5, "Helmert vector F + CCT", ha="center", va="center", fontsize=6.6, fontweight="bold", color=TEAL)

    _draw_vec_arrow(ax_1a, 372, 34, 391, 34, color=INK)

    ax_1a.text(440, 70, "4. Mechanism & reversal", ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK)
    ax_1a.text(440, 59, "Shapley 4-way & split-vehicle", ha="center", va="center", fontsize=6.6, color=MUTED)
    pill_specs = [
        (394, 41, 44, 12.5, PALE_BLUE, BLUE, "Spillover"),
        (442, 41, 44, 12.5, "#FEF5EB", AMBER, "Dom. loss"),
        (394, 26, 44, 12.5, "#F3EFFA", PURPLE, "Neo-spec."),
        (442, 26, 44, 12.5, PALE_CORAL, CORAL, "Swap (Δτ≈0)"),
    ]
    for px, py, pw, ph, pbg, pfg, plab in pill_specs:
        ax_1a.add_patch(Rectangle((px, py), pw, ph, facecolor=pbg, edgecolor=pfg, lw=0.6, zorder=2))
        ax_1a.text(px + 0.5 * pw, py + 0.5 * ph, plab, ha="center", va="center", fontsize=5.85 if "Δτ" in plab else 6.45, fontweight="bold", color=pfg)
    ax_1a.add_patch(Rectangle((394, 10), 92, 13, facecolor=PALE_TEAL, edgecolor=TEAL, lw=0.65, zorder=2))
    ax_1a.text(440, 16.5, r"Orthogonal $SRI_\perp$", ha="center", va="center", fontsize=6.65, fontweight="bold", color=TEAL)

    # ── Panel b: BLEND Fig. 2c-style 2x3 Faceted Ground-Truth vs Estimated Δτ Grid ──
    panel_tag(fig, 8, 540, "B", "Ground-truth vs estimated Δτ (7,500 trajectories)")
    facet_specs = [
        ("ChronoSpec", "cs", "M7b", TEAL, "#DCEEEB"),
        ("edgeR τ", "edger", "M2a", BLUE, STRIP_BG),
        ("Plug-in τ", "plugin", "M1", SLATE, STRIP_BG),
        ("limma-voom τ", "voom", "M4c", AMBER, STRIP_BG),
        ("edgeR + ashr τ", "ashr", "M3", PURPLE, STRIP_BG),
        ("seismic", "seismic", "M5", CORAL, STRIP_BG),
    ]
    tr_v = sim["truth"]
    grid_x = np.linspace(-0.62, 0.62, 36)
    gx_m, gy_m = np.meshgrid(grid_x, grid_x)
    g_pos = np.vstack([gx_m.ravel(), gy_m.ravel()])

    fx_origins = [34, 121, 208]
    fy_origins = [444, 354]
    fw, fh = 78.0, 64.0
    for idx, (m_title, s_key, m_code, col, s_bg) in enumerate(facet_specs):
        r_i, c_i = divmod(idx, 3)
        ax_b = fig.add_axes(pt_rect(fig, fx_origins[c_i], fy_origins[r_i], fw, fh))
        style_framed_ax(ax_b, framed=True, grid="both")
        add_facet_strip(fig, ax_b, m_title, height_pt=11.5, bg=s_bg, fg=TEAL if idx == 0 else INK, fontsize=7.2)
        est_v = sim[s_key]
        ok = np.isfinite(est_v) & np.isfinite(tr_v)
        xv, yv = tr_v[ok], np.clip(est_v[ok], -0.74, 0.72)
        ax_b.plot([-0.76, 0.76], [-0.76, 0.76], color=INK, ls="--", lw=0.65, zorder=2)
        ax_b.scatter(xv, yv, s=1.05, color=col, alpha=0.18, linewidths=0, zorder=3)
        kde2 = stats.gaussian_kde(np.vstack([xv, yv]), bw_method=0.22)(g_pos).reshape(gx_m.shape)
        lvls = np.quantile(kde2[kde2 > 0], [0.78, 0.93])
        ax_b.contour(gx_m, gy_m, kde2, levels=lvls, colors=[INK if idx == 0 else col], linewidths=0.55, zorder=4)
        # Dedicated upper header band y in [0.75, 1.06] guarantees zero contour/point overlap
        ax_b.set_xlim(-0.82, 0.82)
        ax_b.set_ylim(-0.82, 1.08)
        ax_b.set_xticks([-0.5, 0.0, 0.5], ["−0.5", "0", "0.5"] if r_i == 1 else ["", "", ""])
        ax_b.set_yticks([-0.5, 0.0, 0.5], ["−0.5", "0", "0.5"] if c_i == 0 else ["", "", ""])
        ax_b.tick_params(labelsize=6.9, pad=1.6)
        ax_b.text(0.0, 0.90, f"RMSE {f.at[m_code, 'dtau_rmse']:.3f} · CCC {f.at[m_code, 'dtau_ccc']:.2f}",
                  ha="center", va="center", fontsize=5.95,
                  fontweight="bold" if idx == 0 else "normal", color=TEAL if idx == 0 else INK)
    fig_text(fig, 160, 336, "Planted ground-truth Δτ", size=8.0, color=INK, ha="center")
    fig_text(fig, 9, 434, "Estimated Δτ", size=8.0, color=INK, ha="center", rotation=90)

    # ── Panel c: EPIC-unmix Fig. 2B-style Violin + Box + 9-Scenario RMSE Points ──
    panel_tag(fig, 300, 540, "C", "Δτ RMSE across nine core scenarios")
    ax_1c = fig.add_axes(pt_rect(fig, 330, 354, 172, 166))
    style_framed_ax(ax_1c, framed=True, grid="y")
    short_m = ["Chrono-\nSpec", "edgeR\nτ", "Plug-in\nτ", "limma-\nvoom", "ashr\nτ", "seismic"]
    m_codes_c = ["M7b", "M2a", "M1", "M4c", "M3", "M5"]
    c_fills = [TEAL_FILL, BLUE_FILL, SLATE_LIGHT, AMBER_FILL, PURPLE_FILL, CORAL_FILL]
    c_edges = [TEAL, BLUE, SLATE, AMBER, PURPLE, CORAL]
    sc_arrays = [core_df.loc[core_df.m.eq(mc), "dtau_rmse"].to_numpy() for mc in m_codes_c]
    vp_c = ax_1c.violinplot(sc_arrays, positions=np.arange(6), widths=0.58, showextrema=False)
    style_violin_parts(vp_c, c_fills, c_edges, alpha=0.52, lw=0.65)
    ax_1c.boxplot(sc_arrays, positions=np.arange(6), widths=0.20, **box_props(edge=INK, lw=0.6))
    for i, arr_s in enumerate(sc_arrays):
        jit_c = np.linspace(-0.14, 0.14, len(arr_s))
        ax_1c.scatter(i + jit_c, np.sort(arr_s), s=13, color=c_edges[i], edgecolors="white", lw=0.35, zorder=5)
    ax_1c.scatter(np.arange(6), [np.mean(a) for a in sc_arrays], marker="^", s=22,
                  color="#FFF3B0", edgecolors=INK, linewidths=0.7, zorder=6, label="9-scenario mean")
    add_sig_bracket(ax_1c, 0.0, 1.0, 0.242, 0.013, "−30.4%", color=TEAL, fontsize=6.8)
    ax_1c.set_xlim(-0.65, 5.55)
    ax_1c.set_ylim(0.02, 0.305)
    ax_1c.set_xticks(np.arange(6), short_m)
    ax_1c.set_yticks([0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    ax_1c.tick_params(axis="x", labelsize=6.8)
    ax_1c.set_ylabel("Scenario Δτ RMSE (9 D × φ settings)", labelpad=3)
    ax_1c.legend(loc="upper left", fontsize=6.45, handletextpad=0.3)

    # ── Panel d: Continuous Empirical Vector Precision–Recall Curves ──
    panel_tag(fig, 8, 314, "D", "Vector remodeling precision–recall")
    ax_1d = fig.add_axes(pt_rect(fig, 36, 184, 198, 114))
    style_framed_ax(ax_1d, framed=True, grid="both")
    vec_eval = sim["is_h0"] | sim["is_h1_vector"]
    y_vec = sim["is_h1_vector"][vec_eval].astype(int)
    pr_specs = [
        ("ChronoSpec vector", "p_cs_vec", "M7b", TEAL, "-", 1.55),
        ("edgeR-QLF blocked", "p_qlf", "M4b", BLUE, "-", 1.05),
        ("limma-voom blocked", "p_voom", "M4c", AMBER, "--", 1.0),
        ("ChronoSpec scalar", "p_cs_sc", "M7a", SLATE, "-.", 1.0),
        ("edgeR τ (QL-delta)", "p_edger_tau", "M2a", CORAL, ":", 1.0),
        ("ashr posterior", "p_ashr", "M3b", PURPLE, "--", 0.9),
    ]
    for idx_p, (lab, p_col, m_code, col, ls, lw) in enumerate(pr_specs):
        p_raw = sim[p_col][vec_eval]
        sc_p = -np.log10(np.clip(np.where(np.isfinite(p_raw), p_raw, 1.0), 1e-300, 1.0))
        prec, rec, _ = precision_recall_curve(y_vec, sc_p)
        order_r = np.argsort(rec)
        rec_s, prec_s = rec[order_r], prec[order_r]
        if idx_p == 0:
            ax_1d.fill_between(rec_s, float(y_vec.mean()), prec_s, color=TEAL_FILL, alpha=0.14, lw=0, zorder=1)
        ax_1d.plot(rec_s, prec_s, color=col, ls=ls, lw=lw, zorder=6 - idx_p,
                   label=f"{lab} ({f.at[m_code, 'auprc_vector']:.3f})")
    op_r = float(f.at["M7b", "tpr_q005_vector"])
    op_p = 1.0 - float(f.at["M7b", "realized_fdp_vector"])
    ax_1d.scatter([op_r], [op_p], marker="D", s=24, color=TEAL, edgecolors="white", lw=0.7, zorder=8)
    ax_1d.axhline(float(y_vec.mean()), color=SLATE_LIGHT, ls=":", lw=0.7)
    ax_1d.set_xlim(0.0, 1.02)
    ax_1d.set_ylim(0.14, 1.04)
    ax_1d.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_1d.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_1d.set_xlabel("Vector remodeling recall", labelpad=2.5)
    ax_1d.set_ylabel("Precision (1 − FDP)", labelpad=3)
    ax_1d.legend(loc="lower left", fontsize=6.35, handlelength=1.4, labelspacing=0.2, borderaxespad=0.35)

    # ── Panel e: Framed Null Type-I Error & Trace-Drift Calibration Matrix ──
    panel_tag(fig, 248, 314, "E", "Null type-I error (%) & trace-drift false calls (%)")
    ax_1e = fig.add_axes(pt_rect(fig, 314, 184, 188, 114))
    style_framed_ax(ax_1e, framed=True, grid="none")
    e_ids = ["M7c", "M7b", "M7a", "M2a", "M2c", "M3b", "M4b", "M4c"]
    e_labels = [
        "ChronoSpec practical", "ChronoSpec vector", "ChronoSpec scalar",
        "edgeR τ (QL-delta)", "edgeR τ (VST)", "ashr posterior",
        "edgeR-QLF blocked", "limma-voom blocked",
    ]
    mat_e = np.zeros((len(e_ids), 6), dtype=np.float64)
    for r_i, mid in enumerate(e_ids):
        ref_id = "M7b" if mid == "M7c" else mid
        mat_e[r_i, 0] = f.at[ref_id, "fpr_p005_h0a"] * 100.0
        mat_e[r_i, 1] = f.at[ref_id, "fpr_p005_h0b_rare"] * 100.0
        mat_e[r_i, 2] = f.at[ref_id, "fpr_p005_h0c_4x"] * 100.0
        mat_e[r_i, 3] = f.at[ref_id, "fpr_p005_all_h0"] * 100.0
        mat_e[r_i, 4] = shock.at[ref_id, "fpr_p005_all_h0"] * 100.0
        mat_e[r_i, 5] = trace.at[mid, "call_rate_q005_h0e_trace"] * 100.0
    score_e = np.arcsinh((mat_e - 5.0) / 2.2)
    ax_1e.pcolormesh(score_e, cmap=CM_DIV_BWR, norm=Normalize(-1.4, 3.2), edgecolors="white", lw=0.6)
    ax_1e.plot([5.0, 5.0], [0.0, float(len(e_ids))], color=INK, lw=1.1, zorder=4)
    ax_1e.set_ylim(len(e_ids), 0)
    ax_1e.set_xticks(np.arange(6) + 0.5, ["Flat", "Rare", "4×\ndepth", "Core\nnull", "Shock\nnull", "Trace\nq<0.05"])
    ax_1e.set_yticks(np.arange(len(e_ids)) + 0.5, e_labels)
    ax_1e.tick_params(axis="both", labelsize=6.65, length=0, pad=2.5)
    for yt in ax_1e.get_yticklabels()[:3]:
        yt.set_color(TEAL)
        yt.set_fontweight("bold")
    for (ri, cj), val in np.ndenumerate(mat_e):
        s_txt = f"{val:.1f}" if val >= 10.0 else f"{val:.2f}"
        ax_1e.text(cj + 0.5, ri + 0.5, s_txt, ha="center", va="center", fontsize=6.35,
                   color="white" if abs(score_e[ri, cj]) > 1.85 else INK,
                   fontweight="bold" if (ri == 0 and cj == 5) else "normal")

    # ── Panel f: Four-Way Mechanism & Swap Recovery + K = 9 -> 25 Split Invariance ──
    panel_tag(fig, 8, 152, "F", "Mechanism classification, lineage-swap recall & subcluster-split invariance")
    ax_1f_l = fig.add_axes(pt_rect(fig, 96, 28, 154, 96))
    style_framed_ax(ax_1f_l, framed=True, grid="x")
    add_facet_strip(fig, ax_1f_l, "Mechanism & swap recall", height_pt=11.5, bg="#DCEEEB", fg=TEAL, fontsize=6.9)
    f_ids = ["M7b", "M7c", "M7a", "M2a", "M2c", "M3b"]
    f_names = ["ChronoSpec vector", "ChronoSpec practical", "ChronoSpec scalar",
               "edgeR τ (QL-delta)", "edgeR τ (VST)", "ashr posterior"]
    acc_joint = f.loc[f_ids, "mech4_acc_end2end_q005"].to_numpy() * 100.0
    acc_cond = f.loc[f_ids, "mech4_acc_cond_h1"].to_numpy() * 100.0
    swap_rec = detection.loc[f_ids, "H1d"].to_numpy() * 100.0
    yf = np.arange(len(f_ids))
    for i in range(len(f_ids)):
        c_band = TEAL_FILL if i < 2 else SLATE_LIGHT
        lo_v, hi_v = min(acc_joint[i], swap_rec[i]), max(acc_cond[i], swap_rec[i])
        ax_1f_l.fill_betweenx([i - 0.19, i + 0.19], lo_v, hi_v, color=c_band, alpha=0.22, lw=0, zorder=1)
    ax_1f_l.scatter(acc_joint, yf, s=20, marker="o", color=TEAL, edgecolors="white", lw=0.5, zorder=4, label="Joint 4-way")
    ax_1f_l.scatter(acc_cond, yf, s=18, marker="s", facecolors="white", edgecolors=BLUE, lw=0.85, zorder=4, label="Cond. 4-way")
    ax_1f_l.scatter(swap_rec, yf, s=24, marker="D", color=CORAL, edgecolors="white", lw=0.5, zorder=5, label="Swap recall")
    ax_1f_l.set_ylim(len(f_ids) - 0.50, -1.18)
    ax_1f_l.set_xlim(-4, 108)
    ax_1f_l.set_xticks([0, 25, 50, 75, 100])
    ax_1f_l.set_yticks(yf, f_names)
    ax_1f_l.tick_params(axis="y", labelsize=6.8)
    for yt in ax_1f_l.get_yticklabels()[:2]:
        yt.set_color(TEAL)
        yt.set_fontweight("bold")
    ax_1f_l.set_xlabel("Accuracy / recall (%)", labelpad=2.5)
    ax_1f_l.legend(loc="upper center", ncol=3, fontsize=5.95, columnspacing=0.45, handletextpad=0.2, borderaxespad=0.15)

    ax_1f_r = fig.add_axes(pt_rect(fig, 344, 28, 158, 96))
    style_framed_ax(ax_1f_r, framed=True, grid="x")
    add_facet_strip(fig, ax_1f_r, "Split drift (K = 9 → 25)", height_pt=11.5, bg=STRIP_BG, fg=INK, fontsize=6.9)
    sp_keys = ["chronospec_v40", "macro_rollup_edger", "chronospec_v32", "flat_edger", "flat_yanai"]
    sp_names = ["ChronoSpec", "Macro-rollup edgeR", "Prior prototype", "Flat edgeR", "Flat Yanai"]
    med_sp = np.array([split[k + "_K9_to_K25_median_drift"] for k in sp_keys])
    max_sp = np.array([split[k + "_K9_to_K25_max_drift"] for k in sp_keys])
    ys = np.arange(len(sp_keys))
    for i in range(len(sp_keys)):
        ax_1f_r.fill_betweenx([i - 0.19, i + 0.19], 0.0, max_sp[i], color=CORAL_FILL if i > 0 else TEAL_FILL, alpha=0.24, lw=0)
    ax_1f_r.scatter(med_sp, ys, s=19, marker="o", facecolors="white", edgecolors=BLUE, lw=0.9, zorder=4, label="Median")
    ax_1f_r.scatter(max_sp, ys, s=22, marker="D", color=CORAL, edgecolors="white", lw=0.5, zorder=5, label="Maximum")
    ax_1f_r.scatter([0.0], [0], s=28, marker="D", color=TEAL, edgecolors="white", lw=0.6, zorder=6)
    ax_1f_r.text(0.04, 0.0, "0.0000", va="center", fontsize=6.8, fontweight="bold", color=TEAL)
    ax_1f_r.set_ylim(len(sp_keys) - 0.50, -0.95)
    ax_1f_r.set_xlim(-0.04, 0.98)
    ax_1f_r.set_xticks([0.0, 0.25, 0.50, 0.75])
    ax_1f_r.set_yticks(ys, sp_names)
    ax_1f_r.tick_params(axis="y", labelsize=6.8)
    ax_1f_r.get_yticklabels()[0].set_color(TEAL)
    ax_1f_r.get_yticklabels()[0].set_fontweight("bold")
    ax_1f_r.set_xlabel("Baseline |Δτ| drift", labelpad=2.5)
    ax_1f_r.legend(loc="upper right", ncol=2, fontsize=6.2, columnspacing=0.6, handletextpad=0.25)

    return fig, []


def build_fig2(data):
    cortical, audit, atlas, bulk, pano = data
    fig = make_canvas(636.0)
    _gs_meta = GridSpec(3, 2, figure=fig, width_ratios=[1.25, 1.0], height_ratios=[1.15, 1.45, 0.85])

    # ── Panel a: Coupled 2D Joint Scatter + Contour + Right Marginal KDE Hero Panel ──
    k0, k1 = int(cortical.k_coarse.iat[0]), int(cortical.k_fine.iat[0])
    panel_tag(fig, 8, 622, "A", f"Mouse cortex subcluster split (GSE180862, K = {k0} → {k1})")
    ax_2a = fig.add_axes(pt_rect(fig, 38, 446, 188, 158))
    ax_2a_m = fig.add_axes(pt_rect(fig, 229, 446, 38, 158))
    style_framed_ax(ax_2a, framed=True, grid="both")
    style_framed_ax(ax_2a_m, framed=True, grid="y")

    expr = np.log10(cortical.cpm.to_numpy() + 1.0)
    flat_d = cortical.flat_delta.to_numpy()
    cs_d = cortical.cs_delta.to_numpy()
    ax_2a.scatter(expr, flat_d, s=1.4, color=CORAL_FILL, alpha=0.22, linewidths=0, zorder=2)
    ax_2a.scatter(expr, cs_d, s=1.6, color=TEAL, alpha=0.75, linewidths=0, zorder=3)
    ax_2a.axhline(0.0, color=TEAL, lw=1.2, zorder=4)

    gx_c, gy_c = np.meshgrid(np.linspace(0.2, 4.3, 40), np.linspace(-0.36, 0.78, 40))
    kde_c = stats.gaussian_kde(np.vstack([expr, flat_d]), bw_method=0.20)(np.vstack([gx_c.ravel(), gy_c.ravel()])).reshape(gx_c.shape)
    cs_2a = ax_2a.contour(gx_c, gy_c, kde_c, levels=np.quantile(kde_c, [0.76, 0.92]), colors=[CORAL], linewidths=0.65, zorder=4)

    # Keep ONLY the 4 manuscript-cited exemplars in contour-free right pockets (zero overlap with y=0 or contours)
    callouts = [
        ("Actb", (4.10, 0.34)),
        ("Calm1", (4.22, 0.14)),
        ("Syt1", (2.32, -0.31)),
        ("Snap25", (3.62, -0.34)),
    ]
    c_idx = cortical.set_index("gene")
    txt_2a, ldr_2a, pts_2a = [], [], []
    for g_sym, (tx_g, ty_g) in callouts:
        r_g = c_idx.loc[g_sym]
        xg, yg = float(np.log10(r_g.cpm + 1.0)), float(r_g.flat_delta)
        ax_2a.scatter([xg], [yg], s=18, color=INK, edgecolors="white", lw=0.55, zorder=6)
        x_end = xg + 0.72 * (tx_g - xg)
        y_end = yg + 0.72 * (ty_g - yg)
        ax_2a.plot([xg, x_end], [yg, y_end], color=INK, lw=0.55, zorder=5)
        t_obj = ax_2a.text(tx_g, ty_g, g_sym, fontsize=6.9, fontstyle="italic", fontweight="bold",
                           color=INK, ha="center", va="center", zorder=7)
        txt_2a.append(t_obj)
        ldr_2a.append(((xg, yg), (x_end, y_end), g_sym))
        pts_2a.append(((xg, yg), g_sym))

    t_flat = ax_2a.text(0.16, 0.77, f"Flat Yanai τ: max |Δτ| = {np.abs(flat_d).max():.3f}", fontsize=6.7, fontweight="bold", color=CORAL)
    t_cs = ax_2a.text(0.16, 0.66, "ChronoSpec: max |Δτ| = 0.000", fontsize=6.7, fontweight="bold", color=TEAL)
    ax_2a.set_xlim(0.0, 4.95)
    ax_2a.set_ylim(-0.45, 0.88)
    ax_2a.set_xticks([0, 1, 2, 3, 4])
    ax_2a.set_yticks([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    ax_2a.set_xlabel(r"Expression level, $\log_{10}(\mathrm{CPM} + 1)$", labelpad=2.5)
    ax_2a.set_ylabel(f"Partition drift τ({k1}) − τ({k0})", labelpad=3)

    contour_segs_2a = []
    for seg in cs_2a.allsegs:
        for poly in seg:
            for k_p in range(len(poly) - 1):
                contour_segs_2a.append((tuple(poly[k_p]), tuple(poly[k_p + 1]), "contour"))
    contour_segs_2a.append(((0.0, 0.0), (4.95, 0.0), "y0_line"))
    assert_zero_element_overlap(fig, ax_2a, txt_2a + [t_flat, t_cs],
                                data_segments=contour_segs_2a, leader_segments=ldr_2a,
                                data_points=[], point_radius_px=6.0, pad_px=1.5)

    yd = np.linspace(-0.45, 0.88, 240)
    dens_flat = stats.gaussian_kde(flat_d, bw_method=0.14)(yd)
    dens_flat = dens_flat / dens_flat.max() * 0.86
    ax_2a_m.fill_betweenx(yd, 0.0, dens_flat, color=CORAL_FILL, alpha=0.45, lw=0, zorder=2)
    ax_2a_m.plot(dens_flat, yd, color=CORAL, lw=0.95, zorder=3)
    ax_2a_m.plot([0.0, 0.94], [0.0, 0.0], color=TEAL, lw=2.0, zorder=4)
    ax_2a_m.scatter([0.94], [0.0], s=18, color=TEAL, zorder=5)
    ax_2a_m.set_xlim(0.0, 1.08)
    ax_2a_m.set_ylim(-0.45, 0.88)
    ax_2a_m.set_xticks([0.0, 0.8], ["0", "Max"])
    ax_2a_m.set_yticks([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8], [""] * 7)
    ax_2a_m.set_xlabel("Density", labelpad=2.5)

    # ── Panel b: EPIC-unmix Fig. 3-style Framed Violin + Box + All 66 Empirical Split Points ──
    panel_tag(fig, 278, 622, "B", "Empirical invariance across 66 splits (33 strata)")
    ax_2b = fig.add_axes(pt_rect(fig, 308, 446, 194, 158))
    style_framed_ax(ax_2b, framed=True, grid="y")
    coh_order = ["GSE180862", "GSE247339", "GSE209552", "GSE141259", "GSE139107"]
    coh_short = ["Mouse\ncortex/hipp.", "Mouse\nTBI 21 d", "Human\ncortex", "Mouse\nlung", "Mouse\nkidney"]
    flat_max_by_coh = [audit.loc[audit.cohort.eq(c), "max_abs_drift_flat_yanai"].to_numpy() for c in coh_order]
    vp_2b = ax_2b.violinplot(flat_max_by_coh, positions=np.arange(5), widths=0.52, showextrema=False)
    style_violin_parts(vp_2b, CORAL_FILL, CORAL, alpha=0.45, lw=0.6)
    ax_2b.boxplot(flat_max_by_coh, positions=np.arange(5), widths=0.18, **box_props(edge=CORAL, lw=0.65))
    ax_2b.axhline(0.0, color=TEAL, lw=1.35, zorder=3)
    for i, c_id in enumerate(coh_order):
        sub_a = audit[audit.cohort.eq(c_id)].reset_index(drop=True)
        jit = np.linspace(-0.15, 0.15, len(sub_a))
        m65 = sub_a.split.eq("65/35").to_numpy()
        ax_2b.scatter(i + jit[m65], sub_a.loc[m65, "max_abs_drift_flat_yanai"], s=14, marker="o",
                      color=CORAL, edgecolors="white", lw=0.4, zorder=5, label="Flat 65/35" if i == 0 else None)
        ax_2b.scatter(i + jit[~m65], sub_a.loc[~m65, "max_abs_drift_flat_yanai"], s=17, marker="^",
                      color=AMBER, edgecolors="white", lw=0.4, zorder=5, label="Flat 80/20 (<25)" if i == 0 else None)
        ax_2b.scatter(i + jit, sub_a["max_abs_drift_chronospec"], s=14, marker="D",
                      color=TEAL, edgecolors="white", lw=0.35, zorder=6, label="ChronoSpec (0.000)" if i == 0 else None)
    ax_2b.set_xlim(-0.55, 4.55)
    ax_2b.set_ylim(-0.08, 1.06)
    ax_2b.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_2b.set_xticks(np.arange(5), coh_short)
    ax_2b.tick_params(axis="x", labelsize=6.75)
    ax_2b.set_ylabel("Max |Δτ| drift per stratum", labelpad=3)
    ax_2b.legend(loc="center right", bbox_to_anchor=(1.0, 0.24), fontsize=6.4, handletextpad=0.3)

    # ── Panel c: BLEND Fig. 6e-style 360-Gene x 39-Contrast Panorama + Coupled Mechanism Track ──
    panel_tag(fig, 8, 410, "C", "Longitudinal specificity remodeling panorama (25,079 CNS + 7,954 calibration calls)")
    ax_2c_top = fig.add_axes(pt_rect(fig, 38, 368, 272, 9))
    ax_2c = fig.add_axes(pt_rect(fig, 38, 184, 272, 181))
    style_framed_ax(ax_2c_top, framed=True, grid="none")
    style_framed_ax(ax_2c, framed=True, grid="none")

    mat_p = pano["matrix"]
    organs_p = pano["organs"]
    cohorts_p = pano["cohorts"]
    cohorts_h = np.array(["HumanBrain" if c == "GSE209552" else o for c, o in zip(cohorts_p, organs_p)])
    org_code = np.array([{"Brain": 0, "HumanBrain": 1, "Lung": 2, "Kidney": 3}[k] for k in cohorts_h])[None, :]
    cm_org = mpl.colors.ListedColormap([BLUE_FILL, TEAL_FILL, PURPLE_FILL, AMBER_FILL])
    ax_2c_top.pcolormesh(org_code, cmap=cm_org, vmin=-0.5, vmax=3.5, edgecolors="none")
    ax_2c_top.plot([0, 39], [0, 0], lw=0)
    ax_2c_top.set_xticks([])
    ax_2c_top.set_yticks([])

    cm_dt = CM_DIV_TWC.with_extremes(bad="#EEF2F6")
    ax_2c.pcolormesh(np.ma.masked_invalid(mat_p), cmap=cm_dt, vmin=-0.42, vmax=0.42, shading="flat")
    ax_2c.plot([0, 39], [0, 0], lw=0)
    bounds_c = [i for i in range(1, len(cohorts_p)) if cohorts_p[i] != cohorts_p[i - 1]]
    for b_x in bounds_c:
        ax_2c.axvline(b_x, color="white", lw=0.75, zorder=3)
        ax_2c_top.axvline(b_x, color="white", lw=0.75, zorder=3)
    spans = [0] + bounds_c + [len(cohorts_p)]
    centers = [0.5 * (spans[i] + spans[i + 1]) for i in range(len(spans) - 1)]
    c_tags = [cohorts_p[spans[i]].replace("GSE", "") for i in range(len(spans) - 1)]
    ax_2c.set_xticks(centers, c_tags, rotation=90, ha="center")
    ax_2c.set_yticks([0, 180, 360], ["1", "180", "360"])
    ax_2c.tick_params(axis="x", labelsize=6.0, pad=1.5)
    ax_2c.set_ylabel("360 multi-cohort orthologs", labelpad=2.5)
    ax_2c.set_xlabel("39 longitudinal contrasts across 10 cohorts (GSE ID)", labelpad=1.8)

    ax_2c_cb = fig.add_axes(pt_rect(fig, 220, 390, 88, 5.5))
    style_framed_ax(ax_2c_cb, framed=True, grid="none")
    ax_2c_cb.pcolormesh(np.linspace(-0.42, 0.42, 100)[None, :], cmap=CM_DIV_TWC, vmin=-0.42, vmax=0.42)
    ax_2c_cb.plot([0, 100], [0, 0], lw=0)
    ax_2c_cb.set_xticks([0, 50, 100], ["−0.4", "0", "+0.4"])
    ax_2c_cb.set_yticks([])
    ax_2c_cb.tick_params(labelsize=6.2, length=1.5, pad=1)
    fig_text(fig, 214, 392, "Δτ", size=7.0, weight="bold", ha="right")
    for ox, o_lab, o_col in [(36, "Mouse CNS", BLUE), (86, "Human CNS", TEAL), (138, "Lung", PURPLE), (167, "Kidney", AMBER)]:
        fig_text(fig, ox, 392, f"■ {o_lab}", size=6.55, color=o_col, weight="bold")

    ax_2c_r = fig.add_axes(pt_rect(fig, 388, 184, 82, 193))
    style_framed_ax(ax_2c_r, framed=True, grid="x")
    grp_names = [
        "180862 cortex", "180862 hipp.", "247339 cortex", "247339 hipp.",
        "226207 SWI", "269748 multi-TBI", "277487 severe", "209552 human",
        "167459 sorted", "330624 KA", "141259 lung", "139107 kidney",
    ]
    grouped = list(atlas.groupby(["cohort", "region"], sort=False))
    assert len(grouped) == 12
    for idx_g, ((_, _), g_df) in enumerate(grouped):
        tot_c = int(g_df.n_practical_calls.sum())
        if tot_c > 0:
            shares = [float(g_df[mc].sum()) / tot_c * 100.0 for mc in MECH_COLS]
            left_s = 0.0
            for m_i, sh in enumerate(shares):
                ax_2c_r.fill_betweenx([idx_g - 0.34, idx_g + 0.34], left_s, left_s + sh,
                                      color=MECH_FILLS[m_i], edgecolor="white", lw=0.35)
                left_s += sh
        else:
            ax_2c_r.fill_betweenx([idx_g - 0.28, idx_g + 0.28], 0.0, 100.0,
                                  color="#EEF2F6", edgecolor=SLATE_LIGHT, lw=0.4)
        ax_2c_r.scatter([0.0], [idx_g], s=6, color="white", alpha=0.0)
        fig_text(fig, 503, 377 - (idx_g + 0.5) * (193.0 / 12.0), f"{tot_c:,}", size=6.65,
                 color=TEAL if idx_g == 7 else INK, weight="bold" if idx_g == 7 else "normal", ha="right")
    ax_2c_r.set_ylim(11.55, -0.55)
    ax_2c_r.set_xlim(0, 100)
    ax_2c_r.set_xticks([0, 50, 100])
    ax_2c_r.set_yticks(np.arange(12), grp_names)
    ax_2c_r.tick_params(axis="y", labelsize=6.55, pad=2)
    ax_2c_r.get_yticklabels()[7].set_color(TEAL)
    ax_2c_r.get_yticklabels()[7].set_fontweight("bold")
    ax_2c_r.set_xlabel("Mechanism share (%)", labelpad=2)
    fig_text(fig, 503, 381, "Calls", size=6.85, weight="bold", ha="right")

    # ── Panels d & e: Peripheral Organ Generalization (Shared External Legend Strip) ──
    for j, (coh, p_x, ax_x, title, tags, times, y_lim, y_tks, expected) in enumerate([
        ("GSE141259", 8, 38, "External calibration: bleomycin lung (GSE141259)",
         ["d3", "d7", "d10", "d14", "d21", "d28"], [3, 7, 10, 14, 21, 28], 178, [0, 50, 100, 150], (1463, 414)),
        ("GSE139107", 262, 294, "External calibration: kidney IRI (GSE139107)",
         ["4h_IRI", "12h_IRI", "2d_IRI", "14d_IRI", "6w_IRI"], [4, 12, 48, 336, 1008], 1360, [0, 400, 800, 1200], (6491, 1252)),
    ]):
        fr = atlas[atlas.cohort.eq(coh)].set_index("contrast_t1").loc[tags]
        tot_p, sw_p = int(fr.n_practical_calls.sum()), int(fr[MECH_COLS[-1]].sum())
        assert (tot_p, sw_p) == expected
        if j == 0:
            panel_tag(fig, p_x, 142, "D", title)
        else:
            panel_tag(fig, p_x, 142, "E", title)
        ax_p = fig.add_axes(pt_rect(fig, ax_x, 30, 206, 86))
        style_framed_ax(ax_p, framed=True, grid="both")
        if j == 1:
            ax_p.set_xscale("log")
            ax_p.minorticks_off()
        ax_p.fill_between(times, 0, fr[MECH_COLS[0]].to_numpy(), color=BLUE_FILL, alpha=0.13, lw=0, zorder=1)
        for m_i, mc in enumerate(MECH_COLS):
            vals = fr[mc].to_numpy()
            ax_p.plot(times, vals, color=MECH_STROKES[m_i], lw=1.25, ls=["-", "--", "-.", ":"][m_i],
                      zorder=3, label=MECH_TITLES[m_i] if j == 0 else None)
            ax_p.scatter(times, vals, color=MECH_STROKES[m_i], marker=MECH_MARKERS[m_i],
                         s=18, edgecolors="white", linewidths=0.45, zorder=4)
        ax_p.set_xlim(*[(2.0, 29.2), (3.1, 1320.0)][j])
        ax_p.set_ylim(-0.04 * y_lim, y_lim)
        ax_p.set_yticks(y_tks)
        ax_p.set_xticks(times, [t.split("_")[0] for t in tags])
        ax_p.set_ylabel("Remodeled genes", labelpad=2.5)
        ax_p.set_xlabel(["Days after bleomycin", "Time after reperfusion (log scale)"][j], labelpad=2)
        if j == 0:
            h_2d, l_2d = ax_p.get_legend_handles_labels()
            fig.legend(h_2d, l_2d, loc="center", bbox_to_anchor=(0.52, 126.0 / 636.0),
                       ncol=4, fontsize=6.5, columnspacing=1.2, handletextpad=0.35)

    return fig, [(ax_2a, ax_2a_m), (ax_2c, ax_2c_top)]


def verify_saved_pair(png: Path, pdf: Path):
    with Image.open(png) as im, fitz.open(pdf) as doc:
        assert abs(im.width - W_PT * 600 / 72) < 2 and all(abs(d - 600) < 0.05 for d in im.info["dpi"])
        assert len(doc) == 1 and abs(doc[0].rect.width - W_PT) < 0.05
        assert doc[0].get_fonts() and not doc[0].get_images(), f"PDF {pdf.name} must be pure vector!"
        im.verify()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    canary_gate(lambda: pd.read_csv(TABLES / "SimBenchmark_v40_Planted_DeltaTau_ByScenario.csv", nrows=1), "Fig1-2 CSV")

    d1 = load_fig1_inputs()
    d2 = load_fig2_inputs()
    for stem, builder, payload in [(FIG1_STEM, build_fig1, d1), (FIG2_STEM, build_fig2, d2)]:
        fig, coupled = builder(payload)
        print(stem, end=" -> ")
        check_geometry_v46(fig, coupled_axes=coupled)
        if not args.check:
            png, pdf = OUT / f"{stem}.png", OUT / f"{stem}.pdf"
            fig.savefig(png, dpi=600, pil_kwargs={"compress_level": 3})
            fig.savefig(pdf, dpi=600, metadata={"Title": stem.replace("_", " ")})
            verify_saved_pair(png, pdf)
            print("Saved", png.name, "&", pdf.name)
        plt.close(fig)


if __name__ == "__main__":
    main()
