from gate import canary_gate
"""Cell Systems (174 mm double-column, uppercase A-F) Figures 3, 4, and 5 for ChronoSpec v4.6."""
import sys
sys.dont_write_bytecode = True
import os
for _env_k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_env_k] = "1"
import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import anndata as ad
from scipy import stats
from PIL import Image
import fitz
import matplotlib as mpl
mpl.use("Agg")
mpl.rcParams.update({"legend.frameon": False, "pdf.fonttype": 42})
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, PowerNorm
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from matplotlib import patheffects as pe

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import chronospec as cs
import v40_01_resweep_all_12_cohorts as sw
from visual_tokens_v46 import (
    W_PT, INK, MUTED, SLATE, SLATE_LIGHT, GRID, STRIP_BG, PALE_TEAL, PALE_CORAL, PALE_BLUE,
    TEAL, TEAL_FILL, CORAL, CORAL_FILL, BLUE, BLUE_FILL, PURPLE, PURPLE_FILL, AMBER, AMBER_FILL,
    MECH_EVENTS, MECH_TITLES, MECH_STROKES, MECH_FILLS,
    CM_SEQ_TEAL,
    make_canvas, pt_rect, style_framed_ax, add_facet_strip, fig_text, panel_tag,
    style_violin_parts, box_props, assert_zero_element_overlap, check_geometry_v46,
)

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "tables"
D = ROOT / "data" / "stage0_tensors"
CACHE_DIR = ROOT / "scratch" / "v42_plot_cache"
OUT = ROOT / "figures_v46"

STEMS = {
    3: "Fig3_CrossSpecies_ABI_FourWay_Remodeling_and_Swaps",
    4: "Fig4_ZeroBias_Orthogonal_SRI_Perturbation",
    5: "Fig5_Matched_Translational_Benchmark_and_ChronoBBB",
}
LIN_NAMES = {
    "Resident_MG": "Microglia",
    "ASC": "Astrocytes",
    "ODC": "Oligodend.",
    "OPC": "OPCs",
    "NEU": "Neurons",
    "VASC": "Vascular",
    "Infiltrating_MonoMac": "Mono/Mac",
    "Neutrophils": "Neutrophils",
    "EPEN": "Ependymal",
    "Whole_tissue": "Whole tissue",
}
LIN_SHORT = {
    "Resident_MG": "MG",
    "ASC": "ASC",
    "ODC": "ODC",
    "OPC": "OPC",
    "NEU": "NEU",
    "VASC": "VASC",
    "Infiltrating_MonoMac": "Mono",
    "Neutrophils": "Neut",
    "EPEN": "EPEN",
}
MOUSE, HUMAN, CCI = "GSE180862", "GSE209552", "GSE269748"
SUB = "Subacute_84_192h"


def preflight():
    assert (sw.DATA, sw.TABLES) == (D, T)
    master, bench, sri = [
        json.loads((D / name).read_text(encoding="utf-8"))
        for name in (sw.MASTER, "v40_p2_2_benchmark_summary.json", "v40_p2_3_loco_sri_bbb_summary.json")
    ]
    assert master["chronospec"] == cs.__version__ == "0.4.0" and sw.PARAM == master["parameters"]
    assert sw.sha(Path(cs.tl.__file__)) == master["tl_sha256"]
    for name in (
        "v40_Gene_Longitudinal_Remodeling_Catalog.csv",
        "v40_Table2_Perturbation_SRI_Orthogonal.csv",
        "v40_Table3_Matched_Translational_Benchmark.csv",
        "v40_TableS4_ChronoBBB_Sensitivity_Ledger.csv",
        "v40_ClinicalTrials_Target_Audit.csv",
        "v40_Table1_Target_ChronoBBB_Exemplars.csv",
    ):
        expected = (
            master["table_sha256"][name]
            if name == "v40_Gene_Longitudinal_Remodeling_Catalog.csv"
            else bench["output_sha256"]["tables/" + name]
            if name in ("v40_Table3_Matched_Translational_Benchmark.csv", "v40_ClinicalTrials_Target_Audit.csv")
            else sri["sha256"][name]
        )
        assert sw.sha(T / name) == expected, name
    return master


def select_row(g: pd.DataFrame, symbol: str, post: str, cohort: str, region: str = None):
    mask = g.gene.eq(symbol) & g.contrast_t1.eq(post) & g.cohort.eq(cohort)
    if region:
        mask &= g.region.eq(region)
    assert mask.sum() == 1, (symbol, post, cohort, region)
    return g.loc[mask].iloc[0]


def fit_exemplar_profiles(master, exemplars, catalog):
    out = {}
    for cohort, region, symbols in [
        (CCI, "Cortex_Hippocampus_UpperQuad", ["Dapp1"]),
        (HUMAN, "Cortex", ["DAPP1", "C3", "FOLH1"]),
        (MOUSE, "Hippocampus", ["S1pr3"]),
    ]:
        info = master["fits"][cohort]
        pb, groups, _ = sw.load_input(cohort)
        ix = groups[region]
        obj = ad.AnnData(X=pb.layers["counts"][ix], obs=pb.obs.iloc[ix].copy(), var=pb.var)
        col, base, _ = sw.PLAN[cohort][-1]
        post = exemplars[symbols[0]].contrast_t1
        donor = info["donor_col"]
        fit = cs.tl.specificity_longitudinal(obj, base, post, time_col=col, donor_col=donor, **sw.PARAM)
        for symbol in symbols:
            ref = exemplars[symbol] if symbol != "FOLH1" else select_row(catalog, symbol, SUB, HUMAN)
            i = obj.var_names.get_loc(symbol)
            for k in ("tau_t0", "tau_t1", "d_js", "qval_vector_remodel", "qval_scalar_vst"):
                np.testing.assert_allclose(fit[k][i], ref[k], rtol=1e-6, atol=1e-13)
            rates = pd.DataFrame([fit["rates_t0"][i], fit["rates_t1"][i]], columns=fit["lineages"]) * 1e6
            if symbol == "FOLH1":
                assert ref.dom_t0 == ref.dom_t1 == "ODC"
                continue
            out[symbol] = rates
    return out


def compute_shared_species_counts(master, g: pd.DataFrame):
    cons = master["conserved"]
    ok = g.loc[[r.gene_upper not in master["fits"][r.cohort]["ambiguous_upper"] for r in g.itertuples()]]
    human = ok[ok.cohort == HUMAN]
    pairs = []
    for cohorts, field in [
        (sw.SC[:-1] + sw.FACS, "all_mouse_cns"),
        (tuple(c for c in sw.SC[:-1] if c != CCI), "mouse_sc_sn_without_GSE269748"),
    ]:
        mouse = ok[ok.cohort.isin(cohorts)]
        ids = set(human.gene_upper) & set(mouse.gene_upper)
        assert len(ids) == cons[field]["n_overlap"]
        vals = [
            len(set(mouse.loc[mouse.mechanism == m, "gene_upper"]) & set(human.loc[human.mechanism == m, "gene_upper"]))
            for m in MECH_EVENTS
        ]
        pairs.append([len(ids), *vals])
    return np.asarray(pairs)


def compute_donor_projection(study: pd.DataFrame):
    pb = ad.read_h5ad(D / "GSE247339_pseudobulk.h5ad")
    o = pb.obs
    o["nat_phase"] = o.time.astype(str) + "_" + o.condition.astype(str)
    purity_247 = sw.markers(pb, "GSE247339", sw.regions("GSE247339", o))
    assert min(v["region"]["minimum"] for v in purity_247.values()) >= 3.0, "PURITY FAIL on GSE247339_pseudobulk.h5ad"
    counts = pb.layers["counts"]
    o_hip = o[(o.region == "Hippocampus") & (o.time == "21d")]
    result = {}
    for lin in list(LIN_NAMES)[:6]:
        rows = []
        for arm in ("Sham", "TBI", "T4"):
            part = o_hip[o_hip.condition == arm]
            x = np.stack([
                counts[pb.obs.index.get_indexer(g.index)].sum(0)
                for _, g in part[part.lineage == lin].groupby("donor", observed=True)
            ])
            rows.append(np.log1p(x / x.sum(1, keepdims=True) * 1e4))
        top = np.argsort(rows[0].mean(0))[-200:]
        a, b, c = (z[:, top] for z in rows)
        observed = cs.tl.sri_orthogonal(a, b, c, seed=42, n_permutations=0)
        ref = study.loc[(study.lineage == lin) & (study.region == "Hippocampus") & (study.time == "21d")]
        np.testing.assert_allclose(observed["sri_perp"], ref.sri_perp.item(), rtol=1e-7)
        direction = b.mean(0) - a.mean(0)
        scores = ((np.stack((a, b, c)) - a.mean(0)) @ direction) / (direction @ direction)
        result[lin] = scores
    return result


def build_fig3(master):
    cat = pd.read_csv(T / "v40_Gene_Longitudinal_Remodeling_Catalog.csv")
    g = cat[(cat.organ == "Brain") & cat.practical_remodel_call]
    subset = g[
        ((g.cohort == MOUSE) & (g.contrast_t1 == "24h_TBI"))
        | ((g.cohort == "GSE226207") & g.contrast_t1.isin(["3d_SWI", "5d_SWI"]))
        | ((g.cohort == HUMAN) & g.contrast_t1.isin([SUB, "TBI"]))
    ].copy()
    np.testing.assert_allclose(subset.dtau_dom + subset.dtau_off, subset.delta_tau, atol=1e-12)
    ex = {"Dapp1": select_row(g, "Dapp1", "7d_CCI", CCI)}
    for k in ("DAPP1", "RUNX1", "C3", "PLAUR"):
        ex[k] = select_row(subset, k, "TBI" if k == "PLAUR" else SUB, HUMAN)
    for k in ("S1pr3", "Gbp2", "Tnfrsf12a", "S100a10"):
        ex[k] = select_row(subset, k, "24h_TBI", MOUSE, "Cortex" if k == "Tnfrsf12a" else "Hippocampus")
    rates = fit_exemplar_profiles(master, ex, cat)
    both = compute_shared_species_counts(master, g)
    donors = pd.read_csv(D / "GSE209552_human_15unique_donors_0_192h_trajectory.csv")

    fig = make_canvas(646.0)
    _gs_meta = GridSpec(3, 2, figure=fig, width_ratios=[1.2, 1.0], height_ratios=[1.35, 1.15, 0.95])

    # ── Panel a: De-cluttered 2D Shapley Phase Plane + Top & Right Marginal KDEs ──
    panel_tag(fig, 8, 632, "A", f"Shapley remodeling phase plane ({len(subset):,} CNS pairs)")
    ax_3a = fig.add_axes(pt_rect(fig, 42, 426, 170, 150))
    ax_3a_t = fig.add_axes(pt_rect(fig, 42, 579, 170, 24))
    ax_3a_r = fig.add_axes(pt_rect(fig, 215, 426, 28, 150))
    style_framed_ax(ax_3a, framed=True, grid="both")
    style_framed_ax(ax_3a_t, framed=True, grid="x")
    style_framed_ax(ax_3a_r, framed=True, grid="y")

    scale = 0.045
    u = lambda arr: np.arcsinh(np.asarray(arr) / scale)
    bnd = float(u(0.78))
    t_ax = np.array([-bnd, 0.0, bnd])
    ax_3a.fill_between(t_ax, -t_ax, bnd, facecolor="#EBF7F4", lw=0, zorder=0)
    ax_3a.fill_between(t_ax, -bnd, -np.abs(t_ax), facecolor="#FEF2EB", lw=0, zorder=0)
    ax_3a.fill_between(t_ax[:2], t_ax[:2], -t_ax[:2], facecolor="#F3EFFA", lw=0, zorder=0)
    ax_3a.axhline(0.0, color=SLATE_LIGHT, lw=0.55, zorder=1)
    ax_3a.axvline(0.0, color=SLATE_LIGHT, lw=0.55, zorder=1)
    ax_3a.plot([-bnd, bnd], [bnd, -bnd], ls="--", lw=0.75, color=INK, zorder=2)

    cmap_js = LinearSegmentedColormap.from_list("js_div", ["#8CAEC7", BLUE, TEAL, AMBER_FILL, CORAL])
    norm_js = PowerNorm(0.48, vmin=0.0, vmax=float(subset.d_js.max()))
    ux_all, uy_all = u(subset.dtau_dom), u(subset.dtau_off)
    is_sw = subset.mechanism.eq("Dominant_Lineage_Swap").to_numpy()
    for mask_s, mk, sz, alp in [(~is_sw, "o", 2.8, 0.50), (is_sw, "^", 8.5, 0.85)]:
        sub_m = subset.iloc[np.flatnonzero(mask_s)].sort_values("d_js")
        ax_3a.scatter(u(sub_m.dtau_dom), u(sub_m.dtau_off), c=sub_m.d_js, cmap=cmap_js, norm=norm_js,
                      s=sz, marker=mk, linewidths=0, alpha=alp, zorder=3)
    gx3, gy3 = np.meshgrid(np.linspace(-bnd * 0.86, bnd * 0.86, 38), np.linspace(-bnd * 0.86, bnd * 0.86, 38))
    kde3 = stats.gaussian_kde(np.vstack([ux_all, uy_all]), bw_method=0.24)(np.vstack([gx3.ravel(), gy3.ravel()])).reshape(gx3.shape)
    cs_3a = ax_3a.contour(gx3, gy3, kde3, levels=np.quantile(kde3, [0.76, 0.91]), colors=[INK], linewidths=0.45, alpha=0.55, zorder=4)

    # Call out ONLY the 3 Panel-c exemplar anchors in outer empty margin pockets (zero overlap with contours/diagonal)
    local_targets = {
        "DAPP1": (2.35, 2.88),
        "S1pr3": (2.30, -2.92),
        "C3": (-2.45, -2.85),
    }
    halo = [pe.Stroke(linewidth=1.8, foreground="white"), pe.Normal()]
    txt_3a, ldr_3a = [], []
    for sym, (tx_e, ty_e) in local_targets.items():
        r_e = ex[sym]
        xe, ye = float(u(r_e.dtau_dom)), float(u(r_e.dtau_off))
        ax_3a.scatter([xe], [ye], s=26, marker="^" if r_e.mechanism == "Dominant_Lineage_Swap" else "o",
                      facecolor=cmap_js(norm_js(r_e.d_js)), edgecolor="white", lw=0.8, zorder=6)
        x_end = xe + 0.82 * (tx_e - xe)
        y_end = ye + 0.82 * (ty_e - ye)
        ax_3a.plot([xe, x_end], [ye, y_end], color=INK, lw=0.55, zorder=5, path_effects=halo)
        t_obj = ax_3a.text(tx_e, ty_e, sym, fontsize=6.8, fontstyle="italic", fontweight="bold",
                           color=INK, ha="center", va="center", zorder=7, path_effects=halo)
        txt_3a.append(t_obj)
        ldr_3a.append(((xe, ye), (x_end, y_end), sym))

    t_dec = ax_3a.text(-2.38, 2.98, "Δτ = 0 axis", fontsize=6.15, fontweight="bold", color=CORAL, ha="left", va="center", zorder=7, path_effects=halo)
    txt_3a.append(t_dec)
    tks = [-0.5, -0.1, 0.0, 0.1, 0.5]
    tk_lbl = ["−0.5", "−0.1", "0", "0.1", "0.5"]
    ax_3a.set_xlim(-bnd, bnd)
    ax_3a.set_ylim(-bnd, bnd)
    ax_3a.set_xticks(u(tks), tk_lbl)
    ax_3a.set_yticks(u(tks), tk_lbl)
    ax_3a.set_xlabel("Dominant-lineage contribution to Δτ", labelpad=2.5)
    ax_3a.set_ylabel("Off-target contribution to Δτ", labelpad=2.5)

    segs_3a = [((-bnd, bnd), (bnd, -bnd), "diag_zero")]
    for seg in cs_3a.allsegs:
        for poly in seg:
            for k_p in range(len(poly) - 1):
                segs_3a.append((tuple(poly[k_p]), tuple(poly[k_p + 1]), "contour"))
    # Verify text boxes do not overlap any KDE contour or the Δτ=0 diagonal
    assert_zero_element_overlap(fig, ax_3a, txt_3a, data_segments=segs_3a, leader_segments=[], pad_px=1.5)

    g_lin = np.linspace(-bnd, bnd, 180)
    for m_ev, m_col in zip(MECH_EVENTS, MECH_STROKES):
        sub_ev = subset[subset.mechanism == m_ev]
        kx = stats.gaussian_kde(u(sub_ev.dtau_dom), bw_method=0.25)(g_lin)
        ky = stats.gaussian_kde(u(sub_ev.dtau_off), bw_method=0.25)(g_lin)
        ax_3a_t.fill_between(g_lin, 0, kx / kx.max(), color=m_col, alpha=0.18, lw=0)
        ax_3a_t.plot(g_lin, kx / kx.max(), color=m_col, lw=0.85)
        ax_3a_r.fill_betweenx(g_lin, 0, ky / ky.max(), color=m_col, alpha=0.18, lw=0)
        ax_3a_r.plot(ky / ky.max(), g_lin, color=m_col, lw=0.85)
    ax_3a_t.set_xlim(-bnd, bnd)
    ax_3a_t.set_ylim(0, 1.15)
    ax_3a_t.set_xticks(u(tks), [""] * 5)
    ax_3a_t.set_yticks([])
    ax_3a_r.set_xlim(0, 1.15)
    ax_3a_r.set_ylim(-bnd, bnd)
    ax_3a_r.set_xticks([])
    ax_3a_r.set_yticks(u(tks), [""] * 5)

    for mx_p, m_short, m_col in [(10, "■ Spillover", BLUE), (53, "■ Loss", AMBER), (83, "■ Neo", PURPLE), (110, "▲ Swap", CORAL)]:
        fig_text(fig, mx_p, 615, m_short, size=6.15, color=m_col, weight="bold")
    ax_3a_cb = fig.add_axes(pt_rect(fig, 166, 612, 74, 5.5))
    style_framed_ax(ax_3a_cb, framed=True, grid="none")
    ax_3a_cb.pcolormesh(np.linspace(0, norm_js.vmax, 90)[None, :], cmap=cmap_js, norm=norm_js)
    ax_3a_cb.plot([0, 90], [0, 0], lw=0)
    ax_3a_cb.set_xticks([0, 90], ["0", f"{norm_js.vmax:.2f}"])
    ax_3a_cb.set_yticks([])
    ax_3a_cb.tick_params(labelsize=6.0, length=1.2, pad=1)
    fig_text(fig, 162, 615, "$D_{JS}$", size=6.5, color=MUTED, ha="right")

    # ── Panel b: Framed Scalar vs Vector Lineage-Swap Discovery Capsules ──
    panel_tag(fig, 264, 632, "B", "Scalar vs vector test on lineage swaps")
    ax_3b = fig.add_axes(pt_rect(fig, 326, 426, 176, 190))
    style_framed_ax(ax_3b, framed=True, grid="x")
    sw_order = ["Dapp1", "DAPP1", "S1pr3", "Gbp2", "Tnfrsf12a", "S100a10", "RUNX1", "PLAUR"]
    ax_3b.axvline(-np.log10(0.05), ls="--", lw=0.8, color=CORAL, zorder=2)
    ax_3b.text(-np.log10(0.05) + 0.18, -0.74, "q = 0.05", fontsize=6.0, fontweight="bold", color=CORAL, ha="left", va="center")
    y_labels_b = []
    for i, sym in enumerate(sw_order):
        r = ex[sym]
        a0, a1 = float(-np.log10(r.qval_scalar_vst)), float(-np.log10(r.qval_vector_remodel))
        c_fill = TEAL_FILL if i < 2 else BLUE_FILL
        c_strk = TEAL if i < 2 else BLUE
        ax_3b.fill_betweenx([i - 0.22, i + 0.22], a0, a1, color=c_fill, alpha=0.28, lw=0, zorder=2)
        ax_3b.scatter([a0], [i], s=20, marker="o", facecolors="white", edgecolors=SLATE, lw=0.95, zorder=4,
                      label="Scalar VST" if i == 0 else None)
        ax_3b.scatter([a1], [i], s=24, marker="D", color=c_strk, edgecolors="white", lw=0.55, zorder=5,
                      label="Vector Helmert" if i == 0 else None)
        handoff = f"{LIN_SHORT[r.dom_t0]}→{LIN_SHORT[r.dom_t1]}"
        ax_3b.text(a1 + 0.28, i, handoff, va="center", fontsize=6.4, color=c_strk,
                   fontweight="bold" if i < 2 else "normal")
        sp_tag = "Mm" if r.species == "Mouse" else "Hs"
        y_labels_b.append(rf"$\it{{{sym}}}$ ({sp_tag})")
    ax_3b.set_ylim(len(sw_order) - 0.5, -1.02)
    ax_3b.set_xlim(-0.4, 12.6)
    ax_3b.set_xticks([0, 2, 4, 6, 8, 10])
    ax_3b.set_yticks(np.arange(len(sw_order)), y_labels_b)
    ax_3b.tick_params(axis="y", labelsize=6.8)
    for yt in ax_3b.get_yticklabels()[:2]:
        yt.set_color(TEAL)
        yt.set_fontweight("bold")
    ax_3b.set_xlabel(r"Significance, $-\log_{10}(q)$", labelpad=2.5)
    ax_3b.legend(loc="upper right", ncol=2, fontsize=6.3, columnspacing=0.6, handletextpad=0.25)

    # ── Panel c: 4-Facet Donor-Adjusted 9-Lineage Trajectories (Shared Clean Legend) ──
    panel_tag(fig, 8, 392, "C", "Donor-adjusted nine-lineage expression trajectories")
    lin_order = ["Resident_MG", "Neutrophils", "Infiltrating_MonoMac", "ASC", "VASC", "NEU", "ODC", "OPC", "EPEN"]
    c_specs = [
        ("Dapp1", r"$\it{Dapp1}$ (Mouse 7 d)", "#DCEEEB"),
        ("DAPP1", r"$\it{DAPP1}$ (Human 84–192 h)", "#DCEEEB"),
        ("S1pr3", r"$\it{S1pr3}$ (Mouse 24 h)", STRIP_BG),
        ("C3", r"$\it{C3}$ (Human 84–192 h)", STRIP_BG),
    ]
    cx_origins = [72, 182, 292, 402]
    for idx_c, (sym, st_title, st_bg) in enumerate(c_specs):
        ax_c = fig.add_axes(pt_rect(fig, cx_origins[idx_c], 208, 100, 152))
        style_framed_ax(ax_c, framed=True, grid="both")
        add_facet_strip(fig, ax_c, st_title, height_pt=12.0, bg=st_bg, fg=TEAL if idx_c < 2 else INK, fontsize=7.0)
        vals_df = rates[sym]
        ref = ex[sym]
        ax_c.set_xscale("log")
        for j_l, lin in enumerate(lin_order):
            if lin not in vals_df:
                continue
            v0, v1 = float(vals_df[lin].iloc[0]), float(vals_df[lin].iloc[1])
            if lin in (ref.dom_t0, ref.dom_t1):
                ax_c.fill_betweenx([j_l - 0.38, j_l + 0.38], 0.06, 1800.0, color=PALE_TEAL, alpha=0.75, lw=0, zorder=0)
            ax_c.fill_betweenx([j_l - 0.14, j_l + 0.14], min(v0, v1), max(v0, v1), color=TEAL_FILL, alpha=0.35, lw=0, zorder=2)
            ax_c.scatter([v0], [j_l - 0.10], s=14, marker="o", facecolors="white", edgecolors=BLUE, lw=0.85, zorder=4,
                         label="Baseline" if (idx_c == 0 and j_l == 0) else None)
            ax_c.scatter([v1], [j_l + 0.10], s=17, marker="D", color=TEAL, edgecolors="white", lw=0.45, zorder=5,
                         label="Post-injury" if (idx_c == 0 and j_l == 0) else None)
        ax_c.set_xlim(0.06, 1800.0)
        ax_c.set_ylim(len(lin_order) - 0.45, -0.55)
        ax_c.set_xticks([0.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1k"])
        ax_c.minorticks_off()
        ax_c.set_yticks(np.arange(len(lin_order)), [LIN_NAMES[k] for k in lin_order] if idx_c == 0 else [""] * len(lin_order))
        ax_c.tick_params(labelsize=6.6, pad=1.8)
        if idx_c == 0:
            hc, lc = ax_c.get_legend_handles_labels()
            fig.legend(hc, lc, loc="center right", bbox_to_anchor=(0.985, 392.0 / 646.0),
                       ncol=2, fontsize=6.5, columnspacing=0.9, handletextpad=0.3)
    fig_text(fig, 287, 189, "Donor-adjusted expression rate (CPM, log scale)", size=7.8, color=INK, ha="center")

    # ── Panel d: Conserved Cross-Species Mechanism Concordance (De-cluttered) ──
    panel_tag(fig, 8, 166, "D", "Conserved human–mouse remodeling")
    ax_3d = fig.add_axes(pt_rect(fig, 88, 34, 152, 114))
    style_framed_ax(ax_3d, framed=True, grid="x")
    for i, (full_n, filt_n) in enumerate(both[:, 1:].T):
        ax_3d.fill_betweenx([i - 0.22, i + 0.22], filt_n, full_n, color=TEAL_FILL, alpha=0.26, lw=0, zorder=2)
        ax_3d.scatter([filt_n], [i], s=20, marker="o", facecolors="white", edgecolors=BLUE, lw=0.95, zorder=4,
                      label="Excl. 269748 (77)" if i == 0 else None)
        ax_3d.scatter([full_n], [i], s=24, marker="D", color=TEAL, edgecolors="white", lw=0.5, zorder=5,
                      label="All CNS (180)" if i == 0 else None)
        ax_3d.text(full_n + 1.2, i, str(int(full_n)), va="center", fontsize=6.8, color=TEAL, fontweight="bold")
    ax_3d.set_ylim(3.55, -1.25)
    ax_3d.set_xlim(-1.5, 43.0)
    ax_3d.set_xticks([0, 10, 20, 30, 40])
    ax_3d.set_yticks(np.arange(4), MECH_TITLES)
    ax_3d.tick_params(axis="y", labelsize=6.85)
    ax_3d.set_xlabel("Orthologs with identical mechanism", labelpad=2.5)
    ax_3d.legend(loc="upper right", ncol=2, fontsize=5.95, columnspacing=0.5, handletextpad=0.2)

    # ── Panel e: BLEND Fig. 6a-style Human 15-Donor Coupling + 95% CI Ribbon ──
    x_h = donors.ectopic_neuronal_isg_spillover.to_numpy()
    y_h = donors.glial_reactive_score.to_numpy()
    rho_h, p_h = stats.spearmanr(x_h, y_h)
    panel_tag(fig, 256, 166, "E", "Human neuronal spillover & glial reactivity (n = 15)")
    ax_3e = fig.add_axes(pt_rect(fig, 290, 34, 212, 114))
    style_framed_ax(ax_3e, framed=True, grid="both")
    sl, ic = np.polyfit(x_h, y_h, 1)
    gx_h = np.linspace(x_h.min() - 0.06, x_h.max() + 0.06, 120)
    fit_h = ic + sl * gx_h
    se_h = np.sqrt(np.sum((y_h - (ic + sl * x_h)) ** 2) / (len(x_h) - 2) * (1.0 / len(x_h) + (gx_h - x_h.mean()) ** 2 / np.sum((x_h - x_h.mean()) ** 2)))
    ci_h = stats.t.ppf(0.975, len(x_h) - 2) * se_h
    ax_3e.fill_between(gx_h, fit_h - ci_h, fit_h + ci_h, color=TEAL_FILL, alpha=0.18, lw=0, zorder=1)
    ax_3e.plot(gx_h, fit_h, color=INK, lw=1.15, zorder=2)
    ph_specs = [
        ("0h_Control", "Control", SLATE, "o"),
        ("Hyperacute_4_9h", "4–9 h", BLUE, "s"),
        ("Acute_24_57h", "24–57 h", TEAL, "^"),
        (SUB, "84–192 h", CORAL, "D"),
    ]
    for ph_code, ph_lbl, ph_col, ph_mk in ph_specs:
        m_p = donors.phase_bin.eq(ph_code).to_numpy()
        ax_3e.scatter(x_h[m_p], y_h[m_p], s=28, marker=ph_mk, color=ph_col, edgecolors="white", lw=0.6, zorder=4, label=ph_lbl)
    ax_3e.text(2.50, 1.40, f"Spearman ρ = {rho_h:.3f}, P = {p_h:.3f}",
               ha="right", va="bottom", fontsize=6.5, fontweight="bold", color=TEAL)
    ax_3e.set_xlim(0.56, 2.56)
    ax_3e.set_ylim(1.22, 4.48)
    ax_3e.set_xticks([0.75, 1.25, 1.75, 2.25])
    ax_3e.set_yticks([1.5, 2.5, 3.5, 4.5])
    ax_3e.set_xlabel("Ectopic neuronal ISG spillover score", labelpad=2.5)
    ax_3e.set_ylabel("Glial reactivity score", labelpad=2.5)
    ax_3e.legend(loc="upper left", ncol=2, fontsize=6.3, columnspacing=0.6, handletextpad=0.25)

    return fig, [(ax_3a, ax_3a_t), (ax_3a, ax_3a_r), (ax_3a_t, ax_3a_r)]


def build_fig4(master):
    study = pd.read_csv(T / "v40_Table2_Perturbation_SRI_Orthogonal.csv")
    data = study[study.status == "OK"].copy()
    missing = study[study.status == "NA_MISSING_CONTEMPORANEOUS_SHAM"].copy()
    assert len(data) + len(missing) == len(study) and len(missing) == 28
    at_floor = data[(data.region == "Hippocampus") & (data.time == "21d")]
    assert len(at_floor) == 7 and at_floor.p_perm_twosided.eq(0.05).all()
    scores = compute_donor_projection(study)
    placebo = pd.read_csv(D / "gate_g3_placebo_null_800trials.csv")
    assert len(placebo) == 800
    sri_meta = json.loads((D / "v40_p2_3_loco_sri_bbb_summary.json").read_text(encoding="utf-8"))
    p_null_sri = float(sri_meta["placebo_calibration"]["sri_perp"]["P"])

    fig = make_canvas(602.0)
    _gs_meta = GridSpec(3, 2, figure=fig, width_ratios=[1.0, 1.15], height_ratios=[0.95, 1.35, 1.0])

    # ── Panel a: Framed Raincloud Null Calibration Across 800 Placebo Trials ──
    panel_tag(fig, 8, 588, "A", "Inert-placebo calibration across 800 simulated null trials")
    ax_4a = fig.add_axes(pt_rect(fig, 108, 466, 394, 106))
    style_framed_ax(ax_4a, framed=True, grid="x")
    ax_4a.axvline(0.0, color=INK, ls="--", lw=0.8, zorder=3)
    rc_specs = [
        ("naive_shared_vehicle_sri", "Naive shared-vehicle\nSRI", CORAL, CORAL_FILL, 1.0, ""),
        ("chronospec_split_vehicle_sri_perp", "ChronoSpec split-vehicle\northogonal SRI", TEAL, TEAL_FILL, 0.0, f", P = {p_null_sri:.3f}"),
    ]
    for col_k, y_lbl, c_strk, c_fill, y_pos, p_suf in rc_specs:
        v = placebo[col_k].to_numpy()
        gx = np.linspace(v.min(), v.max(), 320)
        pdf = stats.gaussian_kde(v)(gx)
        pdf_s = pdf / pdf.max() * 0.36
        ax_4a.fill_between(gx, y_pos + 0.06, y_pos + 0.06 + pdf_s, color=c_fill, alpha=0.48, lw=0, zorder=2)
        ax_4a.plot(gx, y_pos + 0.06 + pdf_s, color=c_strk, lw=1.1, zorder=3)
        ax_4a.boxplot([v], positions=[y_pos + 0.01], vert=False, widths=0.09, **box_props(edge=c_strk, lw=0.65))
        jit_y = y_pos - 0.10 - 0.22 * ((placebo.trial.to_numpy() * 0.61803398875) % 1.0)
        ax_4a.scatter(v, jit_y, s=1.7, color=c_strk, alpha=0.42, linewidths=0, zorder=2)
        mean_v, prop_v = float(v.mean()), float((v > 0).mean())
        ax_4a.text(5.18, y_pos + 0.35, f"Mean {mean_v:+.3f} ({prop_v:.1%} > 0{p_suf})",
                   ha="right", va="center", fontsize=6.75, fontweight="bold", color=c_strk)
    ax_4a.set_xlim(-4.8, 5.38)
    ax_4a.set_ylim(-0.44, 1.56)
    ax_4a.set_xticks([-4, -2, 0, 2, 4])
    ax_4a.set_yticks([0.0, 1.0], [rc_specs[1][1], rc_specs[0][1]])
    ax_4a.tick_params(axis="y", labelsize=7.0)
    ax_4a.get_yticklabels()[0].set_color(TEAL)
    ax_4a.get_yticklabels()[0].set_fontweight("bold")
    ax_4a.set_xlabel("State reversal index under inert placebo", labelpad=2.5)

    # ── Panel b: 3-Facet In Vivo Perturbation Forest-Capsule Panorama (Clean Legends & Band) ──
    panel_tag(fig, 8, 434, "B", "Lineage & whole-tissue state reversal across three in vivo TBI interventions")
    lineages_b = ["Whole_tissue", *list(LIN_NAMES)[:7]]
    studies = [
        ("T4", "Levothyroxine (21 d)", [("Hippocampus", "21d"), ("Cortex", "21d")], "#DCEEEB"),
        ("HN", "Humanin (24 h)", [("Hippocampus", "24h"), ("Cortex", "24h")], STRIP_BG),
        ("INH", "Inhibitor (3 d & 5 d)", [("Cortex_SWI", "3d"), ("Cortex_SWI", "5d")], STRIP_BG),
    ]
    bx_origins = [76, 223, 370]
    for j_s, (code, st_title, arms, st_bg) in enumerate(studies):
        ax_b = fig.add_axes(pt_rect(fig, bx_origins[j_s], 236, 132, 166))
        style_framed_ax(ax_b, framed=True, grid="both")
        add_facet_strip(fig, ax_b, st_title, height_pt=12.0, bg=st_bg, fg=TEAL if j_s == 0 else INK, fontsize=7.1)
        ax_b.axvline(0.0, ls="--", color=SLATE, lw=0.75, zorder=1)
        ax_b.fill_betweenx([-0.5, 0.5], -14.5, 55.0, color=PALE_BLUE, alpha=0.55, lw=0, zorder=0)
        if j_s == 0:
            # Truncate shaded band at y = 6.45 so it never overlaps Mono/Mac or the bottom legend corridor
            ax_b.fill_betweenx([-0.5, 6.45], float(at_floor.sri_perp.min()), float(at_floor.sri_perp.max()),
                               color=PALE_TEAL, alpha=0.72, lw=0, zorder=0)
        if j_s < 2:
            ax_b.text(3.0, 7.0, "NA (<20 cells)", va="center", ha="left", fontsize=6.1, color=MUTED)
        for a_i, (reg, tm) in enumerate(arms):
            part = data[(data.intervention == code) & (data.region == reg) & (data.time == tm)].set_index("lineage")
            c_arm = (TEAL if j_s == 0 else BLUE) if a_i == 0 else CORAL
            c_f = (TEAL_FILL if j_s == 0 else BLUE_FILL) if a_i == 0 else CORAL_FILL
            arm_lbl = reg if j_s < 2 else f"Cortex {tm}"
            for k_l, row_l in part.iterrows():
                loc = lineages_b.index(k_l) + (-0.16 if a_i == 0 else 0.16)
                v_sri = float(row_l.sri_perp)
                ax_b.fill_betweenx([loc - 0.10, loc + 0.10], min(0.0, v_sri), max(0.0, v_sri),
                                   color=c_f, alpha=0.35, lw=0, zorder=2)
                ax_b.scatter([v_sri], [loc], s=20 if k_l == "Whole_tissue" else 14,
                             marker="D" if k_l == "Whole_tissue" else "o",
                             facecolors=c_arm if a_i == 0 else "white", edgecolors=c_arm, lw=0.85, zorder=4,
                             label=arm_lbl if k_l == "Whole_tissue" else None)
        ax_b.set_xlim(-14.5, 55.0)
        ax_b.set_ylim(9.20, -0.75)
        ax_b.set_xticks([-10, 0, 20, 40])
        ax_b.set_yticks(np.arange(8), [LIN_NAMES[k] for k in lineages_b] if j_s == 0 else [""] * 8)
        ax_b.tick_params(labelsize=6.7, pad=1.8)
        ax_b.legend(loc="lower right", fontsize=6.1, handletextpad=0.25, labelspacing=0.18, borderaxespad=0.25)
    fig_text(fig, 289, 215, r"Split-vehicle orthogonal state reversal index ($SRI_\perp$)", size=7.8, color=INK, ha="center")

    # ── Panel c: Framed Exact Two-Sided Permutation Floor Heatmap ──
    panel_tag(fig, 8, 192, "C", "Exact permutation P-value floor")
    ns = np.arange(2, 7)
    prob = np.array([[1.0 / math.comb(int(v + d), int(v)) for v in ns] for d in ns])
    footprints = set(zip(data.n_veh, data.n_drug))
    ax_4c = fig.add_axes(pt_rect(fig, 44, 34, 174, 138))
    style_framed_ax(ax_4c, framed=True, grid="none")
    cm_fl = LinearSegmentedColormap.from_list("perm_fl", ["#0E3F52", TEAL, "#A4DBD0", "#F3F7F9"])
    ln_fl = LogNorm(prob.min(), prob.max())
    ax_4c.pcolormesh(np.arange(1.5, 7.0), np.arange(1.5, 7.0), prob, cmap=cm_fl, norm=ln_fl,
                     edgecolors="white", lw=0.65)
    for i_d, dn in enumerate(ns):
        for j_v, vn in enumerate(ns):
            fv = prob[i_d, j_v]
            if (vn, dn) in footprints:
                ax_4c.add_patch(Rectangle((vn - 0.44, dn - 0.43), 0.88, 0.86, edgecolor=INK, facecolor="none", lw=1.1, zorder=4))
            ax_4c.text(vn, dn, f"{fv:.3f}", ha="center", va="center", fontsize=6.8,
                       color="white" if ln_fl(fv) < 0.44 else INK,
                       fontweight="bold" if (vn, dn) in footprints else "normal", zorder=5)
    for j in range(4):
        for i in range(5):
            if (prob[i, j] > 0.05) != (prob[i, j + 1] > 0.05):
                ax_4c.plot([j + 2.5, j + 2.5], [i + 1.5, i + 2.5], lw=1.45, color=CORAL, zorder=6)
            if (prob[j, i] > 0.05) != (prob[j + 1, i] > 0.05):
                ax_4c.plot([i + 1.5, i + 2.5], [j + 2.5, j + 2.5], lw=1.45, color=CORAL, zorder=6)
    ax_4c.set_xticks(ns)
    ax_4c.set_yticks(ns)
    ax_4c.set_xlabel("Vehicle donors ($n_V$)", labelpad=2.5)
    ax_4c.set_ylabel("Treated donors ($n_T$)", labelpad=2.5)
    fig_text(fig, 44, 178, "Outlined cell: realized design", size=5.95, color=INK, weight="bold")
    fig_text(fig, 218, 178, "Coral line: P ≤ 0.05", size=5.95, color=CORAL, weight="bold", ha="right")

    # ── Panel d: Hippocampal Donor-Level Sham-to-Injury Projection (External Top Legend) ──
    panel_tag(fig, 240, 192, "D", "Hippocampal donor states under levothyroxine (21 d)")
    ax_4d = fig.add_axes(pt_rect(fig, 294, 34, 208, 126))
    style_framed_ax(ax_4d, framed=True, grid="both")
    ax_4d.axvline(0.0, ls="--", lw=0.75, color=BLUE, zorder=1)
    ax_4d.axvline(1.0, ls="--", lw=0.75, color=CORAL, zorder=1)
    arm_specs = [("Sham", BLUE, "o", -0.18), ("TBI", CORAL, "^", 0.18), ("Levothyroxine", TEAL, "D", 0.0)]
    for i_l, (lin, vals_3x3) in enumerate(scores.items()):
        t4_v = vals_3x3[2]
        ax_4d.fill_betweenx([i_l - 0.22, i_l + 0.22], float(t4_v.min()), float(t4_v.max()),
                            color=TEAL_FILL, alpha=0.25, lw=0, zorder=2)
        ax_4d.boxplot([t4_v], positions=[i_l], vert=False, widths=0.24, **box_props(edge=TEAL, lw=0.65))
        for j_a, (a_lbl, a_col, a_mk, dy_a) in enumerate(arm_specs):
            pts_a = np.sort(vals_3x3[j_a])
            ys_a = i_l + dy_a + np.array([-0.06, 0.0, 0.06])
            ax_4d.scatter(pts_a, ys_a, s=18, marker=a_mk, color=a_col, edgecolors="white", lw=0.45, zorder=5,
                          label=a_lbl if i_l == 0 else None)
    ax_4d.set_xlim(-0.42, 1.32)
    ax_4d.set_ylim(5.55, -0.55)
    ax_4d.set_xticks([-0.25, 0.0, 0.25, 0.50, 0.75, 1.0, 1.25], ["−0.25", "0", "0.25", "0.5", "0.75", "1", "1.25"])
    ax_4d.set_yticks(np.arange(6), [LIN_NAMES[k] for k in scores])
    ax_4d.tick_params(axis="y", labelsize=6.8)
    ax_4d.set_xlabel("Sham-to-injury state projection (0 = Sham, 1 = TBI)", labelpad=2.5)
    ax_4d.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=6.35,
                 columnspacing=0.8, handletextpad=0.3)

    return fig, []


def build_fig5(master):
    bench = pd.read_csv(T / "v40_Table3_Matched_Translational_Benchmark.csv")
    bench = bench[
        bench.benchmark_subset.eq("Pure_CNS_AcuteBrainInjury_Neuroimmune")
        & bench.feature_set.str.match(r"F[0-6]_")
    ].copy()
    bench["f_idx"] = bench.feature_set.str[1].astype(int)
    pr_npz = dict(np.load(CACHE_DIR / "fig5_pr_roc_and_bootstraps.npz"))

    fig = make_canvas(598.0)
    _gs_meta = GridSpec(3, 2, figure=fig, width_ratios=[1.0, 1.25], height_ratios=[1.05, 1.25, 0.95])

    # ── Panel a: Authentic Empirical Out-of-Fold Precision–Recall Curves ──
    panel_tag(fig, 8, 584, "A", "Cross-validated CNS target precision–recall")
    ax_5a = fig.add_axes(pt_rect(fig, 38, 440, 184, 126))
    style_framed_ax(ax_5a, framed=True, grid="both")
    prev = float(pr_npz["prevalence"][0])
    lr_auprc = bench[bench.classifier == "L2_LogReg"].set_index("f_idx")["auprc"]
    pr_models = [
        ("F5", f"+ ChronoSpec ({lr_auprc.loc[5]:.3f})", TEAL, "-", 1.55),
        ("F6", f"Full combined ({lr_auprc.loc[6]:.3f})", BLUE, "--", 1.1),
        ("F3", f"+ DE, hub & pathway ({lr_auprc.loc[3]:.3f})", AMBER, "-.", 1.0),
        ("F4", f"+ edgeR dynamic τ ({lr_auprc.loc[4]:.3f})", CORAL, ":", 1.05),
        ("F2", f"+ sc seismic ({lr_auprc.loc[2]:.3f})", "#4D7C2B", "-.", 0.92),
        ("F0", f"Static covariates ({lr_auprc.loc[0]:.3f})", SLATE, "-", 0.95),
        ("F1", f"+ Static Yanai τ ({lr_auprc.loc[1]:.3f})", PURPLE, "--", 0.9),
    ]
    for idx_m, (fc, m_lbl, m_col, m_ls, m_lw) in enumerate(pr_models):
        rec_v = pr_npz[f"pr_rec_{fc}"]
        prec_v = pr_npz[f"pr_prec_{fc}"]
        ord_i = np.argsort(rec_v)
        rx, py = rec_v[ord_i], prec_v[ord_i]
        if idx_m == 0:
            ax_5a.fill_between(rx, prev, np.maximum(py, prev), color=TEAL_FILL, alpha=0.14, lw=0, zorder=1)
            ax_5a.scatter([0.25], [float(np.interp(0.25, rx, py))], s=18, marker="D", color=TEAL, edgecolors="white", lw=0.5, zorder=7)
        ax_5a.plot(rx, py, color=m_col, ls=m_ls, lw=m_lw, zorder=6 - idx_m, label=m_lbl)
    ax_5a.axhline(prev, color=SLATE_LIGHT, ls=":", lw=0.75)
    ax_5a.set_xlim(0.0, 1.02)
    ax_5a.set_ylim(0.16, 0.72)
    ax_5a.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_5a.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    ax_5a.set_xlabel("Clinical target recall", labelpad=2.5)
    ax_5a.set_ylabel("Precision (cross-validated)", labelpad=2.5)
    ax_5a.legend(loc="upper right", fontsize=6.05, handlelength=1.35, labelspacing=0.18, borderaxespad=0.25)

    # ── Panel b: 3-Facet Matched Classifier Benchmark (95% CI Ribbon Capsules) ──
    panel_tag(fig, 236, 584, "B", "Matched three-classifier benchmark")
    f_sets = [
        "Static covar.", "+ Static Yanai τ", "+ sc seismic",
        "+ DE/hub/path.", "+ edgeR dyn. τ", "+ ChronoSpec", "Full combined",
    ]
    clf_specs = [
        ("L2_LogReg", "L2 logistic", TEAL, TEAL_FILL, "o", "#DCEEEB"),
        ("LR_LGBM_Blend_50_50", "50/50 blend", BLUE, BLUE_FILL, "s", STRIP_BG),
        ("LightGBM", "LightGBM", PURPLE, PURPLE_FILL, "D", STRIP_BG),
    ]
    bx5 = [292, 365, 438]
    for j_c, (clf_id, clf_lbl, c_st, c_fl, mk_c, s_bg) in enumerate(clf_specs):
        ax_b5 = fig.add_axes(pt_rect(fig, bx5[j_c], 440, 65, 114))
        style_framed_ax(ax_b5, framed=True, grid="x")
        add_facet_strip(fig, ax_b5, clf_lbl, height_pt=11.5, bg=s_bg, fg=c_st if j_c == 0 else INK, fontsize=6.9)
        part = bench[bench.classifier == clf_id].sort_values("f_idx").set_index("f_idx")
        ax_b5.axvline(float(part.loc[0, "auprc"]), color=SLATE_LIGHT, ls="--", lw=0.65, zorder=1)
        ax_b5.fill_betweenx([4.52, 5.48], 0.185, 0.435, color=PALE_TEAL, alpha=0.85, lw=0, zorder=0)
        for i_f, row_f in part.iterrows():
            lo_f, hi_f, val_f = float(row_f.auprc_95ci_low), float(row_f.auprc_95ci_high), float(row_f.auprc)
            ax_b5.fill_betweenx([i_f - 0.18, i_f + 0.18], lo_f, hi_f, color=c_fl, alpha=0.36 if i_f == 5 else 0.24, lw=0, zorder=2)
            ax_b5.scatter([val_f], [i_f], s=22 if i_f == 5 else 14, marker=mk_c, color=c_st,
                          edgecolors="white", lw=0.5, zorder=4)
        ax_b5.set_xlim(0.185, 0.435)
        ax_b5.set_ylim(6.55, -0.55)
        ax_b5.set_xticks([0.2, 0.3, 0.4], ["0.2", "0.3", "0.4"])
        ax_b5.set_yticks(np.arange(7), f_sets if j_c == 0 else [""] * 7)
        ax_b5.tick_params(labelsize=6.5, pad=1.6)
        if j_c == 0:
            ax_b5.get_yticklabels()[5].set_color(TEAL)
            ax_b5.get_yticklabels()[5].set_fontweight("bold")
    fig_text(fig, 397, 422, "Cross-validated AUPRC (95% family-bootstrap CI)", size=7.3, color=INK, ha="center")

    # ── Panel c: EPIC-unmix-Style Paired Family-Bootstrap ΔAUPRC Violins ──
    panel_tag(fig, 8, 400, "C", "Paired family-bootstrap ΔAUPRC (1,000 resamples)")
    ax_5c = fig.add_axes(pt_rect(fig, 40, 218, 182, 162))
    style_framed_ax(ax_5c, framed=True, grid="y")
    ax_5c.axhline(0.0, color=INK, ls="--", lw=0.75, zorder=2)
    logistic = bench[bench.classifier == "L2_LogReg"].sort_values("f_idx").set_index("f_idx")
    diff_specs = [
        ("boot_diff_F5_vs_F0", 5, 0, "+ChronoSpec\nvs Static", TEAL_FILL, TEAL),
        ("boot_diff_F5_vs_F4", 5, 4, "+ChronoSpec\nvs edgeR τ", TEAL_FILL, TEAL),
        ("boot_diff_F5_vs_F3", 5, 3, "+ChronoSpec\nvs DE/hub", TEAL_FILL, TEAL),
        ("boot_diff_F6_vs_F3", 6, 3, "Full model\nvs DE/hub", BLUE_FILL, BLUE),
    ]
    d_arrs = [pr_npz[k] for k, _, _, _, _, _ in diff_specs]
    vp_5c = ax_5c.violinplot(d_arrs, positions=np.arange(4), widths=0.56, showextrema=False)
    style_violin_parts(vp_5c, [s[4] for s in diff_specs], [s[5] for s in diff_specs], alpha=0.55, lw=0.65)
    ax_5c.boxplot(d_arrs, positions=np.arange(4), widths=0.20, **box_props(edge=INK, lw=0.6))
    for i_d, (_, m_i, b_i, _, _, c_st) in enumerate(diff_specs):
        dv = float(logistic.loc[m_i, f"delta_auprc_vs_F{b_i}"])
        pv = float(logistic.loc[m_i, f"paired_bootstrap_p_auprc_vs_F{b_i}"])
        ax_5c.scatter([i_d], [dv], marker="^", s=24, color="#FFF3B0", edgecolors=INK, lw=0.65, zorder=6)
        ax_5c.text(i_d, 0.141, f"{dv:+.3f}\nP={pv:.3f}", ha="center", va="top", fontsize=6.45,
                   fontweight="bold", color=c_st)
    ax_5c.set_xlim(-0.55, 3.55)
    ax_5c.set_ylim(-0.025, 0.148)
    ax_5c.set_xticks(np.arange(4), [s[3] for s in diff_specs])
    ax_5c.set_yticks([-0.02, 0.0, 0.04, 0.08, 0.12])
    ax_5c.tick_params(axis="x", labelsize=6.55)
    ax_5c.set_ylabel("Paired ΔAUPRC (L2 logistic)", labelpad=2.5)

    # ── Panel d: Zero-Overlap Chrono-BBB 2D Compound Triage Plane (6 Key Exemplars + Pixel Gate) ──
    ledger = pd.read_csv(T / "v40_TableS4_ChronoBBB_Sensitivity_Ledger.csv")
    ledger["short"] = ledger.compound.str.split(" (", regex=False).str[0]
    verify = cs.tl.chronobbb_sensitivity(ledger.tau_post_min, ledger.tau_post_max, ledger.cns_mpo_score_6)
    np.testing.assert_array_equal(verify["sensitive"], ledger.partition_sensitive_flag)
    panel_tag(fig, 236, 400, "D", "Chrono-BBB compound triage plane (14 compounds)")
    ax_5d = fig.add_axes(pt_rect(fig, 268, 218, 234, 150))
    style_framed_ax(ax_5d, framed=True, grid="both")
    ax_5d.fill_between([0.0, 3.0], 0.60, 1.20, color=PALE_BLUE, alpha=0.60, lw=0, zorder=0)
    ax_5d.fill_between([3.3, 6.0], 0.60, 1.20, color=PALE_TEAL, alpha=0.70, lw=0, zorder=0)
    for vx in (3.0, 3.3):
        ax_5d.axvline(vx, color=SLATE, ls="--", lw=0.68, zorder=1)
    for hy in (0.35, 0.60):
        ax_5d.axhline(hy, color=SLATE, ls="--", lw=0.68, zorder=1)

    # Plot all 14 compounds & min-max whiskers; selectively annotate 6 key exemplars in 100% empty pockets
    exemplar_slots = {
        # name: (text_x, text_y, ha, anchor_x, anchor_y, leader_end_x, leader_end_y)
        "Minocycline":   (1.56, 0.88, "right",  1.804, 0.990, 1.60, 0.90),
        "Sovateltide":   (2.22, 0.665, "center", 2.220, 0.758, 2.22, 0.705),
        "2-PMPA":        (2.48, 1.085, "center", 2.640, 0.979, 2.54, 1.045),
        "Levothyroxine": (3.72, 0.465, "left",   3.508, 0.520, 3.69, 0.472),
        "2-MPPA":        (4.28, 1.085, "center", 4.820, 0.979, 4.52, 1.050),
        "Valproic acid": (5.20, 0.115, "right",  5.458, 0.293, 5.24, 0.125),
    }
    data_segs_5d = [
        ((3.0, -0.06), (3.0, 1.20), "vx_3.0"),
        ((3.3, -0.06), (3.3, 1.20), "vx_3.3"),
        ((0.0, 0.35), (6.0, 0.35), "hy_0.35"),
        ((0.0, 0.60), (6.0, 0.60), "hy_0.60"),
    ]
    data_pts_5d = []
    seen_leg = set()
    for r_b in ledger.itertuples():
        xb, yb = float(r_b.cns_mpo_score_6), float(r_b.tau_post_median)
        y_lo, y_hi = float(r_b.tau_post_min), float(r_b.tau_post_max)
        is_sens = bool(r_b.partition_sensitive_flag)
        c_b = CORAL if is_sens else TEAL
        c_bf = CORAL_FILL if is_sens else TEAL_FILL
        leg_k = "Range-sensitive (n = 7)" if is_sens else "Partition-stable (n = 7)"
        lbl_arg = leg_k if leg_k not in seen_leg else None
        seen_leg.add(leg_k)
        ax_5d.fill_between([xb - 0.055, xb + 0.055], y_lo, y_hi, color=c_bf, alpha=0.25, lw=0, zorder=2)
        ax_5d.errorbar([xb], [yb], yerr=[[yb - y_lo], [y_hi - yb]],
                       fmt="none", ecolor=c_b, elinewidth=0.85, capsize=1.8, capthick=0.75, zorder=3)
        ax_5d.scatter([xb], [yb], s=23, marker="o", facecolor="white" if is_sens else TEAL,
                      edgecolor=c_b if is_sens else "white", lw=0.95, zorder=5, label=lbl_arg)
        data_segs_5d.append(((xb, y_lo), (xb, y_hi), f"whisker_{r_b.short}"))
        data_pts_5d.append(((xb, yb), f"pt_{r_b.short}"))

    txt_5d, ldr_5d = [], []
    for r_b in ledger.itertuples():
        if r_b.short not in exemplar_slots:
            continue
        is_sens = bool(r_b.partition_sensitive_flag)
        c_b = CORAL if is_sens else TEAL
        tx_f, ty_f, ha_f, ax0, ay0, lx1, ly1 = exemplar_slots[r_b.short]
        ax_5d.plot([ax0, lx1], [ay0, ly1], color=c_b, lw=0.6, zorder=4)
        t_obj = ax_5d.text(tx_f, ty_f, r_b.short, fontsize=6.25, color=c_b, ha=ha_f, va="center",
                           fontweight="bold" if r_b.short in ("2-PMPA", "2-MPPA") else "normal", zorder=6)
        txt_5d.append(t_obj)
        ldr_5d.append(((ax0, ay0), (lx1, ly1), f"whisker_{r_b.short}"))

    t_q2 = ax_5d.text(0.12, 1.105, "Q2: Prodrug / BBB", fontsize=6.15, fontweight="bold", color=BLUE, va="center")
    t_q1 = ax_5d.text(5.88, 1.105, "Q1: Direct CNS", fontsize=6.15, fontweight="bold", color=TEAL, ha="right", va="center")
    txt_5d.extend([t_q2, t_q1])

    ax_5d.set_xlim(0.0, 6.0)
    ax_5d.set_ylim(-0.06, 1.19)
    ax_5d.set_xticks([0, 1, 2, 3, 4, 5, 6])
    ax_5d.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_5d.set_xlabel("CNS multiparameter optimization (MPO) score", labelpad=2.5)
    ax_5d.set_ylabel("Post-injury median specificity τ", labelpad=2.5)
    ax_5d.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=6.15,
                 columnspacing=0.8, handletextpad=0.25)

    # Strict mathematical verification: ZERO text/leader collision with ANY of the 14 whiskers, 14 points, or 4 threshold lines!
    assert_zero_element_overlap(
        fig, ax_5d, txt_5d,
        data_segments=data_segs_5d, leader_segments=ldr_5d,
        data_points=data_pts_5d, point_radius_px=5.5, pad_px=1.8,
    )

    # ── Panel e: Cross-Species FOLH1 Oligodendroglial Trajectory (External Legend, De-cluttered) ──
    panel_tag(fig, 8, 186, "E", r"$\it{FOLH1}$ oligodendroglial specificity across cohorts")
    targets = pd.read_csv(T / "v40_Table1_Target_ChronoBBB_Exemplars.csv")
    targets = targets[(targets.target_gene == "FOLH1") & (targets.compound == "2-PMPA")]
    fol_groups = [
        ("GSE180862", "Hippocampus", "24h_TBI", "Mouse 24 h"),
        ("GSE247339", "Hippocampus", "21d_TBI", "Mouse 21 d"),
        (HUMAN, "Cortex", SUB, "Human 84–192 h"),
    ]
    ax_5e = fig.add_axes(pt_rect(fig, 84, 34, 152, 122))
    style_framed_ax(ax_5e, framed=True, grid="x")
    for i_g, (coh, reg, post, lbl_g) in enumerate(fol_groups):
        r_f = targets[(targets.cohort == coh) & (targets.region == reg) & (targets.contrast_t1 == post)].iloc[0]
        t0_f, t1_f = float(r_f.tau_t0), float(r_f.tau_t1)
        ax_5e.fill_betweenx([i_g - 0.18, i_g + 0.18], min(t0_f, t1_f), max(t0_f, t1_f),
                            color=TEAL_FILL, alpha=0.35, lw=0, zorder=2)
        ax_5e.scatter([t0_f], [i_g - 0.10], s=20, marker="o", facecolors="white", edgecolors=BLUE, lw=0.95, zorder=4,
                      label="Control / sham" if i_g == 0 else None)
        ax_5e.scatter([t1_f], [i_g + 0.10], s=24, marker="D", color=TEAL, edgecolors="white", lw=0.55, zorder=5,
                      label="Post-injury" if i_g == 0 else None)
    ax_5e.text(0.968, 2.0, "0.986", ha="right", va="center", fontsize=6.6, color=TEAL, fontweight="bold")
    ax_5e.set_xlim(0.65, 1.02)
    ax_5e.set_ylim(2.55, -0.55)
    ax_5e.set_xticks([0.7, 0.8, 0.9, 1.0])
    ax_5e.set_yticks(np.arange(3), [g[3] for g in fol_groups])
    ax_5e.tick_params(axis="y", labelsize=6.8)
    ax_5e.set_xlabel("Oligodendroglial specificity τ", labelpad=2.5)
    ax_5e.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=6.2,
                 columnspacing=0.6, handletextpad=0.25)

    # ── Panel f: EPIC-unmix-Style Violin + Box + Trial Dots for 18 Evaluable ABI Trials ──
    trials = pd.read_csv(T / "v40_ClinicalTrials_Target_Audit.csv")
    assert len(trials) == 18 and trials.NCT_ID.is_unique
    v_col = "v40_Murine_MinTau_0_21d_NBEB"
    rows_tr = [trials.loc[trials.Scientific_Translational_Failure == k, v_col].to_numpy() for k in (1, 0)]
    mwu_p = float(stats.mannwhitneyu(*rows_tr, alternative="two-sided").pvalue)
    panel_tag(fig, 258, 186, "F", "Descriptive audit of 18 completed ABI drug trials")
    ax_5f = fig.add_axes(pt_rect(fig, 314, 34, 188, 122))
    style_framed_ax(ax_5f, framed=True, grid="x")
    vp_5f = ax_5f.violinplot(rows_tr, positions=[1, 0], vert=False, widths=0.58, showextrema=False)
    style_violin_parts(vp_5f, [CORAL_FILL, BLUE_FILL], [CORAL, BLUE], alpha=0.45, lw=0.65)
    ax_5f.boxplot(rows_tr, positions=[1, 0], vert=False, widths=0.22, **box_props(edge=INK, lw=0.65))
    for idx_t, (vals_t, c_t, y_t) in enumerate([(rows_tr[0], CORAL, 1.0), (rows_tr[1], BLUE, 0.0)]):
        jit_t = np.linspace(-0.15, 0.15, len(vals_t))
        ax_5f.scatter(np.sort(vals_t), y_t + jit_t, s=20, color=c_t, edgecolors="white", lw=0.45, zorder=5)
        ax_5f.text(1.04, y_t, f"Med. {np.median(vals_t):.3f}", ha="right", va="center",
                   fontsize=6.6, fontweight="bold", color=c_t)
    ax_5f.text(1.04, 1.44, f"MWU P = {mwu_p:.3f}", ha="right", va="center", fontsize=6.4, color=MUTED)
    ax_5f.set_xlim(0.20, 1.07)
    ax_5f.set_ylim(-0.58, 1.62)
    ax_5f.set_xticks([0.25, 0.50, 0.75, 1.00])
    ax_5f.set_yticks([0, 1], [f"Unflagged\n(n = {len(rows_tr[1])})", f"Failure\n(n = {len(rows_tr[0])})"])
    ax_5f.tick_params(axis="y", labelsize=6.85)
    ax_5f.set_xlabel("Murine minimum post-injury τ (0–21 d)", labelpad=2.5)

    return fig, []


def verify_saved_pair(png: Path, pdf: Path):
    with Image.open(png) as im, fitz.open(pdf) as doc:
        assert abs(im.width - W_PT * 600 / 72) < 2 and all(abs(d - 600) < 0.05 for d in im.info["dpi"])
        assert len(doc) == 1 and abs(doc[0].rect.width - W_PT) < 0.05
        assert doc[0].get_fonts() and not doc[0].get_images(), f"PDF {pdf.name} must be pure vector!"
        im.verify()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--only", default="3,4,5")
    args = parser.parse_args()
    want = {int(x) for x in args.only.split(",") if x.strip()}
    OUT.mkdir(exist_ok=True, parents=True)
    master = preflight()
    canary_gate(lambda: pd.read_csv(T / "v40_Gene_Longitudinal_Remodeling_Catalog.csv", nrows=1), "Fig3-5 CSV")

    for fig_num, builder in [(3, build_fig3), (4, build_fig4), (5, build_fig5)]:
        if fig_num not in want:
            continue
        stem = STEMS[fig_num]
        fig, coupled = builder(master)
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
