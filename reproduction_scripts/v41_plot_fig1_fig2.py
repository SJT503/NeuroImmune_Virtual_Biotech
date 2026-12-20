from gate import canary_gate
"""Route A P3A-1. Use --refresh for raw cortex. K is inferred from real labels."""
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import inspect
import re
import time
from importlib.util import find_spec
from pathlib import Path
from itertools import combinations
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.text import Text

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "tables/SimBenchmark_v40_Planted_DeltaTau"
SUMMARY = ROOT / "data/stage0_tensors/sim_v40_planted_deltatau_summary.json"
OUT = ROOT / "figures_v41"
CACHE = ROOT / "scratch/v40_fig2a_real_k26_cache.csv"
INGEST = ROOT / "scripts/v32_01a_ingest_and_analyze_part1_cohorts.py"
FIG1 = "Fig1_ChronoSpec_Statistical_Benchmark"
FIG2 = "Fig2_MultiCohort_Invariance_and_Organ_Generalization"
FOCUS = "Core_D4_phi20"
W, H = 180 * 72 / 25.4, 502  # layout coordinates in typographic points
INK, MUTED, GRID = "#192E41", "#435B6C", "#DAE2E8"
TEAL, BLUE, ORANGE = "#00796E", "#335882", "#B94C19"
COLORS = dict(M7b=TEAL, M7a="#38445D", M2a=ORANGE, M2b="#975019",
              M1="#506683", M4c="#8C658C", M3="#866025", M5="#487B9D", M6="#747C85")
MARK = dict(M7b="o", M2a="s", M1="^", M4c="x", M3="D", M5="v", M6="P")
STYLE = dict(M7b="-", M2a="-", M1="--", M4c=":", M3="-.", M5="--", M6="-")
NAMES = dict(M7b="ChronoSpec (vector)", M7a="ChronoSpec (scalar)",
             M7c="ChronoSpec (practical)", M2c="edgeR τ (VST)",
             M3b="ashr (posterior)", M2a="edgeR τ (QL-delta)",
             M2b="edgeR τ (jackknife)", M4b="QLF blocked",
             M4c="voom blocked", M4d="DESeq2 LRT")
mpl.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "pdf.fonttype": 42,
    "axes.spines.right": False, "axes.spines.top": False,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": .6,
    "xtick.major.size": 2, "ytick.major.size": 2,
    "xtick.major.width": .55, "ytick.major.width": .55,
    "xtick.major.pad": 2, "ytick.major.pad": 2,
    "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
    "lines.solid_capstyle": "round", "axes.axisbelow": True,
})


def file_sha(p):
    with p.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def cortex_signature():
    source = sorted((ROOT / "data/raw_geo_mtx/GSE180862").glob("GSE180862_DropSeq.*.gz"))
    assert len(source) == 16
    package = Path(find_spec("chronospec").origin).parent
    h = hashlib.sha256(inspect.getsource(fit_cortex).encode())
    for path in [INGEST, *source, *sorted(package.rglob("*.py"))]:
        h.update(path.name.encode())
        h.update(file_sha(path).encode())
    return h.hexdigest()


def fit_cortex():
    import chronospec as cs
    from v32_01a_ingest_and_analyze_part1_cohorts import load_gse180862_deduplicated
    assert cs.__version__ == "0.4.0"
    adata = load_gse180862_deduplicated()
    obs = adata.obs
    sham = adata[obs.region.eq("Cortex") & obs.condition.eq("Sham") & obs.time.eq("0h")].copy()
    del adata
    columns = ["donor", "time", "condition", "region", "lineage"]
    fine_columns = columns + ["subcluster"]
    assert sham.obs_names.is_unique and sham.var_names.is_unique
    assert not sham.obs[fine_columns].isin(["", "nan"]).any().any()
    assert not sham.obs[fine_columns].isna().any().any()
    assert sham.obs.groupby("subcluster").lineage.nunique().eq(1).all()
    pb_coarse = cs.pp.pseudobulk(sham, groupby=columns, min_cells=1)
    purity = cs.constitution.verify_lineage_purity(pb_coarse.layers["counts"],
               pb_coarse.obs.lineage, pb_coarse.var_names, min_ratio=3.0)
    print(purity.to_string(index=False))
    assert len(purity) == 4 and purity.passed_3x_gate.all()
    pb_fine = cs.pp.pseudobulk(sham, groupby=fine_columns, min_cells=1)
    for pb in (pb_coarse, pb_fine):
        pb.obs["nat_phase"] = pb.obs.time + "_" + pb.obs.condition
        assert pb.obs.nat_phase.eq("0h_Sham").all()
        assert pb.obs.n_cells.sum() == sham.n_obs
        assert pb.obs.library_size.gt(0).all()
        np.testing.assert_array_equal(pb.var_names, sham.var_names)
    for i, row in enumerate(pb_coarse.obs.itertuples()):
        idx = (pb_fine.obs.donor.eq(row.donor) & pb_fine.obs.lineage.eq(row.lineage)).to_numpy()
        np.testing.assert_array_equal(pb_fine.X[idx].sum(0), pb_coarse.X[i])
        assert pb_fine.obs.n_cells[idx].sum() == row.n_cells
    assert pb_coarse.obs.groupby("lineage").n_cells.sum().min() >= 20
    opts = dict(lineage_col="lineage", stratum_cols=["region", "nat_phase"],
                min_macro_cells=20, min_total_umi=15, inplace=False)
    rc = cs.tl.specificity(pb_coarse, **opts)
    rf = cs.tl.specificity(pb_fine, **opts)

    def macro(result):
        t = result["tau_macro"]
        assert t.columns.tolist() == ["Cortex|0h_Sham"]
        np.testing.assert_array_equal(t.index, sham.var_names)
        return t.iloc[:, 0].to_numpy()

    cs_coarse, cs_fine = macro(rc), macro(rf)
    total = pb_coarse.layers["counts"].sum(0)
    np.testing.assert_array_equal(total, np.asarray(sham.X.sum(axis=0)).ravel())
    ok = np.isfinite(cs_coarse)
    np.testing.assert_array_equal(ok, np.isfinite(cs_fine))
    np.testing.assert_array_equal(ok, total >= 15)

    def flat(pb, field):
        groups = pb.obs.groupby(field, sort=True, observed=True).indices
        x = np.stack([pb.layers["counts"][ii].sum(0) for ii in groups.values()])
        np.testing.assert_array_equal(x.sum(0), total)
        rates = (x / x.sum(1, keepdims=True)).T[ok]
        tau = cs.tl.yanai_tau_functional(rates)
        np.testing.assert_allclose(tau, (1-rates/rates.max(1, keepdims=True)).sum(1)/(len(x)-1),
                                   atol=2e-14, rtol=0)
        print(field, len(x), list(groups))
        return tau, len(x)

    flat_coarse, k0 = flat(pb_coarse, "lineage")
    flat_fine, k1 = flat(pb_fine, "subcluster")
    assert k0 == 7 and k1 == sham.obs.subcluster.nunique()
    return pd.DataFrame(dict(gene=sham.var_names[ok], umi=total[ok], library=total.sum(),
        cpm=1e6*total[ok]/total.sum(), cs_coarse=cs_coarse[ok], cs_fine=cs_fine[ok],
        cs_delta=(cs_fine - cs_coarse)[ok], flat_coarse=flat_coarse, flat_fine=flat_fine,
        flat_delta=flat_fine - flat_coarse, k_coarse=k0, k_fine=k1,
        cells=sham.n_obs, donors=sham.obs.donor.nunique()))


def cortex(refresh=False):
    start = time.perf_counter()
    signature = cortex_signature()
    record = OUT / "cortex_provenance.json"
    metadata = json.loads(record.read_text()) if record.exists() else {}
    cached = (not refresh and metadata.get("inputs") == signature and CACHE.exists()
              and metadata.get("sha256") == file_sha(CACHE))
    df = pd.read_csv(CACHE, float_precision="round_trip", keep_default_na=False) if cached else fit_cortex()
    assert df.gene.is_unique and np.isfinite(df.drop(columns="gene")).all().all()
    np.testing.assert_array_equal(df.cs_delta, df.cs_fine - df.cs_coarse)
    np.testing.assert_array_equal(df.flat_delta, df.flat_fine - df.flat_coarse)
    np.testing.assert_allclose(df.cpm, 1e6*df.umi/df.library, rtol=1e-14)
    assert df.cs_delta.abs().max() <= 1e-12 and df.flat_delta.abs().max() > 0
    if not cached:
        df.to_csv(CACHE, index=False)
        record.write_text(json.dumps(dict(inputs=signature, sha256=file_sha(CACHE),
            k_coarse=int(df.k_coarse.iat[0]), k_fine=int(df.k_fine.iat[0]),
            genes=len(df), cells=int(df.cells.iat[0]), donors=int(df.donors.iat[0]),
            max_cs=float(df.cs_delta.abs().max()), max_flat=float(df.flat_delta.abs().max()),
            positive=int(df.flat_delta.gt(0).sum()), negative=int(df.flat_delta.lt(0).sum())),
            indent=2)+"\n", encoding="utf-8")
    print(f"Fig2a {'cache' if cached else 'raw'} {time.perf_counter()-start:.3f}s "
          f"{df.cells.iat[0]} cells, {df.donors.iat[0]} donors, {len(df)} genes, "
          f"K={df.k_coarse.iat[0]} to {df.k_fine.iat[0]}, "
          f"max |CS|={df.cs_delta.abs().max():.17g}, max |Flat|={df.flat_delta.abs().max():.17g}")
    return df


def load_data():
    raw = pd.read_csv(str(TABLE) + "_ByScenario.csv")
    strata = pd.read_csv(str(TABLE) + "_Stratified.csv")
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    for df in (raw, strata):
        df["m"] = df.method.str.split("_").str[0]
    assert raw.groupby("m").method.nunique().eq(1).all()
    assert not raw.duplicated(["scenario", "m"]).any()
    assert not strata.duplicated(["scenario","m","regime","abs_dtau_bin","lineage_tier"]).any()
    assert strata.groupby(["scenario","m"]).size().eq(20).all()
    core = raw[raw.scenario.str.startswith("Core_")]
    assert len(core[["D","phi_t0"]].drop_duplicates()) == 9
    means = core.groupby("method").mean(numeric_only=True)
    for family, table in [("core_9scenario_grand_mean", means),
                           ("core_D4_phi20", raw[raw.scenario.eq(FOCUS)].set_index("method")),
                           ("stress_S1_H0d_shock", raw[raw.scenario.str.startswith("S1_")].set_index("method")),
                           ("stress_S2_H0e_trace", raw[raw.scenario.str.startswith("S2_")].set_index("method"))]:
        ref = pd.DataFrame(summary[family]).set_index("method")
        cols = ref.columns.difference(["scenario"])
        assert set(table.index) == set(ref.index)
        np.testing.assert_allclose(table.loc[ref.index,cols].astype(float), ref[cols].astype(float),
                                   rtol=0, atol=1e-12, equal_nan=True)
    alt = strata[strata.abs_dtau_bin.gt(0)]
    by = raw.set_index(["scenario","m"])
    for subset, field in [(alt, "tpr_q005_scalar"),
                          (strata[strata.abs_dtau_bin.eq(0)], "tpr_q005_h1d_swap")]:
        # Equal sizes within H1a-c bins and between H1d tiers (benchmark lines 141-203).
        x = subset.groupby(["scenario","m"]).tpr_q005.mean()
        np.testing.assert_allclose(x.loc[by.index], by[field], atol=1e-12)
    focus = by.loc[FOCUS]
    shock, trace = [raw[raw.scenario.str.startswith(k)].set_index("m") for k in ("S1_", "S2_")]
    means["m"] = means.index.str.split("_").str[0]
    core_means = means.set_index("m")
    sub = strata[strata.scenario.eq(FOCUS)].copy()
    all_core = strata[strata.scenario.str.startswith("Core_")].copy()
    all_core["class"] = all_core.regime.str.split("_").str[0]
    detection = all_core.groupby(["m","class"]).tpr_q005.mean().unstack()
    np.testing.assert_allclose(core_means.tpr_q005_vector,
        (.3*detection.H1a + .3*detection.H1b + .3*detection.H1c + .1*detection.H1d).loc[core_means.index], atol=1e-12)
    assert trace.at["M7c","call_rate_q005_h0e_trace"] <= trace.at["M7b","call_rate_q005_h0e_trace"]
    power = sub[sub.abs_dtau_bin.gt(0)].groupby(["m","abs_dtau_bin"]).tpr_q005.mean().unstack()
    line = core[core.phi_t0.eq(focus.phi_t0.iloc[0])].pivot(index="D",columns="m",values="dtau_rmse")
    print("CSV/JSON and stratified power checks passed:", len(raw), len(strata))
    split = dict(summary["stress_S3_subcluster_split"])
    return focus, core_means, shock, trace, line, power, detection, split


def label(fig, x, y, value, size=8, color=INK, weight="normal", ha="left", **kw):
    H = fig.get_figheight()*72
    return fig.text(x/W, y/H, value, fontsize=size, ha=ha, va="center",
                    color=color, weight=weight, **kw)


def panel_tag(fig, x, y, letter, title):
    label(fig, x, y+.6, letter, 13, INK, "bold")
    label(fig, x+14, y, title, 9.5, INK, "bold")


def key(fig, x, y, color, marker, width=10, ls="-", filled=True):
    H = fig.get_figheight()*72
    t = fig.transFigure
    if width:
        fig.add_artist(mpl.lines.Line2D([(x-width/2)/W, (x+width/2)/W], [y/H]*2,
                                        color=color, ls=ls, lw=1.05, transform=t))
    fig.add_artist(mpl.lines.Line2D([x/W], [y/H], ls="none", color=color,
                                    marker=marker, ms=3.5, mew=.85,
                                    mfc=color if filled else "white", transform=t))


def build_fig1(data):
    focus, f, shock, trace, line, power, detection, split = data
    fig = plt.figure(figsize=(W/72,H/72), dpi=600)
    def estimate(fig, cell, focus, f, line):
        panel_tag(fig, 6, 489, "a", "Specificity change")
        label(fig, 248, 489, f"Curves at φ = {focus.phi_t0.iloc[0]:.2f}", 9, MUTED, ha="right")
        axis = fig.add_subplot(cell)
        axis.set_ylabel("Δτ RMSE", labelpad=3)
        axis.set_xlabel("Donors per arm", labelpad=2)
        axis.set_xticks(line.index)
        axis.set_xlim(line.index.min()-.38, line.index.max()+.38)
        axis.set_ylim(.04, .31)
        axis.set_yticks([.05,.10,.15,.20,.25,.30])
        axis.grid(axis="y", lw=.45, color=GRID)
        order = ["M7b","M2a","M1","M4c","M3","M5","M6"]
        names = ["ChronoSpec","edgeR τ","Plug-in τ","limma-voom τ",
                 "edgeR + ashr τ","seismic","Prior prototype"]
        label(fig, 133, 469, "Core means", weight="bold")
        for x, title in [(209,"CCC"), (236,"Rare")]:
            label(fig, x, 469, title, weight="bold", ha="center")
        for i, (m, name) in enumerate(zip(order, names)):
            c, mk, ls = COLORS[m], MARK[m], STYLE[m]
            # Nest the near-coincident estimates without moving or jittering data.
            axis.plot(line.index, line[m], color=c, ls=ls, lw=1.55 if not i else .9,
                      zorder=12-i)
            axis.scatter(line.index, line[m], marker=mk,
                         s=[4,4.7,2.2,7.6,3.3,3.5,3.5][i]**2,
                         **({"color":c} if m=="M4c" else {"edgecolors":c,
                             "facecolors":"none" if m=="M2a" else ("white" if m=="M3" else c)}),
                         linewidths=.65 if m in ("M1","M4c") else .85, zorder=23-i)
            y = 455 - i*12.2
            key(fig, 126, y, c, mk, 9, ls, m not in ("M2a","M3"))
            label(fig, 133, y, name, color=c if i<2 else INK)
            for x, field in [(209,"dtau_ccc"),(236,"dtau_rmse_rare_h1")]:
                label(fig, x, y, f"{f.at[m,field]:.3f}", color=c if i<2 else INK, ha="center")
        label(fig, 124, 367, "Rare = rare-lineage Δτ RMSE", color=MUTED)
        label(fig, 6, 348, "95% CI coverage", 7.5, weight="bold")
        label(fig, 73, 348, f"Homogeneous null τ₀  {100*f.at['M7a','tau0_ci95_cov_h0a']:.1f}%", 7.5, color=TEAL)
        label(fig, 179, 348, f"Dynamic Δτ  {100*f.at['M7a','ci95_cov_h1']:.1f}%", 7.5, color=TEAL)


    def calibration(fig, cell, f, shock):
        panel_tag(fig, 259, 489, "b", "False positive rates")
        label(fig, 503, 489, "P < 0.05", 9, MUTED, ha="right")
        ax = fig.add_subplot(cell)
        ids = ["M7a","M7b","M2a","M2b","M2c","M3b","M4b","M4c"]
        vals = pd.concat([f.fpr_p005_h0a, f.fpr_p005_h0b_rare, f.fpr_p005_h0c_4x,
                          f.fpr_p005_all_h0, shock.fpr_p005_all_h0], axis=1).loc[ids].to_numpy()
        assert np.isfinite(vals).all()
        # Continuous diverging scale centered at nominal alpha, with compressed tails.
        palette = LinearSegmentedColormap.from_list("null", ["#32648C","#B5D4E7","#FAFBF6",
                                                              "#F5BD92","#BF512D","#863123"], N=512)
        norm = Normalize(-1, 1.5)
        score = np.arcsinh((vals-.05)/.018)
        score = np.where(score < 0, score/np.arcsinh(.05/.018), score*1.5/np.arcsinh(.95/.018))
        ax.pcolormesh(score, cmap=palette, norm=norm, edgecolors="white", lw=.65)
        ax.set_ylim(len(ids),0)
        ax.set_xticks(np.arange(5)+.5, ["Flat\nnull","Rare\nnull","4×\ndepth","Core\nnull","Acute\nshock"])
        rows = {**NAMES, "M4b":"edgeR-QLF (blocked)", "M4c":"limma-voom (blocked)"}
        ax.set_yticks(np.arange(len(ids))+.5, [rows[m] for m in ids])
        ax.tick_params(length=0, pad=3, labelsize=7.3)
        ax.xaxis.tick_top()
        ax.spines[:].set_visible(False)
        for tick in ax.get_yticklabels()[:2]:
            tick.set_color(TEAL)
            tick.set_weight("bold")
        for (i,j), value in np.ndenumerate(vals):
            rgb = palette(norm(score[i,j]))[:3]
            luminance = np.dot(np.array(rgb)**2.2, [.2126,.7152,.0722])
            ax.text(j+.5, i+.5, f"{value:.4f}", ha="center", va="center",
                    color="white" if luminance < .235 else INK)
        ax.axvline(4, color="white", lw=2)
        ax.axvline(3, color="white", lw=1.5)
        label(fig, 260, 348, "Core FDP", weight="bold")
        for x, m, kind in [(306, "M7a","scalar"),(406,"M7b","vector")]:
            label(fig, x, 348, f"ChronoSpec {kind}  {100*f.at[m,'realized_fdp_'+kind]:.2f}%", color=TEAL)


    def power_facets(fig, cell, power, f):
        panel_tag(fig, 6, 323, "c", "Power at q < 0.05")
        key(fig, 110, 323, INK, "s", 11, "--", False)
        label(fig, 119, 323, "Comparator", 7.6, INK)
        key(fig, 170, 323, TEAL, "o", 11)
        label(fig, 178, 323, "ChronoSpec (vector)", 7.3, TEAL, "bold")
        grid = cell.subgridspec(2,4,wspace=.23,hspace=.86)
        cols = power.columns.to_numpy(float)
        ids = ["M7a","M4b","M4d","M4c","M2a","M2b","M2c","M3b"]
        for i, m in enumerate(ids):
            a = fig.add_subplot(grid[i//4,i%4])
            a.set_title(NAMES[m].replace(" (", "\n("), fontsize=7.1, pad=2, color=INK)
            a.set_xlim(cols.min()-.03, cols.max()+.032)
            a.set_ylim(-6,105)
            a.set_yticks([0,50,100])
            a.set_xticks(cols, [f"{v:.2f}".lstrip("0") for v in cols])
            a.tick_params(axis="both", labelsize=7, length=1.7, pad=1.5)
            a.tick_params(axis="x", bottom=i>=4, labelbottom=i>=4)
            a.tick_params(axis="y", left=i%4==0, labelleft=i%4==0)
            a.grid(axis="y", color=GRID, linewidth=.5)
            a.plot(cols, power.loc["M7b"]*100, color=TEAL, lw=1.25)
            a.scatter(cols, power.loc["M7b"]*100, color=TEAL, s=10, linewidths=0, zorder=2.1)
            a.plot(cols, power.loc[m]*100, color=INK, marker="s", mfc="white", mew=.75,
                   ms=2.7, lw=.95, ls="--")
        label(fig, 9, 250, "TPR (%)", 9, ha="center", rotation=90)
        label(fig, 140, 182, f"True |Δτ|   (D = {int(f.D.iloc[0])}, φ = {f.phi_t0.iloc[0]:.2f})", 9, ha="center")


    def stress(fig, cell, shock, trace):
        panel_tag(fig, 259, 323, "d", "Shock bias and trace drift")
        label(fig, 503, 323, "q < 0.05", 8.5, MUTED, ha="right")
        ids = ["M7a","M7b","M7c","M2a","M2b","M2c","M3b","M4b","M4c"]
        names = {**NAMES, "M4b":"edgeR-QLF (blocked)", "M4c":"limma-voom (blocked)"}
        ax = fig.add_subplot(cell)
        vals = trace.loc[ids, "call_rate_q005_h0e_trace"].to_numpy() * 100
        assert np.isfinite(vals).all()
        ax.set_xlim(-4,104)
        ax.set_ylim(len(ids)-.5,-.5)
        ax.set_xticks([0,50,100])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=.5)
        ax.fill_between([0,100], 1.5, 2.5, color="#E4F3F0")
        for x, title in [(260,"Method"),(367,"Shock bias"),(435,"Trace drift calls (%)"),(490,"Rate")]:
            label(fig, x, 305, title, 7.5, weight="bold", ha="left" if x==260 else "center")
        for i, (m, v) in enumerate(zip(ids, vals)):
            y = ax.get_position().y1*H - (i+.5)*ax.get_position().height*H/len(ids)
            color = TEAL if m.startswith("M7") else INK
            label(fig, 260, y, names[m], 7.6, color=color, weight="bold" if m=="M7c" else "normal")
            bias = shock.at[m,"dtau_bias_h0"]
            label(fig, 367, y, f"{bias:+.4f}" if np.isfinite(bias) else "n/a", ha="center", color=color)
            label(fig, 490, y, f"{v:.2f}", color=color, ha="center")
            ax.hlines(i, 0, v, color="#A5B8C4", lw=1.4)
            ax.scatter(v, i, marker="D" if m=="M7c" else "o", s=17, color=color, zorder=3)
        label(fig, 260, 192, "Shock bias = mean Δτ under the acute shock null", color=MUTED)
        label(fig, 260, 180, "Practical rule    Vector q < 0.05 and (|Δτ| ≥ 0.05 or swap)", color=TEAL, weight="bold")


    def mechanisms(fig, cell, f, detection):
        panel_tag(fig, 6, 154, "e", "Detection and mechanism accuracy")
        ids = ["M7a","M7b","M7c","M2a","M2b","M2c","M3b"]
        ax = fig.add_subplot(cell)
        key(fig, 12, 134, TEAL, "o", 0)
        label(fig, 18, 134, "BH + correct")
        key(fig, 79, 134, BLUE, "D", 0, filled=False)
        label(fig, 85, 134, "Classified correctly")
        ax.set_xlim(-5,105)
        ax.set_ylim(len(ids)-.5,-.5)
        ax.set_yticks(range(len(ids)), [NAMES[m] for m in ids])
        ax.set_xticks([0,50,100])
        ax.tick_params(axis="y", length=0, pad=4, labelsize=7.3)
        ax.set_xlabel("Four-way accuracy (%)", labelpad=2)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=.5)
        y = np.arange(len(ids))
        conditional = f.loc[ids, "mech4_acc_cond_h1"].values*100
        joint = f.loc[ids, "mech4_acc_end2end_q005"].values*100
        assert (joint <= conditional).all()
        ax.hlines(y, joint, conditional, color="#9AB6C2", lw=1.6, zorder=1)
        ax.scatter(joint, y, color=TEAL, s=21, zorder=2)
        ax.scatter(conditional, y, edgecolors=BLUE, marker="D", facecolors="white", s=18, lw=1, zorder=2)
        for t in ax.get_yticklabels()[:3]:
            t.set_color(TEAL)
        track = detection.loc[ids,["H1a","H1b","H1c","H1d"]]*100
        for j, name in enumerate(["Gain","Loss","Neo","Swap"]):
            xp = 186+j*26
            label(fig, xp, 134, name, weight="bold", ha="center")
            for i, val in enumerate(track.iloc[:,j]):
                yp = ax.get_position().y1*H - (i+.5)*ax.get_position().height*H/len(ids)
                label(fig, xp, yp, f"{val:.1f}", color=TEAL if i < 3 else INK,
                      ha="center")
        label(fig, 225, 23, "Detection (%)", 9, ha="center")


    def invariance(fig, cell, split):
        panel_tag(fig, 291, 154, "f", "Subcluster split")
        label(fig, 503, 154, "9 → 25 groups", 9, MUTED, ha="right")
        methods = ["flat_yanai","flat_edger","chronospec_v32","macro_rollup_edger","chronospec_v40"]
        names = ["Flat Yanai","Flat edgeR","Prior prototype","Macro-rollup edgeR","ChronoSpec"]
        vals = np.array([[split[m + "_K9_to_K25_" + k + "_drift"] for m in methods]
                         for k in ("median","max")])
        assert (vals>=0).all() and (vals[0]<=vals[1]).all()
        ax = fig.add_subplot(cell)
        ax.set_xlim(-.04, 1.04)
        ax.set_ylim(len(names)-.5,-.5)
        ax.set_xticks([0,.5,1])
        ax.set_yticks(range(len(names)), names)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=4, labelsize=7.3)
        ax.grid(axis="x", color=GRID, lw=.5)
        for j, (color, mk, name) in enumerate(((TEAL,"o","Median"),(ORANGE,"D","Max"))):
            y = np.arange(len(names)) + (j-.5)*.32
            ax.hlines(y, 0, vals[j], color=color, lw=1.1)
            ax.scatter(vals[j], y, color=color, marker=mk, s=13, zorder=4)
            x = 455 + j*35
            key(fig, x-17, 134, color, mk, 0)
            label(fig, x, 134, name, ha="center", color=color)
            for i, v in enumerate(vals[j]):
                yp = ax.get_position().y1*H - (i+.5)*ax.get_position().height*H/len(names)
                label(fig, x, yp, f"{v:.4f}", color=color, ha="center")
        label(fig, 292, 134, "Absolute τ drift at baseline", weight="bold")
        n, lost = split["n_reps"], split["chronospec_v32_rare60_dropped_reps"]
        label(fig, 292, 19, "60 → 30 + 30 cells", color=MUTED)
        label(fig, 292, 8.5, f"Prior prototype dropped the rare lineage in {lost}/{n} runs", color=MUTED)


    # Asymmetric rows; bounds use points to keep clear gutters at final print size.
    def row(x, y, wid, height, widths):
        return GridSpec(1,len(widths),figure=fig, left=x/W, bottom=y/H,
                        right=(x+wid)/W, top=(y+height)/H, width_ratios=widths, wspace=0)
    top = row(36,391,468,77,[80,228,160])
    heat = row(350,362,154,93,[1])
    middle = row(36,205,467,88,[211,147,109])
    low = row(90,41,413,81,[76,201,136])
    estimate(fig, top[0], focus, f, line)
    calibration(fig, heat[0], f, shock)
    power_facets(fig, middle[0], power, focus)
    stress(fig, row(394,210,80,83,[1])[0], shock, trace)
    mechanisms(fig, low[0], f, detection)
    invariance(fig, low[2].subgridspec(1,2,width_ratios=[60,76],wspace=0)[0], split)
    return fig


TABLES = ROOT / "tables"
AUDIT = TABLES / "v40_RealData_Subcluster_Invariance_Audit.csv"
ATLAS = TABLES / "v40_Cohort_Atlas_12Cohorts_Summary.csv"
CATALOG = TABLES / "v40_Gene_Longitudinal_Remodeling_Catalog.csv"
EVENTS = ["Ectopic_Spillover_Gain", "Dominant_Lineage_Loss",
          "Subacute_NeoSpecialization", "Dominant_Lineage_Swap"]
COLS = ["n_" + e.lower() for e in EVENTS]
TITLES = ["Spillover gain", "Dominant loss", "Neo-specialization", "Lineage swap"]
TINTS = ["#236998", "#BF5323", "#8762A5", "#008070"]
SYMBOLS = ["o", "s", "^", "D"]


def real_data(cortical):
    audit = pd.read_csv(AUDIT)
    atlas = pd.read_csv(ATLAS)
    by = ["cohort", "region", "contrast_t0", "contrast_t1"]
    genes = pd.read_csv(CATALOG, usecols=by+["gene", "practical_remodel_call", "mechanism",
                        "delta_tau", "qval_vector_remodel"], dtype={"practical_remodel_call":"boolean"})
    assert not genes.duplicated(by+["gene"]).any()
    called = genes.practical_remodel_call.eq(True).fillna(False)
    expected = genes.qval_vector_remodel.lt(.05) & (
        genes.delta_tau.abs().ge(.05) | genes.mechanism.eq(EVENTS[-1]))
    np.testing.assert_array_equal(called, expected)
    longitudinal = atlas.loc[atlas.n_practical_calls.notna()].copy()
    bulk = atlas.loc[atlas.n_practical_calls.isna()]
    assert bulk.modality.str.startswith("Bulk").all() and bulk.K_lineages.isna().all()
    assert atlas.cohort.nunique() == 12 and longitudinal.cohort.nunique() == 10
    assert len(longitudinal) == 39 and not longitudinal.duplicated(by).any()
    index = longitudinal.set_index(by).index
    assert set(genes.groupby(by).groups) == set(index)
    n = genes.loc[called].groupby(by+["mechanism"]).size().unstack(fill_value=0)
    n = n.reindex(index, fill_value=0)[EVENTS]
    np.testing.assert_array_equal(n.values, longitudinal[COLS].values)
    np.testing.assert_array_equal(n.sum(1), longitudinal.n_practical_calls)
    assert len(genes) == 44035 and called.sum() == 33033
    groups = ["cohort", "region", "stratum_col", "stratum"]
    assert not audit.duplicated(groups+["split"]).any()
    assert len(audit) == 66 and audit.groupby(groups).size().eq(2).all()
    assert set(audit.split) == {"65/35", "80/20 rare <25"}
    assert audit.max_abs_drift_chronospec.eq(0).all()
    assert (audit.median_abs_drift_flat_yanai <= audit.max_abs_drift_flat_yanai).all()
    match = audit.query("cohort == 'GSE180862' and region == 'Cortex' and stratum == '0h_Sham'")
    assert len(match) == 2 and match.n_cells_total.eq(cortical.cells.iat[0]).all()
    assert match.K_macro.eq(cortical.k_coarse.iat[0]).all() and match.n_genes_compared.eq(len(cortical)).all()
    print(f"Gene catalog {len(genes)} rows, {called.sum()} practical calls, "
          f"{len(index)} contrasts. {len(audit)} split checks in {audit.groupby(groups).ngroups} strata.")
    print(longitudinal.groupby("organ")[["n_practical_calls",COLS[-1]]].sum().to_string())
    return cortical, audit, longitudinal, bulk


def build_fig2(data):
    cortical, audit, atlas, bulk = data
    height = 605
    fig = plt.figure(figsize=(W/72, height/72), dpi=600)

    def row(x, y, widths, h):
        return GridSpec(1, len(widths), figure=fig, left=x/W, bottom=y/height,
                        right=(x+sum(widths))/W, top=(y+h)/height, width_ratios=widths, wspace=0)

    top = row(39, 398, [201, 126, 113], 145)
    hero = fig.add_subplot(top[0])
    panel_tag(fig, 6, 591, "a", "Author-annotated subcluster split in mouse cortex")
    k0, k1 = cortical.k_coarse.iat[0], cortical.k_fine.iat[0]
    label(fig, 20, 575, f"GSE180862    Sham    {cortical.cells.iat[0]:,} cells    "
          f"{len(cortical):,} genes    K = {k0} → {k1}", 8, MUTED)
    for x, name, tint, delta in [(24, "Flat Yanai τ", ORANGE, cortical.flat_delta),
                                 (145, "ChronoSpec", TEAL, cortical.cs_delta)]:
        key(fig, x, 559, tint, "o", 0)
        label(fig, x+6, 559, f"{name}    max |Δτ| = {delta.abs().max():.3f}", 7.6, tint)
    expr = np.log10(cortical.cpm.to_numpy()+1)
    hero.set(xlim=(0, 4.8), ylim=(-.4, .82), xticks=np.arange(5), yticks=np.arange(-.4,.81,.2))
    hero.set_xlabel("Expression, log₁₀(CPM + 1)", labelpad=3)
    hero.set_ylabel(f"Δτ after splitting   τ({k1}) − τ({k0})", labelpad=3)
    hero.grid(axis="y", lw=.4, color=GRID)
    # Plot every observable gene for both statistics. The one-dimensional marks
    # coincide exactly when the additive donor and lineage totals are unchanged.
    hero.scatter(expr, cortical.flat_delta, color="#C46129", alpha=.23, s=1.6, linewidths=0)
    hero.scatter(expr, cortical.cs_delta, color=TEAL, s=2, linewidths=0)
    points = cortical.set_index("gene").loc[["Actb", "Calm1", "Aqp4", "Plp1", "Snap25", "Syt1"]]
    points = points.sort_values("flat_delta", ascending=False)
    ends = [.42, .265, .11, -.035, -.18, -.325]
    leaders = []
    for (gene, vals), edge in zip(points.iterrows(), ends):
        x, y = np.log10(vals.cpm+1), vals.flat_delta
        endx = 4.87
        # Require identical vertical order over the full common horizontal span.
        for xx, yy, ee in leaders:
            z = max(x, xx)
            assert np.interp(z, [xx, endx], [yy, ee]) > np.interp(z, [x, endx], [y, edge])
        leaders.append((x, y, edge))
        hero.plot([x,endx], [y,edge], lw=.56, color=MUTED, clip_on=False, zorder=4)
        hero.scatter(x, y, s=13, facecolors=INK, linewidths=.55, edgecolors="white", zorder=5)
        hero.text(4.96, edge, gene, va="center", fontsize=7.5, fontstyle="italic")

    panel_tag(fig, 285, 591, "b", f"Empirical invariance across {len(audit)} splits")
    label(fig, 299, 575, f"{len(audit)//2} strata     65/35 and 80/20 (<25 cells)", 8, MUTED)
    for pos, tint, sym, title in [(292, TEAL, "o", "ChronoSpec"), (356, ORANGE, "o", "Flat median"),
                                 (419, ORANGE, "D", "Flat maximum")]:
        key(fig, pos, 559, tint, sym, 0, filled=title!="Flat median")
        label(fig, pos+5, 559, title, 7.4, tint)
    label(fig, 494, 546, "Peak", 7, ORANGE, "bold", ha="center")
    paired = fig.add_subplot(top[2])
    order = ["GSE180862", "GSE247339", "GSE209552", "GSE141259", "GSE139107"]
    assert set(audit.cohort) == set(order)
    paired.set_xlim(-.04,1)
    paired.set_ylim(4.5,-.5)
    paired.set_xticks([0,.25,.5,.75,1], ["0", "0.25", "0.50", "0.75", "1"])
    paired.set_yticks([])
    paired.set_xlabel("Absolute τ drift", labelpad=3)
    paired.spines["left"].set_visible(False)
    paired.grid(axis="x", lw=.45, color=GRID)
    for i, cohort in enumerate(order):
        group = audit[audit.cohort.eq(cohort)]
        rowdata = atlas[atlas.cohort.eq(cohort)].iloc[0]
        mid = 543-(i+.5)*29
        label(fig, 287, mid+5, f"{rowdata.species} {rowdata.organ.lower()}", 7.5, INK, "bold")
        label(fig, 287, mid-5, cohort, 7.1, MUTED)
        if i%2 == 0:
            paired.fill_betweenx([i-.49,i+.49], -.04, 1, color="#F3F6F8", zorder=-2)
        for j, split in enumerate(["65/35", "80/20 rare <25"]):
            subset = group[group.split.eq(split)].sort_values(["region", "stratum"])
            offset = (j-.5)*.44
            label(fig, 360, mid-offset*29, split[:5], 7, MUTED, ha="right")
            y = i + offset + np.linspace(-.173,.173,len(subset))
            median = subset.median_abs_drift_flat_yanai.to_numpy()
            peak = subset.max_abs_drift_flat_yanai.to_numpy()
            label(fig, 494, mid-offset*29, f"{peak.max():.3f}", 7, ORANGE, ha="center")
            paired.errorbar((median+peak)/2, y, xerr=(peak-median)/2, fmt="none",
                            ecolor="#DFAF92", elinewidth=.45, capsize=0)
            paired.scatter(median, y, s=2.3, color="white", edgecolor=ORANGE, linewidth=.4, zorder=3)
            paired.scatter(peak, y, s=2.5, marker="D", color=ORANGE, linewidth=0, zorder=3)
            paired.scatter(subset.max_abs_drift_chronospec, y, s=1.8, color=TEAL, linewidth=0, zorder=3)

    panel_tag(fig, 6, 354, "c", "Twelve-cohort longitudinal specificity atlas")
    label(fig, 502, 354, f"{len(atlas)} comparisons    {int(atlas.n_practical_calls.sum()):,} practical calls",
          8.2, TEAL, "bold", ha="right")
    # Two regions remain separate for the first two studies. Each dot at right
    # is proportional to a mechanism's share of calls across the row's contrasts.
    names = ["Mouse cortex", "Mouse hippocampus", "Mouse cortex", "Mouse hippocampus",
             "Mouse stab wound", "Mouse multi-severity TBI", "Mouse severe TBI",
             "Human surgical TBI", "Mouse brain, sorted", "Mouse hippocampus, sorted",
             "Mouse lung", "Mouse kidney"]
    grouped = list(atlas.groupby(["cohort","region"], sort=False))
    assert [a for (a,b),g in grouped] == ["GSE180862"]*2+["GSE247339"]*2+[
        "GSE226207","GSE269748","GSE277487","GSE209552","GSE167459","GSE330624",
        "GSE141259","GSE139107"]
    assert [b for (a,b),g in grouped[:4]] == ["Cortex","Hippocampus"]*2
    for x, title in [(7,"Tissue or model"), (119,"Accession"), (180,"K"), (212,"Tests"), (260,"Calls")]:
        label(fig, x, 336, title, 8, INK, "bold", ha="left" if x<175 else "center")
    mx = np.arange(4)*52 + 308
    for x, title, tint in zip(mx, ["Gain", "Loss", "Neo", "Swap"], TINTS):
        label(fig, x+11, 336, title+" (%)", 7.5, tint, "bold", ha="center")
    matrix = fig.add_subplot(row(5, 169, [499], 156)[0])
    matrix.set_xlim(5,504)
    matrix.set_ylim(11.5,-.5)
    matrix.set_axis_off()
    high = max(g.n_practical_calls.sum() for _,g in grouped)
    for i, ((cohort,region), group) in enumerate(grouped):
        if i%2 == 0:
            matrix.fill_between([5,504], i-.5, i+.5, color="#F1F5F7", linewidth=0)
        kvals = group.K_lineages.astype(int)
        k = str(kvals.min()) if kvals.nunique()==1 else f"{kvals.min()}–{kvals.max()}"
        calls = int(group.n_practical_calls.sum())
        for x, val, align in [(7,names[i],"left"),(119,cohort,"left"),(180,k,"center"),
                              (212,str(len(group)),"center"),(283,f"{calls:,}","right")]:
            matrix.text(x,i,val,ha=align,va="center",fontsize=7.5,
                        color=BLUE if x==283 else INK, weight="bold" if x==283 else "normal")
        if calls:
            matrix.scatter(246,i,s=103*np.log1p(calls)/np.log1p(high), color=BLUE, lw=0)
        else:
            matrix.scatter(246,i,s=11, facecolor="none", edgecolor=MUTED, lw=.65)
        for j, field in enumerate(COLS):
            frac = group[field].sum()/calls if calls else None
            if frac:
                matrix.scatter(mx[j],i,s=105*frac,color=TINTS[j],lw=0)
            s = f"{100*frac:.1f}" if frac is not None else "–"
            matrix.text(mx[j]+31,i,s,ha="right",va="center",fontsize=7.4)
    label(fig, 7, 159, "Dot area    log(1 + calls) or share of calls", 7.3, MUTED)
    label(fig, 503, 159, "Bulk validation only    " + "   ".join(bulk.cohort.unique()), 7.3, MUTED, ha="right")
    for x, title, sym, tint in zip([36,152,267,402], TITLES, SYMBOLS, TINTS):
        key(fig, x, 140, tint, sym, 14, ["-","--","-.",":"][SYMBOLS.index(sym)])
        label(fig,x+10,140,title,8,tint,"bold")

    lower = row(40, 29, [205,52,205], 61)
    for j, (cohort, title, baseline, tags, times, ticks, limit, check) in enumerate([
        ("GSE141259", "Peripheral validation: mouse bleomycin lung", "PBS",
         ["d3","d7","d10","d14","d21","d28"], [3,7,10,14,21,28], [0,50,100,150], 165, (1463,414)),
        ("GSE139107", "Peripheral validation: mouse kidney IRI", "0 h control",
         ["4h_IRI","12h_IRI","2d_IRI","14d_IRI","6w_IRI"], [4,12,48,336,1008],
         [0,400,800,1200], 1350, (6491,1252))]):
        if j == 0:
            panel_tag(fig, 6, 120, "d", title)
        else:
            panel_tag(fig, 263, 120, "e", title)
        frame = atlas[atlas.cohort.eq(cohort)].set_index("contrast_t1")
        assert set(tags)==set(frame.index) and frame.contrast_t0.eq(["PBS","0h_Control"][j]).all()
        frame = frame.loc[tags]
        total, swaps = int(frame.n_practical_calls.sum()), int(frame[COLS[-1]].sum())
        assert (total,swaps)==check
        label(fig, 20+257*j, 104, f"{cohort}    vs {baseline}    {total:,} calls    {swaps:,} swaps", 7.8, MUTED)
        ax = fig.add_subplot(lower[2*j])
        if j:
            ax.set_xscale("log")
            ax.minorticks_off()
        ax.set_xlim(*[(2,29),(3.15,1300)][j])
        ax.set_ylim(-limit*.045,limit)
        ax.set_yticks(ticks)
        ax.set_xticks(times, [v.split("_")[0] for v in tags])
        ax.set_ylabel("Calls",labelpad=3)
        ax.set_xlabel(["Time after bleomycin", "Time after reperfusion (log scale)"][j], fontsize=8, labelpad=1.5)
        ax.grid(axis="y",color=GRID,lw=.45)
        for index, field in enumerate(COLS):
            nums = frame[field].to_numpy()
            ax.plot(times,nums,color=TINTS[index],lw=1.2,ls=["-","--","-.",":"][index])
            ax.scatter(times,nums,color=TINTS[index],marker=SYMBOLS[index],
                       edgecolors="white",linewidths=.38,s=17-index*2,zorder=4)
    return fig


def check_geometry(fig):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pt = fig.dpi/72
    boxes = [a.get_tightbbox(r) for a in fig.axes]
    overlaps = [(i,j) for i,j in combinations(range(len(boxes)), 2) if boxes[i].overlaps(boxes[j])]
    texts = [(t.get_text(), t.get_window_extent(r)) for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip()]
    clashes = [(a,b) for (a,ba),(b,bb) in combinations(texts,2) if ba.overlaps(bb)]
    clipped = [s for s,b in texts if not fig.bbox.contains(*b.min) or not fig.bbox.contains(*b.max)]
    forbidden = [s for s,b in texts if re.search(
        r"_|\b(?:M[1-8][a-z]?|H[01][a-e]|S[1-3]|v4\.1|v4\.0|v3\.2)\b", s)]
    markers = []

    def add(xy, radius):
        if not len(xy):
            return
        rr = np.broadcast_to(np.atleast_1d(radius)*pt,(len(xy),))[:,None]
        markers.append(np.column_stack((xy-rr, xy+rr)))

    for a in fig.axes:
        for col in a.collections:
            if isinstance(col, mpl.collections.PathCollection):
                off = col.get_offset_transform().transform(np.asarray(col.get_offsets()))
                add(off, .5*(np.sqrt(col.get_sizes())+col.get_linewidths().max()))
        for title in (a.xaxis.label, a.yaxis.label):
            assert not title.get_text() or title.get_fontsize() >= 8
        assert all(t.get_fontsize()>=7 for t in a.get_xticklabels()+a.get_yticklabels())
    for line in [*fig.artists, *(l for a in fig.axes for l in a.lines)]:
        if isinstance(line, mpl.lines.Line2D) and line.get_marker() not in ("None",None,""):
            add(line.get_transform().transform(line.get_xydata()),
                .5*(line.get_markersize()+line.get_markeredgewidth()))
    m = np.vstack(markers)
    assert np.isfinite(m).all()
    labels = [s for s,b in texts if np.any((m[:,0]<b.x1)&(m[:,2]>b.x0)&
                                          (m[:,1]<b.y1)&(m[:,3]>b.y0))]
    report = dict(axes=len(boxes), texts=len(texts), markers=len(m), axes_overlap=len(overlaps),
                  text_bbox_collisions=len(clashes), marker_label_collisions=len(labels),
                  clipped_text=len(clipped), forbidden_labels=len(forbidden))
    print(json.dumps(report))
    if overlaps or clashes or labels or clipped or forbidden:
        raise ValueError(dict(axes=overlaps, collisions=clashes, marker_text=labels,
                              clipped=clipped, forbidden=forbidden))
    return report


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="Refit cortex from all four count matrices")
    parser.add_argument("--redraw", action="store_true", help="Always render using validated cortex cache")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    canary_gate(lambda: pd.read_csv(str(TABLE)+"_ByScenario.csv", nrows=1), "Benchmark input")
    cortical = cortex(args.refresh)
    paths = [OUT / (stem+suffix) for stem in (FIG1, FIG2) for suffix in (".png",".pdf")]
    sources = [Path(__file__), Path(str(TABLE)+"_ByScenario.csv"), Path(str(TABLE)+"_Stratified.csv"),
               SUMMARY, AUDIT, ATLAS, CATALOG, CACHE, OUT/"cortex_provenance.json"]
    sources = {p.name:file_sha(p) for p in sources}
    receipt = OUT / "geometry.json"
    previous = json.loads(receipt.read_text(encoding="utf-8")) if receipt.exists() else {}
    if (not args.refresh and not args.redraw and previous.get("sources") == sources
            and all(p.exists() and file_sha(p)==previous.get("files",{}).get(p.name) for p in paths)):
        print("All inputs, code and four output checksums unchanged. Previous geometry audit:")
        print(json.dumps(previous["geometry"]))
    else:
        data1, data2 = load_data(), real_data(cortical)
        reports = {}
        for stem, builder, data, panels in [(FIG1, build_fig1, data1, 6), (FIG2, build_fig2, data2, 5)]:
            fig = builder(data)
            print(stem)
            reports[stem] = dict(panels=panels, **check_geometry(fig))
            fig.savefig(OUT/(stem+".png"), dpi=600, pil_kwargs={"compress_level":3})
            fig.savefig(OUT/(stem+".pdf"), dpi=600, metadata={"Title":stem.replace("_"," ")})
            plt.close(fig)
        receipt.write_text(json.dumps(dict(geometry=reports, sources=sources,
                           files={p.name:file_sha(p) for p in paths}),indent=2)+"\n", encoding="utf-8")
    print(f"Elapsed {time.perf_counter()-start:.3f} s after imports")


if __name__ == "__main__":
    main()
