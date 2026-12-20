from gate import gate, canary_gate, retry_limit
"""ChronoSpec v4.0 benchmark diagnostics, using only the two CSVs and JSON.
No re-simulation, imputation, or gene-level data are required for this figure.
D denotes donors per arm. BH calls refer to each method's own hypothesis.
"""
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
DEST = ROOT / "figures_v32/Diag_v40_SimBenchmark_ChronoSpec_vs_edgeR"
FOCUS = "Core_D4_phi20"
W, H = 180 * 72 / 25.4, 502  # layout coordinates in typographic points
INK, MUTED, GRID = "#192E41", "#435B6C", "#DAE2E8"
TEAL, BLUE, ORANGE = "#00796E", "#335882", "#B94C19"
COLORS = dict(M7b=TEAL, M7a="#38445D", M2a=ORANGE, M2b="#975019",
              M1="#506683", M4c="#8C658C", M3="#866025", M5="#487B9D", M6="#747C85")
MARK = dict(M7b="o", M2a="s", M1="^", M4c="x", M3="D", M5="v", M6="P")
STYLE = dict(M7b="-", M2a="-", M1="--", M4c=":", M3="-.", M5="--", M6="-")
NAMES = dict(M7b="v4.0 vector", M7a="v4.0 scalar", M7c="v4.0 practical", M2c="edgeR τ (VST)", M3b="ashr (post.)", M2a="edgeR τ (QLΔ)",
             M2b="edgeR τ (JK)", M4b="QLF blocked", M4a="QLF unblocked",
             M4c="voom blocked", M4d="DESeq2 LRT", M5="seismic", M6="v3.2",
             M1="Plug-in τ", M3="edgeR + ashr")
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42,
    "axes.spines.right": False, "axes.spines.top": False,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": .6,
    "xtick.major.size": 2, "ytick.major.size": 2,
    "xtick.major.width": .55, "ytick.major.width": .55,
    "xtick.major.pad": 2, "ytick.major.pad": 2,
    "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
    "lines.solid_capstyle": "round", "axes.axisbelow": True,
})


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
    cache = ROOT / "scratch/sim_v40_routeA"
    retained = [pd.read_csv(cache / f"s3_r{i}_flat_meta.csv").lineage.nunique()
                for i in range(split["n_reps"])]
    assert len(set(retained)) == 1
    split["flat_k"] = retained[0]
    return focus, core_means, shock, trace, line, power, detection, split


def label(fig, x, y, value, size=8, color=INK, weight="normal", ha="left", **kw):
    return fig.text(x/W, y/H, value, fontsize=size, ha=ha, va="center",
                    color=color, weight=weight, **kw)


def heading(fig, x, y, letter, title):
    label(fig, x, y+.6, letter, 13, INK, "bold")
    label(fig, x+14, y, title, 10.2, INK, "bold")


def key(fig, x, y, color, marker, width=10, ls="-", filled=True):
    t = fig.transFigure
    if width:
        fig.add_artist(mpl.lines.Line2D([(x-width/2)/W, (x+width/2)/W], [y/H]*2,
                                        color=color, ls=ls, lw=1.05, transform=t))
    fig.add_artist(mpl.lines.Line2D([x/W], [y/H], ls="none", color=color,
                                    marker=marker, ms=3.5, mew=.85,
                                    mfc=color if filled else "white", transform=t))


def estimate(fig, cell, focus, f, line):
    heading(fig, 6, 489, "a", "Specificity change")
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
    names = ["ChronoSpec v4.0","edgeR τ","Plug-in τ","limma-voom τ",
             "edgeR + ashr τ","seismic","ChronoSpec v3.2"]
    label(fig, 133, 469, "Core means", weight="bold")
    for x, title in [(209,"CCC"), (236,"Rare")]:
        label(fig, x, 469, title, weight="bold", ha="center")
    for i, (m, name) in enumerate(zip(order, names)):
        c, mk, ls = COLORS[m], MARK[m], STYLE[m]
        # Nest the near-coincident estimates without moving or jittering data.
        axis.plot(line.index, line[m], color=c, ls=ls, lw=1.55 if not i else .9,
                  zorder=12-i)
        axis.plot(line.index, line[m], color=c, ls="none", marker=mk,
                  ms=[4,4.7,2.2,7.6,3.3,3.5,3.5][i],
                  mfc="none" if m=="M2a" else ("white" if m=="M3" else c),
                  mew=.65 if m in ("M1","M4c") else .85, zorder=23-i)
        y = 455 - i*12.2
        key(fig, 126, y, c, mk, 9, ls, m not in ("M2a","M3"))
        label(fig, 133, y, name, color=c if i<2 else INK)
        for x, field in [(209,"dtau_ccc"),(236,"dtau_rmse_rare_h1")]:
            label(fig, x, y, f"{f.at[m,field]:.3f}", color=c if i<2 else INK, ha="center")
    label(fig, 124, 367, "Rare = Δτ RMSE in rare H1a–c", color=MUTED)
    label(fig, 7, 348, "v4.0 95% CI coverage", weight="bold")
    label(fig, 105, 348, f"Flat τ at t0   {100*f.at['M7a','tau0_ci95_cov_h0a']:.1f}%", color=TEAL)
    label(fig, 175, 348, f"H1a–c Δτ   {100*f.at['M7a','ci95_cov_h1']:.1f}%", color=TEAL)


def calibration(fig, cell, f, shock):
    heading(fig, 259, 489, "b", "False positive rates")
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
    ax.set_xticks(np.arange(5)+.5, ["H0a\nFlat","H0b\nRare","H0c\n4×","Core\nAll H0","S1\nShock"])
    rows = {**NAMES, "M4b":"edgeR-QLF blocked", "M4c":"limma-voom blocked"}
    ax.set_yticks(np.arange(len(ids))+.5, [rows[m] for m in ids])
    ax.tick_params(length=0, pad=3)
    ax.xaxis.tick_top()
    ax.spines[:].set_visible(False)
    for tick in ax.get_yticklabels()[:2]:
        tick.set_color(TEAL)
        tick.set_weight("bold")
    for (i,j), value in np.ndenumerate(vals):
        rgb = palette(norm(score[i,j]))[:3]
        luminance = np.dot(np.array(rgb)**2.2, [.2126,.7152,.0722])
        ax.text(j+.5, i+.5, f"{value:.4f}", ha="center", va="center",
                color="white" if luminance < .22 else INK)
    ax.axvline(4, color="white", lw=2)
    ax.axvline(3, color="white", lw=1.5)
    label(fig, 260, 348, "Core FDP", weight="bold")
    for x, m, kind in [(312, "M7a","scalar"),(403,"M7b","vector")]:
        label(fig, x, 348, f"v4.0 {kind}   {100*f.at[m,'realized_fdp_'+kind]:.2f}%", color=TEAL)


def power_facets(fig, cell, power, f):
    heading(fig, 6, 323, "c", "Power at q < 0.05")
    key(fig, 133, 323, INK, "s", 11, "--", False)
    label(fig, 142, 323, "Comparator", 8, INK)
    key(fig, 193, 323, TEAL, "o", 11)
    label(fig, 202, 323, "v4.0 vector", 8.5, TEAL, "bold")
    grid = cell.subgridspec(2,4,wspace=.19,hspace=.67)
    cols = power.columns.to_numpy(float)
    ids = ["M7a","M4b","M4d","M4c","M2a","M2b","M2c","M3b"]
    for i, m in enumerate(ids):
        a = fig.add_subplot(grid[i//4,i%4])
        a.set_title(NAMES[m], fontsize=7.3, pad=2, color=INK)
        a.set_xlim(cols.min()-.034, cols.max()+.045)
        a.set_ylim(-6,105)
        a.set_yticks([0,50,100])
        a.set_xticks(cols, [f"{v:.2f}".lstrip("0") for v in cols])
        a.tick_params(axis="both", length=1.7, pad=1.5)
        a.tick_params(axis="x", bottom=i>=4, labelbottom=i>=4)
        a.tick_params(axis="y", left=i%4==0, labelleft=i%4==0)
        a.grid(axis="y", color=GRID, linewidth=.5)
        a.plot(cols, power.loc["M7b"]*100, color=TEAL, marker="o", ms=3.6, lw=1.25)
        a.plot(cols, power.loc[m]*100, color=INK, marker="s", mfc="white", mew=.75,
               ms=2.7, lw=.95, ls="--")
    label(fig, 9, 250, "TPR (%)", 9, ha="center", rotation=90)
    label(fig, 140, 182, f"True |Δτ|   (D = {int(f.D.iloc[0])}, φ = {f.phi_t0.iloc[0]:.2f})", 9, ha="center")


def stress(fig, cell, shock, trace):
    heading(fig, 259, 323, "d", "Shock bias and trace drift")
    label(fig, 503, 323, "S2 at q < 0.05", 8.5, MUTED, ha="right")
    ids = ["M7a","M7b","M7c","M2a","M2b","M2c","M3b","M4b","M4c"]
    names = {**NAMES, "M4b":"edgeR-QLF blocked", "M4c":"limma-voom blocked"}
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
    for x, title in [(260,"Method"),(360,"S1 bias"),(428,"S2 calls (%)"),(490,"Rate")]:
        label(fig, x, 305, title, weight="bold", ha="left" if x==260 else "center")
    for i, (m, v) in enumerate(zip(ids, vals)):
        y = ax.get_position().y1*H - (i+.5)*ax.get_position().height*H/len(ids)
        color = TEAL if m.startswith("M7") else INK
        label(fig, 260, y, names[m], color=color, weight="bold" if m=="M7c" else "normal")
        bias = shock.at[m,"dtau_bias_h0"]
        label(fig, 360, y, f"{bias:+.4f}" if np.isfinite(bias) else "n/a", ha="center", color=color)
        label(fig, 490, y, f"{v:.2f}", color=color, ha="center")
        ax.hlines(i, 0, v, color="#A5B8C4", lw=1.4)
        ax.scatter(v, i, marker="D" if m=="M7c" else "o", s=17, color=color, zorder=3)
    label(fig, 260, 192, "S1 bias = mean Δτ under H0", color=MUTED)
    label(fig, 260, 180, "v4.0 practical   |Δτ| ≥ 0.05 or predicted swap", color=TEAL, weight="bold")


def mechanisms(fig, cell, f, detection):
    heading(fig, 6, 154, "e", "Core detection and mechanism accuracy")
    ids = ["M7a","M7b","M7c","M2a","M2b","M2c","M3b"]
    ax = fig.add_subplot(cell)
    key(fig, 12, 134, TEAL, "o", 0)
    label(fig, 18, 134, "BH + correct")
    key(fig, 79, 134, BLUE, "D", 0, filled=False)
    label(fig, 85, 134, "Classified correctly")
    ax.set_xlim(-5,105)
    ax.set_ylim(len(ids)-.5,-.5)
    ax.set_yticks(range(len(ids)), [NAMES[m] for m in ids])
    ax.set_xticks([0,25,50,75,100])
    ax.tick_params(axis="y", length=0, pad=4)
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
    label(fig, 225, 18, "Detection (%)", 9, ha="center")


def invariance(fig, cell, split):
    heading(fig, 291, 154, "f", "Subcluster split")
    label(fig, 503, 154, "S3   K = 9 → 25", 9, MUTED, ha="right")
    methods = ["flat_yanai","flat_edger","chronospec_v32","macro_rollup_edger","chronospec_v40"]
    names = ["Flat Yanai","Flat edgeR","v3.2","Macro edgeR","Macro v4.0"]
    vals = np.array([[split[m + "_K9_to_K25_" + k + "_drift"] for m in methods]
                     for k in ("median","max")])
    assert (vals>=0).all() and (vals[0]<=vals[1]).all()
    ax = fig.add_subplot(cell)
    ax.set_xlim(-.04, 1.04)
    ax.set_ylim(len(names)-.5,-.5)
    ax.set_xticks([0,.5,1])
    ax.set_yticks(range(len(names)), names)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.grid(axis="x", color=GRID, lw=.5)
    for j, (color, mk, name) in enumerate(((TEAL,"o","Median"),(ORANGE,"D","Max"))):
        y = np.arange(len(names)) + (j-.5)*.32
        ax.hlines(y, 0, vals[j], color=color, lw=1.1)
        ax.scatter(vals[j], y, color=color, marker=mk, s=13, zorder=4)
        x = 453 + j*36
        key(fig, x-17, 134, color, mk, 0)
        label(fig, x, 134, name, ha="center", color=color)
        for i, v in enumerate(vals[j]):
            yp = ax.get_position().y1*H - (i+.5)*ax.get_position().height*H/len(names)
            label(fig, x, yp, f"{v:.4f}" if v else f"{v:.1f}", color=color, ha="center")
    label(fig, 292, 134, "Absolute τ drift at t0", weight="bold")
    n, lost = split["n_reps"], split["chronospec_v32_rare60_dropped_reps"]
    label(fig, 292, 19, f"60 → 30 + 30 cells    v3.2 lost the lineage in {lost}/{n} runs", color=MUTED)
    label(fig, 292, 8.5, f"Flat edgeR retained {split['flat_k']} groups after filtering", color=MUTED)


def check_geometry(fig):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    points = fig.dpi / 72
    spans = [a.get_tightbbox(r) for a in fig.axes]
    assert not any(u.overlaps(v) for u,v in combinations(spans,2)), "Axes overlap"
    texts = [(t.get_text(), t.get_window_extent(r)) for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip()]
    clashes = [(a,b) for (a,ba),(b,bb) in combinations(texts,2) if ba.overlaps(bb)]
    clipped = [s for s,b in texts if not fig.bbox.contains(*b.min) or not fig.bbox.contains(*b.max)]
    # Check every data marker against all labels in display coordinates.
    markers = []
    for a in fig.axes:
        for artist in a.collections:
            if isinstance(artist,mpl.collections.PathCollection):
                radius = .5 * np.sqrt(artist.get_sizes().max()) * points
                for p in artist.get_offset_transform().transform(artist.get_offsets()):
                    markers.append(mpl.transforms.Bbox.from_bounds(*(p-radius), radius*2, radius*2))
        for line in a.lines:
            if line.get_marker() not in ("None", None, ""):
                radius = line.get_markersize() * points / 2
                for p in line.get_transform().transform(line.get_xydata()):
                    markers.append(mpl.transforms.Bbox.from_bounds(*(p-radius), radius*2, radius*2))
    labels = [s for s,box in texts if any(box.overlaps(m) for m in markers)]
    print(len(texts), "text elements,", len(markers), "markers;", len(clashes),
          "text-bbox collisions;", len(labels), "marker-label collisions;", len(clipped), "clipped")
    if clashes or clipped or labels:
        raise ValueError((clashes, clipped, labels))


def compose(data):
    focus, f, shock, trace, line, power, detection, split = data
    fig = plt.figure(figsize=(W/72,H/72), dpi=600)
    # Asymmetric rows; bounds use points to keep clear gutters at final print size.
    def row(x, y, wid, height, widths):
        return GridSpec(1,len(widths),figure=fig, left=x/W, bottom=y/H,
                        right=(x+wid)/W, top=(y+height)/H, width_ratios=widths, wspace=0)
    top = row(36,391,468,77,[80,228,160])
    heat = row(344,362,160,93,[1])
    middle = row(37,205,466,93,[210,138,118])
    low = row(67,41,436,81,[98,180,158])
    estimate(fig, top[0], focus, f, line)
    calibration(fig, heat[0], f, shock)
    power_facets(fig, middle[0], power, focus)
    stress(fig, middle[2].subgridspec(1,2,width_ratios=[86,32],wspace=0)[0], shock, trace)
    mechanisms(fig, low[0], f, detection)
    invariance(fig, low[2].subgridspec(1,2,width_ratios=[78,80],wspace=0)[0], split)
    check_geometry(fig)
    return fig


@retry_limit(2)
def main():
    gate(__file__)
    canary_gate(lambda: pd.read_csv(str(TABLE) + "_ByScenario.csv", nrows=1), "Benchmark table")
    data = load_data()
    fig = compose(data)
    DEST.parent.mkdir(exist_ok=True)
    fig.savefig(DEST.with_suffix(".png"), dpi=600)
    fig.savefig(DEST.with_suffix(".pdf"), dpi=600, metadata={"Title":"ChronoSpec v4.0 benchmark diagnostics"})
    plt.close(fig)
    print(DEST)


if __name__ == "__main__":
    main()

