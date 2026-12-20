from gate import canary_gate
# Route A, P3A-2. Run from any directory. No caches or sidecar files.
import sys
sys.dont_write_bytecode = True
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import hashlib
import json
import math
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
from matplotlib import patheffects as pe
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, LogNorm
from matplotlib.patches import Rectangle
from v41_plot_fig1_fig2 import (W, INK, MUTED, GRID, TEAL, BLUE, ORANGE, COLORS,
                                label, panel_tag, key, check_geometry, mpl, plt)
import v40_01_resweep_all_12_cohorts as sw
import chronospec as cs
import anndata as ad

ROOT = Path(__file__).resolve().parents[1]
T = ROOT/"tables"
D = ROOT/"data/stage0_tensors"
OUT = ROOT/"figures_v41"
STEMS = {3: "Fig3_CrossSpecies_ABI_FourWay_Remodeling_and_Swaps",
         4: "Fig4_ZeroBias_Orthogonal_SRI_Perturbation",
         5: "Fig5_Matched_Translational_Benchmark_and_ChronoBBB"}
PURPLE = COLORS["M4c"]
NAMES = {"Resident_MG":"Microglia", "ASC":"Astrocytes", "ODC":"Oligodendrocytes",
         "OPC":"OPCs", "NEU":"Neurons", "VASC":"Vascular", "Infiltrating_MonoMac":"Mono/Mac",
         "Neutrophils":"Neutrophils", "EPEN":"Ependymal", "Whole_tissue":"Whole tissue"}
MECH = {"Ectopic_Spillover_Gain":"Spillover gain", "Dominant_Lineage_Loss":"Dominant loss",
        "Subacute_NeoSpecialization":"Neo-specialization", "Dominant_Lineage_Swap":"Lineage swap"}
MOUSE, HUMAN, CCI = "GSE180862", "GSE209552", "GSE269748"
SUB = "Subacute_84_192h"
CAT = "v40_Gene_Longitudinal_Remodeling_Catalog.csv"
SRI = "v40_Table2_Perturbation_SRI_Orthogonal.csv"
BENCH = "v40_Table3_Matched_Translational_Benchmark.csv"
BBB = "v40_TableS4_ChronoBBB_Sensitivity_Ledger.csv"
TRIALS = "v40_ClinicalTrials_Target_Audit.csv"
FOL = "v40_Table1_Target_ChronoBBB_Exemplars.csv"
NULL = "gate_g3_placebo_null_800trials.csv"
TRAJ = "GSE209552_human_15unique_donors_0_192h_trajectory.csv"
mpl.rcParams.update({"legend.frameon": False, "pdf.fonttype":42})
if not __debug__:
    raise RuntimeError("Run with assertions enabled")


def preflight():
    assert (sw.DATA,sw.TABLES)==(D,T) and OUT.is_dir()
    master,bench,sri = [json.loads((D/name).read_text(encoding="utf8")) for name in
        (sw.MASTER,"v40_p2_2_benchmark_summary.json","v40_p2_3_loco_sri_bbb_summary.json")]
    assert master["chronospec"]==cs.__version__=="0.4.0" and sw.PARAM==master["parameters"]
    assert sw.sha(Path(cs.tl.__file__))==master["tl_sha256"]
    for name in (CAT,SRI,BENCH,BBB,TRIALS,FOL):
        source = (master["table_sha256"][name] if name==CAT else
                  bench["output_sha256"]["tables/"+name] if name in (BENCH,TRIALS) else sri["sha256"][name])
        assert sw.sha(T/name)==source, name
    for name in (TRAJ,NULL):
        assert (D/name).stat().st_size>0
    assert sw.sha(sw.FILES[HUMAN])==master["fits"][HUMAN]["output_sha256"]
    print("Preflight passed: ChronoSpec",cs.__version__,"and six source table hashes")
    return master


def select_row(g, symbol, post, cohort, region=None):
    mask = g.gene.eq(symbol)&g.contrast_t1.eq(post)&g.cohort.eq(cohort)
    if region:
        mask &= g.region.eq(region)
    assert mask.sum()==1, (symbol,post,cohort,region)
    return g.loc[mask].iloc[0]


def profiles(master, exemplars, catalog):
    # Always fit ALL genes on the joint mask, including repeated libraries within donor.
    out = {}
    for cohort,region,symbols in [(CCI,"Cortex_Hippocampus_UpperQuad",["Dapp1"]),
                                  (HUMAN,"Cortex",["DAPP1","C3","FOLH1"]),
                                  (MOUSE,"Hippocampus",["S1pr3"])]:
        info = master["fits"][cohort]
        assert sw.sha(sw.FILES[cohort])==info["output_sha256"]
        pb,groups,audit = sw.load_input(cohort)  # Regional and lobe G2 before use
        assert hashlib.sha256(pb.layers["counts"].tobytes()).hexdigest()==info["counts_sha256"]
        assert audit[region]["region"]["minimum"]>=3
        ix = groups[region]
        obj = ad.AnnData(X=pb.layers["counts"][ix],obs=pb.obs.iloc[ix].copy(),var=pb.var)
        col,base,_ = sw.PLAN[cohort][-1]
        post = exemplars[symbols[0]].contrast_t1
        donor = info["donor_col"]
        fit = cs.tl.specificity_longitudinal(obj,base,post,time_col=col,donor_col=donor,**sw.PARAM)
        arms = [obj.obs[obj.obs[col]==arm] for arm in (base,post)]
        assert set(fit["lineages"]) == set(sw.active(arms[0])) & set(sw.active(arms[1]))
        assert not set(arms[0][donor]) & set(arms[1][donor])
        for symbol in symbols:
            ref = exemplars[symbol] if symbol!="FOLH1" else select_row(catalog,symbol,SUB,HUMAN)
            i = obj.var_names.get_loc(symbol)
            for k in ("tau_t0","tau_t1","d_js","qval_vector_remodel","qval_scalar_vst"):
                np.testing.assert_allclose(fit[k][i],ref[k],rtol=1e-6,atol=1e-13)
            rates = pd.DataFrame([fit["rates_t0"][i],fit["rates_t1"][i]],columns=fit["lineages"])*1e6
            assert (rates>0).all().all() and rates.idxmax(axis=1).tolist()==[ref.dom_t0,ref.dom_t1]
            if symbol=="FOLH1":
                assert ref.dom_t0==ref.dom_t1=="ODC"
                continue
            print(symbol,ref.dom_t0,ref.dom_t1,"q",ref.qval_scalar_vst,ref.qval_vector_remodel,
                  "donors",[a[donor].nunique() for a in arms])
            out[symbol] = rates
    return out


def shared(master, g):
    # Total cross-species overlap is not the sum of the nonexclusive mechanism counts.
    cons = master["conserved"]
    ok = g.loc[[r.gene_upper not in master["fits"][r.cohort]["ambiguous_upper"]
                for r in g.itertuples()]]
    human = ok[ok.cohort==HUMAN]
    pairs = []
    for j,(cohorts,field) in enumerate([(sw.SC[:-1]+sw.FACS,"all_mouse_cns"),
                      (tuple(c for c in sw.SC[:-1] if c!=CCI),"mouse_sc_sn_without_GSE269748")]):
        mouse = ok[ok.cohort.isin(cohorts)]
        ids = set(human.gene_upper)&set(mouse.gene_upper)
        assert ids==set(cons[field]["genes"]) and len(ids)==cons[field]["n_overlap"]
        vals = []
        for m in MECH:
            both = set(mouse.loc[mouse.mechanism==m,"gene_upper"]) & set(human.loc[human.mechanism==m,"gene_upper"])
            records = cons["by_mechanism"][m]["same_mechanism"]
            assert both=={r["gene_upper"] for r in records if set(r["mouse_cohorts"])&set(cohorts)}
            vals.append(len(both))
        pairs.append([len(ids),*vals])
    print("Shared symbols and same mechanism",pairs)
    return np.asarray(pairs)


def donor_projection(study):
    pb = ad.read_h5ad(D/"GSE247339_pseudobulk.h5ad")
    o = pb.obs
    o["nat_phase"] = o.time.astype(str)+"_"+o.condition.astype(str)
    sw.markers(pb, "GSE247339", sw.regions("GSE247339", o))
    counts = pb.layers["counts"]
    assert counts.min()>=0 and o.donor.notna().all() and o.n_cells.gt(0).all()
    np.testing.assert_array_equal(counts.sum(1), o.library_size)
    o = o[(o.region=="Hippocampus") & (o.time=="21d")]
    assert o.donor.nunique()==9 and set(o.condition)=={"Sham","TBI","T4"}
    result = {}
    for lin in list(NAMES)[:6]:
        rows = []
        for arm in ("Sham","TBI","T4"):
            part = o[o.condition==arm]
            assert lin in sw.active(part)
            x = np.stack([counts[pb.obs.index.get_indexer(g.index)].sum(0)
                       for _,g in part[part.lineage==lin].groupby("donor",observed=True)])
            assert len(x)==3
            rows.append(np.log1p(x/x.sum(1,keepdims=True)*1e4))
        # Same sham-only feature selection as P2-3. Descriptive, in-sample Euclidean projection.
        top = np.argsort(rows[0].mean(0))[-200:]
        a,b,c = (z[:,top] for z in rows)
        observed = cs.tl.sri_orthogonal(a,b,c,seed=42,n_permutations=0)
        ref = study.loc[(study.lineage==lin)&(study.region=="Hippocampus")&(study.time=="21d")]
        np.testing.assert_allclose(observed["sri_perp"],ref.sri_perp.item(),rtol=1e-7)
        direction = b.mean(0)-a.mean(0)
        scores = ((np.stack((a,b,c))-a.mean(0))@direction)/(direction@direction)
        np.testing.assert_allclose(scores[:2].mean(1), [0,1], atol=1e-9)
        result[lin] = scores
    return result


def canvas(h):
    return plt.figure(figsize=(W/72,h/72),dpi=600)


def section(fig,x,y,widths,h):
    height = fig.get_figheight()*72
    return GridSpec(1,len(widths),figure=fig,left=x/W,right=(x+sum(widths))/W,
                    bottom=y/height,top=(y+h)/height,width_ratios=widths,wspace=0)


def badge(fig,x,y,text,color,marker="o",fill=True,size=7.7):
    key(fig,x,y,color,marker,0,filled=fill)
    label(fig,x+6,y,text,size,color)


def lanes(ax,n,labels=None):
    ax.set_ylim(n-.5,-.5)
    ax.set_yticks(np.arange(n),labels if labels else [""]*n)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0,pad=4)
    ax.grid(axis="x",lw=.45,color=GRID)
    ax.grid(axis="y",lw=.38,color=GRID)


def point_y(ax,i):
    return ax.transData.transform((0,i))[1]*72/ax.figure.dpi


def leader_labels(ax, points, sides, italic=False):
    """Fan straight leaders into two blank margins. Test crossings in display space."""
    fig = ax.figure
    lines = []
    for side,ys in sides.items():
        order = sorted([k for k,v in points.items() if v[2]==side], key=lambda k:points[k][1])
        if isinstance(ys,dict):
            assert set(order)==set(ys)
            order,ys = list(ys),list(ys.values())
        assert len(ys)==len(order)
        for k,fy in zip(order,ys):
            x,y,_,color = points[k]
            end = (.995 if side>0 else .005,fy)
            start = ax.transAxes.inverted().transform(ax.transData.transform([x,y]))
            line = mpl.lines.Line2D([start[0],end[0]],[start[1],end[1]],transform=ax.transAxes,
                        color=color,lw=.56,zorder=5,clip_on=False,
                        path_effects=[pe.Stroke(linewidth=1.55,foreground="white"),pe.Normal()])
            ax.add_line(line)
            px,py = ax.transAxes.transform(end)*72/fig.dpi
            label(fig,px+side*2.8,py,k,7.55,color,ha="left" if side>0 else "right",
                  fontstyle="italic" if italic else "normal")
            lines.append((k,start,end))
    def orient(a,b,c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    for (k,a,b),(l,c,d) in combinations(lines,2):
        assert not (orient(a,b,c)*orient(a,b,d)<0 and orient(c,d,a)*orient(c,d,b)<0), (k,l)
    print(len(lines),"leaders, 0 crossings")


def qtext(q):
    if q>=.001:
        return f"{q:.4f}" if q<.01 else f"{q:.3f}"
    exp = int(np.floor(np.log10(q)))
    sup = str(exp).translate(str.maketrans("-0123456789","⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{q/10.**exp:.2f}×10{sup}"


def build_fig3(master):
    cat = pd.read_csv(T/CAT)
    g = cat[(cat.organ=="Brain")&cat.practical_remodel_call]
    subset = g[((g.cohort==MOUSE)&(g.contrast_t1=="24h_TBI")) |
               ((g.cohort=="GSE226207")&g.contrast_t1.isin(["3d_SWI","5d_SWI"])) |
               ((g.cohort==HUMAN)&g.contrast_t1.isin([SUB,"TBI"]))]
    np.testing.assert_allclose(subset.dtau_dom+subset.dtau_off,subset.delta_tau,atol=1e-12)
    assert set(subset.mechanism)==set(MECH) and subset.qval_vector_remodel.lt(.05).all()
    ex = {"Dapp1":select_row(g,"Dapp1","7d_CCI",CCI)}
    for k in ("DAPP1","RUNX1","C3","PLAUR"):
        ex[k] = select_row(subset,k,"TBI" if k=="PLAUR" else SUB,HUMAN)
    for k in ("S1pr3","Gbp2","Tnfrsf12a","S100a10"):
        ex[k] = select_row(subset,k,"24h_TBI",MOUSE,"Cortex" if k=="Tnfrsf12a" else "Hippocampus")
    assert all(r.name in subset.index for k,r in ex.items() if k!="Dapp1")
    rates = profiles(master,ex,cat)
    both = shared(master,g)
    donors = pd.read_csv(D/TRAJ)
    assert len(donors)==donors.donor_id.nunique()==15
    fig = canvas(660)
    top = GridSpec(1,3,figure=fig,left=62/W,right=457/W,bottom=420/660,top=590/660,
                   width_ratios=[181,105,109],wspace=0)
    plane = fig.add_subplot(top[0])
    panel_tag(fig,6,647,"a","Shapley contributions in acute brain injury")
    label(fig,20,631,f"{len(subset):,} gene–contrast pairs    Mouse and human    Asinh axes",8,MUTED)
    # Odd asinh coordinates preserve both diagonals. Swaps additionally require a
    # change in dominance, strong relative odds and sufficient tau in both arms.
    scale = .045
    u = lambda x: np.arcsinh(np.asarray(x)/scale)
    bound = u(.63)
    ticks = [-.5,-.1,0,.1,.5]
    tt = ["−0.5","−0.1","0","0.1","0.5"]
    plane.set(xlim=(-bound,bound),ylim=(-bound,bound))
    plane.set_xticks(u(ticks),tt)
    plane.set_yticks(u(ticks),tt)
    plane.set_xlabel("Dominant contribution to Δτ",labelpad=3)
    plane.set_ylabel("Off-target contribution to Δτ",labelpad=4)
    plane.yaxis.set_label_coords(-.268,.5)
    t = np.array([-bound,0,bound])
    field = ["#F9E9E0","#EDE7F3","#DEF2EC"]
    plane.fill_between(t,-t,bound,fc=field[2],lw=0)
    plane.fill_between(t,-bound,-abs(t),fc=field[0],lw=0)
    plane.fill_between(t[:2],t[:2],-t[:2],fc=field[1],lw=0)
    plane.axhline(0,c=MUTED,lw=.45)
    plane.axvline(0,c=MUTED,lw=.45)
    plane.plot(t,-t,ls="--",lw=.8,color=INK)
    plane.plot(t[:2],t[:2],ls=":",lw=.7,color=MUTED)
    for i,x in enumerate([18,82,151]):
        fig.add_artist(Rectangle(((x-3.5)/W,612.5/660),7/W,7/660,transform=fig.transFigure,
            fc=field[i],ec=[ORANGE,PURPLE,TEAL][i],lw=.45))
        label(fig,x+6,616,list(MECH.values())[i],7.45,MUTED)
    badge(fig,230,616,"Swap",INK,"^",size=7.45)
    cmap = LinearSegmentedColormap.from_list("Divergence",["#8DAFC5",BLUE,TEAL,"#E99C45",ORANGE])
    norm = PowerNorm(.48,vmin=0,vmax=float(subset.d_js.max()))
    label(fig,12,602,"JS divergence",7.5,MUTED)
    grad = fig.add_subplot(section(fig,78,599,[73],6)[0])
    grad.set_axis_off()
    grad.pcolormesh(np.linspace(0,norm.vmax,120)[None,:],cmap=cmap,norm=norm,shading="flat")
    label(fig,74,602,"0",7.3,MUTED,ha="right")
    label(fig,155,602,f"{norm.vmax:.2f}",7.3,MUTED)
    label(fig,188,602,"Dashed line   Δτ = 0",7.5,MUTED)
    swap = subset.mechanism.eq("Dominant_Lineage_Swap")
    for mask,marker,area,alpha in [(~swap,"o",2.85,.56),(swap,"^",7,.83)]:
        sub = subset[mask].sort_values("d_js")
        plane.scatter(u(sub.dtau_dom),u(sub.dtau_off),c=sub.d_js,cmap=cmap,norm=norm,
                      s=area,marker=marker,lw=0,alpha=alpha,zorder=3)
    pts = {k:(u(r.dtau_dom),u(r.dtau_off),np.sign(r.dtau_dom),INK)
           for k,r in ex.items() if k!="Dapp1"}
    leader_labels(plane,pts,{-1:[.14,.34,.61,.845],1:[.11,.29,.55,.83]},italic=True)
    for k,(x,y,_,_) in pts.items():
        r = ex[k]
        plane.scatter(x,y,marker="^" if swap.loc[r.name] else "o",facecolor=cmap(norm(r.d_js)),
                      s=25,lw=.7,edgecolor="white",zorder=6)

    panel_tag(fig,283,647,"b","Scalar and vector tests of lineage swaps")
    badge(fig,300,630,"Scalar",MUTED,"o",False)
    badge(fig,351,630,"Vector",TEAL,"o")
    label(fig,407,630,"Dashed line   q = 0.05",7.5,MUTED)
    label(fig,297,615,"DAPP1",8,TEAL,"bold",fontstyle="italic")
    label(fig,331,615,"Microglia → neutrophils",8,TEAL)
    label(fig,296,600,"Species and gene",7.4,MUTED)
    label(fig,503,600,"Vector q",7.4,MUTED,ha="right")
    b = fig.add_subplot(top[2])
    order = ["Dapp1","DAPP1","S1pr3","Gbp2","Tnfrsf12a","S100a10","RUNX1","PLAUR"]
    lanes(b,len(order))
    b.set(xlim=(-.48,10.2),xticks=[0,2,4,6,8,10])
    b.set_xlabel("−log₁₀(q)",labelpad=3)
    b.axvline(-np.log10(.05),ls="--",lw=.75,color=ORANGE)
    b.axhspan(-.5,1.5,color="#E4F4F0",lw=0,zorder=-1)
    for i,k in enumerate(order):
        r = ex[k]
        assert r.mechanism=="Dominant_Lineage_Swap"
        a0,a1 = -np.log10([r.qval_scalar_vst,r.qval_vector_remodel])
        assert 0<=a0<a1<10
        y = point_y(b,i)
        label(fig,286,y,r.species,7.1,MUTED)
        label(fig,344,y,k,7.65,TEAL if i<2 else INK,"bold" if i<2 else "normal",
              ha="right",fontstyle="italic")
        tint = TEAL if i<2 else BLUE
        b.plot([a0,a1],np.repeat(i,2),lw=1.1,c=tint)
        b.scatter(a0,i,s=17,facecolor="white",edgecolor=MUTED,lw=.95,zorder=4)
        b.scatter(a1,i,s=20,c=tint,lw=.65,edgecolor="white",zorder=4)
        label(fig,503,y,qtext(r.qval_vector_remodel),7.45,tint,ha="right")

    panel_tag(fig,6,375,"c","Donor-adjusted lineage expression rates")
    badge(fig,246,375,"Baseline",BLUE,"o",False)
    badge(fig,298,375,"Post-injury",TEAL,"o")
    label(fig,502,375,"Fitted counts per million",8,MUTED,ha="right")
    strips = section(fig,76,195,[93,16,93,16,93,16,93],133)
    names = ["Resident_MG","Neutrophils","Infiltrating_MonoMac","ASC","VASC","NEU","ODC","OPC","EPEN"]
    for i,(k,when) in enumerate(zip(["Dapp1","DAPP1","S1pr3","C3"],["7 d","84–192 h","24 h","84–192 h"])):
        c = fig.add_subplot(strips[2*i])
        values = rates[k]
        ref = ex[k]
        mid = 122.5+109*i
        label(fig,mid,357,k,9,INK,"bold","center",fontstyle="italic")
        label(fig,mid,344,ref.species+"   "+when,7.65,MUTED,ha="center")
        lanes(c,len(names),[NAMES[v] for v in names] if i==0 else None)
        c.set_xscale("log")
        c.set_xlim(.065,1600)
        c.set_xticks([.1,1,10,100,1000],["0.1","1","10","100","1,000"])
        c.minorticks_off()
        for j,lin in enumerate(names):
            if lin not in values:
                c.text(1,j,"NA",color=MUTED,fontsize=7,va="center")
                continue
            vals = values[lin].to_numpy()
            assert min(vals)>.065 and max(vals)<1600
            if lin in (ref.dom_t0,ref.dom_t1):
                c.axhspan(j-.43,j+.43,color="#E5F3EF",lw=0,zorder=-1)
            c.plot(vals,[j-.175,j+.175],c=MUTED,lw=.85)
            c.scatter(vals[0],j-.175,s=15,edgecolors=BLUE,facecolors="white",lw=.9,zorder=3)
            c.scatter(vals[1],j+.175,s=17,edgecolors="white",facecolors=TEAL,lw=.5,zorder=4)
        label(fig,mid,171,"Vector q = "+qtext(ref.qval_vector_remodel),7.5,MUTED,ha="center")
    panel_tag(fig,6,150,"d","Shared human and mouse remodeling")
    label(fig,20,134,"Shared genes",8,MUTED)
    badge(fig,92,134,f"All   {both[0,0]}",TEAL)
    badge(fig,147,134,f"Excluding GSE269748   {both[1,0]}",BLUE,"o",False,7.4)
    label(fig,20,119,"Same mechanism in both species",7.6,MUTED)
    bottom = section(fig,85,32,[156,67,184],78)
    d = fig.add_subplot(bottom[0])
    lanes(d,len(MECH),list(MECH.values()))
    d.set(xlim=(-1,38),xticks=np.arange(0,36,5))
    d.set_xlabel("Genes with matching mechanisms",labelpad=3)
    for i,(full,filtered) in enumerate(both[:,1:].T):
        d.plot([filtered,full],np.repeat(i,2),lw=1.3,c=MUTED)
        d.scatter(full,i,s=21,c=TEAL,zorder=4)
        d.scatter(filtered,i,s=19,lw=1,facecolor="white",edgecolor=BLUE,zorder=4)
        d.text(full+1.35,i,str(full),color=TEAL,va="center",fontsize=7.5)
        d.text(filtered-1.35,i,str(filtered),ha="right",va="center",color=BLUE,fontsize=7.5)
    panel_tag(fig,263,150,"e","Neuronal spillover and glial reactivity")
    label(fig,278,134,f"Human cortex    {len(donors)} donors",7.8,MUTED)
    x,y = donors.ectopic_neuronal_isg_spillover,donors.glial_reactive_score
    rho,p = stats.spearmanr(x,y)
    label(fig,501,134,f"Spearman ρ = {rho:.3f}, P = {p:.3f}",7.8,INK,ha="right")
    e = fig.add_subplot(bottom[2])
    e.set(xlim=(.55,2.6),ylim=(1.25,4.2),yticks=[1.5,2,2.5,3,3.5,4],xticks=[.75,1,1.5,2,2.5])
    e.set_xlabel("Ectopic neuronal ISG spillover",labelpad=3)
    e.set_ylabel("Glial reactivity",labelpad=3)
    e.grid(axis="y",color=GRID,lw=.4)
    # Gaussian kernel regression, descriptive only. Do not interpolate donors in time.
    gx = np.linspace(x.min(),x.max(),200)
    weights = np.exp(-.5*((gx[:,None]-x.to_numpy())/(x.std()*len(x)**(-.2)))**2)
    e.plot(gx,weights@y.to_numpy()/weights.sum(axis=1),color=INK,lw=1.25)
    phases = ["0h_Control","Hyperacute_4_9h","Acute_24_57h",SUB]
    assert set(donors.phase_bin)==set(phases)
    for phase,tint,m,tx,title in zip(phases,[MUTED,BLUE,TEAL,ORANGE],"os^D",
                      [282,331,376,436],["Control","4–9 h","24–57 h","84–192 h"]):
        z = donors.phase_bin==phase
        e.scatter(x[z],y[z],marker=m,c=tint,s=25,lw=.6,edgecolors="white",zorder=4)
        badge(fig,tx,119,title,tint,m)
    return fig


def build_fig4(master):
    study = pd.read_csv(T/SRI)
    data = study[study.status=="OK"]
    missing = study[study.status=="NA_MISSING_CONTEMPORANEOUS_SHAM"]
    assert len(data)+len(missing)==len(study) and missing.sri_perp.isna().all()
    assert set(missing.time)=={"24h","7d"} and missing.n_sham.eq(0).all()
    at_floor = data[(data.region=="Hippocampus")&(data.time=="21d")]
    assert len(at_floor)==7 and at_floor.p_perm_twosided.eq(.05).all()
    assert data.drop(index=at_floor.index).p_perm_twosided.gt(.05).all()
    scores = donor_projection(study)
    placebo = pd.read_csv(D/NULL)
    assert placebo.trial.is_unique and len(placebo)==800
    fig = canvas(613)
    panel_tag(fig,6,600,"a","Inert placebo calibration")
    label(fig,502,600,f"{len(placebo):,} simulated null trials",8,MUTED,ha="right")
    cloud = fig.add_subplot(section(fig,118,475,[259],112)[0])
    cloud.set(xlim=(-5,5),ylim=(-.39,1.84),xticks=[-4,-2,0,2,4],yticks=[])
    cloud.set_xlabel("State reversal index",labelpad=2)
    cloud.spines["left"].set_visible(False)
    cloud.axvline(0,c=INK,ls="--",lw=.7,zorder=4)
    label(fig,407,581,"Mean",7.6,MUTED,ha="center")
    label(fig,465,581,"Fraction > 0",7.6,MUTED,ha="center")
    for j,(k,tint,name,kind) in enumerate([
            ("naive_shared_vehicle_sri",ORANGE,"Naive SRI","Shared vehicle"),
            ("chronospec_split_vehicle_sri_perp",TEAL,"ChronoSpec SRI⊥","Split vehicle")]):
        v = placebo[k].to_numpy()
        mean = v.mean()
        prop = (v>0).mean()
        p = stats.ttest_1samp(v,0).pvalue
        y = 1-j
        gy = point_y(cloud,y+.1)
        label(fig,20,gy+5,name,8.5,tint,"bold")
        label(fig,20,gy-7,kind,7.8,MUTED)
        label(fig,407,gy,f"{mean:+.3f}",8.6,tint,"bold","center")
        label(fig,465,gy,f"{prop:.1%}",8.6,tint,"bold","center")
        if j:
            label(fig,437,gy-15,f"P = {p:.3f}",8,MUTED,ha="center")
        print(name,len(v),mean,prop,p)
        # Fixed trial-order offsets move points only in the non-quantitative dimension.
        gx = np.linspace(v.min(),v.max(),420)
        pdf = stats.gaussian_kde(v)(gx)
        cloud.fill_between(gx,y,y+pdf*1.22,color=tint,lw=0,alpha=.23)
        cloud.plot(gx,y+pdf*1.22,c=tint,lw=1.2)
        cloud.plot([mean,mean],y+np.array([0,1.22*np.interp(mean,gx,pdf)]),c=tint,lw=1.1)
        cloud.scatter(v,y-.055-.235*((placebo.trial.to_numpy()*.61803398875)%1),
                      s=1.45,c=tint,alpha=.48,lw=0)
    panel_tag(fig,6,433,"b","Lineage and whole-tissue reversal in three intervention studies")
    badge(fig,376,433,"Whole tissue",INK,"D")
    badge(fig,444,433,"Lineage",INK,"o")
    facets = GridSpec(1,5,figure=fig,left=77/W,right=499/W,bottom=252/613,top=386/613,
                      width_ratios=[138,12,130,12,130],wspace=0)
    lineages = ["Whole_tissue",*list(NAMES)[:7]]
    studies = [("T4","Levothyroxine   21 d",[("Hippocampus","21d"),("Cortex","21d")]),
               ("HN","Humanin   24 h",[("Hippocampus","24h"),("Cortex","24h")]),
               ("INH","Small-molecule inhibitor",[("Cortex_SWI","3d"),("Cortex_SWI","5d")])]
    used = set()
    for j,(code,drug,arms) in enumerate(studies):
        forest = fig.add_subplot(facets[2*j])
        lanes(forest,8,[NAMES[k] for k in lineages] if j==0 else None)
        forest.set(xlim=(-13.5,53),xticks=[-10,0,10,20,30,40,50])
        forest.axvline(0,ls="--",c=MUTED,lw=.75)
        forest.axhspan(-.5,.5,fc="#E7EFF4",lw=0,zorder=-1)
        if j<2:
            forest.text(21,7,"Not estimated",va="center",ha="center",fontsize=7.3,color=MUTED)
        if j==0:
            forest.axvspan(at_floor.sri_perp.min(),at_floor.sri_perp.max(),fc="#E4F5EF",lw=0,zorder=-2)
        x0,y0,w,h = np.array(forest.bbox.bounds)*72/fig.dpi
        label(fig,x0+w/2,415,drug,8.6,INK,"bold","center")
        for a,(region,time) in enumerate(arms):
            part = data[(data.intervention==code)&(data.region==region)&(data.time==time)]
            assert len(part)==(8 if j==2 else 7)
            used.update(part.index)
            sub = part.set_index("lineage")
            tint = (TEAL if j==0 else BLUE) if a==0 else ORANGE
            title = region if j<2 else "Cortex  "+time[0]+" d"
            badge(fig,x0+7+a*w*.55,400,title,tint,"o",a==0)
            for k,r in sub.iterrows():
                loc = lineages.index(k)+(-.17 if not a else .17)
                forest.plot([0,r.sri_perp],np.repeat(loc,2),color=tint,lw=.8,alpha=.62,zorder=2)
                forest.scatter(r.sri_perp,loc,marker="D" if k=="Whole_tissue" else "o",
                               facecolors=tint if not a else "white",edgecolors=tint,
                               s=17 if k=="Whole_tissue" else 13,lw=.9,zorder=3)
            pool = sub.loc["Whole_tissue"]
            label(fig,x0+7+a*w*.535,226,f"{pool.sri_perp:+.2f}   P = {pool.p_perm_twosided:.2f}",
                  7.35,tint,"bold" if j==a==0 else "normal")
    assert used==set(data.index)
    label(fig,12,226,"Pooled SRI⊥",8,MUTED)
    label(fig,12,241,"SRI⊥",8,INK)
    label(fig,20,209,f"Levothyroxine, hippocampus    {len(at_floor)-1} lineages at the exact floor of P = {at_floor.p_perm_twosided.iloc[0]:.2f}",8,TEAL)
    label(fig,500,209,"All other arms   P > 0.05",8,MUTED,ha="right")
    panel_tag(fig,6,187,"c","Exact two-sided permutation floor")
    # The split-vehicle statistic is not exchange-antisymmetric: enumerate allocations,
    # not pairs of complementary allocations. This is a design bound, not trial data.
    ns = np.arange(2,7)
    prob = np.array([[1/math.comb(int(v+d),int(v)) for v in ns] for d in ns])
    footprints = set(zip(data.n_veh,data.n_drug))
    for r in data.itertuples():
        np.testing.assert_allclose(prob[r.n_drug-2,r.n_veh-2],r.p_min_achievable_twosided)
    print("Observed vehicle/drug counts",sorted(footprints),"missing",len(missing))
    grids = section(fig,36,48,[165,112,184],101)
    heat = fig.add_subplot(grids[0])
    colors = LinearSegmentedColormap.from_list("Floor",["#114960",TEAL,"#A3DACE","#F1F6F8"])
    transform = LogNorm(prob.min(),prob.max())
    heat.pcolormesh(np.arange(1.5,7),np.arange(1.5,7),prob,cmap=colors,norm=transform,
                    edgecolors="white",linewidth=.65)
    heat.set(xticks=ns,yticks=ns)
    heat.set_xlabel("Vehicle donors",labelpad=2)
    heat.set_ylabel("Drug donors",labelpad=2)
    label(fig,19,167,"Outlined cells   Observed designs",7.6,MUTED)
    label(fig,162,167,"P ≤ 0.05",7.6,ORANGE)
    fig.add_artist(mpl.lines.Line2D([146/W,157/W],[167/613]*2,transform=fig.transFigure,color=ORANGE,lw=1.45))
    for i,dn in enumerate(ns):
        for j,vn in enumerate(ns):
            f = prob[i,j]
            if (vn,dn) in footprints:
                heat.add_patch(Rectangle((vn-.44,dn-.422),.88,.844,ec=INK,lw=1.05,fc="none"))
            heat.text(vn,dn,f"{f:.3f}",ha="center",va="center",fontsize=7.6,
                      color="white" if transform(f)<.43 else INK,
                      weight="bold" if (vn,dn) in footprints else "normal")
    # Staircase edges exactly separate grid cells on opposite sides of 0.05.
    for j in range(4):
        for i in range(5):
            if (prob[i,j]>.05)!=(prob[i,j+1]>.05):
                heat.plot(np.repeat(j+2.5,2),[i+1.5,i+2.5],lw=1.45,c=ORANGE)
            if (prob[j,i]>.05)!=(prob[j+1,i]>.05):
                heat.plot([i+1.5,i+2.5],np.repeat(j+2.5,2),lw=1.45,c=ORANGE)
    label(fig,12,10,f"{len(missing)} estimates NA at 24 h and 7 d without time-matched sham",7.55,MUTED)
    panel_tag(fig,225,187,"d","Hippocampal donor states after levothyroxine")
    label(fig,238,167,"21 d",8,MUTED)
    groups = [("Sham",BLUE,"o"),("TBI",ORANGE,"^"),("Levothyroxine",TEAL,"D")]
    for tx,(name,color,marker) in zip([272,318,356],groups):
        badge(fig,tx,167,name,color,marker)
    proj = fig.add_subplot(grids[2])
    lanes(proj,6,[NAMES[k] for k in scores])
    proj.set(xlim=(-.39,1.21),xticks=[-.25,0,.25,.50,.75,1])
    for x in [0,1]:
        proj.axvline(x,ls="--",lw=.7,c=MUTED)
    # Pack coincident scores into subrows, preserving the measured x coordinate.
    xy = []
    for i,(lin,values) in enumerate(scores.items()):
        pos = np.empty(values.size)
        used = []
        for idx in np.argsort(values.ravel()):
            val = values.ravel()[idx]
            slot = next(s for s in (-.12,.12,-.36,.36) if
                        all(s!=old or abs(val-u)*184/1.60>3.9 for u,old in used))
            used.append((val,slot))
            pos[idx] = i+slot
        for j,(_,tint,marker) in enumerate(groups):
            yy = pos.reshape(values.shape)[j]
            xy.extend(proj.transData.transform(np.column_stack((values[j],yy)))*72/fig.dpi)
            proj.scatter(values[j],yy,s=11,marker=marker,c=tint,lw=.4,edgecolors="white",zorder=4)
            if j==2:
                proj.plot(values[j].mean(),i,marker="|",ms=12,mew=.9,color=tint,alpha=.65)
    assert min(np.linalg.norm(x-y) for x,y in combinations(xy,2))>3.6
    proj.set_xlabel("In-sample sham-to-injury projection",labelpad=2)
    label(fig,402,10,"Sham mean = 0     TBI mean = 1     3 donors per arm",7.55,MUTED,ha="center")
    return fig


def build_fig5(master):
    bench = pd.read_csv(T/BENCH)
    bench = bench[bench.benchmark_subset.eq("Pure_CNS_AcuteBrainInjury_Neuroimmune") &
                  bench.feature_set.str.match(r"F[0-6]_")].copy()
    bench["feature"] = bench.feature_set.str[1].astype(int)
    assert len(bench)==21 and bench.n_targets.nunique()==1 and bench.n_paralog_families.nunique()==1
    n = bench.n_targets.iat[0]
    families = bench.n_paralog_families.iat[0]
    sets = ["Static covariates","+ Static Yanai τ","+ Single-cell seismic","+ DE, hub & pathway",
            "+ edgeR dynamic τ","+ ChronoSpec","Full combined"]
    fig = canvas(674)
    panel_tag(fig,6,661,"a","Paralog-grouped target benchmark with matched classifiers")
    label(fig,502,661,f"CNS only    {n:,} targets    {families:,} paralog families",8,MUTED,ha="right")
    label(fig,19,643,"AUPRC and 95% family bootstrap intervals",8,MUTED)
    label(fig,501,643,"Dashed lines   Static covariates",8,MUTED,ha="right")
    panels = GridSpec(1,5,figure=fig,left=99/W,right=478/W,bottom=508/674,top=617/674,
                      width_ratios=[111,30,102,30,106],wspace=0)
    for j,(clf,title,tint,shape) in enumerate([("L2_LogReg","L2 logistic",TEAL,"o"),
            ("LR_LGBM_Blend_50_50","50/50 blend",BLUE,"s"),("LightGBM","LightGBM",PURPLE,"D")]):
        a = fig.add_subplot(panels[2*j])
        part = bench[bench.classifier==clf].sort_values("feature").set_index("feature")
        assert list(part.index)==list(range(7))
        if not j:
            logistic = part
        lanes(a,len(sets),sets if j==0 else None)
        a.set(xlim=(.185,.432),xticks=[.20,.25,.30,.35,.40])
        a.axvline(part.auprc[0],color=MUTED,lw=.65,ls="--")
        # Full-width row highlight for the prespecified ChronoSpec feature set.
        a.fill_between(a.get_xlim(),4.52,5.48,color="#E2F3EF",zorder=-1,lw=0)
        x0,y0,w,h = np.array(a.bbox.bounds)*72/fig.dpi
        label(fig,x0+w/2+6,628,title,8.8,tint,"bold","center")
        if j==0:
            a.get_yticklabels()[5].set(color=TEAL,weight="bold")
        for i,r in part.iterrows():
            lo,hi = r.auprc_95ci_low,r.auprc_95ci_high
            assert .185<lo<r.auprc<hi<.432
            a.errorbar(r.auprc,i,xerr=[[r.auprc-lo],[hi-r.auprc]],fmt="none",ecolor=tint,
                       elinewidth=1.35 if i==5 else .88,capsize=2,capthick=.75)
            a.scatter(r.auprc,i,s=26 if i==5 else 17,marker=shape,c=tint,lw=.55,
                      edgecolor="white",zorder=4)
            label(fig,x0+w+3,point_y(a,i),f"{r.auprc:.3f}",7.5,tint,"bold" if i==5 else "normal")
    panel_tag(fig,6,477,"b","Paired AUPRC differences under L2 logistic regression")
    label(fig,502,477,f"{bench.n_bootstrap.iloc[0]:,} family resamples",7.8,MUTED,ha="right")
    for tx,name in [(19,"Model"),(108,"Comparator"),(238,"ΔAUPRC and 95% CI"),(382,"ΔAUPRC"),(468,"P")]:
        label(fig,tx,460,name,7.7,MUTED)
    b = fig.add_subplot(section(fig,203,390,[164],61)[0])
    lanes(b,4)
    b.set(xlim=(-.007,.098),xticks=[0,.02,.04,.06,.08])
    b.axvline(0,ls="--",color=INK,lw=.75)
    b.fill_between(b.get_xlim(),2.53,3.47,lw=0,color="#ECF0F6",zorder=-1)
    for i,(model,base) in enumerate([(5,0),(5,4),(5,3),(6,3)]):
        row = logistic.loc[model]
        col = "delta_auprc_vs_F"+str(base)
        dv,lo,hi = [row[col+suffix] for suffix in ("","_95ci_low","_95ci_high")]
        p = row["paired_bootstrap_p_auprc_vs_F"+str(base)]
        np.testing.assert_allclose(dv,row.auprc-logistic.auprc[base])
        assert 0<=p<=1 and -.007<lo<dv<hi<.098
        tint = TEAL if model==5 else BLUE
        b.fill_between([lo,hi],i-.18,i+.18,color=tint,alpha=.22,lw=0,zorder=2)
        b.plot([lo,lo],[i-.18,i+.18],color=tint,lw=1.1,zorder=2)
        b.plot([hi,hi],[i-.18,i+.18],color=tint,lw=1.1,zorder=2)
        b.scatter(dv,i,s=24,marker="o" if i<3 else "D",c=tint,lw=.55,edgecolor="white",zorder=3)
        y = point_y(b,i)
        label(fig,19,y,sets[model],8,tint)
        label(fig,108,y,sets[base],7.7)
        label(fig,385,y,f"{dv:+.3f}",8,tint,"bold")
        label(fig,462,y,f"{p:.3f}",8)
        print(sets[model],sets[base],dv,lo,hi,p)

    panel_tag(fig,6,358,"c","Chrono-BBB compound triage")
    ledger = pd.read_csv(T/BBB)
    ledger["short"] = ledger.compound.str.split(" (",regex=False).str[0]
    sensit = ledger.partition_sensitive_flag
    verify = cs.tl.chronobbb_sensitivity(ledger.tau_post_min,ledger.tau_post_max,ledger.cns_mpo_score_6)
    np.testing.assert_array_equal(verify["sensitive"],sensit)
    assert len(ledger)==ledger.short.nunique()==14 and sensit.sum()==7
    badge(fig,222,358,f"Stable ({(~sensit).sum()})",TEAL)
    badge(fig,292,358,f"Sensitive ({sensit.sum()})",ORANGE,"o",False)
    label(fig,501,358,"Whiskers   Min to max",7.8,MUTED,ha="right")
    label(fig,20,340,"Uniform thresholds",7.9,MUTED)
    label(fig,115,340,"CNS MPO   3.0 and 3.3",7.9,MUTED)
    label(fig,228,340,"Specificity   0.35 and 0.60",7.9,MUTED)
    label(fig,501,340,"Post-injury median and range",7.9,MUTED,ha="right")
    plane = fig.add_subplot(section(fig,116,186,[312],140)[0])
    plane.set(xlim=(0,6),ylim=(-.04,1.06),xticks=range(7),yticks=[0,.2,.4,.6,.8,1])
    plane.tick_params(axis="y",pad=65,length=0)
    plane.set_xlabel("CNS MPO score",labelpad=2)
    plane.set_ylabel("Post-injury median τ",labelpad=4)
    plane.grid(axis="y",lw=.38,color=GRID)
    for v in [3.,3.3]:
        plane.axvline(v,c=MUTED,lw=.7,ls="--",zorder=1)
    for v in [.35,.60]:
        plane.axhline(v,c=MUTED,lw=.7,ls="--",zorder=1)
    plane.fill_between([0,3],.60,1,color="#EAF0F6",lw=0,zorder=0)
    plane.fill_between([3.3,6],.60,1,color="#E4F4EE",lw=0,zorder=0)
    left = ["Levothyroxine","Siponimod","MCC950","2-PMPA","Sovateltide","Maraviroc","Minocycline"]
    right = ["Valproic acid","Progesterone","Edaravone","Levetiracetam","2-MPPA","Fingolimod","Pexidartinib"]
    assert set(left+right)==set(ledger.short)
    # Radial slots use each side's angular order, verified against all 91 line pairs.
    endpoints = {-1:dict(zip(left,[.08,.195,.31,.61,.76,.865,.973])),
                  1:dict(zip(right,[.24,.46,.59,.69,.785,.89,.98]))}
    pts = {}
    for r in ledger.itertuples():
        x,y = r.cns_mpo_score_6,r.tau_post_median
        tint = ORANGE if r.partition_sensitive_flag else TEAL
        plane.errorbar(x,y,yerr=[[y-r.tau_post_min],[r.tau_post_max-y]],fmt="none",
                       elinewidth=.95,capsize=2.4,capthick=.82,ecolor=tint,zorder=3)
        pts[r.short] = (x,y,-1 if r.short in left else 1,tint)
    leader_labels(plane,pts,endpoints)
    for x,y,side,tint in pts.values():
        plane.scatter(x,y,s=25,facecolor="white" if tint==ORANGE else tint,
                      edgecolor=tint if tint==ORANGE else "white",lw=1,zorder=7)

    panel_tag(fig,6,145,"d","Target specificity and brain delivery")
    label(fig,20,128,"FOLH1",8.4,INK,"bold",fontstyle="italic")
    label(fig,56,128,"Human oligodendrocytes",7.65,MUTED)
    badge(fig,159,128,"Control",BLUE,"o",False)
    badge(fig,209,128,"Injury",TEAL)
    targets = pd.read_csv(T/FOL)
    targets = targets[(targets.target_gene=="FOLH1")&(targets.compound=="2-PMPA")]
    groups = [("GSE180862","Hippocampus","24h_TBI","Mouse   24 h"),
              ("GSE247339","Hippocampus","21d_TBI","Mouse   21 d"),
              (HUMAN,"Cortex",SUB,"Human   84–192 h")]
    bottom = section(fig,86,67,[96,163,123],51)
    d = fig.add_subplot(bottom[0])
    lanes(d,len(groups),[row[3] for row in groups])
    d.set(xlim=(.675,1.02),xticks=[.7,.8,.9,1])
    for i,(cohort,reg,post,_) in enumerate(groups):
        part = targets[(targets.cohort==cohort)&(targets.region==reg)&(targets.contrast_t1==post)]
        assert len(part)==1 and part.iloc[0].status=="observed"
        r = part.iloc[0]
        d.plot([r.tau_t0,r.tau_t1],[i-.17,i+.17],c=MUTED,lw=.8)
        d.scatter(r.tau_t0,i-.17,s=15,facecolor="white",edgecolor=BLUE,lw=1,zorder=3)
        d.scatter(r.tau_t1,i+.17,s=16,facecolor=TEAL,edgecolor="white",lw=.6,zorder=4)
        label(fig,189,point_y(d,i),f"{r.tau_t0:.3f} → {r.tau_t1:.3f}",7.55,INK)
    label(fig,19,45,"Specificity τ",8,MUTED)
    label(fig,86,45,"Mouse hippocampus and human cortex",7.55,MUTED)
    pair = ledger[ledger.short.isin(["2-PMPA","2-MPPA"])].set_index("short")
    assert pair.stable_quadrant.to_dict()=={"2-PMPA":"Q2","2-MPPA":"Q1"}
    for i,(compound,term,tint) in enumerate([("2-PMPA","Hydrophilic, barrier-limited",BLUE),
                                               ("2-MPPA","Oral thiol analog",TEAL)]):
        yy = 28-15*i
        label(fig,19,yy,compound,8,tint,"bold")
        label(fig,72,yy,f"MPO   {pair.loc[compound,'cns_mpo_score_6']:.2f}",8,tint)
        label(fig,132,yy,term,7.65,INK)

    panel_tag(fig,257,145,"e","Descriptive audit of brain injury trials")
    trials = pd.read_csv(T/TRIALS)
    assert trials.v40_Included_In_Tests.all() and trials.NCT_ID.is_unique
    v = "v40_Murine_MinTau_0_21d_NBEB"
    binary = trials.Scientific_Translational_Failure
    rows = [trials.loc[binary==k,v].to_numpy() for k in [1,0]]
    assert sum(map(len,rows))==len(trials)==18
    mw = stats.mannwhitneyu(*rows,alternative="two-sided").pvalue
    fisher = stats.fisher_exact(pd.crosstab(binary,trials[v+"_group"])).pvalue
    print("Clinical",list(map(len,rows)),list(map(np.median,rows)),mw,fisher)
    label(fig,271,128,f"{len(trials)} completed or terminated trials",7.85,MUTED)
    label(fig,500,128,"Median",7.7,MUTED,ha="right")
    e = fig.add_subplot(bottom[2])
    e.set(xlim=(.22,.891),ylim=(-.5,1.5),xticks=[.3,.5,.7,.9],yticks=[0,1])
    e.set_yticklabels([f"Unflagged ({len(rows[1])})",f"Failure ({len(rows[0])})"])
    e.tick_params(axis="y",length=0,pad=4)
    e.grid(axis="x",color=GRID,lw=.5)
    e.spines["left"].set_visible(False)
    e.set_xlabel("Murine minimum τ, 0–21 d",labelpad=3)
    for i,(values,tint) in enumerate(zip(rows,[ORANGE,BLUE])):
        yy = 1-i
        e.boxplot(values,positions=[yy+.34],widths=.145,orientation="horizontal",
                  showfliers=False,showcaps=False,manage_ticks=False,patch_artist=True,
                  boxprops=dict(facecolor=tint,alpha=.28,lw=0),whiskerprops=dict(lw=0),
                  medianprops=dict(lw=1.55,color=tint))
        slots = []
        for val in sorted(values):
            level = next(j for j in range(4) if all(abs(val-u)>.026 or j!=lev for u,lev in slots))
            slots.append((val,level))
        assert max(level for _,level in slots)<=3
        e.scatter(*np.array([(x,yy-.36+.172*j) for x,j in slots]).T,
                  c=tint,s=14,lw=.4,edgecolor="white",zorder=4)
        label(fig,500,point_y(e,yy),f"{np.median(values):.3f}",8,tint,"bold","right")
    label(fig,272,27,"Points   Individual trials",7.65,MUTED)
    label(fig,500,27,"Boxes   Median and IQR",7.65,MUTED,ha="right")
    label(fig,272,11,f"MWU P = {mw:.3f}",8,INK)
    label(fig,500,11,f"Fisher P = {fisher:.3f}",8,INK,ha="right")
    return fig


def main():
    parser = argparse.ArgumentParser(description="ChronoSpec figures 3 to 5")
    parser.add_argument("--check",action="store_true",help="Run all checks without writing files")
    args = parser.parse_args()
    master = preflight()
    canary_gate(lambda: pd.read_csv(T/CAT,nrows=1).loc[:,["dtau_dom","dtau_off","d_js"]],
                "Shapley catalog and renderer inputs")
    for n,build in enumerate((build_fig3,build_fig4,build_fig5),3):
        fig = build(master)
        print("Fig.",n,end="  ")
        report = check_geometry(fig)
        assert all(report[k]==0 for k in ("axes_overlap","text_bbox_collisions","marker_label_collisions",
                                          "clipped_text","forbidden_labels"))
        if not args.check:
            for ext in ("png","pdf"):
                target = OUT/(STEMS[n]+"."+ext)
                assert target.resolve().parent==OUT.resolve() and not target.is_symlink()
                fig.savefig(target,dpi=600,format=ext)
                print(target)
        plt.close(fig)


if __name__=="__main__":
    main()



