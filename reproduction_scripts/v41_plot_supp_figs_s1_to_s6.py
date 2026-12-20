from gate import canary_gate
"""Route A, P3A-3. Render from the archived estimates, without refitting."""
import sys
sys.dont_write_bytecode = True
import json
import re
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap, Normalize, LogNorm
from matplotlib.text import Text
from PIL import Image
import fitz
from v41_plot_fig1_fig2 import (W, INK, MUTED, GRID, TEAL, BLUE, ORANGE, COLORS,
    mpl, plt, label, panel_tag, key, check_geometry, COLS, EVENTS, TITLES, SYMBOLS)

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "tables"
D = ROOT / "data/stage0_tensors"
OUT = ROOT / "figures_v41"
PURPLE = COLORS["M4c"]
STEMS = [
    "SuppFig1_PerRegion_Marker_Purity_and_Cohort_QC",
    "SuppFig2_Extended_Simulation_Stratified_and_CI_Calibration",
    "SuppFig3_Causal_LOCO_Negative_Audit_and_Human129_FACS",
    "SuppFig4_Mouse_Bulk_Timecourse_and_Severity_Sensitivity",
    "SuppFig5_All11_Indications_Matched_CV_and_SameInput_Sensitivity",
    "SuppFig6_Clinical_PRISMA_Disposition_and_Target_Exemplars"]
ATLAS = T/"v40_Cohort_Atlas_12Cohorts_Summary.csv"
SIM = "SimBenchmark_v40_Planted_DeltaTau_"
MASTER = D/"v40_12cohorts_master_summary.json"
SEV = ["24h_rCHI","24h_CCI_Contra","24h_CCI_Ipsi","24h_CCI_HS","7d_CCI","6mo_CCI"]
CNS = ["GSE180862","GSE247339","GSE226207","GSE269748","GSE277487","GSE209552"]
CM = LinearSegmentedColormap.from_list("specificity", ["#F5F9FA","#B1DDD6",TEAL,INK])
WARM = LinearSegmentedColormap.from_list("error", ["#FDF7EF","#F3C7A5",ORANGE,"#772D13"])
DIV = LinearSegmentedColormap.from_list("deviation",[ORANGE,"#FAFBFC",BLUE])
PALE = "#E6F4F1"

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def canvas(h):
    return plt.figure(figsize=(W/72,h/72),dpi=600)

def slot(f,x,y,w,h):
    height = f.get_figheight()*72
    return [x/W,y/height,w/W,h/height]

def axis(f,*rect):
    return f.add_axes(slot(f,*rect))

def note(f,x,y,s,c=MUTED,ha="left",size=8,bold=False,**kw):
    label(f,x,y,s,size,c,"bold" if bold else "normal",ha,**kw)

def badge(f,x,y,s,c,m="o",fill=True):
    key(f,x,y,c,m,0,filled=fill)
    note(f,x+6,y,s,c,size=7.7)

def lanes(ax,n,labels=None):
    ax.set_ylim(n-.5,-.5)
    ax.set_yticks(range(n),labels if labels else [""]*n)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0,pad=4)
    ax.grid(axis="x",lw=.45,color=GRID)
    for i in range(1,n,2):
        ax.axhspan(i-.48,i+.48,color="#F4F7F9",lw=0,zorder=-4)

def matrix(ax,z,rows,cmap,norm,fmt=None):
    z=np.array(z,float)
    nr,nc=z.shape
    ax.set(xlim=(0,nc),ylim=(nr,0),xticks=[])
    ax.set_yticks(np.arange(nr)+.5,rows)
    ax.tick_params(length=0,pad=4)
    ax.spines[:].set_visible(False)
    if fmt:
        for (i,j),v in np.ndenumerate(z):
            rgb=cmap(norm(v))[:3]
            col="white" if np.dot(rgb,[.21,.72,.07])<.55 else INK
            ax.text(j+.5,i+.5,fmt(v),ha="center",va="center",color=col,fontsize=7.5)

def range_text(x):
    v=x.dropna()
    if v.empty:
        return "–"
    return "–".join(f"{int(n):,}" for n in sorted({v.min(),v.max()}))

def build_supp_fig1(master,atlas):
    f=canvas(568)
    panel_tag(f,6,555,"a","Regional marker enrichment")
    note(f,20,539,"Fold over reference   ·   log color scale   ·   glia vs neurons, neurons vs astrocytes",size=7.5)
    g=GridSpec(1,3,figure=f,left=109/W,right=481/W,bottom=387/568,top=507/568,
               width_ratios=[186,105,81],wspace=0)
    mat=f.add_subplot(g[0])
    values=[]
    for cohort in CNS:
        for reg,p in master["fits"][cohort]["purity"].items():
            markers=p["region"]["markers"]
            row=[]
            for lineage in ["ASC","Resident_MG","ODC","NEU"]:
                q=markers[lineage]
                ratio=sum(q["target_cpm"].values())/sum(q["reference_cpm"].values())
                np.testing.assert_allclose(ratio,q["ratio"])
                row.append(ratio)
            values.append(row)
            if cohort=="GSE269748":
                phases=p
    assert np.min(values)>=3
    mat.pcolormesh(values,cmap=CM,norm=LogNorm(3,260),edgecolors="white",linewidth=.55)
    mat.plot([0,4],[7,7],color="white",lw=2.0,zorder=3)
    matrix(mat,values,["GSE180862 cortex","GSE180862 hippocampus",
        "GSE247339 cortex","GSE247339 hippocampus","GSE226207 cortex",
        "GSE269748 mixed","GSE277487 cortex","GSE209552 human"],CM,LogNorm(3,260),
        lambda v:f"{v:.2f}" if v<10 else f"{v:.1f}")
    for j,s in enumerate(["Astrocytes","Microglia","Oligodend.","Neurons"]):
        note(f,109+(j+.5)*46.5,517,s,INK,"center",7.6,True)
    for j,s in enumerate(["AQP4/GFAP","P2RY12/HEXB","PLP1/MBP","SNAP25/SYT1"]):
        note(f,109+(j+.5)*46.5,377,s,MUTED,"center",7.0)
    mg=f.add_subplot(g[2])
    v=np.array([phases["nat_phase="+k]["markers"]["Resident_MG"]["ratio"] for k in ["0h_Naive"]+SEV])
    assert (v<3).sum()==4
    lanes(mg,7,["Naive","24 h mild CHI","24 h CCI contra.","24 h CCI ipsi.","24 h CCI + shock","7 d CCI","6 mo CCI"])
    mg.set(xscale="log",xlim=(1.5,18),xticks=[2,3,6,12],xticklabels=["2","3","6","12"])
    mg.minorticks_off()
    mg.fill_betweenx([-.5,6.5],1.5,3.0,color="#FDEEE8",alpha=.7,lw=0,zorder=-2)
    mg.axvline(3,ls="--",lw=.8,c=ORANGE)
    mg.scatter(v,range(7),s=20,c=np.where(v<3,ORANGE,TEAL),zorder=3)
    for i,r in enumerate(v):
        note(f,504,507-(i+.5)*120/7,f"{r:.2f}",ORANGE if r<3 else TEAL,"right",7.3)
    panel_tag(f,298,555,"b","GSE269748 microglial strata")
    note(f,311,539,"4 of 7 strata below 3.0×",ORANGE)
    panel_tag(f,6,349,"c","Quality control across 12 cohorts")
    note(f,502,349,"Per-contrast ranges    ·    median baseline τ₀",ha="right")
    cols=[45,117,201,261,320,429]
    for x,s in zip(cols,["Cohort","Donors / samples","Cells or nuclei","Active K","Genes","Baseline τ₀"]):
        note(f,x,329,s,INK,"center",8,True)
    groups=list(atlas.groupby("cohort",sort=False))
    assert len(groups)==12
    tau=axis(f,367,154,130,168)
    lanes(tau,12)
    tau.set(xlim=(.39,.71),xticks=[.4,.5,.6,.7])
    tau.boxplot([g.median_tau_t0.to_numpy() for _,g in groups if g.median_tau_t0.notna().any()],
                positions=np.arange(10),vert=False,widths=.55,manage_ticks=False,showfliers=False,
                boxprops=dict(color=GRID),medianprops=dict(color=INK),whiskerprops=dict(color=GRID),capprops=dict(color=GRID))
    for i,(cohort,part) in enumerate(groups):
        y=322-(i+.5)*14
        count=range_text(part.n_donors_t0)
        if part.n_donors_t1.notna().any():
            count+=" / "+range_text(part.n_donors_t1)
        for x,s in zip(cols,[cohort,count,range_text(part.n_cells_total),
                             range_text(part.K_lineages),range_text(part.n_observable_genes)]):
            note(f,x,y,s,INK if x==45 else MUTED,"center",7.8,x==45)
        vals=part.median_tau_t0.dropna().to_numpy()
        if len(vals):
            tau.plot([min(vals),max(vals)],np.repeat(i,2),color=GRID,lw=2)
            tau.scatter(vals,np.full(len(vals),i),s=10,c=BLUE,alpha=.8)
            tau.scatter(np.median(vals),i,s=22,c=TEAL,marker="D",ec="white",lw=.4,zorder=4)
        else:
            note(f,432,y,"Bulk",MUTED,"center",7.5)
    note(f,20,142,"Reference / injury counts    ·    –  unavailable or inapplicable",size=7.6)
    badge(f,251,142,"Contrast",BLUE)
    badge(f,308,142,"Median",TEAL,"D")
    panel_tag(f,6,121,"d","GSE209552 donor timeline")
    h=pd.read_csv(D/"GSE209552_human_15unique_donors_0_192h_trajectory.csv")
    paired=h.n_paired_libraries.eq(2)
    assert h.donor_id.nunique()==len(h)==15 and h.n_paired_libraries.sum()==17
    assert set(h[paired].donor_id)=={"Human_Ctrl_501","Human_Ctrl_529"}
    note(f,503,121,"17 libraries    ·    15 donors    ·    controls at 0 h",ha="right")
    tl=axis(f,56,32,439,71)
    tl.set_xscale("symlog",linthresh=10)
    tl.set(xlim=(-.8,212),ylim=(0,3150),yticks=[0,1000,2000,3000],
           xlabel="Hours after injury (linear to 10 h, then logarithmic)",ylabel="Nuclei")
    hours=[0,4,9,24,42,57,84,106,192]
    tl.set_xticks(hours,[str(i) for i in hours])
    tl.grid(axis="y",lw=.45,c=GRID)
    q25,q50,q75=np.percentile(h.total_parenchymal_nuclei,[25,50,75])
    tl.fill_between([-.8,212],q25,q75,color=PALE,alpha=.55,lw=0,zorder=0)
    tl.axhline(q50,color=TEAL,ls="--",lw=.75,zorder=1)
    for mask,col,m in [(paired,ORANGE,"D"),(~paired,BLUE,"o")]:
        tl.scatter(h[mask].hours_post_injury,h[mask].total_parenchymal_nuclei,s=19,c=col,marker=m)
    for row in h[paired].itertuples():
        tl.annotate("Control "+row.donor_id[-3:],(0,row.total_parenchymal_nuclei),
                    xytext=(7,0),textcoords="offset points",va="center",color=ORANGE,fontsize=7.5)
    badge(f,277,94,"Frontal + temporal pooled",ORANGE,"D")
    badge(f,405,94,"Single library",BLUE)
    print("Microglia by stratum",v,"donors",len(h))
    return f

def scenario_grid(f,top,height,z,rows,cmap,norm,fmt):
    x=122
    w=378
    a=axis(f,x,top-height,w,height)
    matrix(a,z,rows,cmap,norm,fmt)
    for j,d in enumerate([3,4,8]):
        cx=x+(j+.5)*w/3
        note(f,cx,top+20,f"{d} donors",BLUE,"center",8,True)
        for k,phi in enumerate([.05,.20,.50]):
            note(f,cx+(k-1)*w/9,top+8,f"φ {phi:.2f}",MUTED,"center",7.4)
    return a

def build_supp_fig2():
    raw,st=[pd.read_csv(T/(SIM+suffix+".csv")) for suffix in ["ByScenario","Stratified"]]
    raw=raw[raw.scenario.str.startswith("Core_")].copy()
    raw["code"]=raw.method.str.split("_").str[0]
    st=st[st.scenario.isin(raw.scenario)&st.abs_dtau_bin.gt(0)].copy()
    idx=["scenario","method"]
    tiers=st.groupby(idx+["lineage_tier"]).tpr_q005.mean().unstack()
    ref=raw.set_index(idx).loc[tiers.index]
    np.testing.assert_allclose(tiers,ref[["tpr_q005_abund_h1","tpr_q005_rare_h1"]])
    raw=raw.sort_values(["D","phi_t0"])
    assert list(raw[["D","phi_t0"]].drop_duplicates().itertuples(index=False,name=None))==[
        (d,p) for d in [3,4,8] for p in [.05,.2,.5]]
    def data(code):
        r=raw[raw.code==code]
        assert len(r)==r.scenario.nunique()==9
        return r
    f=canvas(621)
    panel_tag(f,6,608,"a","Estimation error across nine scenarios")
    note(f,500,608,"Δτ RMSE    ·    lower is better",ha="right")
    vals=[data(k).dtau_rmse for k in ["M7b","M2a","M1","M4c","M3","M5","M6"]]
    rmse=scenario_grid(f,575,98,vals,["ChronoSpec","edgeR τ","Plug-in τ","limma-voom τ",
        "edgeR + ashr τ","seismic","Prior prototype"],WARM,Normalize(.035,.285),lambda v:f"{v:.3f}")
    panel_tag(f,6,457,"b","ChronoSpec interval coverage (%)")
    note(f,500,457,"Nominal 95%    ·    orange below, blue above",ha="right")
    cs=data("M7b")
    cov=100*cs[["tau0_ci95_cov_h0a","ci95_cov_all","ci95_cov_h0","ci95_cov_h1"]].to_numpy().T
    coverage=scenario_grid(f,425,60,cov,["Homogeneous null τ₀","All genes Δτ","Null Δτ","Remodeled Δτ"],
                  DIV,Normalize(90,100),lambda v:f"{v:.2f}")
    panel_tag(f,6,345,"c","Lineage power and false discoveries at q < 0.05")
    note(f,501,345,"Nine scenarios per method",ha="right")
    names=["ChronoSpec (vector)","ChronoSpec (scalar)","edgeR QLF (blocked)",
           "DESeq2 LRT (blocked)","limma-voom (blocked)","edgeR τ (VST)"]
    codes=["M7b","M7a","M4b","M4d","M4c","M2c"]
    for j,col in enumerate([TEAL,BLUE,ORANGE]):
        badge(f,121+j*69,326,["φ 0.05","φ 0.20","φ 0.50"][j],col)
        badge(f,330+j*61,326,["3 donors","4 donors","8 donors"][j],MUTED,["o","s","^"][j])
    grid=GridSpec(1,5,figure=f,left=112/W,right=498/W,bottom=170/621,top=299/621,
                  width_ratios=[115,20,115,26,110],wspace=0)
    for j,(col,title) in enumerate(zip(["tpr_q005_rare_h1","tpr_q005_abund_h1","realized_fdp_vector"],
                  ["Rare TPR (%)","Abundant TPR (%)","Vector FDP (%)"])):
        ax=f.add_subplot(grid[j*2])
        obj=np.array([data(m)[col].values for m in codes])*100
        lanes(ax,6,names if not j else None)
        ax.set_xlim((-2,102) if j<2 else (-.8,21))
        ax.set_xticks([0,25,50,75,100] if j<2 else [0,5,10,15,20])
        ax.set_title(title,color=INK,pad=5,weight="bold",fontsize=8.3)
        if j==2:
            ax.axvline(5,color=ORANGE,ls="--",lw=.7)
        ax.boxplot(obj.T,vert=False,positions=np.arange(6),widths=.56,manage_ticks=False,
                   showfliers=False,boxprops=dict(color=GRID),medianprops=dict(color=INK),
                   whiskerprops=dict(color=GRID),capprops=dict(color=GRID))
        for k in range(9):
            ax.scatter(obj[:,k],np.arange(6)+(k//3-1)*.25,c=[TEAL,BLUE,ORANGE][k%3],
                       marker=["o","s","^"][k//3],s=12,ec="white",lw=.32,zorder=4)
    note(f,20,143,"TPR for nonzero Δτ    ·    vector FDP includes swaps as true positives    ·    dashed line at 5%",size=7.8)
    panel_tag(f,6,123,"d","Vector precision–recall performance")
    wins=raw.loc[raw.groupby("scenario").auprc_vector.idxmax(),"code"].eq("M7b")
    assert wins.sum()==9
    note(f,500,123,f"ChronoSpec vector ranks first in {wins.sum()}/9 scenarios",TEAL,"right",8,True)
    pr=scenario_grid(f,92,81,[data(k).auprc_vector for k in codes],names,CM,Normalize(.42,.95),lambda v:f"{v:.3f}")
    rmse.pcolormesh(np.asarray(vals),cmap=WARM,norm=Normalize(.035,.285),edgecolors="white",linewidth=.55)
    coverage.pcolormesh(cov,cmap=DIV,norm=Normalize(90,100),edgecolors="white",linewidth=.55)
    pr.pcolormesh(np.array([data(k).auprc_vector for k in codes]),cmap=CM,norm=Normalize(.42,.95),edgecolors="white",linewidth=.55)
    for j in [3,6]:
        rmse.plot([j,j],[0,7],lw=3,c="white")
        coverage.plot([j,j],[0,4],lw=3,c="white")
        pr.plot([j,j],[0,6],lw=3,c="white")
    note(f,20,101,"AUPRC",INK,bold=True)
    print("Coverage (%)",cov.min(),cov.max(),"AUPRC wins",wins.sum())
    return f


def digest(path,expected):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,path

def build_supp_fig3():
    audit=read(D/"v40_p2_3_loco_sri_bbb_summary.json")
    files=[T/"v40_Spillover_Causal_LOCO_and_Human.csv",D/"v40_cns_spillover_trajectories.csv"]
    for p in files:
        digest(p,audit["sha256"][p.name])
    table,curves=map(pd.read_csv,files)
    f=canvas(561)
    panel_tag(f,6,548,"a","Leave-one-cohort-out prediction error")
    loco=table.loc[table.cohort.eq("LOCO")].pivot(index=["causal_flux","target_lineage"],columns="model",values="LOCO_RMSE")
    scores=np.array([loco.loc[(mode,lin),["M0","M1","M2"]].values for mode in (True,False)
                     for lin in ["ASC","Resident_MG","Pooled"]],float)
    assert (scores.argmin(1)==0).all() and len(loco)==6
    note(f,501,548,"Lowest RMSE    ·    self-relaxation in 6/6 comparisons",TEAL,"right",8,True)
    note(f,18,529,"Flux timing",INK,bold=True)
    note(f,103,529,"Glial state",INK,bold=True)
    for x,title,color in zip([345,406,471],["Null","Linear ODE","Hill ODE"],[TEAL,BLUE,ORANGE]):
        note(f,x,529,title,color,"center",8,True)
    note(f,18,502,"Causal flux",INK,bold=True)
    note(f,18,490,"Zero lookahead")
    note(f,18,451,"Trapezoidal",INK,bold=True)
    note(f,18,439,"Sensitivity")
    a=f.add_axes(slot(f,159,419,145,102))
    lanes(a,6,["Astrocytes","Microglia","Pooled glia"]*2)
    a.set(xlim=(.48,1.12),xticks=[.5,.7,.9,1.1],xlabel="Held-out RMSE")
    a.axhline(2.5,c=GRID,lw=.8)
    for i,vals in enumerate(scores):
        a.plot(vals,[i-.21,i,i+.21],c=GRID,lw=1)
        for j,(color,m) in enumerate(zip([TEAL,BLUE,ORANGE],["o","s","^"])):
            a.scatter(vals[j],i+(j-1)*.21,s=14,c=color,marker=m,zorder=4)
            note(f,[345,406,471][j],521-(i+.5)*17,f"{vals[j]:.3f}",color,"center",8,j==0)
    panel_tag(f,6,377,"b","Spillover and reactive glial trajectories")
    note(f,500,377,"Solid   astrocytes     ·     dashed   microglia",ha="right")
    tags=["GSE180862_Cortex","GSE180862_Hippocampus","GSE247339_Cortex",
          "GSE247339_Hippocampus","GSE226207","GSE269748_CCI","GSE277487"]
    tints=[BLUE,"#487B9D",TEAL,"#56955A",PURPLE,ORANGE,INK]
    markers=["o","s","^","v","D","P","X"]
    assert set(tags)==set(curves.cohort)
    for j,t in enumerate(["180862 cortex","180862 hippocampus","247339 cortex","247339 hippocampus",
                          "226207","269748","277487"]):
        badge(f,[49,119,208,275,366,414,461][j],358,t,tints[j],markers[j])
    note(f,17,358,"GSE",INK,bold=True)
    for k,col in enumerate(["spillover_flux","target_state"]):
        b=f.add_axes(slot(f,43+k*249,216,207,127))
        b.set_xscale("symlog",linthresh=6)
        b.set(xlim=(-.4,5500),ylim=[(-.036,.76),(-.14,2.85)][k],
              xlabel="Time after injury",ylabel=["Spillover flux","Reactive glial state"][k])
        b.set_xticks([0,6,24,72,168,504,4320],["0","6 h","1 d","3 d","7 d","21 d","6 mo"])
        b.grid(axis="y",lw=.45,color=GRID)
        for (cohort,lineage),r in curves.groupby(["cohort","target_lineage"]):
            r=r.sort_values("time_hours")
            j=tags.index(cohort)
            asc=lineage=="ASC"
            b.plot(r.time_hours,r[col],ls="-" if asc else "--",lw=.95,c=tints[j])
            b.scatter(r.time_hours,r[col],s=12,marker=markers[j],fc=tints[j] if asc else "white",
                      ec=tints[j],lw=.65,zorder=3)
    panel_tag(f,6,169,"c","Human hippocampus")
    note(f,245,169,"GSE63808    n = 129",ha="right")
    h=audit["human"]
    assert not set(h["bulk_source"]) & set(h["bulk_synaptic"])
    pts=pd.DataFrame(h["hippocampus"]).set_index("gsm",verify_integrity=True)
    archived=pd.read_csv(D/"GSE63808_129patients_disjoint_spillover_vs_synaptic.csv").set_index("gsm",verify_integrity=True)
    assert len(pts)==len(archived)==129
    archived=archived.loc[pts.index]
    x,y=pts.spillover.to_numpy(),pts.synaptic.to_numpy()
    np.testing.assert_allclose(y,archived.neuronal_synaptic_integrity_z,atol=.000051)
    # The separate CSV has a different source score. Never mix its x with the refit statistics.
    print("GSE63808 archived vs paired JSON r",stats.pearsonr(archived.despec_spillover_score_z,y)[0],stats.pearsonr(x,y))
    pear,spr=stats.pearsonr(x,y),stats.spearmanr(x,y)
    for method,params in [("pearson",pear),("spearman",spr)]:
        row=table[(table.cohort=="GSE63808")&(table.metric=="spillover_vs_synaptic")&(table.method==method)].iloc[0]
        np.testing.assert_allclose(params,[row.estimate,row.p])
    note(f,18,153,f"Pearson r = {pear[0]:.3f}, P = {pear[1]:.3f}".replace("-","−"),INK,size=7.7)
    note(f,246,153,f"Spearman P = {spr[1]:.3f}",ha="right",size=7.7)
    c=f.add_axes(slot(f,42,33,200,108))
    c.set(xlabel="Disjoint spillover score (z)",ylabel="Synaptic integrity (z)",xlim=(-.44,.58),ylim=(-1.7,1.7),yticks=[-1.5,-1,-.5,0,.5,1,1.5])
    c.scatter(x,y,s=11,fc=BLUE,alpha=.75,ec="white",lw=.3,zorder=3)
    c.grid(lw=.4,color=GRID)
    slope,intercept=np.polyfit(x,y,1)
    xx=np.linspace(x.min(),x.max(),150)
    fit=intercept+slope*xx
    se=np.sqrt(np.sum((y-intercept-slope*x)**2)/(len(x)-2)*(1/len(x)+(xx-x.mean())**2/np.sum((x-x.mean())**2)))
    half=stats.t.ppf(.975,len(x)-2)*se
    c.plot(xx,fit,lw=1.2,c=ORANGE)
    c.fill_between(xx,fit-half,fit+half,color=ORANGE,alpha=.14,lw=0)
    panel_tag(f,259,169,"d","Droplet vs sorted glia")
    note(f,502,169,"GSE167459",ha="right")
    note(f,273,153,"Sorted microglia and astrocytes    ·    descriptive",size=7.7)
    fac=table[(table.cohort=="GSE167459")&(table.method=="spearman")].set_index("metric")
    d=f.add_axes(slot(f,359,33,135,96))
    lanes(d,3,["180862 cortex","180862 hippocampus","247339 cortex"])
    d.set(xlim=(-.14,.64),xticks=[0,.2,.4,.6],xlabel="Spearman ρ")
    d.axvline(0,c=MUTED,ls="--",lw=.6)
    for j,(suffix,title,col,m) in enumerate([("tau0","Baseline τ",BLUE,"o"),("tau7d","Day 7 τ",PURPLE,"^"),("delta","Δτ",ORANGE,"s")]):
        badge(f,280+j*79,138,title,col,m)
        vals=fac.loc[[q+"_"+suffix for q in tags[:3]],"estimate"].values
        pos=np.arange(3)+(j-1)*.28
        d.scatter(vals,pos,s=16,marker=m,c=col)
        if j==0:
            d.fill_between(d.get_xlim(),.5,1.5,color=PALE,lw=0,zorder=-1)
        for i,v in enumerate(vals):
            d.annotate(f"{v:.3f}".replace("-","−"),(v,pos[i]),xytext=(5 if j==2 else -5,0),
                       textcoords="offset points",va="center",ha="left" if j==2 else "right",color=col,fontsize=7.3)
    print("Held-out RMSE",scores.round(3))
    return f

def build_supp_fig4(master,atlas):
    f=canvas(483)
    panel_tag(f,6,469,"a","Mouse hippocampal bulk expression after injury")
    note(f,502,469,"GSE319769    ·    6 vs 6 per time",ha="right")
    bulk=master["bulk"]["GSE319769"]["groups"]
    days=np.array([3,7,14])
    r=pd.DataFrame([bulk[str(k)+"d"] for k in days])
    assert (r.n_up+r.n_down==r.n_practical_shifted).all()
    assert r.n_saline.eq(6).all() and r.n_IAKA.eq(6).all()
    a=f.add_axes(slot(f,45,341,191,96))
    a.set(xlim=(2,15),xticks=days,ylim=(-2,68),yticks=[0,20,40,60],xlabel="Days after injury",ylabel="Differentially expressed (%)")
    a.grid(axis="y",lw=.45,c=GRID)
    for j,(col,title,tint,m) in enumerate([("n_practical_shifted","Total",INK,"o"),("n_up","Up",TEAL,"^"),("n_down","Down",ORANGE,"v")]):
        badge(f,52+57*j,451,title,tint,m)
        val=100*r[col]/r.n_practical_tested
        a.plot(days,val,color=tint,lw=1.2,ls=["-","--",":"][j])
        a.scatter(days,val,color=tint,marker=m,s=18,ec="white",lw=.4,zorder=3)
    note(f,265,448,"Remodeled genes    ·    bulk BH q < 0.05",INK,bold=True)
    for x,head in zip([275,332,394,463],["Day","Tested","Differential","Share"]):
        note(f,x,426,head,MUTED,"center",8,True)
    for i,row in enumerate(r.itertuples()):
        for j,(x,s) in enumerate(zip([275,332,394,463],[str(days[i]),f"{row.n_practical_tested:,}",
                f"{row.n_practical_shifted:,}",f"{100*row.n_practical_shifted/row.n_practical_tested:.1f}%"])):
            note(f,x,406-21*i,s,TEAL if j==2 else INK,"center",9,j==2)
    note(f,265,337,"Matched saline controls",size=7.8)
    panel_tag(f,6,293,"b","Remodeling calls by injury condition and time")
    note(f,502,293,"GSE269748    ·    vs naive",ha="right")
    sub=atlas[atlas.cohort=="GSE269748"].set_index("contrast_t1").loc[SEV]
    np.testing.assert_array_equal(sub[COLS].sum(axis=1),sub.n_practical_calls)
    rows=["24 h repetitive mild CHI","24 h contralateral CCI","24 h ipsilateral CCI",
          "24 h CCI + hemorrhagic shock","7 d CCI","6 mo CCI"]
    for j,(field,color,shape) in enumerate(zip(COLS,[BLUE,ORANGE,PURPLE,TEAL],SYMBOLS)):
        x=128+81*j
        b=f.add_axes(slot(f,x,150,65,110))
        lanes(b,6,rows if j==0 else None)
        b.set(xlim=(-220,4200),xticks=[0,2000,4000],xticklabels=["0","2k","4k"])
        note(f,x+32,272,TITLES[j],color,"center",7.6,True)
        for i,v in enumerate(sub[field]):
            b.plot([0,v],np.repeat(i,2),color=color,lw=1.2,alpha=.65)
        b.scatter(sub[field],range(6),c=color,s=16,marker=shape,zorder=3)
    note(f,480,272,"Total",INK,"center",8,True)
    for i,v in enumerate(sub.n_practical_calls):
        note(f,480,260-(i+.5)*110/6,f"{v:,.0f}",INK,"center",8,True)
    panel_tag(f,6,115,"c","Human–mouse overlap")
    note(f,20,98,"Shared gene symbols    ·    single-cell and nuclear data")
    items=[master["conserved"][k] for k in ["mouse_sc_sn","mouse_sc_sn_without_GSE269748"]]
    overlap=[item["n_overlap"] for item in items]
    assert overlap==[len(set(item["genes"])) for item in items]
    c=f.add_axes(slot(f,108,31,132,53))
    lanes(c,2,["With GSE269748","Without GSE269748"])
    c.set(xlim=(0,218),xticks=[0,50,100,150,200],xlabel="Shared remodeled genes")
    for i,v in enumerate(overlap):
        c.plot([0,v],np.repeat(i,2),color=TEAL,lw=1.4)
        c.scatter(v,i,c=TEAL,s=22,zorder=3)
        c.annotate(str(v),(v,i),xytext=(6,0),textcoords="offset points",va="center",fontsize=8,color=TEAL)
    human=master["bulk"]["GSE63808"]
    panel_tag(f,254,115,"d","Human bulk expression concordance")
    note(f,267,98,"GSE63808 hippocampus vs GSE209552 cortex")
    corr=f.add_axes(slot(f,364,31,132,53))
    lanes(corr,2,[f"Remodeled ({human['n_measured_practical']})",f"All shared ({human['n_common']:,})"])
    corr.set(xlim=(0,.65),xticks=[0,.2,.4,.6],xlabel="Across-gene Spearman ρ")
    for i,field in enumerate(["spearman_practical","spearman_all_common"]):
        v=human[field]
        corr.plot([0,v],np.repeat(i,2),color=BLUE,lw=1.4)
        corr.scatter(v,i,c=BLUE,s=22,zorder=3)
        corr.annotate(f"{v:.3f}",(v,i),xytext=(6,0),textcoords="offset points",va="center",fontsize=8,color=BLUE)
    print("Bulk",r.n_practical_shifted.tolist(),"overlap",overlap)
    return f


def interval(ax,row,metric):
    v=row["directional_auroc" if metric=="auroc" else metric]
    lo,hi=row[metric+"_95ci_low"],row[metric+"_95ci_high"]
    assert ax.get_xlim()[0]<lo<v<hi<ax.get_xlim()[1]
    return v,[[v-lo],[hi-v]]

def build_supp_fig5():
    meta=read(D/"v40_p2_2_benchmark_summary.json")
    src=T/"v40_Table3_Matched_Translational_Benchmark.csv"
    digest(src,meta["output_sha256"]["tables/"+src.name])
    bench=pd.read_csv(src)
    bench["code"]=bench.feature_set.str.split("_").str[0]
    pure,all11=sorted(meta["cv"],reverse=True)
    classifiers=["L2_LogReg","LR_LGBM_Blend_50_50","LightGBM"]
    clf_names=["L2 logistic","50/50 blend","LightGBM"]
    sets=["Static covariates","+ Static Yanai τ","+ Single-cell seismic","+ DE, hub & pathway",
          "+ edgeR dynamic τ","+ ChronoSpec","Full combined"]
    q=bench[bench.benchmark_subset.eq(all11)&bench.code.str.startswith("F")]
    assert len(q)==21 and q.n_targets.eq(2343).all() and q.n_positive_clinical.eq(503).all()
    assert q.n_paralog_families.eq(1294).all() and q.n_bootstrap.eq(1000).all()
    f=canvas(624)
    panel_tag(f,6,611,"a","Matched classifiers across all 11 indications")
    note(f,502,611,"2,343 targets   ·   503 positives   ·   1,294 families",ha="right")
    note(f,20,593,"AUPRC with 95% family bootstrap intervals")
    note(f,502,593,"Dashed lines    static covariates",ha="right")
    grid=GridSpec(1,5,figure=f,left=104/W,right=479/W,bottom=456/624,top=566/624,
                  width_ratios=[106,29,106,29,105],wspace=0)
    for j,clf in enumerate(classifiers):
        tint=[TEAL,BLUE,PURPLE][j]
        a=f.add_subplot(grid[2*j])
        lanes(a,7,sets if j==0 else None)
        a.set(xlim=(.215,.455),xticks=[.25,.30,.35,.40,.45])
        block=q[q.classifier==clf].sort_values("code").reset_index()
        assert block.code.tolist()==[f"F{i}" for i in range(7)]
        a.fill_between(a.get_xlim(),4.52,5.48,color=PALE,zorder=-1,lw=0)
        a.axvline(block.auprc[0],ls="--",lw=.7,color=MUTED)
        note(f,164+j*135,577,clf_names[j],tint,"center",8.6,True)
        for i,row in block.iterrows():
            v,err=interval(a,row,"auprc")
            a.errorbar(v,i,xerr=err,fmt="none",ecolor=tint,elinewidth=.9,capsize=1.9,capthick=.7)
            a.scatter(v,i,s=16,c=tint,marker=["o","s","D"][j],ec="white",lw=.35,zorder=4)
            note(f,236+j*134,566-(i+.5)*110/7,f"{v:.3f}",tint,"right",7.3,i==5)
    panel_tag(f,6,423,"b","Standalone L2 logistic models")
    badge(f,301,423,"CNS only",BLUE)
    badge(f,388,423,"All 11 indications",TEAL,"D")
    singles=bench[(bench.classifier==classifiers[0])&bench.code.str.startswith("S")]
    names=["Static Yanai τ","Single-cell seismic, baseline","Single-cell seismic, |change|",
           "Pseudobulk |log₂ fold change|","Pathway coupling","Network hub","edgeR |Δτ|",
           "ChronoSpec |Δτ|","Open Targets composite"]
    for j,(metric,title) in enumerate([("directional_auroc","AUROC"),("auprc","AUPRC")]):
        vals=singles.pivot(index="code",columns="benchmark_subset",values=metric).loc[:,[pure,all11]]
        order=vals.sort_values(all11,ascending=False)
        assert len(order)==9
        b=f.add_axes(slot(f,125+191*j,268,112,127))
        lanes(b,9,[names[int(code[1:])-1] for code in order.index])
        if j:
            # Both metrics share the AUROC sort, with the top score in bold.
            order=vals.reindex(roc_order)
            b.set_yticks(range(9),[""]*9)
        else:
            roc_order=order.index
        b.set(xlim=[(.32,.65),(.13,.28)][j],xticks=[[.35,.45,.55,.65],[.15,.20,.25]][j])
        note(f,179+191*j,405,title,INK,"center",8.6,True)
        for k,s in enumerate(["CNS","All 11"]):
            note(f,257+31*k+191*j,405,s,[BLUE,TEAL][k],"center",7.6,True)
        ranks=order.rank(ascending=False).astype(int)
        for i,(code,row) in enumerate(order.iterrows()):
            b.plot(row.to_numpy(),[i-.155,i+.155],c=GRID,lw=1.6)
            for k,(color,m) in enumerate([(BLUE,"o"),(TEAL,"D")]):
                b.scatter(row.iloc[k],i+(k-.5)*.31,s=16,c=color,marker=m,zorder=3)
                note(f,257+31*k+191*j,395-(i+.5)*127/9,
                     f"{row.iloc[k]:.3f}",color,"center",7.6,ranks.loc[code].iloc[k]==1)
    panel_tag(f,6,235,"c","Scalar specificity parity in pure CNS targets")
    note(f,502,235,"15 features   ·   4 cohorts   ·   common mask",ha="right")
    badge(f,21,217,"ChronoSpec (same inputs)",TEAL)
    badge(f,157,217,"edgeR dynamic τ",ORANGE,"s")
    note(f,502,217,"95% intervals   ·   paired bootstrap P",ha="right")
    panel_tag(f,6,108,"d","Scalar specificity parity across 11 indications")
    note(f,502,108,"15 matched features   ·   2,343 targets",ha="right")
    for j,subset in enumerate([pure,all11]):
        matched=pd.DataFrame(meta["cv"][subset]["matched_sensitivity"]).set_index("classifier")
        edge=bench[(bench.benchmark_subset==subset)&(bench.code=="F4")].set_index("classifier")
        assert matched.n_features.eq(15).all() and edge.n_features.eq(15).all()
        assert matched.feature_set.eq("M8_ChronoSpec_SameInputs").all()
        print(subset,matched[["paired_bootstrap_p_auroc_vs_F4","paired_bootstrap_p_auprc_vs_F4"]].to_numpy())
        for k,metric in enumerate(["auroc","auprc"]):
            y=140 if j==0 else 26
            x=88+215*k
            c=f.add_axes(slot(f,x,y,141,53))
            lanes(c,3,clf_names if not k else None)
            c.set(xlim=[(.515,.805),(.185,.475)][k],xticks=[[.55,.60,.65,.70,.75,.80],[.20,.25,.30,.35,.40,.45]][k])
            c.fill_between(c.get_xlim(),.5,1.5,color=PALE,zorder=-1,lw=0)
            note(f,x+69,y+62,["CNS only","All 11 indications"][j]+"    "+metric.upper(),INK,"center",8,True)
            for off,title,col in [(160,"Score",MUTED),(190,"P",MUTED)]:
                note(f,x+off,y+62,title,col,"center",7.6,True)
            for i,clf in enumerate(classifiers):
                for frame,dy,tint,m in [(matched,-.23,TEAL,"o"),(edge,.23,ORANGE,"s")]:
                    v,err=interval(c,frame.loc[clf],metric)
                    c.errorbar(v,i+dy,xerr=err,fmt="none",ecolor=tint,elinewidth=.9,capsize=1.9,capthick=.7)
                    c.scatter(v,i+dy,s=16,c=tint,marker=m,ec="white",lw=.35,zorder=4)
                    note(f,x+160,y+53-(i+.5+dy)*53/3,f"{v:.3f}",tint,"center",7.1)
                p=matched.loc[clf,"paired_bootstrap_p_"+metric+"_vs_F4"]
                note(f,x+190,y+53-(i+.5)*53/3,f"{p:.3f}",MUTED,"center",7.6)
    return f

def swarm(values,spacing,step):
    # Move coincident points only along the categorical axis, preserving the measured score.
    levels=[]
    for i,v in enumerate(values):
        used={levels[j] for j in range(i) if abs(values[j]-v)<spacing}
        level=next(k for k in [0,1,-1,2,-2,3,-3,4,-4] if k not in used)
        levels.append(level)
    return np.asarray(levels)*step

def build_supp_fig6():
    ledger=pd.read_csv(T/"v40_ClinicalTrials_Full_PRISMA_Ledger.csv").set_index("NCT_ID",verify_integrity=True)
    audit=pd.read_csv(T/"v40_ClinicalTrials_Target_Audit.csv").set_index("NCT_ID",verify_integrity=True)
    ex=pd.read_csv(T/"v40_Table1_Target_ChronoBBB_Exemplars.csv")
    status=ledger.v40_PRISMA_Disposition
    groups=[ledger[status.str.startswith(k)] for k in ["Descriptive","Excluded","Prospective","Evaluable"]]
    counts=list(map(len,groups))
    assert counts==[162,31,19,18] and sum(counts)==len(ledger)
    assert set(groups[3].index)==set(audit.index)
    score="v40_MinTau_WithHuman"
    fail="Scientific_Translational_Failure"
    np.testing.assert_array_equal(ledger.loc[audit.index,[score,fail]],audit[[score,fail]])
    for group in groups[2:]:
        observed=group[["v40_Murine_MinTau_0_21d_NBEB","v40_Human_Subacute_84_192h_Tau_NBEB"]]
        np.testing.assert_allclose(observed.min(axis=1),group[score])
    med=audit[score].median()
    low=audit[score]<med
    assert low.equals(audit[score+"_group"].eq("Low"))
    tests=[audit[low],audit[~low]]
    ct=[[int(g[fail].sum()),int(len(g)-g[fail].sum())] for g in tests]
    fisher=stats.fisher_exact(ct)[1]
    mwu=stats.mannwhitneyu(audit[audit[fail]==1][score],audit[audit[fail]==0][score],alternative="two-sided",method="asymptotic")[1]
    print("Clinical disposition",counts,"failure/nonfailure",ct,"MWU",mwu,"Fisher",fisher)
    f=canvas(703)
    panel_tag(f,6,690,"a","ClinicalTrials.gov screening disposition")
    note(f,502,690,f"PRISMA    ·    {len(ledger)} matched trials",ha="right")
    a=f.add_axes(slot(f,177,601,241,71))
    lanes(a,4,["Devices, rehabilitation or non-molecular","Non-ABI, duplicate or operational exclusion",
               "Censored ABI drug trials","Evaluable ABI drug trials"])
    a.set(xlim=(-4,170),xticks=[0,40,80,120,160])
    note(f,440,678,"Trials",INK,"center",8,True)
    note(f,482,678,"Share",INK,"center",8,True)
    for i,(n,col) in enumerate(zip(counts,[MUTED,PURPLE,BLUE,TEAL])):
        a.plot([0,n],np.repeat(i,2),lw=1.8,c=col)
        a.scatter(n,i,s=28,color=col,zorder=3)
        note(f,440,672-(i+.5)*71/4,str(n),col,"center",8,True)
        note(f,482,672-(i+.5)*71/4,f"{100*n/len(ledger):.1f}%",col,"center")
    panel_tag(f,6,570,"b","Evaluable ABI drug trials")
    note(f,20,554,f"n = 18  ·  MWU P = {mwu:.3f}  ·  Fisher P = {fisher:.2f}",MUTED,size=7.3)
    badge(f,20,540,"Failure",ORANGE,"D")
    badge(f,75,540,"No flagged failure",TEAL)
    b=f.add_axes(slot(f,90,444,154,84))
    lanes(b,2,[f"Low τ ({ct[0][0]}/{len(tests[0])})",f"High τ ({ct[1][0]}/{len(tests[1])})"])
    b.set(xlim=(.05,.85),xticks=[.2,.4,.6,.8],xlabel="Min specificity τ (mouse + human)")
    b.axvline(med,color=MUTED,lw=.65,ls="--")
    for i,g in enumerate(tests):
        vals=g[score].to_numpy()
        yy=i+swarm(vals,.018,.15)
        b.boxplot(vals,positions=[i],widths=.50,vert=False,manage_ticks=False,showfliers=False,
                  medianprops=dict(color=INK),boxprops=dict(color=GRID),whiskerprops=dict(color=GRID),capprops=dict(color=GRID))
        for k,m,col in [(1,"D",ORANGE),(0,"o",TEAL)]:
            take=g[fail].eq(k)
            b.scatter(vals[take],yy[take],s=18,c=col,marker=m,zorder=4)
    panel_tag(f,258,570,"c","Ongoing censored ABI trials")
    cens=groups[2]
    assert (cens[score]<cens["v40_Murine_Tau0_NBEB"]).all()
    prof=cens.groupby(["v40_Murine_Tau0_NBEB",score],as_index=False).agg(
        n_trials=("Primary_Target_or_Module","size"),
        target=("Primary_Target_or_Module","first"))
    note(f,272,554,f"n = {len(cens)}  ·  {len(prof)} modules  ·  all below y = x",MUTED,size=7.3)
    note(f,272,540,"Marker area  ∝  trial count (1–6)",MUTED,size=7.3)
    cs_ax=f.add_axes(slot(f,304,444,192,84))
    cs_ax.set(xlim=(.24,.96),ylim=(.02,.96),xticks=[.3,.5,.7,.9],yticks=[0,.3,.6,.9],
              xlabel="Baseline murine τ₀",ylabel="Min post-injury τ")
    cs_ax.grid(lw=.4,color=GRID)
    cs_ax.plot([.24,.96],[.24,.96],ls="--",c=MUTED,lw=.7,zorder=1)
    cs_ax.scatter(prof["v40_Murine_Tau0_NBEB"],prof[score],
                  s=18+16*(prof["n_trials"]-1),c=BLUE,alpha=.85,ec="white",lw=.6,zorder=4)
    for tgt,lbl,pos,coords,ha in [("EDNRB","EDNRB",(-8,-8),"offset points","right"),
                                  ("NR3C1","NR3C1",(8,1),"offset points","left")]:
        rr=prof[prof.target.eq(tgt)].iloc[0]
        cs_ax.annotate(lbl,(rr["v40_Murine_Tau0_NBEB"],rr[score]),xytext=pos,
                       textcoords=coords,fontsize=7.2,color=INK,ha=ha,va="center")
    rr=prof[prof.target.eq("SCN3A / SCN8A / SCN2A / SV2A")].iloc[0]
    cs_ax.plot([rr["v40_Murine_Tau0_NBEB"],.86],[rr[score]-.045,.15],c=MUTED,lw=.55,zorder=2)
    cs_ax.text(.95,.10,"SV2A/SCN (n=6)",fontsize=7.1,color=INK,ha="right",va="center")
    panel_tag(f,6,401,"d","Post-injury specificity and remodeling mechanisms")
    note(f,503,401,"17 targets    ·    28 contrasts",ha="right")
    genes="FOLH1 C3 TREM2 S1PR1 S1PR3 TNFRSF12A DAPP1 NLRP3 CSF1R CCR5 MMP9 EDNRB THRB PGRMC1 HDAC1 SV2A NFE2L2".split()
    # Collapse duplicate compounds only after checking agreement of all plotted quantities.
    idx=["cohort","region","contrast_t1","target_gene"]
    assert ex.groupby(idx)[["tau_t1","mechanism","practical_remodel_call"]].nunique(dropna=False).max().max()==1
    ex=ex.drop_duplicates(idx)
    assert len(ex)==28*17 and set(ex.target_gene)==set(genes)
    keys=[]
    titles=[]
    def block(cohort,region,name,contrasts,labels):
        for s,t in zip(contrasts,labels,strict=True):
            keys.append((cohort,region,s))
            titles.append(name+"   "+t)
    for i in [0,1]:
        for region in ["Cortex","Hippocampus"]:
            block(CNS[i],region,CNS[i]+" "+region.lower(),["24h_TBI","7d_TBI","21d_TBI"][:2+i],["24 h","7 d","21 d"][:2+i])
    block(CNS[2],"Cortex_SWI","GSE226207 cortex",["3d_SWI","5d_SWI"],["3 d","5 d"])
    block(CNS[3],"Cortex_Hippocampus_UpperQuad","GSE269748",SEV,
          ["mild CHI 24 h","contra. CCI 24 h","ipsi. CCI 24 h","CCI + shock 24 h","CCI 7 d","CCI 6 mo"])
    block(CNS[4],"Cortex","GSE277487 cortex",["6h_STBI","2d_STBI","4d_STBI"],["6 h","2 d","4 d"])
    block("GSE330624","Hippocampus","GSE330624 KA",["1t_KA","3m_KA"],["early","3 mo"])
    block("GSE167459","Brain_unspecified","GSE167459 sorted",["FPI"],["FPI"])
    block(CNS[5],"Cortex","GSE209552 human",["Hyperacute_4_9h","Acute_24_57h","Subacute_84_192h","TBI"],
          ["4–9 h","24–57 h","84–192 h","pooled"])
    def wide(field):
        return ex.pivot(index=idx[:3],columns="target_gene",values=field).loc[keys,genes].to_numpy()
    z=wide("tau_t1")
    calls=wide("practical_remodel_call")==True
    mech=wide("mechanism")
    assert np.isfinite(z).sum()==463 and set(mech[calls])==set(EVENTS)
    c=f.add_axes(slot(f,131,13,370,316))
    cmap=CM.with_extremes(bad="#D4D9DE")
    c.pcolormesh(np.ma.masked_invalid(z),cmap=cmap,vmin=0,vmax=1,linewidth=.42,edgecolors="white")
    c.set(xlim=(0,17),ylim=(28,0))
    c.set_yticks(np.arange(28)+.5,titles)
    c.set_xticks(np.arange(17)+.5,genes,rotation=90,ha="center",fontstyle="italic")
    c.tick_params(length=0,pad=3,labeltop=True,labelbottom=False)
    c.spines[:].set_visible(False)
    for t in c.get_yticklabels()[-4:]:
        t.set_color(TEAL)
        t.set_weight("bold")
    for y in [2,4,7,10,12,18,21,23,24]:
        c.axhline(y,lw=1.4,color="white")
    for j,event in enumerate(EVENTS):
        yy,xx=np.where(calls & (mech==event))
        c.scatter(xx+.5,yy+.5,s=16,marker=SYMBOLS[j],ec=INK,fc="white",lw=.65)
        badge(f,[173,255,335,432][j],383,TITLES[j],INK,SYMBOLS[j],False)
    note(f,20,383,"Practical calls",INK,bold=True)
    note(f,20,364,"τ",INK,bold=True)
    for i in range(100):
        f.add_artist(mpl.patches.Rectangle(((33+.85*i)/W,361/703),
                    .87/W,6/703,transform=f.transFigure,fc=CM(i/99),lw=0))
    for x,v in [(33,"0"),(75.5,"0.5"),(118,"1")]:
        note(f,x,354,v,MUTED,"center",7.5)
    badge(f,22,338,"Unobservable","#81919D","s")
    print("Exemplar matrix",z.shape,"missing",np.isnan(z).sum(),"calls",calls.sum())
    return f

def main():
    assert OUT.is_dir() and (ROOT/".gate_passed").is_file()
    canary_gate(lambda:pd.read_csv(ATLAS,nrows=1),"Cohort atlas")
    master=read(MASTER)
    digest(ATLAS,master["table_sha256"][ATLAS.name])
    atlas=pd.read_csv(ATLAS)
    for i,builder in enumerate([build_supp_fig1,build_supp_fig2,build_supp_fig3,
                                 build_supp_fig4,build_supp_fig5,build_supp_fig6],1):
        stem=STEMS[i-1]
        print(stem,flush=True)
        fig=builder(master,atlas) if i in (1,4) else builder()
        check_geometry(fig)
        for text in fig.findobj(Text):
            if text.get_visible():
                assert not re.search(r"_|\b(?:[MFS][0-9][a-z]?|H0[a-e]|v4\.1|v4\.0|v3\.2)\b",text.get_text())
        png,pdf=[OUT/(stem+ext) for ext in (".png",".pdf")]
        fig.savefig(png,dpi=600,pil_kwargs={"compress_level":3})
        fig.savefig(pdf,dpi=600,metadata={"Title":stem.replace("_"," ")})
        plt.close(fig)
        with Image.open(png) as im, fitz.open(pdf) as doc:
            assert abs(im.width-W*600/72)<1 and all(abs(d-600)<.01 for d in im.info["dpi"])
            assert len(doc)==1 and abs(doc[0].rect.width-W)<.001
            assert doc[0].get_fonts() and not doc[0].get_images()
            print("PNG",im.size,im.info["dpi"],"PDF width (mm)",doc[0].rect.width*25.4/72,"vector",flush=True)
            im.verify()

if __name__=="__main__":
    main()

