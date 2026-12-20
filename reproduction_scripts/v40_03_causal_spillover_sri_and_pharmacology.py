from gate import canary_gate
import os, time, json, hashlib, math
from concurrent.futures import ProcessPoolExecutor
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import v40_01_resweep_all_12_cohorts as sw
import chronospec as cs
import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats
assert cs.__version__ == "0.4.0"
if not __debug__:
    raise RuntimeError("Enable assertions")
D,T=sw.DATA,sw.TABLES
A,B,C,E,F,H=sw.SC
G=sw.FACS[0]
GLIA=["ASC","Resident_MG"]
TARGETS="FOLH1 C3 TREM2 S1PR1 S1PR3 TNFRSF12A DAPP1 NLRP3 CSF1R CCR5 MMP9 EDNRB THRB PGRMC1 HDAC1 SV2A NFE2L2".split()
SUMMARY=D/"v40_p2_3_loco_sri_bbb_summary.json"
FILES=[T/"v40_Spillover_Causal_LOCO_and_Human.csv",D/"v40_cns_spillover_trajectories.csv",
       T/"v40_Table2_Perturbation_SRI_Orthogonal.csv",T/"v40_Table1_Target_ChronoBBB_Exemplars.csv",
       T/"v40_TableS4_ChronoBBB_Sensitivity_Ledger.csv"]

# Conserved 1:1 Human-Mouse Target State & Synaptic Integrity Gene Sets (strictly disjoint from Spillover Flux source genes!)
REACTIVE_GLIAL_STATE_GENES = {
    "GFAP", "SERPINA3N", "SERPINA3", "VIM", "C3", "LCN2", "STAT1", "IRF7",
    "ISG15", "IFITM3", "B2M", "H2-D1", "HLA-A", "SPP1", "LGALS3", "CD68", "C1QA", "C1QB", "TYROBP",
}
NEURONAL_SYNAPTIC_GENES = {
    "SNAP25", "SYT1", "SLC17A7", "GRIN2B", "GRIN2A", "CAMK2A", "STMN2", "DLG4", "SYN1", "GABRA1", "SLC12A5",
}

STRATUM_TO_HOURS = {
    "0h_Sham": 0.0,
    "0h_Sham21d": 0.0,
    "0h_Intact": 0.0,
    "0h_Ctrl": 0.0,
    "0h_Naive": 0.0,
    "6h_STBI": 6.0,
    "24h_TBI": 24.0,
    "2d_STBI": 48.0,
    "3d_SWI": 72.0,
    "4d_STBI": 96.0,
    "5d_SWI": 120.0,
    "7d_TBI": 168.0,
    "7d_CCI": 168.0,
    "21d_TBI": 504.0,
    "6mo_CCI": 4320.0,
    "24h_CCI_Ipsi": 24.0,
}


def compute_cohort_spillover_trajectory(pb: ad.AnnData, cohort_name: str, region_filter: str | None = None, target_lineage: str = "ASC") -> list[dict]:
    """Compute disjoint cross-lineage de-specialization spillover flux F_j(t) and target reactive state x_j(t)."""
    sub_pb = pb
    if region_filter is not None and "region" in sub_pb.obs.columns:
        sub_pb = sub_pb[sub_pb.obs["region"] == region_filter]

    strata_all = list(pb.uns["chronospec"]["strata"])
    tau_mat = pd.DataFrame(pb.varm["chronospec_tau_macro"], index=[g.upper() for g in pb.var_names], columns=strata_all).groupby(level=0).mean()

    if region_filter is not None:
        rel_strata = [s for s in strata_all if s.startswith(f"{region_filter}|") and s.split("|", 1)[1] in STRATUM_TO_HOURS]
        base_col = next((s for s in rel_strata if STRATUM_TO_HOURS[s.split("|", 1)[1]] == 0.0), None)
    else:
        rel_strata = [s for s in strata_all if s in STRATUM_TO_HOURS]
        base_col = next((s for s in rel_strata if STRATUM_TO_HOURS[s] == 0.0), None)

    if base_col is None or len(rel_strata) < 3:
        return []

    # Collapse raw counts to uppercase gene symbols per (stratum, lineage)
    X_raw = np.asarray(sub_pb.layers["counts"], dtype=np.int64)
    up_genes = np.array([g.upper() for g in sub_pb.var_names])
    uniq_g, inv_g = np.unique(up_genes, return_inverse=True)

    # Identify baseline lineage dominance s_g != target_lineage & tau_0 >= 0.55 & strictly outside REACTIVE_GLIAL_STATE_GENES
    obs_sub = sub_pb.obs
    assert obs_sub.donor.notna().all()
    phase_col = "nat_phase" if "nat_phase" in obs_sub.columns else "time"
    base_phase = base_col.split("|", 1)[1] if "|" in base_col else base_col

    lins = sorted(obs_sub["lineage"].unique())
    if target_lineage not in lins:
        return []
    t_lin_idx = lins.index(target_lineage)

    def _get_lin_cpm(phase_val: str) -> np.ndarray:
        mat_kl = np.zeros((len(lins), len(uniq_g)), dtype=float)
        phase = obs_sub[obs_sub[phase_col] == phase_val]
        eligible = sw.active(phase)
        assert {target_lineage, "NEU"} <= set(eligible)
        for li, l in enumerate(lins):
            if l not in eligible:
                continue
            m = (obs_sub[phase_col].astype(str).to_numpy() == phase_val) & (obs_sub["lineage"].astype(str).to_numpy() == l)
            if np.any(m):
                raw_sum = X_raw[m].sum(axis=0)
                g_sum = np.bincount(inv_g, weights=raw_sum, minlength=len(uniq_g))
                mat_kl[li] = g_sum / max(g_sum.sum(), 1.0) * 1e6
        return mat_kl

    cpm_base = _get_lin_cpm(base_phase)
    dom_base = np.argmax(cpm_base, axis=0)
    tau0_vec = tau_mat[base_col].reindex(uniq_g).to_numpy()

    disjoint_source_mask = (
        np.isfinite(tau0_vec)
        & (tau0_vec >= 0.55)
        & (dom_base != t_lin_idx)
        & np.array([g not in REACTIVE_GLIAL_STATE_GENES and g not in NEURONAL_SYNAPTIC_GENES for g in uniq_g])
    )
    reactive_mask = np.array([g in REACTIVE_GLIAL_STATE_GENES for g in uniq_g])
    synaptic_mask = np.array([g in NEURONAL_SYNAPTIC_GENES for g in uniq_g])

    base_reactive_log = np.log1p(cpm_base[t_lin_idx, reactive_mask]).mean()
    neu_idx = lins.index("NEU") if "NEU" in lins else t_lin_idx
    base_syn_log = np.log1p(cpm_base[neu_idx, synaptic_mask]).mean()

    traj_rows = []
    for st in sorted(rel_strata, key=lambda s: STRATUM_TO_HOURS[s.split("|", 1)[1] if "|" in s else s]):
        ph = st.split("|", 1)[1] if "|" in st else st
        hrs = STRATUM_TO_HOURS[ph]
        cpm_t = _get_lin_cpm(ph)
        tau_t = tau_mat[st].reindex(uniq_g).to_numpy()

        # Target lineage fractional expression share p_{g,j}(t)
        tot_cpm_t = np.maximum(cpm_t.sum(axis=0), 1e-6)
        p_gj = cpm_t[t_lin_idx] / tot_cpm_t

        valid_src = disjoint_source_mask & np.isfinite(tau_t)
        assert valid_src.any() and not (valid_src & (reactive_mask | synaptic_mask)).any()
        despec_drop = np.maximum(0.0, tau0_vec[valid_src] - tau_t[valid_src])
        # Scale spillover flux to unit-comparable magnitude (x 25)
        flux_val = float(np.mean(despec_drop * p_gj[valid_src]) * 25.0)

        # Target reactive state shift above 0h Sham baseline (non-negative state excursion)
        react_cur = float(np.log1p(cpm_t[t_lin_idx, reactive_mask]).mean())
        state_exc = max(0.0, react_cur - float(base_reactive_log))

        syn_cur = float(np.log1p(cpm_t[neu_idx, synaptic_mask]).mean())
        syn_shift = syn_cur - float(base_syn_log)

        traj_rows.append({
            "cohort": f"{cohort_name}_{region_filter}" if region_filter else cohort_name,
            "target_lineage": target_lineage,
            "stratum": st,
            "time_hours": hrs,
            "n_disjoint_source_genes": int(valid_src.sum()),
            "spillover_flux": flux_val,
            "target_state": state_exc,
            "neuronal_synaptic_shift": syn_shift,
        })
    return traj_rows



def replication(pb_h,df_feat):
    obs = pb_h.obs.copy()
    X = np.asarray(pb_h.layers["counts"], dtype=float)
    g2i = {g.upper(): i for i, g in enumerate(pb_h.var_names)}

    r_idx = [g2i[g] for g in sorted(REACTIVE_GLIAL_STATE_GENES) if g in g2i]
    s_idx = [g2i[g] for g in sorted(NEURONAL_SYNAPTIC_GENES) if g in g2i]
    isg_genes = ["STAT1", "IRF7", "ISG15", "IFITM3", "B2M", "HLA-A", "HLA-B", "HLA-C", "GBP2", "IFI44L", "MX1", "OAS1"]
    isg_idx = [g2i[g] for g in isg_genes if g in g2i]

    # Collapse strictly to unique human donor_id x lineage (summing paired 501F+501T and 529F+529T raw UMI counts!)
    donor_records = []
    for donor_id, d_sub in obs.groupby("donor",observed=True):
        assert d_sub.hours_post_injury.nunique()==1 and d_sub.condition.nunique()==1
        hrs = float(d_sub["hours_post_injury"].iloc[0])
        cond = str(d_sub["condition"].iloc[0])
        pbin = str(d_sub["phase_bin"].iloc[0])
        n_libs = int(d_sub["gsm"].nunique())

        # Glial (ASC + Resident_MG) reactive/ISG score & Neuronal synaptic score for this unique human subject
        m_glia = d_sub["lineage"].isin(["ASC", "Resident_MG"]).to_numpy()
        m_neu = (d_sub["lineage"] == "NEU").to_numpy()
        m_odc = (d_sub["lineage"] == "ODC").to_numpy()

        idx_rows = [obs.index.get_loc(ix) for ix in d_sub.index]
        X_d = X[idx_rows]

        glia_umi = X_d[m_glia].sum(axis=0) if np.any(m_glia) else np.zeros(X.shape[1])
        neu_umi = X_d[m_neu].sum(axis=0) if np.any(m_neu) else np.zeros(X.shape[1])
        odc_umi = X_d[m_odc].sum(axis=0) if np.any(m_odc) else np.zeros(X.shape[1])

        glia_cpm = glia_umi / max(glia_umi.sum(), 1.0) * 1e6
        neu_cpm = neu_umi / max(neu_umi.sum(), 1.0) * 1e6
        odc_cpm = odc_umi / max(odc_umi.sum(), 1.0) * 1e6

        # Ectopic neuronal expression of reactive glial/immune genes (cross-lineage spillover inside human neurons!)
        ectopic_neu_isg = float(np.log1p(neu_cpm[isg_idx]).mean()) if np.any(m_neu) else np.nan
        glial_reactive = float(np.log1p(glia_cpm[r_idx]).mean()) if np.any(m_glia) else np.nan
        glial_isg = float(np.log1p(glia_cpm[isg_idx]).mean()) if np.any(m_glia) else np.nan
        neu_synaptic = float(np.log1p(neu_cpm[s_idx]).mean()) if np.any(m_neu) else np.nan
        odc_folh1_logcpm = float(np.log1p(odc_cpm[g2i["FOLH1"]])) if ("FOLH1" in g2i and np.any(m_odc)) else np.nan

        donor_records.append({
            "donor_id": donor_id,
            "n_paired_libraries": n_libs,
            "condition": cond,
            "phase_bin": pbin,
            "hours_post_injury": hrs,
            "log1p_hours": float(np.log1p(hrs)),
            "total_parenchymal_nuclei": int(d_sub["n_cells"].sum()),
            "glial_reactive_score": glial_reactive,
            "glial_isg_mhc1_score": glial_isg,
            "ectopic_neuronal_isg_spillover": ectopic_neu_isg,
            "neuronal_synaptic_score": neu_synaptic,
            "odc_folh1_log1pcpm": odc_folh1_logcpm,
        })

    df_d = pd.DataFrame(donor_records).sort_values("hours_post_injury").reset_index(drop=True)

    assert len(df_d)==15 and df_d.n_paired_libraries.sum()==17 and not df_d.isna().any().any()
    rows=[]
    for k in df_d.columns[-5:]:
        rows.append(test(H,k,df_d.hours_post_injury,df_d[k]))
    rows.append(test(H,"ectopic_vs_reactive",df_d.ectopic_neuronal_isg_spillover,df_d.glial_reactive_score))
    ad63,_,_=sw.load_input("GSE63808")
    X63=ad63.X.astype(float)
    assert np.isfinite(X63).all() and ad63.obs.gsm.nunique()==len(X63)==129
    Z63 = (X63 - X63.mean(axis=0, keepdims=True)) / np.maximum(X63.std(axis=0, keepdims=True), 1e-6)
    g63 = [g.upper() for g in ad63.var_names]
    g2i = {g: i for i, g in enumerate(g63)}

    # Strictly disjoint gene sets in N=129 human hippocampi:
    # Top 60 measured despecialized genes, excluding synaptic genes.
    cand_despec = df_feat[
        (df_feat["cs_mean_tau0"] >= 0.65)
        & (df_feat["cs_mean_delta_tau"] <= -0.20)
        & (~df_feat.index.isin(NEURONAL_SYNAPTIC_GENES))
    ].sort_values("cs_mean_delta_tau")
    despec_genes_63 = [g for g in cand_despec.index if g in g2i][:60]
    syn_genes_63 = [g for g in sorted(NEURONAL_SYNAPTIC_GENES) if g in g2i]
    assert len(set(despec_genes_63).intersection(set(syn_genes_63))) == 0

    spillover_z_129 = Z63[:, [g2i[g] for g in despec_genes_63]].mean(axis=1)
    synaptic_z_129 = Z63[:, [g2i[g] for g in syn_genes_63]].mean(axis=1)
    reactive_z_129 = Z63[:, [g2i[g] for g in sorted(REACTIVE_GLIAL_STATE_GENES) if g in g2i]].mean(axis=1)


    for method in ("pearson","spearman"):
        rows.append(test("GSE63808","spillover_vs_synaptic",spillover_z_129,synaptic_z_129,method))
    rows.append(test("GSE63808","reactive_vs_synaptic",reactive_z_129,synaptic_z_129,"pearson"))
    return rows,dict(donors=df_d.to_dict("records"),bulk_source=despec_genes_63,bulk_synaptic=syn_genes_63,
        hippocampus=pd.DataFrame(dict(gsm=ad63.obs.gsm,spillover=spillover_z_129,synaptic=synaptic_z_129)).to_dict("records"))

def test(cohort,metric,x,y,method="spearman"):
    assert len(x)==len(y) and np.isfinite([x,y]).all()
    r,p=(stats.spearmanr if method=="spearman" else stats.pearsonr)(x,y)
    assert np.isfinite([r,p]).all()
    return dict(cohort=cohort,metric=metric,method=method,n=len(x),estimate=r,p=p)

def facs(c):
    a,groups,_=sw.load_input(c)
    out={}
    for reg,i in groups.items():
        if c==B and reg!="Cortex":
            continue
        col,base,_=sw.PLAN[c][0]
        post="FPI" if c==G else "7d_TBI"
        o=a.obs.iloc[i]
        o=o[o.lineage.isin(GLIA)&o[col].isin([base,post])]
        if c==G:
            o=o.drop(columns="n_cells")
        obj=ad.AnnData(X=a.layers["counts"][a.obs.index.get_indexer(o.index)],obs=o.copy(),var=a.var)
        m=cs.tl.specificity(obj,stratum_cols=[col],min_lineages_present=2,reference_stratum=base,inplace=False,**sw.PARAM)["tau_macro"]
        m=m.groupby(m.index.str.upper()).mean()
        out[c+"_"+reg]=pd.DataFrame(dict(tau0=m[base],tau7d=m[post],delta=m[post]-m[base]))
    return out

def loco(df,lin,causal):
    sub=df.copy() if lin=="Pooled" else df[df.target_lineage==lin].copy()
    if lin=="Pooled":
        sub["cohort"]+="_"+sub.target_lineage
    sub=sub.sort_values(["cohort","time_hours"])
    assert not sub.duplicated(["cohort","time_hours"]).any()
    res=cs.tl.fit_spillover_state_space_loco(sub,anchor_first_post=True,causal_flux=causal)
    post=sub[sub.time_hours>0]
    held=post[post.duplicated("cohort")]
    y=held.target_state.to_numpy()
    rows=[]
    for k in ["M0","M1","M2"]:
        r=res[k]
        err=np.square(y-r["LOCO_predictions"])
        rmse=float(np.sqrt(err.mean()))
        r2=1-err.sum()/np.square(y-y.mean()).sum()
        assert round(rmse,5)==r["LOCO_RMSE"] and round(float(r2),4)==r["LOCO_R2"]
        rows.append(dict(cohort="LOCO",target_lineage=lin,causal_flux=causal,model=k,n=len(y),
            LOCO_RMSE=rmse,LOCO_R2=r2,AICc=r["AICc"],winner=res["winner_by_LOCO_RMSE"],
            package_LOCO_RMSE=r["LOCO_RMSE"]))
    res["evaluated"]=held[["cohort","time_hours","target_state"]].to_dict("records")
    return rows,res

def simulate_placebo_null_bias_audit(n_trials: int = 800) -> dict:
    """Empirical Gate G3 calibration (Fig. 5a): compare naive shared-Vehicle SRI vs Split-Vehicle SRI_perp under inert placebo."""
    rng = np.random.default_rng(202607)
    p_dim = 80
    true_inj = np.linspace(0.35, 1.65, p_dim)
    naive_vals, split_vals = [], []

    for t in range(n_trials):
        X_sham = rng.normal(0.0, 1.0, size=(4, p_dim))
        X_veh = true_inj + rng.normal(0.0, 1.0, size=(4, p_dim))
        X_placebo = true_inj + rng.normal(0.0, 1.0, size=(4, p_dim))  # True drug effect == 0!

        # Naive unsplit shared-Vehicle inner product: shares X_veh between injury axis and reversal vector
        a_naive = X_veh.mean(0) - X_sham.mean(0)
        r_naive = X_veh.mean(0) - X_placebo.mean(0)
        naive_vals.append(float((a_naive @ r_naive) / max(np.linalg.norm(a_naive), 1e-12)))

        res = cs.tl.sri_orthogonal(X_sham, X_veh, X_placebo, n_permutations=0, seed=t)
        split_vals.append(float(res["sri_perp"]))

    naive_arr = np.asarray(naive_vals)
    split_arr = np.asarray(split_vals)
    t_naive = stats.ttest_1samp(naive_arr, 0.0)
    t_split = stats.ttest_1samp(split_arr, 0.0)


    return {key:dict(n_trials=n_trials,seed=202607,mean=x.mean(),SD=x.std(ddof=1),t=t.statistic,
                     P=t.pvalue,positive_fraction=(x>0).mean())
            for key,x,t in [("naive",naive_arr,t_naive),("sri_perp",split_arr,t_split)]}

def perturb(c):
    a=ad.read_h5ad(D/(c+"_pseudobulk.h5ad"))
    o=a.obs.copy()
    o["nat_phase"]=o.time.astype(str)+"_"+o.condition.astype(str)
    a.obs=o
    sw.markers(a,c,sw.regions(c,o))
    X=a.layers["counts"]
    assert np.issubdtype(X.dtype,np.integer) and X.min()>=0 and o.donor.notna().all()
    np.testing.assert_array_equal(X.sum(1),o.library_size)
    if c==A:
        assert a.n_vars==34744
        o=o[o.surgical_batch=="24h"]
    if c==B:
        assert set(o[o.condition=="Sham"].time)=={"21d"}
    sh,veh,drug,times={A:("Sham","TBI","HN",["24h"]),B:("Sham","TBI","T4",["24h","7d","21d"]),
                       C:("Intact","SWI_CTRL","INH",["3d","5d"])}[c]
    rows=[]
    for region,g in o.groupby("region",observed=True):
        for t in times:
            arms=[g[(g.condition==k)&(g.time==("0h" if k==sh and c!=B else t))] for k in (sh,veh,drug)]
            assert not set(arms[1].donor)&set(arms[2].donor)
            for lin in ["Resident_MG","ASC","ODC","OPC","NEU","VASC","Whole_tissue"]+(["Infiltrating_MonoMac"] if c==C else []):
                arr=[]
                for arm in arms:
                    keep=sw.active(arm)
                    take=arm[arm.lineage.isin(keep) & ((lin=="Whole_tissue")|(arm.lineage==lin))]
                    raw=[X[a.obs.index.get_indexer(d.index)].sum(0) for _,d in take.groupby("donor",observed=True)]
                    z=np.asarray(raw,float).reshape(-1,a.n_vars)
                    arr.append(np.log1p(z/z.sum(1,keepdims=True)*1e4))
                s,v,d=arr
                top=np.argsort(s.mean(0))[-200:] if len(s) else slice(None)
                r=cs.tl.sri_orthogonal(s[:,top] if len(s) else None,v[:,top],d[:,top],seed=42)
                if r["status"]=="OK":
                    n=math.comb(len(v)+len(d),len(v))
                    assert n<=2000 and r["p_min_achievable_twosided"]==1/n and r["underpowered_exact_flag"]==(1/n>.05)
                    assert 1/n<=r["p_perm_twosided"]<=1 and abs(r["p_perm_twosided"]*n-round(r["p_perm_twosided"]*n))<1e-10
                    assert np.isfinite(r["sri_perp"]) and 0<r["shrinkage_lambda"]<=1
                else:
                    assert r["status"]==("NA_MISSING_CONTEMPORANEOUS_SHAM" if not len(s) else "NA_INSUFFICIENT_REPLICATES")
                    assert np.isnan(r["sri_perp"]) and np.isnan(r["p_perm_twosided"])
                    r.pop("p_min_achievable",None)
                rows.append(dict(dataset=c,region=region,time=t,intervention=drug,lineage=lin,
                    sham_anchor=sh+("_0h" if c==C else "_"+t) if len(s) else "missing",
                    **{**r,"n_sham":len(s),"n_veh":len(v),"n_drug":len(d)}))
    return rows

def ledger(features):
    b=pd.read_csv(D/"chronobbb_pubchem_compound_audit.csv").set_index("pubchem_cid")
    assert len(b)==14 and b.index.is_unique
    b.loc[10130754,["chronobbb_delivery_regime","note"]]=[
        "Intact-BBB impermeable. Requires <24h acute BBB-breach window or delivery modification",
        "Hydrophilic di-acid phosphonate GCPII inhibitor. Ester prodrugs JHU-2545 / tris-POC-2-PMPA or dendrimer conjugate D-2PMPA"]
    b.loc[10198171,["compound","chronobbb_delivery_regime","note"]]=[
        "2-MPPA (oral thiol analog, NOT a 2-PMPA prodrug)","Oral thiol GCPII inhibitor",
        "Discontinued due to primate immunotoxicity. Distinct from 2-PMPA ester prodrugs."]
    b.loc[16130933,"chronobbb_delivery_regime"]="Peptide Agonist (MW 1821 Da, TPSA 696) — Vascular/Endothelial Lumen or Acute BBB-Breach Accessible"
    b.loc[54675783,"chronobbb_delivery_regime"]="Known BBB-Penetrant Tetracycline (Passive Wager MPO Exception: MW 458, TPSA 165, HBD 5; Empirically CNS-Penetrant)"
    b.loc[54675783,"note"]="Complement Wager CNS MPO with empirical Kp,uu and transport data."
    assert "JHU-2545" not in b.loc[[16130933,54675783]].to_csv()
    z=features.loc[b.target_gene].filter(regex=r"^cs_.*__").reset_index(drop=True)
    z.index=b.index
    base=[k for k in z if k.split("__")[1].startswith("0h_") or k.endswith("_Sham")]
    post=z.drop(columns=base)
    assert len(base)==10 and len(post.columns)==25,post.columns
    b["tau0_median"]=z[base].median(axis=1)
    for name in ["median","min","max"]:
        b["tau_post_"+name]=post.agg(name,axis=1)
    b["n_post_observed"]=post.count(axis=1)
    for k,col in zip(["human_subacute_tau","mean_delta_tau","max_d_js"],["cs_human_tau_subacute","cs_mean_delta_tau","cs_max_d_js"]):
        b[k]=features.loc[b.target_gene,col].to_numpy()
    for k in ("min","max"):
        np.testing.assert_allclose(b["tau_post_"+k],features.loc[b.target_gene,"cs_"+k+"_tau_injury"])
    lo,hi,mid,mpo=[b[k].to_numpy() for k in ["tau_post_min","tau_post_max","tau_post_median","cns_mpo_score_6"]]
    assert np.isfinite([lo,hi,mid,mpo]).all()
    q=cs.tl.chronobbb_sensitivity(lo,hi,mpo)
    b["quad_at_median"]=cs.tl.chronobbb_sensitivity(mid,mid,mpo)["at_min"]
    for col,key in zip(["quad_at_min","quad_at_max","stable_quadrant","partition_sensitive_flag"],q):
        b[col]=q[key]
    for r in b.itertuples():
        for which in ("min","max","median"):
            tau=getattr(r,"tau_post_"+which)
            m=r.cns_mpo_score_6
            expect="Q1" if tau>=.6 and m>=3.3 else "Q2" if tau>=.6 and m<3 else "Q4" if tau<.35 and m>=3.3 else "Q3"
            assert getattr(r,"quad_at_"+which)==expect
        assert r.partition_sensitive_flag==(r.quad_at_min!=r.quad_at_max)
        assert r.stable_quadrant==("NA" if r.partition_sensitive_flag else r.quad_at_min)
    return b.reset_index(),base,list(post)

def exemplars(a,c,groups,cat):
    rows=[]
    for key,v in a.uns["chronospec"]["longitudinal"].items():
        s,t=key.split("->")
        region=s.split("|")[0] if "|" in s else next(iter(groups))
        lo,hi=s.split("|")[-1],t.split("|")[-1]
        lookup=cat[(cat.cohort==c)&(cat.region==region)&(cat.contrast_t0==lo)&(cat.contrast_t1==hi)].set_index("gene")
        for j in np.flatnonzero(a.var_names.str.upper().isin(TARGETS)):
            gene=a.var_names[j]
            r=dict(target_gene=gene.upper(),gene=gene,species="Human" if c==H else "Mouse",
                   cohort=c,region=region,contrast_t0=lo,contrast_t1=hi,in_catalog=gene in lookup.index)
            if np.isfinite(v["tau_t0"][j]):
                for k in ["tau_t0","tau_t1","delta_tau","mechanism","qval_vector_remodel","practical_remodel_call","d_js"]:
                    r[k]=v[k][j]
                    if r["in_catalog"]:
                        assert r[k]==lookup.loc[gene,k],(c,gene,k,r[k],lookup.loc[gene,k])
                assert r["mechanism"] in sw.MECH and 0<=r["qval_vector_remodel"]<=1
                assert abs(r["tau_t1"]-r["tau_t0"]-r["delta_tau"])<1e-12
                r["status"]="observed"
            else:
                r["status"]="unobservable"
            rows.append(r)
    return rows

def save(frames,summary):
    stats_df,traj,sri,table,b=frames
    # Check every missing field against its analytic reason, before serialization.
    is_fit=stats_df.cohort.eq("LOCO")
    assert is_fit.sum()==18 and len(stats_df)==39
    for k in stats_df:
        missing = (is_fit | stats_df.method.eq("concordance") if k=="p" else
                   is_fit if k in ("method","metric","estimate") else
                   False if k in ("cohort","n") else ~is_fit)
        assert (stats_df[k].isna()==missing).all(),k
    for k in sri:
        missing=sri.status.ne("OK") if k in ("sri_perp","p_perm_twosided","p_min_achievable_twosided","total_donor_combinations","shrinkage_lambda") else False
        assert (sri[k].isna()==missing).all(),k
    for k in table:
        missing=(table.status.eq("unobservable") if k in table.columns[8:15] else
                 table.compound_status.ne("audited") if k in table.columns[16:23] else False)
        assert (table[k].isna()==missing).all(),k
    for k in b:
        assert (b[k].isna()==(b.target_gene.isin(["CCR5","MMP9"]) if k=="human_subacute_tau" else False)).all(),k
    assert not traj.isna().any().any()
    for f,x in zip(FILES,frames):
        assert len(x) and not np.isinf(x.select_dtypes("number")).any().any()
        x.to_csv(f,index=False,na_rep="NA",encoding="utf-8")
        y=pd.read_csv(f,keep_default_na=False,float_precision="round_trip")
        assert y.shape==x.shape and not y.isin(["","nan","NaN","None"]).any().any()
        assert not y.astype(str).apply(lambda s:s.str.contains("�",regex=False)).any().any()
        for k in x.select_dtypes("number"):
            ok=x[k].notna()
            np.testing.assert_array_equal(pd.to_numeric(y.loc[ok,k]) if not x[k].isna().any() else y.loc[ok,k].astype(float),x.loc[ok,k])
    summary["sha256"]={f.name:sw.sha(f) for f in FILES}
    SUMMARY.write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item()),encoding="utf8")
    assert json.loads(SUMMARY.read_text(encoding="utf8"))["sha256"]==summary["sha256"]

def records(x):
    return x.astype(object).where(x.notna(),None).to_dict("records")

def main():
    start=time.perf_counter()
    def preflight():
        assert (sw.ROOT/".gate_passed").exists()
        assert all(sw.FILES[c].is_file() for c in (*sw.SC,*sw.FACS,"GSE63808"))
        assert cs.tl.sri_orthogonal(None,None,None)["status"]=="NA_MISSING_CONTEMPORANEOUS_SHAM"
        assert len(pd.read_csv(D/"chronobbb_pubchem_compound_audit.csv"))==14
        return True
    canary_gate(preflight,"P2-3 offline inputs and missing sham")
    with ProcessPoolExecutor(max_workers=5) as pool:
        sri_jobs=[pool.submit(perturb,c) for c in [A,B,C]]
        placebo=pool.submit(simulate_placebo_null_bias_audit,800)
        facs_jobs=[pool.submit(facs,c) for c in [G,A,B]]
        feat=pd.read_csv(D/"v40_multicohort_cns_gene_features.csv",index_col=0,float_precision="round_trip",keep_default_na=False,na_values=[""])
        b,base,posts=ledger(feat)
        print(b[["compound","tau_post_median","quad_at_median","quad_at_min","quad_at_max","partition_sensitive_flag"]].to_string(index=False),flush=True)
        cat=pd.read_csv(T/sw.CAT,float_precision="round_trip")
        cat=cat[cat.gene_upper.isin(TARGETS)]
        tr,ex=[],[]
        for c in (*sw.SC,sw.FACS[1],G):
            a,groups,_=sw.load_input(c)
            meta=a.uns["chronospec"]
            assert meta["version"]=="0.4.0" and hashlib.sha256(a.layers["counts"].tobytes()).hexdigest()[:16]==meta["counts_sha256_prefix"]
            ex.extend(exemplars(a,c,groups,cat))
            if c in sw.SC[:-1]:
                for reg in groups:
                    for lin in GLIA:
                        tr.extend(compute_cohort_spillover_trajectory(a,c+"_CCI" if c==E else c,reg if len(groups)>1 else None,lin))
            if c==F:
                traj=pd.DataFrame(tr)
                assert traj.cohort.nunique()==7 and len(traj)==50 and not traj.isna().any().any()
                jobs={(l,f):pool.submit(loco,traj,l,f) for l in ["Pooled",*GLIA] for f in [True,False]}
            if c==H:
                extra,human=replication(a,feat)
            del a
        table=pd.DataFrame(ex)
        assert set(table.target_gene)==set(TARGETS)
        table=table.merge(b[["target_gene","compound","pubchem_cid","cns_mpo_score_6","tau_post_median","quad_at_median","stable_quadrant","partition_sensitive_flag"]],on="target_gene",how="left")
        table["pubchem_cid"]=table.pubchem_cid.astype("Int64")
        table["compound_status"]=np.where(table.compound.isna(),"no_audited_compound","audited")
        refs,one,two=[j.result() for j in facs_jobs]
        ref=next(iter(refs.values()))
        for key,m in {**one,**two}.items():
            for col in m:
                pair=pd.concat([ref[col],m[col]],axis=1).dropna()
                extra.append(test(G,key+"_"+col,pair.iloc[:,0],pair.iloc[:,1]))
            act=pair[pair.abs().min(axis=1)>=.15]
            if len(act):
                extra.append(dict(cohort=G,metric=key+"_active_direction",method="concordance",n=len(act),
                                  estimate=(np.sign(act.iloc[:,0])==np.sign(act.iloc[:,1])).mean()))
        sri=pd.DataFrame([r for j in sri_jobs for r in j.result()])
        assert len(sri)==72 and len(sri[(sri.dataset==B)&(sri.time!="21d")&(sri.status=="NA_MISSING_CONTEMPORANEOUS_SHAM")])==28
        print(sri[sri.status=="OK"].to_csv(index=False),sri.status.value_counts(),flush=True)
        results={}
        rows=[]
        for (lin,causal),job in jobs.items():
            scores,res=job.result()
            rows.extend(scores)
            results[f"{lin}_{causal}"]=res
        null=placebo.result()
    stats_df=pd.DataFrame(rows+extra)
    print(stats_df.to_csv(index=False,na_rep="NA"),null,flush=True)
    ns=int(b.partition_sensitive_flag.sum())
    summary=dict(version=cs.__version__,anchor_first_post=True,fold_unit="dataset-region, also split by lineage for pooled curves",
        loco=rows,models=results,replication=extra,human=human,placebo_calibration=null,
        sri_method="Donor log1p(CP10k), top 200 sham-only genes per contrast. Whole tissue pools all active macro lineages. SWI uses all 0h intact donors.",
        sri=records(sri),n_stable=len(b)-ns,n_sensitive=ns,baseline_columns=base,post_columns=posts,
        chronobbb=records(b),notes=["Table 1 uses joint longitudinal estimates, S4 uses P2-2 static estimates. NA indicates unobservable, no audited drug, unstable quadrant or inapplicable.",
        "GSE167459 donor IDs disjoint across lineages. Descriptive only. GSE209552 lobe imbalance. GSE269748 phase-specific MG purity warnings.",
        "User-provided medicinal chemistry corrections, no new external verification. MPO quadrants are descriptive.",
        "Zero P values from scipy t or correlation tests reflect numerical underflow. Permutation P values use exact enumeration.",
        "GSE330624 1t_KA has weak marker separation. CCR5 and MMP9 lack observable static human subacute tau."],seconds=time.perf_counter()-start)
    save([stats_df,traj,sri,table,b],summary)
    print("Verified",list(map(len,[stats_df,traj,sri,table,b])),"stable",len(b)-ns,"sensitive",ns,time.perf_counter()-start)

if __name__=="__main__":
    main()

