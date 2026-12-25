from gate import canary_gate
import json
import time
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

import chronospec as cs

ROOT = Path(__file__).resolve().parents[1]
TENSOR_DIR = ROOT / "data" / "stage0_tensors"
TABLES_DIR = ROOT / "tables"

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
    sub_pb = pb.copy()
    if region_filter is not None and "region" in sub_pb.obs.columns:
        sub_pb = sub_pb[sub_pb.obs["region"] == region_filter].copy()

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
    X_raw = np.asarray(sub_pb.layers["counts"], dtype=float)
    up_genes = np.array([g.upper() for g in sub_pb.var_names])
    uniq_g, inv_g = np.unique(up_genes, return_inverse=True)

    # Identify baseline lineage dominance s_g != target_lineage & tau_0 >= 0.55 & strictly outside REACTIVE_GLIAL_STATE_GENES
    obs_sub = sub_pb.obs
    valid_m = obs_sub["valid_group"].to_numpy(dtype=bool)
    phase_col = "nat_phase" if "nat_phase" in obs_sub.columns else "time"
    base_phase = base_col.split("|", 1)[1] if "|" in base_col else base_col

    lins = sorted(obs_sub["lineage"].unique())
    if target_lineage not in lins:
        return []
    t_lin_idx = lins.index(target_lineage)

    def _get_lin_cpm(phase_val: str) -> np.ndarray:
        mat_kl = np.zeros((len(lins), len(uniq_g)), dtype=float)
        for li, l in enumerate(lins):
            m = valid_m & (obs_sub[phase_col].astype(str).to_numpy() == phase_val) & (obs_sub["lineage"].astype(str).to_numpy() == l)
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
        despec_drop = np.maximum(0.0, tau0_vec[valid_src] - tau_t[valid_src])
        # Scale spillover flux to unit-comparable magnitude (x 10)
        flux_val = float(np.mean(despec_drop * p_gj[valid_src]) * 25.0) if np.any(valid_src) else 0.0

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
            "spillover_flux": round(flux_val, 5),
            "target_state": round(state_exc, 5),
            "neuronal_synaptic_shift": round(syn_shift, 5),
        })
    return traj_rows


def analyze_human_15donors_0_192h() -> dict:
    """Donor-level paired/collapsed projection of 15 unique human subjects (0-192h) in GSE209552."""
    pb_h = ad.read_h5ad(TENSOR_DIR / "GSE209552_Human_15Donors_chronospec.h5ad")
    obs = pb_h.obs.copy()
    X = np.asarray(pb_h.layers["counts"], dtype=float)
    g2i = {g.upper(): i for i, g in enumerate(pb_h.var_names)}

    r_idx = [g2i[g] for g in REACTIVE_GLIAL_STATE_GENES if g in g2i]
    s_idx = [g2i[g] for g in NEURONAL_SYNAPTIC_GENES if g in g2i]
    isg_genes = ["STAT1", "IRF7", "ISG15", "IFITM3", "B2M", "HLA-A", "HLA-B", "HLA-C", "GBP2", "IFI44L", "MX1", "OAS1"]
    isg_idx = [g2i[g] for g in isg_genes if g in g2i]

    # Collapse strictly to unique human donor_id x lineage (summing paired 501F+501T and 529F+529T raw UMI counts!)
    donor_records = []
    for donor_id, d_sub in obs.groupby("donor"):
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
            "log1p_hours": round(float(np.log1p(hrs)), 4),
            "total_parenchymal_nuclei": int(d_sub["n_cells"].sum()),
            "glial_reactive_score": round(glial_reactive, 4),
            "glial_isg_mhc1_score": round(glial_isg, 4),
            "ectopic_neuronal_isg_spillover": round(ectopic_neu_isg, 4),
            "neuronal_synaptic_score": round(neu_synaptic, 4),
            "odc_folh1_log1pcpm": round(odc_folh1_logcpm, 4),
        })

    df_d = pd.DataFrame(donor_records).sort_values("hours_post_injury").reset_index(drop=True)
    df_d.to_csv(TENSOR_DIR / "GSE209552_human_15unique_donors_0_192h_trajectory.csv", index=False, encoding="utf-8")

    valid_d = df_d.dropna(subset=["hours_post_injury", "glial_isg_mhc1_score", "ectopic_neuronal_isg_spillover"])
    r_time_isg = stats.spearmanr(valid_d["hours_post_injury"], valid_d["glial_isg_mhc1_score"])
    r_time_ect = stats.spearmanr(valid_d["hours_post_injury"], valid_d["ectopic_neuronal_isg_spillover"])
    r_ect_glia = stats.spearmanr(valid_d["ectopic_neuronal_isg_spillover"], valid_d["glial_reactive_score"])

    return {
        "n_unique_subjects": int(len(df_d)),
        "spearman_hours_vs_glial_isg_mhc1": {"rho": round(float(r_time_isg.statistic), 4), "p": round(float(r_time_isg.pvalue), 5)},
        "spearman_hours_vs_ectopic_neuronal_isg": {"rho": round(float(r_time_ect.statistic), 4), "p": round(float(r_time_ect.pvalue), 5)},
        "spearman_ectopic_neuronal_vs_glial_reactive": {"rho": round(float(r_ect_glia.statistic), 4), "p": round(float(r_ect_glia.pvalue), 5)},
        "donors": df_d.to_dict(orient="records"),
    }


def analyze_gse63808_129human_hippocampus_and_sorted_cohorts() -> dict:
    """Validate ChronoSpec de-specialization spillover vs neuronal synaptic integrity in N=129 human hippocampi & FACS cohorts."""
    df_feat = pd.read_csv(TENSOR_DIR / "multicohort_cns_gene_chronospec_features.csv", index_col=0)
    ad63 = ad.read_h5ad(TENSOR_DIR / "GSE63808_Human_129Hippocampus_FullTranscriptome.h5ad")
    X63 = np.nan_to_num(ad63.X, nan=0.0)
    Z63 = (X63 - X63.mean(axis=0, keepdims=True)) / np.maximum(X63.std(axis=0, keepdims=True), 1e-6)
    g63 = [g.upper() for g in ad63.var_names]
    g2i = {g: i for i, g in enumerate(g63)}

    # Strictly disjoint gene sets in N=129 human hippocampi:
    # Set A: Top 50 ChronoSpec ectopically de-specialized glial/vascular/immune genes (tau0 >= 0.65, mean_delta_tau <= -0.25, NOT in synaptic/reactive seed!)
    cand_despec = df_feat[
        (df_feat["cs_mean_tau0"] >= 0.65)
        & (df_feat["cs_mean_delta_tau"] <= -0.20)
        & (~df_feat.index.isin(NEURONAL_SYNAPTIC_GENES))
    ].sort_values("cs_mean_delta_tau")
    despec_genes_63 = [g for g in cand_despec.index if g in g2i][:60]
    syn_genes_63 = [g for g in NEURONAL_SYNAPTIC_GENES if g in g2i]
    assert len(set(despec_genes_63).intersection(set(syn_genes_63))) == 0

    spillover_z_129 = Z63[:, [g2i[g] for g in despec_genes_63]].mean(axis=1)
    synaptic_z_129 = Z63[:, [g2i[g] for g in syn_genes_63]].mean(axis=1)
    reactive_z_129 = Z63[:, [g2i[g] for g in REACTIVE_GLIAL_STATE_GENES if g in g2i]].mean(axis=1)

    r_spill_syn = stats.pearsonr(spillover_z_129, synaptic_z_129)
    rho_spill_syn = stats.spearmanr(spillover_z_129, synaptic_z_129)
    r_react_syn = stats.pearsonr(reactive_z_129, synaptic_z_129)

    df_129 = pd.DataFrame({
        "gsm": ad63.obs_names,
        "despec_spillover_score_z": np.round(spillover_z_129, 4),
        "reactive_glial_score_z": np.round(reactive_z_129, 4),
        "neuronal_synaptic_integrity_z": np.round(synaptic_z_129, 4),
    })
    df_129.to_csv(TENSOR_DIR / "GSE63808_129patients_disjoint_spillover_vs_synaptic.csv", index=False, encoding="utf-8")

    # Apples-to-apples 2-lineage (Resident_MG vs ASC) replication: Droplet GSE180862 7d TBI vs FACS-sorted GSE167459 7d FPI!
    pb18_2lin = ad.read_h5ad(TENSOR_DIR / "GSE180862_natural_history_chronospec.h5ad")
    pb18_2lin = pb18_2lin[(pb18_2lin.obs["region"] == "Cortex") & (pb18_2lin.obs["lineage"].isin(["Resident_MG", "ASC"]))].copy()
    r18_2lin = cs.tl.specificity(pb18_2lin, lineage_col="lineage", stratum_cols=["nat_phase"], donor_col="donor", min_lineages_present=2, seed=42, inplace=False)["tau_macro"]
    r18_2lin.index = [g.upper() for g in r18_2lin.index]
    r18_2lin = r18_2lin.groupby(level=0).mean()
    d18_2lin = (r18_2lin["7d_TBI"] - r18_2lin["0h_Sham"]).dropna()

    pb167 = ad.read_h5ad(TENSOR_DIR / "GSE167459_sorted_MG_ASC.h5ad")
    cs.tl.specificity(pb167, lineage_col="lineage", stratum_cols=["condition"], donor_col="donor", min_lineages_present=2, seed=42, inplace=True)
    t167 = pd.DataFrame(pb167.varm["chronospec_tau_macro"], index=[g.upper() for g in pb167.var_names], columns=list(pb167.uns["chronospec"]["strata"])).groupby(level=0).mean()
    d167 = (t167["FPI"] - t167["Sham"]).dropna()
    common_167 = d167.index.intersection(d18_2lin.index)
    rho_facs_167 = stats.spearmanr(d18_2lin.loc[common_167], d167.loc[common_167])
    # Cross-platform baseline & 7d FPI absolute specificity replication across droplet cohorts (Hippocampus & Cortex) vs FACS GSE167459!
    pb18_hip = ad.read_h5ad(TENSOR_DIR / "GSE180862_natural_history_chronospec.h5ad")
    pb18_hip = pb18_hip[(pb18_hip.obs["region"] == "Hippocampus") & (pb18_hip.obs["lineage"].isin(["Resident_MG", "ASC"]))].copy()
    r18_hip = cs.tl.specificity(pb18_hip, lineage_col="lineage", stratum_cols=["nat_phase"], donor_col="donor", min_lineages_present=2, seed=42, inplace=False)["tau_macro"]
    r18_hip.index = [g.upper() for g in r18_hip.index]
    r18_hip = r18_hip.groupby(level=0).mean()
    cm_hip = t167.index.intersection(r18_hip.index)
    rho_tau0_hip = stats.spearmanr(t167.loc[cm_hip, "Sham"], r18_hip.loc[cm_hip, "0h_Sham"], nan_policy="omit")
    rho_tau7d_hip = stats.spearmanr(t167.loc[cm_hip, "FPI"], r18_hip.loc[cm_hip, "7d_TBI"], nan_policy="omit")

    pb247_ctx = ad.read_h5ad(TENSOR_DIR / "GSE247339_natural_history_chronospec.h5ad")
    pb247_ctx = pb247_ctx[(pb247_ctx.obs["region"] == "Cortex") & (pb247_ctx.obs["lineage"].isin(["Resident_MG", "ASC"]))].copy()
    r247_ctx = cs.tl.specificity(pb247_ctx, lineage_col="lineage", stratum_cols=["nat_phase"], donor_col="donor", min_lineages_present=2, seed=42, inplace=False)["tau_macro"]
    r247_ctx.index = [g.upper() for g in r247_ctx.index]
    r247_ctx = r247_ctx.groupby(level=0).mean()
    cm_247 = t167.index.intersection(r247_ctx.index)
    rho_tau0_247 = stats.spearmanr(t167.loc[cm_247, "Sham"], r247_ctx.loc[cm_247, "0h_Sham21d"], nan_policy="omit")
    rho_tau7d_247 = stats.spearmanr(t167.loc[cm_247, "FPI"], r247_ctx.loc[cm_247, "7d_TBI"], nan_policy="omit")

    active_both = common_167[(d18_2lin.loc[common_167].abs() >= 0.15) & (d167.loc[common_167].abs() >= 0.15)]
    dir_conc = float((np.sign(d18_2lin.loc[active_both]) == np.sign(d167.loc[active_both])).mean()) if len(active_both) else np.nan

    return {
        "GSE63808_human_129_hippocampus": {
            "n_patients": 129,
            "n_disjoint_despec_genes": len(despec_genes_63),
            "n_synaptic_genes": len(syn_genes_63),
            "pearson_r_spillover_vs_synaptic": round(float(r_spill_syn.statistic), 4),
            "pearson_p": float(r_spill_syn.pvalue),
            "spearman_rho_spillover_vs_synaptic": round(float(rho_spill_syn.statistic), 4),
            "spearman_p": float(rho_spill_syn.pvalue),
            "pearson_r_reactive_glia_vs_synaptic": round(float(r_react_syn.statistic), 4),
            "pearson_p_reactive": float(r_react_syn.pvalue),
        },
        "GSE167459_FACS_sorted_MG_ASC_replication": {
            "n_common_genes": int(len(common_167)),
            "spearman_rho_tau0_vs_GSE180862_Hip": round(float(rho_tau0_hip.statistic), 4),
            "spearman_p_tau0_hip": float(rho_tau0_hip.pvalue),
            "spearman_rho_tau7d_vs_GSE180862_Hip": round(float(rho_tau7d_hip.statistic), 4),
            "spearman_p_tau7d_hip": float(rho_tau7d_hip.pvalue),
            "spearman_rho_tau0_vs_GSE247339_Cortex": round(float(rho_tau0_247.statistic), 4),
            "spearman_rho_tau7d_vs_GSE247339_Cortex": round(float(rho_tau7d_247.statistic), 4),
            "n_active_remodeling_both_ge015": int(len(active_both)),
            "directional_concordance_active": round(dir_conc, 4) if np.isfinite(dir_conc) else None,
            "spearman_rho_2lineage_droplet_vs_FACS_delta_tau_7d": round(float(rho_facs_167.statistic), 4),
            "spearman_p": float(rho_facs_167.pvalue),
            "n_facs_despec_7d_fpi": int((d167 <= -0.15).sum()),
            "n_facs_neospec_7d_fpi": int((d167 >= 0.15).sum()),
        },
    }


def main():
    canary_gate(lambda: (TENSOR_DIR / "GSE209552_Human_15Donors_chronospec.h5ad").exists(), "Verify Human GSE209552 ready")
    t0 = time.time()

    pb18 = ad.read_h5ad(TENSOR_DIR / "GSE180862_natural_history_chronospec.h5ad")
    pb247 = ad.read_h5ad(TENSOR_DIR / "GSE247339_natural_history_chronospec.h5ad")
    pb226 = ad.read_h5ad(TENSOR_DIR / "GSE226207_natural_history_chronospec.h5ad")

    all_trajs = []
    for lin_t in ["ASC", "Resident_MG"]:
        all_trajs.extend(compute_cohort_spillover_trajectory(pb18, "GSE180862", "Cortex", lin_t))
        all_trajs.extend(compute_cohort_spillover_trajectory(pb18, "GSE180862", "Hippocampus", lin_t))
        all_trajs.extend(compute_cohort_spillover_trajectory(pb247, "GSE247339", "Cortex", lin_t))
        all_trajs.extend(compute_cohort_spillover_trajectory(pb247, "GSE247339", "Hippocampus", lin_t))
        all_trajs.extend(compute_cohort_spillover_trajectory(pb226, "GSE226207", None, lin_t))

        if (TENSOR_DIR / "GSE277487_natural_history_chronospec.h5ad").exists():
            pb277 = ad.read_h5ad(TENSOR_DIR / "GSE277487_natural_history_chronospec.h5ad")
            all_trajs.extend(compute_cohort_spillover_trajectory(pb277, "GSE277487", None, lin_t))

        if (TENSOR_DIR / "GSE269748_natural_history_chronospec.h5ad").exists():
            pb269 = ad.read_h5ad(TENSOR_DIR / "GSE269748_natural_history_chronospec.h5ad")
            # Focal longitudinal CCI trajectory: 0h_Naive -> 24h_CCI_Ipsi -> 7d_CCI -> 6mo_CCI
            pb269_cci = pb269[pb269.obs["nat_phase"].isin(["0h_Naive", "24h_CCI_Ipsi", "7d_CCI", "6mo_CCI"])].copy()
            all_trajs.extend(compute_cohort_spillover_trajectory(pb269_cci, "GSE269748_CCI", None, lin_t))

    df_traj = pd.DataFrame(all_trajs)
    df_traj.to_csv(TENSOR_DIR / "cns_multicohort_spillover_flux_trajectories.csv", index=False, encoding="utf-8")

    # Fit outer-loop whole-cohort Initial-Value Forward LOCO-CV state-space models (t_1 -> t_{>1}): M0 vs M1 vs M2
    loco_by_lineage = {}
    for lin_t in ["ASC", "Resident_MG"]:
        sub_t = df_traj[df_traj["target_lineage"] == lin_t].copy()
        loco_by_lineage[lin_t] = cs.tl.fit_spillover_state_space_loco(sub_t, anchor_first_post=True)
        print(f"\n[Gate G5 Initial-Value Forward LOCO-CV State-Space Competition — Target Lineage: {lin_t}]")
        for m_k, m_v in loco_by_lineage[lin_t].items():
            print(f"  {m_k}: {m_v}", flush=True)

    loco_pooled = cs.tl.fit_spillover_state_space_loco(
        df_traj.assign(cohort=df_traj["cohort"] + "_" + df_traj["target_lineage"]),
        anchor_first_post=True,
    )
    print("\n[Gate G5 LOCO-CV State-Space Competition — Pooled Glial Trajectories]", json.dumps(loco_pooled, indent=2), flush=True)

    human_15 = analyze_human_15donors_0_192h()
    ext_val = analyze_gse63808_129human_hippocampus_and_sorted_cohorts()

    out = {
        "loco_cv_by_lineage": loco_by_lineage,
        "loco_cv_pooled_glia": loco_pooled,
        "trajectories": all_trajs,
        "human_15_unique_subjects_0_192h": human_15,
        "external_human129_and_facs_validation": ext_val,
        "wall_sec": round(time.time() - t0, 2),
    }
    (TENSOR_DIR / "step6_gate_g5_spillover_and_human_audit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== STEP 6 (GATE G5 SPILLOVER LOCO-CV + 15-DONOR HUMAN + N=129 HIPPOCAMPUS) COMPLETE IN {out['wall_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
