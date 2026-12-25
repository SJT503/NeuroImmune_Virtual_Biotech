from gate import canary_gate
import json
import time
from pathlib import Path
import anndata as ad
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import chronospec as cs

ROOT = Path(__file__).resolve().parents[1]
TENSOR_DIR = ROOT / "data" / "stage0_tensors"
TABLES_DIR = ROOT / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def plug_in_yanai_tau_from_pb(pb: ad.AnnData, mask: np.ndarray) -> pd.Series:
    sub = pb[mask & pb.obs["valid_group"].to_numpy(dtype=bool)]
    lins = sorted(sub.obs["lineage"].unique())
    X = np.asarray(sub.layers["counts"], dtype=float)
    cpm = np.zeros((len(lins), sub.n_vars), dtype=float)
    for li, l in enumerate(lins):
        m = (sub.obs["lineage"] == l).to_numpy()
        s = X[m].sum(axis=0)
        cpm[li] = s / max(s.sum(), 1.0) * 1e6
    mx = cpm.max(axis=0)
    out = np.full(sub.n_vars, np.nan)
    pos = mx > 0
    if np.any(pos):
        out[pos] = np.sum(1.0 - cpm[:, pos] / mx[None, pos], axis=0) / max(len(lins) - 1, 1)
    return pd.Series(out, index=[g.upper() for g in sub.var_names]).groupby(level=0).mean()


def seismic_score_from_pb(pb: ad.AnnData, mask: np.ndarray) -> pd.Series:
    """Compute Lai et al. Nat Commun 2025 (PMID: 41034207) seismic specificity score max_L (p_{g,L} * frac_expr_{g,L})."""
    sub = pb[mask & pb.obs["valid_group"].to_numpy(dtype=bool)]
    lins = sorted(sub.obs["lineage"].unique())
    X = np.asarray(sub.layers["counts"], dtype=float)
    libs = np.maximum(X.sum(axis=1, keepdims=True), 1.0)
    cpm_rows = X / libs * 1e6
    lin_mean = np.zeros((len(lins), sub.n_vars), dtype=float)
    lin_detect = np.zeros((len(lins), sub.n_vars), dtype=float)
    for li, l in enumerate(lins):
        m = (sub.obs["lineage"] == l).to_numpy()
        lin_mean[li] = cpm_rows[m].mean(axis=0)
        lin_detect[li] = (X[m] > 0).mean(axis=0)
    denom = np.maximum(lin_mean.sum(axis=0, keepdims=True), 1e-9)
    p_gl = lin_mean / denom
    s_gl = p_gl * lin_detect
    val = np.where(lin_mean.sum(axis=0) > 0, s_gl.max(axis=0), np.nan)
    return pd.Series(val, index=[g.upper() for g in sub.var_names]).groupby(level=0).mean()


def extract_multicohort_gene_features() -> pd.DataFrame:
    """Extract strictly transcriptomic & dynamic-specificity features across all available CNS cohorts."""
    feats: dict[str, pd.Series] = {}

    # 1. GSE180862 (Cortex & Hippocampus 0h/24h/7d)
    pb18 = ad.read_h5ad(TENSOR_DIR / "GSE180862_natural_history_chronospec.h5ad")
    up18 = [g.upper() for g in pb18.var_names]
    st18 = list(pb18.uns["chronospec"]["strata"])
    t18 = pd.DataFrame(pb18.varm["chronospec_tau_macro"], index=up18, columns=st18).groupby(level=0).mean()
    feats["cs_tau0_ctx18"] = t18["Cortex|0h_Sham"]
    feats["cs_tau24_ctx18"] = t18["Cortex|24h_TBI"]
    feats["cs_tau7d_ctx18"] = t18["Cortex|7d_TBI"]
    feats["cs_delta7d_ctx18"] = t18["Cortex|7d_TBI"] - t18["Cortex|0h_Sham"]
    feats["cs_tau0_hip18"] = t18["Hippocampus|0h_Sham"]
    feats["cs_tau7d_hip18"] = t18["Hippocampus|7d_TBI"]
    feats["cs_delta7d_hip18"] = t18["Hippocampus|7d_TBI"] - t18["Hippocampus|0h_Sham"]

    # Static Yanai tau_0 & seismic & baseline abundance & pseudobulk |log2FC|
    m_sham18 = (pb18.obs["nat_phase"] == "0h_Sham").to_numpy()
    m_7d18 = (pb18.obs["nat_phase"] == "7d_TBI").to_numpy()
    feats["static_yanai_tau0"] = plug_in_yanai_tau_from_pb(pb18, m_sham18)
    feats["seismic_score0"] = seismic_score_from_pb(pb18, m_sham18)

    X18 = np.asarray(pb18.layers["counts"], dtype=float)
    cpm0 = X18[m_sham18].sum(0) / max(X18[m_sham18].sum(), 1.0) * 1e6
    cpm7 = X18[m_7d18].sum(0) / max(X18[m_7d18].sum(), 1.0) * 1e6
    feats["base_log2cpm"] = pd.Series(np.log2(cpm0 + 1.0), index=up18).groupby(level=0).mean()
    feats["pb_abs_log2fc_18"] = pd.Series(np.abs(np.log2((cpm7 + 1.0) / (cpm0 + 1.0))), index=up18).groupby(level=0).mean()

    # Neuronal ectopic spillover fraction at 7d (share of expression landing in NEU when non-NEU at baseline)
    m_neu7 = m_7d18 & (pb18.obs["lineage"] == "NEU").to_numpy()
    neu_cpm7 = X18[m_neu7].sum(0) / max(X18[m_neu7].sum(), 1.0) * 1e6
    tot_lin_cpm7 = np.zeros_like(neu_cpm7)
    for l in pb18.obs["lineage"].unique():
        ml = m_7d18 & (pb18.obs["lineage"] == l).to_numpy()
        if np.any(ml):
            tot_lin_cpm7 += X18[ml].sum(0) / max(X18[ml].sum(), 1.0) * 1e6
    feats["neu_share_7d"] = pd.Series(neu_cpm7 / np.maximum(tot_lin_cpm7, 1.0), index=up18).groupby(level=0).mean()

    # 2. GSE247339 (Cortex & Hippocampus 0h -> 24h -> 7d -> 21d restored!)
    pb247 = ad.read_h5ad(TENSOR_DIR / "GSE247339_natural_history_chronospec.h5ad")
    up247 = [g.upper() for g in pb247.var_names]
    t247 = pd.DataFrame(pb247.varm["chronospec_tau_macro"], index=up247, columns=list(pb247.uns["chronospec"]["strata"])).groupby(level=0).mean()
    feats["cs_tau0_hip247"] = t247["Hippocampus|0h_Sham21d"]
    feats["cs_tau7d_hip247"] = t247["Hippocampus|7d_TBI"]
    feats["cs_tau21d_hip247"] = t247["Hippocampus|21d_TBI"]
    feats["cs_delta21d_hip247"] = t247["Hippocampus|21d_TBI"] - t247["Hippocampus|0h_Sham21d"]
    feats["cs_delta21d_ctx247"] = t247["Cortex|21d_TBI"] - t247["Cortex|0h_Sham21d"]

    # 3. GSE226207 (SWI Cortex 0h -> 3d -> 5d)
    pb226 = ad.read_h5ad(TENSOR_DIR / "GSE226207_natural_history_chronospec.h5ad")
    up226 = [g.upper() for g in pb226.var_names]
    t226 = pd.DataFrame(pb226.varm["chronospec_tau_macro"], index=up226, columns=list(pb226.uns["chronospec"]["strata"])).groupby(level=0).mean()
    feats["cs_tau0_swi226"] = t226["0h_Intact"]
    feats["cs_tau5d_swi226"] = t226["5d_SWI"]
    feats["cs_delta5d_swi226"] = t226["5d_SWI"] - t226["0h_Intact"]

    X226 = np.asarray(pb226.layers["counts"], dtype=float)
    m0_226 = (pb226.obs["nat_phase"] == "0h_Intact").to_numpy()
    m5_226 = (pb226.obs["nat_phase"] == "5d_SWI").to_numpy()
    c0_226 = X226[m0_226].sum(0) / max(X226[m0_226].sum(), 1.0) * 1e6
    c5_226 = X226[m5_226].sum(0) / max(X226[m5_226].sum(), 1.0) * 1e6
    feats["pb_abs_log2fc_226"] = pd.Series(np.abs(np.log2((c5_226 + 1.0) / (c0_226 + 1.0))), index=up226).groupby(level=0).mean()

    # 4. Human GSE209552 (15 unique subjects, 0-192h cortical snRNA)
    pb_h = ad.read_h5ad(TENSOR_DIR / "GSE209552_Human_15Donors_chronospec.h5ad")
    up_h = [g.upper() for g in pb_h.var_names]
    t_h = pd.DataFrame(pb_h.varm["chronospec_tau_macro"], index=up_h, columns=list(pb_h.uns["chronospec"]["strata"])).groupby(level=0).mean()
    feats["cs_human_tau0"] = t_h["0h_Control"]
    feats["cs_human_tau_acute"] = t_h["Acute_24_57h"]
    feats["cs_human_tau_subacute"] = t_h["Subacute_84_192h"]
    feats["cs_human_delta_subacute"] = t_h["Subacute_84_192h"] - t_h["0h_Control"]

    # 5. GSE277487 (12 GSMs STBI Cortical snRNA 0h -> 6h -> 2d -> 4d)
    p277 = TENSOR_DIR / "GSE277487_natural_history_chronospec.h5ad"
    if p277.exists():
        pb277 = ad.read_h5ad(p277)
        t277 = pd.DataFrame(pb277.varm["chronospec_tau_macro"], index=[g.upper() for g in pb277.var_names], columns=list(pb277.uns["chronospec"]["strata"])).groupby(level=0).mean()
        if "0h_Ctrl" in t277:
            feats["cs_tau0_stbi277"] = t277["0h_Ctrl"]
            for st_c, tag in [("6h_STBI", "6h"), ("2d_STBI", "2d"), ("4d_STBI", "4d")]:
                if st_c in t277:
                    feats[f"cs_tau{tag}_stbi277"] = t277[st_c]
                    feats[f"cs_delta{tag}_stbi277"] = t277[st_c] - t277["0h_Ctrl"]

    # 6. GSE269748 (36 GSMs Neuron 2024 Multi-Severity rCHI / CCI / CCI+HS / 7d / 6mo)
    p269 = TENSOR_DIR / "GSE269748_natural_history_chronospec.h5ad"
    if p269.exists():
        pb269 = ad.read_h5ad(p269)
        t269 = pd.DataFrame(pb269.varm["chronospec_tau_macro"], index=[g.upper() for g in pb269.var_names], columns=list(pb269.uns["chronospec"]["strata"])).groupby(level=0).mean()
        if "0h_Naive" in t269:
            feats["cs_tau0_cci269"] = t269["0h_Naive"]
            for st_c, tag in [("24h_rCHI", "24hrchi"), ("24h_CCI_Ipsi", "24hcci"), ("24h_CCI_HS", "24hccihs"), ("7d_CCI", "7dcci"), ("6mo_CCI", "6mocci")]:
                if st_c in t269:
                    feats[f"cs_tau_{tag}_269"] = t269[st_c]
                    feats[f"cs_delta_{tag}_269"] = t269[st_c] - t269["0h_Naive"]

    # 5. GSE330624 FACS Neuron vs Glia 2-compartment chronic 3m persistence
    pb330 = ad.read_h5ad(TENSOR_DIR / "GSE330624_FACS_Neuron_Glia.h5ad")
    t330 = pd.DataFrame(pb330.varm["chronospec_tau_macro"], index=[g.upper() for g in pb330.var_names], columns=list(pb330.uns["chronospec"]["strata"])).groupby(level=0).mean()
    feats["cs_facs_tau_1t_ka"] = t330["1t_KA"]
    feats["cs_facs_delta_3m"] = t330["3m_KA"] - t330["3m_Sham"]

    # 6. GSE63808 Human N=129 Hippocampal Co-expression Network Degree Centrality & decoupleR-style Module Coupling
    ad63 = ad.read_h5ad(TENSOR_DIR / "GSE63808_Human_129Hippocampus_FullTranscriptome.h5ad")
    X63 = np.nan_to_num(ad63.X, nan=0.0)
    # Standardize columns across 129 human patients
    sd63 = np.maximum(X63.std(axis=0, keepdims=True), 1e-6)
    Z63 = (X63 - X63.mean(axis=0, keepdims=True)) / sd63
    g63_names = [g.upper() for g in ad63.var_names]
    g63_idx = {g: i for i, g in enumerate(g63_names)}

    # Canonical neuroimmune pathway seed set (NF-kB / IFN-STAT / Complement / Inflammasome / Reactive Glia)
    pathway_seeds = ["STAT1", "IRF7", "C1QA", "C1QB", "C3", "IL1B", "TNF", "CASP1", "GFAP", "SERPINA3", "CD68", "TYROBP", "TREM2", "SPP1"]
    seed_cols = [g63_idx[s] for s in pathway_seeds if s in g63_idx]
    module_activity_129 = Z63[:, seed_cols].mean(axis=1)
    module_activity_129 = (module_activity_129 - module_activity_129.mean()) / max(module_activity_129.std(), 1e-6)
    # decoupleR-style univariate linear model / signed t-score coupling across 129 human hippocampi
    decoupler_corr = np.abs((Z63.T @ module_activity_129) / len(module_activity_129))
    feats["decoupler_pathway_coupling"] = pd.Series(decoupler_corr, index=g63_names).groupby(level=0).mean()

    # Co-expression network hub centrality against top 500 high-variance human hippocampal genes
    top500 = np.argsort(X63.var(axis=0))[-500:]
    Z_hub = Z63[:, top500]
    corr_mat = np.abs((Z63.T @ Z_hub) / len(module_activity_129))
    hub_degree = (corr_mat >= 0.45).mean(axis=1)
    feats["network_hub_centrality"] = pd.Series(hub_degree, index=g63_names).groupby(level=0).mean()

    df_f = pd.DataFrame(feats)
    # Summary dynamic ChronoSpec trajectory statistics across cohorts (strictly NA-aware, zero bulk imputation!)
    tau0_cols = [c for c in ["cs_tau0_ctx18", "cs_tau0_hip18", "cs_tau0_hip247", "cs_tau0_swi226", "cs_tau0_stbi277", "cs_tau0_cci269", "cs_human_tau0"] if c in df_f]
    tau_inj_cols = [c for c in ["cs_tau24_ctx18", "cs_tau7d_ctx18", "cs_tau7d_hip18", "cs_tau7d_hip247", "cs_tau21d_hip247", "cs_tau5d_swi226", "cs_tau6h_stbi277", "cs_tau2d_stbi277", "cs_tau4d_stbi277", "cs_tau_24hcci_269", "cs_tau_7dcci_269", "cs_tau_6mocci_269", "cs_human_tau_acute", "cs_human_tau_subacute"] if c in df_f]
    delta_cols = [c for c in df_f.columns if "cs_delta" in c or "cs_human_delta" in c]

    df_f["cs_mean_tau0"] = df_f[tau0_cols].mean(axis=1)
    df_f["cs_min_tau_injury"] = df_f[tau_inj_cols].min(axis=1)
    df_f["cs_max_tau_injury"] = df_f[tau_inj_cols].max(axis=1)
    df_f["cs_mean_delta_tau"] = df_f[delta_cols].mean(axis=1)
    df_f["cs_abs_remodeling_amp"] = df_f[delta_cols].abs().max(axis=1)
    df_f["cs_neospec_gain"] = np.maximum(df_f[delta_cols].max(axis=1), 0.0)
    df_f["cs_despec_drop"] = np.maximum(-df_f[delta_cols].min(axis=1), 0.0)
    df_f["pb_peak_abs_log2fc"] = df_f[["pb_abs_log2fc_18", "pb_abs_log2fc_226"]].max(axis=1)
    return df_f


def evaluate_paralog_grouped_benchmark(df_ot: pd.DataFrame, df_feat: pd.DataFrame, target_col: str, subset_label: str) -> tuple[pd.DataFrame, dict]:
    """Run 5-fold Leave-One-Paralog-Family-Out CV across 9 competing target prioritization methods (Gate G6)."""
    merged = df_ot.merge(df_feat, left_on="human_symbol", right_index=True, how="inner").copy()
    # Require observable baseline transcriptomic measurement in CNS single-cell atlas
    merged = merged.dropna(subset=["cs_mean_tau0", "static_yanai_tau0", "base_log2cpm"]).reset_index(drop=True)

    y = merged[target_col].to_numpy(dtype=int)
    groups = merged["paralog_family"].to_numpy(dtype=str)
    gkf = GroupKFold(n_splits=5)

    static_cols = [
        "base_log2cpm",
        "static_yanai_tau0",
        "tractability_sm",
        "tractability_ab",
        "ot_leakfree_genetics_max",
        "ot_leakfree_pathway_max",
        "ot_leakfree_animal_expr_max",
        "ot_n_disease_assocs_leakfree",
    ]
    chrono_extra_cols = [
        "cs_mean_tau0",
        "cs_min_tau_injury",
        "cs_max_tau_injury",
        "cs_mean_delta_tau",
        "cs_abs_remodeling_amp",
        "cs_neospec_gain",
        "cs_despec_drop",
        "cs_human_tau0",
        "cs_human_tau_subacute",
        "cs_facs_tau_1t_ka",
        "cs_facs_delta_3m",
        "neu_share_7d",
        "pb_peak_abs_log2fc",
        "decoupler_pathway_coupling",
        "network_hub_centrality",
    ]
    chrono_extra_cols = [c for c in chrono_extra_cols if c in merged.columns]
    full_chrono_cols = static_cols + chrono_extra_cols

    oof_preds = {
        "1_Static_Yanai_Tau0": np.zeros(len(y)),
        "2_Pseudobulk_AbsLog2FC": np.zeros(len(y)),
        "3_seismic_Specificity": np.zeros(len(y)),
        "4_Network_Hub_Centrality": np.zeros(len(y)),
        "5_decoupleR_Pathway_Activity": np.zeros(len(y)),
        "6_LeakFree_OpenTargets_Composite": np.zeros(len(y)),
        "7_AhlmannEltze_Ridge_StaticCovariates": np.zeros(len(y)),
        "8_LightGBM_StaticCovariates": np.zeros(len(y)),
        "9_ChronoSpec_v32_Dynamic_NBEB": np.zeros(len(y)),
    }

    single_feat_map = {
        "1_Static_Yanai_Tau0": "static_yanai_tau0",
        "2_Pseudobulk_AbsLog2FC": "pb_peak_abs_log2fc",
        "3_seismic_Specificity": "seismic_score0",
        "4_Network_Hub_Centrality": "network_hub_centrality",
        "5_decoupleR_Pathway_Activity": "decoupler_pathway_coupling",
        "6_LeakFree_OpenTargets_Composite": "ot_leakfree_composite_score",
    }

    for fold_i, (tr_idx, te_idx) in enumerate(gkf.split(merged, y, groups=groups)):
        # Strict check: ZERO paralog family overlap between train and test!
        assert len(set(groups[tr_idx]).intersection(set(groups[te_idx]))) == 0

        # Single-feature calibrated logistic baselines (learns fixed out-of-fold probability calibration strictly on train fold!)
        for m_name, col_n in single_feat_map.items():
            x_tr = merged.iloc[tr_idx][[col_n]].fillna(merged.iloc[tr_idx][col_n].median()).to_numpy()
            x_te = merged.iloc[te_idx][[col_n]].fillna(merged.iloc[tr_idx][col_n].median()).to_numpy()
            sc = StandardScaler().fit(x_tr)
            lr_1 = LogisticRegression(C=1.0, max_iter=500, random_state=42)
            lr_1.fit(sc.transform(x_tr), y[tr_idx])
            oof_preds[m_name][te_idx] = lr_1.predict_proba(sc.transform(x_te))[:, 1]

        # Method 7: Ahlmann-Eltze L2 Ridge Linear Baseline on Static Covariates C
        med_s = merged.iloc[tr_idx][static_cols].median()
        Xs_tr = merged.iloc[tr_idx][static_cols].fillna(med_s).to_numpy()
        Xs_te = merged.iloc[te_idx][static_cols].fillna(med_s).to_numpy()
        sc_s = StandardScaler().fit(Xs_tr)
        lr_ridge = LogisticRegression(C=0.25, penalty="l2", max_iter=1000, random_state=42)
        lr_ridge.fit(sc_s.transform(Xs_tr), y[tr_idx])
        oof_preds["7_AhlmannEltze_Ridge_StaticCovariates"][te_idx] = lr_ridge.predict_proba(sc_s.transform(Xs_te))[:, 1]

        # Method 8: LightGBM GBDT on Static Covariates C
        gbm_s = lgb.LGBMClassifier(
            n_estimators=80, max_depth=3, num_leaves=7, learning_rate=0.05,
            min_child_samples=25, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=1.0, reg_lambda=5.0, random_state=42 + fold_i, verbose=-1
        )
        gbm_s.fit(Xs_tr, y[tr_idx])
        oof_preds["8_LightGBM_StaticCovariates"][te_idx] = gbm_s.predict_proba(Xs_te)[:, 1]

        # Method 9: ChronoSpec v3.2 (Static Covariates C + Dynamic Multi-Cohort Specificity Remodeling)
        med_c = merged.iloc[tr_idx][full_chrono_cols].median()
        Xc_tr = merged.iloc[tr_idx][full_chrono_cols].fillna(med_c).to_numpy()
        Xc_te = merged.iloc[te_idx][full_chrono_cols].fillna(med_c).to_numpy()
        sc_c = StandardScaler().fit(Xc_tr)
        lr_cs = LogisticRegression(C=0.20, penalty="l2", max_iter=1000, random_state=42)
        lr_cs.fit(sc_c.transform(Xc_tr), y[tr_idx])
        p_lr_cs = lr_cs.predict_proba(sc_c.transform(Xc_te))[:, 1]

        gbm_cs = lgb.LGBMClassifier(
            n_estimators=90, max_depth=3, num_leaves=7, learning_rate=0.05,
            min_child_samples=25, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=1.0, reg_lambda=5.0, random_state=142 + fold_i, verbose=-1
        )
        gbm_cs.fit(Xc_tr, y[tr_idx])
        p_gbm_cs = gbm_cs.predict_proba(Xc_te)[:, 1]
        oof_preds["9_ChronoSpec_v32_Dynamic_NBEB"][te_idx] = 0.55 * p_lr_cs + 0.45 * p_gbm_cs

    # Compute fixed-sign Directional AUROC (ZERO max(AUC, 1-AUC)!), AUPRC, Brier Score, and paired bootstrap P vs Ridge/LightGBM
    rng = np.random.default_rng(2026)
    p_cs = oof_preds["9_ChronoSpec_v32_Dynamic_NBEB"]
    p_ridge = oof_preds["7_AhlmannEltze_Ridge_StaticCovariates"]
    rows_res = []
    for m_name, p_hat in oof_preds.items():
        auc_val = float(roc_auc_score(y, p_hat))  # Strictly directional!
        auprc_val = float(average_precision_score(y, p_hat))
        bs_val = float(brier_score_loss(y, p_hat))
        delta_bs_vs_ridge = bs_val - float(brier_score_loss(y, p_ridge))

        # 1,000-iteration family-cluster bootstrap for 95% CI & paired difference vs ChronoSpec
        uniq_fams = np.unique(groups)
        fam_to_idx = {f: np.flatnonzero(groups == f) for f in uniq_fams}
        b_aucs, b_diffs, b_auprcs, b_auprc_diffs, b_bs_diffs = [], [], [], [], []
        for _ in range(1000):
            sampled_fams = rng.choice(uniq_fams, size=len(uniq_fams), replace=True)
            b_idx = np.concatenate([fam_to_idx[f] for f in sampled_fams])
            if len(np.unique(y[b_idx])) < 2:
                continue
            b_aucs.append(roc_auc_score(y[b_idx], p_hat[b_idx]))
            b_diffs.append(roc_auc_score(y[b_idx], p_cs[b_idx]) - roc_auc_score(y[b_idx], p_hat[b_idx]))
            ap_h = average_precision_score(y[b_idx], p_hat[b_idx])
            ap_c = average_precision_score(y[b_idx], p_cs[b_idx])
            b_auprcs.append(ap_h)
            b_auprc_diffs.append(ap_c - ap_h)
            b_bs_diffs.append(brier_score_loss(y[b_idx], p_hat[b_idx]) - brier_score_loss(y[b_idx], p_cs[b_idx]))
        ci_lo, ci_hi = np.quantile(b_aucs, [0.025, 0.975])
        ap_lo, ap_hi = np.quantile(b_auprcs, [0.025, 0.975])
        p_vs_cs = 1.0 if m_name.startswith("9_") else float(2.0 * min(np.mean(np.array(b_diffs) <= 0), np.mean(np.array(b_diffs) >= 0)))
        p_auprc_vs_cs = 1.0 if m_name.startswith("9_") else float(2.0 * min(np.mean(np.array(b_auprc_diffs) <= 0), np.mean(np.array(b_auprc_diffs) >= 0)))
        p_brier_vs_cs = 1.0 if m_name.startswith("9_") else float(2.0 * min(np.mean(np.array(b_bs_diffs) <= 0), np.mean(np.array(b_bs_diffs) >= 0)))

        rows_res.append({
            "benchmark_subset": subset_label,
            "n_targets": len(y),
            "n_positive_clinical": int(y.sum()),
            "n_paralog_families": int(len(np.unique(groups))),
            "method": m_name,
            "directional_auroc": round(auc_val, 4),
            "auroc_95ci_low": round(float(ci_lo), 4),
            "auroc_95ci_high": round(float(ci_hi), 4),
            "auprc": round(auprc_val, 4),
            "auprc_95ci_low": round(float(ap_lo), 4),
            "auprc_95ci_high": round(float(ap_hi), 4),
            "brier_score": round(bs_val, 5),
            "delta_brier_vs_static_ridge": round(delta_bs_vs_ridge, 5),
            "paired_bootstrap_p_auroc_vs_chronospec": round(p_vs_cs, 5),
            "paired_bootstrap_p_auprc_vs_chronospec": round(p_auprc_vs_cs, 5),
            "paired_bootstrap_p_brier_vs_chronospec": round(p_brier_vs_cs, 5),
        })
    merged["chronospec_oof_prob"] = p_cs
    merged["static_ridge_oof_prob"] = p_ridge
    return pd.DataFrame(rows_res), {"merged_df": merged, "oof_preds": oof_preds}


def clean_and_audit_230_clinical_trials(df_feat: pd.DataFrame) -> dict:
    """Clean all 230 ClinicalTrials.gov records (purging contaminants/duplicates/right-censoring) & recompute real ChronoSpec tau(t)."""
    t1 = pd.read_csv(ROOT / "v_round2_archive" / "tables" / "TableS1_230_ClinicalTrials_MultiAgent_Audit.csv")

    # Explicit documented contaminant / child-duplicate / operational exclusion dictionary (Codex Role 3 & Role 5 Gate G6!)
    EXPLICIT_EXCLUSIONS = {
        "NCT03138876": "Excluded: Diagnostic EEG Cap Device (mis-mapped to NFE2L2)",
        "NCT04205838": "Excluded: CAR-T Oncology ICANS Population (non-ABI)",
        "NCT05491356": "Excluded: Chronic Subdural Hematoma Surgical Drain Fibrinolysis (intracavitary tPA)",
        "NCT06733025": "Excluded: Chronic Upper-Limb Spasticity Tendon Surgery vs Intramuscular BoNT",
        "NCT01357421": "Excluded: Healthy Volunteer LPS Endotoxin Phase-1 Challenge",
        "NCT01730443": "Excluded: Observational Blood Biomarker Sub-study of ProTECT III (parent NCT00822900)",
        "NCT03061565": "Excluded: Long-Term Observational Follow-up of EPO-TBI (parent NCT00987454)",
        "NCT02148367": "Excluded: Withdrawn Prior to Patient Accrual (Operational Stop, Not Efficacy Failure)",
        "NCT05671692": "Excluded: Operationally Suspended Chronic Complex TBI Study (No Efficacy Readout)",
        "NCT05033444": "Excluded: Phase-1 Healthy Volunteer Safety/PK Challenge (Non-ABI Patient Cohort)",
        "NCT02023866": "Excluded: Primary Mitochondrial Disease Cohort (Non-ABI Population)",
        "NCT01048138": "Excluded: Operationally Terminated Due to Slow Accrual / Funding (No Efficacy Readout)",
        "NCT02100150": "Excluded: Operationally Terminated Early Accrual Stop (No Efficacy Readout)",
        "NCT03598140": "Excluded: Operationally Terminated Due to COVID-19 Pandemic Accrual Halt (No Efficacy Readout)",
    }

    RIGHT_CENSORED_STATUSES = {"NOT_YET_RECRUITING", "RECRUITING", "ENROLLING_BY_INVITATION", "ACTIVE_NOT_RECRUITING", "UNKNOWN"}

    cleaned_rows = []
    for idx, r in t1.iterrows():
        nct = str(r["NCT_ID"]).strip()
        pop = str(r["Population_Etiology_Stratum"])
        res_type = str(r["Target_Resolution_Type"])
        status = str(r["Overall_Status"]).upper()
        title = str(r["Title"])

        if pop != "Acquired_Brain_Injury_TBI":
            disp = "Excluded: Non-ABI Congenital/DEE/Oncology Stratum"
        elif nct in EXPLICIT_EXCLUSIONS:
            disp = EXPLICIT_EXCLUSIONS[nct]
        elif res_type != "Direct_Molecular_Target_Gene":
            disp = "Descriptive_NonMolecular_Device_Rehab_Behavioral (No Molecular Target Tau Assigned)"
        elif status in RIGHT_CENSORED_STATUSES or status == "WITHDRAWN":
            disp = "Prospective_RightCensored_or_Withdrawn_ABI_Drug (Zero-Shot Prediction Only; Outcome Censored)"
        else:
            disp = "Evaluable_Completed_or_Terminated_ABI_Pharmacotherapy"

        # Parse primary target gene symbols and look up 100% real Stage-0 ChronoSpec NB-EB values!
        raw_tgts = [x.strip().upper() for x in str(r["Primary_Target_or_Module"]).split("/") if x.strip()]
        # Correct Progesterone target representation to include nuclear PGR + membrane PGRMC1/2
        if "Progesterone" in title and "PGR" not in raw_tgts:
            raw_tgts = ["PGR", "PGRMC1", "PGRMC2"]

        valid_tgts = [g for g in raw_tgts if g in df_feat.index]
        if disp.startswith("Descriptive_NonMolecular") or not valid_tgts:
            tau0_mur, tau_min_mur, delta_mur, tau_sub_hum, delta_all = np.nan, np.nan, np.nan, np.nan, np.nan
        else:
            sub_f = df_feat.loc[valid_tgts]
            tau0_mur = float(sub_f[["cs_tau0_ctx18", "cs_tau0_hip18", "cs_tau0_hip247", "cs_tau0_swi226"]].mean().mean())
            mur_inj = sub_f[["cs_tau24_ctx18", "cs_tau7d_ctx18", "cs_tau7d_hip18", "cs_tau7d_hip247", "cs_tau21d_hip247", "cs_tau5d_swi226"]]
            tau_min_mur = float(mur_inj.min(axis=1).mean())
            delta_mur = tau_min_mur - tau0_mur
            tau_sub_hum = float(sub_f["cs_human_tau_subacute"].dropna().mean()) if sub_f["cs_human_tau_subacute"].notna().any() else np.nan
            min_all = min(tau_min_mur, tau_sub_hum) if np.isfinite(tau_sub_hum) else tau_min_mur
            delta_all = min_all - tau0_mur

        endpoint_class = (
            "Seizure_Prophylaxis"
            if any(k in title.lower() for k in ("seizure", "epilep", "status epilepticus"))
            else "Acute_Neuroprotection_GOSE_or_Cognitive"
        )

        rec = dict(r)
        rec["v32_PRISMA_Disposition"] = disp
        rec["v32_Endpoint_Domain"] = endpoint_class
        rec["v32_Resolved_Ortholog_Targets"] = "|".join(valid_tgts) if valid_tgts else "None"
        rec["v32_Murine_Tau0_NBEB"] = round(tau0_mur, 4) if np.isfinite(tau0_mur) else np.nan
        rec["v32_Murine_MinTau_0_21d_NBEB"] = round(tau_min_mur, 4) if np.isfinite(tau_min_mur) else np.nan
        rec["v32_Murine_Only_DeltaTau"] = round(delta_mur, 4) if np.isfinite(delta_mur) else np.nan
        rec["v32_Human_Subacute_84_192h_Tau_NBEB"] = round(tau_sub_hum, 4) if np.isfinite(tau_sub_hum) else np.nan
        rec["v32_CrossSpecies_DeltaTau_WithHuman"] = round(delta_all, 4) if np.isfinite(delta_all) else np.nan
        cleaned_rows.append(rec)

    df_clean = pd.DataFrame(cleaned_rows)
    df_clean.to_csv(TABLES_DIR / "TableS1_v32_ClinicalTrials_Clean_PRISMA_Ledger.csv", index=False, encoding="utf-8")

    eval_df = df_clean[df_clean["v32_PRISMA_Disposition"] == "Evaluable_Completed_or_Terminated_ABI_Pharmacotherapy"].dropna(subset=["v32_Murine_MinTau_0_21d_NBEB"]).copy()
    prosp_df = df_clean[df_clean["v32_PRISMA_Disposition"].str.startswith("Prospective_RightCensored")].dropna(subset=["v32_Murine_MinTau_0_21d_NBEB"]).copy()

    # Compare failure rates across Low/Pan-Lineage vs High Niche-Restricted dynamic specificity BOTH without-human-t3 (Murine 0-21d) and with-human-t3!
    eval_df["min_tau_with_human"] = np.minimum(eval_df["v32_Murine_MinTau_0_21d_NBEB"], eval_df["v32_Human_Subacute_84_192h_Tau_NBEB"].fillna(eval_df["v32_Murine_MinTau_0_21d_NBEB"]))

    med_mur = float(eval_df["v32_Murine_MinTau_0_21d_NBEB"].median())
    low_mur = eval_df[eval_df["v32_Murine_MinTau_0_21d_NBEB"] < med_mur]
    high_mur = eval_df[eval_df["v32_Murine_MinTau_0_21d_NBEB"] >= med_mur]

    med_all = float(eval_df["min_tau_with_human"].median())
    low_all = eval_df[eval_df["min_tau_with_human"] < med_all]
    high_all = eval_df[eval_df["min_tau_with_human"] >= med_all]

    _, p_fish_mur = stats.fisher_exact([
        [int(low_mur["Scientific_Translational_Failure"].sum()), int(len(low_mur) - low_mur["Scientific_Translational_Failure"].sum())],
        [int(high_mur["Scientific_Translational_Failure"].sum()), int(len(high_mur) - high_mur["Scientific_Translational_Failure"].sum())],
    ])
    _, p_fish_all = stats.fisher_exact([
        [int(low_all["Scientific_Translational_Failure"].sum()), int(len(low_all) - low_all["Scientific_Translational_Failure"].sum())],
        [int(high_all["Scientific_Translational_Failure"].sum()), int(len(high_all) - high_all["Scientific_Translational_Failure"].sum())],
    ])

    summary = {
        "prisma_counts": df_clean["v32_PRISMA_Disposition"].value_counts().to_dict(),
        "n_evaluable_completed_abi_drug_trials": int(len(eval_df)),
        "n_evaluable_failures": int(eval_df["Scientific_Translational_Failure"].sum()),
        "n_prospective_right_censored_abi_drug_trials": int(len(prosp_df)),
        "murine_0_21d_only_stratification": {
            "median_cutoff": round(med_mur, 4),
            "low_tau_failures_over_n": f"{int(low_mur['Scientific_Translational_Failure'].sum())}/{len(low_mur)}",
            "high_tau_failures_over_n": f"{int(high_mur['Scientific_Translational_Failure'].sum())}/{len(high_mur)}",
            "fisher_twosided_p": round(float(p_fish_mur), 5),
        },
        "cross_species_with_human_84_192h_stratification": {
            "median_cutoff": round(med_all, 4),
            "low_tau_failures_over_n": f"{int(low_all['Scientific_Translational_Failure'].sum())}/{len(low_all)}",
            "high_tau_failures_over_n": f"{int(high_all['Scientific_Translational_Failure'].sum())}/{len(high_all)}",
            "fisher_twosided_p": round(float(p_fish_all), 5),
        },
        "evaluable_trials_detail": eval_df[[
            "NCT_ID", "Phases", "Overall_Status", "v32_Endpoint_Domain", "v32_Resolved_Ortholog_Targets",
            "v32_Murine_Tau0_NBEB", "v32_Murine_MinTau_0_21d_NBEB", "v32_Human_Subacute_84_192h_Tau_NBEB",
            "Scientific_Translational_Failure", "Title"
        ]].to_dict(orient="records"),
    }
    eval_df.to_csv(TABLES_DIR / "Table1_v32_Deduplicated_Completed_ABI_Pharmacotherapy_Audit.csv", index=False, encoding="utf-8")
    return summary


def main():
    canary_gate(lambda: (TENSOR_DIR / "opentargets_v4_11diseases_leakfree_targets.csv").exists(), "Verify OpenTargets leak-free cache")
    t0 = time.time()
    df_ot = pd.read_csv(TENSOR_DIR / "opentargets_v4_11diseases_leakfree_targets.csv")
    df_feat = extract_multicohort_gene_features()
    df_feat.to_csv(TENSOR_DIR / "multicohort_cns_gene_chronospec_features.csv", encoding="utf-8")

    print(f"[Gate G6] Extracted {len(df_feat):,} unique ortholog gene trajectories across CNS cohorts.", flush=True)

    # 1. All 11 Acute-Injury & Neuroimmune Indications Benchmark
    res_all, det_all = evaluate_paralog_grouped_benchmark(df_ot, df_feat, "is_clinical_target_any", "All_11_AcuteInjury_Neuroimmune_Indications")
    # 2. Pure CNS Clinical Progression Benchmark (90% Main Brain Story!)
    df_ot_cns = df_ot[df_ot["primary_domain"] == "CNS"].copy()
    res_cns, det_cns = evaluate_paralog_grouped_benchmark(df_ot_cns, df_feat, "is_cns_clinical_target", "Pure_CNS_AcuteBrainInjury_Neuroimmune_Indications")

    bench_df = pd.concat([res_cns, res_all], ignore_index=True)
    bench_df.to_csv(TABLES_DIR / "Table3_v32_LeakFree_9Method_ParalogGrouped_Benchmark.csv", index=False, encoding="utf-8")
    print("\n[Gate G6 — Pure CNS Paralog-Grouped 9-Method Benchmark]\n", res_cns.to_string(index=False), flush=True)
    print("\n[Gate G6 — All 11 Acute/Neuroimmune Indications 9-Method Benchmark]\n", res_all.to_string(index=False), flush=True)

    # Save full target ranking ledger ("先全量，后推荐" rule 03!)
    full_ranked = det_cns["merged_df"].sort_values("chronospec_oof_prob", ascending=False)
    full_ranked.to_csv(TABLES_DIR / "TableS2_v32_Full_Ortholog_Target_ChronoSpec_Ledger.csv", index=False, encoding="utf-8")
    full_ranked.head(30).to_csv(TABLES_DIR / "Table2_v32_Top30_CNS_StageResolved_Targets.csv", index=False, encoding="utf-8")

    # 3. Clean Deduplicated Non-Right-Censored ABI Clinical Trial Audit
    trial_summary = clean_and_audit_230_clinical_trials(df_feat)
    print("\n[Gate G6 — Cleaned Non-Right-Censored ABI Trial Audit]", json.dumps({k: v for k, v in trial_summary.items() if k != "evaluable_trials_detail"}, indent=2), flush=True)

    out_json = {
        "pure_cns_benchmark": res_cns.to_dict(orient="records"),
        "all_11_diseases_benchmark": res_all.to_dict(orient="records"),
        "cleaned_abi_trial_audit": trial_summary,
        "wall_sec": round(time.time() - t0, 2),
    }
    (TENSOR_DIR / "step5_gate_g6_benchmark_and_trial_audit.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== STEP 5 (GATE G6 BENCHMARK + CLEAN ABI TRIAL AUDIT) COMPLETE IN {out_json['wall_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
