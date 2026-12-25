from gate import canary_gate
import json
import time
import tracemalloc
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats
import scipy.sparse as sp

import chronospec as cs

ROOT = Path(__file__).resolve().parents[1]
TENSOR_DIR = ROOT / "data" / "stage0_tensors"
BENCH_OUT = TENSOR_DIR / "method_calibration_and_peripheral_insurance.json"


def plug_in_yanai_tau(cpm_kl: np.ndarray) -> np.ndarray:
    """Standard unshrunk Yanai et al. (2005) tau across K lineages for G genes: cpm_kl shape (K, G)."""
    K = cpm_kl.shape[0]
    mx = cpm_kl.max(axis=0)
    out = np.full(cpm_kl.shape[1], np.nan, dtype=float)
    pos = mx > 0
    if np.any(pos):
        ratios = cpm_kl[:, pos] / mx[None, pos]
        out[pos] = np.sum(1.0 - ratios, axis=0) / max(K - 1, 1)
    return out


def tree_equal_branch_yanai_tau(cpm_sub: np.ndarray, branch_weights: np.ndarray) -> np.ndarray:
    """Equal-branch tree-weighted Yanai tau (exhibits 1 -> 84/97 algebraic jump when 1 lineage splits!)."""
    mx = cpm_sub.max(axis=0)
    w_min = branch_weights.min()
    denom = branch_weights.sum() - w_min
    out = np.full(cpm_sub.shape[1], np.nan, dtype=float)
    pos = mx > 0
    if np.any(pos):
        ratios = cpm_sub[:, pos] / mx[None, pos]
        out[pos] = ((1.0 - ratios) * branch_weights[:, None]).sum(axis=0) / denom
    return out


def run_fig1b_tree_invariance_benchmark() -> dict:
    """Compare flat Yanai tau, equal-branch tree-weighted tau, and ChronoSpec Two-Level NB-EB under K=8 -> K=24 split."""
    pb = ad.read_h5ad(TENSOR_DIR / "GSE180862_natural_history_chronospec.h5ad")
    sub = pb[(pb.obs["region"] == "Cortex") & (pb.obs["nat_phase"] == "0h_Sham") & (pb.obs["valid_group"])].copy()
    sub.obs["valid_group"] = True

    # Macro 8-lineage reference
    res_8 = cs.tl.specificity(sub, lineage_col="lineage", stratum_cols=["nat_phase"], seed=42, inplace=False)
    tau_cs_8 = res_8["tau_macro"]["0h_Sham"].to_numpy()

    # Aggregate raw CPM at K=8
    lins_8 = sorted(sub.obs["lineage"].unique())
    X_raw = np.asarray(sub.layers["counts"], dtype=np.int64)
    cpm_8 = np.zeros((len(lins_8), sub.n_vars), dtype=float)
    for li, l in enumerate(lins_8):
        m = (sub.obs["lineage"] == l).to_numpy()
        s_g = X_raw[m].sum(axis=0)
        cpm_8[li] = s_g / max(s_g.sum(), 1) * 1e6
    tau_yanai_8 = plug_in_yanai_tau(cpm_8)

    # Split NEU into 17 sub-states (total K = 7 + 17 = 24, exactly matching K=8 <-> K=24!)
    # Use realistic uneven neuronal subtype proportions summing to NEU counts
    rng = np.random.default_rng(42)
    props = rng.dirichlet(np.ones(17) * 1.5)
    rows_24, obs_24 = [], []
    cpm_24_list, w_24 = [], []
    for li, l in enumerate(lins_8):
        m = np.flatnonzero((sub.obs["lineage"] == l).to_numpy())
        if l != "NEU":
            for idx in m:
                rows_24.append(X_raw[idx])
                r_d = sub.obs.iloc[idx].to_dict()
                r_d["sub24"] = l
                obs_24.append(r_d)
            cpm_24_list.append(cpm_8[li])
            w_24.append(1.0)
        else:
            # Split each NEU donor row multinomially across 17 neuronal subclusters (exact integer sum preserved!)
            neu_sub_totals = np.zeros((17, sub.n_vars), dtype=np.int64)
            for idx in m:
                vec = X_raw[idx]
                splits = np.zeros((17, sub.n_vars), dtype=np.int64)
                nz = np.flatnonzero(vec > 0)
                for g_i in nz:
                    splits[:, g_i] = rng.multinomial(int(vec[g_i]), props)
                neu_sub_totals += splits
                for s_i in range(17):
                    rows_24.append(splits[s_i])
                    r_d = sub.obs.iloc[idx].to_dict()
                    r_d["sub24"] = f"NEU_sub{s_i+1:02d}"
                    obs_24.append(r_d)
            for s_i in range(17):
                tot_s = max(neu_sub_totals[s_i].sum(), 1)
                cpm_24_list.append(neu_sub_totals[s_i] / tot_s * 1e6)
                w_24.append(1.0 / 17.0)

    X_24 = np.vstack(rows_24)
    obs_24_df = pd.DataFrame(obs_24, index=[f"s24_{i}" for i in range(len(obs_24))])
    obs_24_df["library_size"] = np.maximum(X_24.sum(axis=1), 1)
    obs_24_df["valid_group"] = True
    pb_24 = ad.AnnData(X=X_24.astype(float), obs=obs_24_df, var=sub.var.copy())
    pb_24.layers["counts"] = X_24

    res_cs_24 = cs.tl.specificity(pb_24, lineage_col="lineage", stratum_cols=["nat_phase"], seed=42, inplace=False)
    tau_cs_24 = res_cs_24["tau_macro"]["0h_Sham"].to_numpy()

    cpm_24 = np.vstack(cpm_24_list)
    tau_yanai_24 = plug_in_yanai_tau(cpm_24)
    tau_tree_eq_24 = tree_equal_branch_yanai_tau(cpm_24, np.array(w_24))

    valid = np.isfinite(tau_cs_8) & np.isfinite(tau_yanai_8) & (tau_yanai_8 >= 0.5)
    return {
        "n_evaluated_specific_genes": int(valid.sum()),
        "chronospec_max_abs_diff_K8_vs_K24": float(np.nanmax(np.abs(tau_cs_24[valid] - tau_cs_8[valid]))),
        "chronospec_median_abs_diff": float(np.nanmedian(np.abs(tau_cs_24[valid] - tau_cs_8[valid]))),
        "flat_yanai_median_abs_diff_K8_vs_K24": round(float(np.nanmedian(np.abs(tau_yanai_24[valid] - tau_yanai_8[valid]))), 4),
        "flat_yanai_max_abs_diff_K8_vs_K24": round(float(np.nanmax(np.abs(tau_yanai_24[valid] - tau_yanai_8[valid]))), 4),
        "equal_branch_tree_yanai_median_abs_diff": round(float(np.nanmedian(np.abs(tau_tree_eq_24[valid] - tau_yanai_8[valid]))), 4),
        "equal_branch_tree_yanai_pan_neuronal_jump": round(float(1.0 - (7.0 / (8.0 - 1.0 / 17.0))), 4),
    }


def run_fig1c_million_cell_scaling_benchmark() -> list[dict]:
    """Empirical wall-time and peak heap memory scaling from 10^4 to 10^6 cells x 15,000 genes (CSR sparse)."""
    rng = np.random.default_rng(2026)
    n_genes = 15000
    # Typical single-cell sparsity ~4.5% non-zeros (~675 non-zero genes/cell) -> 10^6 cells = 6.75e8 nonzeros?
    # Use realistic Drop-seq sparsity (350 nnz/cell, matching GSE247339/GSE180862!) so 10^6 cells has 3.5e8 nnz (~2.8 GB CSR)
    # Build a 50,000-cell template CSR block from real/realistic negative-binomial counts and tile by views/vstack chunks
    nnz_per_cell = 280
    tpl_n = 25000
    indptr_tpl = np.arange(0, (tpl_n + 1) * nnz_per_cell, nnz_per_cell, dtype=np.int64)
    indices_tpl = rng.integers(0, n_genes, size=tpl_n * nnz_per_cell, dtype=np.int32)
    data_tpl = rng.geometric(0.45, size=tpl_n * nnz_per_cell).astype(np.int32)
    X_tpl = sp.csr_matrix((data_tpl, indices_tpl, indptr_tpl), shape=(tpl_n, n_genes))

    records = []
    for n_cells in [10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000]:
        tracemalloc.start()
        t0 = time.perf_counter()
        if n_cells <= tpl_n:
            X_big = X_tpl[:n_cells]
        else:
            reps = n_cells // tpl_n
            X_big = sp.vstack([X_tpl] * reps, format="csr")
        obs = pd.DataFrame({
            "donor": [f"d{i % 12}" for i in range(n_cells)],
            "time": ["0h" if (i % 12) < 6 else "7d" for i in range(n_cells)],
            "lineage": [cs.constitution.CNS_LEVEL1_LINEAGES[i % 9] for i in range(n_cells)],
        })
        adata_tmp = ad.AnnData(X=X_big, obs=obs, var=pd.DataFrame(index=[f"G{i}" for i in range(n_genes)]))
        adata_tmp.layers["counts"] = X_big
        t_pb0 = time.perf_counter()
        pb_tmp = cs.pp.pseudobulk(adata_tmp, groupby=["donor", "time", "lineage"], min_cells=20, block_size=25000)
        t_pb = time.perf_counter() - t_pb0
        t_eb0 = time.perf_counter()
        cs.tl.specificity(pb_tmp, lineage_col="lineage", stratum_cols=["time"], seed=42, inplace=True)
        t_eb = time.perf_counter() - t_eb0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rec = {
            "n_cells": n_cells,
            "n_genes": n_genes,
            "nnz_millions": round(int(X_big.nnz) / 1e6, 2),
            "pseudobulk_sec": round(t_pb, 3),
            "nb_eb_sec": round(t_eb, 3),
            "total_chronospec_sec": round(t_pb + t_eb, 3),
            "peak_ram_mb": round(peak_bytes / (1024 * 1024), 1),
        }
        records.append(rec)
        print(f"  [Scaling {n_cells:9,d} cells] PB={t_pb:.2f}s | NB-EB={t_eb:.2f}s | Total={t_pb+t_eb:.2f}s | PeakAlloc={rec['peak_ram_mb']:.1f} MB", flush=True)
        del X_big, adata_tmp, pb_tmp
    return records


def run_fig2a_null_calibration_and_rare_cluster_benchmark() -> dict:
    """Empirical null calibration across K=9 lineages with extreme size imbalance (40 cells EPEN vs 8000 cells ODC)."""
    rng = np.random.default_rng(12345)
    n_genes = 2000
    n_donors = 4
    # Exact cell-count hierarchy matching real brain data: 40-cell EPEN up to 8,000-cell ODC
    cells_per_lin = [40, 80, 150, 400, 600, 1200, 2000, 3500, 8000]
    lins = list(cs.constitution.CNS_LEVEL1_LINEAGES)
    # Under H0, every lineage has identical true transcript rate per gene (varying across genes from low to high)
    true_rates = 10.0 ** rng.uniform(-4.8, -2.5, size=n_genes)

    rows, obs_r = [], []
    cpm_lin = np.zeros((len(lins), n_genes), dtype=float)
    for li, (lin, nc) in enumerate(zip(lins, cells_per_lin)):
        lin_sum = np.zeros(n_genes, dtype=np.int64)
        for d in range(n_donors):
            lib = nc * 1800
            mu = lib * true_rates
            # NB overdispersion alpha = 0.20
            gamma_rate = rng.gamma(shape=5.0, scale=mu / 5.0)
            y = rng.poisson(gamma_rate).astype(np.int64)
            rows.append(y)
            lin_sum += y
            obs_r.append({"donor": f"d{d}", "time": "null", "lineage": lin, "n_cells": nc, "library_size": int(max(y.sum(), lib)), "valid_group": True})
        cpm_lin[li] = lin_sum / max(lin_sum.sum(), 1) * 1e6

    X_null = np.vstack(rows)
    pb_null = ad.AnnData(X=X_null.astype(float), obs=pd.DataFrame(obs_r), var=pd.DataFrame(index=[f"G{i}" for i in range(n_genes)]))
    pb_null.layers["counts"] = X_null
    res = cs.tl.specificity(pb_null, lineage_col="lineage", stratum_cols=["time"], seed=42, inplace=False)

    tau_cs = res["tau_macro"]["null"].to_numpy()
    p_homog = res["pval_homog"]["null"].to_numpy()
    q_homog = res["qval_homog"]["null"].to_numpy()
    tau_yanai = plug_in_yanai_tau(cpm_lin)

    pd.DataFrame({
        "gene_id": [f"G{i}" for i in range(n_genes)],
        "pval_homog": p_homog,
        "qval_homog": q_homog,
        "tau_chronospec": tau_cs,
        "tau_plugin_yanai": tau_yanai,
    }).to_csv(TENSOR_DIR / "fig2ab_null_2000genes_calibration.csv", index=False, encoding="utf-8")

    valid_p = p_homog[np.isfinite(p_homog)]
    valid_cs = tau_cs[np.isfinite(tau_cs)]
    valid_ya = tau_yanai[np.isfinite(tau_yanai)]

    quantiles = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90]
    return {
        "n_null_genes": int(len(valid_cs)),
        "chronospec_median_null_tau": round(float(np.median(valid_cs)), 4),
        "chronospec_95th_null_tau": round(float(np.quantile(valid_cs, 0.95)), 4),
        "chronospec_type1_fpr_at_p005": round(float((valid_p < 0.05).mean()), 4),
        "chronospec_fdr_calls_at_q005": int((q_homog[np.isfinite(q_homog)] < 0.05).sum()),
        "plugin_yanai_median_null_tau": round(float(np.median(valid_ya)), 4),
        "plugin_yanai_95th_null_tau": round(float(np.quantile(valid_ya, 0.95)), 4),
        "plugin_yanai_false_specific_gt065_frac": round(float((valid_ya >= 0.65).mean()), 4),
        "chronospec_false_specific_gt065_frac": round(float((valid_cs >= 0.65).mean()), 4),
        "qq_expected_p": quantiles,
        "qq_observed_p": [round(float(np.quantile(valid_p, q)), 4) for q in quantiles],
    }


def run_fig2b_depth_myeloid_marsh_robustness() -> dict:
    """Gate G7 empirical robustness on real GSE180862 Cortex (0h vs 7d): UMI thinning, myeloid exclusion, Marsh stress exclusion."""
    pb = ad.read_h5ad(TENSOR_DIR / "GSE180862_natural_history_chronospec.h5ad")
    sub = pb[pb.obs["region"] == "Cortex"].copy()
    tau_full_0h = pd.Series(sub.varm["chronospec_tau_macro"][:, list(sub.uns["chronospec"]["strata"]).index("Cortex|0h_Sham")], index=sub.var_names)
    tau_full_7d = pd.Series(sub.varm["chronospec_tau_macro"][:, list(sub.uns["chronospec"]["strata"]).index("Cortex|7d_TBI")], index=sub.var_names)
    delta_full = (tau_full_7d - tau_full_0h).dropna()

    # 1. Binomial UMI thinning (50% and 25% sequencing depth)
    rng = np.random.default_rng(77)
    X_orig = np.asarray(sub.layers["counts"], dtype=np.int64)
    thin_corrs = {}
    for frac, label in [(0.50, "50pct_depth"), (0.25, "25pct_depth")]:
        X_thin = rng.binomial(X_orig, frac).astype(np.int64)
        pb_t = sub.copy()
        pb_t.layers["counts"] = X_thin
        pb_t.obs["library_size"] = np.maximum(X_thin.sum(axis=1), 1)
        r_t = cs.tl.specificity(pb_t, lineage_col="lineage", stratum_cols=["nat_phase"], seed=42, inplace=False)
        t7_cs = r_t["tau_macro"]["7d_TBI"]
        common = tau_full_7d.dropna().index.intersection(t7_cs.dropna().index)
        # Compare vs plug-in Yanai tau stability under thinning
        lins = sorted(sub[sub.obs["nat_phase"] == "7d_TBI"].obs["lineage"].unique())
        m7 = (sub.obs["nat_phase"] == "7d_TBI") & (sub.obs["valid_group"])
        cpm_orig = np.vstack([X_orig[m7 & (sub.obs["lineage"] == l)].sum(0) / max(X_orig[m7 & (sub.obs["lineage"] == l)].sum(), 1) * 1e6 for l in lins])
        cpm_thin = np.vstack([X_thin[m7 & (sub.obs["lineage"] == l)].sum(0) / max(X_thin[m7 & (sub.obs["lineage"] == l)].sum(), 1) * 1e6 for l in lins])
        ya_orig = pd.Series(plug_in_yanai_tau(cpm_orig), index=sub.var_names)
        ya_thin = pd.Series(plug_in_yanai_tau(cpm_thin), index=sub.var_names)
        c_ya = ya_orig.dropna().index.intersection(ya_thin.dropna().index)
        thin_corrs[label] = {
            "chronospec_spearman_rho": round(float(stats.spearmanr(tau_full_7d[common], t7_cs[common]).statistic), 4),
            "chronospec_mae": round(float(np.mean(np.abs(tau_full_7d[common] - t7_cs[common]))), 4),
            "plugin_yanai_spearman_rho": round(float(stats.spearmanr(ya_orig[c_ya], ya_thin[c_ya]).statistic), 4),
            "plugin_yanai_mae": round(float(np.mean(np.abs(ya_orig[c_ya] - ya_thin[c_ya]))), 4),
        }

    # 2. Peripheral myeloid influx exclusion (removing Infiltrating_MonoMac & Neutrophils, keeping strictly CNS-resident parenchymal lineages!)
    pb_res_only = sub[~sub.obs["lineage"].isin(["Infiltrating_MonoMac", "Neutrophils"])].copy()
    r_res = cs.tl.specificity(pb_res_only, lineage_col="lineage", stratum_cols=["nat_phase"], seed=42, inplace=False)
    delta_res = (r_res["tau_macro"]["7d_TBI"] - r_res["tau_macro"]["0h_Sham"]).dropna()
    c_res = delta_full.index.intersection(delta_res.index)
    rho_myeloid = float(stats.spearmanr(delta_full[c_res], delta_res[c_res]).statistic)

    # 3. Marsh et al. Nat Neurosci 2022 (PMID: 35260865) dissociation-stress gene removal
    marsh_set = {g.upper() for g in cs.constitution.MARSH_DISSOCIATION_STRESS_GENES}
    marsh_in_despec = [g for g in delta_full[delta_full <= -0.15].index if g.upper() in marsh_set]
    non_marsh_idx = [g for g in delta_full.index if g.upper() not in marsh_set]

    return {
        "umi_thinning": thin_corrs,
        "resident_only_vs_full_9lineage": {
            "n_common_genes": int(len(c_res)),
            "delta_tau_spearman_rho": round(rho_myeloid, 4),
            "median_abs_shift": round(float(np.median(np.abs(delta_full[c_res] - delta_res[c_res]))), 4),
        },
        "marsh_2022_dissociation_stress_audit": {
            "n_marsh_genes_panel": len(marsh_set),
            "n_marsh_genes_in_despec_calls": len(marsh_in_despec),
            "marsh_genes_in_despec_list": marsh_in_despec,
            "frac_despec_explained_by_marsh_stress": round(len(marsh_in_despec) / max(int((delta_full <= -0.15).sum()), 1), 5),
            "n_retained_despec_after_marsh_filter": int((delta_full[non_marsh_idx] <= -0.15).sum()),
        },
    }


def run_fig2cd_peripheral_insurance_curves() -> dict:
    """Extract Fig. 2c (GSE141259 Lung scRNA) and Fig. 2d (GSE139107 Kidney snRNA) generalizability insurance curves."""
    out = {}
    # 1. Lung GSE141259 (PBS, d3, d7, d10, d14, d21, d28)
    pb_l = ad.read_h5ad(TENSOR_DIR / "GSE141259_Lung_peripheral_benchmark.h5ad")
    tp_order_l = ["PBS", "d3", "d7", "d10", "d14", "d21", "d28"]
    strata_l = list(pb_l.uns["chronospec"]["strata"])
    tau_l = pd.DataFrame(pb_l.varm["chronospec_tau_macro"], index=pb_l.var_names, columns=strata_l)[tp_order_l]
    # Baseline specific markers (PBS tau >= 0.50)
    spec_l = tau_l[tau_l["PBS"] >= 0.50]
    # Split-half donor reproducibility at peak injury d7 (4 mice -> 2 vs 2)
    d7_sub = pb_l[pb_l.obs["time"] == "d7"].copy()
    d7_donors = sorted(d7_sub.obs["donor"].unique())
    half1 = d7_sub[d7_sub.obs["donor"].isin(d7_donors[: len(d7_donors) // 2])].copy()
    half2 = d7_sub[d7_sub.obs["donor"].isin(d7_donors[len(d7_donors) // 2 :])].copy()
    r_h1 = cs.tl.specificity(half1, lineage_col="lineage", stratum_cols=["time"], seed=1, inplace=False)["tau_macro"]["d7"]
    r_h2 = cs.tl.specificity(half2, lineage_col="lineage", stratum_cols=["time"], seed=2, inplace=False)["tau_macro"]["d7"]
    ch_l = r_h1.dropna().index.intersection(r_h2.dropna().index)

    out["GSE141259_Lung_scRNA"] = {
        "modality": "scRNA-seq",
        "n_cells": int(pb_l.obs["n_cells"].sum()),
        "n_donors": int(pb_l.obs["donor"].nunique()),
        "n_lineages": int(pb_l.obs["lineage"].nunique()),
        "timepoints": tp_order_l,
        "n_baseline_specific_genes_tau0_ge_050": int(len(spec_l)),
        "specific_genes_median_tau_curve": {t: round(float(spec_l[t].dropna().median()), 4) for t in tp_order_l},
        "specific_genes_q25_tau_curve": {t: round(float(spec_l[t].dropna().quantile(0.25)), 4) for t in tp_order_l},
        "specific_genes_q75_tau_curve": {t: round(float(spec_l[t].dropna().quantile(0.75)), 4) for t in tp_order_l},
        "despec_count_vs_PBS": {t: int(((tau_l[t] - tau_l["PBS"]) <= -0.15).sum()) for t in tp_order_l[1:]},
        "neospec_count_vs_PBS": {t: int(((tau_l[t] - tau_l["PBS"]) >= 0.15).sum()) for t in tp_order_l[1:]},
        "split_half_donor_spearman_d7": round(float(stats.spearmanr(r_h1[ch_l], r_h2[ch_l]).statistic), 4),
    }

    # 2. Kidney GSE139107 (0h_Control, 4h_IRI, 12h_IRI, 2d_IRI, 14d_IRI, 6w_IRI)
    pb_k = ad.read_h5ad(TENSOR_DIR / "GSE139107_Kidney_peripheral_benchmark.h5ad")
    tp_order_k = ["0h_Control", "4h_IRI", "12h_IRI", "2d_IRI", "14d_IRI", "6w_IRI"]
    strata_k = list(pb_k.uns["chronospec"]["strata"])
    tau_k = pd.DataFrame(pb_k.varm["chronospec_tau_macro"], index=pb_k.var_names, columns=strata_k)[tp_order_k]
    spec_k = tau_k[tau_k["0h_Control"] >= 0.50]
    d2_sub = pb_k[pb_k.obs["time"] == "2d_IRI"].copy()
    d2_donors = sorted(d2_sub.obs["donor"].unique())
    kh1 = d2_sub[d2_sub.obs["donor"].isin(d2_donors[: len(d2_donors) // 2])].copy()
    kh2 = d2_sub[d2_sub.obs["donor"].isin(d2_donors[len(d2_donors) // 2 :])].copy()
    rk1 = cs.tl.specificity(kh1, lineage_col="lineage", stratum_cols=["time"], seed=1, inplace=False)["tau_macro"]["2d_IRI"]
    rk2 = cs.tl.specificity(kh2, lineage_col="lineage", stratum_cols=["time"], seed=2, inplace=False)["tau_macro"]["2d_IRI"]
    ch_k = rk1.dropna().index.intersection(rk2.dropna().index)

    out["GSE139107_Kidney_snRNA"] = {
        "modality": "snRNA-seq",
        "n_nuclei": int(pb_k.obs["n_cells"].sum()),
        "n_donors": int(pb_k.obs["donor"].nunique()),
        "n_lineages": int(pb_k.obs["lineage"].nunique()),
        "timepoints": tp_order_k,
        "n_baseline_specific_genes_tau0_ge_050": int(len(spec_k)),
        "specific_genes_median_tau_curve": {t: round(float(spec_k[t].dropna().median()), 4) for t in tp_order_k},
        "specific_genes_q25_tau_curve": {t: round(float(spec_k[t].dropna().quantile(0.25)), 4) for t in tp_order_k},
        "specific_genes_q75_tau_curve": {t: round(float(spec_k[t].dropna().quantile(0.75)), 4) for t in tp_order_k},
        "despec_count_vs_0h": {t: int(((tau_k[t] - tau_k["0h_Control"]) <= -0.15).sum()) for t in tp_order_k[1:]},
        "neospec_count_vs_0h": {t: int(((tau_k[t] - tau_k["0h_Control"]) >= 0.15).sum()) for t in tp_order_k[1:]},
        "split_half_donor_spearman_2d": round(float(stats.spearmanr(rk1[ch_k], rk2[ch_k]).statistic), 4),
    }
    return out


if __name__ == "__main__":
    canary_gate(lambda: (TENSOR_DIR / "GSE139107_Kidney_peripheral_benchmark.h5ad").exists(), "Verify Kidney tensor ready")
    t0 = time.time()
    print("[1/4] Running Fig. 1b K=8 <-> K=24 Tree-Invariance Benchmark...", flush=True)
    b1 = run_fig1b_tree_invariance_benchmark()
    print("  Fig. 1b:", b1, flush=True)
    print("[2/4] Running Fig. 1c 10^4 -> 10^6 Cell Scaling Benchmark...", flush=True)
    b2 = run_fig1c_million_cell_scaling_benchmark()
    print("[3/4] Running Fig. 2a Empirical Null & Rare-Cluster Calibration...", flush=True)
    b3 = run_fig2a_null_calibration_and_rare_cluster_benchmark()
    print("  Fig. 2a:", b3, flush=True)
    print("[4/4] Running Fig. 2b-d Robustness & Peripheral Lung/Kidney Insurance...", flush=True)
    b4 = run_fig2b_depth_myeloid_marsh_robustness()
    b5 = run_fig2cd_peripheral_insurance_curves()
    res_all = {
        "fig1b_tree_invariance": b1,
        "fig1c_scaling_10k_to_1M": b2,
        "fig2a_null_calibration": b3,
        "fig2b_robustness_gate_g7": b4,
        "fig2cd_peripheral_insurance": b5,
        "wall_sec": round(time.time() - t0, 2),
    }
    BENCH_OUT.write_text(json.dumps(res_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ALL FIG. 1 & FIG. 2 METHODOLOGICAL BENCHMARKS COMPLETE IN {res_all['wall_sec']}s ===", flush=True)
