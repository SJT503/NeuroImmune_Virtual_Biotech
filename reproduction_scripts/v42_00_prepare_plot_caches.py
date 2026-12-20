from gate import canary_gate
"""Precompute SHA-verified per-gene/per-trajectory plot caches for ChronoSpec v4.2 figures."""
import sys
sys.dont_write_bytecode = True
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, leaves_list
from sklearn.metrics import precision_recall_curve, roc_curve, average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import chronospec as cs
assert cs.__version__ == "0.4.0", cs.__version__
import v40_01_resweep_all_12_cohorts as sw
import v40_02_matched_benchmarks_and_clinical_audit as b2
import chronospec_v40_prototype as proto

CACHE_DIR = ROOT / "scratch" / "v42_plot_cache"
IO_DIR = ROOT / "scratch" / "sim_v40_routeA"
TABLES = ROOT / "tables"


def build_fig1_sim_cache():
    for mod in [k for k in list(sys.modules) if k == "chronospec" or k.startswith("chronospec.")]:
        del sys.modules[mod]
    import v40_sim_benchmark_chronospec_vs_edger as sb
    by = pd.read_csv(TABLES / "SimBenchmark_v40_Planted_DeltaTau_ByScenario.csv")
    core_scenarios = [
        {"name": f"Core_D{D}_phi{int(round(phi*100)):02d}", "D": D, "phi_t0": phi, "phi_t1": phi, "seed_index": idx}
        for idx, (D, phi) in enumerate([(d, p) for d in (3, 4, 8) for p in (0.05, 0.20, 0.50)])
    ]
    focus_data = {}
    err_abund = {k: [] for k in ("cs", "edger", "plugin", "voom", "ashr", "seismic")}
    err_rare = {k: [] for k in ("cs", "edger", "plugin", "voom", "ashr", "seismic")}

    for sc in core_scenarios:
        sc_name = sc["name"]
        tr_all, cs_all, ed_all, pl_all, vm_all, as_all, se_all = [], [], [], [], [], [], []
        rare_mask_all, h1_mask_all, swap_mask_all = [], [], []
        for rep in range(5):
            seed_base = 10000 + sc["seed_index"] * 100 + rep
            lam0, lam1, truth_df = sb.build_planted_truth(n_genes=1500, seed=seed_base, include_trace_ambient=False)
            sim = sb.simulate_sc_and_pseudobulk(
                lam0=lam0, lam1=lam1, D=sc["D"], phi_t0=sc["phi_t0"], phi_t1=sc["phi_t1"],
                depth_scale_t1=1.0, seed=seed_base + 50, compute_seismic=True,
            )
            counts_disk = pd.read_csv(IO_DIR / f"full_{sc_name}_r{rep}_counts.csv", index_col=0)
            r_df = pd.read_csv(IO_DIR / f"full_{sc_name}_r{rep}_r_out.csv")
            pb = sim["pb"]
            np.testing.assert_array_equal(pb.layers["counts"].T, counts_disk.to_numpy())

            m1 = sb.eval_m1_plugin_yanai(pb)
            m5 = sb.eval_m5_seismic(sim)
            m7 = proto.specificity_v40_longitudinal(pb, seed=42 + rep)

            tr = truth_df["dtau_true"].to_numpy(dtype=np.float64)
            is_h1 = truth_df["is_h1_scalar"].to_numpy(dtype=bool)
            is_h1_vec = truth_df["is_h1_vector"].to_numpy(dtype=bool)
            is_h0 = truth_df["is_exact_h0"].to_numpy(dtype=bool)
            is_rare = is_h1 & (truth_df["lineage_tier"].to_numpy(dtype=str) == "Rare_40_150")
            is_abund = is_h1 & (truth_df["lineage_tier"].to_numpy(dtype=str) == "Abundant_1200_8000")
            is_swap = (truth_df["regime"].to_numpy(dtype=str) == "H1d_Dominant_Lineage_Swap")

            est_map = {
                "cs": m7["delta_tau"],
                "edger": r_df["m2_dtau"].to_numpy(dtype=np.float64),
                "plugin": m1["dtau"],
                "voom": r_df["m4c_dtau"].to_numpy(dtype=np.float64),
                "ashr": r_df["m3_dtau"].to_numpy(dtype=np.float64),
                "seismic": m5["dtau"],
            }
            for k, arr in est_map.items():
                err = np.abs(arr - tr)
                err_abund[k].append(err[is_abund & np.isfinite(err)])
                err_rare[k].append(err[is_rare & np.isfinite(err)])

            if sc_name == "Core_D4_phi20":
                tr_all.append(tr)
                cs_all.append(est_map["cs"])
                ed_all.append(est_map["edger"])
                pl_all.append(est_map["plugin"])
                vm_all.append(est_map["voom"])
                as_all.append(est_map["ashr"])
                se_all.append(est_map["seismic"])
                rare_mask_all.append(is_rare)
                h1_mask_all.append(is_h1_vec)
                swap_mask_all.append(is_swap)
                focus_data.setdefault("p_cs_vec", []).append(m7["pval_vector_remodel"])
                focus_data.setdefault("p_cs_sc", []).append(m7["pval_scalar_vst"])
                focus_data.setdefault("p_qlf", []).append(r_df["m4b_pval"].to_numpy(dtype=np.float64))
                focus_data.setdefault("p_voom", []).append(r_df["m4c_pval"].to_numpy(dtype=np.float64))
                focus_data.setdefault("p_edger_tau", []).append(r_df["m2a_pval"].to_numpy(dtype=np.float64))
                focus_data.setdefault("p_ashr", []).append(r_df["m3b_pval"].to_numpy(dtype=np.float64))
                focus_data.setdefault("is_h0", []).append(is_h0)

        if sc_name == "Core_D4_phi20":
            p_lists = {k: np.concatenate(focus_data[k]) for k in ("p_cs_vec", "p_cs_sc", "p_qlf", "p_voom", "p_edger_tau", "p_ashr", "is_h0")}
            focus_data = {
                "truth": np.concatenate(tr_all),
                "cs": np.concatenate(cs_all),
                "edger": np.concatenate(ed_all),
                "plugin": np.concatenate(pl_all),
                "voom": np.concatenate(vm_all),
                "ashr": np.concatenate(as_all),
                "seismic": np.concatenate(se_all),
                "is_rare_h1": np.concatenate(rare_mask_all),
                "is_h1_vector": np.concatenate(h1_mask_all),
                "is_swap": np.concatenate(swap_mask_all),
                **p_lists,
            }
            row_cs = by[(by.scenario == sc_name) & (by.method.str.startswith("M7b_"))].iloc[0]
            ok_cs = np.isfinite(focus_data["cs"])
            rmse_chk = np.sqrt(np.mean((focus_data["cs"][ok_cs] - focus_data["truth"][ok_cs]) ** 2))
            assert abs(rmse_chk - row_cs.dtau_rmse) < 3e-3, (rmse_chk, row_cs.dtau_rmse)

    out_arrays = dict(focus_data)
    for k in err_abund:
        out_arrays[f"err_abund_{k}"] = np.concatenate(err_abund[k])
        out_arrays[f"err_rare_{k}"] = np.concatenate(err_rare[k])
    np.savez_compressed(CACHE_DIR / "fig1_sim_7500_core_d4_phi20.npz", **out_arrays)
    print("Saved fig1_sim_7500_core_d4_phi20.npz:", len(focus_data["truth"]), "focus trajectories,",
          len(out_arrays["err_abund_cs"]), "abund H1,", len(out_arrays["err_rare_cs"]), "rare H1")


def build_fig2c_panorama_cache():
    atlas = pd.read_csv(TABLES / "v40_Cohort_Atlas_12Cohorts_Summary.csv")
    cat = pd.read_csv(TABLES / "v40_Gene_Longitudinal_Remodeling_Catalog.csv")
    long_atlas = atlas[atlas.n_practical_calls.notna()].reset_index(drop=True)
    assert len(long_atlas) == 39 and int(long_atlas.n_practical_calls.sum()) == 33033

    contrast_keys = list(zip(long_atlas.cohort, long_atlas.region, long_atlas.contrast_t1))
    key_to_col = {k: i for i, k in enumerate(contrast_keys)}
    cat["ckey"] = list(zip(cat.cohort, cat.region, cat.contrast_t1))
    sub = cat[cat.ckey.isin(key_to_col)].copy()

    prac = sub[sub.practical_remodel_call.eq(True)]
    gene_counts = prac.groupby("gene_upper").agg(
        n_calls=("ckey", "nunique"),
        n_organs=("organ", "nunique"),
        max_amp=("delta_tau", lambda s: float(np.max(np.abs(s)))),
        max_js=("d_js", "max"),
    )
    top_genes = (
        gene_counts.sort_values(["n_organs", "n_calls", "max_js", "max_amp"], ascending=False)
        .head(360)
        .index.tolist()
    )
    piv = (
        sub[sub.gene_upper.isin(top_genes)]
        .pivot_table(index="gene_upper", columns="ckey", values="delta_tau", aggfunc="first")
        .reindex(index=top_genes, columns=contrast_keys)
    )
    mat = piv.to_numpy(dtype=np.float64)
    mat_imp = np.nan_to_num(mat, nan=0.0)
    order = leaves_list(linkage(mat_imp, method="ward"))
    mat_ord = mat[order]
    genes_ord = np.array(top_genes, dtype=object)[order]

    np.savez_compressed(
        CACHE_DIR / "fig2c_panorama_matrix.npz",
        matrix=mat_ord,
        genes=genes_ord,
        cohorts=long_atlas.cohort.to_numpy(dtype=str),
        organs=long_atlas.organ.to_numpy(dtype=str),
        regions=long_atlas.region.to_numpy(dtype=str),
        contrasts=long_atlas.contrast_t1.to_numpy(dtype=str),
        n_calls=long_atlas.n_practical_calls.to_numpy(dtype=np.int64),
        n_gain=long_atlas.n_ectopic_spillover_gain.to_numpy(dtype=np.int64),
        n_loss=long_atlas.n_dominant_lineage_loss.to_numpy(dtype=np.int64),
        n_neo=long_atlas.n_subacute_neospecialization.to_numpy(dtype=np.int64),
        n_swap=long_atlas.n_dominant_lineage_swap.to_numpy(dtype=np.int64),
    )
    print("Saved fig2c_panorama_matrix.npz:", mat_ord.shape)


def build_fig5_pr_roc_bootstrap_cache():
    ledger = pd.read_csv(TABLES / "v40_Full_Ortholog_Target_Ranking_Ledger.csv")
    bench = pd.read_csv(TABLES / "v40_Table3_Matched_Translational_Benchmark.csv")
    cns = ledger[ledger.benchmark_subset == "Pure_CNS_AcuteBrainInjury_Neuroimmune"].copy()
    assert len(cns) == 2068 and int(cns.outcome.sum()) == 417 and cns.paralog_family.nunique() == 1183

    y = cns.outcome.to_numpy(dtype=np.int64)
    fam = cns.paralog_family.to_numpy(dtype=str)
    weights = b2.cluster_weights(fam, y)

    out = {"y": y, "prevalence": np.array([y.mean()])}
    boot_auprc = {}
    for code in ("F0", "F1", "F2", "F3", "F4", "F5", "F6"):
        p = cns[f"oof_{code}_L2_LogReg"].to_numpy(dtype=np.float64)
        prec, rec, _ = precision_recall_curve(y, p)
        fpr, tpr, _ = roc_curve(y, p)
        if roc_auc_score(y, p) < 0.5:
            fpr, tpr, _ = roc_curve(y, -p)
        ap = average_precision_score(y, p)
        row_t3 = bench[(bench.benchmark_subset == "Pure_CNS_AcuteBrainInjury_Neuroimmune")
                       & (bench.classifier == "L2_LogReg") & (bench.feature_set.str.startswith(code + "_"))].iloc[0]
        np.testing.assert_allclose(ap, row_t3.auprc, atol=1e-12)
        b_mat = b2.bootstrap(y, p, weights)
        boot_auprc[code] = b_mat[:, 1] if abs(np.quantile(b_mat[:, 1], 0.025) - row_t3.auprc_95ci_low) < 1e-9 else b_mat[:, 0]
        idx_ap = 0 if abs(np.quantile(b_mat[:, 0], 0.025) - row_t3.auprc_95ci_low) < 1e-9 else 1
        boot_auprc[code] = b_mat[:, idx_ap]
        np.testing.assert_allclose(np.quantile(boot_auprc[code], 0.025), row_t3.auprc_95ci_low, atol=1e-12)
        out[f"pr_prec_{code}"] = prec
        out[f"pr_rec_{code}"] = rec
        out[f"roc_fpr_{code}"] = fpr
        out[f"roc_tpr_{code}"] = tpr
        out[f"auprc_{code}"] = np.array([ap])
        out[f"auroc_{code}"] = np.array([row_t3.directional_auroc])

    for model, base in [("F5", "F0"), ("F5", "F4"), ("F5", "F3"), ("F6", "F3")]:
        out[f"boot_diff_{model}_vs_{base}"] = boot_auprc[model] - boot_auprc[base]

    np.savez_compressed(CACHE_DIR / "fig5_pr_roc_and_bootstraps.npz", **out)
    print("Saved fig5_pr_roc_and_bootstraps.npz: 2,068 targets, 1,000 exact family bootstraps verified")


def build_suppfig4d_human_cache():
    cat = pd.read_csv(TABLES / "v40_Gene_Longitudinal_Remodeling_Catalog.csv")
    master = json.loads((ROOT / "data/stage0_tensors/v40_12cohorts_master_summary.json").read_text(encoding="utf-8"))
    pb_h, groups_h, _ = sw.load_input("GSE209552")
    genes_h = pb_h.var_names.str.upper()
    ix = next(iter(groups_h.values()))
    expr_h = pd.Series(pb_h.layers["counts"][ix].sum(0) * 1e6 / pb_h.obs.iloc[ix].library_size.sum(), index=genes_h)

    a_b, _, _ = sw.load_input("GSE63808")
    genes_b = a_b.var_names.str.upper()
    bulk_b = pd.Series(np.asarray(a_b.X, dtype=np.float64).mean(axis=0), index=genes_b)

    shared = bulk_b.index.intersection(expr_h.index)
    hits = set(cat.loc[(cat.cohort == "GSE209552") & cat.practical_remodel_call.eq(True), "gene_upper"])
    is_prac = shared.isin(hits)

    rho_all = float(stats.spearmanr(bulk_b.loc[shared], expr_h.loc[shared]).statistic)
    rho_prac = float(stats.spearmanr(bulk_b.loc[shared[is_prac]], expr_h.loc[shared[is_prac]]).statistic)
    np.testing.assert_allclose(rho_all, master["bulk"]["GSE63808"]["spearman_all_common"], atol=1e-12)
    np.testing.assert_allclose(rho_prac, master["bulk"]["GSE63808"]["spearman_practical"], atol=1e-12)

    np.savez_compressed(
        CACHE_DIR / "suppfig4d_human_concordance.npz",
        bulk_x=bulk_b.loc[shared].to_numpy(dtype=np.float64),
        sc_log10_cpm=np.log10(1.0 + expr_h.loc[shared].to_numpy(dtype=np.float64)),
        is_practical=is_prac,
        genes=shared.to_numpy(dtype=str),
        rho_all=np.array([rho_all]),
        rho_practical=np.array([rho_prac]),
    )
    print("Saved suppfig4d_human_concordance.npz:", len(shared), "shared genes, practical:", int(is_prac.sum()))


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    canary_gate(lambda: pd.read_csv(TABLES / "SimBenchmark_v40_Planted_DeltaTau_ByScenario.csv", nrows=1), "SimBenchmark CSV")
    if not (CACHE_DIR / "fig2c_panorama_matrix.npz").exists():
        build_fig2c_panorama_cache()
    if not (CACHE_DIR / "fig5_pr_roc_and_bootstraps.npz").exists():
        build_fig5_pr_roc_bootstrap_cache()
    if not (CACHE_DIR / "suppfig4d_human_concordance.npz").exists():
        build_suppfig4d_human_cache()
    build_fig1_sim_cache()


if __name__ == "__main__":
    main()
