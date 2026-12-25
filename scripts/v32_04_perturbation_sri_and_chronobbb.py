from gate import gate, gpu_gate, canary_gate, retry_limit
import json
import time
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy import special, stats

import chronospec as cs

ROOT = Path(__file__).resolve().parents[1]
TENSOR_DIR = ROOT / "data" / "stage0_tensors"
TABLES_DIR = ROOT / "tables"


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

    df_null = pd.DataFrame({
        "trial": np.arange(1, n_trials + 1),
        "naive_shared_vehicle_sri": np.round(naive_arr, 5),
        "chronospec_split_vehicle_sri_perp": np.round(split_arr, 5),
    })
    df_null.to_csv(TENSOR_DIR / "gate_g3_placebo_null_800trials.csv", index=False, encoding="utf-8")

    return {
        "n_trials": n_trials,
        "p_genes": p_dim,
        "n_donors_per_arm": 4,
        "naive_shared_vehicle_mean": round(float(naive_arr.mean()), 4),
        "naive_shared_vehicle_sd": round(float(naive_arr.std(ddof=1)), 4),
        "naive_t_stat": round(float(t_naive.statistic), 3),
        "naive_p_vs_zero": float(t_naive.pvalue),
        "naive_false_positive_fraction_gt0": round(float((naive_arr > 0).mean()), 4),
        "split_vehicle_sri_perp_mean": round(float(split_arr.mean()), 4),
        "split_vehicle_sri_perp_sd": round(float(split_arr.std(ddof=1)), 4),
        "split_t_stat": round(float(t_split.statistic), 3),
        "split_p_vs_zero": round(float(t_split.pvalue), 4),
        "split_positive_fraction": round(float((split_arr > 0).mean()), 4),
    }


def compute_whole_tissue_vs_lineage_sri() -> tuple[pd.DataFrame, list[dict]]:
    """Synthesize all 3 in vivo CNS perturbation cohorts, contrasting lineage-resolved SRI_perp vs confounded whole-tissue pseudobulk."""
    p1 = json.loads((TENSOR_DIR / "part1_ready_cohorts_audit.json").read_text(encoding="utf-8"))
    p247 = json.loads((TENSOR_DIR / "gse247339_restored_21d_audit.json").read_text(encoding="utf-8"))
    p226 = json.loads((TENSOR_DIR / "gse226207_swi_audit.json").read_text(encoding="utf-8"))

    rows = []
    def _exact_floor(nv: int, nd: int) -> tuple[float, bool]:
        c_tot = special.comb(int(nv) + int(nd), int(nv), exact=True)
        pf = round(1.0 / c_tot, 4) if c_tot > 1 else 1.0
        return pf, bool(pf > 0.050001)

    for r in p247.get("t4_sri_perp", []):
        pf, uf = _exact_floor(r["n_veh"], r["n_drug"])
        rows.append({
            "dataset": "GSE247339",
            "intervention": "Levothyroxine (T4)",
            "cohort_arm": r.get("cohort", f"GSE247339_T4_{r.get('time','21d')}"),
            "region": r["region"],
            "time": r.get("time", "21d"),
            "sham_anchor": r.get("sham_anchor", "contemporaneous_21d_sham"),
            "lineage": r["lineage"],
            "n_sham": r["n_sham"],
            "n_veh": r["n_veh"],
            "n_drug": r["n_drug"],
            "sri_perp": round(float(r["sri_perp"]), 4),
            "p_perm_twosided": round(float(r["p_perm_twosided"]), 4),
            "p_min_achievable": pf,
            "underpowered_exact_flag": uf,
            "shrinkage_lambda": round(float(r["shrinkage_lambda"]), 4),
        })

    for r in p226["inh_sri_perp"]:
        pf, uf = _exact_floor(r["n_veh"], r["n_drug"])
        rows.append({
            "dataset": "GSE226207",
            "intervention": "Targeted Small-Molecule Inhibitor (INH)",
            "cohort_arm": r["cohort"],
            "region": r["region"],
            "time": r["time"],
            "sham_anchor": "contemporaneous_0h_intact",
            "lineage": r["lineage"],
            "n_sham": r["n_sham"],
            "n_veh": r["n_veh"],
            "n_drug": r["n_drug"],
            "sri_perp": round(float(r["sri_perp"]), 4),
            "p_perm_twosided": round(float(r["p_perm_twosided"]), 4),
            "p_min_achievable": pf,
            "underpowered_exact_flag": uf,
            "shrinkage_lambda": round(float(r["shrinkage_lambda"]), 4),
        })

    for r in p1["GSE180862_Brain"]["humanin_24h_sri_perp"]:
        pf, uf = _exact_floor(r["n_veh"], r["n_drug"])
        rows.append({
            "dataset": "GSE180862",
            "intervention": "Humanin Peptide (HN)",
            "cohort_arm": r["cohort"],
            "region": r["region"],
            "time": "24h",
            "sham_anchor": "contemporaneous_0h_sham",
            "lineage": r["lineage"],
            "n_sham": r["n_sham"],
            "n_veh": r["n_veh"],
            "n_drug": r["n_drug"],
            "sri_perp": round(float(r["sri_perp"]), 4),
            "p_perm_twosided": round(float(r["p_perm_twosided"]), 4),
            "p_min_achievable": pf,
            "underpowered_exact_flag": uf,
            "shrinkage_lambda": round(float(r["shrinkage_lambda"]), 4),
        })

    # Compute whole-tissue pooled pseudobulk SRI_perp per (dataset, region, time) to demonstrate compositional masking!
    whole_tissue_summaries = []
    for ds_name, fn, cond_s, cond_v, cond_d, regs_tps in [
        ("GSE247339", "GSE247339_pseudobulk.h5ad", "Sham", "TBI", "T4", [("Hippocampus", "21d"), ("Cortex", "21d")]),
        ("GSE226207", "GSE226207_pseudobulk.h5ad", "Intact", "SWI_CTRL", "INH", [("Cortex_SWI", "3d"), ("Cortex_SWI", "5d")]),
        ("GSE180862", "GSE180862_pseudobulk.h5ad", "Sham", "TBI", "HN", [("Cortex", "24h"), ("Hippocampus", "24h")]),
    ]:
        pb = ad.read_h5ad(TENSOR_DIR / fn)
        obs = pb.obs.copy()
        X = np.asarray(pb.layers["counts"], dtype=float)
        # Pool all lineages within each donor!
        donor_df = obs.groupby(["donor", "region", "time", "condition"], observed=True).size().reset_index()
        donor_mats = []
        for _, dr in donor_df.iterrows():
            m = (obs["donor"] == dr["donor"]).to_numpy()
            s = X[m].sum(axis=0)
            donor_mats.append(np.log1p(s / max(s.sum(), 1.0) * 1e4))
        D_mat = np.vstack(donor_mats)

        for reg, tp in regs_tps:
            if ds_name == "GSE247339":
                i_s = np.flatnonzero((donor_df["region"] == reg) & (donor_df["time"] == "21d") & (donor_df["condition"] == cond_s))
            else:
                i_s = np.flatnonzero((donor_df["region"] == reg) & (donor_df["condition"] == cond_s))
            i_v = np.flatnonzero((donor_df["region"] == reg) & (donor_df["time"] == tp) & (donor_df["condition"] == cond_v))
            i_d = np.flatnonzero((donor_df["region"] == reg) & (donor_df["time"] == tp) & (donor_df["condition"] == cond_d))
            if len(i_s) >= 2 and len(i_v) >= 2 and len(i_d) >= 2:
                top_g = np.argsort(D_mat[i_s].mean(axis=0))[-200:]
                res_wt = cs.tl.sri_orthogonal(D_mat[np.ix_(i_s, top_g)], D_mat[np.ix_(i_v, top_g)], D_mat[np.ix_(i_d, top_g)], seed=42)
                sub_lin = [x for x in rows if x["dataset"] == ds_name and x["region"] == reg and x["time"] == tp]
                max_lin = max(sub_lin, key=lambda z: z["sri_perp"]) if sub_lin else None
                min_lin = min(sub_lin, key=lambda z: z["sri_perp"]) if sub_lin else None
                # Donor-weighted cross-lineage signed Z / Wilcoxon across lineages
                sri_vals = [z["sri_perp"] for z in sub_lin]
                whole_tissue_summaries.append({
                    "dataset": ds_name,
                    "region": reg,
                    "time": tp,
                    "whole_tissue_pooled_sri_perp": round(float(res_wt["sri_perp"]), 4),
                    "whole_tissue_p_perm": round(float(res_wt["p_perm_twosided"]), 4),
                    "top_responding_lineage": max_lin["lineage"] if max_lin else None,
                    "top_lineage_sri_perp": max_lin["sri_perp"] if max_lin else None,
                    "lowest_lineage": min_lin["lineage"] if min_lin else None,
                    "lowest_lineage_sri_perp": min_lin["sri_perp"] if min_lin else None,
                    "mean_lineage_sri_perp": round(float(np.mean(sri_vals)), 4) if sri_vals else None,
                })

    df_sri = pd.DataFrame(rows)
    df_sri.to_csv(TABLES_DIR / "TableS3_v32_InVivo_Perturbation_SRI_Perp_Ledger.csv", index=False, encoding="utf-8")
    return df_sri, whole_tissue_summaries


def build_chronobbb_2d_phase_ledger() -> pd.DataFrame:
    """Integrate live PubChem CNS MPO (Chrono-BBB) with Stage-0 ChronoSpec dynamic specificity for 2D translational triage."""
    bbb = pd.read_csv(TENSOR_DIR / "chronobbb_pubchem_compound_audit.csv")
    feat = pd.read_csv(TENSOR_DIR / "multicohort_cns_gene_chronospec_features.csv", index_col=0)

    merged_rows = []
    for _, r in bbb.iterrows():
        tg = str(r["target_gene"]).strip().upper()
        rec = dict(r)
        if tg in feat.index:
            fr = feat.loc[tg]
            tau0 = float(fr["cs_mean_tau0"]) if pd.notna(fr["cs_mean_tau0"]) else np.nan
            tau_min = float(fr["cs_min_tau_injury"]) if pd.notna(fr["cs_min_tau_injury"]) else np.nan
            tau_max = float(fr["cs_max_tau_injury"]) if pd.notna(fr["cs_max_tau_injury"]) else np.nan
            dtau = float(fr["cs_mean_delta_tau"]) if pd.notna(fr["cs_mean_delta_tau"]) else np.nan
            hum_sub = float(fr["cs_human_tau_subacute"]) if ("cs_human_tau_subacute" in fr and pd.notna(fr["cs_human_tau_subacute"])) else np.nan
        else:
            tau0 = tau_min = tau_max = dtau = hum_sub = np.nan

        mpo = float(r["cns_mpo_score_6"])
        # Unified post-injury triage specificity (matches Fig. 5e y-axis 1:1):
        # Targets with low baseline restriction (tau0 < 0.55) that collapse pan-cellularly (tau_min < 0.25)
        # are evaluated at their collapsed post-injury floor tau_min; lineage-restricted targets (tau0 >= 0.55)
        # are evaluated at their retained post-injury lineage specificity tau_max.
        is_pan_collapsed = np.isfinite(tau0) and (tau0 < 0.55) and np.isfinite(tau_min) and (tau_min < 0.25)
        tau_triage = tau_min if is_pan_collapsed else tau_max

        if np.isfinite(tau_triage) and tau_triage < 0.35 and mpo >= 3.3:
            quad = "Q4_Pleiotropic_OffTarget_Hazard (High BBB MPO, Pan-Lineage De-Specialized Target — e.g. Progesterone/Valproate)"
        elif np.isfinite(tau_triage) and tau_triage >= 0.60 and mpo < 3.0:
            quad = "Q2_Delivery_Mismatch_Barrier_Locked (High Lineage Specificity, Intact-BBB Impermeable — Requires Prodrug or <24h Breach)"
        elif np.isfinite(tau_triage) and tau_triage >= 0.60 and mpo >= 3.3:
            quad = "Q1_Stage_and_BBB_Aligned_Subacute_Precision (Niche-Restricted Specificity + Intact-BBB Penetrant/Transported)"
        else:
            quad = "Q3_Intermediate_Window_Restricted"

        rec["cs_mean_tau0"] = round(tau0, 4) if np.isfinite(tau0) else np.nan
        rec["cs_min_tau_injury"] = round(tau_min, 4) if np.isfinite(tau_min) else np.nan
        rec["cs_max_tau_injury"] = round(tau_max, 4) if np.isfinite(tau_max) else np.nan
        rec["cs_triage_specificity"] = round(tau_triage, 4) if np.isfinite(tau_triage) else np.nan
        rec["cs_mean_delta_tau"] = round(dtau, 4) if np.isfinite(dtau) else np.nan
        rec["cs_human_subacute_tau"] = round(hum_sub, 4) if np.isfinite(hum_sub) else np.nan
        rec["translational_2d_quadrant"] = quad
        merged_rows.append(rec)

    df_bbb = pd.DataFrame(merged_rows)
    df_bbb.to_csv(TABLES_DIR / "TableS4_v32_ChronoBBB_Physicochemical_Triage_Ledger.csv", index=False, encoding="utf-8")
    return df_bbb


def main():
    canary_gate(lambda: (TENSOR_DIR / "gse247339_restored_21d_audit.json").exists(), "Verify GSE247339 restored 21d audit exists")
    t0 = time.time()
    null_audit = simulate_placebo_null_bias_audit(n_trials=800)
    df_sri, wt_vs_lin = compute_whole_tissue_vs_lineage_sri()
    df_bbb = build_chronobbb_2d_phase_ledger()

    out = {
        "gate_g3_placebo_null_800trials": null_audit,
        "n_lineage_sri_evaluations": int(len(df_sri)),
        "whole_tissue_vs_lineage_resolved_comparison": wt_vs_lin,
        "chronobbb_2d_quadrants": df_bbb[["compound", "target_gene", "cns_mpo_score_6", "cs_max_tau_injury", "cs_min_tau_injury", "translational_2d_quadrant"]].to_dict(orient="records"),
        "wall_sec": round(time.time() - t0, 2),
    }
    (TENSOR_DIR / "step7_gate_g3_sri_and_chronobbb_synthesis.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[Gate G3 Placebo Null Audit]", json.dumps(null_audit, indent=2), flush=True)
    print("[Whole-Tissue vs Lineage SRI_perp]", json.dumps(wt_vs_lin, indent=2), flush=True)
    print(f"=== STEP 7 (SRI_PERP 3-COHORT SYNTHESIS + CHRONO-BBB 2D PHASE PLANE) COMPLETE IN {out['wall_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
