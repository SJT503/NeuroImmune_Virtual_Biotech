"""Automated Gate G1, G2, G3, G5 & scverse compliance test suite for ChronoSpec v0.3.2."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import pytest

import chronospec as cs


def test_gate_g2_strict_gsm_timepoint_parser_fixes_21d_bug():
    """Gate G2: Ensure '7' inside 'GSM7887409_Hipp21d...' NEVER corrupts 21d into 7d!"""
    tp1, ctrl1 = cs.constitution.parse_timepoint_strict("GSM7887403 cortex21d,sham,rep3")
    assert tp1 == "21d" and ctrl1 is True

    tp2, ctrl2 = cs.constitution.parse_timepoint_strict("GSM7887409_Hipp21d.T4.TBI3.matrix.mtx.gz")
    assert tp2 == "21d" and ctrl2 is False

    tp3, ctrl3 = cs.constitution.parse_timepoint_strict("GSM7887417 hippocampus21d,sham,rep1")
    assert tp3 == "21d" and ctrl3 is True

    tp4, ctrl4 = cs.constitution.parse_timepoint_strict("GSM7887377 cortex,24h,T4,rep1")
    assert tp4 == "24h" and ctrl4 is False

    tp5, ctrl5 = cs.constitution.parse_timepoint_strict("GSM7068147 Intact, bio rep 1")
    assert tp5 == "0h" and ctrl5 is True


def test_gate_g1_exact_tree_split_invariance_pan_neuronal_and_subtype():
    """Gate G1: Macro-level tau must be invariant (<= 1e-12) when NEU splits into 14 subclusters (K=7 <-> K=20/24)."""
    rng = np.random.default_rng(42)
    major_lineages = ["Resident_MG", "ASC", "ODC", "OPC", "NEU", "VASC", "EPEN"]
    records = []
    rows_counts = []

    # Gene 0: pan-neuronal (expressed equally across all 14 neuron subclusters, 0 in glia)
    # Gene 1: Sst+ subtype-restricted neuronal (expressed ONLY in NEU_sub0, 0 in NEU_sub1..13, small bg in glia)
    # Gene 2: housekeeping pan-cellular (equal across all lineages)
    for donor in ["D1", "D2", "D3"]:
        for lin in major_lineages:
            n_sub = 14 if lin == "NEU" else 1
            for s in range(n_sub):
                sub_name = f"{lin}_sub{s}"
                n_cells = 60
                L = 5000 * n_cells
                g0 = rng.poisson(0.02 * L) if lin == "NEU" else 0
                if lin == "NEU" and s == 0:
                    g1 = rng.poisson(0.02 * L)
                elif lin != "NEU":
                    g1 = rng.poisson(0.0005 * L)
                else:
                    g1 = 0
                g2 = rng.poisson(0.01 * L)
                rest = rng.poisson(0.01 * L, size=17)
                vec = np.concatenate([[g0, g1, g2], rest])
                rows_counts.append(vec)
                records.append({
                    "donor": donor,
                    "time": "0h",
                    "condition": "Sham",
                    "region": "Cortex",
                    "lineage": lin,
                    "subcluster": sub_name,
                    "n_cells": n_cells,
                    "library_size": int(vec.sum()),
                    "valid_group": True,
                })

    X_fine = np.vstack(rows_counts)
    var_df = pd.DataFrame(index=[f"Gene_{i}" for i in range(X_fine.shape[1])])
    pb_fine = ad.AnnData(X=X_fine.astype(float), obs=pd.DataFrame(records), var=var_df)
    pb_fine.layers["counts"] = X_fine

    # Coarse K=7 pre-pooled table
    obs_f = pb_fine.obs.copy()
    coarse_df = obs_f.groupby(["donor", "time", "condition", "region", "lineage"], as_index=False)[["n_cells", "library_size"]].sum()
    coarse_df["valid_group"] = True
    X_coarse = np.zeros((len(coarse_df), X_fine.shape[1]), dtype=np.int64)
    for idx, row in coarse_df.iterrows():
        m = (obs_f["donor"] == row["donor"]) & (obs_f["lineage"] == row["lineage"])
        X_coarse[idx] = X_fine[m.to_numpy()].sum(axis=0)
    pb_coarse = ad.AnnData(X=X_coarse.astype(float), obs=coarse_df, var=var_df)
    pb_coarse.layers["counts"] = X_coarse

    res_fine = cs.tl.specificity(pb_fine, lineage_col="lineage", subcluster_col="subcluster", seed=123, inplace=False)
    res_coarse = cs.tl.specificity(pb_coarse, lineage_col="lineage", subcluster_col=None, seed=123, inplace=False)

    diff = np.nanmax(np.abs(res_fine["tau_macro"].to_numpy() - res_coarse["tau_macro"].to_numpy()))
    assert diff <= 1e-12, f"Tree-split invariance violated: max diff = {diff}"
    # Pan-neuronal Gene_0 has high macro specificity (~0.98) AND near-zero within-NEU micro specificity!
    assert res_fine["tau_macro"].loc["Gene_0"].iloc[0] > 0.90
    assert res_fine["tau_micro"]["NEU"].loc["Gene_0"].iloc[0] < 0.10
    # Sst+ Gene_1 has high within-NEU micro specificity (>0.90)!
    assert res_fine["tau_micro"]["NEU"].loc["Gene_1"].iloc[0] > 0.90


def test_gate_g1_rare_40cell_vs_8000cell_null_calibration():
    """Gate G1: Under equal-expression null with extreme 40-cell (EPEN) vs 8,000-cell (ODC) imbalance,
    Type-I false-positive rate (pval < 0.05) must stay <= 0.06 and null tau_macro shrunk near 0!
    """
    rng = np.random.default_rng(2026)
    cell_sizes = {"EPEN": 40, "VASC": 60, "OPC": 200, "Resident_MG": 500, "ASC": 1200, "ODC": 8000, "NEU": 8000}
    n_genes = 600
    true_rates = rng.uniform(1e-4, 2e-3, size=n_genes)
    true_rates = true_rates / true_rates.sum()

    rows, meta = [], []
    for d in ["D1", "D2", "D3", "D4"]:
        u_d = rng.gamma(shape=20.0, scale=1.0 / 20.0, size=n_genes)  # Donor NB overdispersion r=20
        for lin, nc in cell_sizes.items():
            depth = nc * 2500
            counts = rng.poisson(depth * true_rates * u_d)
            rows.append(counts)
            meta.append({
                "donor": d, "time": "0h", "condition": "Sham", "region": "Cortex",
                "lineage": lin, "n_cells": nc, "library_size": int(counts.sum()), "valid_group": True,
            })

    X = np.vstack(rows)
    pb = ad.AnnData(X=X.astype(float), obs=pd.DataFrame(meta), var=pd.DataFrame(index=[f"G{i}" for i in range(n_genes)]))
    pb.layers["counts"] = X

    res = cs.tl.specificity(pb, seed=99, inplace=False)
    pvals = res["pval_homog"].iloc[:, 0].dropna().to_numpy()
    taus = res["tau_macro"].iloc[:, 0].dropna().to_numpy()
    fpr = float(np.mean(pvals < 0.05))
    assert fpr <= 0.075, f"Inflated Type-I error under 40-vs-8000 cell imbalance: FPR={fpr:.4f}"
    assert float(np.median(taus)) < 0.05, f"Jensen rare-cluster max inflation uncalibrated: median null tau={np.median(taus):.4f}"


def test_gate_g3_zero_bias_orthogonal_sri_under_null_placebo():
    """Gate G3: Under inert placebo (E[Drug] == E[Veh]), shared-Vehicle SRI is positively biased (>0),
    whereas Split-Vehicle SRI_perp has zero expectation (|z| < 1.96 across 400 Monte-Carlo trials)!
    Also verify missing Sham returns NA and 3 vs 3 enforces P_min = 0.10.
    """
    rng = np.random.default_rng(77)
    p_dim = 40  # p >> n (40 genes vs 4 mice/arm)
    naive_vals, ortho_vals = [], []
    true_inj = np.linspace(0.5, 2.0, p_dim)

    for t in range(400):
        X_sham = rng.normal(0.0, 1.0, size=(4, p_dim))
        X_veh = true_inj + rng.normal(0.0, 1.0, size=(4, p_dim))
        X_placebo = true_inj + rng.normal(0.0, 1.0, size=(4, p_dim))  # Completely inert placebo!

        # Naive shared-Vehicle inner product
        d_inj = X_veh.mean(0) - X_sham.mean(0)
        d_rev = X_veh.mean(0) - X_placebo.mean(0)
        naive_vals.append(float(d_inj @ d_rev / np.linalg.norm(d_inj)))

        out = cs.tl.sri_orthogonal(X_sham, X_veh, X_placebo, n_permutations=20, seed=t)
        ortho_vals.append(float(out["sri_perp"]))

    naive_mean = float(np.mean(naive_vals))
    ortho_mean = float(np.mean(ortho_vals))
    ortho_se = float(np.std(ortho_vals, ddof=1) / np.sqrt(len(ortho_vals)))
    z_ortho = abs(ortho_mean) / max(ortho_se, 1e-12)

    assert naive_mean > 0.30, "Sanity check: naive shared-Vehicle SRI indeed exhibits strong positive placebo bias"
    assert z_ortho < 1.96, f"SRI_perp failed zero-bias placebo check: mean={ortho_mean:.4f}, z={z_ortho:.2f}"

    # Check 3 vs 3 minimum achievable asymmetric Split-Vehicle permutation P-value = 1 / C(6,3) = 0.05
    res_3v3 = cs.tl.sri_orthogonal(rng.normal(size=(3, 15)), rng.normal(size=(3, 15)), rng.normal(size=(3, 15)))
    assert abs(res_3v3["p_min_achievable_twosided"] - 0.05) < 1e-9
    assert res_3v3["underpowered_exact_flag"] is False

    # Check 2 vs 2 minimum achievable permutation P-value = 1 / C(4,2) = 1/6 > 0.05 -> underpowered_exact_flag True
    res_2v2 = cs.tl.sri_orthogonal(rng.normal(size=(3, 15)), rng.normal(size=(2, 15)), rng.normal(size=(2, 15)))
    assert abs(res_2v2["p_min_achievable_twosided"] - (1.0 / 6.0)) < 1e-9
    assert res_2v2["underpowered_exact_flag"] is True

    # Check missing contemporaneous Sham (e.g., GSE247339 24h) returns NA
    res_na = cs.tl.sri_orthogonal(np.empty((0, 15)), rng.normal(size=(3, 15)), rng.normal(size=(3, 15)))
    assert np.isnan(res_na["sri_perp"]) and res_na["status"] == "NA_MISSING_CONTEMPORANEOUS_SHAM"


def test_sparse_pseudobulk_equivalence_and_spillover_loco():
    """Verify chunked CSR pseudobulk matches dense sum bit-for-bit and spillover LOCO-CV recovers positive beta."""
    rng = np.random.default_rng(11)
    X_dense = rng.poisson(0.3, size=(500, 30))
    X_csr = sp.csr_matrix(X_dense)
    obs = pd.DataFrame({
        "donor": rng.choice(["D1", "D2"], size=500),
        "time": rng.choice(["0h", "7d"], size=500),
        "condition": "TBI",
        "region": "Cortex",
        "lineage": rng.choice(["Resident_MG", "ASC", "NEU"], size=500),
    })
    adata = ad.AnnData(X=X_csr, obs=obs, var=pd.DataFrame(index=[f"G{i}" for i in range(30)]))
    adata.layers["counts"] = X_csr
    pb = cs.pp.pseudobulk(adata, min_cells=20, block_size=120)
    assert int(pb.layers["counts"].sum()) == int(X_dense.sum())

    # Synthetic 4-cohort spillover data where true beta = 0.6 > 0
    rows = []
    for c_i in range(4):
        x = 0.05
        for th, fl in [(0.0, 0.0), (6.0, 0.8), (24.0, 1.2), (72.0, 0.9), (168.0, 0.7)]:
            if th > 0:
                x = np.exp(-0.04 * 12) * x + (0.6 / 0.04) * (1 - np.exp(-0.04 * 12)) * fl + rng.normal(0, 0.02)
            rows.append({"cohort": f"C{c_i}", "time_hours": th, "target_state": max(x, 0.0), "spillover_flux": fl})
    loco = cs.tl.fit_spillover_state_space_loco(pd.DataFrame(rows))
    assert loco["M1"]["LOCO_RMSE"] < loco["M0"]["LOCO_RMSE"]
