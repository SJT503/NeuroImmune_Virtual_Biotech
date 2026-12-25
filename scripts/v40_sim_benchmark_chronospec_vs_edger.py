from gate import gate, canary_gate, time_estimate_gate, retry_limit  # noqa: F401
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).absolute().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
SCRATCH_IO = ROOT / "scratch" / "sim_v40_routeA"
TABLES_DIR = ROOT / "tables"
TENSOR_DIR = ROOT / "data" / "stage0_tensors"
RSCRIPT_EXE = os.environ.get("RSCRIPT_EXE") or shutil.which("Rscript") or "Rscript"

sys.path.insert(0, str(SCRIPTS_DIR))
# Load the frozen v3.2 comparator directly from this project's archive.
from zipimport import zipimporter
legacy_src = str(ROOT / "manuscript/Additional_file_3_ChronoSpec_Software_v0.3.2.zip") + "/chronospec_pkg/src"
zipimporter(legacy_src)  # fail closed if the archive is missing
sys.path.insert(0, legacy_src)
import chronospec as cs
if not isinstance(cs.__loader__, zipimporter):
    raise RuntimeError("Expected the archived ChronoSpec baseline")
from chronospec_v40_prototype import (
    bh_fdr,
    classify_4way_mechanism,
    specificity_v40_longitudinal,
    yanai_tau,
)

LINEAGES_9 = list(cs.constitution.CNS_LEVEL1_LINEAGES)  # K = 9
CELLS_NOMINAL_9 = np.array([40, 80, 150, 400, 600, 1200, 2000, 3500, 8000], dtype=np.int64)
RARE_IDX = [0, 1, 2]       # 40, 80, 150 cells
ABUND_IDX = [5, 6, 7, 8]   # 1200, 2000, 3500, 8000 cells
BASE_OFF_H1AB = np.array([0.11, 0.12, 0.13, 0.14, 0.16, 0.17, 0.18, 0.19], dtype=np.float64)
BASE_OFF_H1C = np.array([0.68, 0.70, 0.72, 0.74, 0.76, 0.78, 0.80, 0.82], dtype=np.float64)


def lins_ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if np.sum(m) < 3:
        return np.nan
    yt, yp = y_true[m], y_pred[m]
    mt, mp = np.mean(yt), np.mean(yp)
    vt, vp = np.var(yt, ddof=0), np.var(yp, ddof=0)
    cov = np.mean((yt - mt) * (yp - mp))
    denom = vt + vp + (mt - mp) ** 2
    return float(2.0 * cov / denom) if denom > 1e-15 else np.nan


def build_planted_truth(
    n_genes: int,
    seed: int,
    include_trace_ambient: bool = False,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build exact ground-truth (G, K) expression rate matrices at t0 and t1 with verified Delta_tau."""
    rng = np.random.default_rng(seed)
    K = 9
    scale = n_genes / 1500.0

    def _cnt(x: int) -> int:
        return max(1, int(round(x * scale)))

    if include_trace_ambient:
        n_h0a, n_h0b_ab, n_h0b_ra, n_h0c, n_h0e = _cnt(250), _cnt(200), _cnt(175), _cnt(175), _cnt(400)
    else:
        n_h0a, n_h0b_ab, n_h0b_ra, n_h0c, n_h0e = _cnt(400), _cnt(300), _cnt(250), _cnt(250), 0

    n_h1a, n_h1b, n_h1c = _cnt(90), _cnt(90), _cnt(90)
    n_h1d = max(1, n_genes - (n_h0a + n_h0b_ab + n_h0b_ra + n_h0c + n_h0e + n_h1a + n_h1b + n_h1c))
    G_tot = n_h0a + n_h0b_ab + n_h0b_ra + n_h0c + n_h0e + n_h1a + n_h1b + n_h1c + n_h1d

    lam0 = np.zeros((G_tot, K), dtype=np.float64)
    lam1 = np.zeros((G_tot, K), dtype=np.float64)
    rows = []
    mean_rates = 10.0 ** rng.uniform(-4.6, -2.7, size=G_tot)
    g = 0

    def _assign_profile(r0_rel, r1_rel, regime, is_h0, is_h1_scalar, is_h1_vec,
                        target_dtau, dom_k, tier, abs_dtau_bin):
        nonlocal g
        factor = mean_rates[g] / np.mean(r0_rel)
        lam0[g] = r0_rel * factor
        lam1[g] = r1_rel * factor
        t0_true = float(yanai_tau(lam0[g]))
        t1_true = float(yanai_tau(lam1[g]))
        dt_true = t1_true - t0_true
        if np.isfinite(target_dtau) and abs(dt_true - target_dtau) > 1e-11:
            raise AssertionError(f"Planted dtau mismatch in {regime}: got {dt_true}, expected {target_dtau}")
        rows.append({
            "gene": f"G{g:04d}",
            "regime": regime,
            "is_exact_h0": is_h0,
            "is_h1_scalar": is_h1_scalar,
            "is_h1_vector": is_h1_vec,
            "tau0_true": t0_true,
            "tau1_true": t1_true,
            "dtau_true": dt_true,
            "abs_dtau_bin": abs_dtau_bin,
            "dom_k0": dom_k,
            "lineage_tier": tier,
            "mean_rate": float(mean_rates[g]),
        })
        g += 1

    for _ in range(n_h0a):
        r = np.ones(K, dtype=np.float64)
        _assign_profile(r, r.copy(), "H0a_Flat_Homogeneous", True, False, False, 0.0, -1, "Flat", 0.0)

    for count, pool, reg, tier in [
        (n_h0b_ab, ABUND_IDX, "H0b_Stable_Specific_Abundant", "Abundant_1200_8000"),
        (n_h0b_ra, RARE_IDX, "H0b_Stable_Specific_Rare", "Rare_40_150"),
    ]:
        for idx_i in range(count):
            dk = int(pool[idx_i % len(pool)])
            tau_t = 0.50 if (idx_i % 2 == 0) else 0.80
            off = np.full(K, 1.0 - tau_t, dtype=np.float64)
            off[dk] = 1.0
            _assign_profile(off, off.copy(), reg, True, False, False, 0.0, dk, tier, 0.0)

    for idx_i in range(n_h0c):
        pool = ABUND_IDX if (idx_i % 2 == 0) else RARE_IDX
        tier = "Abundant_1200_8000" if (idx_i % 2 == 0) else "Rare_40_150"
        dk = int(pool[idx_i % len(pool)])
        tau_t = 0.50 if ((idx_i // 2) % 2 == 0) else 0.80
        r0 = np.full(K, 1.0 - tau_t, dtype=np.float64)
        r0[dk] = 1.0
        _assign_profile(r0, 4.0 * r0, "H0c_Global_4x_Shift", True, False, False, 0.0, dk, tier, 0.0)

    for idx_i in range(n_h0e):
        dk = int(ABUND_IDX[idx_i % len(ABUND_IDX)])
        r0 = np.full(K, 0.002, dtype=np.float64)
        r0[dk] = 1.0
        r1 = r0.copy()
        others = [j for j in range(K) if j != dk]
        for oj in others[:6]:
            r1[oj] = 0.010
        _assign_profile(r0, r1, "H0e_Trace_Ambient_Drift", False, False, False, -0.006, dk, "Abundant_1200_8000", 0.006)

    deltas = [0.10, 0.25, 0.50]
    for idx_i in range(n_h1a):
        dl = deltas[idx_i % 3]
        is_rare = ((idx_i // 3) % 2 == 1)
        pool = RARE_IDX if is_rare else ABUND_IDX
        tier = "Rare_40_150" if is_rare else "Abundant_1200_8000"
        dk = int(pool[(idx_i // 6) % len(pool)])
        others = [j for j in range(K) if j != dk]
        r0 = np.ones(K, dtype=np.float64)
        perm_off = rng.permutation(BASE_OFF_H1AB)
        for oi, oj in enumerate(others):
            r0[oj] = perm_off[oi]
        r1 = r0.copy()
        gain_each = (8.0 / 6.0) * dl
        for rj in rng.choice(others, size=6, replace=False):
            r1[rj] = r0[rj] + gain_each
        _assign_profile(r0, r1, "H1a_Ectopic_Spillover_Gain", False, True, True, -dl, dk, tier, dl)

    for idx_i in range(n_h1b):
        dl = deltas[idx_i % 3]
        is_rare = ((idx_i // 3) % 2 == 1)
        pool = RARE_IDX if is_rare else ABUND_IDX
        tier = "Rare_40_150" if is_rare else "Abundant_1200_8000"
        dk = int(pool[(idx_i // 6) % len(pool)])
        others = [j for j in range(K) if j != dk]
        r0 = np.ones(K, dtype=np.float64)
        perm_off = rng.permutation(BASE_OFF_H1AB)
        for oi, oj in enumerate(others):
            r0[oj] = perm_off[oi]
        r1 = r0.copy()
        r1[dk] = 0.15 / (0.15 + dl)
        _assign_profile(r0, r1, "H1b_Dominant_Lineage_Loss", False, True, True, -dl, dk, tier, dl)

    for idx_i in range(n_h1c):
        dl = deltas[idx_i % 3]
        is_rare = ((idx_i // 3) % 2 == 1)
        pool = RARE_IDX if is_rare else ABUND_IDX
        tier = "Rare_40_150" if is_rare else "Abundant_1200_8000"
        dk = int(pool[(idx_i // 6) % len(pool)])
        others = [j for j in range(K) if j != dk]
        r0 = np.ones(K, dtype=np.float64)
        perm_off = rng.permutation(BASE_OFF_H1C)
        for oi, oj in enumerate(others):
            r0[oj] = perm_off[oi]
        r1 = r0.copy()
        r1[dk] = 0.75 / (0.75 - dl)
        _assign_profile(r0, r1, "H1c_Subacute_NeoSpecialization", False, True, True, +dl, dk, tier, dl)

    for idx_i in range(n_h1d):
        is_rare = (idx_i % 2 == 1)
        if is_rare:
            dk0, dk1, tier = int(ABUND_IDX[idx_i % len(ABUND_IDX)]), int(RARE_IDX[idx_i % len(RARE_IDX)]), "Rare_40_150"
        else:
            dk0, dk1, tier = int(ABUND_IDX[idx_i % len(ABUND_IDX)]), int(ABUND_IDX[(idx_i + 1) % len(ABUND_IDX)]), "Abundant_1200_8000"
        others0 = [j for j in range(K) if j != dk0]
        others1 = [j for j in range(K) if j != dk1]
        r0, r1 = np.ones(K, dtype=np.float64), np.ones(K, dtype=np.float64)
        perm_off = rng.permutation(BASE_OFF_H1AB)
        for oi, oj in enumerate(others0):
            r0[oj] = perm_off[oi]
        for oi, oj in enumerate(others1):
            r1[oj] = perm_off[oi]
        _assign_profile(r0, r1, "H1d_Dominant_Lineage_Swap", False, False, True, 0.0, dk0, tier, 0.0)

    return lam0, lam1, pd.DataFrame(rows)


def simulate_sc_and_pseudobulk(
    lam0: np.ndarray,
    lam1: np.ndarray,
    D: int,
    phi_t0: float,
    phi_t1: float,
    depth_scale_t1: float,
    seed: int,
    cells_override: np.ndarray = None,
    compute_seismic: bool = True,
) -> Dict[str, object]:
    """Generate exact single-cell -> pseudobulk NB counts + exact single-cell seismic moments."""
    rng = np.random.default_rng(seed)
    G, K = lam0.shape
    base_cells = CELLS_NOMINAL_9 if cells_override is None else cells_override

    rows_Y, rows_obs = [], []
    seism_s1 = np.zeros((2, D, K, G), dtype=np.float64)
    seism_s2 = np.zeros((2, D, K, G), dtype=np.float64)
    seism_nz = np.zeros((2, D, K, G), dtype=np.float64)
    seism_nc_mom = np.zeros((2, D, K), dtype=np.float64)
    seism_nc_true = np.zeros((2, D, K), dtype=np.float64)
    max_tile_cells = 400

    for s_i, (t_lab, lam_s, phi_s, d_scale) in enumerate([
        ("t0", lam0, phi_t0, 1.0),
        ("t1", lam1, phi_t1, depth_scale_t1),
    ]):
        shape_bio = 1.0 / max(phi_s, 1e-4)
        for d_i in range(D):
            don_name = f"{t_lab}_d{d_i}"
            u_d = rng.lognormal(-0.5 * (0.20 ** 2), 0.20, size=G)
            f_depth = float(rng.lognormal(0.0, 0.22)) * d_scale
            for k_i in range(K):
                nc = int(max(25, round(base_cells[k_i] * rng.lognormal(0.0, 0.12))))
                if cells_override is not None and k_i == 0:
                    nc = int(cells_override[0])
                ell = rng.lognormal(np.log(1800.0 * f_depth) - 0.5 * (0.45 ** 2), 0.45, size=nc)
                L_tot = float(np.sum(ell))
                g_bio = rng.gamma(shape=shape_bio, scale=phi_s, size=G)
                lam_dk = lam_s[:, k_i] * u_d * g_bio

                if compute_seismic:
                    nc_sim = min(nc, max_tile_cells)
                    ell_sim = ell[:nc_sim]
                    X_cg = rng.poisson((ell_sim[:, None] * lam_dk[None, :]).astype(np.float64))
                    y_sim = X_cg.sum(axis=0, dtype=np.int64)
                    if nc > nc_sim:
                        L_rest = float(np.sum(ell[nc_sim:]))
                        y_pb = y_sim + rng.poisson(L_rest * lam_dk).astype(np.int64)
                    else:
                        y_pb = y_sim
                    scale_c = (1e4 / np.maximum(ell_sim, 300.0))[:, None]
                    E_cg = np.log1p(X_cg * scale_c)
                    seism_s1[s_i, d_i, k_i] = E_cg.sum(axis=0)
                    seism_s2[s_i, d_i, k_i] = np.sum(E_cg * E_cg, axis=0)
                    seism_nz[s_i, d_i, k_i] = (X_cg > 0).sum(axis=0)
                    seism_nc_mom[s_i, d_i, k_i] = float(nc_sim)
                    seism_nc_true[s_i, d_i, k_i] = float(nc)
                else:
                    y_pb = rng.poisson(L_tot * lam_dk).astype(np.int64)

                rows_Y.append(y_pb)
                rows_obs.append({
                    "donor": don_name,
                    "time": t_lab,
                    "lineage": LINEAGES_9[k_i],
                    "n_cells": nc,
                    "library_size": int(round(L_tot)),
                    "valid_group": bool(nc >= 40),
                })

    Y_mat = np.vstack(rows_Y)
    pb = ad.AnnData(
        X=Y_mat.astype(np.float64),
        obs=pd.DataFrame(rows_obs, index=[f"pb_{i:04d}" for i in range(len(rows_obs))]),
        var=pd.DataFrame(index=[f"G{i:04d}" for i in range(G)]),
    )
    pb.layers["counts"] = Y_mat
    return {
        "pb": pb,
        "seism_s1": seism_s1,
        "seism_s2": seism_s2,
        "seism_nz": seism_nz,
        "seism_nc_mom": seism_nc_mom,
        "seism_nc_true": seism_nc_true,
    }


def eval_m1_plugin_yanai(pb: ad.AnnData) -> Dict[str, object]:
    """M1: Fixed-macro-lineage pooled CPM Yanai tau + delete-1 donor jackknife t_{2D-2} test."""
    Y = np.asarray(pb.layers["counts"], dtype=np.float64)
    obs = pb.obs.reset_index(drop=True)
    G = Y.shape[1]
    lins = sorted(obs["lineage"].unique())
    K = len(lins)

    def _stratum_rates_and_jk(t_lab: str):
        m_t = (obs["time"] == t_lab).to_numpy()
        obs_t = obs.loc[m_t]
        Y_t = Y[m_t]
        L_t = obs_t["library_size"].to_numpy(dtype=np.float64)
        donors = sorted(obs_t["donor"].unique())
        D_s = len(donors)
        R_full = np.zeros((G, K), dtype=np.float64)
        for ki, l in enumerate(lins):
            mk = (obs_t["lineage"] == l).to_numpy()
            R_full[:, ki] = Y_t[mk].sum(axis=0) / max(L_t[mk].sum(), 1.0)
        jk = np.zeros((D_s, G), dtype=np.float64)
        for di, dn in enumerate(donors):
            md = (obs_t["donor"] != dn).to_numpy()
            R_d = np.zeros((G, K), dtype=np.float64)
            for ki, l in enumerate(lins):
                mk = md & (obs_t["lineage"] == l).to_numpy()
                R_d[:, ki] = Y_t[mk].sum(axis=0) / max(L_t[mk].sum(), 1.0)
            jk[di] = yanai_tau(R_d)
        var_jk = ((D_s - 1.0) / D_s) * np.sum((jk - np.mean(jk, axis=0, keepdims=True)) ** 2, axis=0)
        return R_full, var_jk, D_s, Y_t.sum(axis=0)

    R0, v0, D0, tot0 = _stratum_rates_and_jk("t0")
    R1, v1, D1, tot1 = _stratum_rates_and_jk("t1")
    obs_g = ((tot0 + tot1) >= 15.0) & (tot0 >= 1.0) & (tot1 >= 1.0)
    mech = classify_4way_mechanism(R0, R1)
    dtau = np.where(obs_g, mech["delta_tau"], np.nan)
    se = np.sqrt(np.maximum(v0 + v1, 1e-12))
    df = max(D0 + D1 - 2, 2)
    pval = np.where(obs_g, 2.0 * stats.t.sf(np.abs(dtau) / se, df=df), np.nan)
    t_c = stats.t.ppf(0.975, df=df)
    return {
        "tau0": np.where(obs_g, mech["tau_t0"], np.nan),
        "tau1": np.where(obs_g, mech["tau_t1"], np.nan),
        "dtau": dtau,
        "ci_lo": np.where(obs_g, np.clip(dtau - t_c * se, -1.0, 1.0), np.nan),
        "ci_hi": np.where(obs_g, np.clip(dtau + t_c * se, -1.0, 1.0), np.nan),
        "pval": pval,
        "qval": bh_fdr(pval),
        "mech": np.where(obs_g, mech["mechanism"], "NA"),
    }


def eval_m5_seismic(sim_dict: Dict[str, object]) -> Dict[str, object]:
    """M5: Exact published seismic Eqs. (2)-(4) single-cell specificity shift + donor Welch t-test."""
    s1 = sim_dict["seism_s1"]
    s2 = sim_dict["seism_s2"]
    nz = sim_dict["seism_nz"]
    nc_m = sim_dict["seism_nc_mom"]
    nc_t = sim_dict["seism_nc_true"]
    _, D, K, G = s1.shape

    def _seismic_scores(sum1_kg, sum2_kg, nz_kg, n_mom_k, n_true_k):
        mean_c = sum1_kg / np.maximum(n_mom_k[:, None], 1.0)
        var_c = np.maximum(sum2_kg / np.maximum(n_mom_k[:, None], 1.0) - mean_c ** 2, 0.0)
        r_c = nz_kg / np.maximum(n_mom_k[:, None], 1.0)

        tot_n_m = np.sum(n_mom_k)
        tot_n_t = np.sum(n_true_k)
        tot_s1 = np.sum(sum1_kg, axis=0, keepdims=True)
        tot_s2 = np.sum(sum2_kg, axis=0, keepdims=True)

        n_oth_m = np.maximum(tot_n_m - n_mom_k[:, None], 1.0)
        n_oth_t = np.maximum(tot_n_t - n_true_k[:, None], 1.0)
        mean_o = (tot_s1 - sum1_kg) / n_oth_m
        var_o = np.maximum((tot_s2 - sum2_kg) / n_oth_m - mean_o ** 2, 0.0)

        se_diff = np.sqrt(var_c / np.maximum(n_true_k[:, None], 1.0) + var_o / n_oth_t + 1e-12)
        p_c = stats.norm.cdf((mean_c - mean_o) / se_diff)
        pr = p_c * r_c
        denom = np.sum(pr, axis=0, keepdims=True)
        return np.where(denom > 1e-15, pr / np.maximum(denom, 1e-15), 0.0)

    s_arm0 = _seismic_scores(s1[0].sum(0), s2[0].sum(0), nz[0].sum(0), nc_m[0].sum(0), nc_t[0].sum(0))
    s_arm1 = _seismic_scores(s1[1].sum(0), s2[1].sum(0), nz[1].sum(0), nc_m[1].sum(0), nc_t[1].sum(0))
    max0, max1 = np.max(s_arm0, axis=0), np.max(s_arm1, axis=0)

    don_s0 = np.zeros((D, G), dtype=np.float64)
    don_s1 = np.zeros((D, G), dtype=np.float64)
    for d in range(D):
        don_s0[d] = np.max(_seismic_scores(s1[0, d], s2[0, d], nz[0, d], nc_m[0, d], nc_t[0, d]), axis=0)
        don_s1[d] = np.max(_seismic_scores(s1[1, d], s2[1, d], nz[1, d], nc_m[1, d], nc_t[1, d]), axis=0)

    t_res = stats.ttest_ind(don_s1, don_s0, axis=0, equal_var=False)
    pval = np.asarray(t_res.pvalue, dtype=np.float64)
    pval = np.where(np.isfinite(pval), pval, 1.0)
    return {"tau0": max0, "tau1": max1, "dtau": max1 - max0, "pval": pval, "qval": bh_fdr(pval)}


def eval_m6_chronospec_v32(pb: ad.AnnData) -> Dict[str, object]:
    """M6: Exact unmodified chronospec.tl.specificity v0.3.2."""
    res = cs.tl.specificity(pb, lineage_col="lineage", stratum_cols=("time",), donor_col="donor", seed=42, inplace=False)
    t0 = res["tau_macro"]["t0"].to_numpy(dtype=np.float64)
    t1 = res["tau_macro"]["t1"].to_numpy(dtype=np.float64)
    dtau = t1 - t0
    q0 = res["qval_homog"]["t0"].to_numpy(dtype=np.float64)
    q1 = res["qval_homog"]["t1"].to_numpy(dtype=np.float64)
    v32_call = np.isfinite(dtau) & (np.abs(dtau) >= 0.15) & (np.minimum(q0, q1) < 0.05)
    return {
        "tau0": t0,
        "tau1": t1,
        "dtau": dtau,
        "tau0_ci_lo": res["tau_ci_low"]["t0"].to_numpy(dtype=np.float64),
        "tau0_ci_hi": res["tau_ci_high"]["t0"].to_numpy(dtype=np.float64),
        "v32_call": v32_call,
        "score_abs_dtau": np.where(np.isfinite(dtau), np.abs(dtau), 0.0),
    }


def export_for_r(pb: ad.AnnData, prefix: Path) -> Tuple[str, str, str]:
    Y = np.asarray(pb.layers["counts"], dtype=np.int64)
    cols = [f"s{i:03d}" for i in range(Y.shape[0])]
    counts_csv = prefix.with_name(prefix.name + "_counts.csv")
    meta_csv = prefix.with_name(prefix.name + "_meta.csv")
    out_csv = prefix.with_name(prefix.name + "_r_out.csv")
    pd.DataFrame(Y.T, index=pb.var_names, columns=cols).to_csv(counts_csv)
    pb.obs[["donor", "time", "lineage", "n_cells", "library_size"]].assign(sample_id=cols).to_csv(meta_csv, index=False)
    return (
        str(counts_csv.relative_to(ROOT)).replace("\\", "/"),
        str(meta_csv.relative_to(ROOT)).replace("\\", "/"),
        str(out_csv.relative_to(ROOT)).replace("\\", "/"),
    )


def compute_method_metrics(
    truth: pd.DataFrame,
    method: str,
    tau0=None,
    tau1=None,
    dtau=None,
    ci_lo=None,
    ci_hi=None,
    pval=None,
    qval=None,
    call_mask=None,
    rank_score=None,
    mech_pred=None,
    tau0_ci_lo=None,
    tau0_ci_hi=None,
) -> Dict[str, object]:
    """Compute standardized accuracy, calibration, power, AUPRC, and 4-way mechanism metrics."""
    reg = truth["regime"].to_numpy()
    t0_tr = truth["tau0_true"].to_numpy()
    dt_tr = truth["dtau_true"].to_numpy()
    is_h0 = truth["is_exact_h0"].to_numpy(dtype=bool)
    is_h1_sc = truth["is_h1_scalar"].to_numpy(dtype=bool)
    is_h1_vec = truth["is_h1_vector"].to_numpy(dtype=bool)
    is_rare = (truth["lineage_tier"] == "Rare_40_150").to_numpy()

    rec = {"method": method}

    if tau0 is not None and dtau is not None:
        m_est = np.isfinite(dtau) & np.isfinite(tau0)
        rec["tau0_rmse"] = float(np.sqrt(np.mean((tau0[m_est] - t0_tr[m_est]) ** 2)))
        rec["tau0_ccc"] = lins_ccc(t0_tr[m_est], tau0[m_est])
        m_h0a = m_est & (reg == "H0a_Flat_Homogeneous")
        rec["tau0_bias_h0a"] = float(np.mean(tau0[m_h0a] - t0_tr[m_h0a])) if np.any(m_h0a) else np.nan
        m_h0b_r = m_est & (reg == "H0b_Stable_Specific_Rare")
        rec["tau0_bias_rare_h0b"] = float(np.mean(tau0[m_h0b_r] - t0_tr[m_h0b_r])) if np.any(m_h0b_r) else np.nan
        rec["dtau_rmse"] = float(np.sqrt(np.mean((dtau[m_est] - dt_tr[m_est]) ** 2)))
        rec["dtau_mae"] = float(np.mean(np.abs(dtau[m_est] - dt_tr[m_est])))
        rec["dtau_ccc"] = lins_ccc(dt_tr[m_est], dtau[m_est])
        rec["dtau_spearman"] = float(stats.spearmanr(dt_tr[m_est], dtau[m_est]).statistic) if np.sum(m_est) > 5 else np.nan
        m_h0_e = m_est & is_h0
        rec["dtau_bias_h0"] = float(np.mean(dtau[m_h0_e])) if np.any(m_h0_e) else np.nan
        rec["dtau_rmse_h0"] = float(np.sqrt(np.mean(dtau[m_h0_e] ** 2))) if np.any(m_h0_e) else np.nan
        m_h1_r = m_est & is_h1_sc & is_rare
        rec["dtau_rmse_rare_h1"] = float(np.sqrt(np.mean((dtau[m_h1_r] - dt_tr[m_h1_r]) ** 2))) if np.any(m_h1_r) else np.nan
        rec["dtau_ccc_rare_h1"] = lins_ccc(dt_tr[m_h1_r], dtau[m_h1_r]) if np.any(m_h1_r) else np.nan
    else:
        for k in ("tau0_rmse", "tau0_ccc", "tau0_bias_h0a", "tau0_bias_rare_h0b", "dtau_rmse", "dtau_mae",
                  "dtau_ccc", "dtau_spearman", "dtau_bias_h0", "dtau_rmse_h0", "dtau_rmse_rare_h1", "dtau_ccc_rare_h1"):
            rec[k] = np.nan

    if ci_lo is not None and ci_hi is not None:
        m_ci = np.isfinite(ci_lo) & np.isfinite(ci_hi)
        cov = (dt_tr >= ci_lo - 1e-12) & (dt_tr <= ci_hi + 1e-12)
        rec["ci95_cov_all"] = float(np.mean(cov[m_ci])) if np.any(m_ci) else np.nan
        rec["ci95_cov_h0"] = float(np.mean(cov[m_ci & is_h0])) if np.any(m_ci & is_h0) else np.nan
        rec["ci95_cov_h1"] = float(np.mean(cov[m_ci & is_h1_sc])) if np.any(m_ci & is_h1_sc) else np.nan
    else:
        rec["ci95_cov_all"] = rec["ci95_cov_h0"] = rec["ci95_cov_h1"] = np.nan

    if tau0_ci_lo is not None and tau0_ci_hi is not None:
        m_t0c = np.isfinite(tau0_ci_lo) & np.isfinite(tau0_ci_hi) & (reg == "H0a_Flat_Homogeneous")
        rec["tau0_ci95_cov_h0a"] = float(np.mean((t0_tr[m_t0c] >= tau0_ci_lo[m_t0c] - 1e-12) & (t0_tr[m_t0c] <= tau0_ci_hi[m_t0c] + 1e-12))) if np.any(m_t0c) else np.nan
    else:
        rec["tau0_ci95_cov_h0a"] = np.nan

    if pval is not None:
        mp = np.isfinite(pval)
        for nm, sub_m in [
            ("fpr_p005_all_h0", mp & is_h0),
            ("fpr_p005_h0a", mp & (reg == "H0a_Flat_Homogeneous")),
            ("fpr_p005_h0b_abund", mp & (reg == "H0b_Stable_Specific_Abundant")),
            ("fpr_p005_h0b_rare", mp & (reg == "H0b_Stable_Specific_Rare")),
            ("fpr_p005_h0c_4x", mp & (reg == "H0c_Global_4x_Shift")),
            ("fpr_p005_h0e_trace", mp & (reg == "H0e_Trace_Ambient_Drift")),
        ]:
            rec[nm] = float(np.mean(pval[sub_m] < 0.05)) if np.any(sub_m) else np.nan
    else:
        for nm in ("fpr_p005_all_h0", "fpr_p005_h0a", "fpr_p005_h0b_abund", "fpr_p005_h0b_rare", "fpr_p005_h0c_4x", "fpr_p005_h0e_trace"):
            rec[nm] = np.nan

    if call_mask is None and qval is not None:
        calls = np.isfinite(qval) & (qval < 0.05)
        eval_m = np.isfinite(qval)
    elif call_mask is not None:
        calls = np.asarray(call_mask, dtype=bool)
        eval_m = np.isfinite(qval) if qval is not None else np.ones(len(calls), dtype=bool)
        calls = calls & eval_m
    else:
        calls = np.zeros(len(reg), dtype=bool)
        eval_m = np.zeros(len(reg), dtype=bool)

    # H0e has a small real effect and is evaluated separately under stress.
    is_scalar_null = is_h0 | (reg == "H1d_Dominant_Lineage_Swap")
    sc_mask = eval_m & (is_scalar_null | is_h1_sc)
    tp_sc = int(np.sum(calls & is_h1_sc & eval_m))
    fp_sc = int(np.sum(calls & is_scalar_null & eval_m))
    n_h1_sc = int(np.sum(is_h1_sc & eval_m))
    rec["realized_fdp_scalar"] = float(fp_sc / (tp_sc + fp_sc)) if (tp_sc + fp_sc) > 0 else 0.0
    rec["tpr_q005_scalar"] = float(tp_sc / n_h1_sc) if n_h1_sc > 0 else np.nan

    m_h1r = is_h1_sc & is_rare & eval_m
    m_h1a = is_h1_sc & (~is_rare) & eval_m
    rec["tpr_q005_rare_h1"] = float(np.mean(calls[m_h1r])) if np.any(m_h1r) else np.nan
    rec["tpr_q005_abund_h1"] = float(np.mean(calls[m_h1a])) if np.any(m_h1a) else np.nan

    fp_vec = int(np.sum(calls & is_h0 & eval_m))
    tp_vec = int(np.sum(calls & is_h1_vec & eval_m))
    n_h1_vec = int(np.sum(is_h1_vec & eval_m))
    rec["realized_fdp_vector"] = float(fp_vec / (tp_vec + fp_vec)) if (tp_vec + fp_vec) > 0 else 0.0
    rec["tpr_q005_vector"] = float(tp_vec / n_h1_vec) if n_h1_vec > 0 else np.nan
    m_h1d = (reg == "H1d_Dominant_Lineage_Swap") & eval_m
    rec["tpr_q005_h1d_swap"] = float(np.mean(calls[m_h1d])) if np.any(m_h1d) else np.nan
    m_h0e = (reg == "H0e_Trace_Ambient_Drift") & eval_m
    rec["call_rate_q005_h0e_trace"] = float(np.mean(calls[m_h0e])) if np.any(m_h0e) else np.nan

    if rank_score is None and pval is not None:
        score = -np.log10(np.clip(np.where(np.isfinite(pval), pval, 1.0), 1e-300, 1.0))
    elif rank_score is not None:
        score = np.where(np.isfinite(rank_score), rank_score, 0.0)
    else:
        score = np.zeros(len(reg), dtype=np.float64)

    if np.any(is_h1_sc & sc_mask) and np.any(is_scalar_null & sc_mask):
        rec["auprc_scalar"] = float(average_precision_score(is_h1_sc[sc_mask], score[sc_mask]))
        rec["auroc_scalar"] = float(roc_auc_score(is_h1_sc[sc_mask], score[sc_mask]))
    else:
        rec["auprc_scalar"] = rec["auroc_scalar"] = np.nan

    sc_rare = eval_m & (is_scalar_null | (is_h1_sc & is_rare))
    rec["auprc_rare_h1"] = float(average_precision_score((is_h1_sc & is_rare)[sc_rare], score[sc_rare])) if (np.any(is_h1_sc & is_rare & sc_rare) and np.any(is_scalar_null & sc_rare)) else np.nan

    vec_mask = eval_m & (is_h0 | is_h1_vec)
    rec["auprc_vector"] = float(average_precision_score(is_h1_vec[vec_mask], score[vec_mask])) if (np.any(is_h1_vec & vec_mask) and np.any(is_h0 & vec_mask)) else np.nan

    # M7c is a binary decision rule. It has no new ranking or unadjusted test.
    if call_mask is not None and pval is None and rank_score is None:
        for key in ("auprc_vector", "auprc_scalar", "auroc_scalar", "auprc_rare_h1"):
            rec[key] = np.nan

    if mech_pred is not None:
        m_h1m = is_h1_vec & (mech_pred != "NA")
        if np.any(m_h1m):
            y_t, y_p = reg[m_h1m], mech_pred[m_h1m]
            labels4 = ["H1a_Ectopic_Spillover_Gain", "H1b_Dominant_Lineage_Loss",
                       "H1c_Subacute_NeoSpecialization", "H1d_Dominant_Lineage_Swap"]
            rec["mech4_acc_cond_h1"] = float(np.mean(y_t == y_p))
            rec["mech4_macro_f1_cond_h1"] = float(f1_score(y_t, y_p, labels=labels4, average="macro", zero_division=0))
            m_r = m_h1m & is_rare
            rec["mech4_acc_rare_h1"] = float(np.mean(reg[m_r] == mech_pred[m_r])) if np.any(m_r) else np.nan
            rec["mech4_acc_end2end_q005"] = float(np.mean((calls[m_h1m]) & (y_t == y_p)))
        else:
            rec["mech4_acc_cond_h1"] = rec["mech4_macro_f1_cond_h1"] = rec["mech4_acc_rare_h1"] = rec["mech4_acc_end2end_q005"] = np.nan
    else:
        rec["mech4_acc_cond_h1"] = rec["mech4_macro_f1_cond_h1"] = rec["mech4_acc_rare_h1"] = rec["mech4_acc_end2end_q005"] = np.nan

    return rec


def run_stress_s3_subcluster_split(n_genes: int = 1500, n_reps: int = 5) -> Dict[str, object]:
    """Stress S3: Split 60-cell rare lineage into 30+30 (< min_cells=40) and 8,000-cell into 16 subclusters (K=9 -> 25)."""
    cells_s3 = CELLS_NOMINAL_9.copy()
    cells_s3[0] = 60
    drifts_flat, drifts_v32, drifts_v40 = [], [], []
    v32_dropped_rare = 0
    manifest, pairs = [], []
    SCRATCH_IO.mkdir(exist_ok=True, parents=True)

    for rep in range(n_reps):
        lam0, lam1, _ = build_planted_truth(n_genes=n_genes, seed=9000 + rep)
        sim = simulate_sc_and_pseudobulk(lam0, lam1, D=4, phi_t0=0.20, phi_t1=0.20, depth_scale_t1=1.0,
                                         seed=9100 + rep, cells_override=cells_s3, compute_seismic=False)
        pb9 = sim["pb"]
        rng = np.random.default_rng(9200 + rep)
        X9 = np.asarray(pb9.layers["counts"], dtype=np.int64)
        rows25, obs25 = [], []
        rare_lin, big_lin = LINEAGES_9[0], LINEAGES_9[-1]
        for r_i in range(pb9.n_obs):
            rec = pb9.obs.iloc[r_i].to_dict()
            vec = X9[r_i]
            if rec["lineage"] == rare_lin:
                c_a = rng.binomial(vec, 0.5).astype(np.int64)
                c_b = vec - c_a
                for sub_idx, c_sub in enumerate([c_a, c_b]):
                    d2 = dict(rec)
                    d2["subcluster"] = f"{rare_lin}_sub{sub_idx}"
                    d2["n_cells"] = 30
                    d2["library_size"] = int(round(rec["library_size"] * 0.5)) if sub_idx == 0 else rec["library_size"] - int(round(rec["library_size"] * 0.5))
                    d2["valid_group"] = bool(d2["n_cells"] >= 40)
                    rows25.append(c_sub)
                    obs25.append(d2)
            elif rec["lineage"] == big_lin:
                props = rng.dirichlet(np.ones(16) * 2.0)
                splits = np.zeros((16, n_genes), dtype=np.int64)
                for gi in np.flatnonzero(vec > 0):
                    splits[:, gi] = rng.multinomial(int(vec[gi]), props)
                libs = np.round(props * rec["library_size"]).astype(int)
                libs[-1] = rec["library_size"] - int(libs[:-1].sum())
                ncells_s = np.maximum(45, np.round(props * rec["n_cells"]).astype(int))
                # Absorb integer rounding and the minimum-size constraint in the
                # largest child so that the parent cell count is conserved too.
                ncells_s[np.argmax(ncells_s)] += int(rec["n_cells"] - ncells_s.sum())
                assert ncells_s.min() >= 45 and libs.min() > 0
                for sub_idx in range(16):
                    d2 = dict(rec)
                    d2["subcluster"] = f"{big_lin}_sub{sub_idx:02d}"
                    d2["n_cells"] = int(ncells_s[sub_idx])
                    d2["library_size"] = int(max(libs[sub_idx], 1))
                    d2["valid_group"] = bool(d2["n_cells"] >= 40)
                    rows25.append(splits[sub_idx])
                    obs25.append(d2)
            else:
                d2 = dict(rec)
                d2["subcluster"] = rec["lineage"]
                rows25.append(vec)
                obs25.append(d2)

        X25 = np.vstack(rows25)
        pb25 = ad.AnnData(X=X25.astype(np.float64), obs=pd.DataFrame(obs25, index=[str(i) for i in range(len(obs25))]), var=pb9.var.copy())
        pb25.layers["counts"] = X25

        # The same unsplit input is the reference for both edgeR contrasts.
        # Collapse BEFORE filtering for the macro arm, preserving donor/arm row order.
        meta = pb25.obs.reset_index(drop=True)
        group = meta.groupby(["donor", "time", "lineage"], sort=False, observed=True)
        sums = group[["library_size", "n_cells"]].sum().reset_index()
        rolled = np.zeros_like(X9)
        np.add.at(rolled, group.ngroup().to_numpy(), X25)
        np.testing.assert_array_equal(rolled, X9)
        np.testing.assert_array_equal(sums.to_numpy(), pb9.obs[sums.columns].to_numpy())
        macro = pb9.copy()
        macro.layers["counts"] = rolled
        macro.X = rolled.astype(float)
        macro.obs["library_size"] = sums.library_size.to_numpy()
        macro.obs["n_cells"] = sums.n_cells.to_numpy()
        macro.obs["valid_group"] = macro.obs.n_cells >= 40
        outputs = []
        for arm, source, col in [("k9", pb9, "lineage"), ("flat", pb25, "subcluster"),
                                 ("macro", macro, "lineage")]:
            subset = source[source.obs.valid_group.to_numpy(dtype=bool)].copy()
            subset.obs["lineage"] = subset.obs[col].astype(str)
            c, m, o = export_for_r(subset, SCRATCH_IO / f"s3_r{rep}_{arm}")
            manifest.append(dict(counts_csv=c, meta_csv=m, out_csv=o, run_deseq2=0, mode="s3"))
            outputs.append(ROOT / o)
        pairs.append(outputs)

        def _flat_tau(pb_obj, col):
            obs_t = pb_obj.obs[pb_obj.obs["time"] == "t0"]
            X_t = np.asarray(pb_obj.layers["counts"][pb_obj.obs["time"] == "t0"], dtype=np.float64)
            L_t = obs_t["library_size"].to_numpy(dtype=np.float64)
            gs = sorted(obs_t[col].unique())
            R = np.zeros((n_genes, len(gs)), dtype=np.float64)
            for j, gname in enumerate(gs):
                m = (obs_t[col] == gname).to_numpy()
                R[:, j] = X_t[m].sum(axis=0) / max(L_t[m].sum(), 1.0)
            return yanai_tau(R)

        tf9, tf25 = _flat_tau(pb9, "lineage"), _flat_tau(pb25, "subcluster")
        ok_f = np.isfinite(tf9) & np.isfinite(tf25)
        drifts_flat.append(np.abs(tf25[ok_f] - tf9[ok_f]))

        r32_9 = cs.tl.specificity(pb9, lineage_col="lineage", stratum_cols=("time",), donor_col="donor", seed=42, inplace=False)
        r32_25 = cs.tl.specificity(pb25, lineage_col="lineage", stratum_cols=("time",), donor_col="donor", seed=42, inplace=False)
        if rare_lin not in set(r32_25["dominant_lineage"]["t0"].unique()):
            v32_dropped_rare += 1
        t32_9, t32_25 = r32_9["tau_macro"]["t0"].to_numpy(), r32_25["tau_macro"]["t0"].to_numpy()
        ok32 = np.isfinite(t32_9) & np.isfinite(t32_25)
        drifts_v32.append(np.abs(t32_25[ok32] - t32_9[ok32]))

        r40_9 = specificity_v40_longitudinal(pb9, seed=42)
        r40_25 = specificity_v40_longitudinal(pb25, seed=42)
        ok40 = np.isfinite(r40_9["tau_t0"]) & np.isfinite(r40_25["tau_t0"])
        drifts_v40.append(np.abs(r40_25["tau_t0"][ok40] - r40_9["tau_t0"][ok40]))

    run_r_batch(manifest, "s3", max_workers=n_reps)
    edger = {"flat_edger": [], "macro_rollup_edger": []}
    for outputs in pairs:
        ref, flat, rollup = [pd.read_csv(p, index_col="gene")["m2_tau0"] for p in outputs]
        for key, alt in zip(edger, (flat, rollup)):
            if not alt.index.equals(ref.index) or not alt.index.equals(pb9.var_names):
                raise ValueError("S3 gene order mismatch")
            if not np.isfinite(alt).all() or not np.isfinite(ref).all():
                raise ValueError("Missing S3 edgeR estimates")
            edger[key].append(np.abs(alt.to_numpy() - ref.to_numpy()))
    edge_metrics = {}
    for method, arrays in edger.items():
        drift = np.concatenate(arrays)
        edge_metrics[method + "_K9_to_K25_median_drift"] = float(np.median(drift))
        edge_metrics[method + "_K9_to_K25_max_drift"] = float(np.max(drift))
    af, a32, a40 = np.concatenate(drifts_flat), np.concatenate(drifts_v32), np.concatenate(drifts_v40)
    return {
        "n_reps": n_reps,
        **edge_metrics,
        "flat_yanai_K9_to_K25_median_drift": round(float(np.median(af)), 6),
        "flat_yanai_K9_to_K25_max_drift": round(float(np.max(af)), 6),
        "chronospec_v32_K9_to_K25_median_drift": round(float(np.median(a32)), 6),
        "chronospec_v32_K9_to_K25_max_drift": round(float(np.max(a32)), 6),
        "chronospec_v32_rare60_dropped_reps": int(v32_dropped_rare),
        "chronospec_v40_K9_to_K25_median_drift": float(np.median(a40)),
        "chronospec_v40_K9_to_K25_max_drift": float(np.max(a40)),
    }


def run_r_batch(manifest_rows, tag, max_workers=6):
    n_workers = min(6, max_workers, len(manifest_rows))
    # Interleave DESeq2 tasks so each shard handles comparable work.
    ordered = sorted(manifest_rows, key=lambda row: -row["run_deseq2"])
    shards = [ordered[w::n_workers] for w in range(n_workers)]
    shard_paths = []
    for w, rows_w in enumerate(shards):
        sp = SCRATCH_IO / f"{tag}_manifest_s{w}.csv"
        pd.DataFrame(rows_w).to_csv(sp, index=False)
        shard_paths.append(str(sp.relative_to(ROOT)).replace("\\", "/"))

    def _run_r_shard(rel_p: str):
        res = subprocess.run(
            [RSCRIPT_EXE, "--vanilla", "scripts/v40_run_edger_baselines.R", rel_p],
            cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if res.returncode != 0:
            raise RuntimeError(f"R shard {rel_p} failed (code={res.returncode}):\n{res.stderr}\n{res.stdout}")
        (ROOT / rel_p).with_suffix(".log").write_text(res.stdout + res.stderr, encoding="utf-8")
        return res.stdout

    t_r0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        outs = list(pool.map(_run_r_shard, shard_paths))
    elapsed = time.perf_counter() - t_r0
    print(f"[{tag}] {n_workers}-shard R batch ({len(manifest_rows)} datasets) finished in {time.perf_counter() - t_r0:.2f}s.", flush=True)
    return elapsed


def evaluate_batch_scenarios(scenarios: List[dict], n_genes: int, n_reps: int, tag: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run all Python simulations -> single R batch call -> aggregate all methods on identical counts."""
    SCRATCH_IO.mkdir(parents=True, exist_ok=True)
    datasets, manifest_rows = [], []

    print(f"[{tag}] Generating {len(scenarios) * n_reps} datasets x {n_genes} genes...", flush=True)
    t_gen0 = time.perf_counter()
    for sc_i, sc in enumerate(scenarios):
        for rep in range(n_reps):
            seed_base = 10000 + sc.get("seed_index", sc_i) * 100 + rep
            lam0, lam1, truth = build_planted_truth(
                n_genes=n_genes, seed=seed_base, include_trace_ambient=sc.get("trace_ambient", False),
            )
            sim = simulate_sc_and_pseudobulk(
                lam0=lam0, lam1=lam1, D=sc["D"], phi_t0=sc["phi_t0"], phi_t1=sc["phi_t1"],
                depth_scale_t1=sc.get("depth_scale_t1", 1.0), seed=seed_base + 50, compute_seismic=True,
            )
            ds_id = f"{tag}_{sc['name']}_r{rep}"
            c_rel, m_rel, o_rel = export_for_r(sim["pb"], SCRATCH_IO / ds_id)
            manifest_rows.append({"counts_csv": c_rel, "meta_csv": m_rel, "out_csv": o_rel, "run_deseq2": int(sc.get("run_deseq2", 0))})
            datasets.append({"ds_id": ds_id, "scenario": sc, "rep": rep, "truth": truth, "sim": sim, "r_out": ROOT / o_rel})
    print(f"[{tag}] DGP finished in {time.perf_counter() - t_gen0:.2f}s. Launching single R batch...", flush=True)

    elapsed_r = run_r_batch(manifest_rows, tag)
    # Restrict the reported LRT comparison to the pre-specified three scenarios
    # if the six-shard run exceeds the wall-time budget.
    restrict_lrt = tag == "full" and elapsed_r > 600
    all_records, strat_records = [], []
    for ds in datasets:
        sc, truth, pb = ds["scenario"], ds["truth"], ds["sim"]["pb"]
        r_df = pd.read_csv(ds["r_out"])
        np.testing.assert_array_equal(r_df.gene, truth.gene)
        np.testing.assert_array_equal(r_df.gene, pb.var_names)
        obs_r = r_df["observable"].to_numpy(dtype=bool)
        if np.mean(np.isfinite(r_df.loc[obs_r, "m4a_pval"])) < 0.95:
            raise RuntimeError(f"R m4a_pval had >5% NAs in {ds['ds_id']}")

        m1 = eval_m1_plugin_yanai(pb)
        m5 = eval_m5_seismic(ds["sim"])
        m6 = eval_m6_chronospec_v32(pb)
        m7 = specificity_v40_longitudinal(pb, seed=42 + ds["rep"])

        def edge_tau(est, test):
            return dict(tau0=r_df[est+"_tau0"].to_numpy(), tau1=r_df[est+"_tau1"].to_numpy(),
                        dtau=r_df[est+"_dtau"].to_numpy(), ci_lo=r_df[test+"_ci_lo"].to_numpy(),
                        ci_hi=r_df[test+"_ci_hi"].to_numpy(), pval=r_df[test+"_pval"].to_numpy(),
                        qval=r_df[test+"_qval"].to_numpy(), mech_pred=r_df[est+"_mech"].fillna("NA").to_numpy())

        common7 = dict(tau0=m7["tau_t0"], tau1=m7["tau_t1"], dtau=m7["delta_tau"],
                       ci_lo=m7["dtau_ci_lo"], ci_hi=m7["dtau_ci_hi"], mech_pred=m7["mechanism"],
                       tau0_ci_lo=m7["tau_t0_ci_lo"], tau0_ci_hi=m7["tau_t0_ci_hi"])
        method_specs = [
            ("M1_Fixed_Plugin_Yanai", dict(tau0=m1["tau0"], tau1=m1["tau1"], dtau=m1["dtau"], ci_lo=m1["ci_lo"], ci_hi=m1["ci_hi"], pval=m1["pval"], qval=m1["qval"], mech_pred=m1["mech"])),
            ("M2a_edgeR_Prior2_QLDelta", edge_tau("m2", "m2a")),
            ("M2b_edgeR_Prior2_Jackknife", edge_tau("m2", "m2b")),
            ("M2c_edgeR_Prior2_VST", edge_tau("m2", "m2c")),
            ("M3_edgeR_ashr_EB_Yanai", edge_tau("m3", "m3")),
            ("M3b_edgeR_ashr_PostVar", edge_tau("m3", "m3b")),
            ("M4a_edgeR_QLF_Interaction", dict(pval=r_df["m4a_pval"].to_numpy(), qval=r_df["m4a_qval"].to_numpy())),
            ("M4b_edgeR_QLF_DonorBlocked", dict(pval=r_df["m4b_pval"].to_numpy(), qval=r_df["m4b_qval"].to_numpy())),
            ("M4c_limmaVoom_DonorBlocked", dict(tau0=r_df["m4c_tau0"].to_numpy(), tau1=r_df["m4c_tau1"].to_numpy(), dtau=r_df["m4c_dtau"].to_numpy(), pval=r_df["m4c_pval"].to_numpy(), qval=r_df["m4c_qval"].to_numpy())),
            ("M5_seismic_Specificity_Shift", dict(tau0=m5["tau0"], tau1=m5["tau1"], dtau=m5["dtau"], pval=m5["pval"], qval=m5["qval"])),
            ("M6_ChronoSpec_v32_Current", dict(tau0=m6["tau0"], tau1=m6["tau1"], dtau=m6["dtau"], call_mask=m6["v32_call"], rank_score=m6["score_abs_dtau"], tau0_ci_lo=m6["tau0_ci_lo"], tau0_ci_hi=m6["tau0_ci_hi"])),
            ("M7a_ChronoSpec_v40_ScalarVST", dict(**common7, pval=m7["pval_scalar_vst"], qval=m7["qval_scalar_vst"])),
            ("M7b_ChronoSpec_v40_VectorTest", dict(**common7, pval=m7["pval_vector_remodel"], qval=m7["qval_vector_remodel"])),
            ("M7c_ChronoSpec_v40_Practical005", dict(**common7, qval=m7["qval_vector_remodel"], call_mask=m7["practical_remodel_call"])),
        ]
        if sc.get("run_deseq2") and (not restrict_lrt or sc["phi_t0"] == 0.20):
            method_specs.append(("M4d_DESeq2_LRT_DonorBlocked", dict(pval=r_df["m4d_pval"].to_numpy(), qval=r_df["m4d_qval"].to_numpy())))

        for m_name, kw in method_specs:
            if "pval" in kw:
                p, q = kw["pval"], kw["qval"]
                if np.isfinite(p[obs_r]).mean() < 0.95:
                    raise ValueError(f"Insufficient valid tests: {ds['ds_id']} {m_name}")
                np.testing.assert_allclose(q, bh_fdr(p), atol=1e-10, rtol=1e-7)
            rec = compute_method_metrics(truth, m_name, **kw)
            rec.update({"scenario": sc["name"], "D": sc["D"], "phi_t0": sc["phi_t0"], "phi_t1": sc["phi_t1"], "rep": ds["rep"]})
            all_records.append(rec)

            q_arr, cm_arr, dt_arr = kw.get("qval"), kw.get("call_mask"), kw.get("dtau")
            calls = (np.asarray(cm_arr, dtype=bool) if cm_arr is not None
                     else np.isfinite(q_arr) & (q_arr < 0.05))
            for (reg_k, bin_k, tier_k), grp_df in truth[truth["is_h1_vector"]].groupby(["regime", "abs_dtau_bin", "lineage_tier"]):
                g_idx = grp_df.index.to_numpy()
                s_rec = {
                    "scenario": sc["name"], "D": sc["D"], "phi_t0": sc["phi_t0"], "rep": ds["rep"],
                    "method": m_name, "regime": reg_k, "abs_dtau_bin": float(bin_k), "lineage_tier": tier_k,
                    "n_genes": len(g_idx), "tpr_q005": float(np.mean(calls[g_idx])),
                }
                if dt_arr is not None:
                    ok_s = np.isfinite(dt_arr[g_idx])
                    s_rec["dtau_rmse"] = float(np.sqrt(np.mean((dt_arr[g_idx][ok_s] - grp_df["dtau_true"].to_numpy()[ok_s]) ** 2))) if np.any(ok_s) else np.nan
                    s_rec["dtau_bias"] = float(np.mean(dt_arr[g_idx][ok_s] - grp_df["dtau_true"].to_numpy()[ok_s])) if np.any(ok_s) else np.nan
                else:
                    s_rec["dtau_rmse"] = s_rec["dtau_bias"] = np.nan
                strat_records.append(s_rec)

    records = pd.DataFrame(all_records)
    records.attrs["r_elapsed_sec"] = elapsed_r
    records.to_csv(SCRATCH_IO / f"{tag}_replicates.csv", index=False)
    return records, pd.DataFrame(strat_records)


def sanity_checks(records):
    """Use replicate 0 of the actual design. S1 is a separate stress diagnostic."""
    focus = records[records.scenario.eq("Core_D4_phi20")]
    core = focus.set_index(focus.method.str.split("_").str[0])
    a, b = core.loc["M7a"], core.loc["M7b"]
    trace = records[records.scenario.str.startswith("S2") & records.method.str.startswith("M7c")].iloc[0]
    stress = records[records.scenario.str.startswith("S1") & records.method.str.startswith("M7a")].iloc[0]
    checks = {
        "swap": a.tpr_q005_h1d_swap < 0.08,
        "scalar FDP": a.realized_fdp_scalar <= 0.06,
        "scalar TPR": a.tpr_q005_scalar > core.loc[["M2a","M2b"], "tpr_q005_scalar"].max(),
        "vector TPR": b.tpr_q005_vector > core.loc[["M4b","M2c"], "tpr_q005_vector"].max(),
        "vector AP": b.auprc_vector > core.loc[["M4b","M2c"], "auprc_vector"].max(),
        "vector FPR": 0.04 <= b.fpr_p005_all_h0 <= 0.06,
        "S2 practical": trace.call_rate_q005_h0e_trace <= 0.01,
        "static coverage": a.tau0_ci95_cov_h0a >= 0.90,
        "dynamic coverage": a.ci95_cov_h1 >= 0.90,
        "rare RMSE": a.dtau_rmse_rare_h1 <= 0.16,
    }
    print("Core and S2 sanity:", {key: bool(val) for key, val in checks.items()})
    print("S1 stress (scalar FDP, rare RMSE):", stress.realized_fdp_scalar, stress.dtau_rmse_rare_h1)
    if not all(checks.values()):
        raise RuntimeError("Sanity criteria failed: " + str([k for k, v in checks.items() if not v]))
    return records


@retry_limit(2)
def main():
    gate(__file__)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    TENSOR_DIR.mkdir(parents=True, exist_ok=True)

    scenarios = []
    for D in [3, 4, 8]:
        for phi in [0.05, 0.20, 0.50]:
            scenarios.append({
                "name": f"Core_D{D}_phi{int(round(phi*100)):02d}",
                "D": D, "phi_t0": phi, "phi_t1": phi,
                "run_deseq2": 1,
            })
    scenarios.append({
        "name": "S1_Acute_Dispersion3p5x_Depth0p5x_Shock",
        "D": 4, "phi_t0": 0.10, "phi_t1": 0.35, "depth_scale_t1": 0.50, "run_deseq2": 0,
    })
    scenarios.append({
        "name": "S2_Trace_Ambient_LogFC_Drift",
        "D": 4, "phi_t0": 0.20, "phi_t1": 0.20, "trace_ambient": True, "run_deseq2": 0,
    })

    if sys.argv[1:] == ["--sanity"]:
        subset = [dict(scenarios[i], seed_index=i) for i in (4, 9, 10)]
        def unit():
            frame, _ = evaluate_batch_scenarios(subset, 1500, 1, "sanity")
            return sanity_checks(frame)
        time_estimate_gate(unit, 10, threshold_min=30, device="cpu", unit_name="cold wave")
        return
    if sys.argv[1:]:
        raise SystemExit("Use --sanity to run the three pilot scenarios or no args for the full run.")
    pilot = SCRATCH_IO / "sanity_replicates.csv"
    if not pilot.exists() or time.time() - pilot.stat().st_mtime > 1800:
        raise SystemExit("Run this script with --sanity first to refresh the preflight benchmarks.")
    canary_gate(lambda: sanity_checks(pd.read_csv(pilot)), "Core D4 phi20, S1 and S2")
    t_all0 = time.perf_counter()
    df_rep, df_strat_rep = evaluate_batch_scenarios(scenarios, n_genes=1500, n_reps=5, tag="full")
    df_strat_rep.to_csv(SCRATCH_IO / "full_stratified_replicates.csv", index=False)
    print("[full] Python metrics complete, running S3", flush=True)
    s3_res = run_stress_s3_subcluster_split(n_genes=1500, n_reps=5)
    elapsed_tot = time.perf_counter() - t_all0

    metric_cols = [c for c in df_rep.columns if c not in ("scenario", "method", "D", "phi_t0", "phi_t1", "rep")]
    df_by_sc = df_rep.groupby(["scenario", "D", "phi_t0", "phi_t1", "method"], as_index=False)[metric_cols].mean()
    df_strat = df_strat_rep.groupby(["scenario", "D", "phi_t0", "method", "regime", "abs_dtau_bin", "lineage_tier"], as_index=False)[["tpr_q005", "dtau_rmse", "dtau_bias"]].mean()

    df_by_sc.to_csv(TABLES_DIR / "SimBenchmark_v40_Planted_DeltaTau_ByScenario.csv", index=False)
    df_strat.to_csv(TABLES_DIR / "SimBenchmark_v40_Planted_DeltaTau_Stratified.csv", index=False)

    core_avg = df_by_sc[df_by_sc["scenario"].str.startswith("Core_")].groupby("method", as_index=False)[metric_cols].mean()
    def records(frame):
        return frame.astype(object).where(pd.notna(frame), None).to_dict(orient="records")

    lrt = df_by_sc.loc[df_by_sc.method.str.startswith("M4d"), "scenario"].tolist()
    assert len(lrt) in (3, 9)
    summary = {
        "r_6shard_wall_sec": round(df_rep.attrs["r_elapsed_sec"], 3),
        "deseq2_included_scenarios": lrt,
        "deseq2_design": "Donor-blocked interaction LRT",
        "scalar_null": "Exact H0 and H1d swaps",
        "vector_null": "Exact H0 only",
        "trace_handling": "H0e scored separately outside the scalar and vector classes",
        "practical_rule": "Vector BH q < 0.05 and (abs(delta_tau) >= 0.05 or predicted swap)",
        "total_gene_trajectories": int(len(scenarios) * 5 * 1500 + 5 * 1500),
        "elapsed_sec": round(elapsed_tot, 2),
        "stress_S3_subcluster_split": s3_res,
        "core_9scenario_grand_mean": records(core_avg),
        "core_D4_phi20": records(df_by_sc[df_by_sc["scenario"] == "Core_D4_phi20"]),
        "stress_S1_H0d_shock": records(df_by_sc[df_by_sc["scenario"] == "S1_Acute_Dispersion3p5x_Depth0p5x_Shock"]),
        "stress_S2_H0e_trace": records(df_by_sc[df_by_sc["scenario"] == "S2_Trace_Ambient_LogFC_Drift"]),
    }
    (TENSOR_DIR / "sim_v40_planted_deltatau_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

    print(f"\n=== BENCHMARK COMPLETE in {elapsed_tot:.1f}s ({summary['total_gene_trajectories']:,} trajectories) ===")
    cols_show = ["method", "dtau_rmse", "dtau_ccc", "tau0_bias_h0a", "fpr_p005_all_h0", "realized_fdp_scalar", "tpr_q005_scalar", "tpr_q005_rare_h1", "auprc_scalar", "mech4_acc_cond_h1"]
    print("\n--- Core D=4, phi=0.20 ---")
    print(df_by_sc[df_by_sc["scenario"] == "Core_D4_phi20"][cols_show].to_string(index=False))
    print("\n--- Stress S1 (H0d 3.5x Dispersion + 50% Depth Shock) ---")
    print(df_by_sc[df_by_sc["scenario"] == "S1_Acute_Dispersion3p5x_Depth0p5x_Shock"][["method", "dtau_bias_h0", "dtau_rmse", "fpr_p005_all_h0", "realized_fdp_scalar", "tpr_q005_scalar"]].to_string(index=False))
    print("\n--- Stress S2 (H0e Trace Ambient 5x logFC Drift, |dtau|=0.006) ---")
    print(df_by_sc[df_by_sc["scenario"] == "S2_Trace_Ambient_LogFC_Drift"][["method", "fpr_p005_h0e_trace", "call_rate_q005_h0e_trace", "tpr_q005_scalar"]].to_string(index=False))
    print("\n--- Stress S3 (K=9 -> K=25 Subcluster Split 60->30+30) ---")
    print(json.dumps(s3_res, indent=2))


if __name__ == "__main__":
    main()
