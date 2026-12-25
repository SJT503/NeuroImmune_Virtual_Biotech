"""Negative-binomial specificity, orthogonal perturbation tests and spillover dynamics."""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import anndata as ad
import numpy as np
import pandas as pd
from scipy import optimize, sparse, special, stats


def yanai_tau_functional(rates: np.ndarray) -> np.ndarray:
    """Evaluate exact unweighted Yanai specificity functional T_K(x) along axis=-1.

    Parameters
    ----------
    rates : array of shape (..., K) with non-negative expression rates.
    """
    rates = np.maximum(np.asarray(rates, dtype=np.float64), 0.0)
    K = rates.shape[-1]
    if K <= 1:
        return np.full(rates.shape[:-1], np.nan, dtype=np.float64)
    max_r = np.max(rates, axis=-1)
    sum_r = np.sum(rates, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = (K - sum_r / max_r) / (K - 1.0)
    tau = np.where(max_r <= 0.0, np.nan, np.clip(tau, 0.0, 1.0))
    return tau


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Standard Benjamini-Hochberg FDR adjustment preserving NaNs."""
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = int(np.sum(ok))
    if m == 0:
        return q
    pv = np.clip(p[ok], 0.0, 1.0)
    order = np.argsort(pv)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, m + 1)
    qv = np.minimum(1.0, pv * m / ranks)
    q_sorted = np.minimum.accumulate(qv[order][::-1])[::-1]
    qv[order] = q_sorted
    q[ok] = qv
    return q


def classify_4way_mechanism(
    rates_t0: np.ndarray,
    rates_t1: np.ndarray,
    swap_tau_min: float = 0.35,
    swap_delta_cap: float = 0.12,
) -> Dict[str, np.ndarray]:
    """Exact 2-player Shapley decomposition of Delta_tau and 4-way biological mechanism classifier.

    Rows are genes and columns are aligned lineages. The players are the
    baseline dominant lineage and all remaining lineages. The base-2
    Jensen-Shannon divergence ranges from zero to one. Labels describe
    estimated profiles and do not imply statistical significance.
    """
    rates_t0, rates_t1 = np.atleast_2d(rates_t0, rates_t1)
    if rates_t0.ndim != 2 or rates_t0.shape != rates_t1.shape or rates_t0.shape[1] < 2:
        raise ValueError("Expected equally shaped profiles with at least two lineages")
    r0 = np.maximum(np.asarray(rates_t0, dtype=np.float64), 1e-15)
    r1 = np.maximum(np.asarray(rates_t1, dtype=np.float64), 1e-15)
    G, _K = r0.shape
    idx = np.arange(G)

    tau_0 = yanai_tau_functional(r0)
    tau_1 = yanai_tau_functional(r1)
    dtau = tau_1 - tau_0

    k0 = np.argmax(r0, axis=1)
    k1 = np.argmax(r1, axis=1)

    lam_A = r0.copy()
    lam_A[idx, k0] = r1[idx, k0]
    lam_B = r1.copy()
    lam_B[idx, k0] = r0[idx, k0]

    tau_A = yanai_tau_functional(lam_A)
    tau_B = yanai_tau_functional(lam_B)

    dtau_dom = 0.5 * ((tau_A - tau_0) + (tau_1 - tau_B))
    dtau_off = 0.5 * ((tau_B - tau_0) + (tau_1 - tau_A))

    finite_mask = np.isfinite(dtau) & np.isfinite(dtau_dom) & np.isfinite(dtau_off)
    if np.any(finite_mask):
        err = float(np.max(np.abs((dtau_dom[finite_mask] + dtau_off[finite_mask]) - dtau[finite_mask])))
        if err > 1e-11:
            raise AssertionError(f"Shapley additivity violated: max_err={err}")

    p0 = r0 / np.maximum(r0.sum(axis=1, keepdims=True), 1e-15)
    p1 = r1 / np.maximum(r1.sum(axis=1, keepdims=True), 1e-15)
    pm = 0.5 * (p0 + p1)
    kl0 = np.sum(np.where(p0 > 0, p0 * np.log2(np.maximum(p0, 1e-15) / np.maximum(pm, 1e-15)), 0.0), axis=1)
    kl1 = np.sum(np.where(p1 > 0, p1 * np.log2(np.maximum(p1, 1e-15) / np.maximum(pm, 1e-15)), 0.0), axis=1)
    d_js = np.clip(0.5 * (kl0 + kl1), 0.0, 1.0)

    swap_lo = (np.log(r1[idx, k1]) - np.log(r1[idx, k0])) - (np.log(r0[idx, k1]) - np.log(r0[idx, k0]))
    is_swap = (
        (k1 != k0)
        & (np.minimum(tau_0, tau_1) >= swap_tau_min)
        & (swap_lo > np.log(2.0))
        & (np.abs(dtau) <= swap_delta_cap)
    )

    mech = np.empty(G, dtype=object)
    for i in range(G):
        if not np.isfinite(dtau[i]):
            mech[i] = "NA"
        elif is_swap[i]:
            mech[i] = "Dominant_Lineage_Swap"
        elif dtau[i] > 0.0:
            mech[i] = "Subacute_NeoSpecialization"
        elif abs(dtau_off[i]) >= abs(dtau_dom[i]):
            mech[i] = "Ectopic_Spillover_Gain"
        else:
            mech[i] = "Dominant_Lineage_Loss"

    return {
        "tau_t0": tau_0,
        "tau_t1": tau_1,
        "delta_tau": dtau,
        "dtau_dom": dtau_dom,
        "dtau_off": dtau_off,
        "d_js": d_js,
        "k0": k0,
        "k1": k1,
        "swap_log_odds": swap_lo,
        "mechanism": mech,
    }


def _binned_median_trend(x_log: np.ndarray, y_val: np.ndarray, n_bins: int = 15, lo: float = 0.01, hi: float = 2.0) -> np.ndarray:
    """Smooth piecewise-linear median trend of y_val against x_log across quantile bins."""
    n = len(x_log)
    ok = np.isfinite(x_log) & np.isfinite(y_val)
    if np.sum(ok) < 20:
        med = float(np.nanmedian(y_val[ok])) if np.any(ok) else 0.15
        return np.full(n, np.clip(med, lo, hi), dtype=np.float64)

    xk = x_log[ok]
    yk = y_val[ok]
    nb = min(n_bins, max(3, len(xk) // 40))
    edges = np.quantile(xk, np.linspace(0.0, 1.0, nb + 1))
    bx, by = [], []
    for b in range(nb):
        if b < nb - 1:
            m = (xk >= edges[b]) & (xk < edges[b + 1])
        else:
            m = (xk >= edges[b]) & (xk <= edges[b + 1])
        if np.sum(m) >= 5:
            bx.append(float(np.median(xk[m])))
            by.append(float(np.clip(np.median(yk[m]), lo, hi)))
    if len(bx) < 2:
        med = float(np.clip(np.median(yk), lo, hi))
        return np.full(n, med, dtype=np.float64)
    bx_arr = np.asarray(bx, dtype=np.float64)
    by_arr = np.asarray(by, dtype=np.float64)
    order = np.argsort(bx_arr)
    bx_arr, by_arr = bx_arr[order], by_arr[order]
    return np.clip(np.interp(x_log, bx_arr, by_arr), lo, hi)


def _fit_stratum_nb_ql(
    Y_dkg: np.ndarray,
    L_dk: np.ndarray,
    d0_disp: float = 12.0,
    d0_ql: float = 10.0,
) -> Dict[str, np.ndarray]:
    """Fit donor-blocked NB-QL model ln(mu_{d,k,g}) = ln(L_{d,k}) + b_{d,g} + eta_{k,g} in one stratum.

    Shapes: Y_dkg (D, K, G), L_dk (D, K).
    Returns lineage log-rates eta_gk (G, K), moderated diagonal variances v_gk (G, K),
    exact Schur-complement precision matrices H_gkk (G, K, K), QL scales s2_ql (G,), and nu_s (int).
    """
    # Keep the donor axis contiguous so reductions use the same order for
    # dense, sparse and subset inputs, including contrasts near zero.
    Y_dkg = np.asfortranarray(Y_dkg, dtype=np.float64)
    L_dk = np.asfortranarray(L_dk, dtype=np.float64)
    D, K, G = Y_dkg.shape
    L_dkg = L_dk[:, :, None]  # (D, K, 1)
    log_L = np.log(np.maximum(L_dkg, 1.0))

    Y_kg = Y_dkg.sum(axis=0)  # (K, G)
    L_k = L_dk.sum(axis=0)    # (K,)
    lam_bar_g = np.maximum(Y_kg.sum(axis=0) / max(float(L_k.sum()), 1.0), 1e-8)

    # Mild regularization (0.25 UMI prior centered at gene grand rate lam_bar_g)
    c_reg = 0.25
    lam_init_kg = (Y_kg + c_reg) / (L_k[:, None] + c_reg / lam_bar_g[None, :])
    eta_kg = np.log(np.maximum(lam_init_kg, 1e-12))  # (K, G)
    b_dg = np.zeros((D, G), dtype=np.float64)

    # Absent donor-lineage combinations contribute no observations or weights.
    present = L_dkg > 0
    n_obs = int(present.sum())
    blocked = D >= 2
    nu_s = max(n_obs - D - K + 1, 2) if blocked else 0
    df_scale = n_obs / max(nu_s, 1)

    def _run_irls(phi_g: np.ndarray, n_iter: int, b_init: np.ndarray, eta_init: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        b = b_init.copy()
        eta = eta_init.copy()
        phi_3 = phi_g[None, None, :]  # (1, 1, G)
        # Stronger regularization for a lineage without observed counts.
        zero_lin = (Y_kg == 0)  # (K, G)
        prior_w = np.where(zero_lin, 0.20, 0.02)  # prevents log(0) divergence while negligible for observed lineages
        eta_prior = np.log(lam_bar_g)[None, :]

        for _ in range(n_iter):
            linpred = np.clip(log_L + b[:, None, :] + eta[None, :, :], -30.0, 25.0)
            mu = np.exp(linpred)
            W = mu / (1.0 + phi_3 * mu)
            W = np.where(present, np.maximum(W, 1e-8), 0.0)
            resid_score = np.clip((Y_dkg - mu) / np.maximum(mu, 1e-10), -6.0, 6.0)
            z = b[:, None, :] + eta[None, :, :] + resid_score

            # Alternating weighted projections with a centered donor effect
            W_k = W.sum(axis=0)  # (K, G)
            W_d = W.sum(axis=1)  # (D, G)
            for _sw in range(2):
                num_eta = np.sum(W * (z - b[:, None, :]), axis=0) + prior_w * eta_prior
                eta = num_eta / (W_k + prior_w)
                if not blocked:
                    break
                num_b = np.sum(W * (z - eta[None, :, :]), axis=1)
                b = num_b / np.maximum(W_d, 1e-8)
                # Enforce precision-weighted sum-to-zero on b so eta stays on absolute per-UMI rate scale
                b_mean = np.sum(W_d * b, axis=0, keepdims=True) / np.maximum(W_d.sum(axis=0, keepdims=True), 1e-8)
                b -= b_mean
                eta += b_mean

        linpred = np.clip(log_L + b[:, None, :] + eta[None, :, :], -30.0, 25.0)
        mu = np.exp(linpred)
        W = np.where(present, np.maximum(mu / (1.0 + phi_3 * mu), 1e-8), 0.0)
        return b, eta, mu, W

    if not blocked:
        # No residual degrees of freedom for estimating dispersion. Use the
        # unblocked log-rate model with fixed prior dispersion and unit QL scale.
        phi_eb = np.full(G, 0.15)
        s2_ql = np.ones(G)
        _, eta2, _, W2 = _run_irls(phi_eb, 10, b_dg, eta_kg)
    else:
        # Fit donor effects before estimating dispersion from the residuals.
        phi_init = np.full(G, 0.20, dtype=np.float64)
        b1, eta1, mu1, _ = _run_irls(phi_init, n_iter=4, b_init=b_dg, eta_init=eta_kg)

        # Cameron-Trivedi weighted MoM dispersion with exact df adjustment
        wt_disp = present / ((1.0 + 0.20 * mu1) ** 2)
        num_phi = np.sum(wt_disp * (df_scale * ((Y_dkg - mu1) ** 2) - mu1), axis=(0, 1))
        den_phi = np.maximum(np.sum(wt_disp * (mu1 ** 2), axis=(0, 1)), 1e-12)
        phi_raw = np.clip(num_phi / den_phi, 0.0, 5.0)

        log10_lam = np.log10(lam_bar_g)
        phi_trend = _binned_median_trend(log10_lam, phi_raw, n_bins=15, lo=0.01, hi=2.0)
        phi_eb = (d0_disp * phi_trend + nu_s * phi_raw) / (d0_disp + nu_s)

        # Pass 2: final donor-blocked NB-IRLS with abundance-moderated phi_eb
        _, eta2, mu2, W2 = _run_irls(phi_eb, n_iter=6, b_init=b1, eta_init=eta1)

        # Exact Pearson QL residual dispersion factor moderated toward chi2-corrected abundance trend
        pear_sq = ((Y_dkg - mu2) ** 2) / np.maximum(mu2 * (1.0 + phi_eb[None, None, :] * mu2), 1e-10)
        s2_raw = np.sum(pear_sq * present, axis=(0, 1)) / float(nu_s)
        chi2_med_ratio = float(nu_s) / float(stats.chi2.ppf(0.5, df=nu_s))
        s2_prior_trend = _binned_median_trend(log10_lam, s2_raw * chi2_med_ratio, n_bins=15, lo=0.25, hi=5.0)
        s2_ql = (d0_ql * s2_prior_trend + nu_s * np.clip(s2_raw, 0.15, 10.0)) / (d0_ql + nu_s)

    # Project out donor intercepts (only the global intercept for a single donor).
    # H_g = diag(sum_d W_{d,k}) - W_g^T diag(1 / sum_k W_{d,k}) W_g
    # Note: W2 has shape (D, K, G) -> transpose to (G, D, K)
    W_gdk = np.transpose(W2, (2, 0, 1))
    W_gk = W_gdk.sum(axis=1)  # (G, K)
    W_gd = np.maximum(W_gdk.sum(axis=2), 1e-10)  # (G, D)
    W_scaled = W_gdk / W_gd[:, :, None]  # (G, D, K)
    # Batched matrix multiply: (G, K, D) @ (G, D, K) -> (G, K, K)
    H_gkk = np.zeros((G, K, K), dtype=np.float64)
    idx_k = np.arange(K)
    H_gkk[:, idx_k, idx_k] = W_gk
    H_gkk -= np.einsum("gdk,gdj->gkj", W_gdk, W_scaled)

    # Diagonal lineage variance (unblocked marginal precision, matching orthogonalization)
    v_gk = s2_ql[:, None] / np.maximum(W_gk, 1e-8)

    return {
        "eta_gk": eta2.T,        # (G, K)
        "v_gk": v_gk,            # (G, K)
        "H_gkk": H_gkk,          # (G, K, K)
        "W_gk": W_gk,            # (G, K)
        "phi_eb": phi_eb,        # (G,)
        "s2_ql": s2_ql,          # (G,)
        "nu_s": nu_s,
    }


def _arm_inference(fit, H_reg, C, tau_eb, df):
    """Scalar VST and homogeneity test from the same donor-blocked information."""
    eta, s2 = fit["eta_gk"], fit["s2_ql"]
    G, K = eta.shape
    rates = np.exp(eta)
    tau = yanai_tau_functional(rates)
    u = -np.log(np.maximum(1.0 - tau, 0.005))
    peak = (np.arange(G), np.argmax(rates, axis=1))
    r = rates / rates[peak][:, None]
    r[peak] = 0.0
    grad = -r / np.maximum(r.sum(axis=1, keepdims=True), 1e-6)
    grad[peak] = 1.0
    sol = np.linalg.solve(H_reg, grad[:, :, None])[:, :, 0]
    var_u = np.maximum(s2 * (grad * sol).sum(axis=1), 1e-12)

    # Helmert rows are orthogonal to the intercept. The J term fixes only this null space.
    cov = s2[:, None, None] * (C @ np.linalg.solve(H_reg, np.broadcast_to(C.T, (G, K, K-1))))
    contrast = eta @ C.T
    sol_c = np.linalg.solve(cov, contrast[:, :, None])[:, :, 0]
    bart = 1.0 + (K + 1.0) / max(2.0 * fit["nu_s"], 4.0)
    f = np.sum(contrast * sol_c, axis=1) / ((K-1) * bart)
    p_homog = stats.f.sf(np.maximum(f, 0.0), K-1, df)

    half = stats.t.ppf(0.975, df=df) * (1.0 - tau) * np.sqrt(var_u)
    lo = np.clip(tau - half, 0.0, 1.0)
    hi = np.clip(tau + half, 0.0, 1.0)
    lo = np.where(p_homog >= 0.05, 0.0, lo)
    return tau, u, var_u, cov, p_homog, np.minimum(lo, tau_eb), np.maximum(hi, tau_eb)


class _Stratum(NamedTuple):
    lineages: list[str]
    counts: np.ndarray  # donor x lineage x gene
    library: np.ndarray  # donor x lineage

    def aligned(self, names):
        cols = [self.lineages.index(name) for name in names]
        library = self.library[:, cols]
        donors = library.sum(axis=1) > 0
        return self.counts[:, cols, :][donors], library[donors]


def _rollup(pb, labels, lineage_col, donor_col, min_macro_cells):
    """Sum raw counts and exposures before deciding which lineages to keep."""
    obs = pb.obs
    raw = pb.layers["counts"] if "counts" in pb.layers else pb.X
    values = raw.data if sparse.issparse(raw) else np.asarray(raw)
    if not np.isfinite(values).all() or (values < 0).any() or (
        not np.issubdtype(values.dtype, np.integer) and (values != np.floor(values)).any()
    ):
        raise ValueError("Specificity requires finite nonnegative integer counts")
    counts = raw.astype(np.int64, copy=False) if sparse.issparse(raw) else np.asarray(raw, dtype=np.int64)
    if "library_size" in obs:
        library = obs["library_size"].to_numpy(dtype=float)
    else:
        library = np.asarray(counts.sum(axis=1)).ravel()
    cells = obs["n_cells"].to_numpy(dtype=float) if "n_cells" in obs else None
    if not np.isfinite(library).all() or (library < 0).any():
        raise ValueError("library_size must be finite and nonnegative")
    if cells is not None and (not np.isfinite(cells).all() or (cells < 0).any()):
        raise ValueError("n_cells must be finite and nonnegative")

    result = {}
    for key in sorted(np.unique(labels)):
        rows = np.flatnonzero(labels == key)
        donors, d = np.unique(obs[donor_col].iloc[rows].astype(str), return_inverse=True)
        names, k = np.unique(obs[lineage_col].iloc[rows].astype(str), return_inverse=True)
        shape = (len(donors), len(names))
        Y = np.zeros((*shape, pb.n_vars), dtype=np.int64)
        L = np.zeros(shape, dtype=float)
        block = counts[rows]
        np.add.at(Y, (d, k), block.toarray() if sparse.issparse(block) else block)
        np.add.at(L, (d, k), library[rows])
        keep = L.sum(axis=0) > 0
        if cells is not None:
            C = np.zeros(shape, dtype=float)
            np.add.at(C, (d, k), cells[rows])
            keep &= C.sum(axis=0) >= min_macro_cells
        active = L[:, keep].sum(axis=1) > 0
        result[str(key)] = _Stratum(names[keep].tolist(), Y[:, keep, :][active], L[:, keep][active])
    return result


def _stein(centered, variance):
    """Heteroscedastic positive-part shrinkage with coordinate adaptation."""
    z2 = (centered / np.sqrt(np.maximum(variance, 1e-12))) ** 2
    c_stein = max(float(centered.shape[1] - 3), 0.5)
    weight = np.maximum(1.0 - c_stein / np.maximum(z2.sum(axis=1), 1e-6), 0.0)
    return centered * (weight[:, None] * (0.70 + 0.30 * z2 / (z2 + 1.0)))


def _contrast_basis(K):
    """Orthonormal Helmert rows spanning the lineage contrasts."""
    C = np.zeros((K - 1, K))
    for j in range(K - 1):
        C[j, : j + 1] = 1.0 / (j + 1)
        C[j, j + 1] = -1.0
        C[j] /= np.linalg.norm(C[j])
    return C


def _regularized_information(fit):
    K = fit["eta_gk"].shape[1]
    return fit["H_gkk"] + np.ones((K, K)) / K + 1e-9 * np.eye(K)


_QL_PRIOR_DF = 10.0
_STATIC_KEYS = ("tau_macro", "tau_ci_low", "tau_ci_high", "pval_homog", "qval_homog")


def _static(strata, genes, min_total_umi, min_lineages_present):
    tables = {key: pd.DataFrame(np.nan, index=genes, columns=list(strata)) for key in _STATIC_KEYS}
    dominant = pd.DataFrame("", index=genes, columns=list(strata))
    for st, (names, Y, L) in strata.items():
        K = len(names)
        observable = Y.sum(axis=(0, 1)) >= max(1, min_total_umi)
        if K < max(2, min_lineages_present) or not observable.any():
            continue
        fit = _fit_stratum_nb_ql(Y[:, :, observable], L)
        eta, var = fit["eta_gk"], fit["v_gk"]
        precision = 1.0 / np.maximum(var, 1e-12)
        center = (eta * precision).sum(1, keepdims=True) / precision.sum(1, keepdims=True)
        rates = np.exp(center + _stein(eta - center, var))
        tau = yanai_tau_functional(rates)
        _, _, _, _, p, lo, hi = _arm_inference(
            fit, _regularized_information(fit), _contrast_basis(K), tau, _QL_PRIOR_DF + fit["nu_s"]
        )
        for key, values in zip(_STATIC_KEYS, (tau, lo, hi, p, _bh_fdr(p))):
            tables[key].loc[observable, st] = values
        dominant.loc[observable, st] = np.asarray(names)[np.argmax(eta, axis=1)]
    tables["dominant_lineage"] = dominant
    return tables


def _compare(arm0, arm1, gene_names, min_total_umi, min_abs_delta_tau):
    """Estimate a change on the same ordered lineage support in both strata."""
    common_lins = sorted(set(arm0.lineages) & set(arm1.lineages))
    K = len(common_lins)
    G_all = len(gene_names)
    Y0, L0 = arm0.aligned(common_lins)
    Y1, L1 = arm1.aligned(common_lins)
    tot_umi_0 = Y0.sum(axis=(0, 1))
    tot_umi_1 = Y1.sum(axis=(0, 1))
    observable = (tot_umi_0 + tot_umi_1 >= min_total_umi) & (tot_umi_0 >= 1) & (tot_umi_1 >= 1)
    G_obs = int(np.sum(observable))

    if not G_obs or K < 2:
        # Keep gene alignment and the same output schema for untestable pairs.
        fields = (
            "tau_t0 tau_t1 delta_tau tau_t0_ci_lo tau_t0_ci_hi tau_t1_ci_lo tau_t1_ci_hi "
            "dtau_ci_lo dtau_ci_hi pval_homog_t0 qval_homog_t0 pval_homog_t1 qval_homog_t1 "
            "pval_scalar_vst qval_scalar_vst pval_anchor_frechet se_dt_mle se_lin "
            "pval_vector_remodel qval_vector_remodel pval_quad_only qval_quad_only dtau_dom dtau_off d_js"
        )
        return {
            **{name: np.full(G_all, np.nan) for name in fields.split()},
            "lineages": common_lins, "gene_names": gene_names,
            "mechanism": np.full(G_all, "NA", dtype=object),
            "practical_remodel_call": np.zeros(G_all, dtype=bool),
            "rates_t0": np.full((G_all, K), np.nan), "rates_t1": np.full((G_all, K), np.nan),
            "phi_t0_median": np.nan, "phi_t1_median": np.nan,
        }

    # Fit on the joint gene mask, which may differ from either static mask.
    fit0 = _fit_stratum_nb_ql(Y0[:, :, observable], L0)
    fit1 = _fit_stratum_nb_ql(Y1[:, :, observable], L1)

    eta0, v0 = fit0["eta_gk"], fit0["v_gk"]
    eta1, v1 = fit1["eta_gk"], fit1["v_gk"]
    v_sum = v0 + v1

    # Exact heteroscedastic-orthogonal (theta*, delta) decomposition
    u_gk = 1.0 / np.maximum(v_sum, 1e-12)
    delta_mu_g = np.sum(u_gk * (eta1 - eta0), axis=1) / np.sum(u_gk, axis=1)  # (G_obs,)

    inv_v0 = 1.0 / np.maximum(v0, 1e-12)
    inv_v1 = 1.0 / np.maximum(v1, 1e-12)
    theta_star = (eta0 * inv_v0 + (eta1 - delta_mu_g[:, None]) * inv_v1) / (inv_v0 + inv_v1)
    v_theta = (v0 * v1) / np.maximum(v_sum, 1e-12)

    inv_vt = 1.0 / np.maximum(v_theta, 1e-12)
    mu0_g = np.sum(theta_star * inv_vt, axis=1) / np.sum(inv_vt, axis=1)
    a_gk = theta_star - mu0_g[:, None]
    d_gk = (eta1 - eta0) - delta_mu_g[:, None]

    a_eb = _stein(a_gk, v_theta)
    d_eb = _stein(d_gk, v_sum)
    gamma0 = v0 / np.maximum(v_sum, 1e-12)
    gamma1 = 1.0 - gamma0
    eta0_eb = mu0_g[:, None] + a_eb - gamma0 * d_eb
    eta1_eb = mu0_g[:, None] + delta_mu_g[:, None] + a_eb + gamma1 * d_eb
    rates0_eb, rates1_eb = np.exp(eta0_eb), np.exp(eta1_eb)
    mech_obs = classify_4way_mechanism(rates0_eb, rates1_eb)

    # Orthogonalized anchor for the vector test only.
    a_anc = (0.50 / (0.50 + v_theta)) * a_gk
    k_star = np.argmax(a_anc, axis=1)
    idx_g = np.arange(G_obs)
    a_max = a_anc[idx_g, k_star][:, None]
    r_anc = np.exp(np.clip(a_anc - a_max, -40.0, 0.0))  # (G_obs, K)
    w_gk = -r_anc / (K - 1.0)
    w_gk[idx_g, k_star] = 0.0
    w_gk[idx_g, k_star] = -np.sum(w_gk, axis=1)  # guarantees sum_k w_gk == 0 identically

    # Exact donor-blocked contrast variance via Schur-complement pseudoinverse H_gkk^+
    s2_0, s2_1 = fit0["s2_ql"], fit1["s2_ql"]
    H0_reg, H1_reg = _regularized_information(fit0), _regularized_information(fit1)
    sol0 = np.linalg.solve(H0_reg, w_gk[:, :, None])[:, :, 0]
    sol1 = np.linalg.solve(H1_reg, w_gk[:, :, None])[:, :, 0]
    V0_g = np.maximum(s2_0 * np.sum(w_gk * sol0, axis=1), 1e-12)
    V1_g = np.maximum(s2_1 * np.sum(w_gk * sol1, axis=1), 1e-12)

    se_lin_g = np.sqrt(V0_g + V1_g)
    # Linearized Frechet test statistic
    t_stat_g = np.sum(w_gk * (eta1 - eta0), axis=1) / se_lin_g

    df0 = _QL_PRIOR_DF + float(fit0["nu_s"])
    df1 = _QL_PRIOR_DF + float(fit1["nu_s"])
    nu_eff_g = ((V0_g + V1_g) ** 2) / ((V0_g ** 2) / df0 + (V1_g ** 2) / df1)
    pval_anchor_obs = 2.0 * stats.t.sf(np.abs(t_stat_g), df=nu_eff_g)

    C_helm = _contrast_basis(K)
    diff_c = (eta1 - eta0) @ C_helm.T  # (G_obs, K-1)
    tau0, u0, V_u0, cov0, ph0, tau0_ci_lo, tau0_ci_hi = _arm_inference(
        fit0, H0_reg, C_helm, mech_obs["tau_t0"], df0)
    tau1, u1, V_u1, cov1, ph1, tau1_ci_lo, tau1_ci_hi = _arm_inference(
        fit1, H1_reg, C_helm, mech_obs["tau_t1"], df1)
    nu_u = (V_u0 + V_u1)**2 / (V_u0**2 / df0 + V_u1**2 / df1)
    t_vst = (u1 - u0) / np.sqrt(V_u0 + V_u1)
    pval_dtau_obs = 2.0 * stats.t.sf(np.abs(t_vst), df=nu_u)

    dtau_mle = tau1 - tau0
    se_dt_mle = np.sqrt((1.0 - tau0)**2 * V_u0 + (1.0 - tau1)**2 * V_u1)
    half = stats.t.ppf(0.975, df=nu_u) * se_dt_mle
    dt_lo = np.clip(np.minimum(dtau_mle - half, mech_obs["delta_tau"]), -1.0, 1.0)
    dt_hi = np.clip(np.maximum(dtau_mle + half, mech_obs["delta_tau"]), -1.0, 1.0)

    Cov_c = cov0 + cov1 + 1e-10 * np.eye(K - 1)[None, :, :]
    sol_c = np.linalg.solve(Cov_c, diff_c[:, :, None])[:, :, 0]
    bartlett_c = 1.0 + (K + 1.0) / max(float(fit0["nu_s"] + fit1["nu_s"]), 4.0)
    f_quad_g = np.maximum(np.sum(diff_c * sol_c, axis=1) / (float(K - 1) * bartlett_c), 0.0)
    pval_quad_obs = stats.f.sf(f_quad_g, dfn=K - 1, dfd=nu_eff_g)

    # Cauchy combination of the anchor and the quadratic contrast.
    p1_c = np.clip(pval_anchor_obs, 1e-15, 1.0 - 1e-15)
    p2_c = np.clip(pval_quad_obs, 1e-15, 1.0 - 1e-15)
    cct_stat = 0.5 * np.tan((0.5 - p1_c) * np.pi) + 0.5 * np.tan((0.5 - p2_c) * np.pi)
    pval_vec_obs = np.clip(0.5 - np.arctan(cct_stat) / np.pi, 0.0, 1.0)

    # Map back to full G_all arrays
    def _scatter(arr_obs):
        out = np.full(G_all, np.nan)
        out[observable] = arr_obs
        return out

    tau_t0 = _scatter(mech_obs["tau_t0"])
    tau_t1 = _scatter(mech_obs["tau_t1"])
    delta_tau = _scatter(mech_obs["delta_tau"])
    pval_dtau = _scatter(pval_dtau_obs)
    qval_dtau = _bh_fdr(pval_dtau)
    pval_vec = _scatter(pval_vec_obs)
    qval_vec = _bh_fdr(pval_vec)
    pval_quad = _scatter(pval_quad_obs)
    qval_quad = _bh_fdr(pval_quad)

    mech_full = np.full(G_all, "NA", dtype=object)
    mech_full[observable] = mech_obs["mechanism"]

    practical_remodel_call = np.isfinite(qval_vec) & (qval_vec < 0.05) & (
        (np.abs(delta_tau) >= min_abs_delta_tau) | (mech_full == "Dominant_Lineage_Swap"))
    p_hom0, p_hom1 = _scatter(ph0), _scatter(ph1)
    dt_low, dt_high = _scatter(dt_lo), _scatter(dt_hi)

    rates_t0_full = np.full((G_all, K), np.nan, dtype=np.float64)
    rates_t1_full = np.full((G_all, K), np.nan, dtype=np.float64)
    rates_t0_full[observable] = rates0_eb
    rates_t1_full[observable] = rates1_eb

    return {
        "lineages": common_lins,
        "gene_names": gene_names,
        "tau_t0": tau_t0,
        "tau_t1": tau_t1,
        "delta_tau": delta_tau,
        "tau_t0_ci_lo": _scatter(tau0_ci_lo),
        "tau_t0_ci_hi": _scatter(tau0_ci_hi),
        "tau_t1_ci_lo": _scatter(tau1_ci_lo),
        "tau_t1_ci_hi": _scatter(tau1_ci_hi),
        "dtau_ci_lo": dt_low, "dtau_ci_hi": dt_high,
        "pval_homog_t0": p_hom0, "qval_homog_t0": _bh_fdr(p_hom0),
        "pval_homog_t1": p_hom1, "qval_homog_t1": _bh_fdr(p_hom1),
        "pval_scalar_vst": pval_dtau, "qval_scalar_vst": qval_dtau,
        "pval_anchor_frechet": _scatter(pval_anchor_obs),
        "practical_remodel_call": practical_remodel_call,
        "se_dt_mle": _scatter(se_dt_mle),
        "se_lin": _scatter(se_lin_g),
        "pval_vector_remodel": pval_vec,
        "qval_vector_remodel": qval_vec,
        "pval_quad_only": pval_quad,
        "qval_quad_only": qval_quad,
        "dtau_dom": _scatter(mech_obs["dtau_dom"]),
        "dtau_off": _scatter(mech_obs["dtau_off"]),
        "d_js": _scatter(mech_obs["d_js"]),
        "mechanism": mech_full,
        "rates_t0": rates_t0_full,
        "rates_t1": rates_t1_full,
        "phi_t0_median": float(np.nanmedian(fit0["phi_eb"])),
        "phi_t1_median": float(np.nanmedian(fit1["phi_eb"])),
    }


def _check_thresholds(min_macro_cells, min_total_umi, min_abs_delta_tau):
    for name, value in (("min_macro_cells", min_macro_cells), ("min_total_umi", min_total_umi),
                        ("min_abs_delta_tau", min_abs_delta_tau)):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")


def specificity_longitudinal(
    pb: ad.AnnData,
    t0_label: str,
    t1_label: str,
    lineage_col: str = "lineage",
    time_col: str = "time",
    donor_col: str = "donor",
    min_macro_cells: int = 20,
    min_total_umi: int = 15,
    min_abs_delta_tau: float = 0.05,
    seed: int = 0,
) -> dict[str, object]:
    """Compare two strata on their common macro-lineages in gene order.

    Counts must total at least min_total_umi across both arms and be positive
    in each. The scalar variance-stabilized test targets changes in specificity.
    The vector test also detects swaps. A practical call requires vector
    q < 0.05 and either an absolute change at least min_abs_delta_tau or a
    dominant-lineage swap. Intervals are pointwise 95% confidence intervals.
    The fit is deterministic. The seed argument is accepted for compatibility.
    """
    _check_thresholds(min_macro_cells, min_total_umi, min_abs_delta_tau)
    t0, t1 = str(t0_label), str(t1_label)
    labels = pb.obs[time_col].astype(str).to_numpy()
    if t0 == t1 or t0 not in labels or t1 not in labels:
        raise ValueError("Select two distinct, observed time labels")
    rows = np.isin(labels, [t0, t1])
    arms = _rollup(pb[rows], labels[rows], lineage_col, donor_col, min_macro_cells)
    if len(set(arms[t0].lineages) & set(arms[t1].lineages)) < 2:
        raise ValueError("At least two common macro-lineages are required")
    return _compare(arms[t0], arms[t1], pb.var_names.to_numpy(), min_total_umi, min_abs_delta_tau)


def specificity(
    pb: ad.AnnData,
    lineage_col: str = "lineage",
    subcluster_col: Optional[str] = None,
    stratum_cols: Sequence[str] = ("time", "condition", "region"),
    donor_col: str = "donor",
    min_total_umi: int = 15,
    min_lineages_present: int = 3,
    n_posterior_draws: int = 250,
    prior_null_odds: float = 1.0,
    seed: int = 0,
    inplace: bool = True,
    min_macro_cells: int = 20,
    reference_stratum: Optional[str] = None,
    min_abs_delta_tau: float = 0.05,
) -> Optional[dict[str, object]]:
    """Estimate static macro and optional within-lineage specificity by stratum.

    Present stratum columns are joined with "|" and sorted lexicographically.
    Counts, library sizes and cell counts are summed by donor and lineage
    before imposing min_macro_cells across donors. Groups without cell counts
    are checked only for positive library size. The NB quasi-likelihood model
    blocks on donor. A lone donor uses a fixed dispersion prior without blocking.

    Static estimates use each stratum's eligible genes and lineages. For each
    other stratum, the longitudinal comparison uses joint shrinkage on common
    lineages relative to reference_stratum (default first sorted label).
    Comparisons with fewer than two common lineages are marked untestable.
    Legacy n_posterior_draws, prior_null_odds and seed have no effect.

    With inplace=False, return gene-by-stratum DataFrames, tau_micro by
    lineage and, for multiple strata, longitudinal results keyed by "ref->st".
    Otherwise write numeric tables to pb.varm and metadata to pb.uns["chronospec"].
    """
    _check_thresholds(min_macro_cells, min_total_umi, min_abs_delta_tau)
    cols = [c for c in stratum_cols if c in pb.obs]
    if not pb.n_obs:
        raise ValueError("At least one pseudobulk row is required")
    labels = (pb.obs[cols].astype(str).agg("|".join, axis=1).to_numpy()
              if cols else np.full(pb.n_obs, "all"))
    arms = _rollup(pb, labels, lineage_col, donor_col, min_macro_cells)
    ref = next(iter(arms)) if reference_stratum is None else str(reference_stratum)
    if ref not in arms:
        raise ValueError(f"Unknown reference_stratum {ref!r}. Available labels are {list(arms)}")
    genes = pb.var_names.to_numpy()
    result = _static(arms, genes, min_total_umi, min_lineages_present)
    micro = {}
    if subcluster_col is not None and subcluster_col in pb.obs:
        lineages = pb.obs[lineage_col].astype(str).to_numpy()
        for name in sorted(np.unique(lineages)):
            rows = lineages == name
            if pb.obs.loc[rows, subcluster_col].nunique() >= 2:
                sub = _rollup(pb[rows], labels[rows], subcluster_col, donor_col, min_macro_cells)
                micro[str(name)] = _static(sub, genes, min_total_umi, 2)["tau_macro"]
    result["tau_micro"] = micro
    if len(arms) > 1:
        result["longitudinal"] = {
            f"{ref}->{st}": _compare(arms[ref], arm, genes, min_total_umi, min_abs_delta_tau)
            for st, arm in arms.items() if st != ref
        }
    if not inplace:
        return result

    for key in _STATIC_KEYS:
        pb.varm[f"chronospec_{key}"] = result[key].to_numpy()
    metadata = pb.uns.setdefault("chronospec", {})
    metadata["strata"] = list(arms)
    metadata["dominant_lineage"] = result["dominant_lineage"].to_dict(orient="list")
    # Remove stale comparisons if the object has been subset or regrouped.
    metadata.pop("tau_micro_by_lineage", None)
    metadata.pop("longitudinal", None)
    if micro:
        metadata["tau_micro_by_lineage"] = {name: frame.to_dict() for name, frame in micro.items()}
    if "longitudinal" in result:
        metadata["longitudinal"] = result["longitudinal"]


def chronobbb_sensitivity(tau_min, tau_max, cns_mpo):
    """Compare Chrono-BBB labels under two uniform post-injury summaries.

    Apply the same thresholds to every target at both extremes. A stable
    label is reported only if both agree. Missing values remain unclassified.
    The labels are descriptive and do not establish drug safety or efficacy.
    """
    low, high, mpo = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (tau_min, tau_max, cns_mpo)))
    if np.any((low > high) | (low < 0) | (high > 1)):
        raise ValueError("Expected 0 <= tau_min <= tau_max <= 1")

    def quadrant(tau):
        return np.select(
            [~np.isfinite(tau) | ~np.isfinite(mpo), (tau >= 0.60) & (mpo >= 3.3),
             (tau >= 0.60) & (mpo < 3.0), (tau < 0.35) & (mpo >= 3.3)],
            ["NA", "Q1", "Q2", "Q4"], default="Q3",
        )

    q_low, q_high = quadrant(low), quadrant(high)
    complete = (q_low != "NA") & (q_high != "NA")
    return {
        "at_min": q_low, "at_max": q_high,
        "stable_quadrant": np.where(complete & (q_low == q_high), q_low, "NA"),
        "sensitive": complete & (q_low != q_high),
    }


def sri_orthogonal(
    X_sham: Optional[np.ndarray],
    X_veh: np.ndarray,
    X_drug: np.ndarray,
    external_injury_axis: Optional[np.ndarray] = None,
    shrinkage_lambda: Optional[float] = None,
    n_permutations: int = 2000,
    seed: int = 0,
) -> Dict[str, object]:
    """Estimate an orthogonal state reversal index and a two-sided permutation p-value.

    Split vehicle replicates separate injury-axis estimation from the drug
    contrast. With a fixed external axis, equal arm sizes yield complementary
    allocations with equal absolute statistics, doubling the exact p-value floor.
    """
    def unavailable(status):
        return {
            "sri_perp": np.nan,
            "p_perm_twosided": np.nan,
            "p_min_achievable": np.nan,
            "p_min_achievable_twosided": np.nan,
            "underpowered_exact_flag": True,
            "status": status,
        }

    if X_sham is None or len(X_sham) == 0:
        return unavailable("NA_MISSING_CONTEMPORANEOUS_SHAM")
    n_v = 0 if X_veh is None else len(X_veh)
    n_d = 0 if X_drug is None else len(X_drug)
    if n_v < 1 or n_d < 1 or (external_injury_axis is None and n_v < 2):
        return unavailable("NA_INSUFFICIENT_REPLICATES")

    X_s = np.asarray(X_sham, dtype=np.float64)
    X_v = np.asarray(X_veh, dtype=np.float64)
    X_d = np.asarray(X_drug, dtype=np.float64)
    if not all(np.isfinite(x).all() for x in (X_s, X_v, X_d)):
        return unavailable("NA_NONFINITE_STATISTIC")
    n_s, p = X_s.shape

    def _fit_lw_precision(ref_arrays: List[np.ndarray]) -> Tuple[np.ndarray, float]:
        residuals = []
        for arr in ref_arrays:
            if len(arr) >= 2:
                residuals.append(arr - arr.mean(axis=0, keepdims=True))
        if residuals:
            R = np.vstack(residuals)
            df_r = max(len(R) - len(residuals), 1)
            S = (R.T @ R) / df_r
        else:
            S = np.eye(p)

        tr_S = float(np.trace(S))
        mu_t = tr_S / max(p, 1)
        if shrinkage_lambda is None:
            if residuals and len(R) >= 3:
                delta2 = float(np.sum((S - mu_t * np.eye(p)) ** 2))
                beta2 = 0.0
                for i in range(len(R)):
                    xi = R[i : i + 1]
                    beta2 += float(np.sum(((xi.T @ xi) - S) ** 2))
                beta2 /= (len(R) ** 2)
                lam_loc = float(np.clip(beta2 / max(delta2, 1e-18), 0.05, 1.0))
            else:
                lam_loc = 1.0
        else:
            lam_loc = float(np.clip(shrinkage_lambda, 0.01, 1.0))

        Sigma_reg = (1.0 - lam_loc) * S + lam_loc * (mu_t if mu_t > 0 else 1.0) * np.eye(p)
        return np.linalg.pinv(Sigma_reg, rcond=1e-10), lam_loc

    # An external axis uses a precision matrix estimated solely from sham samples.
    W_sham, lam = _fit_lw_precision([X_s])

    def _eval_sri(Vs: np.ndarray, Vd: np.ndarray) -> float:
        if external_injury_axis is not None:
            a = np.asarray(external_injury_axis, dtype=np.float64)
            denom = float(np.sqrt(max(a @ W_sham @ a, 1e-18)))
            return float((a @ W_sham @ (Vs.mean(axis=0) - Vd.mean(axis=0))) / denom)

        # Estimate the injury axis and precision on one half of the vehicle
        # group, evaluate the drug contrast on the other, then reverse roles.
        k_half = max(len(Vs) // 2, 1)
        idx_all = set(range(len(Vs)))
        vals = []
        sham_mean = X_s.mean(axis=0)
        drug_mean = Vd.mean(axis=0)
        for comb_a in combinations(range(len(Vs)), k_half):
            comb_b = tuple(sorted(idx_all - set(comb_a)))
            va_mat = Vs[list(comb_a)]
            vb_mat = Vs[list(comb_b)]
            W1, _ = _fit_lw_precision([X_s, va_mat])
            a1 = va_mat.mean(axis=0) - sham_mean
            d1 = float(np.sqrt(max(a1 @ W1 @ a1, 1e-18)))
            s1 = float((a1 @ W1 @ (vb_mat.mean(axis=0) - drug_mean)) / d1)

            W2, _ = _fit_lw_precision([X_s, vb_mat])
            a2 = vb_mat.mean(axis=0) - sham_mean
            d2 = float(np.sqrt(max(a2 @ W2 @ a2, 1e-18)))
            s2 = float((a2 @ W2 @ (va_mat.mean(axis=0) - drug_mean)) / d2)
            vals.append(0.5 * (s1 + s2))
        return float(np.mean(vals))

    obs_sri = _eval_sri(X_v, X_d)
    if not np.isfinite(obs_sri):
        return unavailable("NA_NONFINITE_STATISTIC")

    # Swapping the groups also changes the injury axis for a split vehicle group.
    pooled_vd = np.vstack([X_v, X_d])
    n_tot = n_v + n_d
    total_combs = special.comb(n_tot, n_v, exact=True)
    symmetric = external_injury_axis is not None and n_v == n_d
    p_min_two = min(1.0, (2.0 if symmetric else 1.0) / total_combs)

    perm_vals = []
    if n_permutations <= 0:
        p_two = np.nan
    elif total_combs <= n_permutations:
        for c_v in combinations(range(n_tot), n_v):
            c_d = [i for i in range(n_tot) if i not in set(c_v)]
            perm_vals.append(_eval_sri(pooled_vd[list(c_v)], pooled_vd[c_d]))
        perm_arr = np.asarray(perm_vals)
        p_two = float(np.mean(np.abs(perm_arr) >= np.abs(obs_sri) - 1e-12))
    else:
        rng = np.random.default_rng(seed)
        for _ in range(n_permutations):
            perm_idx = rng.permutation(n_tot)
            perm_vals.append(_eval_sri(pooled_vd[perm_idx[:n_v]], pooled_vd[perm_idx[n_v:]]))
        perm_arr = np.asarray(perm_vals)
        p_two = float((1 + np.sum(np.abs(perm_arr) >= np.abs(obs_sri) - 1e-12)) / (n_permutations + 1))

    return {
        "sri_perp": obs_sri,
        "shrinkage_lambda": lam,
        "n_sham": int(n_s),
        "n_veh": int(n_v),
        "n_drug": int(n_d),
        "total_donor_combinations": int(total_combs),
        "p_min_achievable_twosided": p_min_two,
        "p_perm_twosided": p_two,
        "underpowered_exact_flag": bool(p_min_two > 0.05),
        "status": "OK",
    }


def fit_spillover_state_space_loco(
    df_trajectories: pd.DataFrame,
    cohort_col: str = "cohort",
    time_hr_col: str = "time_hours",
    state_col: str = "target_state",
    flux_col: str = "spillover_flux",
    anchor_first_post: bool = False,
    causal_flux: bool = True,
) -> Dict[str, object]:
    """Compare three state-space models by leave-one-cohort-out validation.

    By default both driven models hold the left-endpoint flux fixed over
    the entire interval. Set causal_flux=False to use the mean of both
    endpoints for sensitivity analysis. Predictions are in cohort order,
    then time order, and contain only the evaluated time points.

    Model M0 (Self-Relaxation Null, beta=0):
        dx/dt = -kappa * x   (pure decay after acute insult impulse)
    Model M1 (Linear Cross-Lineage De-Specialization Spillover):
        dx/dt = -kappa * x + beta * F(t)
    Model M2 (Nonlinear Positive-Feedback Hill n=2 + Spillover):
        dx/dt = -kappa * x + beta * F(t) + gamma * x^2 / (1 + x^2)

    When `anchor_first_post=True`, solves the initial-value forward forecasting problem initialized at
    each cohort's first post-baseline state `x(t_1)` (`t_1 > 0`), predicting all future states `t_k > t_1`
    in unseen cohorts without cross-model acute severity offset confounding (`k_params = 1, 2, 3`).
    """
    df = df_trajectories.dropna(subset=[cohort_col, time_hr_col, state_col])
    df = df.sort_values([cohort_col, time_hr_col])
    if causal_flux:
        terminal = ~df.duplicated(cohort_col, keep="last")
        df = df[terminal | df[flux_col].notna()]
    else:
        df = df.dropna(subset=[flux_col])
    if anchor_first_post:
        df = df[df[time_hr_col] > 0].copy()
        valid_c = [c for c, g in df.groupby(cohort_col) if len(g) >= 2]
        df = df[df[cohort_col].isin(valid_c)].copy()
    # Prepare interval inputs once, before either training or held-out prediction.
    curves = {}
    for cohort, sub in df.groupby(cohort_col, observed=True):
        t = sub[time_hr_col].to_numpy(dtype=float)
        F = sub[flux_col].to_numpy(dtype=float)
        flux = F[:-1] if causal_flux else 0.5 * (F[:-1] + F[1:])
        y = sub[state_col].to_numpy(dtype=float)
        mask = t > (t[0] + 1e-9 if anchor_first_post else 0.0)
        if mask.any():
            curves[cohort] = (t, flux, y, mask)
    if not curves:
        raise ValueError("At least one evaluable time point is required")

    def _simulate_cohort(curve, params: np.ndarray, model_type: str) -> np.ndarray:
        t, flux, y, mask = curve
        pred = np.zeros_like(t)
        if anchor_first_post:
            x_cur = float(y[0])
            kappa = float(params[0])
            beta = float(params[1]) if len(params) > 1 else 0.0
            gamma = float(params[2]) if len(params) > 2 else 0.0
        else:
            x_cur = float(y[0]) if t[0] == 0 else float(params[0])
            kappa = float(params[1])
            beta = float(params[2]) if len(params) > 2 else 0.0
            gamma = float(params[3]) if len(params) > 3 else 0.0
        pred[0] = x_cur

        for k in range(len(t) - 1):
            dt = max(t[k + 1] - t[k], 1e-6)
            drive_flux = flux[k]
            if (not anchor_first_post) and k == 0 and t[0] == 0:
                x0_jump = x_cur + float(params[0])
            else:
                x0_jump = x_cur

            if model_type in ("M0", "M1"):
                decay = np.exp(-kappa * dt)
                drive = (beta / max(kappa, 1e-6)) * (1.0 - decay) * drive_flux if model_type == "M1" else 0.0
                x_cur = decay * x0_jump + drive
            else:
                n_sub = min(max(int(np.ceil(dt / 6.0)), 8), 48)
                h = dt / n_sub
                x_tmp = x0_jump
                def rhs(xv):
                    xv_p = max(xv, 0.0)
                    return -kappa * xv_p + beta * drive_flux + gamma * (xv_p ** 2) / (1.0 + xv_p ** 2)

                for _ in range(n_sub):
                    k1 = rhs(x_tmp)
                    k2 = rhs(x_tmp + 0.5 * h * k1)
                    k3 = rhs(x_tmp + 0.5 * h * k2)
                    k4 = rhs(x_tmp + h * k3)
                    x_tmp = max(x_tmp + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4), 0.0)
                x_cur = x_tmp
            pred[k + 1] = x_cur
        return pred[mask]

    def _fit_model(train, model_type: str, warm_prev: Optional[np.ndarray] = None) -> np.ndarray:
        if anchor_first_post:
            bounds = {
                "M0": [(1e-5, 0.5)],
                "M1": [(1e-5, 0.5), (0.0, 2.0)],
                "M2": [(1e-5, 0.5), (0.0, 2.0), (0.0, 0.5)],
            }[model_type]
            starts = [
                np.array([0.005, 0.0, 0.0][: len(bounds)]),
                np.array([0.015, 0.02, 0.002][: len(bounds)]),
                np.array([0.040, 0.08, 0.010][: len(bounds)]),
            ]
        else:
            bounds = {
                "M0": [(0.0, 10.0), (1e-5, 0.5)],
                "M1": [(0.0, 10.0), (1e-5, 0.5), (0.0, 2.0)],
                "M2": [(0.0, 10.0), (1e-5, 0.5), (0.0, 2.0), (0.0, 0.5)],
            }[model_type]
            starts = [
                np.array([1.0, 0.005, 0.0, 0.0][: len(bounds)]),
                np.array([1.2, 0.015, 0.01, 0.002][: len(bounds)]),
                np.array([0.6, 0.040, 0.05, 0.010][: len(bounds)]),
            ]

        def loss(p):
            sse = 0.0
            for curve in train:
                _, _, y, mask = curve
                yhat = _simulate_cohort(curve, p, model_type)
                sse += float(np.sum((y[mask] - yhat) ** 2))
            return sse

        if warm_prev is not None:
            w_pad = np.zeros(len(bounds), dtype=float)
            w_pad[: len(warm_prev)] = warm_prev
            starts.insert(0, w_pad)
            w_nudge = w_pad.copy()
            w_nudge[-1] = 0.005
            starts.insert(1, w_nudge)

        best_x, best_f = starts[0], np.inf
        for x0 in starts:
            res = optimize.minimize(loss, x0=x0, bounds=bounds, method="L-BFGS-B")
            if res.fun < best_f:
                best_f = res.fun
                best_x = res.x
        return best_x

    results = {}
    prev_full = None
    y_vec = np.concatenate([y[mask] for _, _, y, mask in curves.values()])
    k_offset = 0 if anchor_first_post else 1
    for m_type, k_base in [("M0", 1), ("M1", 2), ("M2", 3)]:
        k_params = k_base + k_offset
        p_full = _fit_model(curves.values(), m_type, warm_prev=prev_full)
        prev_full = p_full
        yhat_vec = np.concatenate([_simulate_cohort(c, p_full, m_type) for c in curves.values()])
        n_obs = len(y_vec)
        rss_full = float(np.sum((y_vec - yhat_vec) ** 2))
        sigma2 = max(rss_full / max(n_obs, 1), 1e-12)
        aic = n_obs * np.log(sigma2) + 2 * k_params
        aicc = aic + (2 * k_params * (k_params + 1)) / max(n_obs - k_params - 1, 1)

        loco_yhat = []
        if len(curves) >= 2:
            for held_out, te in curves.items():
                tr = [c for name, c in curves.items() if name != held_out]
                p_fold = _fit_model(tr, m_type)
                loco_yhat.append(_simulate_cohort(te, p_fold, m_type))
            ly = y_vec
            lyh = np.concatenate(loco_yhat)
            loco_rmse = float(np.sqrt(np.mean((ly - lyh) ** 2)))
            ss_tot = float(np.sum((ly - ly.mean()) ** 2))
            loco_r2 = float(1.0 - np.sum((ly - lyh) ** 2) / max(ss_tot, 1e-12))
        else:
            loco_rmse, loco_r2 = np.nan, np.nan
            lyh = np.empty(0)

        results[m_type] = {
            "k_params": k_params,
            "fitted_params": [round(float(v), 5) for v in p_full],
            "n_post_baseline_points": int(n_obs),
            "full_rss": round(rss_full, 5),
            "AICc": round(float(aicc), 3),
            "LOCO_RMSE": round(loco_rmse, 5),
            "LOCO_predictions": lyh.tolist(),
            "full_predictions": yhat_vec.tolist(),
            "LOCO_R2": round(loco_r2, 4),
        }

    winner_loco = min(results.keys(), key=lambda m: results[m]["LOCO_RMSE"])
    results["winner_by_LOCO_RMSE"] = winner_loco
    results["spillover_incremental_gain_RMSE"] = round(
        results["M0"]["LOCO_RMSE"] - results["M1"]["LOCO_RMSE"], 5
    )
    return results
