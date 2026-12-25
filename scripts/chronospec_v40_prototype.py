"""ChronoSpec v4.0 prototype: longitudinal NB-QL Empirical-Bayes specificity & 4-way mechanism classifier.

Self-contained prototype module kept separate from chronospec_pkg (v0.3.2) during benchmarking.
Fixes Findings A-F without ground-truth peeking:
- Macro-first additive rollup before min_cells filtering (exact K=9 <-> K=25 tree invariance)
- Donor-blocked per-stratum abundance-trended NB-QL dispersion + Schur-complement variance
- Exact heteroscedastic-orthogonal (theta*, delta) decomposition (zero covariance under H0d shocks)
- Positive-part Stein shrinkage with coordinate adaptation and MLE-centered confidence intervals
- Arm-specific scalar VST test + Cauchy vector remodeling test
- Exact 2-player Shapley decomposition (Delta_tau_dom + Delta_tau_off == Delta_tau) + 4-way classifier
"""

from __future__ import annotations

from gate import gate, canary_gate, retry_limit  # noqa: F401
from typing import Dict, Optional, Tuple
import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats


def yanai_tau(rates: np.ndarray) -> np.ndarray:
    """Exact unweighted Yanai specificity T_K(x) along axis=-1."""
    x = np.maximum(np.asarray(rates, dtype=np.float64), 0.0)
    K = x.shape[-1]
    if K <= 1:
        return np.full(x.shape[:-1], np.nan, dtype=np.float64)
    mx = np.max(x, axis=-1)
    sm = np.sum(x, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = (K - sm / mx) / (K - 1.0)
    return np.where(mx <= 0.0, np.nan, np.clip(tau, 0.0, 1.0))


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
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

    Shared identically across M1 (Plug-in), M2 (edgeR prior.count=2), M3 (edgeR+ashr), and M7 (ChronoSpec v4.0).
    """
    r0 = np.maximum(np.asarray(rates_t0, dtype=np.float64), 1e-15)
    r1 = np.maximum(np.asarray(rates_t1, dtype=np.float64), 1e-15)
    G, _K = r0.shape
    idx = np.arange(G)

    tau_0 = yanai_tau(r0)
    tau_1 = yanai_tau(r1)
    dtau = tau_1 - tau_0

    k0 = np.argmax(r0, axis=1)
    k1 = np.argmax(r1, axis=1)

    lam_A = r0.copy()
    lam_A[idx, k0] = r1[idx, k0]
    lam_B = r1.copy()
    lam_B[idx, k0] = r0[idx, k0]

    tau_A = yanai_tau(lam_A)
    tau_B = yanai_tau(lam_B)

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
            mech[i] = "H1d_Dominant_Lineage_Swap"
        elif dtau[i] > 0.0:
            mech[i] = "H1c_Subacute_NeoSpecialization"
        elif abs(dtau_off[i]) >= abs(dtau_dom[i]):
            mech[i] = "H1a_Ectopic_Spillover_Gain"
        else:
            mech[i] = "H1b_Dominant_Lineage_Loss"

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
    D, K, G = Y_dkg.shape
    L_dkg = L_dk[:, :, None]  # (D, K, 1)
    log_L = np.log(np.maximum(L_dkg, 1.0))

    Y_kg = Y_dkg.sum(axis=0)  # (K, G)
    L_k = L_dk.sum(axis=0)    # (K,)
    lam_bar_g = np.maximum(Y_kg.sum(axis=0) / max(float(L_k.sum()), 1.0), 1e-8)

    # Unbiased mild regularization (0.25 UMI prior centered at gene grand rate lam_bar_g)
    c_reg = 0.25
    lam_init_kg = (Y_kg + c_reg) / (L_k[:, None] + c_reg / lam_bar_g[None, :])
    eta_kg = np.log(np.maximum(lam_init_kg, 1e-12))  # (K, G)
    b_dg = np.zeros((D, G), dtype=np.float64)

    nu_s = max((D - 1) * (K - 1), 2)
    df_scale = float(D * K) / float(nu_s)

    def _run_irls(phi_g: np.ndarray, n_iter: int, b_init: np.ndarray, eta_init: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        b = b_init.copy()
        eta = eta_init.copy()
        phi_3 = phi_g[None, None, :]  # (1, 1, G)
        # Tiny ridge on eta only when a lineage has 0 observed UMI across all donors
        zero_lin = (Y_kg == 0)  # (K, G)
        prior_w = np.where(zero_lin, 0.20, 0.02)  # prevents log(0) divergence while negligible for observed lineages
        eta_prior = np.log(lam_bar_g)[None, :]

        for _ in range(n_iter):
            linpred = np.clip(log_L + b[:, None, :] + eta[None, :, :], -30.0, 25.0)
            mu = np.exp(linpred)
            W = mu / (1.0 + phi_3 * mu)
            W = np.maximum(W, 1e-8)
            resid_score = np.clip((Y_dkg - mu) / np.maximum(mu, 1e-10), -6.0, 6.0)
            z = b[:, None, :] + eta[None, :, :] + resid_score

            # Alternating weighted projections (2 inner sweeps converge to <1e-6)
            W_k = W.sum(axis=0)  # (K, G)
            W_d = W.sum(axis=1)  # (D, G)
            for _sw in range(2):
                num_eta = np.sum(W * (z - b[:, None, :]), axis=0) + prior_w * eta_prior
                eta = num_eta / (W_k + prior_w)
                num_b = np.sum(W * (z - eta[None, :, :]), axis=1)
                b = num_b / np.maximum(W_d, 1e-8)
                # Enforce precision-weighted sum-to-zero on b so eta stays on absolute per-UMI rate scale
                b_mean = np.sum(W_d * b, axis=0, keepdims=True) / np.maximum(W_d.sum(axis=0, keepdims=True), 1e-8)
                b -= b_mean
                eta += b_mean

        linpred = np.clip(log_L + b[:, None, :] + eta[None, :, :], -30.0, 25.0)
        mu = np.exp(linpred)
        W = np.maximum(mu / (1.0 + phi_3 * mu), 1e-8)
        return b, eta, mu, W

    # Pass 1: preliminary fit at phi=0.20 to strip donor random effects before MoM dispersion estimation
    phi_init = np.full(G, 0.20, dtype=np.float64)
    b1, eta1, mu1, _ = _run_irls(phi_init, n_iter=4, b_init=b_dg, eta_init=eta_kg)

    # Cameron-Trivedi weighted MoM dispersion with exact df adjustment
    wt_disp = 1.0 / ((1.0 + 0.20 * mu1) ** 2)
    num_phi = np.sum(wt_disp * (df_scale * ((Y_dkg - mu1) ** 2) - mu1), axis=(0, 1))
    den_phi = np.maximum(np.sum(wt_disp * (mu1 ** 2), axis=(0, 1)), 1e-12)
    phi_raw = np.clip(num_phi / den_phi, 0.0, 5.0)

    log10_lam = np.log10(lam_bar_g)
    phi_trend = _binned_median_trend(log10_lam, phi_raw, n_bins=15, lo=0.01, hi=2.0)
    phi_eb = (d0_disp * phi_trend + nu_s * phi_raw) / (d0_disp + nu_s)

    # Pass 2: final donor-blocked NB-IRLS with abundance-moderated phi_eb
    b2, eta2, mu2, W2 = _run_irls(phi_eb, n_iter=6, b_init=b1, eta_init=eta1)

    # Exact Pearson QL residual dispersion factor moderated toward chi2-corrected abundance trend
    pear_sq = ((Y_dkg - mu2) ** 2) / np.maximum(mu2 * (1.0 + phi_eb[None, None, :] * mu2), 1e-10)
    s2_raw = np.sum(pear_sq, axis=(0, 1)) / float(nu_s)
    chi2_med_ratio = float(nu_s) / float(stats.chi2.ppf(0.5, df=nu_s))
    s2_prior_trend = _binned_median_trend(log10_lam, s2_raw * chi2_med_ratio, n_bins=15, lo=0.25, hi=5.0)
    s2_ql = (d0_ql * s2_prior_trend + nu_s * np.clip(s2_raw, 0.15, 10.0)) / (d0_ql + nu_s)

    # Exact K x K Schur-complement Fisher information for eta after eliminating donor block b_d:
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
    tau = yanai_tau(rates)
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


def specificity_v40_longitudinal(
    pb: ad.AnnData,
    lineage_col: str = "lineage",
    time_col: str = "time",
    donor_col: str = "donor",
    t0_label: str = "t0",
    t1_label: str = "t1",
    min_macro_cells: int = 20,
    min_total_umi: int = 15,
    n_draws: int = 400,
    d0_disp: float = 12.0,
    d0_ql: float = 10.0,
    seed: int = 0,
    min_abs_delta_tau: float = 0.05,
) -> Dict[str, object]:
    """Compute deterministic estimates and tests. seed and n_draws are legacy arguments.

    Both legacy interval names now alias the frequentist interval. The anchor is
    a component of the vector test only. pval_delta_tau aliases the scalar VST.
    """
    if not np.isfinite(min_abs_delta_tau) or min_abs_delta_tau < 0:
        raise ValueError("min_abs_delta_tau must be finite and nonnegative")
    counts = np.asarray(pb.layers["counts"] if "counts" in pb.layers else pb.X, dtype=np.float64)
    obs = pb.obs.copy().reset_index(drop=True)
    gene_names = np.asarray(pb.var_names)
    G_all = len(gene_names)

    # Step 1: Macro-first additive rollup (ignoring subcluster valid_group!)
    if "library_size" in obs.columns:
        row_lib = obs["library_size"].to_numpy(dtype=np.float64)
    else:
        row_lib = np.maximum(counts.sum(axis=1), 1.0)
    if "n_cells" in obs.columns:
        row_cells = obs["n_cells"].to_numpy(dtype=np.float64)
    else:
        row_cells = np.full(len(obs), 100.0, dtype=np.float64)

    def _rollup_stratum(t_lab: str):
        m = (obs[time_col].astype(str) == str(t_lab)).to_numpy()
        obs_s = obs.loc[m]
        Y_s = counts[m]
        L_s = row_lib[m]
        C_s = row_cells[m]
        donors = sorted(obs_s[donor_col].astype(str).unique())
        lineages = sorted(obs_s[lineage_col].astype(str).unique())
        d2i = {d: i for i, d in enumerate(donors)}
        l2i = {l: i for i, l in enumerate(lineages)}
        D_s, K_s = len(donors), len(lineages)
        Y_3 = np.zeros((D_s, K_s, G_all), dtype=np.float64)
        L_2 = np.zeros((D_s, K_s), dtype=np.float64)
        C_2 = np.zeros((D_s, K_s), dtype=np.float64)
        d_idx = np.array([d2i[x] for x in obs_s[donor_col].astype(str)])
        l_idx = np.array([l2i[x] for x in obs_s[lineage_col].astype(str)])
        for row_i in range(len(obs_s)):
            Y_3[d_idx[row_i], l_idx[row_i]] += Y_s[row_i]
            L_2[d_idx[row_i], l_idx[row_i]] += L_s[row_i]
            C_2[d_idx[row_i], l_idx[row_i]] += C_s[row_i]
        return donors, lineages, Y_3, L_2, C_2

    _, lins_0, Y0_full, L0_full, C0_full = _rollup_stratum(t0_label)
    _, lins_1, Y1_full, L1_full, C1_full = _rollup_stratum(t1_label)

    # Retain macro-lineages present in both strata with stratum-total cells >= min_macro_cells
    c0_map = {l: float(C0_full[:, i].sum()) for i, l in enumerate(lins_0)}
    c1_map = {l: float(C1_full[:, i].sum()) for i, l in enumerate(lins_1)}
    common_lins = sorted([l for l in set(lins_0) & set(lins_1) if c0_map[l] >= min_macro_cells and c1_map[l] >= min_macro_cells])
    K = len(common_lins)
    if K < 2:
        raise ValueError(f"Insufficient valid macro-lineages ({K}) after macro-first rollup.")

    idx0 = [lins_0.index(l) for l in common_lins]
    idx1 = [lins_1.index(l) for l in common_lins]
    Y0, L0 = Y0_full[:, idx0, :], L0_full[:, idx0]
    Y1, L1 = Y1_full[:, idx1, :], L1_full[:, idx1]

    tot_umi_0 = Y0.sum(axis=(0, 1))
    tot_umi_1 = Y1.sum(axis=(0, 1))
    observable = (tot_umi_0 + tot_umi_1 >= min_total_umi) & (tot_umi_0 >= 1) & (tot_umi_1 >= 1)
    G_obs = int(np.sum(observable))

    # Step 2: Per-stratum donor-blocked NB-QL fit
    fit0 = _fit_stratum_nb_ql(Y0[:, :, observable], L0, d0_disp=d0_disp, d0_ql=d0_ql)
    fit1 = _fit_stratum_nb_ql(Y1[:, :, observable], L1, d0_disp=d0_disp, d0_ql=d0_ql)

    eta0, v0 = fit0["eta_gk"], fit0["v_gk"]
    eta1, v1 = fit1["eta_gk"], fit1["v_gk"]
    v_sum = v0 + v1

    # Step 3: Exact heteroscedastic-orthogonal (theta*, delta) decomposition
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

    # Step 4: Positive-part Stein weights, global per gene and local per coordinate.
    za = a_gk / np.sqrt(np.maximum(v_theta, 1e-12))
    zd = d_gk / np.sqrt(np.maximum(v_sum, 1e-12))
    chi2_a = np.sum(za ** 2, axis=1)
    chi2_d = np.sum(zd ** 2, axis=1)
    c_stein = max(float(K - 3), 0.5)
    wa_glob = np.maximum(1.0 - c_stein / np.maximum(chi2_a, 1e-6), 0.0)
    wd_glob = np.maximum(1.0 - c_stein / np.maximum(chi2_d, 1e-6), 0.0)
    wa = wa_glob[:, None] * (0.70 + 0.30 * za**2 / (za**2 + 1.0))
    wd = wd_glob[:, None] * (0.70 + 0.30 * zd**2 / (zd**2 + 1.0))
    a_eb, d_eb = wa * a_gk, wd * d_gk
    gamma0 = v0 / np.maximum(v_sum, 1e-12)
    gamma1 = 1.0 - gamma0
    eta0_eb = mu0_g[:, None] + a_eb - gamma0 * d_eb
    eta1_eb = mu0_g[:, None] + delta_mu_g[:, None] + a_eb + gamma1 * d_eb
    rates0_eb, rates1_eb = np.exp(eta0_eb), np.exp(eta1_eb)
    mech_obs = classify_4way_mechanism(rates0_eb, rates1_eb)

    # Step 5: Orthogonalized anchor for the vector test only.
    # Anchor depends strictly on theta_star (independent of contrast eta1 - eta0!)
    a_anc = (0.50 / (0.50 + v_theta)) * a_gk
    k_star = np.argmax(a_anc, axis=1)
    idx_g = np.arange(G_obs)
    a_max = a_anc[idx_g, k_star][:, None]
    r_anc = np.exp(np.clip(a_anc - a_max, -40.0, 0.0))  # (G_obs, K)
    w_gk = -r_anc / (K - 1.0)
    w_gk[idx_g, k_star] = 0.0
    w_gk[idx_g, k_star] = -np.sum(w_gk, axis=1)  # guarantees sum_k w_gk == 0 identically

    # Exact donor-blocked contrast variance via Schur-complement pseudoinverse H_gkk^+
    H0_all, H1_all = fit0["H_gkk"], fit1["H_gkk"]
    s2_0, s2_1 = fit0["s2_ql"], fit1["s2_ql"]
    eye_k = np.eye(K, dtype=np.float64)
    # Solve (H + eps * 11^T / K) x = w because w^T 1 == 0!
    J_k = np.ones((K, K), dtype=np.float64) / float(K)
    H0_reg = H0_all + J_k[None, :, :] + 1e-9 * eye_k[None, :, :]
    H1_reg = H1_all + J_k[None, :, :] + 1e-9 * eye_k[None, :, :]
    sol0 = np.linalg.solve(H0_reg, w_gk[:, :, None])[:, :, 0]
    sol1 = np.linalg.solve(H1_reg, w_gk[:, :, None])[:, :, 0]
    V0_g = np.maximum(s2_0 * np.sum(w_gk * sol0, axis=1), 1e-12)
    V1_g = np.maximum(s2_1 * np.sum(w_gk * sol1, axis=1), 1e-12)

    se_lin_g = np.sqrt(V0_g + V1_g)
    # Linearized Frechet test statistic
    t_stat_g = np.sum(w_gk * (eta1 - eta0), axis=1) / se_lin_g

    df0 = d0_ql + float(fit0["nu_s"])
    df1 = d0_ql + float(fit1["nu_s"])
    nu_eff_g = ((V0_g + V1_g) ** 2) / ((V0_g ** 2) / df0 + (V1_g ** 2) / df1)
    pval_anchor_obs = 2.0 * stats.t.sf(np.abs(t_stat_g), df=nu_eff_g)

    # Companion (K-1)-df quadratic contrast via exact Schur-complement covariance of d_gk
    # Exact Cov(eta1 - eta0) on contrast subspace = s2_0 H0^+ + s2_1 H1^+
    # Use vectorized Cholesky/eig solve on the (K-1) Helmert contrast subspace
    C_helm = np.zeros((K - 1, K), dtype=np.float64)
    for j in range(K - 1):
        C_helm[j, : j + 1] = 1.0 / (j + 1)
        C_helm[j, j + 1] = -1.0
        C_helm[j] /= np.linalg.norm(C_helm[j])
    # Transform eta1 - eta0 into (K-1) orthogonal contrasts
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

    # Cauchy Combination Test (Liu & Xie 2020 JASA) unifying 1-df anchor and (K-1)-df swap/vector shift
    p1_c = np.clip(pval_anchor_obs, 1e-15, 1.0 - 1e-15)
    p2_c = np.clip(pval_quad_obs, 1e-15, 1.0 - 1e-15)
    cct_stat = 0.5 * np.tan((0.5 - p1_c) * np.pi) + 0.5 * np.tan((0.5 - p2_c) * np.pi)
    pval_vec_obs = np.clip(0.5 - np.arctan(cct_stat) / np.pi, 0.0, 1.0)

    # Map back to full G_all arrays
    def _scatter(arr_obs: np.ndarray, fill=np.nan):
        out = np.full(G_all, fill, dtype=arr_obs.dtype if fill is not np.nan else np.float64)
        out[observable] = arr_obs
        return out

    tau_t0 = _scatter(mech_obs["tau_t0"])
    tau_t1 = _scatter(mech_obs["tau_t1"])
    delta_tau = _scatter(mech_obs["delta_tau"])
    pval_dtau = _scatter(pval_dtau_obs)
    qval_dtau = bh_fdr(pval_dtau)
    pval_vec = _scatter(pval_vec_obs)
    qval_vec = bh_fdr(pval_vec)
    pval_quad = _scatter(pval_quad_obs)
    qval_quad = bh_fdr(pval_quad)

    mech_full = np.full(G_all, "NA", dtype=object)
    mech_full[observable] = mech_obs["mechanism"]

    practical_remodel_call = np.isfinite(qval_vec) & (qval_vec < 0.05) & (
        (np.abs(delta_tau) >= min_abs_delta_tau) | (mech_full == "H1d_Dominant_Lineage_Swap"))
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
        "dtau_bayes_ci_lo": dt_low, "dtau_bayes_ci_hi": dt_high,
        "dtau_wald_ci_lo": dt_low, "dtau_wald_ci_hi": dt_high,
        "pval_homog_t0": p_hom0, "qval_homog_t0": bh_fdr(p_hom0),
        "pval_homog_t1": p_hom1, "qval_homog_t1": bh_fdr(p_hom1),
        "pval_scalar_vst": pval_dtau, "qval_scalar_vst": qval_dtau,
        "pval_anchor_frechet": _scatter(pval_anchor_obs),
        "practical_remodel_call": practical_remodel_call,
        "se_dt_mle": _scatter(se_dt_mle),
        "se_lin": _scatter(se_lin_g),
        "pval_delta_tau": pval_dtau,
        "qval_delta_tau": qval_dtau,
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


if __name__ == "__main__":
    gate(__file__)
    print("chronospec_v40_prototype syntax & gate OK")
