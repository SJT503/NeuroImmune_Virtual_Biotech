"""Deterministic regression tests for static and longitudinal inference."""

from pathlib import Path
import re

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

import chronospec as cs


def _paired_counts(scenario, seed, n_genes=800):
    """Independent gamma-Poisson replicates with shared donor effects and known tau."""
    rng = np.random.default_rng(seed)
    genes = np.arange(n_genes)
    k = 7
    dominant = genes % k
    # In each quarter, plant flat, stable, decreasing or increasing specificity.
    tau0 = np.choose(genes * 4 // n_genes, [0.0, 0.75, 0.80, 0.40])
    tau1 = np.choose(genes * 4 // n_genes, [0.0, 0.75, 0.40, 0.80])
    if scenario == "shock":
        tau1 = tau0.copy()
    elif scenario == "swap":
        tau0 = tau1 = np.full(n_genes, 0.80)
    amplitude = 10.0 ** rng.uniform(-4.3, -3.2, size=n_genes)
    rows, meta = [], []
    for time, tau in enumerate((tau0, tau1)):
        peak = (dominant + (time if scenario == "swap" else 0)) % k
        rates = np.repeat((1.0 - tau)[:, None], k, axis=1)
        rates[genes, peak] = 1.0
        rates *= amplitude[:, None]
        shock = scenario == "shock" and time == 1
        phi = 0.10 * (3.5 if shock else 1.0)
        for donor in range(8):
            effect = rng.lognormal(-0.02, 0.20, n_genes)
            for i, cells in enumerate((60, 120, 240, 480, 960, 1920, 3840)):
                depth = cells * (1000 if shock else 2000)
                noise = rng.gamma(1.0 / phi, phi, n_genes)
                rows.append(rng.poisson(depth * rates[:, i] * effect * noise))
                meta.append((f"t{time}", f"d{time}_{donor}", f"L{i}", cells, depth))
    obs = pd.DataFrame(meta, columns=["time", "donor", "lineage", "n_cells", "library_size"])
    obs.index = obs.index.astype(str)
    pb = ad.AnnData(X=np.stack(rows), obs=obs)
    return pb, tau0, tau1


def test_cn4_macro_first_rollup_60cell_split_30_30_exact_invariance():
    rng = np.random.default_rng(20261219)
    for k, n_sub in [(7, 24), (9, 25)]:
        # Split one lineage into two and one abundant lineage into the remaining subgroups.
        labels = [(f"L{i}", f"L{i}_{j}") for i, n in enumerate([2, n_sub-k, *([1]*(k-2))])
                  for j in range(n) for _ in range(30 if i == 0 else 45)]
        obs = pd.DataFrame([(f"t{t}", f"D{d}", lin, sub)
                            for t in range(2) for d in range(3) for lin, sub in labels],
                           columns=["time", "donor", "lineage", "subcluster"])
        obs.index = obs.index.astype(str)
        X = rng.poisson(1.0, size=(len(obs), 32))
        X[obs.lineage == "L0", 0] += 15
        adata = ad.AnnData(X=sparse.csr_matrix(X), obs=obs)
        keys = ["time", "donor", "lineage"]
        coarse = cs.pp.pseudobulk(adata, groupby=keys, min_cells=40)
        fine = cs.pp.pseudobulk(adata, groupby=keys + ["subcluster"], min_cells=40, block_size=89)
        rare = fine.obs.loc[fine.obs.lineage == "L0"]
        assert len(rare) == 12 and (rare.n_cells == 30).all() and not rare.valid_group.any()
        assert fine.obs.subcluster.nunique() == n_sub
        assert (coarse.obs.loc[coarse.obs.lineage == "L0", "n_cells"] == 60).all()
        assert fine.uns["chronospec"]["version"] == "0.4.0"
        # 100 cells exceeds even the unsplit donor count but permits all 180 pooled cells.
        a = cs.tl.specificity(coarse, min_macro_cells=100, inplace=False)
        b = cs.tl.specificity(fine, min_macro_cells=100, inplace=False)
        assert (b["dominant_lineage"].iloc[0] == "L0").all()
        drift = np.max(np.abs(a["tau_macro"].values - b["tau_macro"].values))
        assert drift == 0.0
        for field in ("delta_tau", "rates_t0", "rates_t1", "qval_vector_remodel"):
            np.testing.assert_array_equal(a["longitudinal"]["t0->t1"][field],
                                          b["longitudinal"]["t0->t1"][field])
        # Single-donor inference also retains both small subgroups.
        single = fine[fine.obs.donor == "D0"].copy()
        single.layers["counts"] = sparse.csr_matrix(single.layers["counts"])
        result = cs.tl.specificity_longitudinal(single, "t0", "t1")
        assert len(result["lineages"]) == k and np.isfinite(result["delta_tau"]).all()
        del single.obs["n_cells"]
        del single.obs["library_size"]
        fallback = cs.tl.specificity_longitudinal(single, "t0", "t1", min_macro_cells=10000)
        np.testing.assert_array_equal(fallback["delta_tau"], result["delta_tau"])


def test_cn3_test_duality_ci_coverage_h0a_and_h1():
    pb, t0, t1 = _paired_counts("coverage", seed=186)
    static = cs.tl.specificity(pb, inplace=False)
    tau, lo, hi = (static[k].values for k in ("tau_macro", "tau_ci_low", "tau_ci_high"))
    assert ((lo <= tau) & (tau <= hi)).all()
    assert (lo[static["pval_homog"].values >= 0.05] == 0).all()
    assert (np.mean(lo[t0 == 0] == 0, axis=0) >= 0.90).all()
    pair = cs.tl.specificity_longitudinal(pb, "t0", "t1")
    truth = t1 - t0
    covered = (pair["dtau_ci_lo"] <= truth) & (pair["dtau_ci_hi"] >= truth)
    assert covered[truth == 0].mean() >= 0.90
    assert covered[truth != 0].mean() >= 0.90
    assert np.max(np.abs(pair["dtau_dom"] + pair["dtau_off"] - pair["delta_tau"])) < 1e-12
    for field in ("tau_t0", "tau_t1", "delta_tau", "dtau_ci_lo", "dtau_ci_hi",
                  "pval_homog_t0", "pval_scalar_vst", "qval_vector_remodel"):
        np.testing.assert_array_equal(pair[field], static["longitudinal"]["t0->t1"][field])
    assert "chronospec" not in pb.uns
    cs.tl.specificity(pb, reference_stratum="t1")
    rev = pb.uns["chronospec"]["longitudinal"]["t1->t0"]
    np.testing.assert_allclose(rev["delta_tau"], -pair["delta_tau"], atol=1e-12)
    # Include a third stratum and an unobservable gene without changing gene order.
    third = pb[pb.obs.time == "t1"].copy()
    third.obs["time"] = "t2"
    combined = ad.concat([pb, third], index_unique="-")
    combined.X[:, 0] = 0
    comparisons = cs.tl.specificity(combined, reference_stratum="t1", inplace=False)["longitudinal"]
    assert set(comparisons) == {"t1->t0", "t1->t2"}
    for comparison in comparisons.values():
        assert np.isnan(comparison["qval_vector_remodel"][0])
        assert comparison["mechanism"][0] == "NA"
        assert not comparison["practical_remodel_call"][0]


def test_cn1_shapley_additivity_and_4way_mechanism_separation():
    start = [[9, 1, 1], [9, 1, 1], [1, 1, 1], [9, 1, 1]]
    end = [[9, 3, 3], [3, 1, 1], [9, 1, 1], [1, 9, 1]]
    out = cs.tl.classify_4way_mechanism(start, end)
    assert np.max(np.abs(out["dtau_dom"] + out["dtau_off"] - out["delta_tau"])) < 1e-12
    np.testing.assert_allclose(out["delta_tau"], [-2/9, -2/9, 8/9, 0], atol=1e-14)
    assert out["dtau_dom"][0] == out["dtau_off"][1] == 0
    assert out["mechanism"].tolist() == [
        "Ectopic_Spillover_Gain", "Dominant_Lineage_Loss",
        "Subacute_NeoSpecialization", "Dominant_Lineage_Swap",
    ]
    assert 0 < out["d_js"][-1] <= 1
    # Two summaries of the same target must expose any change in quadrant.
    q = cs.tl.chronobbb_sensitivity([0.2, 0.7, np.nan], [0.8, 0.8, 0.8], 4.0)
    assert q["at_min"].tolist() == ["Q4", "Q1", "NA"]
    assert q["at_max"].tolist() == ["Q1", "Q1", "Q1"]
    assert q["sensitive"].tolist() == [True, False, False]
    assert q["stable_quadrant"].tolist() == ["NA", "Q1", "NA"]


def test_scalar_vst_swap_invariance_vs_vector_swap_detection():
    pb, t0, t1 = _paired_counts("swap", seed=292)
    np.testing.assert_array_equal(t0, t1)
    pair = cs.tl.specificity_longitudinal(pb, "t0", "t1", min_abs_delta_tau=1.0)
    assert np.isfinite(pair["qval_scalar_vst"]).all()
    assert (pair["qval_scalar_vst"] < 0.05).mean() < 0.10
    detected = pair["qval_vector_remodel"] < 0.05
    assert detected.mean() >= 0.85
    swapped = pair["mechanism"] == "Dominant_Lineage_Swap"
    assert (swapped & detected).any()
    np.testing.assert_array_equal(pair["practical_remodel_call"], detected & swapped)


def test_h0d_acute_dispersion_depth_shock_robustness():
    pb, t0, t1 = _paired_counts("shock", seed=403)
    np.testing.assert_array_equal(t0, t1)
    pair = cs.tl.specificity_longitudinal(pb, "t0", "t1")
    assert abs(pair["delta_tau"].mean()) < 0.025
    assert np.isfinite(pair["pval_vector_remodel"]).all()
    assert (pair["pval_vector_remodel"] < 0.05).mean() <= 0.075


def test_cn6_sri_orthogonal_nv1_and_external_axis_floor():
    rng = np.random.default_rng(6)
    sham, vehicle, drug = rng.normal(size=(3, 3, 8))
    for s, v, d, status in [
        (None, vehicle, drug, "NA_MISSING_CONTEMPORANEOUS_SHAM"),
        (sham[:0], vehicle, drug, "NA_MISSING_CONTEMPORANEOUS_SHAM"),
        (sham, vehicle[:1], drug, "NA_INSUFFICIENT_REPLICATES"),
        (sham, vehicle[:0], drug, "NA_INSUFFICIENT_REPLICATES"),
        (sham, vehicle, drug[:0], "NA_INSUFFICIENT_REPLICATES"),
    ]:
        out = cs.tl.sri_orthogonal(s, v, d)
        assert out["status"] == status
        for field in ("sri_perp", "p_perm_twosided", "p_min_achievable_twosided"):
            assert np.isnan(out[field])
        assert out["underpowered_exact_flag"] is True
    nan_axis = cs.tl.sri_orthogonal(sham, vehicle, drug, np.full(8, np.nan))
    assert nan_axis["status"] == "NA_NONFINITE_STATISTIC"
    assert np.isnan(nan_axis["p_perm_twosided"])
    ext = cs.tl.sri_orthogonal(sham, vehicle, drug, np.ones(8))
    assert ext["status"] == "OK" and ext["p_perm_twosided"] >= 0.10
    assert ext["p_min_achievable_twosided"] == 0.10
    assert ext["underpowered_exact_flag"] is True
    unbalanced = cs.tl.sri_orthogonal(sham, vehicle[:1], drug, np.ones(8))
    assert unbalanced["p_min_achievable_twosided"] == 0.25


def test_loco_ode_causal_flux_zero_future_lookahead():
    rows = []
    for c in range(3):
        state = 0.2
        for t, f in zip([0, 6, 12, 18, 24], [0.2, 0.9, 0.4, 0.7, 0.1]):
            flux = f + 0.1*c
            rows.append((c, t, state, flux))
            state = np.exp(-0.3)*state + (1 - np.exp(-0.3))*2.0*flux
    df = pd.DataFrame(rows, columns=["cohort", "time_hours", "target_state", "spillover_flux"])
    changed = df.copy()
    changed.loc[df.time_hours == 24, "spillover_flux"] += 100.0
    fit = cs.tl.fit_spillover_state_space_loco
    original, perturbed = fit(df), fit(changed, causal_flux=True)
    sensitivity = fit(changed, causal_flux=False)
    for name in ("M1", "M2"):
        assert original[name]["LOCO_RMSE"] == perturbed[name]["LOCO_RMSE"]
        for field in ("LOCO_predictions", "full_predictions"):
            pred = np.asarray(original[name][field])
            assert pred.shape == (12,) and np.isfinite(pred).all()
            np.testing.assert_array_equal(pred, perturbed[name][field])
            assert not np.allclose(pred, sensitivity[name][field])


def test_public_package_hygiene_and_dependencies():
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["version"] == cs.__version__ == "0.4.0"
    assert "matplotlib>=3.7" in project["dependencies"]
    assert callable(cs.constitution.parse_timepoint_strict)
    forbidden = re.compile(r"\b(?:Role\s*[1-5]|C[2-4]\.[0-9]+|Gate\s*G[1-7]|Rule\s*8D|constitution)\b", re.I)
    files = [root / "README.md", root / "pyproject.toml", *(root / "src/chronospec").glob("*.py")]
    for file in files:
        body = file.read_text(encoding="utf-8")
        if file.name == "__init__.py":
            body = body.replace("from . import constitution,", "").replace('"constitution",', "")
        assert not forbidden.search(body), file
