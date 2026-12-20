from gate import gate, canary_gate, retry_limit
"""Read-only replay of saved benchmark fits. Never calls the data generator or R.

Run from the project root with python -B scripts/v40_audit_sim_benchmark_diag.py.
Printed percentages are proportions unless explicitly labelled as counts.
"""
import ast
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

import chronospec_v40_prototype as proto

ROOT = Path(__file__).resolve().parents[1]
IO = ROOT / "scratch/sim_v40_routeA"
SIM = ROOT / "scripts/v40_sim_benchmark_chronospec_vs_edger.py"
PREFIX = ROOT / "tables/SimBenchmark_v40_Planted_DeltaTau"
FOCUS = "Core_D4_phi20"


@lru_cache(maxsize=2)
def design(n, trace):
    """Decode existing Gxxxx ids from fixed row blocks in the benchmark source.

    Read group sizes and levels from literal assignments, never regenerate truth.
    """
    fn = next(x for x in ast.parse(SIM.read_text(encoding="utf-8")).body
              if isinstance(x, ast.FunctionDef) and x.name == "build_planted_truth")
    branch = next(x for x in fn.body if isinstance(x, ast.If) and
                  ast.unparse(x.test) == "include_trace_ambient")
    h0 = (branch.body if trace else branch.orelse)[0].value.elts
    assignments = {ast.unparse(x.targets[0]): x.value for x in fn.body if isinstance(x, ast.Assign)}
    assert n == ast.literal_eval(assignments["scale"].right)
    def size(x):
        return ast.literal_eval(x.args[0] if isinstance(x, ast.Call) else x)
    sizes = [size(x) for x in h0 + assignments["(n_h1a, n_h1b, n_h1c)"].elts]
    sizes.append(n - sum(sizes))
    blocks = np.repeat(["flat", "abundant", "rare", "global", "trace",
                        "H1a", "H1b", "H1c", "swap"], sizes)
    effects = ast.literal_eval(assignments["deltas"])
    i = pd.Series(blocks).groupby(blocks).cumcount().to_numpy()
    alt = np.isin(blocks, ["H1a", "H1b", "H1c"])
    bins = np.where(alt, np.take(effects, i % len(effects)), 0)
    return blocks, alt, bins, alt & ((i // len(effects)) % 2 == 1)


def run():
    by = pd.read_csv(str(PREFIX) + "_ByScenario.csv")
    st = pd.read_csv(str(PREFIX) + "_Stratified.csv")
    summary = json.loads((ROOT / "data/stage0_tensors/sim_v40_planted_deltatau_summary.json").read_text())
    manifests = pd.concat([pd.read_csv(p) for p in sorted(IO.glob("full_manifest_s*.csv"))])
    assert manifests.out_csv.is_unique
    baseline = ROOT / "scratch/sim_v40_io"
    stats_rows, effects, seen = [], [], set()
    old_scores = []
    assert len(manifests) == 55
    assert set(summary["deseq2_included_scenarios"]) == set(by[by.method.str.startswith("M4d")].scenario)
    for rep in range(summary["stress_S3_subcluster_split"]["n_reps"]):
        for suffix in ("counts.csv", "meta.csv"):
            assert (IO / f"s3_r{rep}_k9_{suffix}").read_bytes() == (IO / f"s3_r{rep}_macro_{suffix}").read_bytes()
    for source, name in (("flat", "flat_edger"), ("macro", "macro_rollup_edger")):
        drift = []
        for rep in range(summary["stress_S3_subcluster_split"]["n_reps"]):
            def series(flag):
                return pd.read_csv(IO / f"s3_r{rep}_{flag}_r_out.csv", index_col=0).m2_tau0
            before, after = series("k9"), series(source)
            assert before.index.equals(after.index) and after.notna().all()
            drift.extend(abs(before - after))
        for kind, op in (("median", np.median), ("max", np.max)):
            value = summary["stress_S3_subcluster_split"][f"{name}_K9_to_K25_{kind}_drift"]
            np.testing.assert_allclose(value, op(drift), atol=1e-14)
        print("S3", name, len(drift), np.median(drift), np.max(drift))
    n_groups = small = total = nobs = cells = sampled = 0
    cap = next(ast.literal_eval(x.value) for x in ast.walk(ast.parse(SIM.read_text(encoding="utf-8")))
               if isinstance(x, ast.Assign) and ast.unparse(x.targets[0]) == "max_tile_cells")
    for row in manifests.itertuples():
        paths = [ROOT / p for p in (row.counts_csv, row.meta_csv, row.out_csv)]
        assert all(p.resolve().parent == IO and p.name.startswith("full_") for p in paths)
        counts, meta, r = paths
        sc, rep = r.name.removeprefix("full_").removesuffix("_r_out.csv").rsplit("_r", 1)
        for item in (counts, meta):
            if (baseline / item.name).exists():
                assert item.read_bytes() == (baseline / item.name).read_bytes(), item
        digest = hashlib.sha256(counts.read_bytes()).digest()
        assert digest not in seen
        seen.add(digest)
        x, obs, z = pd.read_csv(counts, index_col=0), pd.read_csv(meta), pd.read_csv(r)
        assert np.array_equal(x.columns, obs.sample_id) and np.array_equal(x.index, z.gene)
        assert all(g == f"G{i:04d}" for i, g in enumerate(z.gene))
        assert obs.groupby("donor").time.nunique().eq(1).all()
        assert obs.groupby(["donor", "lineage"]).size().eq(1).all()
        assert obs.groupby("donor").size().eq(obs.lineage.nunique()).all()
        assert len(obs.donor.unique()) == 2 * by.loc[by.scenario.eq(sc), "D"].iloc[0]
        n_groups += len(obs)
        small += obs.n_cells.lt(40).sum()
        cells += obs.n_cells.sum()
        sampled += obs.n_cells.clip(upper=cap).sum()
        total += len(x)
        nobs += z.observable.sum()
        assert z.observable.all()
        g, alt, bins, rare = design(len(z), sc.startswith("S2"))
        swap, trace = g == "swap", g == "trace"
        null = ~(alt | swap | trace)
        pb = SimpleNamespace(layers={"counts": x.to_numpy().T}, obs=obs, var_names=x.index)
        fit = proto.specificity_v40_longitudinal(pb)
        np.testing.assert_allclose(fit["dtau_dom"] + fit["dtau_off"], fit["delta_tau"], atol=1e-12)
        for key in ("homog_t0", "homog_t1", "scalar_vst", "vector_remodel", "quad_only"):
            np.testing.assert_allclose(fit["qval_"+key], stats.false_discovery_control(fit["pval_"+key]), atol=1e-11)
        for key in ("tau_t0", "tau_t1", "dtau"):
            lo, hi = fit[key+"_ci_lo"], fit[key+"_ci_hi"]
            est = fit["delta_tau" if key=="dtau" else key]
            assert np.all((lo <= est) & (est <= hi))
            if key != "dtau":
                assert np.all(lo[fit["pval_homog_"+key[-2:]] >= .05] == 0)
            else:
                for alias in ("dtau_bayes", "dtau_wald"):
                    np.testing.assert_array_equal(lo, fit[alias+"_ci_lo"])
                    np.testing.assert_array_equal(hi, fit[alias+"_ci_hi"])
        for code, key in [("m7a", "scalar_vst"), ("m7b", "vector_remodel")]:
            for kind in ("pval", "qval"):
                z[code+"_"+kind] = fit[kind+"_"+key]
        z["m7_dtau"] = fit["delta_tau"]
        z["m7_mech"] = fit["mechanism"]
        truth = np.where(g == "H1c", bins, -bins)
        truth[trace] = -0.006
        scalar_null = null | swap
        scalar = scalar_null | alt
        vector = null | alt | swap
        true_mech = np.where(swap, "H1d", g)
        def fdp(hit, neg, pos):
            return (hit & neg).sum() / max(1, (hit & (neg | pos)).sum())
        # The old M7a is the anchor component still used by M7b.
        anchor = fit["pval_anchor_frechet"]
        past = stats.false_discovery_control(anchor) < .05
        old_scores.append(dict(scenario=sc, realized_fdp_scalar=fdp(past, null, alt),
                               matched_fdp=fdp(past, scalar_null, alt),
                               tpr_q005_h1d_swap=past[swap].mean(),
                               auprc_scalar=average_precision_score(alt[null | alt], -anchor[null | alt]),
                               matched_ap=average_precision_score(alt[scalar], -anchor[scalar])))
        for code in ("m2a","m2b","m2c","m3","m3b","m4a","m4b","m4c","m4d","m7a","m7b","m7c"):
            m = "M" + code[1:]
            test = "m7b" if code == "m7c" else code
            p, q = z[test+"_pval"].to_numpy(), z[test+"_qval"].to_numpy()
            if code == "m4d" and sc not in summary["deseq2_included_scenarios"]:
                continue
            assert np.isfinite(p).all(), (code, sc, rep)
            np.testing.assert_allclose(q, stats.false_discovery_control(p), atol=1e-11)
            calls = q < .05
            if code == "m7c":
                calls &= (np.abs(fit["delta_tau"]) >= .05) | (fit["mechanism"] == "H1d_Dominant_Lineage_Swap")
                np.testing.assert_array_equal(calls, fit["practical_remodel_call"])
            rec = dict(scenario=sc, m=m, rep=rep, tpr_q005_scalar=calls[alt].mean(),
                       tpr_q005_vector=calls[alt | swap].mean(), tpr_q005_h1d_swap=calls[swap].mean(),
                       realized_fdp_scalar=fdp(calls, scalar_null, alt),
                       realized_fdp_vector=fdp(calls, null, alt | swap))
            if code != "m7c":
                subset = scalar_null | rare
                score = -np.log10(np.clip(p, 1e-300, 1.0))
                rec.update(fpr_p005_all_h0=(p[null] < .05).mean(),
                           auprc_scalar=average_precision_score(alt[scalar], score[scalar]),
                           auroc_scalar=roc_auc_score(alt[scalar], score[scalar]),
                           auprc_vector=average_precision_score((alt | swap)[vector], score[vector]),
                           auprc_rare_h1=average_precision_score(rare[subset], score[subset]))
            if code[:2] in ("m2","m3","m7"):
                correct = z[code[:2]+"_mech"].str.split("_").str[0].values == true_mech
                dt = z[code[:2]+"_dtau"].to_numpy()
                rec.update(mech4_acc_cond_h1=correct[alt | swap].mean(),
                           mech4_acc_end2end_q005=(correct & calls)[alt | swap].mean(),
                           dtau_rmse=np.sqrt(np.mean((dt - truth)**2)),
                           dtau_rmse_rare_h1=np.sqrt(np.mean((dt[rare] - truth[rare])**2)),
                           dtau_bias_h0=dt[null].mean())
                if code.startswith("m7"):
                    lo, hi = fit["dtau_ci_lo"], fit["dtau_ci_hi"]
                    rec["tau0_ci95_cov_h0a"] = (fit["tau_t0_ci_lo"][g=="flat"] <= 1e-12).mean()
                else:
                    lo, hi = z[code+"_ci_lo"].values, z[code+"_ci_hi"].values
                rec["ci95_cov_h1"] = ((lo <= truth + 1e-12) & (hi >= truth - 1e-12))[alt].mean()
            if trace.any():
                rec["call_rate_q005_h0e_trace"] = calls[trace].mean()
            for val in np.unique(bins[alt]):
                effects.append((sc, m, val, calls[bins == val].mean()))
            stats_rows.append(rec)
    print("distinct matrices, trajectories, observable, groups, groups <40:",
          len(seen), total, nobs, n_groups, small)
    print("M5 moment input / nominal cells", sampled, cells)
    assert total + summary["stress_S3_subcluster_split"]["n_reps"] * len(z) == summary["total_gene_trajectories"]
    by["m"] = by.method.str.split("_").str[0]
    st["m"] = st.method.str.split("_").str[0]
    assert not by.duplicated(["scenario", "m"]).any()
    a = pd.DataFrame(stats_rows)
    idx = ["scenario", "m"]
    test = a.groupby(idx).mean(numeric_only=True)
    ref = by.set_index(idx).loc[test.index]
    for c in test.columns.intersection(ref.columns):
        mask = test[c].notna()
        np.testing.assert_allclose(test.loc[mask, c], ref.loc[mask, c], atol=1e-10, err_msg=c)
    e = pd.DataFrame(effects, columns=idx + ["abs_dtau_bin", "power"]).groupby(idx + ["abs_dtau_bin"]).power.mean()
    np.testing.assert_allclose(st.groupby(idx + ["abs_dtau_bin"]).tpr_q005.mean().loc[e.index], e, atol=1e-10)
    print("Validated scenario/method rows and power bins", len(test), len(e))
    archive = ROOT / "scratch/routeA_before/SimBenchmark_v40_Planted_DeltaTau_ByScenario.csv"
    if archive.exists():
        old = pd.read_csv(archive)
        original = old[old.method.str.startswith("M7a")].set_index("scenario")
        replay = pd.DataFrame(old_scores).groupby("scenario").mean()
        for field in ("realized_fdp_scalar", "tpr_q005_h1d_swap", "auprc_scalar"):
            np.testing.assert_allclose(replay[field], original.loc[replay.index, field], atol=1e-12)
        print("Old M7a, Core mean with/without swap negatives")
        print(replay[replay.index.str.startswith("Core")].mean().to_string(float_format=lambda v: f"{v:.10f}"))
    print("Replayed Core means")
    print(a[a.scenario.str.startswith("Core")].groupby("m").mean(numeric_only=True).round(6).to_string())
    print("Replayed S1 and S2")
    print(test.loc[test.index.get_level_values(0).str.startswith(("S1","S2")),
                   ["dtau_bias_h0","call_rate_q005_h0e_trace","tpr_q005_vector","realized_fdp_vector"]].to_string())


@retry_limit(2)
def main():
    gate(__file__)
    canary_gate(lambda: pd.read_csv(next(IO.glob("full_S2_*_r_out.csv")), nrows=1), "Saved R output")
    run()


if __name__ == "__main__":
    main()
