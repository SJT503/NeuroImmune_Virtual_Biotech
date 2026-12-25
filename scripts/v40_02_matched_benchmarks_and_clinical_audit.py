from gate import canary_gate
"""Route A P2-2. Recompute from project-local counts and P2-1 tensors only."""
from gate import gate, pass_gate, retry_limit
import os
for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"
import itertools
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import v40_01_resweep_all_12_cohorts as sw
from v32_01a_ingest_and_analyze_part1_cohorts import load_gse180862_deduplicated
from v32_02_benchmark_and_clinical_audit import plug_in_yanai_tau_from_pb, seismic_score_from_pb

ROOT, DATA, TABLES = sw.ROOT, sw.DATA, sw.TABLES
CACHE = ROOT / "scratch/v40_edger_real"
R = Path(os.environ.get("RSCRIPT_EXE") or shutil.which("Rscript") or "Rscript")
RSCRIPT = ROOT / "scripts/v40_02_edger_real_cohorts.R"
OT = DATA / "opentargets_v4_11diseases_leakfree_targets.csv"
TRIALS = ROOT / "v_round2_archive/tables/TableS1_230_ClinicalTrials_MultiAgent_Audit.csv"
RAW = DATA.parent / "raw_geo_mtx/GSE180862"
GENES = DATA / "v40_multicohort_cns_gene_features.csv"
TABLE3 = TABLES / "v40_Table3_Matched_Translational_Benchmark.csv"
RANK = TABLES / "v40_Full_Ortholog_Target_Ranking_Ledger.csv"
AUDIT = TABLES / "v40_ClinicalTrials_Target_Audit.csv"
PRISMA = TABLES / "v40_ClinicalTrials_Full_PRISMA_Ledger.csv"
SUMMARY = DATA / "v40_p2_2_benchmark_summary.json"
CS = (*sw.SC, sw.FACS[1])
HUMAN = sw.SC[-1]
# Extra human phase contributes only to nuisance/dispersion fitting.
REGIONS = {
    "ctx18": (CS[0], "Cortex", ["0h_Sham", "24h_TBI", "7d_TBI"]),
    "hip18": (CS[0], "Hippocampus", ["0h_Sham", "24h_TBI", "7d_TBI"]),
    "ctx247": (CS[1], "Cortex", ["0h_Sham21d", "7d_TBI", "21d_TBI"]),
    "hip247": (CS[1], "Hippocampus", ["0h_Sham21d", "7d_TBI", "21d_TBI"]),
    "swi226": (CS[2], "Cortex_SWI", ["0h_Intact", "5d_SWI"]),
    "human": (HUMAN, "Cortex", ["0h_Control", "Acute_24_57h", "Subacute_84_192h"]),
}
EXTRA = "Hyperacute_4_9h"
sha = sw.sha


def preflight():
    assert __debug__ and R.is_file() and RSCRIPT.is_file() and sw.cs.__version__ == "0.4.0"
    assert Path(__file__).resolve().parents[1] == ROOT and shutil.disk_usage(ROOT).free > 1_000_000_000
    manifest = json.loads((DATA / sw.MASTER).read_text(encoding="utf8"))
    assert manifest["chronospec"] == "0.4.0"
    assert sha(Path(sw.__file__)) == manifest["script_sha256"]
    assert sha(TABLES / sw.CAT) == manifest["table_sha256"][sw.CAT]
    for c in CS:
        assert sha(sw.FILES[c]) == manifest["fits"][c]["output_sha256"]
    bulk = sw.FILES[sw.BULK[-1]]
    assert sha(bulk) == manifest["inventory"][bulk.name]["input_sha256"]
    raw = sorted(RAW.glob("*.gz"))
    assert len(raw) == 16 and all(p.stat().st_size > 0 for p in raw)
    assert len(pd.read_csv(TRIALS)) == 230 and pd.read_csv(OT).human_symbol.is_unique
    sources = [*raw, OT, TRIALS, REGISTRY, TABLES / sw.CAT, DATA / sw.MASTER, bulk, RSCRIPT,
               *[sw.FILES[c] for c in CS], Path(sw.__file__),
               ROOT / "scripts/v32_01a_ingest_and_analyze_part1_cohorts.py",
               ROOT / "scripts/v32_02_benchmark_and_clinical_audit.py"]
    inputs = {p.relative_to(ROOT).as_posix(): sha(p) for p in sources}
    CACHE.mkdir(exist_ok=True, parents=True)
    # Scope the preflight marker to this run's cache, leaving older gates alone.
    pass_gate(CACHE)
    gate(CACHE / Path(__file__).name)
    return inputs


def export_edger():
    jobs = {}
    for c in dict.fromkeys(row[0] for row in REGIONS.values()):
        a, groups, _ = sw.load_input(c)
        for tag, (cohort, reg, phases) in REGIONS.items():
            if c != cohort:
                continue
            col = "phase_bin" if c == HUMAN else "nat_phase"
            fit_phases = phases + ([EXTRA] if c == HUMAN else [])
            o = a.obs.iloc[groups[reg]].copy()
            o = o[o[col].isin(fit_phases)]
            lin = sorted(set.intersection(*(set(sw.active(o[o[col] == p])) for p in fit_phases)))
            assert len(lin) >= 2
            o = o[o.lineage.isin(lin)]
            vals, rows = [], []
            for (p, d, l), g in o.groupby([col, "donor", "lineage"], observed=True, sort=True):
                z = a.layers["counts"][a.obs_names.get_indexer(g.index)].sum(axis=0, dtype=np.int64)
                assert z.sum() == g.library_size.sum()
                rows.append([f"s{len(rows)}", p, d, l, int(z.sum()), int(g.n_cells.sum())])
                vals.append(z)
            meta = pd.DataFrame(rows, columns=["sample_id","phase","donor","lineage","library_size","n_cells"])
            assert meta.groupby("donor").phase.nunique().eq(1).all()
            if c == HUMAN:
                assert meta.donor.nunique() == 15 and meta[meta.phase.isin(phases)].donor.nunique() == 10
            counts = pd.DataFrame(np.array(vals).T, index=a.var_names, columns=meta.sample_id)
            prefix = CACHE / f"v40_{tag}"
            counts.to_csv(f"{prefix}_counts.csv", index_label="gene")
            meta.to_csv(f"{prefix}_obs.csv", index=False)
            jobs[tag] = dict(cohort=c, region=reg, lineages=lin, n_samples=len(meta),
                             donors=meta.groupby("phase").donor.nunique().to_dict(), features_from=phases)
        del a
    pd.DataFrame({"id": list(jobs)}).to_csv(CACHE / "v40_manifest.csv", index=False)
    assert list(jobs) == list(REGIONS)
    return jobs


def run_r(mode):
    cmd = [R.as_posix(), "--vanilla", RSCRIPT.relative_to(ROOT).as_posix(), mode]
    print("RUN", cmd, flush=True)
    output = []
    with subprocess.Popen(cmd, cwd=ROOT, env=dict(os.environ, LANG="C", LC_ALL="C"),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf8", errors="replace") as proc:
        for line in proc.stdout:
            output.append(line.rstrip())
            print(line.rstrip(), flush=True)
        code = proc.wait()
    (CACHE / f"v40_R_{mode}.log").write_text("\n".join(output), encoding="utf8")
    if code:
        raise subprocess.CalledProcessError(code, cmd)
    assert any("edgeR" in s and "SerialParam" in s for s in output)
    if mode == "canary":
        x = pd.read_csv(CACHE / "v40_canary.csv", index_col=0)
        assert x.notna().sum().min() > 0 and x.notna().any(axis=1).sum() <= 250
    else:
        assert all(any(s.startswith(tag+" genes_fit") for s in output) for tag in REGIONS)
    return dict(command=cmd, returncode=code, output=output)


def prepare_r():
    jobs = export_edger()
    test = canary_gate(lambda: run_r("canary"), "250 real genes, donor-blocked edgeR")
    receipt = CACHE / "v40_edger_receipt.json"
    if receipt.exists() and "--refit" not in sys.argv:
        previous = json.loads(receipt.read_text(encoding="utf8"))
        digests = previous["cache_sha256"]
        expected = {"v40_manifest.csv"} | {f"v40_{tag}_{suffix}.csv" for tag in jobs
                                            for suffix in ("counts","obs","tau")}
        if (previous["jobs"] == jobs and previous["helper_sha256"] == sha(RSCRIPT)
                and previous["returncode"] == 0 and set(digests) == expected
                and test["output"][0].replace("canary","full") in previous["output"]
                and all((CACHE/p).exists() and sha(CACHE/p) == h for p,h in digests.items())):
            print("Verified all edgeR cache bytes against fresh export and R version", flush=True)
            return dict(previous, reused=True, canary=test)
    fit = run_r("full")
    fit["jobs"] = jobs
    fit["cache_sha256"] = {p.name:sha(p) for p in CACHE.glob("v40_*.csv") if p.name != "v40_canary.csv"}
    fit["helper_sha256"] = sha(RSCRIPT)
    (CACHE / "v40_edger_receipt.json").write_text(json.dumps(fit, indent=2), encoding="utf8")
    return dict(fit, reused=False, canary=test)


def by_symbol(frame):
    # Follow the archived case-insensitive join. This is a symbol proxy, not an
    # independently curated orthology map. Preserve gene identity through fitting.
    return frame.groupby(frame.index.str.upper(), sort=False).mean()


def single_cell(pb):
    a = load_gse180862_deduplicated()
    assert a.shape == (75696, 34744) and a.obs_names.is_unique and a.var_names.equals(pb.var_names)
    x = a.layers["counts"].tocsr()
    assert x.has_canonical_format and x.min() >= 0
    x.eliminate_zeros()
    o = a.obs
    natural = o.condition.isin(["Sham","TBI"])
    # Check every donor-lineage and gene against the G2-tested, SHA-pinned tensor.
    keys = ["donor","time","surgical_batch","condition","region","lineage"]
    obs_idx = pd.MultiIndex.from_frame(pb.obs[keys].astype(str))
    assert obs_idx.is_unique
    groups = o[natural].groupby(keys, observed=True).indices
    assert len(groups) == len(obs_idx)
    ix = np.flatnonzero(natural)
    for key, ii in groups.items():
        j = obs_idx.get_loc(key)
        assert len(ii) == pb.obs.n_cells.iloc[j]
        np.testing.assert_array_equal(np.asarray(x[ix[ii]].sum(0)).ravel(), pb.layers["counts"][j])
    phase = np.where(o.condition == "Sham", "0h_Sham", o.time.astype(str) + "_TBI")
    lib = np.asarray(x.sum(axis=1)).ravel()
    assert (lib[ix] > 0).all() and set(phase[ix]) == set(REGIONS["ctx18"][2])
    info = dict(raw_shape=list(a.shape), unique_barcodes=a.obs_names.nunique(),
                conditions=o.condition.value_counts().to_dict(), natural_cells=len(ix),
                excluded_cells=int((~natural).sum()), verified_pb_rows=len(groups), cells_per_lineage={})
    ans = {}
    for label, suffix in zip(REGIONS["ctx18"][2], ["0","24h","7d"]):
        take = ix[phase[ix] == label]
        lineages = o.iloc[take].lineage
        means, detect = [], []
        info["cells_per_lineage"][label] = lineages.value_counts().to_dict()
        for lineage in sorted(lineages.unique()):
            rows = take[(lineages == lineage).to_numpy()]
            block = x[rows].astype(np.float64)
            detect.append(np.bincount(block.indices, minlength=a.n_vars) / len(rows))
            block.data = np.log1p(block.data * np.repeat(1e4/lib[rows], np.diff(block.indptr)))
            means.append(np.asarray(block.sum(0)).ravel() / len(rows))
        means = np.vstack(means)
        det = np.vstack(detect)
        assert (det >= 0).all() and (det <= 1).all()
        total = means.sum(axis=0)
        score = (means * det).max(axis=0) / np.where(total > 0, total, np.nan)
        # Dense direct check on actual individual cells (no pseudobulk detection).
        for gene in ["Aqp4", "Snap25", "Gfap", "Mbp", "Hexb"]:
            j = a.var_names.get_loc(gene)
            umi = x[take, j].toarray().ravel()
            frame = pd.DataFrame({"m":np.log1p(1e4*umi/lib[take]), "f":umi>0})
            g = frame.groupby(lineages.to_numpy()).mean()
            np.testing.assert_allclose(score[j], (g.m*g.f).max()/g.m.sum(), rtol=1e-11)
        ans["sc_seismic_"+suffix] = score
    out = by_symbol(pd.DataFrame(ans, index=a.var_names))
    for tag in ("24h","7d"):
        out["delta_sc_seismic_"+tag] = out["sc_seismic_"+tag] - out.sc_seismic_0
    out["max_abs_delta_sc_seismic"] = out[["delta_sc_seismic_24h","delta_sc_seismic_7d"]].abs().max(axis=1)
    print("RAW CELL AUDIT", info, flush=True)
    return out, info


def pb_features(a, c):
    o = a.obs
    lo, hi = ("0h_Sham","7d_TBI") if c == CS[0] else ("0h_Intact","5d_SWI")
    def cpm(p):
        x = a.layers["counts"][(o.nat_phase == p).to_numpy()].sum(0)
        return 1e6 * x / x.sum()
    base = np.log2(1+cpm(lo))
    z = pd.DataFrame(index=a.var_names)
    z["pb_abs_log2fc_" + ("18" if c == CS[0] else "226")] = abs(np.log2(1+cpm(hi)) - base)
    if c == CS[0]:
        z["base_log2cpm"] = base
    z = by_symbol(z)
    if c == CS[0]:
        mask = (o.nat_phase == lo).to_numpy()
        z["static_yanai_tau0"] = plug_in_yanai_tau_from_pb(a, mask)
        z["pb_seismic_0"] = seismic_score_from_pb(a, mask)
    return z


def network_features():
    a, _, _ = sw.load_input(sw.BULK[-1])
    genes = a.var_names.str.upper()
    x = np.asarray(a.X, dtype=float)
    assert x.shape[0] == 129 and np.isfinite(x).all() and genes.is_unique
    z = (x-x.mean(0))/np.maximum(x.std(0), 1e-6)
    seeds = "STAT1 IRF7 C1QA C1QB C3 IL1B TNF CASP1 GFAP SERPINA3 CD68 TYROBP TREM2 SPP1".split()
    seed_ix = np.flatnonzero(genes.isin(seeds))
    assert len(seed_ix) > 1
    # Absolute correlation with the reference module (decoupleR-style proxy).
    # Exclude the gene itself from both module and degree calculations.
    total = z[:, seed_ix].sum(1)
    coupling = np.abs(z.T @ total)/(len(z)*total.std())
    for j in seed_ix:
        v = total-z[:,j]
        coupling[j] = abs(z[:,j] @ v)/(len(z)*v.std())
    hubs = np.argsort(x.var(0))[-500:]
    corr = abs(z.T @ z[:,hubs])/len(z)
    corr[hubs, np.arange(len(hubs))] = 0
    denom = len(hubs) - np.isin(np.arange(len(genes)), hubs).astype(int)
    return pd.DataFrame(dict(decoupler_pathway_coupling=coupling,
                             network_hub_centrality=(corr >= .45).sum(1)/denom), index=genes)


def scalar_features(tables, prefix):
    bases, injuries, changes = {}, {}, {}
    for tag, t in tables.items():
        base = t.iloc[:,0]
        bases[tag] = base
        for label in t.columns[1:]:
            injuries[tag,label] = t[label]
            changes[tag,label] = t[label] - base
    injury, delta = pd.DataFrame(injuries), pd.DataFrame(changes)
    h = tables["human"]
    return pd.DataFrame({
        "mean_tau0":pd.DataFrame(bases).mean(axis=1),
        "min_tau_injury":injury.min(axis=1), "max_tau_injury":injury.max(axis=1),
        "mean_delta_tau":delta.mean(axis=1), "abs_remodeling_amp":delta.abs().max(axis=1),
        "human_tau0":h["0h_Control"], "human_tau_subacute":h["Subacute_84_192h"],
        "human_delta_subacute":h["Subacute_84_192h"]-h["0h_Control"],
    }).add_prefix(prefix+"_")


VECTOR = ["cs_max_d_js", "cs_min_neglog10_qvec", "cs_n_cohorts_practical",
          "cs_any_swap_call", "cs_mean_abs_dtau_dom", "cs_mean_abs_dtau_off"]
SCALARS = ["mean_tau0","min_tau_injury","max_tau_injury","mean_delta_tau",
           "abs_remodeling_amp","human_tau0","human_tau_subacute","human_delta_subacute"]


def longitudinal(a, c, regions, catalog):
    """Reconcile selected catalog entries to complete native vectors, including nulls."""
    parts = []
    checked = 0
    fields = ["tau_t0","tau_t1","delta_tau","d_js","qval_vector_remodel","dtau_dom","dtau_off"]
    for key, r in a.uns["chronospec"]["longitudinal"].items():
        u, v = key.split("->")
        reg = u.split("|")[0] if "|" in u else next(iter(regions))
        lo, hi = u.split("|")[-1], v.split("|")[-1]
        q = catalog[(catalog.region==reg) & (catalog.contrast_t0==lo) & (catalog.contrast_t1==hi)]
        assert len(q) and q.gene.is_unique
        ix = a.var_names.get_indexer(q.gene)
        assert (ix >= 0).all() and (q.gene.str.upper() == q.gene_upper).all()
        np.testing.assert_array_equal(a.var_names, r["gene_names"])
        vec = pd.DataFrame({s:r[s] for s in fields}, index=a.var_names)
        np.testing.assert_allclose(vec.iloc[ix], q[fields], equal_nan=True, atol=1e-13, rtol=1e-12)
        valid = vec.tau_t0.notna().to_numpy()
        call = np.asarray(r["practical_remodel_call"], dtype=bool) & valid
        swap = np.asarray(r["mechanism"]) == sw.MECH[-1]
        np.testing.assert_array_equal(q.practical_remodel_call.eq(True), call[ix])
        np.testing.assert_array_equal(q.mechanism.eq(sw.MECH[-1]), (swap & valid)[ix])
        assert call.sum() == call[ix].sum()
        # Catalog is a selected subset (q hits + panel). Never infer zeros for
        # unlisted genes or compute average magnitudes from significant hits alone.
        vec.iloc[ix] = q[fields].to_numpy()
        vec["call"] = call
        vec["swap"] = call & swap
        checked += len(q)
        # Pooled human TBI repeats the same donors as phase_bin. Avoid double counting.
        if c == HUMAN and lo == "Control":
            continue
        vec = vec.loc[valid].copy()
        vec["cohort"] = c
        vec.index = vec.index.str.upper()
        parts.append(vec)
    assert checked == len(catalog)
    return pd.concat(parts), checked


def vector_features(parts):
    v = pd.concat(parts)
    assert v.qval_vector_remodel.between(0,1).all()
    v["dtau_dom"] = v.dtau_dom.abs()
    v["dtau_off"] = v.dtau_off.abs()
    g = v.groupby(level=0)
    out = pd.DataFrame(index=g.size().index)
    out[VECTOR[0]] = g.d_js.max()
    out[VECTOR[1]] = -np.log10(g.qval_vector_remodel.min().clip(lower=np.finfo(float).tiny))
    out[VECTOR[2]] = v.cohort.where(v.call).groupby(level=0).nunique()
    out[VECTOR[3]] = g.swap.max().astype(int)
    out[VECTOR[4]] = g.dtau_dom.mean()
    out[VECTOR[5]] = g.dtau_off.mean()
    return out


def build_features(fit):
    catalog = pd.read_csv(TABLES/sw.CAT, float_precision="round_trip")
    parts, vectors, all_static, matched, edge = [], [], {}, {}, {}
    checked = {}
    for c in CS:
        a, groups, _ = sw.load_input(c)
        meta = a.uns["chronospec"]
        assert meta["version"] == "0.4.0"
        t = by_symbol(pd.DataFrame(a.varm["chronospec_tau_macro"], index=a.var_names, columns=meta["strata"]))
        vec, checked[c] = longitudinal(a,c,groups,catalog[catalog.cohort==c])
        vectors.append(vec)
        if c == CS[0]:
            sc, raw_info = single_cell(a)
            parts.append(sc)
        if c in (CS[0],CS[2]):
            parts.append(pb_features(a,c))
        for tag, (cohort, reg, phases) in REGIONS.items():
            if c != cohort:
                continue
            prefix = reg+"|" if len(groups)>1 else ""
            full = t[[s for s in t if s.startswith(prefix)]].copy()
            full.columns = full.columns.str.removeprefix(prefix)
            all_static[tag] = full[[phases[0]]+[s for s in full if s != phases[0] and s not in
                                                     ("Control","TBI", EXTRA)]]
            matched[tag] = full[phases]
            # Equal-count analysis requires identical active K and detection masks.
            raw = pd.read_csv(CACHE/f"v40_{tag}_tau.csv", index_col=0, keep_default_na=False,
                              na_values=[""], float_precision="round_trip")
            assert raw.index.equals(a.var_names)
            edge[tag] = by_symbol(raw[phases])
            for p in phases:
                assert fit["jobs"][tag]["lineages"] == sw.active(
                    a.obs.iloc[groups[reg]].loc[lambda o:o["phase_bin" if c == HUMAN else "nat_phase"]==p])
            np.testing.assert_array_equal(edge[tag].notna(), matched[tag].notna())
            assert np.nanmin(edge[tag]) >= 0 and np.nanmax(edge[tag]) <= 1+1e-12
        if c in (CS[3], CS[4]):
            all_static["cci269" if c==CS[3] else "stbi277"] = t
        if c == CS[6]:
            for tag in ("1t","3m"):
                all_static["facs"+tag] = t[[tag+"_Sham",tag+"_KA"]]
        del a
    parts.extend([scalar_features(all_static,"cs"), scalar_features(edge,"edger"),
                  scalar_features(matched,"matched_cs"),vector_features(vectors),network_features()])
    # Separate static columns are retained for traceability and trial lookups.
    for tag, t in all_static.items():
        parts.append(t.add_prefix(f"cs_{tag}__"))
    z = pd.concat(parts, axis=1, verify_integrity=True)
    z["pb_peak_abs_log2fc"] = z[["pb_abs_log2fc_18","pb_abs_log2fc_226"]].max(axis=1)
    for suffix in SCALARS:
        assert z["matched_cs_"+suffix].isna().equals(z["edger_"+suffix].isna())
    assert z.index.is_unique and not np.isinf(z.to_numpy()).any()
    ot = pd.read_csv(OT, keep_default_na=False).set_index("human_symbol")
    assert ot.index.is_unique and ot.paralog_family.ne("").all()
    cols = BASE[1:] + ["ot_leakfree_composite_score"]
    z = z.join(ot[cols], how="outer")
    z.index.name = "human_symbol"
    return z, ot.drop(columns=cols).join(z, how="left").reset_index(), raw_info, checked


BASE = ["base_log2cpm","tractability_sm","tractability_ab","ot_leakfree_genetics_max",
        "ot_leakfree_pathway_max","ot_leakfree_animal_expr_max","ot_n_disease_assocs_leakfree"]
SEISMIC = ["sc_seismic_0","sc_seismic_24h","sc_seismic_7d","delta_sc_seismic_24h",
           "delta_sc_seismic_7d","max_abs_delta_sc_seismic"]
DE = ["pb_peak_abs_log2fc","decoupler_pathway_coupling","network_hub_centrality"]
DYNAMIC = ["cs_"+k for k in SCALARS] + VECTOR
FEATURES = {
    "F0_StaticCovariates":BASE,
    "F1_F0_Plus_StaticYanai":BASE + ["static_yanai_tau0"],
    "F2_F0_Plus_TrueSC_seismic":BASE + SEISMIC,
    "F3_F0_Plus_DE_Hub_Pathway":BASE + DE,
    "F4_F0_Plus_edgeR_DynamicTau":BASE + ["edger_"+k for k in SCALARS],
    "F5_F0_Plus_ChronoSpec_v40_Pure":BASE + DYNAMIC,
    "F6_F3_Plus_ChronoSpec_v40_Full":BASE + DE + DYNAMIC,
}
SINGLES = {
    "S1_Static_Yanai_Tau0":["static_yanai_tau0"],
    "S2_TrueSC_seismic_0":["sc_seismic_0"],
    "S3_TrueSC_seismic_AbsDelta":["max_abs_delta_sc_seismic"],
    "S4_Pseudobulk_AbsLog2FC":[DE[0]], "S5_decoupleR_Pathway":[DE[1]],
    "S6_Network_Hub":[DE[2]], "S7_edgeR_Dynamic_AbsDelta":["edger_abs_remodeling_amp"],
    "S8_ChronoSpec_v40_AbsDelta":["cs_abs_remodeling_amp"],
    "S9_LeakFree_OT_Composite":["ot_leakfree_composite_score"],
}
# Extra, separate equal-dimensional sensitivity, never mixed into F5 or F6.
MATCH = {"M8_ChronoSpec_SameInputs":BASE + ["matched_cs_"+k for k in SCALARS]}
ALL_SETS = FEATURES | SINGLES | MATCH
SUBSETS = {"Pure_CNS_AcuteBrainInjury_Neuroimmune":"is_cns_clinical_target",
           "All_11_AcuteInjury_Neuroimmune":"is_clinical_target_any"}
CLASSIFIERS = ("L2_LogReg","LightGBM","LR_LGBM_Blend_50_50")
REFERENCES = ("F0","F3","F4","F5","F6")
METRICS = ("auroc","auprc","brier")
POINTS = ("directional_auroc","auprc","brier_score")
NBOOT = 1000
LR = dict(C=.25, max_iter=1000, random_state=42)
GB = dict(n_estimators=80, max_depth=3, num_leaves=7, learning_rate=.05, min_child_samples=25,
          subsample=.8, colsample_bytree=.8, reg_alpha=1., reg_lambda=5., verbose=-1, n_jobs=1)


def code(name):
    return name.split("_")[0]


def probability_column(short, classifier):
    return "oof_"+short+"_"+classifier


def predict(df, y, groups):
    assert [len(x) for x in FEATURES.values()] == [7,8,13,10,15,21,24]
    assert set(DE).isdisjoint(DYNAMIC) and all(s.startswith("cs_") for s in DYNAMIC)
    assert all(len(set(v))==len(v) for v in ALL_SETS.values())
    assert not any(k.startswith(("is_","max_stage","n_clinical","n_cns")) or k in
                   ("primary_domain","drug_modalities","paralog_family") for v in ALL_SETS.values() for k in v)
    pred = {(code(name),cl):np.full(len(y), np.nan) for name in ALL_SETS
            for cl in (CLASSIFIERS[:1] if name in SINGLES else CLASSIFIERS)}
    folds = list(GroupKFold(n_splits=5).split(df, y, groups=groups))
    fold_id = np.full(len(y), -1)
    details = []
    for fi, (tr,te) in enumerate(folds):
        overlap = set(groups[tr]) & set(groups[te])
        assert not overlap and np.all(fold_id[te] == -1) and np.unique(y[tr]).size == 2
        fold_id[te] = fi
        details.append(dict(fold=fi, test_n=len(te), positives=int(y[te].sum()),
                            test_families=len(set(groups[te])), train_test_overlap=len(overlap)))
        for name, cols in ALL_SETS.items():
            k = code(name)
            X = df[cols]
            # No all-fold imputation, missingness indicator, normalization or label-derived selection.
            med = X.iloc[tr].median()
            assert med.notna().all()
            train, test = X.iloc[tr].fillna(med), X.iloc[te].fillna(med)
            scale = StandardScaler().fit(train)
            lr = LogisticRegression(**LR).fit(scale.transform(train), y[tr])
            pl = lr.predict_proba(scale.transform(test))[:,1]
            pred[k,CLASSIFIERS[0]][te] = pl
            if name in SINGLES:
                continue
            model = lgb.LGBMClassifier(**GB, random_state=42+fi).fit(train, y[tr])
            pg = model.predict_proba(test)[:,1]
            pred[k,CLASSIFIERS[1]][te] = pg
            pred[k,CLASSIFIERS[2]][te] = .5*pl+.5*pg
    assert np.all(fold_id>=0) and all(np.isfinite(p).all() for p in pred.values())
    assert pd.Series(fold_id).groupby(groups).nunique().eq(1).all()
    return pred, fold_id, details


def cluster_weights(groups, y):
    families, member = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(2026)
    # Same resampled family multiplicities across every feature set and classifier.
    draws = rng.integers(len(families), size=(NBOOT,len(families)))
    mult = np.stack([np.bincount(j,minlength=len(families)) for j in draws])
    weight = mult[:,member].astype(np.int32)
    cases = weight @ y
    assert np.all((cases>0)&(cases<weight.sum(1)))
    return weight


def score(y, p):
    return np.array([roc_auc_score(y,p), average_precision_score(y,p), brier_score_loss(y,p)])


def bootstrap(y, p, weights):
    """Exact cluster-resample metrics. Pool tied predictions before summing threshold contributions."""
    order = np.argsort(-p, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(p[order]))+1]
    yord = y[order]
    err = (p[order]-yord)**2
    blocks = []
    for w in np.array_split(weights, 10):
        w = w[:,order]
        pos = np.add.reduceat(w*yord, starts, axis=1)
        neg = np.add.reduceat(w*(1-yord), starts, axis=1)
        tp, fp = pos.cumsum(1), neg.cumsum(1)
        n1, n0 = tp[:, -1], fp[:, -1]
        # Positive outranks negatives at lower scores. Half credit for exact ties.
        auc = (pos*(n0[:,None]-fp+.5*neg)).sum(1)/(n1*n0)
        ap = (pos*tp/np.maximum(tp+fp,1)).sum(1)/n1
        bs = (w @ err)/(n1+n0)
        blocks.append(np.column_stack([auc,ap,bs]))
    boot = np.vstack(blocks)
    for i in (0, 499, 999):
        ids = np.repeat(np.arange(len(y)),weights[i])
        np.testing.assert_allclose(boot[i],score(y[ids],p[ids]),rtol=1e-12,atol=1e-14)
    return boot


def benchmark(df, subset):
    target = SUBSETS[subset]
    df = df.reset_index(drop=True)
    y = df[target].to_numpy(dtype=int)
    g = df.paralog_family.to_numpy(dtype=str)
    pred, ids, details = predict(df,y,g)
    weights = cluster_weights(g,y)
    points = {key:score(y,p) for key,p in pred.items()}
    boot = {key:bootstrap(y,p,weights) for key,p in pred.items()}
    rows, extra = [], []
    for name, cols in ALL_SETS.items():
        for cl in (CLASSIFIERS[:1] if name in SINGLES else CLASSIFIERS):
            key = (code(name),cl)
            point, b = points[key], boot[key]
            row = dict(benchmark_subset=subset, classifier=cl, feature_set=name,
                       n_targets=len(df), n_positive_clinical=int(y.sum()), n_paralog_families=len(set(g)),
                       n_features=len(cols), feature_columns="|".join(cols), n_bootstrap=len(b))
            lo,hi = np.quantile(b,[.025,.975],axis=0)
            for i,metric in enumerate(METRICS):
                row[POINTS[i]] = point[i]
                row[metric+"_95ci_low"], row[metric+"_95ci_high"] = lo[i],hi[i]
            for ref in REFERENCES:
                diff = b - boot[ref,cl]
                difflo,diffhi = np.quantile(diff,[.025,.975],axis=0)
                tails = np.minimum((diff<=0).sum(0),(diff>=0).sum(0))
                pval = np.minimum(1., 2*(tails+1)/(len(b)+1))
                for i,m in enumerate(METRICS):
                    suffix = m+"_vs_"+ref
                    row["delta_"+suffix] = point[i]-points[ref,cl][i]
                    row["delta_"+suffix+"_95ci_low"] = difflo[i]
                    row["delta_"+suffix+"_95ci_high"] = diffhi[i]
                    row["paired_bootstrap_p_"+suffix] = pval[i]
                    row["paired_tail_count_"+suffix] = int(tails[i])
            (extra if name in MATCH else rows).append(row)
    df.insert(0,"benchmark_subset",subset)
    df.insert(1,"test_fold",ids)
    df.insert(2,"outcome",y)
    for (k,cl),p in pred.items():
        df[probability_column(k,cl)] = p
    df = df.sort_values(probability_column("F6",CLASSIFIERS[2]), ascending=False,kind="stable")
    df.insert(1,"rank_F6_blend",np.arange(1,len(df)+1))
    missing = df[sorted(set(sum(ALL_SETS.values(),[])))].isna().sum().to_dict()
    return rows, df, dict(folds=details, missing_features=missing, matched_sensitivity=extra)


MUR0 = ["cs_ctx18__0h_Sham","cs_hip18__0h_Sham","cs_hip247__0h_Sham21d","cs_swi226__0h_Intact"]
MUR1 = ["cs_ctx18__24h_TBI","cs_ctx18__7d_TBI","cs_hip18__7d_TBI","cs_hip247__7d_TBI",
        "cs_hip247__21d_TBI","cs_swi226__5d_SWI"]
FAIL = "Scientific_Translational_Failure"
EVAL = "Evaluable_Completed_or_Terminated_ABI_Pharmacotherapy"
DISP = "v40_PRISMA_Disposition"
MUR = "v40_Murine_MinTau_0_21d_NBEB"
HUM = "v40_Human_Subacute_84_192h_Tau_NBEB"
CROSS = "v40_MinTau_WithHuman"
REGISTRY = ROOT/"data/CTGOV_OFFICIAL_VERBATIM_CACHE.json"


def clinical_tests(d, col):
    x = d[col]
    assert x.notna().all() and set(d[FAIL]) == {0,1}
    med = x.median()
    low, high = x < med, x >= med
    table = [[int(d.loc[m,FAIL].sum()), int((1-d.loc[m,FAIL]).sum())] for m in (low,high)]
    odds,p = stats.fisher_exact(table, alternative="two-sided")
    f, nf = x[d[FAIL]==1], x[d[FAIL]==0]
    u, pu = stats.mannwhitneyu(f,nf,alternative="two-sided",method="asymptotic",use_continuity=True)
    # Enumerate all assignments at the observed number of failures. Keeping the
    # tied midranks fixed gives a conditional exact sensitivity for small n.
    ranks = stats.rankdata(x, method="average")
    offset = len(f)*(len(f)+1)/2
    allocations = np.array(list(itertools.combinations(range(len(x)),len(f))))
    perm_u = ranks[allocations].sum(1)-offset
    center = len(f)*len(nf)/2
    extreme = int(np.count_nonzero(abs(perm_u-center)>=abs(u-center)))
    assert u == ranks[d[FAIL].to_numpy()==1].sum()-offset
    return dict(median_cutoff=med, n=len(x), low_high_by_failure_nonfailure=table,
                low_tau_failures_over_n=f"{table[0][0]}/{low.sum()}",
                high_tau_failures_over_n=f"{table[1][0]}/{high.sum()}",
                fisher_odds_ratio=odds if np.isfinite(odds) else str(odds),
                fisher_twosided_p=p, failure_median=f.median(), nonfailure_median=nf.median(),
                mwu_failure_first_U=u, mwu_twosided_p=pu,
                mwu_exact_permutations=len(perm_u), mwu_exact_extreme=extreme,
                mwu_exact_twosided_abs_centered_p=extreme/len(perm_u))


def clinical(z):
    # Frozen v32 exclusion dictionary, precedence and phase panel.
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

    d = pd.read_csv(TRIALS, keep_default_na=False)
    ref = json.loads(REGISTRY.read_text(encoding="utf-8-sig"))
    assert len(d)==230 and d.NCT_ID.is_unique and set(EXPLICIT_EXCLUSIONS) <= set(d.NCT_ID)
    assert all(ref[r.NCT_ID]["Title"]==r.Title and ref[r.NCT_ID]["Overall_Status"]==r.Overall_Status
               for r in d.itertuples())
    # Do not carry historical score/tau fields into a fresh audit.
    d = d.drop(columns=d.loc[:,"Dynamic_Tau_Tier":"Virtual_Biotech_Trial_Score_VBTCS"].columns)
    records = []
    for rec in d.to_dict(orient="records"):
        nct, title = rec["NCT_ID"].strip(), rec["Title"]
        status = rec["Overall_Status"].upper()
        if rec["Population_Etiology_Stratum"] != "Acquired_Brain_Injury_TBI":
            disp = "Excluded: Non-ABI Congenital/DEE/Oncology Stratum"
        elif nct in EXPLICIT_EXCLUSIONS:
            disp = EXPLICIT_EXCLUSIONS[nct]
        elif rec["Target_Resolution_Type"] != "Direct_Molecular_Target_Gene":
            disp = "Descriptive_NonMolecular_Device_Rehab_Behavioral (No Molecular Target Tau Assigned)"
        elif status in RIGHT_CENSORED_STATUSES or status == "WITHDRAWN":
            disp = "Prospective_RightCensored_or_Withdrawn_ABI_Drug (Zero-Shot Prediction Only; Outcome Censored)"
        else:
            assert status in ("COMPLETED","TERMINATED")
            disp = EVAL
        targets = [g.strip().upper() for g in rec["Primary_Target_or_Module"].split("/") if g.strip()]
        if "Progesterone" in title and "PGR" not in targets:
            targets = ["PGR","PGRMC1","PGRMC2"]
        hit = [g for g in targets if g in z.index]
        base = mur = hum = both = np.nan
        if hit and not disp.startswith("Descriptive_NonMolecular"):
            panel = z.loc[hit]
            base = panel[MUR0].mean().mean()
            mur = panel[MUR1].min(axis=1).mean()
            hum = panel.cs_human_tau_subacute.mean()
            both = min(mur,hum) if np.isfinite(hum) else mur
        seizure = any(k in title.lower() for k in ("seizure","epilep","status epilepticus"))
        # Match the original four-decimal thresholding and tie convention exactly.
        rec.update({DISP:disp, "v40_Endpoint_Domain":"Seizure_Prophylaxis" if seizure else
                    "Acute_Neuroprotection_GOSE_or_Cognitive",
                    "v40_Resolved_Ortholog_Targets":"|".join(hit) or "None",
                    "v40_Unresolved_Targets":"|".join(g for g in targets if g not in hit),
                    "v40_Murine_Tau0_NBEB":round(float(base),4), MUR:round(float(mur),4),
                    "v40_Murine_Only_DeltaTau":round(float(mur-base),4),
                    HUM:round(float(hum),4), CROSS:round(float(both),4),
                    "v40_CrossSpecies_DeltaTau_WithHuman":round(float(both-base),4),
                    "v40_Included_In_Tests":bool(disp==EVAL and np.isfinite(mur))})
        records.append(rec)
    ledger = pd.DataFrame(records)
    ev = ledger[ledger.v40_Included_In_Tests].copy()
    for k in (MUR,CROSS):
        ev[k+"_group"] = np.where(ev[k] < ev[k].median(),"Low","High")
    prosp = ledger[ledger[DISP].str.startswith("Prospective_RightCensored")]
    summary = dict(prisma_counts=ledger[DISP].value_counts().to_dict(), n_registry_matched=len(d),
                   n_excluded=int(ledger[DISP].str.startswith("Excluded").sum()),
                   n_nonmolecular=int(ledger[DISP].str.startswith("Descriptive").sum()),
                   n_evaluable_completed_abi_drug_trials=len(ev), n_evaluable_failures=int(ev[FAIL].sum()),
                   n_evaluable_without_murine_tau=int((ledger[DISP]==EVAL).sum()-len(ev)),
                   n_prospective_right_censored_abi_drug_trials=len(prosp),
                   n_prospective_with_murine_tau=int(prosp[MUR].notna().sum()),
                   n_human_subacute_available=int(ev[HUM].notna().sum()),
                   n_murine_fallback=int(ev[HUM].isna().sum()),
                   n_human_lower_minimum=int((ev[CROSS]<ev[MUR]).sum()),
                   murine_0_21d_only_stratification=clinical_tests(ev,MUR),
                   cross_species_with_human_84_192h_stratification=clinical_tests(ev,CROSS),
                   murine_baselines=MUR0, murine_injuries=MUR1,
                   interpretation="Archived adjudication. Nonfailure means no flagged scientific failure, not proof of benefit. Trial-level tests do not correct for repeated targets. Human missing: retain mouse minimum. Median split on four-decimal scores, ties high. Mann-Whitney U on continuous minima, failures first, tie and continuity corrected. Exact sensitivity enumerates all failure allocations, counting absolute departures from the null center at least as large as observed.")
    return ledger,ev,summary


def report(table, clinical_summary, cv):
    labels = [code(k) for k in FEATURES]
    for sub in SUBSETS:
        print("\n",sub," AUROC / AP / Brier", flush=True)
        for cl in CLASSIFIERS:
            df = table[(table.benchmark_subset==sub)&(table.classifier==cl)].iloc[:7]
            assert df.feature_set.map(code).tolist()==labels
            print(cl," ".join(f"{k} "+"/".join(f"{x:.5f}" for x in vals)
                              for k,vals in zip(labels,df[list(POINTS)].to_numpy())))
        print("Same four cohorts, 15 vs 15 columns, delta AUROC and paired P vs F4",
              [(r["classifier"],r["delta_auroc_vs_F4"],r["paired_bootstrap_p_auroc_vs_F4"])
               for r in cv[sub]["matched_sensitivity"]])
    print(json.dumps(clinical_summary, indent=2, ensure_ascii=False), flush=True)


def verify():
    summary = json.loads(SUMMARY.read_text(encoding="utf8"))
    assert summary["script_sha256"] == sha(Path(__file__))
    for section in ("input_sha256","output_sha256"):
        for p, h in summary[section].items():
            assert sha(ROOT/p) == h, p
    r = summary["edgeR"]
    assert r["returncode"]==0 and r["command"][:2]==[R.as_posix(),"--vanilla"]
    assert r["command"][-1]=="full" and r["helper_sha256"]==sha(RSCRIPT)
    assert all(sha(CACHE/p)==digest for p,digest in r["cache_sha256"].items())
    assert len(r["jobs"])==6 and sum(r["jobs"]["human"]["donors"].values())==15
    raw = summary["seismic"]
    assert raw["raw_shape"]==[75696,34744] and raw["unique_barcodes"]==75696
    assert raw["natural_cells"]==sum(sum(a.values()) for a in raw["cells_per_lineage"].values())
    assert raw["natural_cells"]==raw["conditions"]["Sham"]+raw["conditions"]["TBI"]
    t = pd.read_csv(TABLE3,float_precision="round_trip")
    assert len(t)==60 and not t.isna().any().any() and np.isfinite(t.select_dtypes("number")).all().all()
    assert t.to_dict("records") == summary["table3"]
    assert t.n_bootstrap.eq(NBOOT).all()
    rank = pd.read_csv(RANK, float_precision="round_trip",keep_default_na=False,na_values=[""])
    ot = pd.read_csv(OT,keep_default_na=False)
    z = pd.read_csv(GENES, index_col=0, keep_default_na=False,na_values=[""],float_precision="round_trip")
    assert z.index.is_unique and not np.isinf(z.to_numpy()).any()
    cols = sorted(set(sum(ALL_SETS.values(),[])))
    for sub, target in SUBSETS.items():
        d = rank[rank.benchmark_subset==sub].set_index("human_symbol")
        src = (ot[ot.primary_domain=="CNS"] if target=="is_cns_clinical_target" else ot).set_index("human_symbol")
        assert d.index.is_unique and set(d.index)==set(src.index)
        np.testing.assert_array_equal(d.outcome, src.loc[d.index,target])
        np.testing.assert_array_equal(d.paralog_family,src.loc[d.index,"paralog_family"])
        np.testing.assert_allclose(d[cols],z.loc[d.index,cols],equal_nan=True)
        assert d.groupby("paralog_family").test_fold.nunique().eq(1).all()
        assert set(d.test_fold)==set(range(5))
        for tr,te in GroupKFold(5).split(src,groups=src.paralog_family):
            assert d.loc[src.index[te],"test_fold"].nunique()==1
            assert not set(src.paralog_family.iloc[tr]) & set(src.paralog_family.iloc[te])
        rows = t[t.benchmark_subset==sub].to_dict("records")+summary["cv"][sub]["matched_sensitivity"]
        assert len(rows)==33 and all(r["n_targets"]==len(d) for r in rows)
        lookup = {(code(r["feature_set"]),r["classifier"]):r for r in rows}
        assert len(lookup)==33
        for (k,cl),row in lookup.items():
            p = d[probability_column(k,cl)].to_numpy()
            assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
            if cl == CLASSIFIERS[2]:
                np.testing.assert_array_equal(p,.5*(d[probability_column(k,CLASSIFIERS[0])]+
                                                      d[probability_column(k,CLASSIFIERS[1])]))
            f = row["feature_set"]
            assert row["feature_columns"].split("|")==ALL_SETS[f] and row["n_features"]==len(ALL_SETS[f])
            np.testing.assert_allclose(score(d.outcome.to_numpy(),p),[row[x] for x in POINTS],atol=1e-14)
            for m,point in zip(METRICS,POINTS):
                assert 0 <= row[m+"_95ci_low"] <= row[m+"_95ci_high"] <= 1
                for ref in REFERENCES:
                    label = m+"_vs_"+ref
                    assert abs(row["delta_"+label]-(row[point]-lookup[ref,cl][point]))<1e-14
                    assert 0 < row["paired_bootstrap_p_"+label] <= 1
                    if k in REFERENCES:
                        assert row["paired_bootstrap_p_"+label] == lookup[ref,cl]["paired_bootstrap_p_"+m+"_vs_"+k]
        assert d[probability_column("F6",CLASSIFIERS[2])].is_monotonic_decreasing
        print("PASS",sub,len(d),"targets",d.outcome.sum(),"positive",d.paralog_family.nunique(),
              "families, overlap=0. All 33 OOF metric triples rechecked.")
    full, ev, audit = clinical(z)
    for path,expect in ((PRISMA,full),(AUDIT,ev)):
        got = pd.read_csv(path, keep_default_na=False)
        assert got.NCT_ID.tolist()==expect.NCT_ID.tolist()
        assert got[DISP].tolist()==expect[DISP].tolist()
        for col in (MUR,HUM,CROSS):
            np.testing.assert_allclose(pd.to_numeric(got[col]),expect[col],equal_nan=True)
    assert audit == summary["cleaned_abi_trial_audit"]
    print("PASS real cells",raw["unique_barcodes"],"natural",raw["natural_cells"],"R",r["output"][0],
          "finite table rows",len(t),"registry",len(full),"evaluable",len(ev),flush=True)


@retry_limit(2)
def main():
    start = time.monotonic()
    inputs = preflight()
    fit = prepare_r()
    z, joined, raw, checked = build_features(fit)
    ledger, ev, audit = clinical(z)
    cv, results, rankings = {}, [], []
    for sub, target in SUBSETS.items():
        d = joined[joined.primary_domain=="CNS"] if target=="is_cns_clinical_target" else joined
        print("GroupKFold",sub,len(d),flush=True)
        rows, ranked, cv[sub] = benchmark(d,sub)
        results.extend(rows)
        rankings.append(ranked)
    table = pd.DataFrame(results)
    assert len(table)==60 and np.isfinite(table.select_dtypes("number")).all().all()
    assert all(sha(ROOT/p)==h for p,h in inputs.items())
    for path,frame in [(GENES,z),(PRISMA,ledger),(AUDIT,ev),(RANK,pd.concat(rankings)),(TABLE3,table)]:
        frame.to_csv(path,index=path==GENES,encoding="utf8")
    meta = dict(version="v4.0-P2-2",chronospec=sw.cs.__version__,input_sha256=inputs,
                script_sha256=sha(Path(__file__)),output_sha256={p.relative_to(ROOT).as_posix():sha(p)
                for p in (GENES,PRISMA,AUDIT,RANK,TABLE3)},n_feature_rows=len(z),seismic=raw,
                edgeR=fit,catalog_rows_reconciled=checked,feature_sets=ALL_SETS,cv=cv,table3=results,
                logistic=LR,lightgbm=dict(GB,random_state="42 + zero-based fold"),
                cleaned_abi_trial_audit=audit,elapsed_seconds=time.monotonic()-start,
                methods=[
                "All Open Targets cache rows. CNS uses primary_domain=CNS. This retrospective candidate universe includes clinical drug targets. The family key is the cached symbol-prefix proxy. Cross-species joins use uppercase symbols with duplicate scores averaged.",
                "No outcome, domain, clinical-stage or modality fields in X. Median imputation and logistic scaling on training folds only. Single-feature logistic uses the same L2 settings. Blend is unweighted. Test fold numbers are zero based.",
                "User-defined seismic: pooled regions, log1p(10000*UMI/cell library), lineage mean share times cell detection fraction, maximum over lineages. No detection gives NA. PB reference uses the archived donor detection definition.",
                "F3 uses the archived GSE180862 7d and GSE226207 5d peak absolute pooled log2FC with CPM+1. GSE63808 coupling is an absolute module correlation proxy, not a decoupleR package call. Hub threshold 0.45 among 500 variable genes. Both exclude self.",
                "P2-1 macro-lineage eligibility (20 total cells), static tau mask (15 UMI per stratum). edgeR per region, original library offsets, Cox-Reid common dispersion, donor and phase-specific nonreference lineage coefficients, prior.count=2. Hyperacute human donors form a separate nuisance group.",
                "Scalar summaries use stratum tau and within-region differences from matched baseline. F5/F6 cover seven cohorts. M8 versus F4 matches all eight summaries, four cohorts, phase masks and feature count. M8 is separate from the requested 60 rows.",
                "Vector features use all native P2-1 contrasts in the seven cohorts except overlapping pooled human TBI. Reconciled catalog values override selected entries. cs_min_neglog10_qvec = -log10(min vector q). A swap requires a practical call. Counts use distinct cohorts.",
                "AUROC is directional. AUPRC is average precision. Percentile 95% CIs for fixed pooled OOF predictions, 1000 family resamples with replacement shared across methods, seed 2026. Two-sided paired P=min(1,2*(1+min(N<=0,N>=0))/1001), unadjusted. Deltas are row minus reference, lower Brier is better. Resampling does not refit CV.",
                "P2-1 regional purity passed, but GSE269748 and GSE330624 have low-marker strata. Human controls and injuries differ by sampled lobe. No inference of clinical efficacy."
                ])
    SUMMARY.write_text(json.dumps(meta, indent=2, ensure_ascii=False,allow_nan=False),encoding="utf8")
    verify()
    report(table,audit,cv)


if __name__=="__main__":
    if "--verify" in sys.argv:
        verify()
    else:
        main()

