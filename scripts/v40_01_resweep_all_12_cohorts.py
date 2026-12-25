from gate import canary_gate
# Route A P2-1. All fits use installed ChronoSpec, never the prototype or old results.
import os
import sys
import time
START = time.perf_counter()
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import json
import hashlib
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import stats
import chronospec as cs

assert cs.__version__ == "0.4.0"
if not __debug__:
    raise RuntimeError("Assertions must be enabled")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "stage0_tensors"
TABLES = ROOT / "tables"
ATLAS = "v40_Cohort_Atlas_12Cohorts_Summary.csv"
CAT = "v40_Gene_Longitudinal_Remodeling_Catalog.csv"
AUDIT = "v40_RealData_Subcluster_Invariance_Audit.csv"
MASTER = "v40_12cohorts_master_summary.json"
PARAM = dict(min_macro_cells=20, min_total_umi=15, min_abs_delta_tau=0.05, seed=42)
SC = ("GSE180862", "GSE247339", "GSE226207", "GSE269748", "GSE277487", "GSE209552")
FACS = ("GSE167459", "GSE330624")
PERIPH = ("GSE141259", "GSE139107")
BULK = ("GSE319769", "GSE63808")
SPLIT = (SC[0], SC[1], SC[-1], *PERIPH)
FILES = {c: DATA / (c + "_" + suffix + ".h5ad") for c, suffix in {
    **dict.fromkeys(SC[:-1], "natural_history_chronospec"),
    SC[-1]: "Human_15Donors_chronospec", FACS[0]: "sorted_MG_ASC",
    FACS[1]: "FACS_Neuron_Glia", PERIPH[0]: "Lung_peripheral_benchmark",
    PERIPH[1]: "Kidney_peripheral_benchmark", BULK[0]: "Hippocampus_Timecourse_Bulk",
    BULK[1]: "Human_129Hippocampus_FullTranscriptome"}.items()}
# Only exact observed labels are accepted. Cortex and hippocampus are never pooled.
PLAN = {
    SC[0]: [("nat_phase", "0h_Sham", "24h_TBI 7d_TBI")],
    SC[1]: [("nat_phase", "0h_Sham21d", "24h_TBI 7d_TBI 21d_TBI")],
    SC[2]: [("nat_phase", "0h_Intact", "3d_SWI 5d_SWI")],
    SC[3]: [("nat_phase", "0h_Naive", "24h_CCI_Ipsi 24h_CCI_Contra 24h_CCI_HS 24h_rCHI 7d_CCI 6mo_CCI")],
    SC[4]: [("nat_phase", "0h_Ctrl", "6h_STBI 2d_STBI 4d_STBI")],
    SC[5]: [("condition", "Control", "TBI"),
            ("phase_bin", "0h_Control", "Hyperacute_4_9h Acute_24_57h Subacute_84_192h")],
    FACS[0]: [("condition", "Sham", "FPI")],
    FACS[1]: [("stratum", "1t_Sham", "1t_KA"), ("stratum", "3m_Sham", "3m_KA")],
    PERIPH[0]: [("time", "PBS", "d3 d7 d10 d14 d21 d28")],
    PERIPH[1]: [("time", "0h_Control", "4h_IRI 12h_IRI 2d_IRI 14d_IRI 6w_IRI")]}
MARK = {"ASC": ["AQP4", "GFAP"], "Resident_MG": ["P2RY12", "HEXB"],
        "ODC": ["PLP1", "MBP"], "NEU": ["SNAP25", "SYT1"]}
PANEL = set("""FOLH1 C3 TREM2 GFAP AQP4 SPP1 TNF IL1B IL1R1 NLRP3 P2RY12 CCL2 CCR2 CXCL10 APOE
LCN2 S100A8 S100A9 S100A10 S1PR3 TNFRSF12A GBP2 MIF TGFBR1 TGFB1 CD163 HMOX1 RUNX1 PLAUR
SERPINA3 SERPINA3N STAT1 IRF7 TYROBP C1QA C1QB CD68 LGALS3 VIM SNAP25 SYT1 GRIN2B DLG4 CLDN5
VEGFA MMP9 TIMP1 ICAM1 VCAM1 PTGS2 NOS2 CYBB HMGB1 TLR4 CSF1R CX3CR1 P2RX7 PDE4B PPARG EPOR""".split())
assert len(PANEL) == 60
MECH = ["Ectopic_Spillover_Gain", "Dominant_Lineage_Loss", "Subacute_NeoSpecialization", "Dominant_Lineage_Swap"]
MCOLS = ["n_" + m.lower() for m in MECH]
HEAD = """cohort organ species modality region contrast_t0 contrast_t1 n_donors_t0 n_donors_t1
n_cells_total n_genes_total K_lineages lineages_used purity_min_ratio n_observable_genes median_tau_t0
median_tau_t1 median_delta_tau n_q_scalar_005 n_q_vector_005 n_practical_calls""".split() + MCOLS + ["top_swaps_example", "runtime_sec"]
GENE = """cohort organ species region contrast_t0 contrast_t1 gene gene_upper tau_t0 tau_t1 delta_tau tau_t0_ci_lo
tau_t0_ci_hi tau_t1_ci_lo tau_t1_ci_hi dtau_ci_lo dtau_ci_hi dtau_dom dtau_off d_js dom_t0 dom_t1
pval_scalar_vst qval_scalar_vst pval_vector_remodel qval_vector_remodel practical_remodel_call mechanism""".split()
KEY = ["cohort", "region", "contrast_t0", "contrast_t1"]
STATIC = ["chronospec_" + k for k in ("tau_macro", "tau_ci_low", "tau_ci_high", "pval_homog", "qval_homog")]


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def base(c, region, a, b):
    modality = {FACS[0]: "FACS RNA-seq", FACS[1]: "FACS RNA-seq", BULK[0]: "Bulk RNA-seq",
                BULK[1]: "Bulk microarray", SC[4]: "snRNA-seq", SC[5]: "snRNA-seq",
                PERIPH[1]: "snRNA-seq"}.get(c, "scRNA-seq")
    return dict(cohort=c, organ=dict(zip(PERIPH, ("Lung", "Kidney"))).get(c, "Brain"),
                species="Human" if c in (SC[5], BULK[1]) else "Mouse", modality=modality,
                region=region, contrast_t0=a, contrast_t1=b)


def inventory():
    result = {}
    for p in sorted(DATA.glob("*.h5ad")):
        if p not in FILES.values() and not p.name.endswith("_pseudobulk.h5ad"):
            continue
        with h5py.File(p) as f:
            obs, var = (ad.io.read_elem(f[k]) for k in ("obs", "var"))
            ds = f["layers/counts"] if "counts" in f["layers"] else f["X"]
            assert ds.shape == (len(obs), len(var)) and var.index.is_unique and obs.index.is_unique
            assert np.isfinite(ds[0]).all() and ds[0].sum() > 0
            fields = [k for k in ("region", "lobe", "time", "condition", "nat_phase", "phase_bin",
                      "stratum", "injury_model", "hemisphere", "surgical_batch", "cohort") if k in obs]
            if p.name == "GSE247339_pseudobulk.h5ad":
                check = obs[obs.gsm.isin(["GSM7887403","GSM7887409","GSM7887417"])]
                assert check.gsm.nunique() == 3 and set(check.time) == {"21d"}
                assert set(check.loc[check.gsm=="GSM7887409","condition"]) == {"T4"}
            out = {"input": p in FILES.values(), "obs_columns": list(obs), "shape": list(ds.shape),
                   "strata": obs[fields].astype(str).drop_duplicates().to_dict("records")}
            if "lineage" in obs:
                out["lineages"] = sorted(obs.lineage.unique().tolist())
            if out["input"]:
                out["input_sha256"] = sha(p)
            result[p.name] = out
    assert set(p.name for p in FILES.values()) <= result.keys()
    return result


def active(o):
    sums = o.groupby("lineage", observed=True).sum(numeric_only=True)
    ok = sums.library_size > 0
    if "n_cells" in o:
        ok &= sums.n_cells >= PARAM["min_macro_cells"]
    return sorted(sums.index[ok].tolist())


def regions(c, o):
    if "region" in o:
        return {str(r): np.flatnonzero(o.region == r) for r in sorted(o.region.unique())}
    return {{SC[5]: "Cortex", FACS[0]: "Brain_unspecified", FACS[1]: "Hippocampus"}[c]: np.arange(len(o))}


def markers(pb, c, groups):
    """G2 as in the package: mean CPM of a marker set, glia vs NEU, NEU vs ASC.
    Use exactly the requested pairs. Also disclose single-gene and phase diagnostics.
    """
    if c not in SC + FACS:
        return {}
    sets = MARK
    if c == FACS[0]:
        sets = {k: MARK[k] for k in ("ASC", "Resident_MG")}
    if c == FACS[1]:
        sets = {"NEU": MARK["NEU"], "Glia_NonNeuronal": ["AQP4", "HEXB", "PLP1"]}
    genes = sum(sets.values(), [])
    names = pb.var_names.str.upper()
    assert all((names == g).sum() == 1 for g in genes)
    y = np.asarray(pb.layers["counts"])[:, [np.flatnonzero(names == g)[0] for g in genes]]
    o = pb.obs
    assert (o.library_size > 0).all()
    frame = pd.DataFrame(y, columns=genes, index=o.index).assign(lib=o.library_size)
    result = {}
    for reg, ix in groups.items():
        q = o.iloc[ix]
        # Only active lineage-stratum rows enter regional marker diagnostics.
        primary = PLAN[c][-1][0]
        eligible = np.concatenate([g.index[g.lineage.isin(active(g))].to_numpy()
                                   for _, g in q.groupby(primary, observed=True)])
        slices = {"region": q.loc[eligible]}
        for col in dict.fromkeys([x[0] for x in PLAN[c]] + (["lobe"] if "lobe" in q else [])):
            for label, g in q.groupby(col, observed=True):
                slices[f"{col}={label}"] = g[g.lineage.isin(active(g))]
        audits = {}
        for label, g in slices.items():
            # Collapse repeat libraries before equal weighting of donors per lineage.
            d = frame.loc[g.index].groupby([g.donor, g.lineage], observed=True).sum()
            avg = d[genes].div(d.lib, axis=0).mul(1e6).groupby(level=1, observed=True).mean()
            ratios = {}
            for target, pair in sets.items():
                ref = ("ASC" if target == "NEU" else "NEU") if c in SC else next(x for x in sets if x != target)
                x, z = avg.loc[target, pair], avg.loc[ref, pair]
                assert x.sum() > 0 and z.sum() > 0
                ratios[target] = dict(reference=ref, ratio=float(x.mean()/z.mean()),
                    target_cpm=x.to_dict(), reference_cpm=z.to_dict(),
                    marker_ratios={k: float(x[k]/z[k]) if z[k] else "positive/zero" for k in pair},
                    peak_lineage=avg[pair].idxmax().to_dict(),
                    ratio_vs_other_active_mean=float(x.mean()/avg.drop(target)[pair].to_numpy().mean()))
            value = min(v["ratio"] for v in ratios.values())
            audits[label] = dict(active=sorted(avg.index.tolist()), markers=ratios, minimum=value,
                                 below_3x=[k for k,v in ratios.items() if v["ratio"] < 3])
            if label == "region" or label.startswith("lobe="):
                assert value >= 3, (c, reg, label, ratios)
                print("G2", c, reg, label, {k:v["ratio"] for k,v in ratios.items()}, flush=True)
            elif value < 3:
                print("STRATUM WARNING", c, reg, label, value, flush=True)
        result[reg] = audits
    return result


def load_input(c):
    pb = ad.read_h5ad(FILES[c])
    if c in BULK:
        return pb, {}, {}
    if c in FACS:
        # Preserve the original obs in pb. Upstream fixed n_cells values are not measurements.
        view = ad.AnnData(X=pb.layers["counts"], obs=pb.obs.drop(columns="n_cells"), var=pb.var)
        view.layers["counts"] = view.X
    else:
        view = pb
    groups = regions(c, view.obs)
    audit = markers(view, c, groups)
    x, o = pb.layers["counts"], pb.obs
    assert np.issubdtype(x.dtype, np.integer) and x.min() >= 0 and (o.library_size > 0).all()
    np.testing.assert_array_equal(x.sum(axis=1), o.library_size)
    assert o[["donor","lineage"]].notna().all().all()
    assert (o.n_cells > 0).all()
    if c in SC:
        assert set(o.lineage) <= set(cs.constitution.CNS_LEVEL1_LINEAGES)
    if c in SC[:2]:
        assert set(groups) == {"Cortex", "Hippocampus"}
    if c == SC[0]:
        assert pb.n_vars == 34744 and set(o.condition) == {"Sham","TBI"}
    if c == SC[1]:
        sham = o[o.gsm.isin(["GSM7887403","GSM7887407","GSM7887417"])]
        assert sham.gsm.nunique() == 3 and set(sham.time) == {"21d"} and set(o.condition) == {"Sham","TBI"}
    if c == SC[2]:
        assert set(o.condition) == {"Intact","SWI_CTRL"}
    if c == SC[4]:
        assert set(active(o)) == set(MARK) | {"OPC", "VASC"}
    if c == SC[5]:
        assert o.donor.nunique() == 15 and o.library_id.nunique() == 17
    for col in {a[0] for a in PLAN[c]}:
        wanted = {v for k,a,b in PLAN[c] if col == k for v in [a,*b.split()]}
        for ix in groups.values():
            assert set(o.iloc[ix][col]) == wanted, (c, col)
    return pb, groups, audit


def fit_static(a):
    # One stratum per call avoids automatic cross-region or unmatched-time comparisons.
    cs.tl.specificity(a, stratum_cols=[], min_lineages_present=2, inplace=True, **PARAM)
    assert list(a.uns["chronospec"]["strata"]) == ["all"]
    return a.varm[STATIC[0]][:, 0]


def flat(x, labels):
    _, ids = np.unique(labels, return_inverse=True)
    pooled = np.zeros((ids.max()+1, x.shape[1]), dtype=np.int64)
    np.add.at(pooled, ids, x)
    pooled = pooled[pooled.sum(1) > 0]
    return cs.tl.yanai_tau_functional((pooled / pooled.sum(1, keepdims=True)).T), len(pooled)


def split_test(a, coarse, c, reg, col, label, donor):
    """Deterministic additive partition of real pseudobulks, not reconstructed cells.
    Integer remainder goes to the main child; rare branches are tiled at <=24 cells.
    """
    frame = a.obs[[donor, "lineage", "n_cells", "library_size"]].copy()
    grp = frame.groupby([donor, "lineage"], observed=True, sort=True)
    parents = grp[["n_cells", "library_size"]].sum().reset_index()
    raw = np.zeros((len(parents), a.n_vars), dtype=np.int64)
    np.add.at(raw, grp.ngroup().to_numpy(), a.X)
    n = parents.n_cells.to_numpy(dtype=np.int64)
    lin = parents.lineage.astype(str).to_numpy()
    used = np.isin(lin, active(parents))
    ref, k0 = flat(raw[used], lin[used])
    mask = np.isfinite(coarse)
    assert mask.any() and np.isfinite(ref[mask]).all()
    for pct in (35, 20):
        m = (n*pct+50)//100
        # Singleton profiles cannot supply two positive-cell children.
        m = np.where(n > 1, np.maximum(1, m), 0)
        tiles = (m+23)//24 if pct == 20 else (m>0).astype(int)
        ids = np.repeat(np.arange(len(raw)), tiles+1)
        order = np.arange(len(ids)) - np.repeat(np.cumsum(tiles+1)-(tiles+1), tiles+1)
        cells = np.empty(len(ids), dtype=np.int64)
        x = np.empty((len(ids), a.n_vars), dtype=np.int64)
        start = 0
        for i, count in enumerate(tiles):
            ends = [n[i]-m[i]]
            if count:
                ends.extend(n[i]-m[i] + m[i]*j//count for j in range(1,count+1))
            # Proportional integer apportionment with carry across genes and children.
            cum = raw[i].cumsum()
            prev = 0
            last = 0
            for end in ends:
                upto = cum if end == n[i] else (cum//n[i])*end + np.minimum(cum % n[i], end)
                x[start] = np.diff(upto - prev, prepend=0)
                cells[start] = end - last
                prev, last = upto, end
                start += 1
        lib = x.sum(1)
        valid = cells >= 25
        assert (cells > 0).all() and ((~valid) & (order > 0) & (lib > 0)).any()
        if pct == 20:
            assert not valid[order > 0].any()
        offsets = np.flatnonzero(order == 0)
        np.testing.assert_array_equal(np.add.reduceat(x, offsets, axis=0), raw)
        np.testing.assert_array_equal(np.add.reduceat(cells, offsets), n)
        np.testing.assert_array_equal(np.add.reduceat(lib, offsets), parents.library_size)
        child = np.array([f"{lin[i]}_{j}" for i,j in zip(ids,order)])
        obs = pd.DataFrame(dict(donor=parents[donor].to_numpy()[ids], lineage=lin[ids],
                           subcluster=child, n_cells=cells, library_size=lib, valid_group=valid),
                           index=np.arange(len(ids)).astype(str))
        # Use the public macro path. The optional subcluster_col only requests separate micro fits.
        split = ad.AnnData(X=x, obs=obs, var=a.var)
        tau = fit_static(split)
        np.testing.assert_array_equal(np.isfinite(tau), mask)
        drift = np.abs(coarse[mask]-tau[mask])
        assert drift.max() <= 1e-12
        take = used[ids]
        post, k1 = flat(x[take], child[take])
        gap = np.abs(post[mask]-ref[mask])
        assert np.isfinite(gap).all()
        yield dict(cohort=c, region=reg, stratum_col=col, stratum=label,
                   split="65/35" if pct == 35 else "80/20 rare <25", n_donor_lineage=len(raw),
                   n_children=len(ids), n_invalid_children=int((~valid).sum()),
                   n_invalid_with_counts=int(((~valid)&(lib>0)).sum()),
                   n_minor_cells=int(cells[order>0].sum()), n_cells_total=int(n.sum()),
                   K_macro=k0, K_flat_split=k1, n_genes_compared=int(mask.sum()),
                   max_abs_drift_chronospec=float(drift.max()), max_abs_drift_flat_yanai=float(gap.max()),
                   median_abs_drift_flat_yanai=float(np.median(gap)))
        del split, x


def summarize(c, reg, lo, hi, obj, col, donor, result, minimum, runtime):
    o = obj.obs
    masks = [o[col] == phase for phase in (lo,hi)]
    lin = result["lineages"]
    assert lin == sorted(set.intersection(*(set(active(o.loc[m])) for m in masks)))
    used = [m & o.lineage.isin(lin) for m in masks]
    assert not set(o.loc[used[0],donor]) & set(o.loc[used[1],donor])
    n0, n1 = (o.loc[m,donor].nunique() for m in used)
    totals = [obj.X[m.to_numpy()].sum(axis=0) for m in used]
    ok = (totals[0]>0)&(totals[1]>0)&(totals[0]+totals[1]>=PARAM["min_total_umi"])
    genes = obj.var_names
    np.testing.assert_array_equal(result["gene_names"], genes)
    for k in GENE[8:20] + GENE[22:26]:
        np.testing.assert_array_equal(np.isfinite(result[k]), ok, err_msg=k)
    for kind in ("scalar_vst", "vector_remodel"):
        p, q = (result[f"{v}val_{kind}"][ok] for v in ("p","q"))
        np.testing.assert_allclose(stats.false_discovery_control(p), q, rtol=1e-12, atol=1e-15)
    d = result["delta_tau"]
    np.testing.assert_allclose(result["tau_t1"]-result["tau_t0"], d, atol=1e-12)
    np.testing.assert_allclose(result["dtau_dom"]+result["dtau_off"], d, atol=1e-12)
    for k in ("tau_t0","tau_t1","dtau"):
        assert (result[k+"_ci_lo"][ok] <= result[k+"_ci_hi"][ok]).all()
    s = result["qval_scalar_vst"] < .05
    v = result["qval_vector_remodel"] < .05
    call = result["practical_remodel_call"]
    mech = result["mechanism"]
    np.testing.assert_array_equal(call, v & ((np.abs(d) >= PARAM["min_abs_delta_tau"]) | (mech==MECH[-1])))
    keep = v | s | genes.str.upper().isin(PANEL)
    info = base(c, reg, lo, hi)
    fields = {k:result[k][keep] for k in GENE[8:] if k in result}
    for j in (0,1):
        rates = result[f"rates_t{j}"]
        np.testing.assert_allclose(cs.tl.yanai_tau_functional(rates),result[f"tau_t{j}"],atol=1e-12)
        fields[f"dom_t{j}"] = np.where(ok[keep], np.asarray(lin)[rates[keep].argmax(1)], "")
    df = pd.DataFrame({**info, "gene":genes[keep], "gene_upper":genes[keep].str.upper(), **fields})[GENE]
    df["practical_remodel_call"] = df.practical_remodel_call.astype("boolean").mask(df.tau_t0.isna())
    df.loc[df.tau_t0.isna(), "mechanism"] = ""
    swaps = df[(df.mechanism==MECH[-1]) & df.practical_remodel_call.eq(True)]
    examples = swaps.sort_values(["qval_vector_remodel", "d_js","gene"],ascending=[True,False,True]).head(3)
    counts = {k:int((call & (mech==m)).sum()) for k,m in zip(MCOLS,MECH)}
    assert sum(counts.values()) == call.sum()
    row = dict(**info, n_donors_t0=n0, n_donors_t1=n1, n_genes_total=obj.n_vars,
               n_cells_total=None if c in FACS else int(o.loc[masks[0]|masks[1],"n_cells"].sum()),
               K_lineages=len(lin), lineages_used="|".join(lin), purity_min_ratio=minimum,
               n_observable_genes=int(ok.sum()), median_tau_t0=float(np.median(result["tau_t0"][ok])),
               median_tau_t1=float(np.median(result["tau_t1"][ok])), median_delta_tau=float(np.median(d[ok])),
               n_q_scalar_005=int(s.sum()), n_q_vector_005=int(v.sum()), n_practical_calls=int(call.sum()),
               **counts, top_swaps_example="|".join(f"{r.gene}({r.dom_t0}>{r.dom_t1})" for r in examples.itertuples()),
               runtime_sec=runtime)
    return row, df, set(genes[ok].str.upper())


def save_verified(pb, path, meta, tables):
    for k in list(pb.varm):
        if k.startswith("chronospec_"):
            del pb.varm[k]
    for k in STATIC:
        pb.varm[k] = np.column_stack(tables[k])
    pb.uns["chronospec"] = meta
    pb.write_h5ad(path, compression="gzip", compression_opts=1, convert_strings_to_categoricals=False)
    # Reopen the staged file with the same AnnData reader; compare all source matrices and annotations.
    back = ad.read_h5ad(path)
    pd.testing.assert_frame_equal(pb.obs, back.obs, check_exact=True)
    pd.testing.assert_frame_equal(pb.var, back.var, check_exact=True)
    assert set(pb.layers) == set(back.layers)
    for x, y in [(pb.X,back.X)] + [(pb.layers[k],back.layers[k]) for k in pb.layers]:
        assert x.dtype == y.dtype and np.array_equal(x,y, equal_nan=True)
    for k in STATIC:
        np.testing.assert_array_equal(pb.varm[k], back.varm[k])
    stored = back.uns["chronospec"]
    assert stored["version"] == cs.__version__ and list(stored["strata"]) == meta["strata"]
    assert set(stored["longitudinal"]) == set(meta["longitudinal"])
    for key,r in meta["longitudinal"].items():
        for k, v in r.items():
            np.testing.assert_array_equal(v, stored["longitudinal"][key][k])
    with h5py.File(path) as f:
        assert all(f[k].compression == "gzip" for k in ("X","layers/counts","varm/"+STATIC[0]))
    return sha(path)


def sweep(c, stage):
    start = time.perf_counter()
    pb, groups, purity = load_input(c)
    donor = "paired_mouse_id" if c == SC[3] else "donor"
    genes = pb.var_names.str.upper()
    ambiguous = set(genes[genes.duplicated(keep=False)])
    digest = hashlib.sha256(pb.layers["counts"].tobytes()).hexdigest()
    meta = dict(version=cs.__version__, strata=[], dominant_lineage={}, longitudinal={}, donor_col=donor,
                counts_sha256_prefix=digest[:16], parameters=PARAM, stratum_columns=list(dict.fromkeys(x[0] for x in PLAN[c])))
    prior = pb.uns.get("chronospec", {})
    prep = prior.get("input_aggregation", {k:prior[k] for k in ("groupby","min_cells","block_size","n_input_cells") if k in prior})
    if prep:
        meta["input_aggregation"] = prep
    if c in FACS:
        meta["cell_mask"] = "No measured cell counts; use positive library exposure"
    if c == FACS[0]:
        meta["inference_warning"] = "Disjoint donor IDs across lineages. Model tests are not identifiable; descriptive only."
    details = dict(purity=purity, counts_sha256=digest, donor_col=donor,
                   n_donor_ids=pb.obs[donor].nunique(), missing_sentinels=sorted(PANEL-set(genes)),
                   ambiguous_upper=sorted(ambiguous), static={}, contrasts={})
    total = set()
    rs, catalogs, checks = [],[],[]
    mats = {k:[] for k in STATIC}
    expr = None
    for reg, ix in groups.items():
        o = pb.obs.iloc[ix].copy()
        if c in FACS:
            o = o.drop(columns="n_cells")
        obj = ad.AnnData(X=pb.layers["counts"][ix], obs=o, var=pb.var)
        prefix = reg+"|" if len(groups)>1 else ""
        minimum = purity[reg]["region"]["minimum"] if purity else None
        if c == SC[5]:
            expr = pd.Series(obj.X.sum(0)*1e6/o.library_size.sum(), index=genes)
        for col, lo, other in PLAN[c]:
            for label in [lo, *other.split()]:
                key = prefix+label
                subset = (o[col]==label).to_numpy()
                a = ad.AnnData(X=obj.X[subset], obs=o.loc[subset].copy(), var=pb.var)
                if donor != "donor":
                    a.obs["donor"] = a.obs[donor]
                tau = fit_static(a)
                ls = active(a.obs)
                if c == SC[4]:
                    assert set(ls) == set(MARK) | {"OPC","VASC"}
                included = a.obs.lineage.isin(ls).to_numpy()
                np.testing.assert_array_equal(np.isfinite(tau), a.X[included].sum(0)>=PARAM["min_total_umi"])
                details["static"][key] = dict(n_observable=int(np.isfinite(tau).sum()),
                    median_tau=float(np.nanmedian(tau)), lineages=ls, n_samples=len(a.obs),
                    n_donors=a.obs[donor].nunique(),
                    cells_by_lineage=a.obs.groupby("lineage", observed=True).n_cells.sum().to_dict() if c not in FACS else None)
                assert key not in meta["strata"]
                meta["strata"].append(key)
                for k in STATIC:
                    mats[k].append(a.varm[k][:,0])
                meta["dominant_lineage"][key] = a.uns["chronospec"]["dominant_lineage"]["all"]
                if c in SPLIT:
                    checks.extend(split_test(a, tau, c, reg, col, label, donor))
                del a
            for hi in other.split():
                key = prefix+lo+"->"+prefix+hi
                t = time.perf_counter()
                res = cs.tl.specificity_longitudinal(obj, lo, hi, time_col=col, donor_col=donor, **PARAM)
                runtime = time.perf_counter()-t
                row, df, obs = summarize(c, reg, lo, hi, obj, col, donor, res, minimum, runtime)
                rs.append(row)
                catalogs.append(df)
                total.update(obs - ambiguous)
                meta["longitudinal"][key] = res
                details["contrasts"][key] = dict(n_sentinels=int(df.gene_upper.isin(PANEL).sum()),
                    n_catalog=len(df), n_observable=row["n_observable_genes"],
                    n_cells_shared_lineages=None if c in FACS else int(o.loc[o[col].isin([lo,hi]) &
                        o.lineage.isin(res["lineages"]), "n_cells"].sum()))
                print(c, key, "K", len(res["lineages"]), "practical",row["n_practical_calls"],
                      f"{runtime:.2f}s", flush=True)
    details["output_sha256"] = save_verified(pb, stage/FILES[c].name, meta, mats)
    print("VERIFIED", c, f"{time.perf_counter()-start:.2f}s", flush=True)
    return rs, pd.concat(catalogs, ignore_index=True), checks, details, total, expr


def bulk_validations(catalog, support, expr):
    """Bulk is an orthogonal expression readout. It has no lineage specificity statistic."""
    calls = catalog[catalog.practical_remodel_call.eq(True)]
    rows, results = [], {}
    for c in BULK:
        a, _, _ = load_input(c)
        o, g = a.obs, a.var_names.str.upper()
        assert g.is_unique
        t = time.perf_counter()
        if c == BULK[0]:
            assert set(o.time)=={"3d","7d","14d"} and set(o.condition)=={"IAKA","Saline"}
            assert o.sample_id.is_unique
            mouse = set().union(*(support[k] for k in SC[:-1]))
            hits = set(calls.loc[calls.cohort.isin(SC[:-1]),"gene_upper"])
            x = a.layers["counts"]
            np.testing.assert_array_equal(x.sum(1),o.library_size)
            logcpm = np.log2(1+x*1e6/o.library_size.to_numpy()[:,None])
            detail = {}
            for tp in ("3d","7d","14d"):
                start = time.perf_counter()
                ref, test = [logcpm[((o.time==tp)&(o.condition==k)).to_numpy()] for k in ("Saline","IAKA")]
                assert len(ref)==len(test)==6
                valid = (ref.var(0)+test.var(0))>0
                effect = test.mean(0)-ref.mean(0)
                p = stats.ttest_ind(test[:,valid],ref[:,valid],equal_var=False).pvalue
                q = np.full(a.n_vars,np.nan)
                q[valid] = stats.false_discovery_control(p)
                changed = q<.05
                hit = valid & g.isin(hits)
                rest = valid & g.isin(mouse-hits)
                assert hit.any() and rest.any()
                detail[tp] = dict(n_saline=len(ref), n_IAKA=len(test),
                    n_tested=int(valid.sum()), n_shifted=int(changed.sum()),
                    n_practical_measured=int(g.isin(hits).sum()), n_practical_tested=int(hit.sum()),
                    n_practical_shifted=int((hit&changed).sum()),
                    n_up=int((hit&changed&(effect>0)).sum()), n_down=int((hit&changed&(effect<0)).sum()),
                    shifted_practical_genes=sorted(g[hit&changed]),
                    median_abs_difference_practical=float(np.median(abs(effect[hit]))),
                    n_other_tested=int(rest.sum()), n_other_shifted=int((rest&changed).sum()),
                    median_abs_difference_other=float(np.median(abs(effect[rest]))))
                rows.append(dict(**base(c,"Hippocampus",f"{tp}_Saline",f"{tp}_IAKA"),
                    n_donors_t0=len(ref), n_donors_t1=len(test), n_genes_total=a.n_vars,
                    n_observable_genes=int(valid.sum()),runtime_sec=time.perf_counter()-start))
            results[c] = dict(n_samples=a.n_obs, n_genes=a.n_vars, n_mouse_sc_practical=len(hits),
                method="Matched time, independent sample Welch on log2(1+CPM), BH q<0.05 over all variable genes per time. Difference of mean log expression. Cross-insult overlap, not a tau test.",
                groups=detail)
        else:
            assert o.gsm.is_unique and o.gsm.nunique()==129 and o.cohort.nunique()==1
            assert np.isfinite(a.X).all()
            bulk = pd.Series(a.X.mean(axis=0),index=g)
            shared = bulk.index.intersection(expr.index)
            hits = set(calls.loc[calls.cohort==SC[-1],"gene_upper"])
            matched = shared[shared.isin(hits)]
            assert len(matched)>2
            def rho(names):
                return float(stats.spearmanr(bulk.loc[names], expr.loc[names]).statistic)
            results[c] = dict(n_samples=a.n_obs,n_genes=a.n_vars,group=str(o.cohort.iloc[0]),
                method="Across-gene Spearman of mean hippocampal probe intensity versus pooled GSE209552 cortical CPM. No controls or time labels. Array signal is not a detection call.",
                n_sc_practical=len(hits),n_measured_practical=len(matched), n_common=len(shared),
                n_positive_mean_signal=int((bulk.loc[matched]>0).sum()),
                spearman_practical=rho(matched),spearman_all_common=rho(shared),
                measured_genes=sorted(matched))
            rows.append(dict(**base(c,"Hippocampus",str(o.cohort.iloc[0]),None),n_donors_t0=a.n_obs,
                             n_genes_total=a.n_vars, n_observable_genes=int(bulk.notna().sum()),
                             runtime_sec=time.perf_counter()-t))
    return rows, results


def conserved(cat, support):
    hits = cat.loc[cat.practical_remodel_call.eq(True)].copy()
    hits = hits.loc[[g in support[c] for c,g in zip(hits.cohort,hits.gene_upper)]]
    h = hits[hits.cohort==SC[-1]]
    mouse = hits[hits.cohort.isin(SC[:-1]+FACS)]
    human = set(h.gene_upper)
    def overlap(cohorts):
        shared = set().union(*(support[c] for c in cohorts)) & support[SC[-1]]
        m = set(mouse.loc[mouse.cohort.isin(cohorts),"gene_upper"])
        return dict(n_mouse=len(m),n_human=len(human), n_jointly_observable=len(shared),
                    n_mouse_on_shared=len(m&shared),n_human_on_shared=len(human&shared),
                    n_overlap=len(m&human), genes=sorted(m&human))
    report = {"matching":"Uppercase unambiguous symbols, not an orthology map. Union of practical calls over contrasts. Human pooled and time bins reuse donors. Rank by distinct mouse cohorts, then worst of best per-species vector q and symbol.",
              "all_mouse_cns":overlap(SC[:-1]+FACS), "mouse_sc_sn":overlap(SC[:-1]),
              "mouse_sc_sn_without_GSE269748":overlap([c for c in SC[:-1] if c!=SC[3]]),
              "by_mouse_cohort":{c:overlap([c]) for c in SC[:-1]+FACS}}
    def rank(m,h,keys):
        combined = []
        for data,name in [(m,"mouse"),(h,"human")]:
            agg = data.groupby(keys).agg(**{
                f"{name}_cohorts":("cohort",lambda x:sorted(set(x))),
                f"n_{name}_cohorts":("cohort","nunique"),
                f"n_{name}_contrasts":("cohort","size"),
                f"{name}_best_q":("qval_vector_remodel","min")})
            combined.append(agg)
        z = combined[0].join(combined[1],how="inner").reset_index()
        z["worst_best_q"] = z[["mouse_best_q","human_best_q"]].max(axis=1)
        return z.sort_values(["n_mouse_cohorts","worst_best_q"]+keys,ascending=[False]+[True]*(len(keys)+1)).to_dict("records")
    report["ranked_overlap"] = rank(mouse,h,["gene_upper"])
    report["by_mechanism"] = {}
    for label in MECH:
        m,hh = mouse[mouse.mechanism==label], h[h.mechanism==label]
        same = rank(m,hh,["gene_upper"])
        exact = rank(m,hh,["gene_upper","dom_t0","dom_t1"])
        report["by_mechanism"][label] = dict(n_same_mechanism=len(same), same_mechanism=same,
            n_same_dominance_genes=len({r["gene_upper"] for r in exact}), same_dominance=exact)
    assert len(report["ranked_overlap"]) == report["all_mouse_cns"]["n_overlap"]
    return report


def peripheral(rows, cat):
    out = {}
    for c in PERIPH:
        group = cat[cat.cohort.eq(c)&cat.practical_remodel_call.eq(True)]
        by = {r["contrast_t1"]:{k:r[k] for k in ["n_practical_calls",*MCOLS]} for r in rows if r["cohort"]==c}
        out[c] = dict(by_contrast=by, n_gene_contrast_calls=len(group), n_unique_genes=group.gene.nunique(),
                      mechanism_counts={m:int(group.mechanism.eq(m).sum()) for m in MECH},
                      unique_genes_by_mechanism={m:group.loc[group.mechanism.eq(m),"gene"].nunique() for m in MECH})
        assert sum(r["n_practical_calls"] for r in by.values()) == len(group)
    return out


def check_tables(folder, meta):
    atlas, cat, audit = (pd.read_csv(folder/f, keep_default_na=False, na_values=[""],float_precision="round_trip")
                         for f in (ATLAS,CAT,AUDIT))
    assert list(atlas)==HEAD and list(cat)==GENE
    assert set(atlas.cohort)==set(FILES) and not atlas.duplicated(KEY).any()
    assert not cat.duplicated(KEY+["gene"]).any() and cat.gene.notna().all()
    assert set(cat.cohort)==set(PLAN) and len(cat)==meta["n_catalog_rows"]
    assert set(audit.cohort)==set(SPLIT) and len(audit)==2*sum(len(meta["fits"][c]["static"]) for c in SPLIT)
    assert not audit.duplicated(["cohort","region","stratum","split"]).any()
    assert audit.max_abs_drift_chronospec.le(1e-12).all() and audit.n_invalid_with_counts.gt(0).all()
    assert audit.max_abs_drift_flat_yanai.gt(0).all()
    for c in SC:
        p = meta["fits"][c]["purity"]
        assert p and all(rec["minimum"] >= 3.0 for block in p.values()
                         for name,rec in block.items() if name=="region" or name.startswith("lobe="))
    assert atlas.loc[atlas.cohort.isin(SC),"purity_min_ratio"].ge(3).all()
    assert atlas.loc[atlas.cohort.isin(BULK+FACS),"n_cells_total"].isna().all()
    fits = atlas[atlas.cohort.isin(PLAN)].set_index(KEY)
    assert len(fits)==sum(len(x["contrasts"]) for x in meta["fits"].values())==39
    assert len(atlas)==len(fits)+4 and cat.groupby(KEY).ngroups==len(fits)
    for key, sub in cat.groupby(KEY):
        row = fits.loc[key]
        s, v = sub.qval_scalar_vst.lt(.05), sub.qval_vector_remodel.lt(.05)
        call = v & (sub.delta_tau.abs().ge(.05) | sub.mechanism.eq(MECH[3]))
        assert (s|v|sub.gene_upper.isin(PANEL)).all()
        assert set(sub.gene_upper)&PANEL == PANEL-set(meta["fits"][key[0]]["missing_sentinels"])
        assert sub.practical_remodel_call.eq(True).equals(call)
        assert (s.sum(),v.sum(),call.sum())==(row.n_q_scalar_005,row.n_q_vector_005,row.n_practical_calls)
        for m,k in zip(MECH,MCOLS):
            assert (call & sub.mechanism.eq(m)).sum()==row[k]
    return atlas, audit


def display(atlas, audit, summary):
    print(atlas[KEY+["n_donors_t0","n_donors_t1","K_lineages","n_observable_genes",
                     "n_q_scalar_005","n_q_vector_005","n_practical_calls",*MCOLS]].to_string(index=False))
    print("DRIFT", audit.groupby(["cohort","region"])[["max_abs_drift_chronospec","max_abs_drift_flat_yanai"]].max())
    report = summary["conserved"]
    print("Overlap",report["all_mouse_cns"]["n_overlap"],[x["gene_upper"] for x in report["ranked_overlap"][:10]])
    for m,s in report["by_mechanism"].items():
        print(m,s["n_same_mechanism"],[x["gene_upper"] for x in s["same_mechanism"][:10]],
              "same dominance",s["n_same_dominance_genes"],
              [f"{x['gene_upper']} {x['dom_t0']}>{x['dom_t1']}" for x in s["same_dominance"][:10]])
    for c,s in summary["peripheral"].items():
        print(c,s["n_unique_genes"],"distinct,",s["n_gene_contrast_calls"],"calls",s["mechanism_counts"])


def verify_published():
    summary = json.loads((DATA/MASTER).read_text(encoding="utf8"))
    assert summary["chronospec"]==cs.__version__ and summary["script_sha256"]==sha(Path(__file__))
    assert all(sha(TABLES/f)==digest for f,digest in summary["table_sha256"].items())
    assert all(sha(FILES[c])==block["output_sha256"] for c,block in summary["fits"].items())
    assert all(sha(FILES[c])==summary["inventory"][FILES[c].name]["input_sha256"] for c in BULK)
    atlas,audit = check_tables(TABLES,summary)
    display(atlas,audit,summary)
    print("PASS",len(atlas),"rows,",len(audit),"split tests,",summary["n_catalog_rows"],"catalog rows")


def run(stage):
    manifest = canary_gate(inventory,"HDF5 obs, gene axes and nonempty real rows")
    print("ChronoSpec",cs.__version__,cs.__file__,flush=True)
    results = {}
    # Start the more expensive fits first. Limit parallel model memory and BLAS threads.
    order = [PERIPH[0],SC[3],SC[1],PERIPH[1],SC[5],SC[0],SC[4],SC[2],*FACS]
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {c:executor.submit(sweep,c,stage) for c in order}
        for c,f in futures.items():
            results[c] = f.result()
    rows = [r for c in PLAN for r in results[c][0]]
    cat = pd.concat([results[c][1] for c in PLAN],ignore_index=True)
    checks = pd.DataFrame([r for c in PLAN for r in results[c][2]])
    support = {c:results[c][4] for c in PLAN}
    more, validation = bulk_validations(cat,support,results[SC[5]][5])
    atlas = pd.DataFrame(rows+more,columns=HEAD)
    for name in ["K_lineages"]+[k for k in HEAD if k.startswith("n_")]:
        atlas[name] = atlas[name].astype("Int64")
    for df,f in [(atlas,ATLAS),(cat,CAT),(checks,AUDIT)]:
        df.to_csv(stage/f,index=False,lineterminator="\n",encoding="utf8")
    summary = dict(version="v4.0",chronospec=cs.__version__, parameters=PARAM,
        script_sha256=sha(Path(__file__)), tl_sha256=sha(Path(cs.tl.__file__)),inventory=manifest,
        fits={c:results[c][3] for c in PLAN},n_catalog_rows=len(cat),sentinels=sorted(PANEL),
        table_sha256={k:sha(stage/k) for k in [ATLAS,CAT,AUDIT]},
        bulk=validation,conserved=conserved(cat,support),peripheral=peripheral(rows,cat),
        notes=[
          "A row is a contrast, not an independent replication. Shared controls, paired hemispheres, phases and human pooled TBI reuse donors.",
          "n_cells_total is the two arms before common-lineage restriction. Donors are obs IDs with positive exposure on shared support. Bulk and disjoint sorted libraries use sample IDs, not verified animals. Kidney retains supplied replicate identifiers.",
          "Regional G2 uses the two specified markers per lineage: average donor CPM vs NEU for glia or ASC for neurons, eligible macro-lineages only. Lobe G2 is also enforced. Individual markers and phase-specific values are diagnostics, not guaranteed >=3. See fits.purity.",
          "GSE269748 has low phase-specific microglial ratios. See the sensitivity excluding this cohort. GSE247339 uses 21-day sham even for early contrasts.",
          "FACS n_cells are upstream constants, excluded. GSE167459 has no shared donor IDs across lineages. Its unidentifiable donor-blocked statistics are raw software outputs for descriptive use only. GSE330624 1t_KA has weak marker separation.",
          "Bulk n_observable_genes means variable genes tested (mouse) or measured array genes (human). Blank means not applicable or unobservable. Do not interpret bulk assays as specificity.",
          "Scalar and vector q are within-contrast BH. Practical requires vector q<0.05 plus abs(delta_tau)>=0.05 or swap. Mechanism totals count practical calls only. Runtime is wall seconds of explicit contrast or bulk comparison.",
          "Only available sentinels are included. Empty inferential fields reflect unavailable estimates. Absent symbols are listed per cohort.",
          "Audit uses cyclic integer UMI partition of donor-lineage totals. Nearest feasible cell split, singleton intact. Rare one-fifth tiled into children of <=24 cells. Flat Yanai uses pooled raw rates per lineage vs child on identical active parents and static observable genes. Macro uses the public static fit on both sides.",
          "Static fits are by stratum. Contrast fits re-estimate both arms on their shared support. Dominant labels in the catalog come from the contrast-specific EB rates."])
    atlas_check, audit_check = check_tables(stage,summary)
    assert all(sha(p)==manifest[p.name]["input_sha256"] for p in FILES.values()), "input changed during run"
    summary["elapsed_before_commit_sec"] = time.perf_counter()-START
    (stage/MASTER).write_text(json.dumps(summary,indent=2,allow_nan=False,ensure_ascii=False)+"\n",encoding="utf8")
    assert json.loads((stage/MASTER).read_text(encoding="utf8"))["table_sha256"]==summary["table_sha256"]
    # All writes are staged on this volume. Retain original files until the last verification.
    dests = [FILES[c] for c in PLAN]+[TABLES/f for f in (ATLAS,CAT,AUDIT)]+[DATA/MASTER]
    saved = stage/"originals"
    saved.mkdir()
    committed = []
    try:
        for path in dests:
            if path.exists():
                shutil.copy2(path,saved/path.name)
                assert sha(saved/path.name)==sha(path)
            os.replace(stage/path.name,path)
            committed.append(path)
        verify_published()
    except BaseException:
        for path in reversed(committed):
            if (saved/path.name).exists():
                os.replace(saved/path.name,path)
            else:
                os.replace(path,stage/path.name)
        raise
    print(f"Total wall seconds {time.perf_counter()-START:.3f}",flush=True)


if __name__ == "__main__":
    if sys.argv[1:]==["--verify"]:
        verify_published()
    elif not sys.argv[1:]:
        lock = ROOT/"scratch"/"v40_p21.lock"
        with lock.open("x") as handle:
            handle.write(str(os.getpid()))
        try:
            with TemporaryDirectory(dir=ROOT/"scratch",prefix="p21_") as folder:
                run(Path(folder))
        finally:
            lock.unlink()
    else:
        raise SystemExit("Use no arguments for a sweep or --verify to recheck the committed run.")

