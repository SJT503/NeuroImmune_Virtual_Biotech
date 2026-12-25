from gate import gate, canary_gate
import gzip
import json
import re
import time
import urllib.request
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

import chronospec as cs

ROOT = Path(__file__).resolve().parents[1]
RAW_MTX = ROOT / "data" / "raw_geo_mtx"
RAW_GEO = ROOT / "data" / "raw_geo"
TENSOR_DIR = ROOT / "data" / "stage0_tensors"

KIDNEY_L1_MAP = {
    "PTS1": "Proximal_Tubule", "PTS2": "Proximal_Tubule", "PTS3": "Proximal_Tubule",
    "NewPT1": "Injured_PT", "NewPT2": "Injured_PT",
    "DTL-ATL": "Thin_Limb",
    "MTAL": "Thick_Ascending_Limb", "CTAL1": "Thick_Ascending_Limb", "CTAL2": "Thick_Ascending_Limb", "MD": "Thick_Ascending_Limb",
    "DCT": "Distal_Collecting", "CNT": "Distal_Collecting", "PC1": "Distal_Collecting", "PC2": "Distal_Collecting",
    "ICA": "Distal_Collecting", "ICB": "Distal_Collecting", "Uro": "Distal_Collecting",
    "Pod": "Podocyte",
    "EC1": "Endothelial", "EC2": "Endothelial",
    "Fib": "Stromal_Pericyte", "Per": "Stromal_Pericyte",
    "Mø": "Immune_Myeloid_Lymph", "Tcell": "Immune_Myeloid_Lymph",
}


def audit_and_compress_gse180862() -> dict:
    p_pb = TENSOR_DIR / "GSE180862_pseudobulk.h5ad"
    p_nat = TENSOR_DIR / "GSE180862_natural_history_chronospec.h5ad"
    pb = ad.read_h5ad(p_pb)
    pb_nat = ad.read_h5ad(p_nat)
    if p_pb.stat().st_size > 30_000_000:
        pb.write_h5ad(p_pb, compression="gzip")
    if p_nat.stat().st_size > 30_000_000:
        pb_nat.write_h5ad(p_nat, compression="gzip")

    purity_df = cs.constitution.verify_lineage_purity(
        pb.layers["counts"], pb.obs["lineage"].to_numpy(), pb.var_names.to_numpy(), min_ratio=3.0
    )
    assert purity_df["passed_3x_gate"].all(), "PURITY FAIL on GSE180862"

    # Empirical Gate G1 check on donor-level vs pooled lineage rollup
    pb_check1 = pb_nat.copy()
    pb_check1.obs["valid_group"] = True
    r1 = cs.tl.specificity(pb_check1, lineage_col="lineage", stratum_cols=["region", "nat_phase"], seed=7, inplace=False)
    # Split every donor row into two artificial sub-states (65% / 35% exact integer split) to test macro-rollup invariance
    X_orig = np.asarray(pb_check1.layers["counts"], dtype=np.int64)
    X_sub1 = (X_orig * 65) // 100
    X_sub2 = X_orig - X_sub1
    obs1 = pb_check1.obs.copy(); obs1["sub"] = "subA"; obs1.index = obs1.index + "_A"
    obs2 = pb_check1.obs.copy(); obs2["sub"] = "subB"; obs2.index = obs2.index + "_B"
    pb_split = ad.AnnData(
        X=np.vstack([X_sub1, X_sub2]).astype(float),
        obs=pd.concat([obs1, obs2]),
        var=pb_check1.var.copy(),
    )
    pb_split.layers["counts"] = np.vstack([X_sub1, X_sub2])
    pb_split.obs["library_size"] = pb_split.layers["counts"].sum(axis=1)
    pb_split.obs["valid_group"] = True
    r2 = cs.tl.specificity(pb_split, lineage_col="lineage", stratum_cols=["region", "nat_phase"], seed=7, inplace=False)
    emp_diff = float(np.nanmax(np.abs(r1["tau_macro"].to_numpy() - r2["tau_macro"].to_numpy())))
    assert emp_diff <= 1e-12

    strata = list(pb_nat.uns["chronospec"]["strata"])
    tau_df = pd.DataFrame(pb_nat.varm["chronospec_tau_macro"], index=pb_nat.var_names, columns=strata)
    summary = {
        "n_cells_aggregated": int(pb.obs["n_cells"].sum()),
        "n_pseudobulk_profiles": int(pb.n_obs),
        "n_genes": int(pb.n_vars),
        "gate_g1_empirical_max_diff": emp_diff,
        "purity": purity_df.to_dict(orient="records"),
        "regions": {},
    }
    for reg in ["Cortex", "Hippocampus"]:
        c0, c1, c2 = f"{reg}|0h_Sham", f"{reg}|24h_TBI", f"{reg}|7d_TBI"
        v02 = tau_df[[c0, c2]].dropna()
        d7 = v02[c2] - v02[c0]
        summary["regions"][reg] = {
            "n_observable_genes_0h_vs_7d": int(len(v02)),
            "median_tau_0h": round(float(v02[c0].median()), 4),
            "median_tau_24h": round(float(tau_df[c1].dropna().median()), 4),
            "median_tau_7d": round(float(v02[c2].median()), 4),
            "median_delta_7d_minus_0h": round(float(d7.median()), 4),
            "n_despecialized_le_neg015": int((d7 <= -0.15).sum()),
            "n_neospecialized_ge_pos015": int((d7 >= 0.15).sum()),
            "top_despecialized": {k: round(float(v), 4) for k, v in d7.nsmallest(12).items()},
            "top_neospecialized": {k: round(float(v), 4) for k, v in d7.nlargest(12).items()},
        }

    # Gate G3: Humanin 24h zero-bias Split-Vehicle SRI_perp
    sri_records = []
    pb_24 = pb[pb.obs["surgical_batch"] == "24h"].copy()
    cpm_24 = np.log1p(np.asarray(pb_24.layers["counts"], dtype=float) / np.maximum(pb_24.obs["library_size"].to_numpy()[:, None], 1.0) * 1e4)
    for reg in ["Cortex", "Hippocampus"]:
        for lin in ["Resident_MG", "ASC", "ODC", "OPC", "NEU", "VASC"]:
            m_base = (pb_24.obs["region"] == reg) & (pb_24.obs["lineage"] == lin) & (pb_24.obs["valid_group"])
            idx_s = np.flatnonzero(m_base & (pb_24.obs["condition"] == "Sham"))
            idx_v = np.flatnonzero(m_base & (pb_24.obs["condition"] == "TBI"))
            idx_d = np.flatnonzero(m_base & (pb_24.obs["condition"] == "HN"))
            if len(idx_s) >= 2 and len(idx_v) >= 2 and len(idx_d) >= 2:
                # Select top 200 expressed genes on Sham mean ONLY (strictly leak-free of Vehicle/Drug perturbation!)
                top_g = np.argsort(cpm_24[idx_s].mean(axis=0))[-200:]
                res_sri = cs.tl.sri_orthogonal(cpm_24[np.ix_(idx_s, top_g)], cpm_24[np.ix_(idx_v, top_g)], cpm_24[np.ix_(idx_d, top_g)], seed=42)
                res_sri.update({"cohort": "GSE180862_Humanin_24h", "region": reg, "lineage": lin})
                sri_records.append(res_sri)
    summary["humanin_24h_sri_perp"] = sri_records
    return summary


def audit_and_compress_lung() -> dict:
    p_lung = TENSOR_DIR / "GSE141259_Lung_peripheral_benchmark.h5ad"
    pb = ad.read_h5ad(p_lung)
    if p_lung.stat().st_size > 30_000_000:
        pb.write_h5ad(p_lung, compression="gzip")
    strata = list(pb.uns["chronospec"]["strata"])
    tau_df = pd.DataFrame(pb.varm["chronospec_tau_macro"], index=pb.var_names, columns=strata)
    v = tau_df[["PBS", "d7"]].dropna()
    d7_diff = v["d7"] - v["PBS"]
    return {
        "n_cells_aggregated": int(pb.obs["n_cells"].sum()),
        "n_donors": int(pb.obs["donor"].nunique()),
        "n_lineages": int(pb.obs["lineage"].nunique()),
        "timepoints": strata,
        "median_tau_by_time": {s: round(float(tau_df[s].dropna().median()), 4) for s in strata},
        "n_observable_PBS_vs_d7": int(len(v)),
        "n_despec_d7": int((d7_diff <= -0.15).sum()),
        "n_neospec_d7": int((d7_diff >= 0.15).sum()),
    }


def fast_ingest_gse139107_kidney() -> dict:
    """Load cached GSE139107_Kidney_peripheral_benchmark.h5ad if already built, else build via 6-thread np.fromstring."""
    p_kid = TENSOR_DIR / "GSE139107_Kidney_peripheral_benchmark.h5ad"
    if p_kid.exists():
        pb = ad.read_h5ad(p_kid)
        strata = list(pb.uns["chronospec"]["strata"])
        tau_df = pd.DataFrame(pb.varm["chronospec_tau_macro"], index=pb.var_names, columns=strata)
        v = tau_df[["0h_Control", "2d_IRI"]].dropna()
        diff_2d = v["2d_IRI"] - v["0h_Control"]
        return {
            "n_nuclei_aggregated": int(pb.obs["n_cells"].sum()),
            "n_donors": int(pb.obs["donor"].nunique()),
            "n_lineages": int(pb.obs["lineage"].nunique()),
            "timepoints": strata,
            "median_tau_by_time": {s: round(float(tau_df[s].dropna().median()), 4) for s in strata},
            "n_observable_0h_vs_2d": int(len(v)),
            "n_despec_2d": int((diff_2d <= -0.15).sum()),
            "n_neospec_2d": int((diff_2d >= 0.15).sum()),
        }
    gdir = RAW_MTX / "GSE139107"
    meta = pd.read_csv(gdir / "GSE139107_MouseIRI.metadata.txt.gz", sep="\t")
    meta["lineage_L1"] = meta["celltype"].map(KIDNEY_L1_MAP)
    meta = meta.dropna(subset=["lineage_L1"])

    dge_files = [
        ("0h_Control", "GSE139107_MouseIRI_control.dge.txt.gz"),
        ("4h_IRI", "GSE139107_MouseIRI_4hours.dge.txt.gz"),
        ("12h_IRI", "GSE139107_MouseIRI_12hours.dge.txt.gz"),
        ("2d_IRI", "GSE139107_MouseIRI_2days.dge.txt.gz"),
        ("14d_IRI", "GSE139107_MouseIRI_14days.dge.txt.gz"),
        ("6w_IRI", "GSE139107_MouseIRI_6weeks.dge.txt.gz"),
    ]

    from concurrent.futures import ThreadPoolExecutor

    def _parse_single_dge(tp_label: str, fname: str):
        t0 = time.time()
        local_accum: dict[tuple[str, str, str], dict[str, int]] = {}
        local_ncells: dict[tuple[str, str, str], int] = {}
        local_genes: list[str] = []
        with gzip.open(gdir / fname, "rt", encoding="utf-8", errors="replace") as f:
            bcs = f.readline().rstrip("\r\n").split("\t")
            matched_bcs = [bc for bc in bcs if bc in meta.index]
            sub_m = meta.loc[matched_bcs]
            bc_to_grp = {
                bc: (f"{tp_label}_rep{sub_m.loc[bc, 'Replicates']}", tp_label, str(sub_m.loc[bc, "lineage_L1"]))
                for bc in matched_bcs
            }
            uniq_grps = sorted(set(bc_to_grp.values()))
            grp_to_gi = {g: idx for idx, g in enumerate(uniq_grps)}
            col_gi = np.array([grp_to_gi[bc_to_grp[bc]] if bc in bc_to_grp else -1 for bc in bcs], dtype=np.int32)
            v_idx = np.flatnonzero(col_gi >= 0)
            v_gi = col_gi[v_idx]
            n_u = len(uniq_grps)
            for g_tup, cnt in zip(uniq_grps, np.bincount(v_gi, minlength=n_u)):
                local_ncells[g_tup] = int(cnt)
                local_accum[g_tup] = {}

            for line in f:
                tab_i = line.find("\t")
                if tab_i <= 0:
                    continue
                gn = line[:tab_i]
                local_genes.append(gn)
                arr = np.fromstring(line[tab_i + 1 :], dtype=np.int32, sep="\t")
                sub_arr = arr[v_idx]
                if sub_arr.any():
                    sums = np.bincount(v_gi, weights=sub_arr, minlength=n_u)
                    for gi_i in np.flatnonzero(sums):
                        local_accum[uniq_grps[gi_i]][gn] = int(sums[gi_i])
        print(f"  [GSE139107 np.fromstring] {fname}: {len(v_idx):,} nuclei in {time.time()-t0:.1f}s", flush=True)
        return local_genes, local_ncells, local_accum, int(len(v_idx))

    group_accum: dict[tuple[str, str, str], dict[str, int]] = {}
    group_ncells: dict[tuple[str, str, str], int] = {}
    all_genes_ordered = []
    seen_g = set()
    total_matched_nuclei = 0

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda x: _parse_single_dge(x[0], x[1]), dge_files))
    for l_genes, l_ncells, l_accum, n_nuc in results:
        total_matched_nuclei += n_nuc
        for gn in l_genes:
            if gn not in seen_g:
                seen_g.add(gn)
                all_genes_ordered.append(gn)
        for g_tup, cnt in l_ncells.items():
            group_ncells[g_tup] = group_ncells.get(g_tup, 0) + cnt
        for g_tup, d_g in l_accum.items():
            dst_d = group_accum.setdefault(g_tup, {})
            for gn, val in d_g.items():
                dst_d[gn] = dst_d.get(gn, 0) + val

    grps_sorted = sorted(group_accum.keys())
    g_to_col = {g: i for i, g in enumerate(all_genes_ordered)}
    X_pb = np.zeros((len(grps_sorted), len(all_genes_ordered)), dtype=np.int64)
    obs_recs = []
    for r_i, g_tup in enumerate(grps_sorted):
        for gname, val in group_accum[g_tup].items():
            X_pb[r_i, g_to_col[gname]] = val
        nc = group_ncells[g_tup]
        ls = int(X_pb[r_i].sum())
        obs_recs.append({
            "donor": g_tup[0], "time": g_tup[1],
            "condition": "Control" if "Control" in g_tup[1] else "IRI",
            "region": "Kidney", "lineage": g_tup[2],
            "n_cells": nc, "library_size": ls, "valid_group": bool(nc >= 25 and ls > 0),
        })

    pb = ad.AnnData(X=X_pb.astype(float), obs=pd.DataFrame(obs_recs), var=pd.DataFrame(index=pd.Index(all_genes_ordered, dtype=str)))
    pb.layers["counts"] = X_pb
    cs.tl.specificity(pb, lineage_col="lineage", stratum_cols=["time"], donor_col="donor", min_total_umi=20, seed=42, inplace=True)
    pb.write_h5ad(TENSOR_DIR / "GSE139107_Kidney_peripheral_benchmark.h5ad", compression="gzip")

    strata = list(pb.uns["chronospec"]["strata"])
    tau_df = pd.DataFrame(pb.varm["chronospec_tau_macro"], index=pb.var_names, columns=strata)
    v = tau_df[["0h_Control", "2d_IRI"]].dropna()
    diff_2d = v["2d_IRI"] - v["0h_Control"]
    return {
        "n_nuclei_aggregated": total_matched_nuclei,
        "n_donors": int(pb.obs["donor"].nunique()),
        "n_lineages": int(pb.obs["lineage"].nunique()),
        "timepoints": strata,
        "median_tau_by_time": {s: round(float(tau_df[s].dropna().median()), 4) for s in strata},
        "n_observable_0h_vs_2d": int(len(v)),
        "n_despec_2d": int((diff_2d <= -0.15).sum()),
        "n_neospec_2d": int((diff_2d >= 0.15).sum()),
    }


def ingest_gse167459_sorted_glia() -> dict:
    """Download tiny GSE167459_series_matrix.txt.gz if absent and ingest 20 FACS-sorted MG/ASC bulk counts."""
    sm_path = RAW_GEO / "GSE167459_series_matrix.txt.gz"
    if not sm_path.exists():
        url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE167nnn/GSE167459/matrix/GSE167459_series_matrix.txt.gz"
        urllib.request.urlretrieve(url, sm_path)
    titles, chars, supps, gsms = [], [], [], []
    with gzip.open(sm_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession\t"):
                gsms = [x.strip('"') for x in line.rstrip().split("\t")[1:]]
            elif line.startswith("!Sample_title\t"):
                titles = [x.strip('"') for x in line.rstrip().split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1\t"):
                chars.append([x.strip('"') for x in line.rstrip().split("\t")[1:]])
            elif line.startswith("!Sample_supplementary_file_1\t"):
                supps = [x.strip('"') for x in line.rstrip().split("\t")[1:]]

    df = pd.read_csv(RAW_MTX / "GSE167459" / "GSE167459_annotated_combined.counts.txt.gz", sep="\t")
    df = df.dropna(subset=["symbol"]).drop_duplicates(subset=["symbol"]).set_index("symbol")
    sample_cols = [c for c in df.columns if c != "id"]
    obs_rows = []
    for col in sample_cols:
        matched_idx = next((i for i, s in enumerate(supps) if col in s), None)
        ch_str = " | ".join(ch[matched_idx] for ch in chars) if matched_idx is not None else ""
        t_str = titles[matched_idx] if matched_idx is not None else col
        gsm_id = gsms[matched_idx] if matched_idx is not None else col
        lin = "Resident_MG" if ("microglia" in ch_str.lower() or " mg " in f" {t_str.lower()} ") else "ASC"
        is_sham = ("sham" in t_str.lower()) or ("sham control" in ch_str.lower())
        cond = "Sham" if is_sham else "FPI"
        tp = "0h" if is_sham else "7d"
        obs_rows.append({
            "sample_id": col, "gsm": gsm_id, "donor": f"{gsm_id}_{col.split('_')[0]}",
            "title": t_str, "lineage": lin, "condition": cond, "time": tp,
            "characteristics": ch_str,
            "n_cells": 500, "valid_group": True,
        })
    X_counts = df[sample_cols].to_numpy(dtype=np.int64).T
    obs_df = pd.DataFrame(obs_rows, index=pd.Index(sample_cols, dtype=str))
    obs_df["library_size"] = X_counts.sum(axis=1)
    pb = ad.AnnData(X=X_counts.astype(float), obs=obs_df, var=pd.DataFrame(index=df.index.astype(str)))
    pb.layers["counts"] = X_counts
    purity_df = cs.constitution.verify_lineage_purity(X_counts, obs_df["lineage"].to_numpy(), pb.var_names.to_numpy(), min_ratio=3.0)
    pb.write_h5ad(TENSOR_DIR / "GSE167459_sorted_MG_ASC.h5ad", compression="gzip")
    return {
        "n_samples": len(sample_cols),
        "n_genes": int(pb.n_vars),
        "sample_breakdown": obs_df[["lineage", "condition", "time", "characteristics"]].to_dict(orient="records"),
        "purity": purity_df.to_dict(orient="records"),
    }


if __name__ == "__main__":
    canary_gate(lambda: (TENSOR_DIR / "GSE180862_pseudobulk.h5ad").exists(), "Verify GSE180862 tensor ready")
    t0 = time.time()
    out = {
        "GSE180862_Brain": audit_and_compress_gse180862(),
        "GSE141259_Lung": audit_and_compress_lung(),
        "GSE139107_Kidney": fast_ingest_gse139107_kidney(),
        "GSE167459_SortedGlia": ingest_gse167459_sorted_glia(),
    }
    (TENSOR_DIR / "part1_ready_cohorts_audit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== PART 1 COMPLETE IN {time.time()-t0:.1f}s -> part1_ready_cohorts_audit.json ===", flush=True)
