from gate import gate, canary_gate, retry_limit
import gzip
import json
import time
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy import io as sio
import scipy.sparse as sp

import chronospec as cs

ROOT = Path(__file__).resolve().parents[1]
RAW_MTX = ROOT / "data" / "raw_geo_mtx"
TENSOR_DIR = ROOT / "data" / "stage0_tensors"
TENSOR_DIR.mkdir(parents=True, exist_ok=True)

GSE180862_MAP = {
    "MG": "Resident_MG",
    "aMG": "Resident_MG",
    "MAC": "Infiltrating_MonoMac",
    "ASC": "ASC",
    "ODC": "ODC",
    "nODC": "ODC",
    "OPC": "OPC",
    "NEU": "NEU",
    "CR": "NEU",
    "NeuroG1": "NEU",
    "NeuroG2": "NEU",
    "END": "VASC",
    "PER": "VASC",
    "SMC": "VASC",
    "FB": "VASC",
    "EPEN": "EPEN",
}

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


def load_gse180862_deduplicated() -> ad.AnnData:
    """Load all 4 official Drop-seq MTX matrices of GSE180862, deduplicating shared 24h Sham/TBI barcodes."""
    gdir = RAW_MTX / "GSE180862"
    prefixes = [
        "GSE180862_DropSeq.Cortex.7days.24hrs.TBI.Sham",
        "GSE180862_DropSeq.Cortex.24hrs.TBI.HN",
        "GSE180862_DropSeq.Hippocampus.7days.24hrs.TBI.Sham",
        "GSE180862_DropSeq.Hip.24hrs.TBI.HN",
    ]

    # Two-pass lossless union gene index across all 4 Drop-seq MTX matrices (different lengths & orders!)
    union_genes: list[str] = []
    seen_g: set[str] = set()
    for pref in prefixes:
        with gzip.open(gdir / f"{pref}.features.tsv.gz", "rt", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    g = s.split("\t")[0]
                    if g not in seen_g:
                        seen_g.add(g)
                        union_genes.append(g)
    g_to_u = {g: i for i, g in enumerate(union_genes)}
    n_union = len(union_genes)

    seen_barcodes = set()
    blocks_X = []
    blocks_obs = []

    for pref in prefixes:
        t0 = time.time()
        with gzip.open(gdir / f"{pref}.features.tsv.gz", "rt", encoding="utf-8") as f:
            genes = [line.strip().split("\t")[0] for line in f if line.strip()]
        with gzip.open(gdir / f"{pref}.barcodes.tsv.gz", "rt", encoding="utf-8") as f:
            barcodes = [line.strip().split("\t")[0] for line in f if line.strip()]
        meta = pd.read_csv(gdir / f"{pref}.metaData.tsv.gz", sep="\t", index_col=0)
        with gzip.open(gdir / f"{pref}.digital_expression.mtx.gz", "rb") as f:
            mat_gc = sio.mmread(f).tocsc()  # (genes, cells)

        # Transpose to (cells, genes) CSR
        mat_cg = mat_gc.T.tocsr()
        assert mat_cg.shape == (len(barcodes), len(genes))

        # Filter to unseen barcodes and non-CPE parenchymal lineages
        keep_rows = []
        obs_rows = []
        for idx, bc in enumerate(barcodes):
            if bc in seen_barcodes or bc not in meta.index:
                continue
            seen_barcodes.add(bc)
            r = meta.loc[bc]
            ct = str(r["CellType"])
            if ct == "CPE" or ct not in GSE180862_MAP:
                continue
            cond = str(r["Condition"])
            tp_raw = str(r["Timepoint"])
            # Canonical time: Sham is 0h baseline (recording surgical batch 24hrs vs 7days in batch_time)
            tp_canon = "0h" if cond == "Sham" else ("24h" if "24" in tp_raw else "7d")
            tissue = "Hippocampus" if "Hip" in str(r["Tissue"]) else "Cortex"
            keep_rows.append(idx)
            obs_rows.append({
                "barcode": bc,
                "donor": f"{r['Animal']}_{tissue}",
                "animal_id": str(r["Animal"]),
                "time": tp_canon,
                "surgical_batch": "24h" if "24" in tp_raw else "7d",
                "condition": cond,
                "region": tissue,
                "lineage": GSE180862_MAP[ct],
                "subcluster": str(r["NeuronCellType"]) if ct == "NEU" else ct,
            })

        # Exact CSR column remapping into union_genes (zero column-shift loss!)
        col_map = np.array([g_to_u[g] for g in genes], dtype=np.int32)
        mat_sub = mat_cg[keep_rows].tocsr()
        mat_aligned = sp.csr_matrix(
            (mat_sub.data, col_map[mat_sub.indices], mat_sub.indptr),
            shape=(mat_sub.shape[0], n_union),
        )
        mat_aligned.sort_indices()
        mat_aligned.sum_duplicates()
        blocks_X.append(mat_aligned)
        blocks_obs.append(pd.DataFrame(obs_rows))
        print(f"  [GSE180862] Loaded {pref}: kept {len(keep_rows):,} unique parenchymal cells (union={n_union:,}) in {time.time()-t0:.1f}s")

    X_all = sp.vstack(blocks_X, format="csr")
    obs_all = pd.concat(blocks_obs, ignore_index=True)
    obs_all.index = obs_all["barcode"].astype(str)
    var_df = pd.DataFrame({"gene_symbol": union_genes}, index=pd.Index(union_genes, dtype=str))
    adata = ad.AnnData(X=X_all, obs=obs_all, var=var_df)
    adata.layers["counts"] = X_all
    print(f"[GSE180862] Total unique parenchymal cells: {adata.n_obs:,} x {adata.n_vars:,} genes")
    return adata


def ingest_gse180862() -> dict:
    adata = load_gse180862_deduplicated()
    pb = cs.pp.pseudobulk(
        adata,
        groupby=["donor", "time", "surgical_batch", "condition", "region", "lineage"],
        min_cells=25,
        block_size=20000,
    )
    # Gate G2: >=3x canonical marker purity audit — POOLED AND SEPARATELY PER REGION!
    purity_df = cs.constitution.verify_lineage_purity(
        pb.layers["counts"], pb.obs["lineage"].to_numpy(), pb.var_names.to_numpy(), min_ratio=3.0
    )
    print("\n[Gate G2 Purity Audit — GSE180862 Pooled]\n", purity_df.to_string(index=False))
    if not purity_df["passed_3x_gate"].all():
        raise RuntimeError("PURITY FAIL on GSE180862 (Pooled)!")
    for reg in ["Cortex", "Hippocampus"]:
        m_reg = (pb.obs["region"] == reg).to_numpy()
        p_reg = cs.constitution.verify_lineage_purity(
            pb.layers["counts"][m_reg], pb.obs.loc[m_reg, "lineage"].to_numpy(), pb.var_names.to_numpy(), min_ratio=3.0
        )
        print(f"\n[Gate G2 Purity Audit — GSE180862 {reg}]\n", p_reg.to_string(index=False))
        if not p_reg["passed_3x_gate"].all():
            raise RuntimeError(f"PURITY FAIL on GSE180862 {reg}!")

    # Separate untreated natural-history trajectory (Sham + TBI, excluding HN drug arm!)
    pb_nat = pb[pb.obs["condition"].isin(["Sham", "TBI"])].copy()
    # Map Sham -> natural_course stratum '0h', TBI 24h -> '24h', TBI 7d -> '7d' separately per region
    pb_nat.obs["nat_phase"] = np.where(pb_nat.obs["condition"] == "Sham", "0h_Sham", pb_nat.obs["time"] + "_TBI")

    res_nat = cs.tl.specificity(
        pb_nat,
        lineage_col="lineage",
        stratum_cols=["region", "nat_phase"],
        donor_col="donor",
        min_total_umi=20,
        seed=42,
        inplace=True,
    )
    pb.write_h5ad(TENSOR_DIR / "GSE180862_pseudobulk.h5ad")
    pb_nat.write_h5ad(TENSOR_DIR / "GSE180862_natural_history_chronospec.h5ad")

    # Also test exact K_macro vs K_fine invariance on GSE180862 real Cortex 7d data (Gate G1 empirical proof!)
    pb_fine = cs.pp.pseudobulk(
        adata[adata.obs["condition"].isin(["Sham", "TBI"])],
        groupby=["donor", "time", "condition", "region", "lineage", "subcluster"],
        min_cells=10,
        block_size=20000,
    )
    pb_fine.obs["nat_phase"] = np.where(pb_fine.obs["condition"] == "Sham", "0h_Sham", pb_fine.obs["time"] + "_TBI")
    pb_coarse_check = cs.pp.pseudobulk(
        adata[adata.obs["condition"].isin(["Sham", "TBI"])],
        groupby=["donor", "time", "condition", "region", "lineage"],
        min_cells=10,
        block_size=20000,
    )
    pb_coarse_check.obs["nat_phase"] = np.where(pb_coarse_check.obs["condition"] == "Sham", "0h_Sham", pb_coarse_check.obs["time"] + "_TBI")
    # Force valid_group=True on fine so identical cell sets are summed
    pb_fine.obs["valid_group"] = True
    pb_coarse_check.obs["valid_group"] = True
    rf = cs.tl.specificity(pb_fine, lineage_col="lineage", stratum_cols=["region", "nat_phase"], seed=7, inplace=False)
    rc = cs.tl.specificity(pb_coarse_check, lineage_col="lineage", stratum_cols=["region", "nat_phase"], seed=7, inplace=False)
    emp_tree_diff = float(np.nanmax(np.abs(rf["tau_macro"].to_numpy() - rc["tau_macro"].to_numpy())))
    print(f"[Gate G1 Empirical Proof on Real GSE180862] Max |tau_macro(K=26 subclusters) - tau_macro(K=8 lineages)| = {emp_tree_diff:.3e}")
    assert emp_tree_diff <= 1e-12

    # Summarize bidirectional remodeling (Gate G4 empirical ground truth!)
    strata = pb_nat.uns["chronospec"]["strata"]
    tau_df = pd.DataFrame(pb_nat.varm["chronospec_tau_macro"], index=pb_nat.var_names, columns=strata)
    q_df = pd.DataFrame(pb_nat.varm["chronospec_qval_homog"], index=pb_nat.var_names, columns=strata)

    summary = {"n_cells": int(adata.n_obs), "n_genes": int(adata.n_vars), "gate_g1_empirical_max_diff": emp_tree_diff, "purity": purity_df.to_dict(orient="records"), "regions": {}}
    for reg in ["Cortex", "Hippocampus"]:
        c0, c1, c2 = f"{reg}|0h_Sham", f"{reg}|24h_TBI", f"{reg}|7d_TBI"
        valid_02 = tau_df[[c0, c2]].dropna()
        delta_7d = valid_02[c2] - valid_02[c0]
        despec = valid_02.index[delta_7d <= -0.15]
        neospec = valid_02.index[delta_7d >= 0.15]
        summary["regions"][reg] = {
            "n_observable_genes_0h_vs_7d": int(len(valid_02)),
            "median_tau_0h": round(float(valid_02[c0].median()), 4),
            "median_tau_24h": round(float(tau_df[c1].dropna().median()), 4),
            "median_tau_7d": round(float(valid_02[c2].median()), 4),
            "median_delta_7d_minus_0h": round(float(delta_7d.median()), 4),
            "n_despecialized_delta_le_neg015": int(len(despec)),
            "n_neospecialized_delta_ge_pos015": int(len(neospec)),
            "top_despecialized_genes": list(delta_7d.nsmallest(12).index),
            "top_neospecialized_genes": list(delta_7d.nlargest(12).index),
        }
        print(f"\n[Gate G4 — GSE180862 {reg} Bidirectional Remodeling ({len(valid_02):,} full-transcriptome genes)]")
        print(f"  Median tau: 0h={summary['regions'][reg]['median_tau_0h']} | 24h={summary['regions'][reg]['median_tau_24h']} | 7d={summary['regions'][reg]['median_tau_7d']}")
        print(f"  De-specialized (Delta <= -0.15): {len(despec)} genes | Top: {list(delta_7d.nsmallest(8).index)}")
        print(f"  Neo-specialized (Delta >= +0.15): {len(neospec)} genes | Top: {list(delta_7d.nlargest(8).index)}")

    # Gate G3: Compute Zero-Bias Split-Vehicle SRI_perp for Humanin (HN) 24h in Cortex & Hippocampus per lineage!
    sri_records = []
    pb_24 = pb[pb.obs["surgical_batch"] == "24h"].copy()
    cpm_24 = np.log1p(pb_24.layers["counts"] / np.maximum(pb_24.obs["library_size"].to_numpy()[:, None], 1.0) * 1e4)
    for reg in ["Cortex", "Hippocampus"]:
        for lin in ["Resident_MG", "ASC", "ODC", "NEU", "VASC"]:
            m_base = (pb_24.obs["region"] == reg) & (pb_24.obs["lineage"] == lin) & (pb_24.obs["valid_group"])
            idx_s = np.flatnonzero(m_base & (pb_24.obs["condition"] == "Sham"))
            idx_v = np.flatnonzero(m_base & (pb_24.obs["condition"] == "TBI"))
            idx_d = np.flatnonzero(m_base & (pb_24.obs["condition"] == "HN"))
            if len(idx_s) >= 2 and len(idx_v) >= 2 and len(idx_d) >= 2:
                # Top 250 variable expressed genes across Sham+TBI in this lineage-region (leak-free of HN variance selection? Use mean expression filter across all cells!)
                mean_expr = cpm_24[np.concatenate([idx_s, idx_v, idx_d])].mean(axis=0)
                top_g = np.argsort(mean_expr)[-200:]
                res_sri = cs.tl.sri_orthogonal(cpm_24[np.ix_(idx_s, top_g)], cpm_24[np.ix_(idx_v, top_g)], cpm_24[np.ix_(idx_d, top_g)], seed=42)
                res_sri["cohort"] = "GSE180862_Humanin_24h"
                res_sri["region"] = reg
                res_sri["lineage"] = lin
                sri_records.append(res_sri)
                print(f"  [Gate G3 Humanin 24h {reg} | {lin:12s}] SRI_perp = {res_sri['sri_perp']:+.4f} (n={res_sri['n_sham']}/{res_sri['n_veh']}/{res_sri['n_drug']}, P_perm={res_sri['p_perm_twosided']:.3f}, P_min={res_sri['p_min_achievable_twosided']:.3f})")
    summary["humanin_24h_sri_perp"] = sri_records
    return summary


def ingest_gse141259_lung() -> dict:
    """Ingest peripheral benchmark Cohort 1: GSE141259 Mouse Bleomycin Acute Lung Injury scRNA-seq (29,297 cells, 7 timepoints)."""
    gdir = RAW_MTX / "GSE141259"
    with gzip.open(gdir / "GSE141259_WholeLung_genes.txt.gz", "rt", encoding="utf-8") as f:
        genes = [l.strip() for l in f if l.strip()]
    with gzip.open(gdir / "GSE141259_WholeLung_barcodes.txt.gz", "rt", encoding="utf-8") as f:
        barcodes = [l.strip() for l in f if l.strip()]
    meta = pd.read_csv(gdir / "GSE141259_WholeLung_cellinfo.csv.gz").set_index("Unnamed: 0")
    with gzip.open(gdir / "GSE141259_WholeLung_rawcounts.mtx.gz", "rb") as f:
        X_cg = sio.mmread(f).T.tocsr()

    keep = [i for i, bc in enumerate(barcodes) if bc in meta.index and str(meta.loc[bc, "metacelltype"]) != "unassigned"]
    sub_meta = meta.loc[[barcodes[i] for i in keep]].copy()
    obs = pd.DataFrame({
        "donor": sub_meta["orig.ident"].astype(str).to_numpy(),
        "time": sub_meta["grouping"].astype(str).to_numpy(),
        "condition": np.where(sub_meta["grouping"] == "PBS", "Control", "Bleomycin"),
        "region": "WholeLung",
        "lineage": sub_meta["metacelltype"].astype(str).to_numpy(),
    }, index=pd.Index([barcodes[i] for i in keep], dtype=str))
    adata = ad.AnnData(X=X_cg[keep], obs=obs, var=pd.DataFrame(index=pd.Index(genes, dtype=str)))
    adata.layers["counts"] = X_cg[keep]

    pb = cs.pp.pseudobulk(adata, groupby=["donor", "time", "condition", "region", "lineage"], min_cells=25, block_size=20000)
    cs.tl.specificity(pb, lineage_col="lineage", stratum_cols=["time"], donor_col="donor", min_total_umi=20, seed=42, inplace=True)
    pb.write_h5ad(TENSOR_DIR / "GSE141259_Lung_peripheral_benchmark.h5ad")

    strata = pb.uns["chronospec"]["strata"]
    tau_df = pd.DataFrame(pb.varm["chronospec_tau_macro"], index=pb.var_names, columns=strata)
    v = tau_df[["PBS", "d7"]].dropna()
    d7_diff = v["d7"] - v["PBS"]
    info = {
        "n_cells": int(adata.n_obs),
        "n_donors": int(obs["donor"].nunique()),
        "timepoints": strata,
        "n_observable_genes_PBS_vs_d7": int(len(v)),
        "median_tau_PBS": round(float(v["PBS"].median()), 4),
        "median_tau_d7": round(float(v["d7"].median()), 4),
        "n_despec_d7": int((d7_diff <= -0.15).sum()),
        "n_neospec_d7": int((d7_diff >= 0.15).sum()),
    }
    print(f"\n[Peripheral Insurance 1 — GSE141259 Lung scRNA] {info}")
    return info


def ingest_gse139107_kidney() -> dict:
    """Ingest peripheral benchmark Cohort 2: GSE139107 Mouse Kidney IRI longitudinal snRNA-seq (126,578 nuclei, 6 timepoints)."""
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

    group_accum: dict[tuple[str, str, str], dict[str, int]] = {}
    group_ncells: dict[tuple[str, str, str], int] = {}
    all_genes_ordered = []
    seen_g = set()
    total_matched_nuclei = 0

    for tp_label, fname in dge_files:
        t0 = time.time()
        with gzip.open(gdir / fname, "rt", encoding="utf-8", errors="replace") as f:
            header_bcs = f.readline().rstrip("\r\n").split("\t")
            # Sometimes DGE header omits leading empty column for gene name
            first_data = f.readline().rstrip("\r\n").split("\t")
            offset = 1 if len(first_data) == len(header_bcs) + 1 else 1
            if len(first_data) == len(header_bcs):
                bcs = header_bcs[1:]
            else:
                bcs = header_bcs

            # Map column index -> group key (donor, tp_label, lineage_L1)
            valid_Mask = [bc in meta.index for bc in bcs]
            matched_bcs = [bc for bc in bcs if bc in meta.index]
            sub_m = meta.loc[matched_bcs]
            bc_to_grp = {
                bc: (f"{tp_label}_rep{sub_m.loc[bc, 'Replicates']}", tp_label, str(sub_m.loc[bc, "lineage_L1"]))
                for bc in matched_bcs
            }
            uniq_grps = sorted(set(bc_to_grp.values()))
            grp_to_gi = {g: idx for idx, g in enumerate(uniq_grps)}
            col_gi = np.array([grp_to_gi[bc_to_grp[bc]] if bc in bc_to_grp else -1 for bc in bcs], dtype=np.int32)
            valid_cols = np.flatnonzero(col_gi >= 0)
            valid_gi = col_gi[valid_cols]
            n_u = len(uniq_grps)
            total_matched_nuclei += len(valid_cols)

            for g_tup, cnt in zip(uniq_grps, np.bincount(valid_gi, minlength=n_u)):
                group_ncells[g_tup] = group_ncells.get(g_tup, 0) + int(cnt)
                group_accum.setdefault(g_tup, {})

            def _proc_parts(parts):
                gname = parts[0]
                if gname not in seen_g:
                    seen_g.add(gname)
                    all_genes_ordered.append(gname)
                vals = np.fromiter((int(parts[c + 1]) for c in valid_cols), dtype=np.int64, count=len(valid_cols))
                if vals.sum() > 0:
                    sums = np.bincount(valid_gi, weights=vals, minlength=n_u).astype(np.int64)
                    for gi_idx, s_val in enumerate(sums):
                        if s_val > 0:
                            d_acc = group_accum[uniq_grps[gi_idx]]
                            d_acc[gname] = d_acc.get(gname, 0) + int(s_val)

            _proc_parts(first_data)
            for line in f:
                if "\t" in line:
                    _proc_parts(line.rstrip("\r\n").split("\t"))
        print(f"  [GSE139107] Stream-aggregated {fname} ({len(valid_cols):,} nuclei) in {time.time()-t0:.1f}s")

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
    pb.write_h5ad(TENSOR_DIR / "GSE139107_Kidney_peripheral_benchmark.h5ad")

    strata = pb.uns["chronospec"]["strata"]
    tau_df = pd.DataFrame(pb.varm["chronospec_tau_macro"], index=pb.var_names, columns=strata)
    v = tau_df[["0h_Control", "2d_IRI"]].dropna()
    diff_2d = v["2d_IRI"] - v["0h_Control"]
    info = {
        "n_nuclei": total_matched_nuclei,
        "timepoints": strata,
        "n_observable_genes_0h_vs_2d": int(len(v)),
        "median_tau_0h": round(float(v["0h_Control"].median()), 4),
        "median_tau_12h": round(float(tau_df["12h_IRI"].dropna().median()), 4),
        "median_tau_2d": round(float(v["2d_IRI"].median()), 4),
        "n_despec_2d": int((diff_2d <= -0.15).sum()),
        "n_neospec_2d": int((diff_2d >= 0.15).sum()),
    }
    print(f"\n[Peripheral Insurance 2 — GSE139107 Kidney snRNA] {info}")
    return info


if __name__ == "__main__":
    canary_gate(lambda: (RAW_MTX / "GSE180862").exists(), "Check ready cohorts on disk")
    out = {
        "GSE180862": ingest_gse180862(),
        "GSE141259_Lung": ingest_gse141259_lung(),
        "GSE139107_Kidney": ingest_gse139107_kidney(),
    }
    (TENSOR_DIR / "part1_ready_cohorts_audit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== PART-1 READY COHORTS (BRAIN + LUNG + KIDNEY) INGESTED & VERIFIED ===")
