"""Chunked O(nnz) sparse CSR pseudobulk aggregation for scverse AnnData objects."""

from __future__ import annotations

import hashlib
from typing import Optional, Sequence
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


def pseudobulk(
    adata: ad.AnnData,
    groupby: Sequence[str] = ("donor", "time", "condition", "region", "lineage"),
    layer: Optional[str] = "counts",
    min_cells: int = 40,
    block_size: int = 20000,
) -> ad.AnnData:
    """Aggregate single-cell raw UMI counts into a group-by-gene AnnData in O(nnz(X) + N).

    Processes cells in streaming blocks (`block_size`) with `int64` accumulators.
    For diagnostics, `valid_group` marks subgroups with `n_cells >= min_cells`
    and positive library size. All groups are retained. `tl.specificity` sums
    counts, cells and library sizes at `lineage_col` before applying the
    stratum-wide macro-lineage threshold. Splitting subclusters therefore
    preserves macro specificity when the additive totals are unchanged.
    """
    missing_cols = [c for c in groupby if c not in adata.obs.columns]
    if missing_cols:
        raise KeyError(f"Missing groupby columns in adata.obs: {missing_cols}")

    if layer is not None and layer in adata.layers:
        X = adata.layers[layer]
    else:
        X = adata.X

    n_cells, n_genes = adata.shape
    obs_sub = adata.obs[list(groupby)].copy()
    for c in groupby:
        obs_sub[c] = obs_sub[c].astype(str)

    # Factorize unique group tuples deterministically
    group_keys = obs_sub.apply(lambda row: "||".join(row.values), axis=1)
    unique_keys, inv_idx = np.unique(group_keys.to_numpy(), return_inverse=True)
    n_groups = len(unique_keys)

    cell_counts = np.bincount(inv_idx, minlength=n_groups).astype(np.int64)
    agg_counts = np.zeros((n_groups, n_genes), dtype=np.int64)

    # Stream in chunks of block_size to prevent full-matrix CSR duplication
    for start in range(0, n_cells, block_size):
        end = min(start + block_size, n_cells)
        b_len = end - start
        b_inv = inv_idx[start:end]
        M_block = sp.csr_matrix(
            (np.ones(b_len, dtype=np.int64), (np.arange(b_len, dtype=np.int64), b_inv)),
            shape=(b_len, n_groups),
        )
        X_block = X[start:end]
        if not sp.issparse(X_block):
            X_block = sp.csr_matrix(X_block)
        else:
            X_block = X_block.tocsr()
        # Cast block data safely to int64 integer counts
        if not np.issubdtype(X_block.dtype, np.integer):
            X_block = X_block.astype(np.int64)
        P_block = (M_block.T @ X_block).toarray()
        agg_counts += P_block

    # Build group metadata table
    records = []
    for g_idx, uk in enumerate(unique_keys):
        parts = uk.split("||")
        rec = {col: val for col, val in zip(groupby, parts)}
        rec["n_cells"] = int(cell_counts[g_idx])
        rec["library_size"] = int(agg_counts[g_idx].sum())
        rec["valid_group"] = bool(cell_counts[g_idx] >= min_cells and rec["library_size"] > 0)
        records.append(rec)

    pb_obs = pd.DataFrame(records, index=[f"grp_{i:05d}" for i in range(n_groups)])
    pb_var = adata.var.copy()

    pb = ad.AnnData(
        X=agg_counts.astype(np.float64),
        obs=pb_obs,
        var=pb_var,
    )
    pb.layers["counts"] = agg_counts
    digest = hashlib.sha256(agg_counts.tobytes()).hexdigest()[:16]
    pb.uns["chronospec"] = {
        "version": "0.4.0",
        "groupby": list(groupby),
        "min_cells": int(min_cells),
        "block_size": int(block_size),
        "n_input_cells": int(n_cells),
        "counts_sha256_prefix": digest,
    }
    return pb


EXTENDED_CNS_MARKERS = {
    "Resident_MG": ("HEXB", "TMEM119", "P2RY12", "SALL1", "CSF1R", "CX3CR1", "C1QA", "C1QB", "CTSS"),
    "Infiltrating_MonoMac": ("CCR2", "LY6C2", "CHIL3", "MRC1", "PLAC8", "MS4A7", "CD163", "F13A1", "LYZ2"),
    "Neutrophils": ("S100A8", "S100A9", "LY6G", "CSF3R", "RETNLG", "MMP9", "CXCR2"),
    "ASC": ("AQP4", "ALDH1L1", "SLC1A2", "SLC1A3", "GJA1", "GFAP", "SOX9", "AGT", "FGFR3"),
    "ODC": ("MOG", "PLP1", "MBP", "MAG", "MOBP", "CLDN11", "OPALIN", "CNP"),
    "OPC": ("PDGFRA", "CSPG4", "VCAN", "SOX10", "PTPRZ1", "GPR17", "NEU4"),
    "NEU": ("SNAP25", "SYT1", "RBFOX3", "SLC17A7", "GAD1", "GAD2", "STMN2", "CAMK2A", "GRIN2B", "MEG3"),
    "VASC": ("CLDN5", "FLT1", "PECAM1", "PDGFRB", "ACTA2", "RGS5", "LY6C1", "DCN", "COL1A2"),
    "EPEN": ("FOXJ1", "DNAH5", "CCDC153", "RARRES2", "TMEM212", "CFAP126"),
    "CPE_Ambient": ("TTR", "FOLR1", "PRLR", "KL", "KCNJ13"),
}


def assign_cns_lineages(
    X_cg: sp.spmatrix,
    gene_symbols: Sequence[str],
    *,
    min_umi: int = 300,
    min_genes: int = 200,
    max_mt_frac: float = 0.15,
    min_z: float = 0.45,
    min_margin: float = 0.20,
    cpe_umi_cap: float = 0.08,
):
    """Deterministic zero-tuning 9-lineage CNS Level-1 classifier with CPE ambient stripping."""
    X_csr = X_cg.tocsr() if not sp.isspmatrix_csr(X_cg) else X_cg
    n_umi = np.asarray(X_csr.sum(axis=1)).ravel()
    n_gene = np.diff(X_csr.indptr)
    mt_idx = [i for i, g in enumerate(gene_symbols) if g.upper().startswith("MT-")]
    mt_umi = np.asarray(X_csr[:, mt_idx].sum(axis=1)).ravel() if mt_idx else np.zeros_like(n_umi)
    mt_pct = mt_umi / np.maximum(n_umi, 1)
    upper_umi = np.quantile(n_umi, 0.99) if len(n_umi) > 50 else np.inf
    keep = (n_umi >= min_umi) & (n_gene >= min_genes) & (mt_pct <= max_mt_frac) & (n_umi <= upper_umi)
    Xk = X_csr[keep]
    uk = n_umi[keep]
    if Xk.shape[0] == 0:
        return Xk, np.array([], dtype=object), keep

    g2i = {g.upper(): i for i, g in enumerate(gene_symbols)}
    lins = list(EXTENDED_CNS_MARKERS.keys())
    scores = np.zeros((Xk.shape[0], len(lins)), dtype=np.float32)
    raw_hits = np.zeros((Xk.shape[0], len(lins)), dtype=np.int32)
    for li, lin in enumerate(lins):
        idxs = [g2i[m] for m in EXTENDED_CNS_MARKERS[lin] if m in g2i]
        if not idxs:
            continue
        sub = Xk[:, idxs].toarray().astype(np.float32)
        raw_hits[:, li] = (sub > 0).sum(axis=1)
        cp10k = np.log1p(sub / uk[:, None] * 1e4)
        mu = cp10k.mean(axis=0, keepdims=True)
        sd = np.maximum(cp10k.std(axis=0, keepdims=True), 0.25)
        z = np.clip((cp10k - mu) / sd, -2.0, 8.0)
        scores[:, li] = z.mean(axis=1)

    order = np.argsort(scores, axis=1)
    best_i, sec_i = order[:, -1], order[:, -2]
    best_s = scores[np.arange(Xk.shape[0]), best_i]
    sec_s = scores[np.arange(Xk.shape[0]), sec_i]
    best_hits = raw_hits[np.arange(Xk.shape[0]), best_i]

    cpe_idx = [g2i[m] for m in ("TTR", "FOLR1") if m in g2i]
    cpe_frac = np.asarray(Xk[:, cpe_idx].sum(axis=1)).ravel() / uk if cpe_idx else np.zeros_like(uk)

    assigned = np.array(["Unresolved"] * Xk.shape[0], dtype=object)
    valid_call = (best_s >= min_z) & ((best_s - sec_s) >= min_margin) & (best_hits >= 1)
    for ci in np.flatnonzero(valid_call):
        assigned[ci] = lins[best_i[ci]]
    assigned[cpe_frac > cpe_umi_cap] = "CPE_Ambient"
    return Xk, assigned, keep
