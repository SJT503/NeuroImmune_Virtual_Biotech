from gate import gate, canary_gate
import gzip
import json
import re
import tarfile
import time
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy import io as sio

import chronospec as cs

ROOT = Path(__file__).resolve().parents[1]
TAR_PATH = ROOT / "data" / "raw_geo_mtx" / "GSE247339" / "GSE247339_RAW.tar"
TENSOR_DIR = ROOT / "data" / "stage0_tensors"

EXTENDED_MARKERS = {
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


def parse_gse247339_prefix(prefix: str) -> dict:
    """Parse exact (gsm, region, time, condition, rep) from raw Drop-seq pipeline filename prefix.

    Fixes TWO upstream GEO hazards verified in Stage-0 Explore:
      1. Legacy regex `'7' in 'GSM7887...'` swallowing all 17 `21d` GSMs (`GSM7887401..7417`) into `7d`.
      2. Transposed GEO web-form titles on `GSM7887403/407` (true Hippocampus: `Ttr > 103,000 CPM`,
         `C1ql2 > 12 CPM`) vs `GSM7887410/412` (true Cortex: `Ttr < 90 CPM`, `Rorb > 45 CPM`) and
         `GSM7887414_Hipp21d.T4.TBI1` (true T4 treatment arm).
    """
    gsm, tag = prefix.split("_", 1)
    tl = tag.lower()
    if tl.startswith("c24"):
        region, tp = "Cortex", "24h"
    elif tl.startswith("c7"):
        region, tp = "Cortex", "7d"
    elif tl.startswith("h24"):
        region, tp = "Hippocampus", "24h"
    elif tl.startswith("h7"):
        region, tp = "Hippocampus", "7d"
    elif tl.startswith("cortex21d"):
        region, tp = "Cortex", "21d"
    elif tl.startswith("hipp21d"):
        region, tp = "Hippocampus", "21d"
    else:
        raise ValueError(f"Unrecognized GSE247339 tag: {prefix}")

    if "sham" in tl:
        cond = "Sham"
    elif "t4" in tl:
        cond = "T4"
    elif "veh" in tl:
        cond = "TBI"
    else:
        raise ValueError(f"Unrecognized GSE247339 treatment: {prefix}")

    m_rep = re.search(r"(\d+)$", tag)
    rep = m_rep.group(1) if m_rep else "1"
    return {
        "gsm": gsm,
        "raw_prefix": prefix,
        "donor": f"{gsm}_{region}_{tp}_{cond}_rep{rep}",
        "region": region,
        "time": tp,
        "condition": cond,
        "rep": rep,
    }


def classify_cells_9lineage(X_cg, genes: list[str], max_mt: float = 0.15):
    n_umi = np.asarray(X_cg.sum(axis=1)).ravel()
    n_gene = np.diff(X_cg.indptr)
    mt_idx = [i for i, g in enumerate(genes) if g.upper().startswith("MT-")]
    mt_umi = np.asarray(X_cg[:, mt_idx].sum(axis=1)).ravel() if mt_idx else np.zeros_like(n_umi)
    mt_pct = mt_umi / np.maximum(n_umi, 1)
    upper_umi = np.quantile(n_umi, 0.99) if len(n_umi) > 50 else np.inf
    keep = (n_umi >= 300) & (n_gene >= 200) & (mt_pct <= max_mt) & (n_umi <= upper_umi)
    Xk = X_cg[keep]
    uk = n_umi[keep]
    if Xk.shape[0] == 0:
        return Xk, np.array([], dtype=object)

    g2i = {g.upper(): i for i, g in enumerate(genes)}
    lins = list(EXTENDED_MARKERS.keys())
    scores = np.zeros((Xk.shape[0], len(lins)), dtype=np.float32)
    raw_hits = np.zeros((Xk.shape[0], len(lins)), dtype=np.int32)
    for li, lin in enumerate(lins):
        idxs = [g2i[m] for m in EXTENDED_MARKERS[lin] if m in g2i]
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
    best_i = order[:, -1]
    sec_i = order[:, -2]
    best_s = scores[np.arange(Xk.shape[0]), best_i]
    sec_s = scores[np.arange(Xk.shape[0]), sec_i]
    best_hits = raw_hits[np.arange(Xk.shape[0]), best_i]

    cpe_idx = [g2i[m] for m in ("TTR", "FOLR1") if m in g2i]
    cpe_frac = np.asarray(Xk[:, cpe_idx].sum(axis=1)).ravel() / uk if cpe_idx else np.zeros_like(uk)

    assigned = np.array(["Unresolved"] * Xk.shape[0], dtype=object)
    valid_call = (best_s >= 0.45) & ((best_s - sec_s) >= 0.20) & (best_hits >= 1)
    for ci in np.flatnonzero(valid_call):
        assigned[ci] = lins[best_i[ci]]
    assigned[cpe_frac > 0.08] = "CPE_Ambient"
    return Xk, assigned


def main():
    canary_gate(lambda: TAR_PATH.exists(), "Verify GSE247339_RAW.tar exists")
    t0 = time.time()

    group_rows: list[np.ndarray] = []
    obs_records: list[dict] = []
    anat_audit: list[dict] = []
    ref_genes: list[str] | None = None
    total_raw_droplets = 0
    total_qc_cells = 0
    total_parenchymal_cells = 0

    with tarfile.open(TAR_PATH, "r") as tf:
        mtx_names = sorted(n for n in tf.getnames() if n.endswith(".matrix.mtx.gz"))
        assert len(mtx_names) == 41, f"Expected 41 GSM matrices, got {len(mtx_names)}"

        for i_m, mtx_name in enumerate(mtx_names, 1):
            pref = mtx_name[: -len(".matrix.mtx.gz")]
            meta = parse_gse247339_prefix(pref)
            with gzip.open(tf.extractfile(f"{pref}.genes.tsv.gz"), "rt", encoding="utf-8") as gf:
                genes = [l.strip().split("\t")[-1] for l in gf if l.strip()]
            # Deduplicate duplicate gene symbols by summing rows if needed
            X_gc = sio.mmread(gzip.open(tf.extractfile(mtx_name), "rb")).tocsr()
            total_raw_droplets += int(X_gc.shape[1])

            if len(set(genes)) < len(genes):
                uniq_g, inv_g = np.unique(genes, return_inverse=True)
                M_g = sio.mmread  # unused
                import scipy.sparse as sp
                G_collapse = sp.csr_matrix(
                    (np.ones(len(genes), dtype=np.int64), (inv_g, np.arange(len(genes)))),
                    shape=(len(uniq_g), len(genes)),
                )
                X_gc = (G_collapse @ X_gc).tocsr()
                genes = uniq_g.tolist()

            if ref_genes is None:
                ref_genes = genes
                g_to_ref = {g: idx for idx, g in enumerate(ref_genes)}
            elif genes != ref_genes:
                # Expand ref_genes union if new genes appear
                for g in genes:
                    if g not in g_to_ref:
                        g_to_ref[g] = len(ref_genes)
                        ref_genes.append(g)

            # Record anatomical transcript verification (C1ql2/Ttr vs Rorb)
            g2local = {g: idx for idx, g in enumerate(genes)}
            tot_umi = max(float(X_gc.sum()), 1.0)
            anat_audit.append({
                "gsm": meta["gsm"],
                "raw_prefix": pref,
                "region": meta["region"],
                "time": meta["time"],
                "condition": meta["condition"],
                "C1ql2_cpm": round(float(X_gc[g2local["C1ql2"]].sum()) / tot_umi * 1e6, 2) if "C1ql2" in g2local else 0.0,
                "Rorb_cpm": round(float(X_gc[g2local["Rorb"]].sum()) / tot_umi * 1e6, 2) if "Rorb" in g2local else 0.0,
                "Ttr_cpm": round(float(X_gc[g2local["Ttr"]].sum()) / tot_umi * 1e6, 2) if "Ttr" in g2local else 0.0,
            })

            X_cg = X_gc.T.tocsr()
            Xk, assigned = classify_cells_9lineage(X_cg, genes, max_mt=0.15)
            total_qc_cells += int(Xk.shape[0])

            col_map = np.array([g_to_ref[g] for g in genes], dtype=np.int64)
            for lin in cs.constitution.CNS_LEVEL1_LINEAGES:
                mask_l = assigned == lin
                n_c = int(mask_l.sum())
                if n_c == 0:
                    continue
                total_parenchymal_cells += n_c
                sums_local = np.asarray(Xk[mask_l].sum(axis=0)).ravel().astype(np.int64)
                vec = np.zeros(len(ref_genes), dtype=np.int64)
                vec[col_map] = sums_local
                group_rows.append(vec)
                obs_records.append({
                    "gsm": meta["gsm"],
                    "donor": meta["donor"],
                    "region": meta["region"],
                    "time": meta["time"],
                    "condition": meta["condition"],
                    "lineage": lin,
                    "n_cells": n_c,
                    "library_size": int(vec.sum()),
                    "valid_group": bool(n_c >= 20 and vec.sum() > 0),
                })
            if i_m % 10 == 0 or i_m == 41:
                print(f"  [GSE247339] Streamed {i_m}/41 GSMs ({total_parenchymal_cells:,} parenchymal cells)", flush=True)

    # Pad earlier vectors if ref_genes grew
    n_tot_genes = len(ref_genes)
    X_pb = np.zeros((len(group_rows), n_tot_genes), dtype=np.int64)
    for r_i, v in enumerate(group_rows):
        X_pb[r_i, : len(v)] = v

    obs_df = pd.DataFrame(obs_records, index=[f"g247_{i:04d}" for i in range(len(obs_records))])
    pb = ad.AnnData(X=X_pb.astype(float), obs=obs_df, var=pd.DataFrame(index=pd.Index(ref_genes, dtype=str)))
    pb.layers["counts"] = X_pb

    # Gate G2: >=3x canonical marker purity check
    purity_df = cs.constitution.verify_lineage_purity(X_pb, obs_df["lineage"].to_numpy(), pb.var_names.to_numpy(), min_ratio=3.0)
    print("\n[Gate G2 Purity Audit — GSE247339 (41 GSMs, 24h/7d/21d restored)]\n", purity_df.to_string(index=False), flush=True)
    assert purity_df["passed_3x_gate"].all(), "PURITY FAIL on GSE247339!"

    # Assert Gate G2 21d restoration check!
    tp_counts = obs_df.groupby(["region", "time", "condition"])["gsm"].nunique().unstack(fill_value=0)
    print("\n[Gate G2 Sample Design Matrix — GSE247339 Unique GSM Mice]\n", tp_counts, flush=True)
    assert "21d" in obs_df["time"].values, "21d missing in GSE247339!"

    # Compute ChronoSpec NB-EB on untreated trajectory (21d Sham -> 24h TBI -> 7d TBI -> 21d TBI)
    pb_nat = pb[pb.obs["condition"].isin(["Sham", "TBI"])].copy()
    pb_nat.obs["nat_phase"] = np.where(pb_nat.obs["condition"] == "Sham", "0h_Sham21d", pb_nat.obs["time"] + "_TBI")
    cs.tl.specificity(pb_nat, lineage_col="lineage", stratum_cols=["region", "nat_phase"], donor_col="donor", min_total_umi=20, seed=42, inplace=True)

    pb.write_h5ad(TENSOR_DIR / "GSE247339_pseudobulk.h5ad", compression="gzip")
    pb_nat.write_h5ad(TENSOR_DIR / "GSE247339_natural_history_chronospec.h5ad", compression="gzip")

    # Gate G3: Compute Zero-Bias Split-Vehicle SRI_perp for T4 at 21d (exact matched Sham21d + Veh21d + T4_21d)
    # and at 7d / 24h anchored to region-matched Sham21d (plus reporting unanchored T4-TBI L2 shift for 24h/7d transparency!)
    cpm = np.log1p(X_pb.astype(float) / np.maximum(obs_df["library_size"].to_numpy()[:, None], 1.0) * 1e4)
    sri_records = []
    for reg in ["Cortex", "Hippocampus"]:
        for tp in ["21d", "7d", "24h"]:
            for lin in ["Resident_MG", "ASC", "ODC", "OPC", "NEU", "VASC"]:
                m_reg_lin = (obs_df["region"] == reg) & (obs_df["lineage"] == lin) & (obs_df["valid_group"])
                idx_s = np.flatnonzero(m_reg_lin & (obs_df["condition"] == "Sham"))  # 21d region-matched Sham
                idx_v = np.flatnonzero(m_reg_lin & (obs_df["time"] == tp) & (obs_df["condition"] == "TBI"))
                idx_d = np.flatnonzero(m_reg_lin & (obs_df["time"] == tp) & (obs_df["condition"] == "T4"))
                if len(idx_s) >= 2 and len(idx_v) >= 2 and len(idx_d) >= 2:
                    top_g = np.argsort(cpm[idx_s].mean(axis=0))[-200:]
                    res = cs.tl.sri_orthogonal(cpm[np.ix_(idx_s, top_g)], cpm[np.ix_(idx_v, top_g)], cpm[np.ix_(idx_d, top_g)], seed=42)
                    res.update({
                        "cohort": f"GSE247339_T4_{tp}",
                        "region": reg,
                        "time": tp,
                        "lineage": lin,
                        "sham_anchor": "matched_21d_batch" if tp == "21d" else "cross_batch_21d_sham_sensitivity",
                        "direct_t4_minus_veh_l2": round(float(np.linalg.norm(cpm[np.ix_(idx_d, top_g)].mean(0) - cpm[np.ix_(idx_v, top_g)].mean(0))), 4),
                    })
                    sri_records.append(res)

    strata = list(pb_nat.uns["chronospec"]["strata"])
    tau_df = pd.DataFrame(pb_nat.varm["chronospec_tau_macro"], index=pb_nat.var_names, columns=strata)
    reg_sum = {}
    for reg in ["Cortex", "Hippocampus"]:
        cols = [f"{reg}|0h_Sham21d", f"{reg}|24h_TBI", f"{reg}|7d_TBI", f"{reg}|21d_TBI"]
        reg_sum[reg] = {c.split("|")[1]: round(float(tau_df[c].dropna().median()), 4) for c in cols if c in tau_df}
        v21 = tau_df[[f"{reg}|0h_Sham21d", f"{reg}|21d_TBI"]].dropna()
        d21 = v21[f"{reg}|21d_TBI"] - v21[f"{reg}|0h_Sham21d"]
        reg_sum[reg]["n_observable_0h_vs_21d"] = int(len(v21))
        reg_sum[reg]["n_despec_21d"] = int((d21 <= -0.15).sum())
        reg_sum[reg]["n_neospec_21d"] = int((d21 >= 0.15).sum())

    audit = {
        "n_gsms": 41,
        "total_raw_droplets": total_raw_droplets,
        "total_qc_cells": total_qc_cells,
        "total_parenchymal_cells": total_parenchymal_cells,
        "n_genes": n_tot_genes,
        "purity": purity_df.to_dict(orient="records"),
        "anatomical_21d_audit": [r for r in anat_audit if r["time"] == "21d"],
        "regions_tau_trajectory": reg_sum,
        "t4_sri_perp": sri_records,
        "wall_sec": round(time.time() - t0, 2),
    }
    (TENSOR_DIR / "gse247339_restored_21d_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== GSE247339 (41 GSMs, 24h/7d/21d RESTORED) COMPLETE IN {audit['wall_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
