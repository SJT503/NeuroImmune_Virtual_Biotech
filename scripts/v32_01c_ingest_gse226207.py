from gate import gate, canary_gate
import gzip
import glob
import json
import tarfile
import time
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy import io as sio
import scipy.sparse as sp

import chronospec as cs
from v32_01b_ingest_gse247339 import classify_cells_9lineage

ROOT = Path(__file__).resolve().parents[1]
TAR_PATH = ROOT / "data" / "raw_geo_mtx" / "GSE226207" / "GSE226207_RAW.tar"
RAW_GEO = ROOT / "data" / "raw_geo"
TENSOR_DIR = ROOT / "data" / "stage0_tensors"


def load_gse226207_gsm_map() -> dict[str, dict]:
    gsm_map = {}
    for p in sorted(glob.glob(str(RAW_GEO / "GSE226207*series_matrix.txt.gz"))):
        acc, tit, chars = [], [], []
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("!Sample_geo_accession\t"):
                    acc = [x.strip('"') for x in line.rstrip().split("\t")[1:]]
                elif line.startswith("!Sample_title\t"):
                    tit = [x.strip('"') for x in line.rstrip().split("\t")[1:]]
                elif line.startswith("!Sample_characteristics_ch1\t"):
                    chars.append([x.strip('"') for x in line.rstrip().split("\t")[1:]])
        for i, gsm in enumerate(acc):
            t_s = tit[i]
            c_s = "; ".join(c[i] for c in chars if i < len(c))
            if "Intact" in t_s:
                tp, cond = "0h", "Intact"
            elif "3dpi" in t_s:
                tp = "3d"
                cond = "INH" if "INH" in t_s else "SWI_CTRL"
            elif "5dpi" in t_s:
                tp = "5d"
                cond = "INH" if "INH" in t_s else "SWI_CTRL"
            else:
                raise ValueError(f"Unknown GSE226207 title: {t_s}")
            dmso_batch = "2d_regimen" if "2days" in c_s else ("4d_regimen" if "4days" in c_s else "untreated")
            gsm_map[gsm] = {
                "gsm": gsm,
                "title": t_s,
                "donor": f"{gsm}_{t_s.replace(', ', '_').replace(' ', '')}",
                "region": "Cortex_SWI",
                "time": tp,
                "condition": cond,
                "regimen_batch": dmso_batch,
            }
    assert len(gsm_map) == 15, f"Expected 15 GSMs for GSE226207, got {len(gsm_map)}"
    return gsm_map


def main():
    canary_gate(lambda: TAR_PATH.exists(), "Verify GSE226207_RAW.tar exists")
    t0 = time.time()
    gsm_map = load_gse226207_gsm_map()

    group_rows: list[np.ndarray] = []
    obs_records: list[dict] = []
    ref_genes: list[str] | None = None
    g_to_ref: dict[str, int] = {}
    total_raw_droplets = 0
    total_qc_cells = 0
    total_parenchymal = 0

    with tarfile.open(TAR_PATH, "r") as tf:
        mtx_names = sorted(n for n in tf.getnames() if n.endswith("_matrix.mtx.gz"))
        assert len(mtx_names) == 15, f"Expected 15 matrices, got {len(mtx_names)}"

        for i_m, mtx_name in enumerate(mtx_names, 1):
            pref = mtx_name[: -len("_matrix.mtx.gz")]
            gsm = pref.split("_")[0]
            meta = gsm_map[gsm]
            # Note: 10x v3 features.tsv.gz has 3 columns: EnsemblID \t GeneSymbol \t 'Gene Expression'
            with gzip.open(tf.extractfile(f"{pref}_features.tsv.gz"), "rt", encoding="utf-8") as gf:
                genes = [l.strip().split("\t")[1] for l in gf if l.strip()]

            X_gc = sio.mmread(gzip.open(tf.extractfile(mtx_name), "rb")).tocsr()
            total_raw_droplets += int(X_gc.shape[1])

            if len(set(genes)) < len(genes):
                uniq_g, inv_g = np.unique(genes, return_inverse=True)
                G_col = sp.csr_matrix(
                    (np.ones(len(genes), dtype=np.int64), (inv_g, np.arange(len(genes)))),
                    shape=(len(uniq_g), len(genes)),
                )
                X_gc = (G_col @ X_gc).tocsr()
                genes = uniq_g.tolist()

            if ref_genes is None:
                ref_genes = list(genes)
                g_to_ref = {g: idx for idx, g in enumerate(ref_genes)}
            elif genes != ref_genes:
                for g in genes:
                    if g not in g_to_ref:
                        g_to_ref[g] = len(ref_genes)
                        ref_genes.append(g)

            X_cg = X_gc.T.tocsr()
            Xk, assigned = classify_cells_9lineage(X_cg, genes, max_mt=0.15)
            total_qc_cells += int(Xk.shape[0])

            col_map = np.array([g_to_ref[g] for g in genes], dtype=np.int64)
            for lin in cs.constitution.CNS_LEVEL1_LINEAGES:
                mask_l = assigned == lin
                n_c = int(mask_l.sum())
                if n_c == 0:
                    continue
                total_parenchymal += n_c
                sums_local = np.asarray(Xk[mask_l].sum(axis=0)).ravel().astype(np.int64)
                vec = np.zeros(len(ref_genes), dtype=np.int64)
                vec[col_map] = sums_local
                group_rows.append(vec)
                obs_records.append({
                    **meta,
                    "lineage": lin,
                    "n_cells": n_c,
                    "library_size": int(vec.sum()),
                    "valid_group": bool(n_c >= 20 and vec.sum() > 0),
                })
            if i_m % 5 == 0 or i_m == 15:
                print(f"  [GSE226207] Streamed {i_m}/15 GSMs ({total_parenchymal:,} parenchymal cells)", flush=True)

    n_tot_genes = len(ref_genes)
    X_pb = np.zeros((len(group_rows), n_tot_genes), dtype=np.int64)
    for r_i, v in enumerate(group_rows):
        X_pb[r_i, : len(v)] = v

    obs_df = pd.DataFrame(obs_records, index=[f"g226_{i:04d}" for i in range(len(obs_records))])
    pb = ad.AnnData(X=X_pb.astype(float), obs=obs_df, var=pd.DataFrame(index=pd.Index(ref_genes, dtype=str)))
    pb.layers["counts"] = X_pb

    purity_df = cs.constitution.verify_lineage_purity(X_pb, obs_df["lineage"].to_numpy(), pb.var_names.to_numpy(), min_ratio=3.0)
    print("\n[Gate G2 Purity Audit — GSE226207 (15 GSMs SWI scRNA)]\n", purity_df.to_string(index=False), flush=True)
    assert purity_df["passed_3x_gate"].all(), "PURITY FAIL on GSE226207!"

    pb_nat = pb[pb.obs["condition"].isin(["Intact", "SWI_CTRL"])].copy()
    pb_nat.obs["nat_phase"] = np.where(pb_nat.obs["condition"] == "Intact", "0h_Intact", pb_nat.obs["time"] + "_SWI")
    cs.tl.specificity(pb_nat, lineage_col="lineage", stratum_cols=["nat_phase"], donor_col="donor", min_total_umi=20, seed=42, inplace=True)

    pb.write_h5ad(TENSOR_DIR / "GSE226207_pseudobulk.h5ad", compression="gzip")
    pb_nat.write_h5ad(TENSOR_DIR / "GSE226207_natural_history_chronospec.h5ad", compression="gzip")

    # Gate G3: Zero-Bias Split-Vehicle SRI_perp for INH at 3dpi and 5dpi
    cpm = np.log1p(X_pb.astype(float) / np.maximum(obs_df["library_size"].to_numpy()[:, None], 1.0) * 1e4)
    sri_records = []
    for tp in ["3d", "5d"]:
        for lin in ["Resident_MG", "Infiltrating_MonoMac", "ASC", "ODC", "OPC", "NEU", "VASC"]:
            m_lin = (obs_df["lineage"] == lin) & (obs_df["valid_group"])
            idx_s = np.flatnonzero(m_lin & (obs_df["condition"] == "Intact"))
            idx_v = np.flatnonzero(m_lin & (obs_df["time"] == tp) & (obs_df["condition"] == "SWI_CTRL"))
            idx_d = np.flatnonzero(m_lin & (obs_df["time"] == tp) & (obs_df["condition"] == "INH"))
            if len(idx_s) >= 2 and len(idx_v) >= 2 and len(idx_d) >= 2:
                top_g = np.argsort(cpm[idx_s].mean(axis=0))[-200:]
                res = cs.tl.sri_orthogonal(cpm[np.ix_(idx_s, top_g)], cpm[np.ix_(idx_v, top_g)], cpm[np.ix_(idx_d, top_g)], seed=42)
                res.update({"cohort": f"GSE226207_INH_{tp}", "region": "Cortex_SWI", "time": tp, "lineage": lin})
                sri_records.append(res)

    strata = list(pb_nat.uns["chronospec"]["strata"])
    tau_df = pd.DataFrame(pb_nat.varm["chronospec_tau_macro"], index=pb_nat.var_names, columns=strata)
    v05 = tau_df[["0h_Intact", "5d_SWI"]].dropna()
    d5 = v05["5d_SWI"] - v05["0h_Intact"]
    audit = {
        "n_gsms": 15,
        "total_raw_droplets": total_raw_droplets,
        "total_qc_cells": total_qc_cells,
        "total_parenchymal_cells": total_parenchymal,
        "n_genes": n_tot_genes,
        "purity": purity_df.to_dict(orient="records"),
        "median_tau_trajectory": {s: round(float(tau_df[s].dropna().median()), 4) for s in strata},
        "n_observable_0h_vs_5d": int(len(v05)),
        "n_despec_5d": int((d5 <= -0.15).sum()),
        "n_neospec_5d": int((d5 >= 0.15).sum()),
        "inh_sri_perp": sri_records,
        "wall_sec": round(time.time() - t0, 2),
    }
    (TENSOR_DIR / "gse226207_swi_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== GSE226207 (15 GSMs SWI scRNA) COMPLETE IN {audit['wall_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
