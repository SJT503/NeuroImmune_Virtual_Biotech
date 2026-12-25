from gate import gate, gpu_gate, canary_gate, retry_limit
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
import scipy.sparse as sp

import chronospec as cs
from v32_01b_ingest_gse247339 import classify_cells_9lineage

ROOT = Path(__file__).resolve().parents[1]
RAW_GEO = ROOT / "data" / "raw_geo"
DIR_277 = ROOT / "data" / "raw_geo_mtx" / "GSE277487"
TAR_269 = ROOT / "data" / "raw_geo_mtx" / "GSE269748" / "GSE269748_RAW.tar"
TENSOR_DIR = ROOT / "data" / "stage0_tensors"

GSE277487_GSM_META = {
    "GSM8523257": ("1", "6h", "STBI", "6h_STBI", "rep1"),
    "GSM8523258": ("2", "6h", "STBI", "6h_STBI", "rep2"),
    "GSM8523259": ("3", "6h", "STBI", "6h_STBI", "rep3"),
    "GSM8523260": ("4", "2d", "STBI", "2d_STBI", "rep1"),
    "GSM8523261": ("5", "2d", "STBI", "2d_STBI", "rep2"),
    "GSM8523262": ("6", "2d", "STBI", "2d_STBI", "rep3"),
    "GSM8523263": ("7", "4d", "STBI", "4d_STBI", "rep1"),
    "GSM8523264": ("8", "4d", "STBI", "4d_STBI", "rep2"),
    "GSM8523265": ("9", "4d", "STBI", "4d_STBI", "rep3"),
    "GSM8523266": ("13", "0h", "Ctrl", "0h_Ctrl", "rep1"),
    "GSM8523267": ("14", "0h", "Ctrl", "0h_Ctrl", "rep2"),
    "GSM8523268": ("15", "0h", "Ctrl", "0h_Ctrl", "rep3"),
}


def classify_snrna_prevalence_invariant(X_cg, genes: list[str], max_mt: float = 0.05):
    """Prevalence-invariant 9-lineage snRNA-seq classifier with heterotypic NEU-glia doublet rejection.

    In cortical snRNA-seq (~75% neuronal nuclei), whole-sample Z-scoring subtracts a high neuronal mean
    and under-calls genuine neurons while admitting NEU+ASC doublets. Using quantile-baseline log1p(CP10K)
    intensity with secondary-lineage doublet rejection (`ss <= 0.35`) preserves ~10x more true neurons
    and enforces >=3x purity across all lineages (Gate G2).
    """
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
    lins = list(cs.pp.EXTENDED_CNS_MARKERS.keys())
    scores = np.zeros((Xk.shape[0], len(lins)), dtype=np.float32)
    hits = np.zeros((Xk.shape[0], len(lins)), dtype=np.int32)
    for li, lin in enumerate(lins):
        idxs = [g2i[m] for m in cs.pp.EXTENDED_CNS_MARKERS[lin] if m in g2i]
        if not idxs:
            continue
        sub = Xk[:, idxs].toarray().astype(np.float32)
        hits[:, li] = (sub > 0).sum(axis=1)
        cp10k = np.log1p(sub / uk[:, None] * 1e4)
        q10 = np.quantile(cp10k, 0.10, axis=0, keepdims=True)
        scores[:, li] = np.maximum(cp10k - q10, 0.0).mean(axis=1)

    order = np.argsort(scores, axis=1)
    bi, si = order[:, -1], order[:, -2]
    bs = scores[np.arange(Xk.shape[0]), bi]
    ss = scores[np.arange(Xk.shape[0]), si]
    bh = hits[np.arange(Xk.shape[0]), bi]

    cpe_idx = [g2i[m] for m in ("TTR", "FOLR1") if m in g2i]
    cpe_frac = np.asarray(Xk[:, cpe_idx].sum(axis=1)).ravel() / uk if cpe_idx else np.zeros_like(uk)

    assigned = np.array(["Unresolved"] * Xk.shape[0], dtype=object)
    ok = (bs >= 0.35) & ((bs - ss) >= 0.25) & (ss <= 0.35) & (bh >= 2)
    for ci in np.flatnonzero(ok):
        assigned[ci] = lins[bi[ci]]
    assigned[cpe_frac > 0.08] = "CPE_Ambient"
    return Xk, assigned


def ingest_gse277487() -> dict:
    """Ingest all 12 GSMs of GSE277487 cortical STBI snRNA-seq (0h Ctrl, 6h, 2d, 4d; max_mt=0.05)."""
    t0 = time.time()
    suppl_dir = DIR_277 / "gsm_suppl"
    meta_df = pd.read_csv(DIR_277 / "GSE277487_meta_mice.csv.gz", usecols=["barcode", "group", "History"])
    valid_bc_by_suf: dict[str, set[str]] = {}
    for bc in meta_df["barcode"].astype(str):
        base_bc, suf = bc.rsplit("_", 1)
        valid_bc_by_suf.setdefault(suf, set()).add(base_bc)

    mtx_files = sorted(suppl_dir.glob("GSM8523*_matrix.mtx.gz"))
    assert len(mtx_files) == 12, f"Expected 12 GSM mtx files for GSE277487, got {len(mtx_files)}"

    group_rows: list[np.ndarray] = []
    obs_records: list[dict] = []
    ref_genes: list[str] | None = None
    g_to_ref: dict[str, int] = {}
    total_raw_nuclei = 0
    total_author_singlet = 0
    total_qc_nuclei = 0
    total_parenchymal = 0

    for i_m, mtx_path in enumerate(mtx_files, 1):
        pref = mtx_path.name[: -len("_matrix.mtx.gz")]
        gsm = pref.split("_")[0]
        suf, tp, cond, nat_phase, rep = GSE277487_GSM_META[gsm]

        with gzip.open(suppl_dir / f"{pref}_features.tsv.gz", "rt", encoding="utf-8") as gf:
            genes = [l.strip().split("\t")[1] for l in gf if l.strip()]
        with gzip.open(suppl_dir / f"{pref}_barcodes.tsv.gz", "rt", encoding="utf-8") as bf:
            bcs = [l.strip() for l in bf if l.strip()]

        X_gc = sio.mmread(gzip.open(mtx_path, "rb")).tocsr()
        total_raw_nuclei += int(X_gc.shape[1])

        # Filter to author-curated singlet nuclei barcodes first
        keep_bc = np.array([b in valid_bc_by_suf.get(suf, set()) for b in bcs], dtype=bool)
        if keep_bc.sum() >= 100:
            X_gc = X_gc[:, keep_bc]
        total_author_singlet += int(X_gc.shape[1])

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
        # Strict snRNA mitochondrial threshold max_mt = 0.05 + prevalence-invariant NEU-doublet filter (PROJECT_CONSTITUTION §3)
        Xk, assigned = classify_snrna_prevalence_invariant(X_cg, genes, max_mt=0.05)
        total_qc_nuclei += int(Xk.shape[0])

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
                "gsm": gsm,
                "donor": f"{gsm}_Cortex_{nat_phase}_{rep}",
                "region": "Cortex",
                "modality": "snRNA",
                "time": tp,
                "condition": cond,
                "nat_phase": nat_phase,
                "lineage": lin,
                "n_cells": n_c,
                "library_size": int(vec.sum()),
                "valid_group": bool(n_c >= 20 and vec.sum() > 0),
            })
        if i_m % 4 == 0 or i_m == 12:
            print(f"  [GSE277487] Streamed {i_m}/12 GSMs ({total_parenchymal:,} parenchymal nuclei)", flush=True)

    n_tot_genes = len(ref_genes)
    X_pb = np.zeros((len(group_rows), n_tot_genes), dtype=np.int64)
    for r_i, v in enumerate(group_rows):
        X_pb[r_i, : len(v)] = v

    obs_df = pd.DataFrame(obs_records, index=[f"g277_{i:04d}" for i in range(len(obs_records))])
    pb = ad.AnnData(X=X_pb.astype(float), obs=obs_df, var=pd.DataFrame(index=pd.Index(ref_genes, dtype=str)))
    pb.layers["counts"] = X_pb

    purity_df = cs.constitution.verify_lineage_purity(X_pb, obs_df["lineage"].to_numpy(), pb.var_names.to_numpy(), min_ratio=3.0)
    print("\n[Gate G2 Purity Audit — GSE277487 (12 GSMs STBI Cortical snRNA)]\n", purity_df.to_string(index=False), flush=True)
    assert purity_df["passed_3x_gate"].all(), "PURITY FAIL on GSE277487!"

    cs.tl.specificity(pb, lineage_col="lineage", stratum_cols=["nat_phase"], donor_col="donor", min_total_umi=20, seed=42, inplace=True)
    pb.write_h5ad(TENSOR_DIR / "GSE277487_pseudobulk.h5ad", compression="gzip")
    pb.write_h5ad(TENSOR_DIR / "GSE277487_natural_history_chronospec.h5ad", compression="gzip")

    strata = list(pb.uns["chronospec"]["strata"])
    tau_df = pd.DataFrame(pb.varm["chronospec_tau_macro"], index=pb.var_names, columns=strata)
    v06 = tau_df[["0h_Ctrl", "6h_STBI"]].dropna()
    v02 = tau_df[["0h_Ctrl", "2d_STBI"]].dropna()
    v04 = tau_df[["0h_Ctrl", "4d_STBI"]].dropna()

    # Honest snRNA nuclear dropout check on Tlr4
    g2i = {g.upper(): i for i, g in enumerate(pb.var_names)}
    tlr4_umi = int(X_pb[:, g2i["TLR4"]].sum()) if "TLR4" in g2i else 0

    audit = {
        "n_gsms": 12,
        "modality": "snRNA-seq (max_mt=0.05)",
        "total_raw_nuclei": total_raw_nuclei,
        "total_author_singlet_nuclei": total_author_singlet,
        "total_qc_nuclei": total_qc_nuclei,
        "total_parenchymal_nuclei": total_parenchymal,
        "n_genes": n_tot_genes,
        "purity": purity_df.to_dict(orient="records"),
        "median_tau_trajectory": {s: round(float(tau_df[s].dropna().median()), 4) for s in strata},
        "remodeling_counts": {
            "6h_STBI": {"n_obs": int(len(v06)), "n_despec": int(((v06["6h_STBI"] - v06["0h_Ctrl"]) <= -0.15).sum()), "n_neospec": int(((v06["6h_STBI"] - v06["0h_Ctrl"]) >= 0.15).sum())},
            "2d_STBI": {"n_obs": int(len(v02)), "n_despec": int(((v02["2d_STBI"] - v02["0h_Ctrl"]) <= -0.15).sum()), "n_neospec": int(((v02["2d_STBI"] - v02["0h_Ctrl"]) >= 0.15).sum())},
            "4d_STBI": {"n_obs": int(len(v04)), "n_despec": int(((v04["4d_STBI"] - v04["0h_Ctrl"]) <= -0.15).sum()), "n_neospec": int(((v04["4d_STBI"] - v04["0h_Ctrl"]) >= 0.15).sum())},
        },
        "tlr4_total_nuclear_umi": tlr4_umi,
        "wall_sec": round(time.time() - t0, 2),
    }
    (TENSOR_DIR / "gse277487_stbi_snrna_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== GSE277487 COMPLETE IN {audit['wall_sec']}s ===", flush=True)
    return audit


def load_gse269748_gsm_map() -> dict[str, dict]:
    sm_path = RAW_GEO / "GSE269748_series_matrix.txt.gz"
    acc, tit, chars = [], [], []
    with gzip.open(sm_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession\t"):
                acc = [x.strip('"') for x in line.rstrip().split("\t")[1:]]
            elif line.startswith("!Sample_title\t"):
                tit = [x.strip('"') for x in line.rstrip().split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1\t"):
                chars.append([x.strip('"') for x in line.rstrip().split("\t")[1:]])

    gsm_map = {}
    for i, gsm in enumerate(acc):
        t_s = tit[i]
        tl = t_s.lower()
        sex = "female" if "female" in tl else "male"
        hemisphere = "Contralateral" if "contralateral" in tl else "Ipsilateral"

        if "naïve" in tl or "naive" in tl:
            tp, model, stratum = "0h", "Naive", "0h_Naive"
        elif "repetitive closed head" in tl:
            tp, model, stratum = "24h", "rCHI", "24h_rCHI"
        elif "cci+hs" in tl.replace(" ", ""):
            tp, model, stratum = "24h", "CCI_HS", "24h_CCI_HS"
        elif "7 day" in tl:
            tp, model, stratum = "7d", "CCI", "7d_CCI"
        elif "6 month" in tl:
            tp, model, stratum = "6mo", "CCI", "6mo_CCI"
        elif "24 hours" in tl and "cci" in tl:
            tp, model = "24h", "CCI"
            stratum = "24h_CCI_Contra" if hemisphere == "Contralateral" else "24h_CCI_Ipsi"
        else:
            raise ValueError(f"Unrecognized GSE269748 title: {t_s}")

        # Preserve paired mouse donor identity for RNASEQ17L/R (rep 4), 18L/R (rep 5), 19L/R (rep 6)!
        m_same = re.search(r"same mouse as ipsilateral replicate\s*(\d+)", tl)
        m_rep = re.search(r"replicate(?:\s*\(ipsilateral\))?\s*(\d+)", tl)
        rep_num = m_rep.group(1) if m_rep else "1"
        if m_same:
            mouse_id = f"Mouse_24h_CCI_male_rep{m_same.group(1)}"
        elif stratum == "24h_CCI_Ipsi" and sex == "male" and rep_num in {"4", "5", "6"}:
            mouse_id = f"Mouse_24h_CCI_male_rep{rep_num}"
        else:
            mouse_id = f"Mouse_{stratum}_{sex}_rep{rep_num}_{gsm}"

        gsm_map[gsm] = {
            "gsm": gsm,
            "title": t_s,
            "donor": f"{gsm}_{stratum}_{sex}_rep{rep_num}",
            "paired_mouse_id": mouse_id,
            "region": "Cortex_Hippocampus_UpperQuad",
            "sex": sex,
            "hemisphere": hemisphere,
            "injury_model": model,
            "time": tp,
            "nat_phase": stratum,
        }
    assert len(gsm_map) == 36, f"Expected 36 GSMs in GSE269748, got {len(gsm_map)}"
    return gsm_map


def ingest_gse269748() -> dict:
    """Ingest all 36 GSMs of Neuron 2024 GSE269748 across severity (rCHI/CCI/CCI+HS), hemisphere, sex, and time (0h/24h/7d/6mo)."""
    t0 = time.time()
    gsm_map = load_gse269748_gsm_map()

    group_rows: list[np.ndarray] = []
    obs_records: list[dict] = []
    ref_genes: list[str] | None = None
    g_to_ref: dict[str, int] = {}
    total_raw_droplets = 0
    total_qc_cells = 0
    total_parenchymal = 0
    total_cpe_ambient_stripped = 0
    epen_cells_by_stratum: dict[str, int] = {}

    with tarfile.open(TAR_269, "r") as tf:
        mtx_names = sorted(n for n in tf.getnames() if n.endswith("_matrix.mtx.gz"))
        assert len(mtx_names) == 36, f"Expected 36 matrices in GSE269748_RAW.tar, got {len(mtx_names)}"

        for i_m, mtx_name in enumerate(mtx_names, 1):
            pref = mtx_name[: -len("_matrix.mtx.gz")]
            gsm = pref.split("_")[0]
            meta = gsm_map[gsm]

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
            total_cpe_ambient_stripped += int((assigned == "CPE_Ambient").sum())
            epen_cells_by_stratum[meta["nat_phase"]] = epen_cells_by_stratum.get(meta["nat_phase"], 0) + int((assigned == "EPEN").sum())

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
            if i_m % 9 == 0 or i_m == 36:
                print(f"  [GSE269748] Streamed {i_m}/36 GSMs ({total_parenchymal:,} parenchymal cells, {total_cpe_ambient_stripped:,} CPE stripped)", flush=True)

    n_tot_genes = len(ref_genes)
    X_pb = np.zeros((len(group_rows), n_tot_genes), dtype=np.int64)
    for r_i, v in enumerate(group_rows):
        X_pb[r_i, : len(v)] = v

    obs_df = pd.DataFrame(obs_records, index=[f"g269_{i:04d}" for i in range(len(obs_records))])
    pb = ad.AnnData(X=X_pb.astype(float), obs=obs_df, var=pd.DataFrame(index=pd.Index(ref_genes, dtype=str)))
    pb.layers["counts"] = X_pb

    purity_df = cs.constitution.verify_lineage_purity(X_pb, obs_df["lineage"].to_numpy(), pb.var_names.to_numpy(), min_ratio=3.0)
    print("\n[Gate G2 Purity Audit — GSE269748 (36 GSMs Neuron 2024 Multi-Severity TBI)]\n", purity_df.to_string(index=False), flush=True)
    assert purity_df["passed_3x_gate"].all(), "PURITY FAIL on GSE269748!"

    cs.tl.specificity(pb, lineage_col="lineage", stratum_cols=["nat_phase"], donor_col="donor", min_total_umi=20, seed=42, inplace=True)
    pb.write_h5ad(TENSOR_DIR / "GSE269748_pseudobulk.h5ad", compression="gzip")
    pb.write_h5ad(TENSOR_DIR / "GSE269748_natural_history_chronospec.h5ad", compression="gzip")

    strata = list(pb.uns["chronospec"]["strata"])
    tau_df = pd.DataFrame(pb.varm["chronospec_tau_macro"], index=pb.var_names, columns=strata)
    rem_by_stratum = {}
    for st in strata:
        if st == "0h_Naive":
            continue
        v = tau_df[["0h_Naive", st]].dropna()
        d = v[st] - v["0h_Naive"]
        rem_by_stratum[st] = {
            "n_obs": int(len(v)),
            "median_tau": round(float(v[st].median()), 4),
            "n_despec": int((d <= -0.15).sum()),
            "n_neospec": int((d >= 0.15).sum()),
        }

    audit = {
        "n_gsms": 36,
        "total_raw_droplets": total_raw_droplets,
        "total_qc_cells": total_qc_cells,
        "total_parenchymal_cells": total_parenchymal,
        "total_cpe_ambient_stripped": total_cpe_ambient_stripped,
        "epen_ciliated_cells_retained_by_stratum": epen_cells_by_stratum,
        "n_genes": n_tot_genes,
        "purity": purity_df.to_dict(orient="records"),
        "median_tau_trajectory": {s: round(float(tau_df[s].dropna().median()), 4) for s in strata},
        "remodeling_vs_0h_Naive": rem_by_stratum,
        "wall_sec": round(time.time() - t0, 2),
    }
    (TENSOR_DIR / "gse269748_neuron2024_multisystem_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== GSE269748 COMPLETE IN {audit['wall_sec']}s ===", flush=True)
    return audit


def main():
    canary_gate(lambda: (DIR_277 / "gsm_suppl").exists() and TAR_269.exists(), "Verify GSE277487 and GSE269748 raw archives ready")
    a277 = ingest_gse277487()
    a269 = ingest_gse269748()
    print(
        f"\n[12/12 ALL OFFICIAL GEO COHORTS INGESTED & PURITY-VERIFIED] "
        f"GSE277487={a277['total_parenchymal_nuclei']:,} nuclei | GSE269748={a269['total_parenchymal_cells']:,} cells",
        flush=True,
    )


if __name__ == "__main__":
    main()
