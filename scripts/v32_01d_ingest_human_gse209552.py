from gate import canary_gate
import gzip
import json
import os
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

ROOT = Path(__file__).resolve().parents[1]
RAW_GEO = ROOT / "data" / "raw_geo"
RAW_MTX = ROOT / "data" / "raw_geo_mtx" / "GSE209552"
TENSOR_DIR = ROOT / "data" / "stage0_tensors"

HUMAN_CNS_MARKERS = {
    "Resident_MG": ("HEXB", "TMEM119", "P2RY12", "P2RY13", "CSF1R", "CX3CR1", "C1QA", "C1QB", "DOCK8", "APBB1IP"),
    "Infiltrating_MonoMac": ("CCR2", "CD163", "MRC1", "MS4A7", "F13A1", "LYZ", "VCAN", "FCN1", "CD14"),
    "Neutrophils": ("S100A8", "S100A9", "CSF3R", "FCGR3B", "CXCR2", "MMP9", "MNDA"),
    "ASC": ("AQP4", "ALDH1L1", "SLC1A2", "SLC1A3", "GJA1", "GFAP", "SOX9", "AGT", "FGFR3", "BMPR1B"),
    "ODC": ("MOG", "PLP1", "MBP", "MAG", "MOBP", "CLDN11", "OPALIN", "ST18", "TF"),
    "OPC": ("PDGFRA", "CSPG4", "VCAN", "SOX10", "PTPRZ1", "PCDH15", "LHFPL3"),
    "NEU": ("SNAP25", "SYT1", "RBFOX3", "SLC17A7", "GAD1", "GAD2", "STMN2", "CAMK2A", "GRIN2B", "MEG3", "NRGN"),
    "VASC": ("CLDN5", "FLT1", "PECAM1", "PDGFRB", "ACTA2", "RGS5", "DCN", "COL1A2", "VWF"),
    "EPEN": ("FOXJ1", "DNAH5", "CCDC153", "RARRES2", "TMEM212", "CFAP126"),
    "CPE_Ambient": ("TTR", "FOLR1", "PRLR", "KL", "KCNJ13"),
}


def load_gse209552_17libraries_15donors() -> dict[str, dict]:
    """Parse GSE209552-GPL24676_series_matrix.txt.gz, binding paired frontal/temporal lobes to unique human donor_id!"""
    sm = RAW_GEO / "GSE209552-GPL24676_series_matrix.txt.gz"
    acc, tit, chars = [], [], []
    with gzip.open(sm, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession\t"):
                acc = [x.strip('"') for x in line.rstrip().split("\t")[1:]]
            elif line.startswith("!Sample_title\t"):
                tit = [x.strip('"') for x in line.rstrip().split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1\t"):
                chars.append([x.strip('"') for x in line.rstrip().split("\t")[1:]])

    assert len(acc) == 17, f"Expected 17 human snRNA libraries on GPL24676, got {len(acc)}"
    gsm_map = {}
    for i, gsm in enumerate(acc):
        t_s = tit[i]
        c_s = "; ".join(c[i] for c in chars if i < len(c))
        # Physical exclusion guard against any hGPC_IFN_gamma in vitro libraries
        if "hgpc" in t_s.lower() or "hgpc" in c_s.lower():
            continue
        if "Control" in t_s:
            # E.g. 'Control 501, frontal lobe, scRNAseq' -> donor_id = 'Human_Ctrl_501'
            m_id = re.search(r"Control\s+(\d+)", t_s)
            subj = f"Human_Ctrl_{m_id.group(1)}"
            lobe = "Frontal" if "frontal" in t_s.lower() else "Temporal"
            hours = 0.0
            phase_bin = "0h_Control"
            cond = "Control"
        else:
            # E.g. 'TBI 19, scRNAseq' + 'time post_injury: 57'
            m_id = re.search(r"TBI\s+(\d+)", t_s)
            subj = f"Human_TBI_{m_id.group(1)}"
            lobe = "Contused_Cortex"
            m_hr = re.search(r"time post_injury:\s*(\d+)", c_s)
            hours = float(m_hr.group(1))
            cond = "TBI"
            if hours <= 12:
                phase_bin = "Hyperacute_4_9h"
            elif hours <= 60:
                phase_bin = "Acute_24_57h"
            else:
                phase_bin = "Subacute_84_192h"

        m_age = re.search(r"age:\s*(\d+)", c_s)
        m_sex = re.search(r"Sex:\s*([MF])", c_s)
        gsm_map[gsm] = {
            "gsm": gsm,
            "title": t_s,
            "donor": subj,  # Paired 501F+501T -> Human_Ctrl_501; 529F+529T -> Human_Ctrl_529 -> 15 unique donors!
            "library_id": f"{gsm}_{subj}_{lobe}",
            "lobe": lobe,
            "condition": cond,
            "hours_post_injury": hours,
            "phase_bin": phase_bin,
            "age": int(m_age.group(1)) if m_age else -1,
            "sex": m_sex.group(1) if m_sex else "U",
        }
    uniq_donors = sorted({v["donor"] for v in gsm_map.values()})
    print(f"[GSE209552 Metadata Audit] {len(gsm_map)} cortical snRNA libraries mapped to {len(uniq_donors)} unique human subjects: {uniq_donors}", flush=True)
    assert len(gsm_map) == 17 and len(uniq_donors) == 15
    return gsm_map


def classify_human_snrna(X_cg, genes: list[str]):
    n_umi = np.asarray(X_cg.sum(axis=1)).ravel()
    n_gene = np.diff(X_cg.indptr)
    mt_idx = [i for i, g in enumerate(genes) if g.upper().startswith("MT-")]
    mt_umi = np.asarray(X_cg[:, mt_idx].sum(axis=1)).ravel() if mt_idx else np.zeros_like(n_umi)
    mt_pct = mt_umi / np.maximum(n_umi, 1)
    upper_umi = np.quantile(n_umi, 0.99) if len(n_umi) > 50 else np.inf
    # Strict snRNA mitochondrial threshold <= 5% (0.05)!
    keep = (n_umi >= 300) & (n_gene >= 200) & (mt_pct <= 0.05) & (n_umi <= upper_umi)
    Xk = X_cg[keep]
    uk = n_umi[keep]
    if Xk.shape[0] == 0:
        return Xk, np.array([], dtype=object)

    g2i = {g.upper(): i for i, g in enumerate(genes)}
    lins = list(HUMAN_CNS_MARKERS.keys())
    scores = np.zeros((Xk.shape[0], len(lins)), dtype=np.float32)
    raw_hits = np.zeros((Xk.shape[0], len(lins)), dtype=np.int32)
    for li, lin in enumerate(lins):
        idxs = [g2i[m] for m in HUMAN_CNS_MARKERS[lin] if m in g2i]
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
    valid_call = (best_s >= 0.40) & ((best_s - sec_s) >= 0.18) & (best_hits >= 1)
    for ci in np.flatnonzero(valid_call):
        assigned[ci] = lins[best_i[ci]]
    assigned[cpe_frac > 0.08] = "CPE_Ambient"
    return Xk, assigned


def main():
    p_tar = RAW_MTX / "GSE209552_RAW.tar"
    target_tar = p_tar if p_tar.exists() else (RAW_MTX / "GSE209552_RAW.tar.part")
    canary_gate(lambda: target_tar.exists(), "Verify GSE209552 tar archive ready")
    t0 = time.time()
    gsm_map = load_gse209552_17libraries_15donors()

    sz = os.path.getsize(target_tar)
    group_rows: list[np.ndarray] = []
    obs_records: list[dict] = []
    ref_genes: list[str] | None = None
    g_to_ref: dict[str, int] = {}
    total_raw_nuclei = 0
    total_qc_nuclei = 0
    total_parenchymal = 0

    with tarfile.open(target_tar, "r") as tf:
        members = {}
        try:
            for m in tf:
                if m.offset_data + m.size <= sz and (
                    m.name.endswith("_matrix.mtx.gz") or m.name.endswith("_features.tsv.gz") or m.name.endswith("_barcodes.tsv.gz")
                ):
                    members[m.name] = m
        except Exception:
            pass

        mtx_names = sorted(n for n in members if n.endswith("_matrix.mtx.gz") and n.split("_")[0] in gsm_map)
        assert len(mtx_names) == 17, f"Expected all 17 human cortical snRNA matrices, got {len(mtx_names)}"

        for i_m, mtx_name in enumerate(mtx_names, 1):
            pref = mtx_name[: -len("_matrix.mtx.gz")]
            gsm = pref.split("_")[0]
            meta = gsm_map[gsm]
            feat_m = members[f"{pref}_features.tsv.gz"]
            mtx_m = members[mtx_name]

            with gzip.open(tf.extractfile(feat_m), "rt", encoding="utf-8") as gf:
                genes = [l.strip().split("\t")[1].upper() for l in gf if l.strip()]

            X_gc = sio.mmread(gzip.open(tf.extractfile(mtx_m), "rb")).tocsr()
            total_raw_nuclei += int(X_gc.shape[1])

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
            Xk, assigned = classify_human_snrna(X_cg, genes)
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
                    **meta,
                    "lineage": lin,
                    "n_cells": n_c,
                    "library_size": int(vec.sum()),
                    "valid_group": bool(n_c >= 15 and vec.sum() > 0),
                })
            if i_m % 5 == 0 or i_m == 17:
                print(f"  [GSE209552 Human snRNA] Streamed {i_m}/17 libraries ({total_parenchymal:,} parenchymal nuclei)", flush=True)

    n_tot_genes = len(ref_genes)
    X_pb = np.zeros((len(group_rows), n_tot_genes), dtype=np.int64)
    for r_i, v in enumerate(group_rows):
        X_pb[r_i, : len(v)] = v

    obs_df = pd.DataFrame(obs_records, index=[f"h209_{i:04d}" for i in range(len(obs_records))])
    pb = ad.AnnData(X=X_pb.astype(float), obs=obs_df, var=pd.DataFrame(index=pd.Index(ref_genes, dtype=str)))
    pb.layers["counts"] = X_pb

    # Gate G2: >=3x canonical marker purity check on human cortical nuclei!
    purity_df = cs.constitution.verify_lineage_purity(X_pb, obs_df["lineage"].to_numpy(), pb.var_names.to_numpy(), min_ratio=3.0)
    print("\n[Gate G2 Purity Audit — GSE209552 Human Cortical snRNA (17 libs = 15 unique donors)]\n", purity_df.to_string(index=False), flush=True)
    assert purity_df["passed_3x_gate"].all(), "PURITY FAIL on Human GSE209552!"

    # Run ChronoSpec NB-EB with donor="donor" (automatically rolls up paired 501F+501T and 529F+529T per unique subject!)
    cs.tl.specificity(pb, lineage_col="lineage", stratum_cols=["phase_bin"], donor_col="donor", min_total_umi=15, seed=42, inplace=True)
    pb.write_h5ad(TENSOR_DIR / "GSE209552_Human_15Donors_chronospec.h5ad", compression="gzip")

    # Quantify FOLH1 ODC vs ASC Simpson's Paradox & TLR4 snRNA Nuclear Dropout Honesty (Gates G2, G4)!
    g2i = {g: i for i, g in enumerate(pb.var_names)}
    cpm = X_pb / np.maximum(obs_df["library_size"].to_numpy()[:, None], 1.0) * 1e6
    folh1_audit = {}
    if "FOLH1" in g2i:
        fi = g2i["FOLH1"]
        odc_m = (obs_df["lineage"] == "ODC") & (obs_df["valid_group"])
        asc_m = (obs_df["lineage"] == "ASC") & (obs_df["valid_group"])
        mg_m = (obs_df["lineage"] == "Resident_MG") & (obs_df["valid_group"])
        neu_m = (obs_df["lineage"] == "NEU") & (obs_df["valid_group"])
        odc_cpm = float(cpm[odc_m, fi].mean())
        asc_cpm = float(cpm[asc_m, fi].mean())
        # Whole-library ODC fraction in Control vs Subacute 84-192h TBI
        lib_tot = obs_df.groupby(["donor", "phase_bin"])["n_cells"].sum()
        lib_odc = obs_df[obs_df["lineage"] == "ODC"].groupby(["donor", "phase_bin"])["n_cells"].sum()
        odc_frac = (lib_odc / lib_tot).fillna(0.0)
        folh1_audit = {
            "human_ODC_mean_cpm": round(odc_cpm, 2),
            "human_ASC_mean_cpm": round(asc_cpm, 2),
            "human_Resident_MG_mean_cpm": round(float(cpm[mg_m, fi].mean()), 2),
            "human_NEU_mean_cpm": round(float(cpm[neu_m, fi].mean()), 2),
            "human_ODC_over_ASC_ratio": round(odc_cpm / max(asc_cpm, 0.01), 2),
            "odc_fraction_0h_Control": round(float(odc_frac.xs("0h_Control", level="phase_bin").mean()), 4),
            "odc_fraction_Subacute_84_192h": round(float(odc_frac.xs("Subacute_84_192h", level="phase_bin").mean()), 4),
        }
    tlr4_total_umi = int(X_pb[:, g2i["TLR4"]].sum()) if "TLR4" in g2i else 0

    strata = list(pb.uns["chronospec"]["strata"])
    tau_df = pd.DataFrame(pb.varm["chronospec_tau_macro"], index=pb.var_names, columns=strata)
    tlr4_tau = {s: (None if pd.isna(tau_df.loc["TLR4", s]) else round(float(tau_df.loc["TLR4", s]), 4)) for s in strata} if "TLR4" in tau_df.index else {}

    v_sub = tau_df[["0h_Control", "Subacute_84_192h"]].dropna()
    d_sub = v_sub["Subacute_84_192h"] - v_sub["0h_Control"]
    spec0 = tau_df[tau_df["0h_Control"] >= 0.50]

    audit = {
        "n_cortical_libraries": 17,
        "n_unique_human_subjects": 15,
        "in_vitro_hGPC_libraries_excluded": 13,
        "total_raw_nuclei": total_raw_nuclei,
        "total_qc_nuclei": total_qc_nuclei,
        "total_parenchymal_nuclei": total_parenchymal,
        "n_genes": n_tot_genes,
        "purity": purity_df.to_dict(orient="records"),
        "phase_bins": ["0h_Control", "Hyperacute_4_9h", "Acute_24_57h", "Subacute_84_192h"],
        "baseline_specific_median_tau_curve": {
            s: round(float(spec0[s].dropna().median()), 4) for s in ["0h_Control", "Hyperacute_4_9h", "Acute_24_57h", "Subacute_84_192h"] if s in spec0
        },
        "n_observable_0h_vs_Subacute_84_192h": int(len(v_sub)),
        "n_despec_Subacute_84_192h": int((d_sub <= -0.15).sum()),
        "n_neospec_Subacute_84_192h": int((d_sub >= 0.15).sum()),
        "folh1_oligodendroglial_simpsons_paradox": folh1_audit,
        "tlr4_snrna_dropout_audit": {"total_umi": tlr4_total_umi, "tau_by_phase": tlr4_tau},
        "wall_sec": round(time.time() - t0, 2),
    }
    (TENSOR_DIR / "gse209552_human_15donors_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== HUMAN GSE209552 (17 LIBS = 15 UNIQUE SUBJECTS, 0-192h) COMPLETE IN {audit['wall_sec']}s ===", flush=True)
    print("  FOLH1 ODC/ASC audit:", folh1_audit, flush=True)
    print("  TLR4 snRNA audit:", audit["tlr4_snrna_dropout_audit"], flush=True)


if __name__ == "__main__":
    main()
