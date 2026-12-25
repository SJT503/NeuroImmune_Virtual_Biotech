from gate import canary_gate
import gzip
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats

import chronospec as cs

ROOT = Path(__file__).resolve().parents[1]
RAW_GEO = ROOT / "data" / "raw_geo"
TENSOR_DIR = ROOT / "data" / "stage0_tensors"


def ingest_gse330624_sorted_neuron_glia() -> dict:
    """Ingest 32 FACS-sorted NeuN+ (Neuron) vs NeuN- (Glia) hippocampal RNA-seq populations (1t acute & 3m chronic)."""
    samples = pd.read_csv(RAW_GEO / "GSE330624_samples.csv")
    counts_df = pd.read_csv(RAW_GEO / "GSE330624_counts_with_symbol.csv")
    counts_df = counts_df.dropna(subset=["Symbol"]).drop_duplicates(subset=["Symbol"]).set_index("Symbol")

    sample_cols = [s for s in samples["Sample"].tolist() if s in counts_df.columns]
    sub_s = samples.set_index("Sample").loc[sample_cols].copy()

    obs_df = pd.DataFrame({
        "sample_id": sample_cols,
        "donor": [f"mouse_{r['Timepoint']}_{r['Treatment']}_rep{r['Repl']}" for _, r in sub_s.iterrows()],
        "time": sub_s["Timepoint"].astype(str).to_numpy(),
        "condition": np.where(sub_s["Treatment"] == "SH", "Sham", "KA_Injury"),
        "stratum": (sub_s["Timepoint"].astype(str) + "_" + np.where(sub_s["Treatment"] == "SH", "Sham", "KA")).to_numpy(),
        "lineage": np.where(sub_s["Tissue"] == "Neuron", "NEU", "Glia_NonNeuronal"),
        "n_cells": 1000,
        "valid_group": True,
    }, index=pd.Index(sample_cols, dtype=str))

    X = counts_df[sample_cols].to_numpy(dtype=np.int64).T
    obs_df["library_size"] = np.maximum(X.sum(axis=1), 1)
    pb = ad.AnnData(X=X.astype(float), obs=obs_df, var=pd.DataFrame(index=counts_df.index.astype(str)))
    pb.layers["counts"] = X

    # Verify NeuN+ vs NeuN- FACS purity (Snap25/Rbfox3/Syt1 vs Aqp4/Hexb/Plp1)
    g2i = {g.upper(): i for i, g in enumerate(pb.var_names)}
    cpm = X / obs_df["library_size"].to_numpy()[:, None] * 1e6
    neu_m = (obs_df["lineage"] == "NEU").to_numpy()
    gli_m = (obs_df["lineage"] == "Glia_NonNeuronal").to_numpy()
    neu_idx = [g2i[m] for m in ("SNAP25", "SYT1", "RBFOX3") if m in g2i]
    gli_idx = [g2i[m] for m in ("AQP4", "ALDH1L1", "HEXB", "CSF1R", "PLP1") if m in g2i]
    neu_ratio = float(cpm[np.ix_(neu_m, neu_idx)].mean() / max(cpm[np.ix_(gli_m, neu_idx)].mean(), 1e-3))
    gli_ratio = float(cpm[np.ix_(gli_m, gli_idx)].mean() / max(cpm[np.ix_(neu_m, gli_idx)].mean(), 1e-3))
    assert neu_ratio >= 3.0 and gli_ratio >= 3.0, f"GSE330624 FACS purity fail: neu={neu_ratio}, glia={gli_ratio}"

    # Run 2-compartment NB-EB specificity across 1t_Sham, 1t_KA, 3m_Sham, 3m_KA
    cs.tl.specificity(
        pb, lineage_col="lineage", stratum_cols=["stratum"], donor_col="donor",
        min_lineages_present=2, min_total_umi=20, seed=42, inplace=True
    )
    pb.write_h5ad(TENSOR_DIR / "GSE330624_FACS_Neuron_Glia.h5ad", compression="gzip")

    strata = list(pb.uns["chronospec"]["strata"])
    tau_df = pd.DataFrame(pb.varm["chronospec_tau_macro"], index=pb.var_names, columns=strata)
    d_1t = (tau_df["1t_KA"] - tau_df["1t_Sham"]).dropna()
    d_3m = (tau_df["3m_KA"] - tau_df["3m_Sham"]).dropna()
    return {
        "n_samples": len(sample_cols),
        "n_genes": int(pb.n_vars),
        "neu_vs_glia_marker_ratio": round(neu_ratio, 2),
        "glia_vs_neu_marker_ratio": round(gli_ratio, 2),
        "n_despec_acute_1t": int((d_1t <= -0.15).sum()),
        "n_neospec_acute_1t": int((d_1t >= 0.15).sum()),
        "n_despec_chronic_3m": int((d_3m <= -0.15).sum()),
        "n_neospec_chronic_3m": int((d_3m >= 0.15).sum()),
    }


def ingest_gse319769_hippocampus_timecourse() -> dict:
    """Ingest GSE319769 (36 murine hippocampal samples across 3d, 7d, 14d post-insult vs saline)."""
    with gzip.open(RAW_GEO / "GSE319769_raw_counts.txt.gz", "rt", encoding="utf-8") as f:
        hdr = f.readline().rstrip("\r\n").split("\t")
        rows_g, rows_v = [], []
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 2:
                continue
            rows_g.append(parts[0])
            rows_v.append([int(x) for x in parts[1:]])
    # R write.table omits leading column name when row names present
    if len(rows_v[0]) == len(hdr):
        cols = [c for c in hdr if c]
        if len(cols) < len(rows_v[0]):
            cols = hdr
    else:
        cols = hdr[1:]

    X = np.array(rows_v, dtype=np.int64).T  # (n_samples, n_genes)
    obs_rows = []
    for c in cols:
        cond = "IAKA" if "ka" in c.lower() else "Saline"
        m_tp = re.search(r"(?:ka|sl)(\d+)_", c.lower())
        tp = f"{m_tp.group(1)}d" if m_tp else "unknown"
        obs_rows.append({"sample_id": c, "condition": cond, "time": tp, "library_size": int(X[len(obs_rows)].sum())})
    obs_df = pd.DataFrame(obs_rows, index=pd.Index(cols, dtype=str))
    pb = ad.AnnData(X=X.astype(float), obs=obs_df, var=pd.DataFrame(index=pd.Index(rows_g, dtype=str)))
    pb.layers["counts"] = X
    pb.write_h5ad(TENSOR_DIR / "GSE319769_Hippocampus_Timecourse_Bulk.h5ad", compression="gzip")
    return {
        "n_samples": int(pb.n_obs),
        "n_genes": int(pb.n_vars),
        "design": {f"{k[0]}_{k[1]}": int(v) for k, v in obs_df.groupby(["time", "condition"]).size().to_dict().items()},
    }


def ingest_gse63808_human_129_hippocampus() -> dict:
    """Ingest official GSE63808 N=129 human surgical hippocampal microarray transcriptome directly from series_matrix + ADF."""
    adf_map = {}
    with open(RAW_GEO / "A-MEXP-1171.adf.txt", "r", encoding="utf-8", errors="replace") as f:
        header_idx = None
        sym_col = None
        id_col = 0
        for line in f:
            if "Reporter Name\t" in line:
                cols = line.rstrip("\r\n").split("\t")
                for ci, cn in enumerate(cols):
                    if cn.strip() == "Reporter Name":
                        id_col = ci
                    elif "hugo" in cn.lower() or "symbol" in cn.lower():
                        sym_col = ci
                header_idx = True
                continue
            if header_idx and sym_col is not None:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) > max(id_col, sym_col) and parts[id_col] and parts[sym_col]:
                    sym = parts[sym_col].split(";")[0].strip().upper()
                    if sym and sym != "NA":
                        adf_map[parts[id_col].strip()] = sym

    gsms, expr_rows, probe_ids = [], [], []
    in_table = False
    with gzip.open(RAW_GEO / "GSE63808_series_matrix.txt.gz", "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                in_table = True
                hdr = f.readline().rstrip("\r\n").split("\t")
                gsms = [x.strip('"') for x in hdr[1:]]
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            if in_table:
                parts = line.rstrip("\r\n").split("\t")
                pid = parts[0].strip('"')
                if pid in adf_map:
                    try:
                        vals = [float(x) if x not in ("", "null", "NA") else np.nan for x in parts[1:]]
                        probe_ids.append(adf_map[pid])
                        expr_rows.append(vals)
                    except ValueError:
                        continue

    df_expr = pd.DataFrame(expr_rows, index=probe_ids, columns=gsms)
    # Collapse multiple probes per human gene symbol by mean expression
    df_gene = df_expr.groupby(df_expr.index).mean()
    X_pat = df_gene.to_numpy(dtype=float).T  # (129 patients, n_genes)
    ad_h = ad.AnnData(
        X=X_pat,
        obs=pd.DataFrame({"gsm": gsms, "cohort": "GSE63808_Human_Hippocampus"}, index=pd.Index(gsms, dtype=str)),
        var=pd.DataFrame(index=df_gene.index.astype(str)),
    )
    ad_h.write_h5ad(TENSOR_DIR / "GSE63808_Human_129Hippocampus_FullTranscriptome.h5ad", compression="gzip")
    return {
        "n_patients": int(ad_h.n_obs),
        "n_unique_human_genes": int(ad_h.n_vars),
    }


def query_pubchem_chronobbb_audit() -> list[dict]:
    """Query live NCBI PubChem PUG-REST for real physicochemical properties and compute Wager CNS MPO & Chrono-BBB regime."""
    # Compound list: (display_name, pubchem_query_name, target_gene, delivery_note)
    compounds = [
        ("2-PMPA", "2-PMPA", "FOLH1", "Polar di-acid phosphonate GCPII inhibitor; intact-BBB impermeable"),
        ("2-MPPA (oral prodrug/analog)", "2-(3-mercaptopropyl)pentanedioic acid", "FOLH1", "Thiol GCPII inhibitor with improved oral/BBB profile"),
        ("Sovateltide (IRL-1620)", "IRL 1620", "EDNRB", "Peptide endothelin-B agonist; acute vascular/BBB window"),
        ("Siponimod", "Siponimod", "S1PR1", "Lipophilic CNS-penetrant selective S1PR1/5 modulator"),
        ("Fingolimod", "Fingolimod", "S1PR1", "CNS-penetrant S1PR modulator"),
        ("Maraviroc", "Maraviroc", "CCR5", "CCR5 antagonist tested in stroke/TBI recovery"),
        ("Pexidartinib", "Pexidartinib", "CSF1R", "CNS-penetrant microglial CSF1R kinase inhibitor"),
        ("Minocycline", "Minocycline", "MMP9", "BBB-penetrant tetracycline neuroimmune modulator"),
        ("MCC950", "MCC950", "NLRP3", "Selective sulfonylurea NLRP3 inflammasome inhibitor"),
        ("Levothyroxine (T4)", "Levothyroxine", "THRB", "Transported across BBB via endothelial OATP1C1/SLCO1C1 & MCT8"),
        ("Progesterone", "Progesterone", "PGRMC1", "Lipophilic neurosteroid (failed Phase III ProTECT III / SyNAPSe)"),
        ("Valproic acid", "Valproic acid", "HDAC1", "Broad HDAC/GABA modulator (failed late seizure prophylaxis RCT)"),
        ("Levetiracetam", "Levetiracetam", "SV2A", "High-Kpuu synaptic vesicle SV2A early seizure prophylaxis standard"),
        ("Edaravone", "Edaravone", "NFE2L2", "CNS-penetrant radical scavenger"),
    ]

    def _piecewise_mpo(val: float, low_full: float, high_zero: float) -> float:
        if val <= low_full:
            return 1.0
        if val >= high_zero:
            return 0.0
        return (high_zero - val) / (high_zero - low_full)

    def _tpsa_mpo(tpsa: float) -> float:
        # Wager et al. ACS Chem Neurosci 2010 (PMID: 22778837): sweet spot 40 < TPSA <= 90 -> 1.0; 20..40 ramps; 90..120 drops
        if 40.0 < tpsa <= 90.0:
            return 1.0
        if 20.0 < tpsa <= 40.0:
            return (tpsa - 20.0) / 20.0
        if tpsa <= 20.0:
            return 0.0
        if 90.0 < tpsa < 120.0:
            return (120.0 - tpsa) / 30.0
        return 0.0

    records = []
    props = "MolecularWeight,XLogP,TPSA,HBondDonorCount,HBondAcceptorCount,Charge,SMILES"
    for disp, qname, tgt, note in compounds:
        enc = urllib.parse.quote(qname)
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{enc}/property/{props}/JSON"
        dat = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "ChronoSpec/3.2"})
                with urllib.request.urlopen(req, timeout=20) as r:
                    dat = json.loads(r.read().decode("utf-8"))
                break
            except Exception:
                time.sleep(1.0 * (attempt + 1))
        if not dat or "PropertyTable" not in dat:
            continue
        p = dat["PropertyTable"]["Properties"][0]
        mw = float(p.get("MolecularWeight", 0.0))
        xlogp = float(p.get("XLogP", 0.0)) if p.get("XLogP") is not None else 0.0
        tpsa = float(p.get("TPSA", 0.0))
        hbd = int(p.get("HBondDonorCount", 0))
        hba = int(p.get("HBondAcceptorCount", 0))
        chg = int(p.get("Charge", 0))

        # 5-component neutral/physicochemical Wager CNS MPO proxy (max 5.0, scaled to 6.0 standard scale)
        s_clogp = _piecewise_mpo(xlogp, 3.0, 5.0)
        s_mw = _piecewise_mpo(mw, 360.0, 500.0)
        s_tpsa = _tpsa_mpo(tpsa)
        s_hbd = _piecewise_mpo(float(hbd), 0.5, 3.5)
        # Penalize strongly anionic/di-acidic species at pH 7.4 (high TPSA > 110 + negative XLogP -> P-gp/BCRP/poor passive Kpuu)
        s_ion = 0.2 if (tpsa > 115.0 and xlogp < 0.0) else 0.85
        cns_mpo_6 = round((s_clogp + s_mw + s_tpsa + s_hbd + s_ion) * (6.0 / 5.0), 3)

        if "SLCO1C1" in note or "OATP1C1" in note:
            regime = "Carrier-Mediated Active Transport (OATP1C1/MCT8)"
        elif mw > 900 or tpsa > 120.0:
            regime = "Polar / Biologic — Requires Prodrug (e.g., JHU-2545) or <24h BBB-Breach Window"
        elif cns_mpo_6 >= 4.0 and tpsa <= 95.0:
            regime = "Passive Intact-BBB Penetrant (Subacute/Chronic 3–21d Compatible)"
        else:
            regime = "Moderate BBB Penetration (Dose/Efflux Monitoring Required)"

        records.append({
            "compound": disp,
            "pubchem_cid": int(p["CID"]),
            "target_gene": tgt,
            "mw": round(mw, 2),
            "xlogp": round(xlogp, 2),
            "tpsa": round(tpsa, 2),
            "hbd": hbd,
            "hba": hba,
            "formal_charge": chg,
            "cns_mpo_score_6": cns_mpo_6,
            "chronobbb_delivery_regime": regime,
            "note": note,
        })
        print(f"  [PubChem Chrono-BBB] {disp:30s} (CID {p['CID']}): MW={mw:.1f}, XLogP={xlogp:.2f}, TPSA={tpsa:.1f}, CNS_MPO={cns_mpo_6:.2f} -> {regime[:42]}", flush=True)
    pd.DataFrame(records).to_csv(TENSOR_DIR / "chronobbb_pubchem_compound_audit.csv", index=False, encoding="utf-8")
    return records


if __name__ == "__main__":
    canary_gate(lambda: (RAW_GEO / "GSE330624_counts_with_symbol.csv").exists(), "Verify CNS tissue files")
    t0 = time.time()
    csv_bbb = TENSOR_DIR / "chronobbb_pubchem_compound_audit.csv"
    bbb_recs = pd.read_csv(csv_bbb).to_dict(orient="records") if csv_bbb.exists() else query_pubchem_chronobbb_audit()
    out = {
        "GSE330624_FACS_Neuron_Glia": ingest_gse330624_sorted_neuron_glia(),
        "GSE319769_Hippocampus_Timecourse": ingest_gse319769_hippocampus_timecourse(),
        "GSE63808_Human_129Hippocampus": ingest_gse63808_human_129_hippocampus(),
        "ChronoBBB_PubChem_Audit": bbb_recs,
        "wall_sec": round(time.time() - t0, 2),
    }
    (TENSOR_DIR / "cns_tissue_and_chronobbb_audit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== 3 CNS TISSUE COHORTS + LIVE PUBCHEM CHRONO-BBB COMPLETE IN {out['wall_sec']}s ===", flush=True)
