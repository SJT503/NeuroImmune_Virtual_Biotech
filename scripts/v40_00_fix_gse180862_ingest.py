from gate import canary_gate
import json
import sys
import time
from pathlib import Path
import anndata as ad
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
TENSOR_DIR = ROOT / "data" / "stage0_tensors"
sys.path.insert(0, str(SCRIPTS_DIR))

from v32_01a_ingest_and_analyze_part1_cohorts import ingest_gse180862, RAW_MTX


def main():
    t0 = time.time()
    canary_gate(lambda: (RAW_MTX / "GSE180862").exists(), "GSE180862 raw MTX directory")

    summary = ingest_gse180862()

    # Re-write with gzip compression for compact storage
    for fname in ["GSE180862_pseudobulk.h5ad", "GSE180862_natural_history_chronospec.h5ad"]:
        p = TENSOR_DIR / fname
        a = ad.read_h5ad(p)
        a.write_h5ad(p, compression="gzip")
        print(f"  [Compressed] {fname}: {a.shape} ({p.stat().st_size / 1e6:.2f} MB)")

    # Explicit per-region canonical marker check
    pb = ad.read_h5ad(TENSOR_DIR / "GSE180862_pseudobulk.h5ad")
    X = np.asarray(pb.layers["counts"], dtype=float)
    lib = pb.obs["library_size"].to_numpy(float)
    expected = {
        "Aqp4": "ASC",
        "Gfap": "ASC",
        "P2ry12": "Resident_MG",
        "Hexb": "Resident_MG",
        "Plp1": "ODC",
        "Mbp": "ODC",
        "Pdgfra": "OPC",
        "Snap25": "NEU",
        "Syt1": "NEU",
        "Cldn5": "VASC",
    }
    for reg in ["Cortex", "Hippocampus"]:
        m_reg = (pb.obs["region"] == reg).to_numpy()
        print(f"\n[Canonical Marker Verification — GSE180862 {reg}]")
        for g, exp_lin in expected.items():
            j = pb.var_names.get_loc(g)
            cpm_by_lin = {}
            for lin in sorted(pb.obs.loc[m_reg, "lineage"].unique()):
                ml = m_reg & (pb.obs["lineage"] == lin).to_numpy()
                cpm_by_lin[lin] = float(X[ml, j].sum() / max(lib[ml].sum(), 1.0) * 1e6)
            top_lin = max(cpm_by_lin, key=cpm_by_lin.get)
            print(f"  {g:8s}: top={top_lin:12s} ({cpm_by_lin[top_lin]:8.1f} CPM) [expected={exp_lin}]")
            if top_lin != exp_lin:
                raise RuntimeError(f"MARKER FAIL in GSE180862 {reg}: {g} peaked in {top_lin}, expected {exp_lin}!")

    # Update part1_ready_cohorts_audit.json while preserving Lung & Kidney entries
    p_audit = TENSOR_DIR / "part1_ready_cohorts_audit.json"
    audit = json.loads(p_audit.read_text(encoding="utf-8")) if p_audit.exists() else {}
    audit["GSE180862_Brain"] = summary
    audit["GSE180862"] = summary
    p_audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== GSE180862 REPAIRED & VERIFIED IN {time.time() - t0:.1f}s (audit keys={list(audit.keys())}) ===")


if __name__ == "__main__":
    main()
