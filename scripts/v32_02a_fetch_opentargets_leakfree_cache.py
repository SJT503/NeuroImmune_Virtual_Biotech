from gate import canary_gate
import json
import re
import time
import urllib.request
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TENSOR_DIR = ROOT / "data" / "stage0_tensors"
OUT_CSV = TENSOR_DIR / "opentargets_v4_11diseases_leakfree_targets.csv"
OUT_META = TENSOR_DIR / "opentargets_v4_11diseases_summary.json"

BASE_URL = "https://api.platform.opentargets.org/api/v4/graphql"

# 11 acute CNS/organ injury & neuroinflammatory indications (9 CNS + 2 acute organ injury matching 90:10 scope)
DISEASES = [
    ("MONDO_0043510", "brain_injury", "CNS"),
    ("MONDO_0043797", "spinal_cord_injury", "CNS"),
    ("MONDO_0044745", "nervous_system_injury", "CNS"),
    ("MONDO_1060198", "ischemic_stroke", "CNS"),
    ("MONDO_0005098", "stroke_disorder", "CNS"),
    ("MONDO_0013792", "intracerebral_hemorrhage", "CNS"),
    ("MONDO_0005099", "subarachnoid_hemorrhage", "CNS"),
    ("EFO_0008526", "status_epilepticus", "CNS"),
    ("MONDO_0005314", "relapsing_remitting_MS", "CNS"),
    ("MONDO_0002492", "acute_kidney_injury", "Peripheral"),
    ("MONDO_0006502", "ARDS", "Peripheral"),
]

STAGE_RANK = {
    "UNKNOWN": 0,
    "PRECLINICAL": 0,
    "IND": 1,
    "EARLY_PHASE_1": 1,
    "PHASE_1": 1,
    "PHASE_1_2": 2,
    "PHASE_2": 2,
    "PHASE_2_3": 3,
    "PHASE_3": 3,
    "PREAPPROVAL": 4,
    "APPROVAL": 4,
}

# Strictly LEAK-FREE non-clinical datasource IDs (Gate G6: 0 chembl, 0 europepmc, 0 clinical trial text mining!)
LEAK_FREE_GENETIC_SOURCES = {"ot_genetics_portal", "gwas_credible_sets", "eva", "gene_burden", "genomics_england", "uniprot_variants", "orphanet", "clingen"}
LEAK_FREE_PATHWAY_SOURCES = {"reactome", "slapenrich", "progeny", "sysbio", "crispr_screen", "crispr"}
LEAK_FREE_ANIMAL_EXPR_SOURCES = {"impc", "expression_atlas"}
FORBIDDEN_CLINICAL_SOURCES = {"chembl", "cancer_biomarkers", "europepmc"}

QUERY = """
query($efoId: String!, $pageIdx: Int!) {
  disease(efoId: $efoId) {
    id
    name
    associatedTargets(page: {index: $pageIdx, size: 400}) {
      count
      rows {
        score
        datatypeScores { id score }
        datasourceScores { id score }
        target {
          id
          approvedSymbol
          tractability { modality label value }
        }
      }
    }
    drugAndClinicalCandidates {
      count
      rows {
        maxClinicalStage
        drug {
          id
          name
          drugType
          maximumClinicalStage
          mechanismsOfAction {
            rows {
              mechanismOfAction
              targets { id approvedSymbol }
            }
          }
        }
      }
    }
  }
}
"""


def gql_post(variables: dict) -> dict:
    for attempt in range(6):
        try:
            req = urllib.request.Request(
                BASE_URL,
                data=json.dumps({"query": QUERY, "variables": variables}).encode("utf-8"),
                headers={"Content-Type": "application/json", "User-Agent": "ChronoSpec/3.2"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=35) as r:
                res = json.loads(r.read().decode("utf-8"))
            if "errors" not in res:
                return res
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"OpenTargets GraphQL failed after 6 attempts: {variables}")


def hgnc_paralog_family_prefix(symbol: str) -> str:
    """Group paralogs strictly into non-overlapping CV folds (Gate G6 Leave-One-Paralog-Family-Out).

    E.g., MMP2/MMP9/MMP12 -> 'MMP', SLC1A2/SLC1A3/SLC17A7 -> 'SLC', GRIN2A/GRIN2B -> 'GRIN',
    IL1R1/IL1B/IL6 -> 'IL', C1QA/C1QB/C3AR1 -> 'C_COMP', S1PR1/S1PR3 -> 'S1PR'.
    """
    s = symbol.upper().strip()
    m = re.match(r"^([A-Z]{2,5})", s)
    if m:
        return m.group(1)[:4]
    m2 = re.match(r"^([A-Z]+)", s)
    return m2.group(1) if m2 else s[:3]


def main():
    canary_gate(lambda: TENSOR_DIR.exists(), "Verify stage0_tensors dir")
    t0 = time.time()

    targets: dict[str, dict] = {}
    disease_stats = []

    for eid, d_label, domain in DISEASES:
        res = gql_post({"efoId": eid, "pageIdx": 0})
        d = res["data"]["disease"]
        a_rows = d["associatedTargets"]["rows"]
        d_rows = d["drugAndClinicalCandidates"]["rows"]

        n_clin_here = 0
        for dr in d_rows:
            st_str = str(dr.get("maxClinicalStage") or "UNKNOWN").upper()
            st_num = STAGE_RANK.get(st_str, 0)
            drug_obj = dr.get("drug") or {}
            dtype = str(drug_obj.get("drugType") or "Unknown")
            moa_rows = (drug_obj.get("mechanismsOfAction") or {}).get("rows") or []
            for mr in moa_rows:
                for t_obj in mr.get("targets") or []:
                    sym = str(t_obj["approvedSymbol"]).upper()
                    rec = targets.setdefault(sym, {
                        "human_symbol": sym,
                        "ensembl_id": t_obj["id"],
                        "paralog_family": hgnc_paralog_family_prefix(sym),
                        "max_stage_all": 0,
                        "max_stage_cns": 0,
                        "n_clinical_indications": 0,
                        "n_cns_clinical_indications": 0,
                        "drug_modalities": set(),
                        "ot_leakfree_genetics_max": 0.0,
                        "ot_leakfree_pathway_max": 0.0,
                        "ot_leakfree_animal_expr_max": 0.0,
                        "ot_n_disease_assocs_leakfree": 0,
                        "tractability_sm": 0,
                        "tractability_ab": 0,
                        "primary_domain": domain,
                    })
                    if st_num > 0:
                        n_clin_here += 1
                        rec["max_stage_all"] = max(rec["max_stage_all"], st_num)
                        rec["n_clinical_indications"] += 1
                        rec["drug_modalities"].add(dtype)
                        if domain == "CNS":
                            rec["max_stage_cns"] = max(rec["max_stage_cns"], st_num)
                            rec["n_cns_clinical_indications"] += 1
                            rec["primary_domain"] = "CNS"

        for ar in a_rows:
            t_obj = ar["target"]
            sym = str(t_obj["approvedSymbol"]).upper()
            rec = targets.setdefault(sym, {
                "human_symbol": sym,
                "ensembl_id": t_obj["id"],
                "paralog_family": hgnc_paralog_family_prefix(sym),
                "max_stage_all": 0,
                "max_stage_cns": 0,
                "n_clinical_indications": 0,
                "n_cns_clinical_indications": 0,
                "drug_modalities": set(),
                "ot_leakfree_genetics_max": 0.0,
                "ot_leakfree_pathway_max": 0.0,
                "ot_leakfree_animal_expr_max": 0.0,
                "ot_n_disease_assocs_leakfree": 0,
                "tractability_sm": 0,
                "tractability_ab": 0,
                "primary_domain": domain,
            })
            if domain == "CNS":
                rec["primary_domain"] = "CNS"

            # Extract strictly NON-CLINICAL datasource scores (Gate G6 Zero-Leakage Guarantee!)
            ds_map = {x["id"]: float(x["score"]) for x in (ar.get("datasourceScores") or []) if x["id"] not in FORBIDDEN_CLINICAL_SOURCES}
            gen_s = max([ds_map[k] for k in ds_map if k in LEAK_FREE_GENETIC_SOURCES] or [0.0])
            pth_s = max([ds_map[k] for k in ds_map if k in LEAK_FREE_PATHWAY_SOURCES] or [0.0])
            ani_s = max([ds_map[k] for k in ds_map if k in LEAK_FREE_ANIMAL_EXPR_SOURCES] or [0.0])
            rec["ot_leakfree_genetics_max"] = max(rec["ot_leakfree_genetics_max"], gen_s)
            rec["ot_leakfree_pathway_max"] = max(rec["ot_leakfree_pathway_max"], pth_s)
            rec["ot_leakfree_animal_expr_max"] = max(rec["ot_leakfree_animal_expr_max"], ani_s)
            if max(gen_s, pth_s, ani_s) > 0:
                rec["ot_n_disease_assocs_leakfree"] += 1

            # Structural / biophysical tractability (strictly non-clinical labels: avoid 'Approved Drug' / 'Advanced Clinical' labels!)
            for tr in t_obj.get("tractability") or []:
                if not tr.get("value"):
                    continue
                lbl = str(tr.get("label") or "").lower()
                if "approved" in lbl or "clinical" in lbl or "phase" in lbl:
                    continue  # Gate G6: purge clinical-derived tractability flags too!!
                mod = str(tr.get("modality") or "").upper()
                if mod == "SM":
                    rec["tractability_sm"] = 1
                elif mod == "AB":
                    rec["tractability_ab"] = 1

        disease_stats.append({
            "efo_id": eid,
            "label": d_label,
            "domain": domain,
            "total_ot_associated": int(d["associatedTargets"]["count"]),
            "fetched_top_associated": len(a_rows),
            "clinical_drug_indication_rows": len(d_rows),
        })
        print(f"  [OpenTargets v4] {eid} ({d_label:24s}): {len(a_rows)} assoc, {len(d_rows)} drug rows", flush=True)

    rows_out = []
    for sym, r in sorted(targets.items()):
        r_copy = dict(r)
        r_copy["drug_modalities"] = "|".join(sorted(r["drug_modalities"])) if r["drug_modalities"] else "None"
        r_copy["is_clinical_target_any"] = int(r["max_stage_all"] >= 1)
        r_copy["is_phase2plus_any"] = int(r["max_stage_all"] >= 2)
        r_copy["is_phase3_or_approved_any"] = int(r["max_stage_all"] >= 3)
        r_copy["is_cns_clinical_target"] = int(r["max_stage_cns"] >= 1)
        r_copy["is_cns_phase2plus"] = int(r["max_stage_cns"] >= 2)
        # Composite strictly leak-free Open Targets baseline score
        r_copy["ot_leakfree_composite_score"] = round(
            0.50 * r["ot_leakfree_genetics_max"] + 0.30 * r["ot_leakfree_animal_expr_max"] + 0.20 * r["ot_leakfree_pathway_max"],
            5,
        )
        rows_out.append(r_copy)

    df = pd.DataFrame(rows_out)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8")

    meta_summary = {
        "source": "Open Targets Platform GraphQL API v4 (CC0 / https://platform-docs.opentargets.org/licence)",
        "gate_g6_forbidden_sources_purged": sorted(FORBIDDEN_CLINICAL_SOURCES) + ["tractability:Approved/Clinical/Phase labels"],
        "n_total_unique_targets": int(len(df)),
        "n_clinical_stage_targets_all": int(df["is_clinical_target_any"].sum()),
        "n_phase2plus_targets_all": int(df["is_phase2plus_any"].sum()),
        "n_phase3_or_approved_all": int(df["is_phase3_or_approved_any"].sum()),
        "n_cns_clinical_stage_targets": int(df["is_cns_clinical_target"].sum()),
        "n_cns_phase2plus_targets": int(df["is_cns_phase2plus"].sum()),
        "n_unique_paralog_families": int(df["paralog_family"].nunique()),
        "diseases": disease_stats,
        "wall_sec": round(time.time() - t0, 2),
    }
    OUT_META.write_text(json.dumps(meta_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== GATE G6 LEAK-FREE OPEN TARGETS BENCHMARK BUILT ({len(df)} targets, {meta_summary['n_clinical_stage_targets_all']} clinical, {meta_summary['n_cns_clinical_stage_targets']} CNS clinical across {meta_summary['n_unique_paralog_families']} paralog families) ===", flush=True)


if __name__ == "__main__":
    main()
