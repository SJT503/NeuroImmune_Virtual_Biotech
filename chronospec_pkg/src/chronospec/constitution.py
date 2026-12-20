"""Lineage definitions, GSM metadata parsing and marker enrichment checks."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

# Fixed 9-lineage CNS Level-1 Ontology (CPE separated as ambient contamination source)
CNS_LEVEL1_LINEAGES: Tuple[str, ...] = (
    "Resident_MG",
    "Infiltrating_MonoMac",
    "Neutrophils",
    "ASC",
    "ODC",
    "OPC",
    "NEU",
    "VASC",
    "EPEN",
)

CNS_CANONICAL_MARKERS: Dict[str, Tuple[str, ...]] = {
    "Resident_MG": ("Hexb", "Tmem119", "P2ry12", "Sall1", "Csf1r", "Cx3cr1"),
    "Infiltrating_MonoMac": ("Ccr2", "Ly6c2", "Chil3", "Mrc1", "Plac8", "Ms4a7"),
    "Neutrophils": ("S100a8", "S100a9", "Ly6g", "Csf3r", "Retnlg", "Mmp9"),
    "ASC": ("Aqp4", "Aldh1l1", "Slc1a2", "Slc1a3", "Gja1", "Gfap"),
    "ODC": ("Mog", "Plp1", "Mbp", "Mag", "Mobp", "Cldn11"),
    "OPC": ("Pdgfra", "Cspg4", "Vcan", "Olig1", "Sox10"),
    "NEU": ("Snap25", "Syt1", "Rbfox3", "Slc17a7", "Gad1", "Gad2"),
    "VASC": ("Cldn5", "Flt1", "Pecam1", "Pdgfrb", "Acta2", "Rgs5"),
    "EPEN": ("Foxj1", "Dnah5", "Ccdc153", "Rarres2", "hydin"),
    "CPE_Ambient": ("Ttr", "Folr1", "Prlr", "Kl", "Kcnj13"),
}

# Marsh et al. Nature Neuroscience 2022 (PMID: 35260865) ex vivo enzymatic dissociation stress signature
MARSH_DISSOCIATION_STRESS_GENES: Tuple[str, ...] = (
    "Fos", "Fosb", "Jun", "Junb", "Jund", "Atf3", "Egr1", "Hspa1a", "Hspa1b",
    "Hsp90aa1", "Hspb1", "Dnajb1", "Socs3", "Nfkbia", "Zfp36", "Dusp1", "Btg2", "Ier2",
)

# Strict word-boundary regex preventing GSM accession digits (e.g. '7' in 'GSM7887409_Hipp21d') from matching '7d'
_GSM_STRIP_RE = re.compile(r"\bGSM\d+\b", flags=re.IGNORECASE)
_TIME_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("0h", re.compile(r"(?i)(?<![a-z0-9])(sham|intact|control|naive|ctl|0h|0hr|d0)(?![a-z0-9])")),
    ("4h", re.compile(r"(?i)(?<!\d)(4h|4hr|4hrs|4hours)(?![a-z0-9])")),
    ("6h", re.compile(r"(?i)(?<!\d)(6h|6hr|6hrs|6hours)(?![a-z0-9])")),
    ("9h", re.compile(r"(?i)(?<!\d)(9h|9hr|9hrs|9hours)(?![a-z0-9])")),
    ("12h", re.compile(r"(?i)(?<!\d)(12h|12hr|12hrs|12hours)(?![a-z0-9])")),
    ("24h", re.compile(r"(?i)(?<!\d)(24h|24hr|24hrs|24hours|1d|1dpi)(?![a-z0-9])")),
    ("42h", re.compile(r"(?i)(?<!\d)(42h|42hr|42hrs)(?![a-z0-9])")),
    ("2d", re.compile(r"(?i)(?<!\d)(48h|2d|2dpi|2days)(?![a-z0-9])")),
    ("57h", re.compile(r"(?i)(?<!\d)(57h|57hr|57hrs)(?![a-z0-9])")),
    ("3d", re.compile(r"(?i)(?<!\d)(72h|3d|3dpi|3days)(?![a-z0-9])")),
    ("84h", re.compile(r"(?i)(?<!\d)(84h|84hr|84hrs)(?![a-z0-9])")),
    ("106h", re.compile(r"(?i)(?<!\d)(106h|106hr|106hrs)(?![a-z0-9])")),
    ("5d", re.compile(r"(?i)(?<!\d)(120h|5d|5dpi|5days)(?![a-z0-9])")),
    ("7d", re.compile(r"(?i)(?<!\d)(7d|7dpi|7days)(?![a-z0-9])")),
    ("180h", re.compile(r"(?i)(?<!\d)(180h|180hr|180hrs)(?![a-z0-9])")),
    ("192h", re.compile(r"(?i)(?<!\d)(192h|192hr|192hrs|8d)(?![a-z0-9])")),
    ("14d", re.compile(r"(?i)(?<!\d)(14d|14dpi|14days)(?![a-z0-9])")),
    ("21d", re.compile(r"(?i)(?<!\d)(21d|21dpi|21days)(?![a-z0-9])")),
    ("28d", re.compile(r"(?i)(?<!\d)(28d|28dpi|28days)(?![a-z0-9])")),
    ("6w", re.compile(r"(?i)(?<!\d)(6w|6wk|6weeks|42d)(?![a-z0-9])")),
]

# Explicit multi-day tokens checked BEFORE sham/0h when an explicit post-surgery timepoint co-occurs (e.g. 'cortex21d,sham,rep3')
_EXPLICIT_TIME_FIRST = [tp for tp in _TIME_PATTERNS if tp[0] != "0h"]


def parse_timepoint_strict(sample_title: str, characteristics: str = "") -> Tuple[str, bool]:
    """Parse canonical timepoint & Sham indicator safely after stripping GSM accession IDs.

    Returns
    -------
    (timepoint_label, is_sham_or_control)
        For example, 'GSM7887403 cortex21d,sham,rep3' -> ('21d', True), NEVER '7d'!
    """
    clean = _GSM_STRIP_RE.sub(" ", f"{sample_title} ; {characteristics}")
    # Also separate attached organ prefixes like 'cortex21d' or 'hippocampus21d' or 'Hipp21d'
    clean = re.sub(r"(?i)(cortex|hippocampus|hipp|brain|lung|kidney)(\d+\s*(?:h|hr|hrs|hours|d|dpi|days|w|wk|weeks))", r"\1 \2", clean)

    is_ctrl = bool(_TIME_PATTERNS[0][1].search(clean))
    matched_tp: Optional[str] = None
    for label, pat in _EXPLICIT_TIME_FIRST:
        if pat.search(clean):
            matched_tp = label
            break
    if matched_tp is None:
        if is_ctrl:
            matched_tp = "0h"
        else:
            raise ValueError(f"Unresolvable timepoint in metadata: {sample_title!r} | {characteristics!r}")
    return matched_tp, is_ctrl


def verify_lineage_purity(
    counts_matrix: np.ndarray,
    lineages: Sequence[str],
    gene_names: Sequence[str],
    min_ratio: float = 3.0,
) -> pd.DataFrame:
    """Check canonical marker enrichment against reference lineages.

    Parameters
    ----------
    counts_matrix : array of shape (n_groups, n_genes)
        Aggregated UMI counts or library-normalized CPM per group.
    """
    gene_idx = {g.upper(): i for i, g in enumerate(gene_names)}
    lib_sizes = np.maximum(counts_matrix.sum(axis=1, keepdims=True), 1.0)
    cpm = counts_matrix / lib_sizes * 1e6

    check_pairs = [
        ("ASC", ("AQP4", "ALDH1L1", "SLC1A2"), "NEU", ("SNAP25", "SYT1", "RBFOX3")),
        ("Resident_MG", ("HEXB", "CSF1R", "P2RY12", "CX3CR1"), "NEU", ("SNAP25", "SYT1", "RBFOX3")),
        ("ODC", ("PLP1", "MBP", "MOG"), "NEU", ("SNAP25", "SYT1", "RBFOX3")),
        ("NEU", ("SNAP25", "SYT1", "RBFOX3"), "ASC", ("AQP4", "ALDH1L1", "SLC1A2")),
    ]

    lin_arr = np.asarray(lineages)
    records = []
    for target_lin, target_markers, ref_lin, _ in check_pairs:
        t_mask = lin_arr == target_lin
        r_mask = lin_arr == ref_lin
        if not np.any(t_mask) or not np.any(r_mask):
            continue
        present_m = [gene_idx[m] for m in target_markers if m in gene_idx]
        if not present_m:
            continue
        t_mean = float(cpm[np.ix_(t_mask, present_m)].mean())
        r_mean = float(cpm[np.ix_(r_mask, present_m)].mean())
        ratio = (t_mean + 1e-3) / (r_mean + 1e-3)
        records.append({
            "lineage": target_lin,
            "vs_offtarget": ref_lin,
            "target_cpm": round(t_mean, 3),
            "offtarget_cpm": round(r_mean, 3),
            "enrichment_ratio": round(ratio, 3),
            "passed_3x_gate": bool(ratio >= min_ratio),
        })
    return pd.DataFrame(records)
