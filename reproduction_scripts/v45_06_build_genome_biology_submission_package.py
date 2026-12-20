from gate import canary_gate
"""Build Genome Biology v4.1 locally. Only verified staging files may be published."""
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import fitz
import openpyxl
import yaml
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from PIL import Image

if not __debug__:
    raise RuntimeError("Package checks require Python assertions")
sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
MS, TABLES, SCRIPTS, FIG = (ROOT / s for s in ("manuscript", "tables", "scripts", "figures_v43"))
PKG = ROOT.parent / "chronospec_pkg"
OUT = ROOT / "submission_package_GenomeBiol_v4.5"
QC = ROOT / "scratch/v45_06_gate"
HOME = Path("C:/Users/sheng")
TOOLS = HOME / ".claude/scripts"
DESKTOP = HOME / "Desktop/ChronoSpec_GenomeBiol_手稿全文中文审阅版_v4.5_正文主轴与期刊规范校准标黄.docx"
TITLE = "ChronoSpec resolves single-cell specificity dynamics and lineage swaps in acute brain injury"
TITLE_ZH = "ChronoSpec解析急性脑损伤单细胞图谱中的动态特异性与优势谱系互换"
EN = "Manuscript_ChronoSpec_GenomeBiol_v4.5_EN.docx"
ZH = EN.replace("_EN", "_ZH")
PREVIOUS = MS / "Manuscript_ChronoSpec_GenomeBiol_v4.4_ZH.md"
SI = "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.5_EN.docx"
CL = "Cover_Letter_GenomeBiol_v4.5_EN.docx"
CL_ZH = CL.replace("_EN", "_ZH")
DOCS = (EN, ZH, SI, CL, CL_ZH)
MAIN = "Main_Tables_1_to_3_ChronoSpec_GenomeBiol_v4.5_EN.docx"
BOOK = "Additional_file_1_Supplementary_Tables_S1_to_S4_v4.5.xlsx"
SOFT = "Additional_file_3_ChronoSpec_Software_v0.4.0.zip"
LEDGER = "CITATION_CLAIM_AUDIT_" + Path(EN).stem.removeprefix("Manuscript_") + ".json"
FILES = (*DOCS, MAIN, BOOK, SOFT)
MAIN_FIG_MAP = {
    1: FIG / "Fig1_ChronoSpec_Statistical_Benchmark.png",
    2: FIG / "Fig2_MultiCohort_Invariance_and_Organ_Generalization.png",
    3: FIG / "Fig3_CrossSpecies_ABI_FourWay_Remodeling_and_Swaps.png",
    4: FIG / "Fig4_ZeroBias_Orthogonal_SRI_Perturbation.png",
    5: FIG / "Fig5_Matched_Translational_Benchmark_and_ChronoBBB.png",
}
SUPP_FIG_MAP = {
    1: FIG / "SuppFig1_PerRegion_Marker_Purity_and_Cohort_QC.png",
    2: FIG / "SuppFig2_Extended_Simulation_Stratified_and_CI_Calibration.png",
    3: FIG / "SuppFig3_Causal_LOCO_Negative_Audit_and_Human129_FACS.png",
    4: FIG / "SuppFig4_Mouse_Bulk_Timecourse_and_Severity_Sensitivity.png",
    5: FIG / "SuppFig5_All11_Indications_Matched_CV_and_SameInput_Sensitivity.png",
    6: FIG / "SuppFig6_Clinical_PRISMA_Disposition_and_Target_Exemplars.png",
}
PNGS = (*MAIN_FIG_MAP.values(), *SUPP_FIG_MAP.values())
FIGURES = (*PNGS, *(p.with_suffix(".pdf") for p in PNGS))
SHEETS = [
    ("Table_S1a_12Cohorts_Atlas", "v40_Cohort_Atlas_12Cohorts_Summary", 43, "Cohort, tissue, donor and contrast summaries"),
    ("Table_S1b_66Splits_Invariance", "v40_RealData_Subcluster_Invariance_Audit", 66, "Specificity before and after subcluster splits"),
    ("Table_S2a_SimBenchmark_90k", "SimBenchmark_v40_Planted_DeltaTau_ByScenario", 163, "Simulation performance by scenario and method"),
    ("Table_S2b_CNS_Target_Atlas", "v40_Table1_Target_ChronoBBB_Exemplars", 532, "CNS target exemplars by cohort and contrast"),
    ("Table_S3a_InVivo_SRI_72Rows", "v40_Table2_Perturbation_SRI_Orthogonal", 72, "Whole-tissue and lineage-specific perturbation estimates"),
    ("Table_S3b_Causal_LOCO_Audit", "v40_Spillover_Causal_LOCO_and_Human", 39, "Leave-one-cohort-out comparisons and external validation"),
    ("Table_S4a_Matched_CV_All60", "v40_Table3_Matched_Translational_Benchmark", 60, "Clinical target benchmarks for both indication sets"),
    ("Table_S4b_230Trials_PRISMA", "v40_ClinicalTrials_Full_PRISMA_Ledger", 230, "Clinical trial screening and disposition"),
    ("Table_S4c_ChronoBBB_14Drugs", "v40_TableS4_ChronoBBB_Sensitivity_Ledger", 14, "Chrono-BBB compound properties and quadrant sensitivity"),
]
SRI, CV, BBB = (SHEETS[i][0] for i in (4, 6, 8))
EXCEL_ERROR = re.compile(r"#(?:N/A|REF!|DIV/0!|VALUE!|NAME\?|NUM!|NULL!)", re.I)
GARBLED = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]|Ã[^\s]|Â[^\s]|â[€ˆ†‰]|Î[±²³´¼£”]|Ï[„€]|锟斤拷|ï¿½|ðŸ")
RAW = re.compile(r"[\\{}$\x60^]|\*\*|≤ft[\[(]")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def source(name):
    return (MS / Path(name).with_suffix(".md")).read_text(encoding="utf-8-sig")


def read_sources():
    data = {}
    for sheet, stem, n, _ in SHEETS:
        with (TABLES / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f, strict=True))
        assert len(rows) == n + 1 and len(set(rows[0])) == len(rows[0]), sheet
        assert all(len(row) == len(rows[0]) and any(row) for row in rows), sheet
        data[sheet] = rows
    return data


def records(rows):
    return [dict(zip(rows[0], row, strict=True)) for row in rows[1:]]


# Internal run boundaries. Neither literal stars nor indices participate in emphasis matching.
SUP, ESUP, SUB, ESUB, BOLD, EBOLD, STAR = map(chr, range(1, 8))
SYMBOLS = dict(zip(
    ("Delta Sigma tau mu delta phi eta beta rho alpha lambda nu kappa perp top sum "
     "times approx le leq ge geq ne neq in notin cdot sim mid leftrightarrow rightarrow dots").split(),
    "Δ Σ τ μ δ φ η β ρ α λ ν κ ⊥ T ∑ × ≈ ≤ ≤ ≥ ≥ ≠ ≠ ∈ ∉ · ∼ | ↔ → …".split(), strict=True))
SYMBOLS.update({"min": "min", "max": "max", "log": "log", "exp": "exp",
                "!": "", ",": "\u2009", "quad": "\u2002", "qquad": "\u2003",
                "%": "%", "{": "⦃", "}": "⦄", "*": STAR, "_": "_",
                "left": "", "right": "", "Big": "", "big": ""})
ACCENTS = {"hat": "\u0302", "widehat": "\u0302", "tilde": "\u0303", "bar": "\u0304", "overline": "\u0305"}


class Math:
    """Parse groups before resolving accents, fractions and nested indices."""
    def __init__(self, value):
        self.s = value
        self.i = 0

    def group(self, level=0, end=False):
        parts = []
        while self.i < len(self.s) and self.s[self.i] != "}":
            parts.append(self.atom(level))
        if end:
            assert self.s[self.i:self.i+1] == "}", self.s
            self.i += 1
        else:
            assert self.i == len(self.s), self.s
        return "".join(parts)

    def atom(self, level):
        c = self.s[self.i]
        self.i += 1
        if c == "{":
            return self.group(level, True)
        if c in "^_":
            val = self.atom(level + 1)
            if level:
                if val == STAR:
                    return "⁎"
                if val.isdigit():
                    return val.translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉" if c == "_" else "⁰¹²³⁴⁵⁶⁷⁸⁹"))
                return "(" + val + ")"
            return SUB + val + ESUB if c == "_" else SUP + val + ESUP
        if c != "\\":
            return STAR if c == "*" else c
        m = re.match(r"[a-zA-Z]+|.", self.s[self.i:])
        assert m, self.s
        cmd = m[0]
        self.i += len(cmd)
        if cmd in SYMBOLS:
            return SYMBOLS[cmd]
        a = self.atom(level)
        if cmd in {"mathrm", "text"}:
            return a
        if cmd in {"mathbf", "boldsymbol"}:
            return BOLD + a + EBOLD
        if cmd in ACCENTS:
            if a.startswith(BOLD) and a.endswith(EBOLD):
                return a[:-1] + ACCENTS[cmd] + EBOLD
            if cmd == "widehat" and a == "Var":
                return "Va\u0302r"
            return a + ACCENTS[cmd]
        if cmd == "mathbb" and a == "E":
            return "𝔼"
        if cmd == "mathcal":
            return {"C": "𝒞", "S": "𝒮"}[a]
        if cmd == "sqrt":
            return "√(" + a + ")"
        if cmd == "frac":
            b = self.atom(level)
            return f"({a})/({b})"
        if cmd == "binom":
            return f"C({a}, {self.atom(level)})"
        raise ValueError(f"Unknown math command {cmd!r} in {self.s!r}")


def pre_sanitize_latex_for_docx(line: str) -> str:
    if line.startswith((r"\*Corresponding", r"\*共同通讯", r"\*通讯作者")):
        line = SUP + STAR + ESUP + line[2:]
    line = line.replace(r"\*", STAR)
    line = re.sub(r"\^([0-9,+\x07-]+)\^", lambda m: SUP + m[1] + ESUP, line)
    line = re.sub(r"(\$\$?)([^$\n]+?)\1", lambda m: Math(m[2]).group(), line)
    line = line.replace(chr(96), "")
    assert not re.search(r"[\\{}$^]", line), line[:200]
    return line


def spans(line):
    """Separate Markdown emphasis from literal correspondence and math stars."""
    flags = {"**": False, "*": False, BOLD: False, SUP: False, SUB: False}
    end = {ESUP: SUP, ESUB: SUB, EBOLD: BOLD}
    for tok in re.split(r"(\*\*|\*|[\x01-\x06])", pre_sanitize_latex_for_docx(line)):
        if tok in flags:
            flags[tok] = not flags[tok]
        elif tok in end:
            assert flags[end[tok]]
            flags[end[tok]] = False
        elif tok:
            yield tok.replace(STAR, "*"), flags["**"] or flags[BOLD], flags["*"], flags[SUP], flags[SUB]
    assert not any(flags.values()), line[:95]


def plain(line):
    return "".join(t[0] for t in spans(line))


def manuscript_text(name):
    """Return verbatim Markdown source so compiled DOCX matches verified Markdown 1:1."""
    return source(name)


SIZES = {"Title": 16, "Heading 2": 14, "Heading 3": 12, "Normal": 12}
JUSTIFY = WD_ALIGN_PARAGRAPH.JUSTIFY


def style_font(obj, size, bold=False):
    obj.font.name = "Times New Roman"
    obj.font.size = Pt(size)
    obj.font.bold = bold
    obj.font.color.rgb = RGBColor(0, 0, 0)
    fonts = obj._element.get_or_add_rPr().rFonts
    for attr in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        fonts.attrib.pop(qn("w:" + attr), None)
    fonts.set(qn("w:eastAsia"), "SimSun")


def document(title):
    doc = Document()
    doc.core_properties.title = title
    doc.core_properties.author = ""
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.27), Inches(11.69)
    section.top_margin = section.bottom_margin = Inches(.85)
    section.left_margin = section.right_margin = Inches(.90)
    for key, size in SIZES.items():
        sty = doc.styles[key]
        style_font(sty, size, key != "Normal")
        sty.paragraph_format.line_spacing = 2.0
        sty.paragraph_format.alignment = JUSTIFY
        for node in sty._element.xpath("./w:pPr/w:pBdr|./w:rPr/w:spacing"):
            node.getparent().remove(node)
    return doc


def normalized(s):
    return re.sub(r"\s+", " ", s).strip()


def paragraph(doc, text, style="Normal", previous=""):
    p = doc.add_paragraph(style=style)
    pf = p.paragraph_format
    pf.alignment, pf.line_spacing = JUSTIFY, 2.0
    pf.space_before = Pt(0 if style == "Normal" else 8)
    pf.space_after = Pt(5)
    pf.widow_control = True
    if style != "Normal" or text.startswith(("**Fig. ", "**Supplementary Fig. ")):
        pf.keep_with_next = True
    runs = list(spans(text))
    full = "".join(a[0] for a in runs)
    # Match complete sentences, including revised headings and numbered references.
    changes = []
    if previous and not text.startswith("[INSERT "):
        for m in re.finditer(r"[^。！？；\n]+[。！？；]*|[。！？；]+", full):
            if normalized(m[0]) and normalized(m[0]) not in previous:
                changes.append(m.span())
    cursor = 0
    for s, bold, italic, sup, sub in runs:
        stop = cursor + len(s)
        ends = [x for a, b in changes for x in (a, b) if cursor < x < stop]
        for end in sorted(set(ends + [stop])):
            r = p.add_run(full[cursor:end])
            style_font(r, SIZES[style], bold or style != "Normal")
            if italic:
                r.italic = True
            if sup:
                r.font.superscript = True
            if sub:
                r.font.subscript = True
            if r.text.strip() and any(a <= cursor < b for a, b in changes):
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            cursor = end
    assert p.text == full
    return p


def blocks(text):
    for line in text.splitlines():
        line = line.strip()
        if line and line != "---":
            m = re.match(r"^(#{1,3})\s+(.+)$", line)
            if m:
                yield ("Title", "Heading 2", "Heading 3")[len(m[1])-1], m[2]
            else:
                yield "Normal", line


def picture(doc, path, new_page):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.page_break_before = new_page
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.keep_with_next, pf.line_spacing = True, 1.0
    pf.space_before, pf.space_after = Pt(0), Pt(6)
    r = p.add_run()
    style_font(r, 12)
    with Image.open(path) as img:
        w = min(6.42, 7.42 * img.width / img.height)
    r.add_picture(str(path), width=Inches(w))


def build_docx_from_md(name, output, review=False):
    doc = document(TITLE_ZH if name == ZH else TITLE)
    previous = ""
    if review:
        previous = normalized("\n".join(plain(t) for _, t in blocks(PREVIOUS.read_text(encoding="utf-8-sig"))))
    for style, text in blocks(manuscript_text(name)):
        insert = re.fullmatch(r"\[INSERT SUPPLEMENTARY FIGURE S(\d+) HERE\]", text)
        legend = re.match(r"^\*\*Fig\. (\d+) \|", text)
        if name == SI and insert:
            n = int(insert[1])
            picture(doc, SUPP_FIG_MAP[n], n > 1)
            continue
        if name in (EN, ZH) and legend:
            n = int(legend[1])
            picture(doc, MAIN_FIG_MAP[n], n > 1)
        p = paragraph(doc, text, style, previous)
        if style == "Heading 2" and text in ("Figure Legends", "Figure legends", "图注", "Supplementary Figures and Legends"):
            p.paragraph_format.page_break_before = True
        if text.startswith("$$"):
            p.paragraph_format.keep_together = True
    doc.save(output)


def sri_table(data):
    groups = defaultdict(list)
    for r in records(data[SRI]):
        groups[tuple(r[key] for key in ("dataset", "region", "time", "intervention"))].append(r)
    order = (("GSE247339", "Hippocampus", "21d", "T4"), ("GSE247339", "Cortex", "21d", "T4"),
             ("GSE180862", "Cortex", "24h", "HN"), ("GSE180862", "Hippocampus", "24h", "HN"),
             ("GSE226207", "Cortex_SWI", "3d", "INH"), ("GSE226207", "Cortex_SWI", "5d", "INH"),
             *(("GSE247339", region, time, "T4") for time in ("24h", "7d") for region in ("Hippocampus", "Cortex")))
    assert set(groups) == set(order)
    rows = [["Cohort", "Region", "Timepoint", "Intervention", "Sham / Veh / Drug (n)",
             "Whole-Tissue SRI⊥", "Lineage Range (Min to Max)", "Exact Pmin", "Whole-Tissue Two-Sided P", "Status"]]
    for key in order:
        group = groups[key]
        assert len(group) == len({r["lineage"] for r in group}) == (8 if key[0] == "GSE226207" else 7)
        w, = [r for r in group if r["lineage"] == "Whole_tissue"]
        for field in ("n_sham", "n_veh", "n_drug", "status", "p_min_achievable_twosided"):
            assert all(r[field] == w[field] for r in group), (key, field)
        counts = " / ".join(w[k] for k in ("n_sham", "n_veh", "n_drug"))
        if w["status"] == "OK":
            assert key in order[:6]
            lineages = [float(r["sri_perp"]) for r in group if r is not w]
            nv, nt = int(w["n_veh"]), int(w["n_drug"])
            floor = float(w["p_min_achievable_twosided"])
            assert math.isclose(floor, 1/math.comb(nv + nt, nt))
            assert all(floor <= float(r["p_perm_twosided"]) <= 1 for r in group)
            result = [f"{float(w['sri_perp']):+.2f}", f"{min(lineages):+.2f} to {max(lineages):+.2f}",
                      f"{floor:.4f}", f"{float(w['p_perm_twosided']):.4f}", w["status"]]
        else:
            assert key in order[6:] and w["status"] == "NA_MISSING_CONTEMPORANEOUS_SHAM"
            assert all(r[k] == "NA" for r in group for k in ("sri_perp", "p_perm_twosided", "p_min_achievable_twosided"))
            result = ["NA"] * 4 + ["No contemporaneous sham"]
        rows.append([*key, counts, *result])
    return rows


def cv_table(data):
    classes = ("L2_LogReg", "LR_LGBM_Blend_50_50", "LightGBM")
    rows = [["Classifier", "Feature Set", "Features (k)", "Out-of-Fold AUPRC (95% CI)",
             "Directional AUROC (95% CI)", "Brier Score", "Delta AUPRC vs F0 (P)", "Delta AUPRC vs F4 edgeR (P)"]]
    chosen = {}
    for r in records(data[CV]):
        if r["benchmark_subset"] != "Pure_CNS_AcuteBrainInjury_Neuroimmune":
            continue
        code = r["feature_set"].split("_")[0]
        if not re.fullmatch("F[0-6]", code):
            continue
        assert (r["n_targets"], r["n_positive_clinical"], r["n_paralog_families"]) == ("2068", "417", "1183")
        k = r["classifier"], code
        assert k not in chosen and k[0] in classes
        chosen[k] = r
    assert len(chosen) == 21
    for model in classes:
        for i in range(7):
            r = chosen[model, f"F{i}"]
            values = [model, f"F{i}", r["n_features"]]
            for score, base in (("auprc", "auprc"), ("directional_auroc", "auroc")):
                mean, lo, hi = [float(r[k]) for k in (score, base+"_95ci_low", base+"_95ci_high")]
                assert 0 <= lo <= mean <= hi <= 1
                values.append(f"{mean:.4f} ({lo:.4f}–{hi:.4f})")
            values.append(f"{float(r['brier_score']):.5f}")
            for ref in ("F0", "F4"):
                delta = float(r["delta_auprc_vs_" + ref])
                p = float(r["paired_bootstrap_p_auprc_vs_" + ref])
                assert math.isclose(delta, float(r["auprc"])-float(chosen[model, ref]["auprc"]), abs_tol=1e-12)
                assert 0 < p <= 1
                values.append(f"{delta:+.4f} ({p:.3f})" if delta else f"{delta:.4f} ({p:.3f})")
            rows.append(values)
    return rows


def drug_table(data):
    rows = [["Compound", "Target", "PubChem CID", "CNS MPO (0-6)", "Post-Injury Median τ (Min-Max)",
             "Human Subacute τ", "Quad (Med / Min / Max)", "Range Sensitivity", "Delivery and Transport Note"]]
    for r in records(data[BBB]):
        med, low, high = [float(r["tau_post_"+k]) for k in ("median", "min", "max")]
        assert 0 <= low <= med <= high <= 1
        human = r["human_subacute_tau"]
        quad = [r["quad_at_"+k] for k in ("median", "min", "max")]
        sensitive = len(set(quad)) > 1
        assert str(sensitive) == r["partition_sensitive_flag"]
        rows.append([r["compound"], r["target_gene"], r["pubchem_cid"], f"{float(r['cns_mpo_score_6']):.2f}",
                     f"{med:.3f} ({low:.3f}–{high:.3f})", human if human == "NA" else f"{float(human):.3f}",
                     " / ".join(quad), "Sensitive" if sensitive else "Stable",
                     r["chronobbb_delivery_regime"].rstrip(".") + ". " + r["note"]])
    assert len(set(r[2] for r in rows[1:])) == 14
    return rows


def element(tag, **attrs):
    node = OxmlElement("w:" + tag)
    for k, v in attrs.items():
        node.set(qn("w:" + k), str(v))
    return node


def build_main_tables_docx(path, grids):
    doc = document(TITLE)
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = Inches(16.54), Inches(11.69)
    sec.left_margin = sec.right_margin = Inches(.65)
    sec.top_margin = sec.bottom_margin = Inches(.55)
    captions = [
        "Split-vehicle Ledoit-Wolf orthogonal state reversal across three *in vivo* CNS perturbation studies",
        "Matched-classifier clinical progression benchmark for 2,068 pure-CNS targets in Open Targets Platform v4",
        "Chrono-BBB physicochemical triage and cross-cohort post-injury specificity sensitivity for 14 compounds"]
    notes = [
        "The range excludes whole tissue. NA indicates that no contemporaneous sham was available. The exact two-sided permutation floor is the reciprocal of the number of donor label assignments. The intact group served as the reference for GSE226207.",
        "The 417 clinical positives and remaining targets span 1,183 paralog families. Five-fold Leave-One-Paralog-Family-Out cross-validation kept families intact. Differences use 1,000 paired family bootstraps. F0 uses static covariates. F1–F5 add static Yanai τ, seismic, differential expression with hub and pathway features, edgeR dynamic τ or ChronoSpec features, respectively. F6 adds ChronoSpec to F3.",
        "Quadrants are reported at the median, minimum and maximum post-injury τ. Sensitive compounds change quadrant across this range. NA indicates unavailable human subacute specificity. Human subacute specificity in Table 3 reflects the static subacute stratum fit (for example, FOLH1 τ = 0.962), whereas Fig. 5e plots the paired two-arm longitudinal contrast estimate (τ = 0.989 to 0.986)."]
    widths = [(12, 12, 8, 9, 10, 10, 13, 7, 9, 10), (17, 7, 7, 17, 17, 9, 13, 13), (13, 6, 8, 6, 13, 7, 10, 8, 29)]
    for i, (rows, cap, note, ratios) in enumerate(zip(grids, captions, notes, widths, strict=True)):
        if not i:
            paragraph(doc, TITLE, "Title")
        p = paragraph(doc, f"Table {i+1}. {cap}", "Heading 2")
        p.paragraph_format.page_break_before = i != 0
        table = doc.add_table(rows=0, cols=len(ratios))
        table.autofit = False
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        borders = element("tblBorders")
        for side in ("top", "bottom"):
            borders.append(element(side, val="single", sz="12", color="000000"))
        table._tbl.tblPr.insert_element_before(borders, "w:tblLayout", "w:tblLook")
        for col, width in zip(table.columns, ratios):
            col.width = Inches(15.20 * width / sum(ratios))
        for j, values in enumerate(rows):
            row = table.add_row()
            pr = row._tr.get_or_add_trPr()
            pr.append(element("cantSplit"))
            if j == 0:
                pr.append(element("tblHeader"))
            for k, (cell, val) in enumerate(zip(row.cells, values, strict=True)):
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                if not j:
                    line = element("tcBorders")
                    line.append(element("bottom", val="single", sz="7", color="000000"))
                    cell._tc.get_or_add_tcPr().insert_element_before(line, "w:vAlign")
                p = cell.paragraphs[0]
                pf = p.paragraph_format
                pf.alignment = WD_ALIGN_PARAGRAPH.LEFT if k == 0 or (i == 2 and k == 8) else WD_ALIGN_PARAGRAPH.CENTER
                pf.line_spacing = 1.1
                pf.space_before = pf.space_after = Pt(3.5 if i != 2 else 2.5)
                pf.keep_with_next = not j
                sub = "⊥" if val.endswith("SRI⊥") else "min" if val == "Exact Pmin" else ""
                style_font(p.add_run(val[:-len(sub)] if sub else val), 10.5, not j)
                if sub:
                    rr = p.add_run(sub)
                    style_font(rr, 10.5, True)
                    rr.font.subscript = True
        paragraph(doc, note).paragraph_format.space_before = Pt(6)
    doc.save(path)


def excel_value(v):
    if v.strip().lower() in {"", "na", "n/a", "nan", "null", "#n/a"}:
        return None
    assert not EXCEL_ERROR.search(v) and not GARBLED.search(v) and len(v) <= 32767
    if re.fullmatch(r"[+-]?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?", v):
        if v.lstrip("+-").isdigit():
            return int(v) if len(v) < 16 else v
        if math.isfinite(float(v)):
            return float(v)
    return v


def workbook_rows(data):
    authors = "Jiangtao Sheng, Weiqiang Chen"
    url = "https://github.com/SJT503/NeuroImmune_Virtual_Biotech"
    assert all(t in source(EN) for t in [TITLE, *authors.split(", "), url, "v0.4.0", "MIT License"])
    intro = [["Field or worksheet", "Description"],
             ["Manuscript title", TITLE], ["Manuscript version", "v4.5"],
             ["Corresponding authors", authors], ["Software", "chronospec v0.4.0"],
             ["License", "MIT License"], ["Source repository", url]]
    for sheet, _, n, description in SHEETS:
        intro.append([sheet, f"{description} ({n:,} rows)"])
    result = {"README_Overview": intro}
    for name, rows in data.items():
        result[name] = [[excel_value(c) for c in r] for r in rows]
    return result


def build_supplementary_xlsx(path, expected):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    header = PatternFill("solid", fgColor="173751")
    band = PatternFill("solid", fgColor="EBF4F5")
    fonts = [Font(name="Calibri", size=11, color="173751"),
             Font(name="Calibri", size=11, color="FFFFFF", bold=True)]
    align = Alignment(wrap_text=True, vertical="center")
    for name, rows in expected.items():
        sheet = wb.create_sheet(name)
        intro = name == "README_Overview"
        sheet.freeze_panes = "A2"
        sheet.sheet_view.showGridLines = False
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
        sheet.sheet_properties.tabColor = "173751" if intro else "17766F"
        widths = []
        for index, col in enumerate(zip(*rows, strict=True), 1):
            max_chars = max(18 if isinstance(x, float) else len(str(x or "")) for x in col)
            width = min(105 if intro else 70, max(13, max_chars+4))
            widths.append(width)
            sheet.column_dimensions[get_column_letter(index)].width = width
        for j, row in enumerate(rows, 1):
            sheet.append(row)
            lines = 1
            for cell, width in zip(sheet[j], widths):
                cell.font = fonts[int(j == 1)]
                cell.alignment = align
                if j == 1 or j % 2 == 0:
                    cell.fill = header if j == 1 else band
                if isinstance(cell.value, str):
                    cell.data_type = "s"
                    lines = max(lines, sum(max(1, math.ceil(len(t)/(width*.82))) for t in cell.value.split("\n")))
            sheet.row_dimensions[j].height = min(409, max(32 if j == 1 else 22, 16*lines+6))
        if not intro:
            sheet.auto_filter.ref = sheet.dimensions
        else:
            sheet["B7"].hyperlink = sheet["B7"].value
            for rownum in range(8, len(rows)+1):
                c = sheet.cell(rownum, 1)
                c.hyperlink = openpyxl.worksheet.hyperlink.Hyperlink(ref=c.coordinate, location=f"'{c.value}'!A1")
                c.font = Font(name="Calibri", size=11, color="146760", underline="single")
    wb.save(path)


def verify_book(path, expected):
    wb = openpyxl.load_workbook(path, data_only=False)
    assert wb.sheetnames == list(expected) and len(wb.sheetnames) == 10
    count = 0
    for ws in wb:
        assert ws.freeze_panes == "A2"
        rows = expected[ws.title]
        assert ws.max_row == len(rows) > 1 and ws.max_column == len(rows[0])
        for cells, wanted in zip(ws.iter_rows(), rows, strict=True):
            for c, val in zip(cells, wanted, strict=True):
                assert c.data_type not in ("f", "e") and not EXCEL_ERROR.search(str(c.value))
                if isinstance(val, float):
                    assert math.isclose(c.value, val, rel_tol=2e-15, abs_tol=0), (ws.title, c.coordinate, c.value, val)
                else:
                    assert c.value == val, (ws.title, c.coordinate, c.value, val)
                count += 1
    print("XLSX: 10 sheets,", count, "cells verified including headers and blanks")
    wb.close()


BAD_NAMES = {"__pycache__", ".pytest_cache", ".git", ".mypy_cache", ".ruff_cache", ".benchmarks",
             ".venv", ".gate_passed", ".coverage", "build", "dist", "memory.md", "session-log.md",
             "gate_config.yaml", ".ds_store", "thumbs.db", "id_rsa", "id_ed25519", ".netrc"}
SECRET = re.compile(rb"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|(?:AKIA|ASIA)[0-9A-Z]{16}\b|"
                    rb"(?:gh[pousr]_|github_pat_|sk-(?:proj-)?)[A-Za-z0-9_-]{25,}|"
                    rb"(?i:(?:api[_-]?key|password|secret|access[_-]?token)\s*[:=]\s*['\x22][^'\x22\s]{8,}['\x22])")


def excluded(name):
    return any(s in BAD_NAMES or s.startswith((".preflight", ".env", "credentials", "secrets"))
               or s.endswith((".egg-info", ".pyc", ".pyo", ".pem", ".key", ".p12", ".pfx", ".cache"))
               for s in name.lower().split("/"))


def archive_sources():
    items = {}
    for p in sorted(PKG.rglob("*")):
        name = "chronospec_pkg/" + p.relative_to(PKG).as_posix()
        if not excluded(name) and p.is_file():
            assert p.resolve().is_relative_to(PKG.resolve()) and not p.is_symlink()
            items[name] = p
    tests = "chronospec_pkg/tests/"
    requested = tests + "test_chronospec_v04.py"
    if requested not in items:
        # The upstream v0.4.0 test suite has this canonical name. Keep both paths.
        items[requested] = items[tests + "test_v40_statistical_guarantees.py"]
        print("ZIP alias:", requested, "=", items[requested].name)
    for prefix, directory, patterns in [
        ("reproduction_scripts", SCRIPTS, ("v40_*.py", "v40_*.R", "v41_*.py", "v42_*.py", "visual_tokens_v42.py", "v43_*.py", "visual_tokens_v43.py", "v44_*.py", "v45_*.py")),
        ("tables_v40", TABLES, ("v40_*.csv", "SimBenchmark_v40_*.csv")),
    ]:
        for pattern in patterns:
            matches = sorted(directory.glob(pattern))
            assert matches, pattern
            for p in matches:
                assert p.is_file() and p.resolve().parent == directory and not p.is_symlink()
                items[prefix + "/" + p.name] = p
    assert 'version = "0.4.0"' in items["chronospec_pkg/pyproject.toml"].read_text("utf8")
    assert "reproduction_scripts/" + Path(__file__).name in items
    return items


def build_software_zip(path):
    items = archive_sources()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name, p in items.items():
            assert not excluded(name) and p.stat().st_size > 0, name
            z.write(p, name)
    with zipfile.ZipFile(path) as z:
        assert sorted(z.namelist()) == sorted(items)
        for name in z.namelist():
            assert not excluded(name) and ".." not in name.split("/") and not name.startswith("/")
            blob = z.read(name)
            assert blob == items[name].read_bytes(), name
            assert not SECRET.search(blob), "Secret-like content in " + name
        print("ZIP: verified byte-for-byte, package/scripts/CSVs:",
              *(sum(n.startswith(s) for n in items) for s in ("chronospec_pkg/", "reproduction_scripts/", "tables_v40/")))


def sync_ledger(folder):
    spec = importlib.util.spec_from_file_location("cf", TOOLS / "citation_claim_fidelity_gate.py")
    cf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cf)
    ledger = json.loads((MS / "CITATION_CLAIM_AUDIT_v45.json").read_text("utf8"))
    ms_refs, ms_cites = cf.parse_manuscript_references_and_citations(source(EN))
    refs, cites = cf.parse_manuscript_references_and_citations(cf._extract_doc_text(folder / EN))
    assert set(refs) == set(ms_refs) == set(cites) == {int(e["ref_num"]) for e in ledger["references"]}
    assert len(refs) == len(ledger["references"]) == ledger["total_references"]
    for entry in ledger["references"]:
        n = int(entry["ref_num"])
        assert entry["claim_alignment_verdict"] == "ALIGNED"
        assert str(entry["pmid"] or "") == refs[n]["pmid"] == ms_refs[n]["pmid"], n
        assert (entry["doi"] or "").lower() == refs[n]["doi"].lower() == ms_refs[n]["doi"].lower(), n
        assert len(cites[n]) == len(ms_cites[n]) > 0
        assert sorted(entry["citing_sentence_fingerprints"]) == sorted(cf._norm_sent_fingerprint(s) for s in ms_cites[n]), n
        entry["citing_sentences_en"] = cites[n]
        entry["citing_sentence_fingerprints"] = sorted(cf._norm_sent_fingerprint(s) for s in cites[n])
    ledger["manuscript"] = str(OUT / EN)
    (folder / LEDGER).write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf8")
    assert cf.discover_audit_ledger(folder / EN, "") == folder / LEDGER
    print("P8j binding:", len(refs), "references,", sum(map(len, cites.values())), "citation-sentence links")


def check_figures(destination):
    assert len({p.name for p in FIGURES}) == 22
    assert not destination.is_symlink() and destination.resolve() == destination
    if destination.exists():
        assert {p.name for p in destination.iterdir()} <= {p.name for p in FIGURES}, destination
    for f in FIGURES:
        assert f.is_file() and f.resolve().parent == FIG
        dst = destination / f.name
        if dst.exists():
            assert dst.is_file() and not dst.is_symlink() and sha(f) == sha(dst), f"Kept existing figure, hash differs: {dst}"
        if f.suffix == ".png":
            with Image.open(f) as im:
                assert im.format == "PNG" and all(abs(d - 600) < .1 for d in im.info["dpi"]), f
                im.verify()
        else:
            with fitz.open(f) as pdf:
                assert len(pdf) == 1 and not pdf[0].get_images() and pdf[0].get_text().strip(), f


def publish_figures(destination):
    destination.mkdir(exist_ok=True)
    skipped = 0
    for src in FIGURES:
        dst = destination / src.name
        if dst.exists():
            skipped += 1
        else:
            with src.open("rb") as f, dst.open("xb") as out:
                shutil.copyfileobj(f, out)
        assert sha(src) == sha(dst), dst
    assert {p.name for p in destination.iterdir()} == {p.name for p in FIGURES}
    print(f"Figures: 22 SHA-256 matches, {skipped} already present, skipped")


def verify_doc(path, name, grids=None, review=False):
    doc = Document(path)
    paras = doc.paragraphs
    texts = [p.text for p in paras]
    full = "\n".join(doc._element.xpath("//w:t/text()"))
    assert not RAW.search(full) and not GARBLED.search(full), (path, RAW.search(full), GARBLED.search(full))
    highlights = doc._element.xpath("//w:highlight")
    assert (bool(highlights) == review) and all(h.get(qn("w:val")) == "yellow" for h in highlights)
    if name in (EN, CL, SI, MAIN):
        assert TITLE in "\n".join(texts)
    if name in (ZH, CL_ZH):
        assert TITLE_ZH in "\n".join(texts)
    for p in paras:
        if not p.text:
            continue
        assert p.alignment == JUSTIFY and p.paragraph_format.line_spacing == 2.0
        for r in p.runs:
            assert r.font.name == "Times New Roman" and r.font.size == Pt(SIZES[p.style.name])
            assert r._r.rPr.rFonts.get(qn("w:eastAsia")) == "SimSun"
            assert p.style.name == "Normal" or r.bold
    if name == MAIN:
        assert len(doc.tables) == 3
        for table, grid in zip(doc.tables, grids, strict=True):
            assert [[c.text for c in row.cells] for row in table.rows] == grid
            assert len(table._tbl.xpath("./w:tblPr/w:tblBorders/*")) == 2
    else:
        wanted = [plain(line) for _, line in blocks(manuscript_text(name))
                  if not line.startswith("[INSERT SUPPLEMENTARY FIGURE")]
        assert [t for t in texts if t] == wanted, name
    if name in (EN, ZH):
        assert texts[0] == (TITLE if name == EN else TITLE_ZH)
        markers = [t for t in texts if t.startswith("[INSERT ")]
        assert markers == [s for s in source(name).splitlines() if s.startswith("[INSERT ")] and len(markers) == 8
        assert len(doc._element.xpath("//w:vertAlign[@w:val='subscript']")) > 50
    if name in (EN, ZH, SI):
        authors = next(p for p in paras if p.text.startswith(("Authors:", "作者：")))
        assert [r.text for r in authors.runs if r.font.superscript] == ["1,*", "1", "1", "1", "1", "1", "2,*"]
    images = MAIN_FIG_MAP if name in (EN, ZH) else SUPP_FIG_MAP if name == SI else {}
    assert len(doc.inline_shapes) == len(images)
    for n, file in images.items():
        start = f"Supplementary Fig. S{n} |" if name == SI else f"Fig. {n} |"
        i, = [i for i, t in enumerate(texts) if t.startswith(start)]
        img, = paras[i-1]._p.xpath(".//a:blip")
        assert doc.part.related_parts[img.get(qn("r:embed"))].blob == file.read_bytes()
    print(path.name, "paragraphs", len(paras), "images", len(images), "highlights", len(highlights))
    return texts


def run_gate(label, args, cwd):
    cmd = [sys.executable, *map(str, args)]
    proc = subprocess.run(cmd, cwd=cwd, encoding="utf8", errors="replace", capture_output=True,
                          env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
    log = proc.stdout + proc.stderr
    (QC / (label + ".log")).write_text(log, encoding="utf8")
    print(label, "exit", proc.returncode, log.strip().splitlines()[-1:] if proc.returncode == 0 else log[-2500:])
    proc.check_returncode()


def gate_config(base, figures, review, hashes):
    # A separate working directory keeps the archived root configuration intact.
    paths = [base / name for name in FILES] + [review] + [figures / p.name for p in FIGURES]
    assert all(f.is_file() and f.stat().st_size and sha(f) == hashes[f.name] for f in paths)
    assert sha(base / LEDGER) == hashes[LEDGER]
    cfg = {
        "version": "v4.5",
        "files_must_exist": [str(f) for f in paths] + [str(base / LEDGER)],
        "keywords_must_have": [TITLE, TITLE_ZH, "ChronoSpec", "2,068", "v0.4.0", "90,000", "4,606"],
        "keywords_must_not_have": ["TODO", "WETLAB_PENDING", "TBD", "\ufffd", "v3.2", "v0.3.2"],
        "cross_file_consistency": [
            {"keyword": TITLE, "files": [str(base / name) for name in (EN, CL, SI, MAIN)]},
            {"keyword": TITLE_ZH, "files": [str(base / ZH), str(base / CL_ZH), str(review)]},
            *[{"keyword": token, "files": [str(base / EN), str(base / ZH), str(review)]}
              for token in ("+41.80", "33,033", "[INSERT TABLE 3 ABOUT HERE]", "[INSERT FIGURE 5 ABOUT HERE]")],
        ],
        "hash_match": [{"source": str(f), "target": str(figures / f.name)} for f in FIGURES],
        "pandoc_readable": [str(f) for f in paths if f.suffix == ".docx"],
        "custom_checks": [{"name": "SHA256 " + f.name,
                           "expr": f"hashlib.sha256(open({str(f)!r}, 'rb').read()).hexdigest() == {hashes[f.name]!r}"}
                          for f in [*paths, base / LEDGER]],
    }
    if base == OUT:
        cfg["hash_match"].extend({"source": str(MS / s), "target": str(OUT / s)} for s in (*FILES, LEDGER))
    (QC / "gate_config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf8")
    run_gate("project_final" if base == OUT else "project_stage",
             [TOOLS / "project_gate.py", "v4.5"], QC)


def preflight():
    assert ROOT.name == "flagship_paper" and ROOT.parent.name == "NeuroImmune_Virtual_Biotech"
    assert DESKTOP.parent.is_dir() and shutil.which("pandoc")
    assert all(p.resolve() == p for p in (MS, QC, OUT, OUT / "figures", DESKTOP))
    if OUT.exists():
        assert {p.name for p in OUT.iterdir()} <= {*FILES, LEDGER, "figures"}, "Unexpected existing file, left untouched"
    contract = json.loads((MS / "MANUSCRIPT_STATE_v45.json").read_text("utf8"))["story_contract"]
    assert (contract["locked_title"], contract["locked_title_zh"]) == (TITLE, TITLE_ZH)
    assert PREVIOUS.is_file() and all(source(name).strip() for name in DOCS)
    check_figures(OUT / "figures")
    # A one-paragraph DOCX round trip exercises the nested math path before the full build.
    doc = document(TITLE)
    equation = next(l for l in source(EN).splitlines() if l.startswith("$$") and r"\boldsymbol" in l)
    paragraph(doc, equation)
    buf = BytesIO()
    doc.save(buf)
    assert Document(buf).paragraphs[0].text == plain(equation)
    return read_sources()


def publish(src, dst):
    assert dst.resolve() == dst
    with tempfile.NamedTemporaryFile(dir=dst.parent, prefix=".v45-", delete=False) as f:
        tmp = Path(f.name)
        with src.open("rb") as stream:
            shutil.copyfileobj(stream, f)
    try:
        assert sha(tmp) == sha(src)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    QC.mkdir(parents=True, exist_ok=True)
    # Windows refuses a second exclusive create while the handle is open.
    with tempfile.NamedTemporaryFile(dir=QC, prefix="build-", suffix=".lock") as lock:
        assert len(list(QC.glob("build-*.lock"))) == 1, "Another builder is running"
        data = canary_gate(preflight, "v4.5 source counts, 22 figure checks and Word equation round trip")
        grids = [sri_table(data), cv_table(data), drug_table(data)]
        expected = workbook_rows(data)
        for name in DOCS:
            build_docx_from_md(name, QC / name)
        build_main_tables_docx(QC / MAIN, grids)
        build_supplementary_xlsx(QC / BOOK, expected)
        build_software_zip(QC / SOFT)
        sync_ledger(QC)
        verify_book(QC / BOOK, expected)
        for name in (*DOCS, MAIN):
            verify_doc(QC / name, name, grids)
        run_gate("conventions", [TOOLS / "manuscript_convention_and_parity_gate.py", QC / EN,
                 "--zh", QC / ZH, "--state", MS / "MANUSCRIPT_STATE_v45.json",
                 "--numbers-ledger", MS / "numbers_ledger_v45.csv"], ROOT)
        run_gate("citation_auto", [TOOLS / "citation_claim_fidelity_gate.py", QC / EN, "--require-ledger"], ROOT)
        # Format and artifact checks only. Full nine-station sign-off requires separate research records.
        run_gate("physical", [TOOLS / "submission_package_qc_gate.py", "--project-root", QC,
                 "--state", MS / "MANUSCRIPT_STATE_v45.json", "--manuscript", QC / EN, "--zh", QC / ZH,
                 "--si", QC / SI, "--cover-letter", QC / CL, "--supp-xlsx", QC / BOOK,
                 "--figures-dir", FIG, "--require-docx-placeholders", "--skip-subgates"], ROOT)
        with tempfile.TemporaryDirectory(dir=QC) as temp:
            review = Path(temp) / DESKTOP.name
            build_docx_from_md(ZH, review, review=True)
            assert verify_doc(review, ZH, review=True) == [p.text for p in Document(QC / ZH).paragraphs]
            hashes = {p.name: sha(p) for p in [*(QC / n for n in (*FILES, LEDGER)), *FIGURES, review]}
            gate_config(QC, FIG, review, hashes)
            OUT.mkdir(exist_ok=True)
            publish_figures(OUT / "figures")
            for name in (*FILES, LEDGER):
                publish(QC / name, MS / name)
                publish(QC / name, OUT / name)
                assert hashes[name] == sha(MS / name) == sha(OUT / name)
            publish(review, DESKTOP)
        assert {p.name for p in OUT.iterdir()} == {*FILES, LEDGER, "figures"}
        assert sum(p.is_file() for p in OUT.rglob("*")) == 31
        gate_config(OUT, OUT / "figures", DESKTOP, hashes)
        run_gate("citation_required", [TOOLS / "citation_claim_fidelity_gate.py", OUT / EN,
                 "--audit-ledger", MS / LEDGER, "--require-ledger"], ROOT)
        for name in (*FILES, LEDGER):
            print(name, (OUT / name).stat().st_size, "bytes")
        print("22 figures", sum(f.stat().st_size for f in FIGURES), "bytes")
        print(DESKTOP, DESKTOP.stat().st_size, "bytes")
        print("PASS: 8 deliverables + 22 figure assets + one audit ledger")


if __name__ == "__main__":
    main()

