from gate import canary_gate
"""Deterministically create ChronoSpec v4.3 EN/ZH Markdowns, State, Citation Ledger, and Package Builder."""
import sys
sys.dont_write_bytecode = True
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "manuscript"
SCRIPTS = ROOT / "scripts"

OLD_TITLE_EN = "ChronoSpec resolves dynamic cellular specificity and lineage swaps in acute brain injury"
NEW_TITLE_EN = "ChronoSpec resolves dynamic cell-type specificity and lineage swaps in longitudinal single-cell atlases"

OLD_TITLE_ZH = "ChronoSpec解析急性脑损伤中的动态细胞特异性重塑与优势谱系互换"
NEW_TITLE_ZH = "ChronoSpec解析纵向单细胞图谱中的动态细胞类型特异性与优势谱系互换"

NEW_ABSTRACT_EN = (
    "Tracking dynamic cell-type specificity is central to longitudinal single-cell transcriptomics, "
    "yet classical indices drift under subcluster splitting, inflate in rare lineages, and miss lineage swaps. "
    "To resolve dynamic specificity without clustering bias, we developed `ChronoSpec`, "
    "an Empirical-Bayes Python framework for donor-replicated atlases. "
    "`ChronoSpec` unifies macro-first aggregation, variance-stabilized shrinkage, vector swap testing, "
    "four-way attribution, and orthogonal perturbation-reversal scoring. "
    "Across 90,000 simulated trajectories and 12 brain, lung, and kidney cohorts, "
    "`ChronoSpec` outperforms baselines with subcluster-split invariance. "
    "In acute brain injury, `ChronoSpec` uncovers conserved human-mouse swaps and enables "
    "barrier-matched target prioritization."
)

NEW_ABSTRACT_ZH = (
    "追踪动态细胞类型特异性是纵向单细胞转录组学的核心问题，然而传统指数会随亚群细分漂移、在稀有谱系中虚高，且漏检谱系互换。"
    "为在消除聚类偏倚的前提下解析动态特异性，我们构建了面向供体重复图谱的经验贝叶斯 Python 框架 `ChronoSpec`。"
    "`ChronoSpec` 将宏观优先汇总、方差稳定收缩、向量互换检验、四分机制归因与正交扰动逆转评分融为一体。"
    "在 90,000 条模拟轨迹及涵盖脑、肺、肾的 12 个公共队列中，`ChronoSpec` 全面优于主流基线并严格保证亚群拆分不变性。"
    "在急性脑损伤中，`ChronoSpec` 揭示了保守的鼠人谱系互换，从而确立了兼顾血脑屏障匹配的靶点遴选新范式。"
)


def must_replace(text: str, old: str, new: str, label: str) -> str:
    cnt = text.count(old)
    assert cnt == 1, f"[{label}] Expected 1 occurrence of {old!r}, found {cnt}"
    return text.replace(old, new, 1)


def sync_state_and_numbers():
    state = json.loads((MS / "MANUSCRIPT_STATE_v42.json").read_text(encoding="utf-8"))
    state["submission_version"] = "v4.3-GenomeBiol-Methodology"
    state["date_locked"] = "2026-12-20"
    state["story_contract"]["locked_title"] = NEW_TITLE_EN
    state["story_contract"]["locked_title_zh"] = NEW_TITLE_ZH
    state["story_contract"]["short_running_title"] = "ChronoSpec dynamic specificity in single-cell atlases"
    state["journal_style_contract"]["abstract_format"] = "unstructured_single_paragraph"
    state["journal_style_contract"]["abstract_max_words"] = 100
    state["style_contract"]["abstract_format"] = "unstructured_single_paragraph"
    state["style_contract"]["abstract_max_words"] = 100
    state["numbers_ledger_csv"] = "manuscript/numbers_ledger_v43.csv"

    s_json = json.dumps(state, ensure_ascii=False, indent=2) + "\n"
    (MS / "MANUSCRIPT_STATE_v43.json").write_text(s_json, encoding="utf-8")
    (MS / "MANUSCRIPT_STATE.json").write_text(s_json, encoding="utf-8")

    num_txt = (MS / "numbers_ledger_v42.csv").read_text(encoding="utf-8")
    num_txt = num_txt.replace("figures_v42/", "figures_v43/").replace("scripts/v42_plot_", "scripts/v43_plot_")
    (MS / "numbers_ledger_v43.csv").write_text(num_txt, encoding="utf-8")
    (MS / "numbers_ledger.csv").write_text(num_txt, encoding="utf-8")
    print("Synced MANUSCRIPT_STATE_v43.json & numbers_ledger_v43.csv")


def sync_manuscripts_and_docs():
    # Word-count guard on EN Methodology abstract (strict <= 100 words!)
    en_wc = len(NEW_ABSTRACT_EN.replace("`", "").split())
    assert en_wc <= 100, f"Abstract word count {en_wc} exceeds Genome Biology Methodology 100-word cap!"
    print(f"Verified EN Methodology unstructured Abstract word count: {en_wc} words (<= 100 cap)")

    # 1. English Main Manuscript v4.3
    en = (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.2_EN.md").read_text(encoding="utf-8")
    en = must_replace(en, f"# {OLD_TITLE_EN}", f"# {NEW_TITLE_EN}", "EN Title")
    old_abs_en = next(l for l in en.splitlines() if l.startswith("**Background:** Secondary neuroinflammation"))
    en = must_replace(en, old_abs_en, NEW_ABSTRACT_EN, "EN Abstract")
    en = must_replace(
        en,
        "dynamic cell-type specificity; Empirical-Bayes shrinkage; lineage swap; single-cell transcriptomics; acute brain injury; neuroinflammation; perturbation reversal; blood-brain barrier",
        "cell-type specificity; Empirical Bayes; lineage swap; single-cell transcriptomics; brain injury; neuroinflammation",
        "EN Keywords concise",
    )
    en = must_replace(
        en,
        "confirming exact 0.0000 `ChronoSpec` invariance.",
        "confirming exact 0.0000 `ChronoSpec` invariance while the prior unregularized prototype dropped the rare lineage in five of five runs.",
        "EN Fig1f legend",
    )
    old_f3a_en = next(l for l in en.splitlines() if l.startswith("**a** Two-player Shapley contribution plane"))
    if "open-margin callouts" not in old_f3a_en:
        en = must_replace(
            en,
            old_f3a_en,
            old_f3a_en.rstrip(".") + "; outer-margin callouts highlight *DAPP1*, *S1pr3*, and *C3* profiled in **c**.",
            "EN Fig3a legend",
        )
    en = must_replace(
        en,
        "distinguishing seven partition-stable compounds from seven range-sensitive compounds.",
        "distinguishing seven partition-stable compounds from seven range-sensitive compounds (six representative exemplars labeled on the plane; all 14 tabulated in **Table 3** and **Supplementary Table S4**).",
        "EN Fig5d legend",
    )
    en = must_replace(en, "Additional_file_1_Supplementary_Tables_S1_to_S4_v4.2.xlsx", "Additional_file_1_Supplementary_Tables_S1_to_S4_v4.3.xlsx", "EN Add1")
    en = must_replace(en, "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.2_EN.docx", "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.3_EN.docx", "EN Add2")
    (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.3_EN.md").write_text(en, encoding="utf-8")

    # 2. Chinese Main Manuscript v4.3
    zh = (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.2_ZH.md").read_text(encoding="utf-8")
    zh = must_replace(zh, f"# {OLD_TITLE_ZH}", f"# {NEW_TITLE_ZH}", "ZH Title")
    old_abs_zh = next(l for l in zh.splitlines() if l.startswith("**背景：** 继发性神经炎症"))
    zh = must_replace(zh, old_abs_zh, NEW_ABSTRACT_ZH, "ZH Abstract")
    zh = must_replace(
        zh,
        "动态细胞类型特异性；经验贝叶斯收缩；优势谱系互换；单细胞转录组；急性脑损伤；神经炎症；药物扰动逆转；血脑屏障",
        "细胞类型特异性；经验贝叶斯；优势谱系互换；单细胞转录组；脑损伤；神经炎症",
        "ZH Keywords concise",
    )
    zh = must_replace(
        zh,
        "验证 `ChronoSpec` 0.0000 精确不变性。",
        "验证 `ChronoSpec` 0.0000 精确不变性，而早期无正则化原型在 5/5 次运行中丢失稀有谱系。",
        "ZH Fig1f legend",
    )
    old_f3a_zh = next(l for l in zh.splitlines() if l.startswith("**a** ") and "Shapley" in l and "4,606" in l)
    zh = must_replace(
        zh,
        old_f3a_zh,
        old_f3a_zh.rstrip("。") + "；外周留白标注在 **c** 中展示谱系轨迹的代表基因 *DAPP1*、*S1pr3* 与 *C3*。",
        "ZH Fig3a legend",
    )
    zh = must_replace(
        zh,
        "清晰区分 7 种分区稳定与 7 种区间敏感化合物。",
        "清晰区分 7 种分区稳定与 7 种区间敏感化合物（图面标注 6 种代表性化合物，全部 14 种完整参数见 **Table 3** 与 **Supplementary Table S4**）。",
        "ZH Fig5d legend",
    )
    zh = must_replace(zh, "Additional_file_1_Supplementary_Tables_S1_to_S4_v4.2.xlsx", "Additional_file_1_Supplementary_Tables_S1_to_S4_v4.3.xlsx", "ZH Add1")
    zh = must_replace(zh, "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.2_EN.docx", "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.3_EN.docx", "ZH Add2")
    (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.3_ZH.md").write_text(zh, encoding="utf-8")

    # 3. Additional file 2 (SI) v4.3
    si = (MS / "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.2_EN.md").read_text(encoding="utf-8")
    assert si.count(OLD_TITLE_EN) == 2
    si = si.replace(OLD_TITLE_EN, NEW_TITLE_EN)
    (MS / "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.3_EN.md").write_text(si, encoding="utf-8")

    # 4. Cover Letters EN & ZH v4.3
    cl_en = (MS / "Cover_Letter_GenomeBiol_v4.2_EN.md").read_text(encoding="utf-8")
    assert cl_en.count(OLD_TITLE_EN) == 2
    cl_en = cl_en.replace(OLD_TITLE_EN, NEW_TITLE_EN).replace("December 19, 2026", "December 20, 2026")
    (MS / "Cover_Letter_GenomeBiol_v4.3_EN.md").write_text(cl_en, encoding="utf-8")

    cl_zh = (MS / "Cover_Letter_GenomeBiol_v4.2_ZH.md").read_text(encoding="utf-8")
    assert cl_zh.count(OLD_TITLE_EN) == 2 and cl_zh.count(OLD_TITLE_ZH) == 1
    cl_zh = cl_zh.replace(OLD_TITLE_EN, NEW_TITLE_EN).replace(OLD_TITLE_ZH, NEW_TITLE_ZH).replace("2026年12月19日", "2026年12月20日")
    (MS / "Cover_Letter_GenomeBiol_v4.3_ZH.md").write_text(cl_zh, encoding="utf-8")
    print("Synced v4.3 EN/ZH Manuscripts, Additional file 2, and EN/ZH Cover Letters")


def sync_citation_ledger_and_pkg_builder():
    import importlib.util
    spec = importlib.util.spec_from_file_location("cf", Path("C:/Users/sheng/.claude/scripts/citation_claim_fidelity_gate.py"))
    cf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cf)

    ledger = json.loads((MS / "CITATION_CLAIM_AUDIT_v42.json").read_text(encoding="utf-8"))
    en_v43 = (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.3_EN.md").read_text(encoding="utf-8")
    ms_refs, ms_cites = cf.parse_manuscript_references_and_citations(en_v43)
    assert len(ms_refs) == 46 and set(ms_refs) == set(ms_cites) == set(range(1, 47))
    for entry in ledger["references"]:
        n = int(entry["ref_num"])
        entry["citing_sentences_en"] = ms_cites[n]
        entry["citing_sentence_fingerprints"] = sorted(cf._norm_sent_fingerprint(s) for s in ms_cites[n])
    ledger["manuscript"] = str(MS / "Manuscript_ChronoSpec_GenomeBiol_v4.3_EN.md")
    l_json = json.dumps(ledger, ensure_ascii=False, indent=2)
    (MS / "CITATION_CLAIM_AUDIT_v43.json").write_text(l_json, encoding="utf-8")
    (MS / "CITATION_CLAIM_AUDIT_ChronoSpec_GenomeBiol_v4.3_EN.json").write_text(l_json, encoding="utf-8")
    print("Synced CITATION_CLAIM_AUDIT_v43.json (46 refs)")

    b_txt = (SCRIPTS / "v42_06_build_genome_biology_submission_package.py").read_text(encoding="utf-8")
    b_txt = b_txt.replace("figures_v42", "figures_v43")
    b_txt = b_txt.replace("submission_package_GenomeBiol_v4.2", "submission_package_GenomeBiol_v4.3")
    b_txt = b_txt.replace("scratch/v42_06_gate", "scratch/v43_06_gate")
    b_txt = must_replace(
        b_txt,
        f'TITLE = "{OLD_TITLE_EN}"',
        f'TITLE = "{NEW_TITLE_EN}"',
        "Pkg TITLE",
    )
    b_txt = must_replace(
        b_txt,
        f'TITLE_ZH = "{OLD_TITLE_ZH}"',
        f'TITLE_ZH = "{NEW_TITLE_ZH}"',
        "Pkg TITLE_ZH",
    )
    b_txt = must_replace(
        b_txt,
        "ChronoSpec_GenomeBiol_手稿全文中文审阅版_v4.2_图表顶刊重构标黄.docx",
        "ChronoSpec_GenomeBiol_手稿全文中文审阅版_v4.3_图表精修与题要优化标黄.docx",
        "Pkg DESKTOP",
    )
    b_txt = must_replace(
        b_txt,
        'PREVIOUS = MS / "Manuscript_ChronoSpec_GenomeBiol_v4.1_ZH.md"',
        'PREVIOUS = MS / "Manuscript_ChronoSpec_GenomeBiol_v4.2_ZH.md"',
        "Pkg PREVIOUS",
    )
    b_txt = b_txt.replace("_v4.2_EN", "_v4.3_EN")
    b_txt = b_txt.replace("_v4.2.xlsx", "_v4.3.xlsx")
    b_txt = b_txt.replace("MANUSCRIPT_STATE_v42.json", "MANUSCRIPT_STATE_v43.json")
    b_txt = b_txt.replace("numbers_ledger_v42.csv", "numbers_ledger_v43.csv")
    b_txt = b_txt.replace("CITATION_CLAIM_AUDIT_v42.json", "CITATION_CLAIM_AUDIT_v43.json")
    b_txt = b_txt.replace('"v4.2"', '"v4.3"')
    b_txt = b_txt.replace("v4.2 source counts", "v4.3 source counts")
    b_txt = b_txt.replace(".v42-", ".v43-")
    b_txt = must_replace(
        b_txt,
        '("v40_*.py", "v40_*.R", "v41_*.py", "v42_*.py", "visual_tokens_v42.py")',
        '("v40_*.py", "v40_*.R", "v41_*.py", "v42_*.py", "visual_tokens_v42.py", "v43_*.py", "visual_tokens_v43.py")',
        "Pkg ZIP scripts",
    )
    (SCRIPTS / "v43_06_build_genome_biology_submission_package.py").write_text(b_txt, encoding="utf-8")
    print("Created scripts/v43_06_build_genome_biology_submission_package.py")


def main():
    canary_gate(lambda: (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.2_EN.md").is_file(), "v4.2 EN source")
    sync_state_and_numbers()
    sync_manuscripts_and_docs()
    sync_citation_ledger_and_pkg_builder()


if __name__ == "__main__":
    main()
