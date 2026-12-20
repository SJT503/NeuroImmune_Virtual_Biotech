from gate import canary_gate
"""Deterministically sync ChronoSpec v4.4 Title & 90:10 Acute-Brain-Injury-First Methodology Abstract."""
import sys
sys.dont_write_bytecode = True
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "manuscript"
SCRIPTS = ROOT / "scripts"

V43_TITLE_EN = "ChronoSpec resolves dynamic cell-type specificity and lineage swaps in longitudinal single-cell atlases"
NEW_TITLE_EN = "ChronoSpec resolves single-cell specificity dynamics and lineage swaps in acute brain injury"

V43_TITLE_ZH = "ChronoSpec解析纵向单细胞图谱中的动态细胞类型特异性与优势谱系互换"
NEW_TITLE_ZH = "ChronoSpec解析急性脑损伤单细胞图谱中的动态特异性与优势谱系互换"

V43_ABSTRACT_EN = (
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

# 88 words, 5 crisp sentences: 90% focused on Acute Brain Injury from S1 to S5; lung & kidney strictly subordinate generalization check!
NEW_ABSTRACT_EN = (
    "Targeting acute brain injury remains elusive because static single-cell specificity indices "
    "drift under subcluster splitting, inflate in rare infiltrates, and miss swaps. "
    "To resolve dynamic neuroimmune specificity, we built `ChronoSpec`, "
    "an Empirical-Bayes framework unifying macro-first shrinkage, vector swap testing, and orthogonal reversal. "
    "`ChronoSpec` outperforms baselines across 90,000 simulations and 10 brain cohorts, "
    "with external generalization verified in lung and kidney. "
    "In mouse and human brain trauma, `ChronoSpec` uncovers conserved *DAPP1* microglia-to-neutrophil swaps "
    "and selective hippocampal levothyroxine rescue. "
    "Across 2,068 central nervous system targets, `ChronoSpec` enables barrier-matched therapeutic prioritization."
)

V43_ABSTRACT_ZH = (
    "追踪动态细胞类型特异性是纵向单细胞转录组学的核心问题，然而传统指数会随亚群细分漂移、在稀有谱系中虚高，且漏检谱系互换。"
    "为在消除聚类偏倚的前提下解析动态特异性，我们构建了面向供体重复图谱的经验贝叶斯 Python 框架 `ChronoSpec`。"
    "`ChronoSpec` 将宏观优先汇总、方差稳定收缩、向量互换检验、四分机制归因与正交扰动逆转评分融为一体。"
    "在 90,000 条模拟轨迹及涵盖脑、肺、肾的 12 个公共队列中，`ChronoSpec` 全面优于主流基线并严格保证亚群拆分不变性。"
    "在急性脑损伤中，`ChronoSpec` 揭示了保守的鼠人谱系互换，从而确立了兼顾血脑屏障匹配的靶点遴选新范式。"
)

NEW_ABSTRACT_ZH = (
    "急性脑损伤的免疫靶点遴选长期受阻，原因在于静态单细胞特异性指数会随亚群细分漂移、在稀有浸润细胞中虚高，且漏检谱系互换。"
    "为精准解析神经免疫动态特异性，我们构建了经验贝叶斯框架 `ChronoSpec`，整合宏观优先收缩、向量互换检验与正交逆转评分。"
    "`ChronoSpec` 在 90,000 条模拟轨迹与 10 个脑部队列中全面优于主流基线，并顺带在肺与肾损伤中完成外部泛化验证。"
    "在小鼠与人类脑创伤中，`ChronoSpec` 揭示了跨物种保守的 *DAPP1* 小胶质-中性粒细胞互换，并分离出海马左甲状腺素的选择性救治。"
    "在 2,068 个中枢神经靶点上，`ChronoSpec` 由此确立了兼顾血脑屏障匹配的精准靶点优先排序新范式。"
)


def must_replace(text: str, old: str, new: str, label: str) -> str:
    cnt = text.count(old)
    assert cnt == 1, f"[{label}] Expected 1 occurrence of {old!r}, found {cnt}"
    return text.replace(old, new, 1)


def sync_all():
    wc = len(NEW_ABSTRACT_EN.replace("`", "").replace("*", "").split())
    assert wc <= 100, f"EN abstract {wc} words > 100!"
    print(f"Verified ABI-anchored Methodology Abstract word count: {wc} words (5 sentences, <= 100 cap)")

    # 1. State & Numbers Ledger v4.4
    state = json.loads((MS / "MANUSCRIPT_STATE_v43.json").read_text(encoding="utf-8"))
    state["submission_version"] = "v4.4-GenomeBiol-Methodology"
    state["date_locked"] = "2026-12-20"
    state["story_contract"]["locked_title"] = NEW_TITLE_EN
    state["story_contract"]["locked_title_zh"] = NEW_TITLE_ZH
    state["story_contract"]["short_running_title"] = "ChronoSpec single-cell specificity in brain injury"
    state["numbers_ledger_csv"] = "manuscript/numbers_ledger_v44.csv"
    s_json = json.dumps(state, ensure_ascii=False, indent=2) + "\n"
    (MS / "MANUSCRIPT_STATE_v44.json").write_text(s_json, encoding="utf-8")
    (MS / "MANUSCRIPT_STATE.json").write_text(s_json, encoding="utf-8")

    num_txt = (MS / "numbers_ledger_v43.csv").read_text(encoding="utf-8")
    (MS / "numbers_ledger_v44.csv").write_text(num_txt, encoding="utf-8")
    (MS / "numbers_ledger.csv").write_text(num_txt, encoding="utf-8")

    # 2. EN & ZH Main Manuscripts v4.4
    en = (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.3_EN.md").read_text(encoding="utf-8")
    en = must_replace(en, f"# {V43_TITLE_EN}", f"# {NEW_TITLE_EN}", "EN Title")
    en = must_replace(en, V43_ABSTRACT_EN, NEW_ABSTRACT_EN, "EN Abstract")
    en = must_replace(
        en,
        "cell-type specificity; Empirical Bayes; lineage swap; single-cell transcriptomics; brain injury; neuroinflammation",
        "acute brain injury; neuroinflammation; single-cell specificity; lineage swap; Empirical Bayes",
        "EN Keywords ABI-first",
    )
    en = must_replace(en, "Additional_file_1_Supplementary_Tables_S1_to_S4_v4.3.xlsx", "Additional_file_1_Supplementary_Tables_S1_to_S4_v4.4.xlsx", "EN Add1")
    en = must_replace(en, "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.3_EN.docx", "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.4_EN.docx", "EN Add2")
    (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.4_EN.md").write_text(en, encoding="utf-8")

    zh = (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.3_ZH.md").read_text(encoding="utf-8")
    zh = must_replace(zh, f"# {V43_TITLE_ZH}", f"# {NEW_TITLE_ZH}", "ZH Title")
    zh = must_replace(zh, V43_ABSTRACT_ZH, NEW_ABSTRACT_ZH, "ZH Abstract")
    zh = must_replace(
        zh,
        "细胞类型特异性；经验贝叶斯；优势谱系互换；单细胞转录组；脑损伤；神经炎症",
        "急性脑损伤；神经炎症；单细胞特异性；优势谱系互换；经验贝叶斯",
        "ZH Keywords ABI-first",
    )
    zh = must_replace(zh, "Additional_file_1_Supplementary_Tables_S1_to_S4_v4.3.xlsx", "Additional_file_1_Supplementary_Tables_S1_to_S4_v4.4.xlsx", "ZH Add1")
    zh = must_replace(zh, "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.3_EN.docx", "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.4_EN.docx", "ZH Add2")
    (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.4_ZH.md").write_text(zh, encoding="utf-8")

    # 3. Additional file 2 & Cover Letters v4.4
    si = (MS / "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.3_EN.md").read_text(encoding="utf-8")
    assert si.count(V43_TITLE_EN) == 2
    (MS / "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.4_EN.md").write_text(
        si.replace(V43_TITLE_EN, NEW_TITLE_EN), encoding="utf-8"
    )

    cl_en = (MS / "Cover_Letter_GenomeBiol_v4.3_EN.md").read_text(encoding="utf-8")
    assert cl_en.count(V43_TITLE_EN) == 2
    (MS / "Cover_Letter_GenomeBiol_v4.4_EN.md").write_text(
        cl_en.replace(V43_TITLE_EN, NEW_TITLE_EN), encoding="utf-8"
    )

    cl_zh = (MS / "Cover_Letter_GenomeBiol_v4.3_ZH.md").read_text(encoding="utf-8")
    assert cl_zh.count(V43_TITLE_EN) == 2 and cl_zh.count(V43_TITLE_ZH) == 1
    (MS / "Cover_Letter_GenomeBiol_v4.4_ZH.md").write_text(
        cl_zh.replace(V43_TITLE_EN, NEW_TITLE_EN).replace(V43_TITLE_ZH, NEW_TITLE_ZH), encoding="utf-8"
    )

    # 4. Citation Ledger v4.4
    import importlib.util
    spec = importlib.util.spec_from_file_location("cf", Path("C:/Users/sheng/.claude/scripts/citation_claim_fidelity_gate.py"))
    cf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cf)

    ledger = json.loads((MS / "CITATION_CLAIM_AUDIT_v43.json").read_text(encoding="utf-8"))
    ms_refs, ms_cites = cf.parse_manuscript_references_and_citations(en)
    assert len(ms_refs) == 46 and set(ms_refs) == set(ms_cites) == set(range(1, 47))
    for entry in ledger["references"]:
        n = int(entry["ref_num"])
        entry["citing_sentences_en"] = ms_cites[n]
        entry["citing_sentence_fingerprints"] = sorted(cf._norm_sent_fingerprint(s) for s in ms_cites[n])
    ledger["manuscript"] = str(MS / "Manuscript_ChronoSpec_GenomeBiol_v4.4_EN.md")
    l_json = json.dumps(ledger, ensure_ascii=False, indent=2)
    (MS / "CITATION_CLAIM_AUDIT_v44.json").write_text(l_json, encoding="utf-8")
    (MS / "CITATION_CLAIM_AUDIT_ChronoSpec_GenomeBiol_v4.4_EN.json").write_text(l_json, encoding="utf-8")

    # 5. Package Builder v4.4 (reusing verified figures_v43 untouched!)
    b_txt = (SCRIPTS / "v43_06_build_genome_biology_submission_package.py").read_text(encoding="utf-8")
    b_txt = b_txt.replace("submission_package_GenomeBiol_v4.3", "submission_package_GenomeBiol_v4.4")
    b_txt = b_txt.replace("scratch/v43_06_gate", "scratch/v44_06_gate")
    b_txt = must_replace(b_txt, f'TITLE = "{V43_TITLE_EN}"', f'TITLE = "{NEW_TITLE_EN}"', "Pkg TITLE")
    b_txt = must_replace(b_txt, f'TITLE_ZH = "{V43_TITLE_ZH}"', f'TITLE_ZH = "{NEW_TITLE_ZH}"', "Pkg TITLE_ZH")
    b_txt = must_replace(
        b_txt,
        "ChronoSpec_GenomeBiol_手稿全文中文审阅版_v4.3_图表精修与题要优化标黄.docx",
        "ChronoSpec_GenomeBiol_手稿全文中文审阅版_v4.4_急性脑损伤主轴题要定稿标黄.docx",
        "Pkg DESKTOP",
    )
    b_txt = b_txt.replace("_v4.3_EN", "_v4.4_EN")
    b_txt = b_txt.replace("_v4.3.xlsx", "_v4.4.xlsx")
    b_txt = b_txt.replace("MANUSCRIPT_STATE_v43.json", "MANUSCRIPT_STATE_v44.json")
    b_txt = b_txt.replace("numbers_ledger_v43.csv", "numbers_ledger_v44.csv")
    b_txt = b_txt.replace("CITATION_CLAIM_AUDIT_v43.json", "CITATION_CLAIM_AUDIT_v44.json")
    b_txt = b_txt.replace('"v4.3"', '"v4.4"')
    b_txt = b_txt.replace("v4.3 source counts", "v4.4 source counts")
    b_txt = b_txt.replace(".v43-", ".v44-")
    b_txt = must_replace(
        b_txt,
        '("v40_*.py", "v40_*.R", "v41_*.py", "v42_*.py", "visual_tokens_v42.py", "v43_*.py", "visual_tokens_v43.py")',
        '("v40_*.py", "v40_*.R", "v41_*.py", "v42_*.py", "visual_tokens_v42.py", "v43_*.py", "visual_tokens_v43.py", "v44_*.py")',
        "Pkg ZIP scripts",
    )
    (SCRIPTS / "v44_06_build_genome_biology_submission_package.py").write_text(b_txt, encoding="utf-8")
    print("Synced all v4.4 Markdowns, State, Citation Ledger, and Builder")


def main():
    canary_gate(lambda: (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.3_EN.md").is_file(), "v4.3 EN source")
    sync_all()


if __name__ == "__main__":
    main()
