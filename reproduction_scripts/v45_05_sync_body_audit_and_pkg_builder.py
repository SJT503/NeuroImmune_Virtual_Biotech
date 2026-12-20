from gate import canary_gate
"""Deterministically calibrate ChronoSpec v4.5 Main Body (90:10 Acute Brain Injury Anchor + Genome Biology Official Format Sync)."""
import sys
sys.dont_write_bytecode = True
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "manuscript"
SCRIPTS = ROOT / "scripts"

TITLE_EN = "ChronoSpec resolves single-cell specificity dynamics and lineage swaps in acute brain injury"
TITLE_ZH = "ChronoSpec解析急性脑损伤单细胞图谱中的动态特异性与优势谱系互换"


def must_replace(text: str, old: str, new: str, label: str) -> str:
    cnt = text.count(old)
    assert cnt == 1, f"[{label}] Expected 1 occurrence of {old!r}, found {cnt}"
    return text.replace(old, new, 1)


def sync_all():
    # 1. State & Numbers Ledger v4.5
    state = json.loads((MS / "MANUSCRIPT_STATE_v44.json").read_text(encoding="utf-8"))
    state["submission_version"] = "v4.5-GenomeBiol-Methodology"
    state["date_locked"] = "2026-12-20"
    state["story_contract"]["locked_title"] = TITLE_EN
    state["story_contract"]["locked_title_zh"] = TITLE_ZH
    state["story_contract"]["short_running_title"] = "ChronoSpec single-cell specificity in brain injury"
    state["numbers_ledger_csv"] = "manuscript/numbers_ledger_v45.csv"
    s_json = json.dumps(state, ensure_ascii=False, indent=2) + "\n"
    (MS / "MANUSCRIPT_STATE_v45.json").write_text(s_json, encoding="utf-8")
    (MS / "MANUSCRIPT_STATE.json").write_text(s_json, encoding="utf-8")

    num_txt = (MS / "numbers_ledger_v44.csv").read_text(encoding="utf-8")
    (MS / "numbers_ledger_v45.csv").write_text(num_txt, encoding="utf-8")
    (MS / "numbers_ledger.csv").write_text(num_txt, encoding="utf-8")

    # 2. Calibrate EN Main Manuscript (v4.4 -> v4.5)
    en = (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.4_EN.md").read_text(encoding="utf-8")

    # Fix 1: Background Para 3 closing sentence (10 CNS primary cohorts + 2 external peripheral generalization atlases)
    en = must_replace(
        en,
        "We benchmarked `ChronoSpec` against donor-blocked `edgeR` [20], `limma-voom` [21], `DESeq2` [22], `ashr` [23], and `seismic` [11] across 90,000 simulated ground-truth trajectories, and applied it across 12 public transcriptomic cohorts spanning central nervous system (CNS) trauma, peripheral lung and kidney injury, *in vivo* drug perturbations, and matched-classifier clinical target prioritization.",
        "We benchmarked `ChronoSpec` against donor-blocked `edgeR` [20], `limma-voom` [21], `DESeq2` [22], `ashr` [23], and `seismic` [11] across 90,000 simulated ground-truth trajectories, and applied it across 10 central nervous system (CNS) injury, *in vivo* drug perturbation, and human neurosurgical cohorts, supplemented by two peripheral lung and kidney injury atlases (12 public cohorts in total) for external generalization verification.",
        "EN Background P3",
    )

    # Fix 2: Results Subsection 2 Heading (anchor on brain trauma first, peripheral generalization subordinate)
    en = must_replace(
        en,
        "### Macro-first additive rollup guarantees invariance and generalizes across organs",
        "### Macro-first additive rollup guarantees resolution invariance in brain trauma with peripheral generalization",
        "EN Results Sec2 Heading",
    )

    # Fix 3: Results Subsection 2 Para 2 framing & closing sentence (anti-overfitting check -> baseline for brain injury remodeling)
    en = must_replace(
        en,
        "Before examining brain trauma mechanisms, we tested out-of-the-box generalization on two peripheral injury atlases without changing hyperparameters (**Fig. 2d, e**).",
        "To verify that our neuroimmune specificity estimator is not overfitted to brain parenchyma, we performed an external out-of-the-box generalization check on two peripheral injury atlases without changing hyperparameters (**Fig. 2d, e**).",
        "EN Results Sec2 P2 Bridge",
    )
    en = must_replace(
        en,
        "Macro-first Empirical-Bayes inference therefore generalizes cleanly across organs, platforms, and injury timescales.",
        "Macro-first Empirical-Bayes inference therefore remains calibrated outside the CNS without parameter retuning, establishing a robust baseline for dissecting brain injury remodeling.",
        "EN Results Sec2 P2 Close",
    )

    # Fix 4: Discussion Para 1 closing sentence (brain trauma primary, external lung/kidney checks subordinate)
    en = must_replace(
        en,
        "On real single-cell data, macro-first additive rollup enforced exact 0.000 drift across 66 empirical subcluster splits spanning mouse brain, human brain, mouse lung, and mouse kidney, confirming general statistical utility across organs and sequencing modalities.",
        "On real single-cell data, macro-first additive rollup enforced exact 0.000 drift across 66 empirical subcluster splits in mouse and human brain trauma alongside external lung and kidney checks, securing a resolution-invariant foundation for longitudinal neuroimmune analysis.",
        "EN Discussion P1 Close",
    )

    # Fix 5: Conclusions full 3-sentence 90:10 acute-brain-injury calibration
    en = must_replace(
        en,
        "`ChronoSpec` provides a calibrated, resolution-invariant Empirical-Bayes framework for quantifying dynamic cellular specificity remodeling, recovering dominant-lineage swaps invisible to scalar indices, and scoring unbiased *in vivo* perturbation reversal across longitudinal single-cell atlases. Across 90,000 simulated trajectories and 12 public transcriptomic cohorts spanning brain, lung, and kidney injury, macro-first additive rollup and unified vector inference outperform standard count baselines while maintaining built-in negative-control guardrails. Pairing longitudinal vector remodeling with uniform blood-brain barrier sensitivity auditing establishes a reproducible foundation for prioritizing lineage-restricted, barrier-matched therapeutic targets in acute brain injury and broader inflammatory diseases.",
        "`ChronoSpec` provides a calibrated, resolution-invariant Empirical-Bayes framework tailored to resolve dynamic neuroimmune specificity remodeling, recover dominant-lineage swaps invisible to scalar indices, and score unbiased *in vivo* drug reversal in acute brain injury. Across 90,000 simulated trajectories and 10 mouse and human brain injury cohorts, supplemented by two external lung and kidney generalization atlases (12 public cohorts in total), macro-first additive rollup and unified vector inference outperform standard count baselines. Coupling longitudinal vector remodeling across 2,068 central nervous system targets with uniform blood-brain barrier sensitivity auditing enables reproducible prioritization of lineage-restricted, barrier-matched therapeutics for acute brain injury.",
        "EN Conclusions",
    )

    # Fix 6: Methods Subsection 1 opening sentence & Fig. 2 Legend Title
    en = must_replace(
        en,
        "Twelve public transcriptomic cohorts spanning central nervous system (`CNS`) injury, peripheral organ injury, *in vivo* pharmacological perturbation, and human clinical tissues were retrieved from NCBI Gene Expression Omnibus (`GEO`) (**Supplementary Table S1**).",
        "Ten public central nervous system (`CNS`) injury, *in vivo* pharmacological perturbation, and human neurosurgical cohorts, supplemented by two peripheral lung and kidney injury atlases for external generalization testing (12 public cohorts in total), were retrieved from NCBI Gene Expression Omnibus (`GEO`) (**Supplementary Table S1**).",
        "EN Methods Sec1 Open",
    )
    en = must_replace(
        en,
        "**Fig. 2 | Exact subcluster-splitting invariance and cross-organ generalization across 12 public cohorts.**",
        "**Fig. 2 | Exact subcluster-splitting invariance in brain injury and external peripheral generalization across 12 public cohorts.**",
        "EN Fig2 Legend Title",
    )

    # Fix 8: Main-manuscript Supplementary Figure Legends 1:1 parity with Additional file 2 & figures_v43
    en = must_replace(
        en,
        "**c** Quality-control distributions of donor counts, cell counts, active lineages, observable genes, and baseline $\\tau_0$ across all 12 public transcriptomic cohorts.",
        "**c** Baseline macro-lineage specificity ($\\tau_0$) distributions and sample footprints across the 10 single-cell and sorted cohorts alongside the two external bulk validation cohorts (`GSE319769` and `GSE63808`).",
        "EN SuppFig1c Legend",
    )
    en = must_replace(
        en,
        "**c** Lineage-stratified recall and realized Benjamini-Hochberg `FDP` at $q < 0.05$ across competing statistical frameworks.",
        "**c** Lineage-stratified recall and realized Benjamini-Hochberg `FDP` distributions at $q < 0.05$ across competing statistical frameworks.",
        "EN SuppFig2c Legend",
    )
    en = must_replace(
        en,
        "**a** Strictly causal zero-lookahead `LOCO-CV` held-out `RMSE` across astrocytes, microglia, and pooled glia showing lower prediction error for the parsimonious self-relaxation null model across all six comparisons.",
        "**a** Strictly causal zero-lookahead and trapezoidal `LOCO-CV` held-out `RMSE` across astrocytes, microglia, and pooled glia showing lower prediction error for the parsimonious self-relaxation null model across all six comparisons.",
        "EN SuppFig3a Legend",
    )
    en = must_replace(
        en,
        "**b** Observed versus causally predicted spillover and reactive glial trajectories across longitudinal murine TBI timepoints.",
        "**b** Longitudinal upstream spillover flux and reactive glial state trajectories across seven murine CNS cohort-regions from 0 hours to 6 months.",
        "EN SuppFig3b Legend",
    )

    # Fix 9: BMC / Genome Biology Software Availability metadata completeness (OS, Python version, scverse/AnnData, License)
    en = must_replace(
        en,
        "The open-source `ChronoSpec` Python package (`chronospec` v0.4.0, MIT License) and all reproducible simulation, real-cohort, benchmark, and figure-generation scripts are archived in `Additional file 3` and maintained at `https://github.com/SJT503/NeuroImmune_Virtual_Biotech`.",
        "The open-source `ChronoSpec` software package (`chronospec` v0.4.0; platform-independent; Python 3.10 or higher with `scverse` and `AnnData` dependencies; MIT License) is archived in `Additional file 3` and maintained at `https://github.com/SJT503/NeuroImmune_Virtual_Biotech`. All reproducible simulation, real-cohort ingestion, R `edgeR` baseline, translational benchmark, and figure-generation scripts are included in both archives.",
        "EN Software Availability Metadata",
    )

    # Update Additional file filenames to v4.5
    en = must_replace(en, "Additional_file_1_Supplementary_Tables_S1_to_S4_v4.4.xlsx", "Additional_file_1_Supplementary_Tables_S1_to_S4_v4.5.xlsx", "EN Add1")
    en = must_replace(en, "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.4_EN.docx", "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.5_EN.docx", "EN Add2")
    (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.5_EN.md").write_text(en, encoding="utf-8")

    # 3. Calibrate ZH Main Manuscript (v4.4 -> v4.5) in exact 1:1 parity
    zh = (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.4_ZH.md").read_text(encoding="utf-8")

    zh = must_replace(
        zh,
        "我们在 90,000 条预设真值模拟轨迹中将 `ChronoSpec` 与供体区组 `edgeR` [20]、`limma-voom` [21]、`DESeq2` [22]、`ashr` [23] 及 `seismic` [11] 同台对标，并将其推广至 12 个公共转录组队列，系统覆盖中枢神经创伤、外周肺肾损伤、体内药物扰动及匹配分类器临床靶点排序。",
        "我们在 90,000 条预设真值模拟轨迹中将 `ChronoSpec` 与供体区组 `edgeR` [20]、`limma-voom` [21]、`DESeq2` [22]、`ashr` [23] 及 `seismic` [11] 同台对标，并将其系统应用于涵盖脑创伤、体内药物扰动与人类神经外科组织的 10 个中枢神经系统（CNS）核心队列，同时辅以两个外周肺与肾损伤图谱（合计 12 个公共队列）完成防过拟合外部泛化验证。",
        "ZH Background P3",
    )
    zh = must_replace(
        zh,
        "### 宏观优先加性汇总保证解析不变性并泛化至外周器官",
        "### 宏观优先加性汇总保证脑创伤图谱解析不变性并通过外周泛化验证",
        "ZH Results Sec2 Heading",
    )
    zh = must_replace(
        zh,
        "在深入解析脑创伤之前，我们未调整任何超参数即检验了两个外周器官损伤图谱的跨器官泛化能力（**Fig. 2d, e**）。",
        "为确证该神经免疫特异性估计器未对脑实质产生过拟合，我们在不改超参数的前提下于两个外周损伤图谱上执行了外部泛化核验（**Fig. 2d, e**）。",
        "ZH Results Sec2 P2 Bridge",
    )
    zh = must_replace(
        zh,
        "宏观优先经验贝叶斯框架由此在多器官、多测序平台与多时间尺度上展现出稳健的通用性。",
        "宏观优先经验贝叶斯推断因此在脱离中枢微环境且零调参时仍保持稳健校准，为解析脑损伤重塑奠定了可靠统计基线。",
        "ZH Results Sec2 P2 Close",
    )
    zh = must_replace(
        zh,
        "在真实单细胞数据上，宏观优先加性汇总在横跨鼠脑、人脑、鼠肺与鼠肾的 66 项实测亚群拆分中保持 0.000 零漂移，确证了其跨器官与跨平台的普适统计价值。",
        "在真实单细胞数据上，宏观优先加性汇总在小鼠与人类脑创伤图谱及外周肺肾外部核验共 66 项实测亚群拆分中严格保持 0.000 零漂移，为纵向神经免疫重塑解析奠定了不受聚类粒度干扰的统计根基。",
        "ZH Discussion P1 Close",
    )
    zh = must_replace(
        zh,
        "`ChronoSpec` 提供了经严格校准且分辨率不变的经验贝叶斯框架，可在纵向单细胞图谱中精准量化动态细胞特异性重塑、检出标量指标漏报的优势谱系互换并无偏评估体内药物扰动逆转。横跨 90,000 条模拟轨迹与覆盖脑、肺、肾损伤的 12 个公共转录组队列，宏观优先加性汇总与统一向量推断在内置阴性对照门禁护航下全面优于常规计数基线。将纵向向量重塑与统一血脑屏障敏感性审计相结合，为急性脑损伤及更广泛炎症性疾病中优先遴选谱系受限、屏障匹配的药物靶点确立了可复现的方法学基石。",
        "`ChronoSpec` 构建了一套经严格校准且分辨率不变的经验贝叶斯统计框架，专门用于解析急性脑损伤中的神经免疫动态特异性重塑、找回标量指标漏检的优势谱系互换，并无偏量化体内药物扰动逆转。横跨 90,000 条模拟轨迹与 10 个小鼠及人类脑损伤核心队列，并辅以两个外周肺与肾损伤外部泛化图谱（合计 12 个公共队列），宏观优先加性汇总与统一向量推断全面优于常规计数基线。将覆盖 2,068 个中枢神经靶点的纵向向量重塑特征与统一血脑屏障敏感性审计深度耦合，可直接实现急性脑损伤中谱系受限且屏障匹配的精准药物靶点优先排序。",
        "ZH Conclusions",
    )
    zh = must_replace(
        zh,
        "本研究从 NCBI 基因表达综合数据库（`GEO`）共获取 12 个公共转录组队列，涵盖中枢神经系统（`CNS`）损伤、外周器官损伤、体内药理扰动与人类临床组织（**Supplementary Table S1**）。",
        "本研究从 NCBI 基因表达综合数据库（`GEO`）获取 10 个涵盖中枢神经系统（`CNS`）损伤、体内药理扰动与人类神经外科组织的公共核心队列，并辅以两个外周肺与肾损伤图谱用于外部泛化核验，合计 12 个公共转录组队列（**Supplementary Table S1**）。",
        "ZH Methods Sec1 Open",
    )
    zh = must_replace(
        zh,
        "**Fig. 2 | 12 个公共队列中的精确亚群拆分不变性与跨器官泛化验证。**",
        "**Fig. 2 | 脑损伤图谱中的精确亚群拆分不变性及 12 个公共队列的外部外周泛化验证。**",
        "ZH Fig2 Legend Title",
    )
    zh = must_replace(
        zh,
        "**c** 12 个公共转录组队列的供体数、细胞数、活跃谱系数、可观测基因数与基线 $\\tau_0$ 质控分布。",
        "**c** 10 个单细胞及分选队列与两个外部批量验证队列（`GSE319769` 与 `GSE63808`）的基线宏观谱系特异性（$\\tau_0$）分布及样本规模。",
        "ZH SuppFig1c Legend",
    )
    zh = must_replace(
        zh,
        "**c** 各对比统计框架在 $q < 0.05$ 下的谱系分层召回率与实际 Benjamini-Hochberg `FDP`。",
        "**c** 各对比统计框架在 $q < 0.05$ 下的谱系分层召回率与实际 Benjamini-Hochberg `FDP` 分布。",
        "ZH SuppFig2c Legend",
    )
    zh = must_replace(
        zh,
        "**a** 严格因果零前瞻 `LOCO-CV` 在星形胶质、小胶质与汇总胶质中的留出 `RMSE`，显示简约自我弛豫零模型在全部 6 项对比中误差最低。",
        "**a** 严格因果零前瞻与梯形积分 `LOCO-CV` 在星形胶质、小胶质与汇总胶质中的留出 `RMSE`，显示简约自我弛豫零模型在全部 6 项对比中误差最低。",
        "ZH SuppFig3a Legend",
    )
    zh = must_replace(
        zh,
        "**b** 小鼠纵向 TBI 时间点上观测与因果预测的溢出及反应性胶质轨迹。",
        "**b** 7 个小鼠 CNS 队列脑区从伤后 0 小时至 6 个月的纵向异位溢出通量与反应性胶质状态轨迹。",
        "ZH SuppFig3b Legend",
    )
    zh = must_replace(
        zh,
        "开源 `ChronoSpec` Python 软件包（`chronospec` v0.4.0，MIT 许可）及全部可复现模拟、真实队列、基准测试与出图脚本均归档于 `Additional file 3`，并托管于 `https://github.com/SJT503/NeuroImmune_Virtual_Biotech`。",
        "开源 `ChronoSpec` 软件包（`chronospec` v0.4.0；跨平台操作系统无关；编程语言 Python 3.10 及以上，兼容 `scverse` 与 `AnnData` 依赖；MIT 许可）已归档于 `Additional file 3` 并托管于 `https://github.com/SJT503/NeuroImmune_Virtual_Biotech`。全部可复现模拟、真实队列读取、R `edgeR` 基线、转化基准测试与出版级出图脚本均同步收录于上述两处归档中。",
        "ZH Software Availability Metadata",
    )
    zh = must_replace(zh, "Additional_file_1_Supplementary_Tables_S1_to_S4_v4.4.xlsx", "Additional_file_1_Supplementary_Tables_S1_to_S4_v4.5.xlsx", "ZH Add1")
    zh = must_replace(zh, "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.4_EN.docx", "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.5_EN.docx", "ZH Add2")
    (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.5_ZH.md").write_text(zh, encoding="utf-8")

    res_zh = zh.split("## 结果")[1].split("## 讨论")[0]
    cjk_cnt = len(re.findall(r"[\u4e00-\u9fff]", res_zh))
    print(f"Verified ZH Results CJK count: {cjk_cnt}")

    # 4. Additional file 2 & Cover Letters v4.5
    si = (MS / "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.4_EN.md").read_text(encoding="utf-8")
    si = must_replace(
        si,
        "all 12 public transcriptomic cohorts (53 static strata, 39 longitudinal comparisons, four bulk validations, and 33,033 practical remodeling calls)",
        "10 primary mouse and human CNS injury cohorts supplemented by two external peripheral generalization atlases (12 public cohorts in total; 53 static strata, 39 longitudinal comparisons, four bulk validations, and 33,033 practical remodeling calls)",
        "SI Overview 90:10",
    )
    si = must_replace(
        si,
        "Mechanism-resolved" if "Mechanism-resolved" in si else "**c** Human-mouse conserved remodeling overlap",
        "**c** Mechanism-resolved human-mouse conserved remodeling overlap",
        "SI SuppFig4c exact parity",
    )
    (MS / "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.5_EN.md").write_text(si, encoding="utf-8")

    # Fix 7: Cover Letters v4.5
    cl_en = (MS / "Cover_Letter_GenomeBiol_v4.4_EN.md").read_text(encoding="utf-8")
    cl_en = must_replace(
        cl_en,
        "Yet a central quantitative gap persists when analyzing longitudinal tissue injury and therapeutic perturbation atlases:",
        "Yet a central quantitative gap persists when analyzing longitudinal acute brain injury and neuroimmune perturbation atlases:",
        "CL EN Gap Sentence",
    )
    cl_en = must_replace(
        cl_en,
        "2. **Exact resolution invariance and cross-organ generalization:** Across 12 public transcriptomic cohorts (53 static strata, 39 longitudinal comparisons, 33,033 practical calls), `ChronoSpec` enforces exact 0.000 drift across 66 empirical subcluster splits spanning mouse brain, human brain, mouse lung, and mouse kidney (versus 0.411–0.916 flat Yanai drift) and generalizes out of the box to murine bleomycin lung injury (`GSE141259`) and renal ischemia-reperfusion (`GSE139107`).",
        "2. **Exact resolution invariance across 10 CNS injury cohorts with external peripheral generalization:** Across 10 mouse and human CNS injury cohorts supplemented by two external peripheral injury atlases (12 public cohorts, 53 static strata, 39 longitudinal comparisons, 33,033 practical calls), `ChronoSpec` enforces exact 0.000 drift across 66 empirical subcluster splits (versus 0.411–0.916 flat Yanai drift) and remains calibrated out of the box on murine bleomycin lung injury (`GSE141259`) and renal ischemia-reperfusion (`GSE139107`) without hyperparameter retuning.",
        "CL EN Bullet 2",
    )
    (MS / "Cover_Letter_GenomeBiol_v4.5_EN.md").write_text(cl_en, encoding="utf-8")

    cl_zh = (MS / "Cover_Letter_GenomeBiol_v4.4_ZH.md").read_text(encoding="utf-8")
    cl_zh = must_replace(
        cl_zh,
        "然而，在纵向组织损伤与体内药物扰动单细胞图谱分析中，仍存在一项悬而未决的核心方法学缺口：",
        "然而，在纵向急性脑损伤与神经免疫药物扰动单细胞图谱分析中，仍存在一项悬而未决的核心方法学缺口：",
        "CL ZH Gap Sentence",
    )
    cl_zh = must_replace(
        cl_zh,
        "2. **精确亚群拆分不变性与跨器官即插即用泛化：** 横跨 12 个公共转录组队列（53 个静态分层、39 组纵向对比、33,033 次实际重塑调用），`ChronoSpec` 在鼠脑、人脑、鼠肺与鼠肾共 66 项真实亚群拆分审计中全部实现 0.000 零漂移（平铺 Yanai 漂移达 0.411–0.916），无需调参即可泛化至小鼠博来霉素肺损伤（`GSE141259`）与肾缺血再灌注损伤（`GSE139107`）。",
        "2. **10 个中枢神经损伤队列中的精确亚群拆分不变性与外周外部泛化验证：** 横跨 10 个鼠人中枢神经损伤核心队列及两个外周损伤外部泛化图谱（合计 12 个公共队列、53 个静态分层、39 组纵向对比、33,033 次实际重塑调用），`ChronoSpec` 在全部 66 项真实亚群拆分审计中实现 0.000 零漂移（平铺 Yanai 漂移达 0.411–0.916），且无需重调超参数即可在小鼠博来霉素肺损伤（`GSE141259`）与肾缺血再灌注损伤（`GSE139107`）中保持稳健校准。",
        "CL ZH Bullet 2",
    )
    (MS / "Cover_Letter_GenomeBiol_v4.5_ZH.md").write_text(cl_zh, encoding="utf-8")

    # 5. Citation Ledger v4.5
    spec = importlib.util.spec_from_file_location("cf", Path("C:/Users/sheng/.claude/scripts/citation_claim_fidelity_gate.py"))
    cf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cf)

    ledger = json.loads((MS / "CITATION_CLAIM_AUDIT_v44.json").read_text(encoding="utf-8"))
    ms_refs, ms_cites = cf.parse_manuscript_references_and_citations(en)
    assert len(ms_refs) == 46 and set(ms_refs) == set(ms_cites) == set(range(1, 47))
    for entry in ledger["references"]:
        n = int(entry["ref_num"])
        entry["citing_sentences_en"] = ms_cites[n]
        entry["citing_sentence_fingerprints"] = sorted(cf._norm_sent_fingerprint(s) for s in ms_cites[n])
    ledger["manuscript"] = str(MS / "Manuscript_ChronoSpec_GenomeBiol_v4.5_EN.md")
    l_json = json.dumps(ledger, ensure_ascii=False, indent=2)
    (MS / "CITATION_CLAIM_AUDIT_v45.json").write_text(l_json, encoding="utf-8")
    (MS / "CITATION_CLAIM_AUDIT_ChronoSpec_GenomeBiol_v4.5_EN.json").write_text(l_json, encoding="utf-8")

    # 6. Package Builder v4.5 (reusing verified figures_v43 untouched; diffing Desktop ZH review DOCX against immediate predecessor v4.4_ZH!)
    b_txt = (SCRIPTS / "v44_06_build_genome_biology_submission_package.py").read_text(encoding="utf-8")
    b_txt = b_txt.replace("submission_package_GenomeBiol_v4.4", "submission_package_GenomeBiol_v4.5")
    b_txt = b_txt.replace("scratch/v44_06_gate", "scratch/v45_06_gate")
    b_txt = must_replace(
        b_txt,
        "ChronoSpec_GenomeBiol_手稿全文中文审阅版_v4.4_急性脑损伤主轴题要定稿标黄.docx",
        "ChronoSpec_GenomeBiol_手稿全文中文审阅版_v4.5_正文主轴与期刊规范校准标黄.docx",
        "Pkg DESKTOP",
    )
    b_txt = must_replace(
        b_txt,
        'PREVIOUS = MS / "Manuscript_ChronoSpec_GenomeBiol_v4.2_ZH.md"',
        'PREVIOUS = MS / "Manuscript_ChronoSpec_GenomeBiol_v4.4_ZH.md"',
        "Pkg PREVIOUS adjacent diff",
    )
    b_txt = b_txt.replace("_v4.4_EN", "_v4.5_EN")
    b_txt = b_txt.replace("_v4.4.xlsx", "_v4.5.xlsx")
    b_txt = b_txt.replace("MANUSCRIPT_STATE_v44.json", "MANUSCRIPT_STATE_v45.json")
    b_txt = b_txt.replace("numbers_ledger_v44.csv", "numbers_ledger_v45.csv")
    b_txt = b_txt.replace("CITATION_CLAIM_AUDIT_v44.json", "CITATION_CLAIM_AUDIT_v45.json")
    b_txt = b_txt.replace('"v4.4"', '"v4.5"')
    b_txt = b_txt.replace("v4.4 source counts", "v4.5 source counts")
    b_txt = b_txt.replace(".v44-", ".v45-")
    b_txt = must_replace(
        b_txt,
        '("v40_*.py", "v40_*.R", "v41_*.py", "v42_*.py", "visual_tokens_v42.py", "v43_*.py", "visual_tokens_v43.py", "v44_*.py")',
        '("v40_*.py", "v40_*.R", "v41_*.py", "v42_*.py", "visual_tokens_v42.py", "v43_*.py", "visual_tokens_v43.py", "v44_*.py", "v45_*.py")',
        "Pkg ZIP scripts",
    )
    (SCRIPTS / "v45_06_build_genome_biology_submission_package.py").write_text(b_txt, encoding="utf-8")
    print("Synced all v4.5 Markdowns, State, Citation Ledger, and Builder successfully.")


def main():
    canary_gate(lambda: (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.4_EN.md").is_file(), "v4.4 EN source")
    sync_all()


if __name__ == "__main__":
    main()
