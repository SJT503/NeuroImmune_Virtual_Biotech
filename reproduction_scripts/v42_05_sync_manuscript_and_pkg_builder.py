from gate import canary_gate
"""Deterministically sync ChronoSpec v4.2 EN/ZH Markdowns, Citation Ledger, and Package Builder."""
import sys
sys.dont_write_bytecode = True
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "manuscript"
SCRIPTS = ROOT / "scripts"


def must_replace(text: str, old: str, new: str, label: str) -> str:
    cnt = text.count(old)
    assert cnt == 1, f"[{label}] Expected exactly 1 occurrence of {old!r}, found {cnt}"
    return text.replace(old, new, 1)


def sync_en_manuscript():
    txt = (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.1_EN.md").read_text(encoding="utf-8")

    # Results 1: Fig. 1 panel callouts
    txt = must_replace(
        txt,
        "achieved a mean $\\Delta\\tau$ `RMSE` of 0.0805 (**Fig. 1a** and **Supplementary Fig. S2a**).",
        "achieved a mean $\\Delta\\tau$ `RMSE` of 0.0805 (**Fig. 1b, c** and **Supplementary Fig. S2a**).",
        "EN R1 rmse",
    )
    txt = must_replace(
        txt,
        "covered 96.8% of homogeneous null boundaries and 95.3% of dynamic trajectories (**Fig. 1a** and **Supplementary Fig. S2b**).",
        "covered 96.8% of homogeneous null boundaries and 95.3% of dynamic trajectories (**Fig. 1c** and **Supplementary Fig. S2b**).",
        "EN R1 ci95",
    )
    txt = must_replace(
        txt,
        "resolved two major failure modes of count models (**Fig. 1b–f**).",
        "resolved two major failure modes of count models (**Fig. 1d–f**).",
        "EN R1 p2 intro",
    )
    txt = must_replace(
        txt,
        "and 3.21% and 3.47% for the variance-stabilized scalar test (**Fig. 1b**).",
        "and 3.21% and 3.47% for the variance-stabilized scalar test (**Fig. 1e**).",
        "EN R1 fpr",
    )
    txt = must_replace(
        txt,
        "ranked first in vector `AUPRC` at 0.7706 across nine of nine scenarios (**Fig. 1c** and **Supplementary Fig. S2c, d**).",
        "ranked first in vector `AUPRC` at 0.7706 across nine of nine scenarios (**Fig. 1d** and **Supplementary Fig. S2c, d**).",
        "EN R1 auprc",
    )
    txt = must_replace(
        txt,
        "versus $+0.0429$ for `edgeR` and $+0.1000$ for `ashr` (**Fig. 1d**).",
        "versus $+0.0429$ for `edgeR` and $+0.1000$ for `ashr` (**Fig. 1e**).",
        "EN R1 shock",
    )
    txt = must_replace(
        txt,
        "versus at most 0.3% for scalar tests (**Fig. 1e**).",
        "versus at most 0.3% for scalar tests (**Fig. 1f**).",
        "EN R1 swap",
    )

    # Results 5: Fig. 5 panel callouts
    txt = must_replace(
        txt,
        "a paired bootstrap gain of $+0.052$ at $P = 0.002$ (**Fig. 5a, b**).",
        "a paired bootstrap gain of $+0.052$ at $P = 0.002$ (**Fig. 5a–c**).",
        "EN R5 gain",
    )
    txt = must_replace(
        txt,
        "with parity between `edgeR` at 0.330 and `ChronoSpec` at 0.331 (**Fig. 5a** and **Table 2**).",
        "with parity between `edgeR` at 0.330 and `ChronoSpec` at 0.331 (**Fig. 5b** and **Table 2**).",
        "EN R5 lgbm",
    )
    txt = must_replace(
        txt,
        "under a single uniform post-injury median rule (**Fig. 5c, d**, **Table 3**, and **Supplementary Table S4**).",
        "under a single uniform post-injury median rule (**Fig. 5d, e**, **Table 3**, and **Supplementary Table S4**).",
        "EN R5 bbb intro",
    )
    txt = must_replace(
        txt,
        "and `Maraviroc` and `MCC950` in Q3 (**Fig. 5c**).",
        "and `Maraviroc` and `MCC950` in Q3 (**Fig. 5d**).",
        "EN R5 bbb q3",
    )
    txt = must_replace(
        txt,
        "from $\\tau = 0.989$ to 0.986 (**Fig. 5d**),",
        "from $\\tau = 0.989$ to 0.986 (**Fig. 5e**),",
        "EN R5 folh1",
    )
    txt = must_replace(
        txt,
        "and 19 right-censored ongoing trials (**Fig. 5e** and **Supplementary Fig. S6a–d**).",
        "and 19 right-censored ongoing trials (**Fig. 5f** and **Supplementary Fig. S6a–d**).",
        "EN R5 trials",
    )

    # Figure Legends: Fig. 1, Fig. 2c, Fig. 5, SuppFig. S4d, Additional files
    old_fig1_leg = "\n".join([
        "**Fig. 1 | Planted ground-truth simulation benchmark across 90,000 donor-replicated trajectories.**",
        "**a** Specificity change ($\\Delta\\tau$) root-mean-square error (`RMSE`), Lin's concordance correlation coefficient (`CCC`), and empirical 95% confidence interval coverage across the nine core factorial scenarios (67,500 trajectories; $D \\in \\{3, 4, 8\\}$ donors per arm, $\\phi \\in \\{0.05, 0.20, 0.50\\}$), comparing `ChronoSpec` against donor-blocked `edgeR` (`prior.count = 2`), `limma-voom`, `edgeR + ashr`, `seismic`, and the prior unregularized prototype.",
        "**b** Empirical Type-I error rates ($P < 0.05$) across core nulls and acute shock regimes alongside realized Benjamini-Hochberg false discovery proportions (`FDP`) at $q < 0.05$.",
        "**c** Recall at $q < 0.05$ and vector precision-recall area (`AUPRC`) across the nine core donor-by-dispersion combinations for unified vector and scalar remodeling tests.",
        "**d** Performance under acute 3.5-fold dispersion inflation with 50% sequencing-depth loss (`S1` null bias) and trace ambient fivefold log-fold-change drift (`S2` false-call percentage).",
        "**e** Dominant-lineage swap detection rate and end-to-end four-way Shapley mechanism classification accuracy comparing unified vector testing against scalar $\\Delta\\tau$ tests.",
        "**f** Maximum absolute specificity drift under rare-lineage subcluster splitting (`S3`, nine to 25 clusters with a 60-cell rare lineage split into 30 + 30 cells), showing exact 0.0000 invariance for macro-first rollup versus substantial drift in flat estimators and rare-lineage dropout in the prior prototype.",
    ])
    new_fig1_leg = "\n".join([
        "**Fig. 1 | ChronoSpec statistical architecture and planted ground-truth simulation benchmark across 90,000 donor-replicated trajectories.**",
        "**a** Statistical workflow of `ChronoSpec` linking macro-first donor UMI rollup, donor-blocked NB-QL estimation with heteroscedastic positive-part Stein Empirical-Bayes shrinkage, dual variance-stabilized scalar and orthonormal Helmert vector remodeling tests, four-way Shapley decomposition, and split-vehicle orthogonal state reversal ($\\mathrm{SRI}_{\\perp}$).",
        "**b** Faceted ground-truth versus estimated specificity shift ($\\Delta\\tau$) scatter and 2D kernel-density contours across 7,500 representative trajectories ($D = 4$ donors per arm, $\\phi = 0.20$), annotated with nine-scenario core mean `RMSE` and Lin's `CCC` across `ChronoSpec`, donor-blocked `edgeR` (`prior.count = 2`), plug-in Yanai $\\tau$, `limma-voom`, `edgeR + ashr`, and `seismic`.",
        "**c** Distribution of scenario-level $\\Delta\\tau$ `RMSE` across all nine core donor-by-dispersion regimes (67,500 trajectories; $D \\in \\{3, 4, 8\\}$, $\\phi \\in \\{0.05, 0.20, 0.50\\}$) alongside empirical 95% confidence interval coverage (96.8% homogeneous null boundary, 95.3% dynamic remodeling).",
        "**d** Empirical vector remodeling precision-recall curves, nine-scenario mean `AUPRC` (0.7706, ranked first in nine of nine regimes), and Benjamini-Hochberg recall at $q < 0.05$ (49.71%).",
        "**e** Empirical Type-I error rates ($P < 0.05$) across flat, rare-lineage, fourfold depth-shift, core, and acute-shock nulls (`S1` null bias $+0.0193$) alongside false-call percentages at $q < 0.05$ under trace ambient fivefold fold-change drift (`S2`, 0.00% practical calls).",
        "**f** Left: end-to-end and conditional four-way Shapley mechanism accuracy alongside dominant-lineage swap recall (93.4% versus $\\le 0.3\\%$ scalar tests). Right: baseline specificity drift under rare-lineage subcluster splitting (`S3`, nine to 25 clusters splitting a 60-cell rare lineage into 30 + 30 cells), confirming exact 0.0000 `ChronoSpec` invariance.",
    ])
    txt = must_replace(txt, old_fig1_leg, new_fig1_leg, "EN Fig1 legend")

    txt = must_replace(
        txt,
        "**c** Overview of the 12-cohort public transcriptomic atlas spanning 53 static strata, 39 longitudinal comparisons, four bulk validations, and 33,033 practical remodeling calls across neural and peripheral organs.",
        "**c** Panorama of the 12-cohort public transcriptomic atlas showing continuous $\\Delta\\tau$ remodeling across 360 Ward-clustered multi-cohort orthologs and 39 longitudinal contrasts (left) paired with four-way mechanism shares and call volumes across 33,033 practical remodeling calls and external bulk validations (right).",
        "EN Fig2c legend",
    )

    old_fig5_leg = "\n".join([
        "**Fig. 5 | Matched-classifier translational target prioritization, uniform Chrono-BBB compound triage, and descriptive clinical trial audit.**",
        "**a** Five-fold `Leave-One-Paralog-Family-Out` cross-validation `AUPRC` across 2,068 observable CNS targets (417 clinical positives, 1,183 paralog families) comparing seven feature sets (`F0` through `F6`) under matched `L2` logistic regression, 50/50 linear-tree blend, and `LightGBM`.",
        "**b** Paired paralog-family cluster bootstrap $\\Delta\\mathrm{AUPRC}$ distributions (1,000 resamples) for `ChronoSpec` under `L2` logistic regression against static covariates ($+0.052$, $P = 0.002$), `edgeR` dynamic $\\tau$ ($+0.044$, $P = 0.002$), and `DE`, hub, and pathway features ($+0.033$, $P = 0.030$).",
        "**c** Uniform-rule `Chrono-BBB` sensitivity triage across 14 curated compounds plotting post-injury median target specificity (with cross-cohort minimum-to-maximum error spans) against PubChem `CNS MPO` score, distinguishing seven partition-stable compounds from seven range-sensitive compounds.",
        "**d** Cross-species cellular specificity trajectory of *FOLH1* (human TBI oligodendroglial $\\tau = 0.989$ to 0.986) contrasting polar barrier-limited `2-PMPA` (`CNS MPO` $= 2.64$) with oral thiol analog `2-MPPA` (`CNS MPO` $= 4.82$).",
        "**e** Descriptive ClinicalTrials.gov audit of 18 completed or terminated ABI molecular drug trials (four phase III efficacy failures versus 14 unflagged trials), showing non-significant separation in murine minimum post-injury target specificity (medians 0.382 versus 0.515, Mann-Whitney $P = 0.285$, Fisher exact $P = 0.576$).",
    ])
    new_fig5_leg = "\n".join([
        "**Fig. 5 | Matched-classifier translational target prioritization, uniform Chrono-BBB compound triage, and descriptive clinical trial audit.**",
        "**a** Out-of-fold empirical precision-recall curves across 2,068 observable CNS targets (417 clinical positives, 1,183 paralog families) under 5-fold `Leave-One-Paralog-Family-Out` cross-validation with matched `L2` logistic regression.",
        "**b** Matched three-classifier benchmark (`L2` logistic regression, 50/50 linear-tree blend, and `LightGBM`) showing out-of-fold `AUPRC` and 95% paralog-family bootstrap confidence intervals across all seven feature sets (`F0` through `F6`).",
        "**c** Paired paralog-family cluster bootstrap $\\Delta\\mathrm{AUPRC}$ distributions (1,000 resamples) under `L2` logistic regression comparing `ChronoSpec` against static covariates ($+0.052$, $P = 0.002$), `edgeR` dynamic $\\tau$ ($+0.044$, $P = 0.002$), and `DE`, hub, and pathway features ($+0.033$, $P = 0.030$; full combined $+0.033$, $P = 0.014$).",
        "**d** Uniform-rule `Chrono-BBB` sensitivity triage across 14 curated compounds plotting post-injury median target specificity (with cross-cohort minimum-to-maximum spans) against PubChem `CNS MPO` score, distinguishing seven partition-stable compounds from seven range-sensitive compounds.",
        "**e** Cross-species cellular specificity trajectory of *FOLH1* (human TBI oligodendroglial $\\tau = 0.989$ to 0.986) contrasting polar barrier-limited `2-PMPA` (`CNS MPO` $= 2.64$) with oral thiol analog `2-MPPA` (`CNS MPO` $= 4.82$).",
        "**f** Descriptive ClinicalTrials.gov audit of 18 completed or terminated ABI molecular drug trials (four phase III efficacy failures versus 14 unflagged trials), showing non-significant separation in murine minimum post-injury target specificity (medians 0.382 versus 0.515, Mann-Whitney $P = 0.285$, Fisher exact $P = 0.576$).",
    ])
    txt = must_replace(txt, old_fig5_leg, new_fig5_leg, "EN Fig5 legend")

    txt = must_replace(
        txt,
        "**d** Across-gene Spearman expression concordance between `GSE63808` human epileptic hippocampi and `GSE209552` human TBI cortex across remodeled versus all shared genes.",
        "**d** Transcriptome-wide expression concordance across 15,551 shared human genes between `GSE63808` epileptic hippocampi and `GSE209552` TBI cortex ($\\rho = 0.473$ across all shared genes; $\\rho = 0.102$ across 243 practically remodeled genes).",
        "EN SuppFig4d legend",
    )
    txt = must_replace(txt, "Additional_file_1_Supplementary_Tables_S1_to_S4_v4.1.xlsx", "Additional_file_1_Supplementary_Tables_S1_to_S4_v4.2.xlsx", "EN AddFile1")
    txt = must_replace(txt, "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.1_EN.docx", "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.2_EN.docx", "EN AddFile2")

    (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.2_EN.md").write_text(txt, encoding="utf-8")
    print("Synced Manuscript_ChronoSpec_GenomeBiol_v4.2_EN.md")


def sync_zh_manuscript():
    txt = (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.1_ZH.md").read_text(encoding="utf-8")

    # Results 1
    txt = must_replace(txt, "低至 0.0805（**Fig. 1a** 与 **Supplementary Fig. S2a**）。", "低至 0.0805（**Fig. 1b, c** 与 **Supplementary Fig. S2a**）。", "ZH R1 rmse")
    txt = must_replace(txt, "避免了边界欠覆盖问题（**Fig. 1a** 与 **Supplementary Fig. S2b**）。", "避免了边界欠覆盖问题（**Fig. 1c** 与 **Supplementary Fig. S2b**）。", "ZH R1 ci95")
    txt = must_replace(txt, "一举化解了计数模型的两类顽疾（**Fig. 1b–f**）。", "一举化解了计数模型的两类顽疾（**Fig. 1d–f**）。", "ZH R1 p2")
    txt = must_replace(txt, "分别为 3.21% 与 3.47%（**Fig. 1b**）。", "分别为 3.21% 与 3.47%（**Fig. 1e**）。", "ZH R1 fpr")
    txt = must_replace(txt, "在 9/9 情境中稳居第一（**Fig. 1c** 与 **Supplementary Fig. S2c, d**）。", "在 9/9 情境中稳居第一（**Fig. 1d** 与 **Supplementary Fig. S2c, d**）。", "ZH R1 auprc")
    txt = must_replace(txt, "低于 `edgeR` 的 +0.0429 与 `ashr` 的 +0.1000（**Fig. 1d**）。", "低于 `edgeR` 的 +0.0429 与 `ashr` 的 +0.1000（**Fig. 1e**）。", "ZH R1 shock")
    txt = must_replace(txt, "而所有标量检验均不超过 0.3%（**Fig. 1e**）。", "而所有标量检验均不超过 0.3%（**Fig. 1f**）。", "ZH R1 swap")

    # Results 5
    txt = must_replace(txt, "成对家族簇自助法增益 +0.052，$P = 0.002$（**Fig. 5a, b**）。", "成对家族簇自助法增益 +0.052，$P = 0.002$（**Fig. 5a–c**）。", "ZH R5 gain")
    txt = must_replace(txt, "与 `ChronoSpec`（0.331）基本持平（**Fig. 5a** 与 **Table 2**）。", "与 `ChronoSpec`（0.331）基本持平（**Fig. 5b** 与 **Table 2**）。", "ZH R5 lgbm")
    txt = must_replace(txt, "跨队列极值敏感性（**Fig. 5c, d**、**Table 3** 与 **Supplementary Table S4**）。", "跨队列极值敏感性（**Fig. 5d, e**、**Table 3** 与 **Supplementary Table S4**）。", "ZH R5 bbb intro")
    txt = must_replace(txt, "`Maraviroc` 与 `MCC950` 位于 Q3（**Fig. 5c**）。", "`Maraviroc` 与 `MCC950` 位于 Q3（**Fig. 5d**）。", "ZH R5 bbb q3")
    txt = must_replace(txt, "从 $\\tau = 0.989$ 至 0.986（**Fig. 5d**），", "从 $\\tau = 0.989$ 至 0.986（**Fig. 5e**），", "ZH R5 folh1")
    txt = must_replace(txt, "19 项右删失在研试验（**Fig. 5e** 与 **Supplementary Fig. S6a–d**）。", "19 项右删失在研试验（**Fig. 5f** 与 **Supplementary Fig. S6a–d**）。", "ZH R5 trials")

    old_fig1_zh = "\n".join([
        "**Fig. 1 | 90,000 条供体重复轨迹上的预设真值模拟基准测试。**",
        "**a** 9 组核心因子情境（67,500 条轨迹；每组供体数 $D \\in \\{3, 4, 8\\}$，过离散度 $\\phi \\in \\{0.05, 0.20, 0.50\\}$）上的特异性变化（$\\Delta\\tau$）均方根误差（`RMSE`）、Lin 一致性相关系数（`CCC`）及经验 95% 置信区间覆盖率，比较 `ChronoSpec` 与供体区组 `edgeR`（`prior.count = 2`）、`limma-voom`、`edgeR + ashr`、`seismic` 及无正则化早期原型。",
        "**b** 核心零假设与急性冲击情境下的经验 I 类错误率（$P < 0.05$）以及 $q < 0.05$ 下的实际 Benjamini-Hochberg 假发现比例（`FDP`）。",
        "**c** 9 组核心供体-离散度情境下统一向量检验与标量重塑检验在 $q < 0.05$ 时的召回率及向量精度-召回曲线下面积（`AUPRC`）。",
        "**d** 急性 3.5 倍离散度膨胀叠加 50% 深度损失下的零假设偏倚（`S1`）及五倍微弱环境本底漂移的误报比例（`S2`）。",
        "**e** 对比统一向量检验与标量 $\\Delta\\tau$ 检验的优势谱系互换检出率及端到端四分 Shapley 机制分类准确率。",
        "**f** 稀有谱系亚群拆分测试（`S3`，9 拆 25 亚群，将 60 细胞稀有谱系拆分为 30 + 30 细胞）中的最大绝对特异性漂移，显示宏观优先汇总实现 0.0000 精确不变性，而平铺估计量显著漂移且早期原型丢失稀有谱系。",
    ])
    new_fig1_zh = "\n".join([
        "**Fig. 1 | ChronoSpec 概率统计架构及 90,000 条供体重复轨迹上的预设真值模拟基准测试。**",
        "**a** `ChronoSpec` 统计推断全流程架构：串联宏观优先供体 UMI 汇总、供体区组 NB-QL 与异方差正部 Stein 经验贝叶斯收缩、方差稳定标量与正交 Helmert 向量双重重塑检验、四分 Shapley 机制分解及分车正交状态逆转评分（$\\mathrm{SRI}_{\\perp}$）。",
        "**b** 7,500 条代表性模拟轨迹（每组供体 $D = 4$，过离散度 $\\phi = 0.20$）上的真值与估计 $\\Delta\\tau$ 分面散点与二维核密度等高线图，并标注 `ChronoSpec`、供体区组 `edgeR`（`prior.count = 2`）、平铺 Yanai $\\tau$、`limma-voom`、`edgeR + ashr` 与 `seismic` 的 9 情境核心均值 `RMSE` 与 Lin `CCC`。",
        "**c** 全部 9 组核心供体-离散度情境（67,500 条轨迹；$D \\in \\{3, 4, 8\\}$，$\\phi \\in \\{0.05, 0.20, 0.50\\}$）的 $\\Delta\\tau$ `RMSE` 分布以及经验 95% 置信区间覆盖率（均质零假设边界 96.8%，动态重塑 95.3%）。",
        "**d** 向量重塑经验精度-召回曲线、9 情境平均向量 `AUPRC`（0.7706，9/9 情境第一）及 $q < 0.05$ 召回率（49.71%）。",
        "**e** 平坦、稀有谱系、4 倍深度偏移、核心与急性冲击零假设下的经验 I 类错误率（$P < 0.05$，`S1` 零偏倚 +0.0193）及五倍微弱环境漂移下 $q < 0.05$ 的误报率（`S2`，实际调用 0.00%）。",
        "**f** 左：端到端与条件四分 Shapley 机制分类准确率及优势谱系互换召回率（93.4% 对比标量检验 $\\le 0.3\\%$）。右：稀有谱系 9 拆 25 亚群拆分测试（`S3`，60 细胞拆为 30 + 30 细胞）的基线特异性漂移，验证 `ChronoSpec` 0.0000 精确不变性。",
    ])
    txt = must_replace(txt, old_fig1_zh, new_fig1_zh, "ZH Fig1 legend")

    txt = must_replace(
        txt,
        "**c** 12 个公共转录组队列全景概览，涵盖 53 个静态分层、39 组纵向对比、4 组批量验证及 33,033 次实际重塑事件。",
        "**c** 12 个公共转录组队列纵向特异性重塑全景图：左为 360 个多队列聚类直系同源基因横跨 39 组纵向对比的连续 $\\Delta\\tau$ 热图，右为总计 33,033 次实际重塑事件的四分机制占比与调用规模（含 2 个外部批量验证队列）。",
        "ZH Fig2c legend",
    )

    old_fig5_zh = "\n".join([
        "**Fig. 5 | 匹配分类器临床靶点排序、统一 Chrono-BBB 化合物分流与描述性临床试验审计。**",
        "**a** 2,068 个可观测 CNS 靶点（417 临床阳性、1,183 旁系同源家族）的 5 折留一旁系家族交叉验证 `AUPRC`，对比 7 组特征集（`F0` 至 `F6`）在匹配 `L2` 逻辑回归、50/50 线性树融合模型与 `LightGBM` 下的表现。",
        "**b** `L2` 逻辑回归下 `ChronoSpec` 相对静态协变量（+0.052，$P = 0.002$）、`edgeR` 动态 $\\tau$（+0.044，$P = 0.002$）及差异表达与通路基线（+0.033，$P = 0.030$）的 1,000 次成对旁系家族簇自助法 $\\Delta\\mathrm{AUPRC}$ 分布。",
        "**c** 14 种精选化合物的统一规则 `Chrono-BBB` 敏感性分流图：横轴为伤后靶点特异性中位数及跨队列最小值至最大值区间，纵轴为 PubChem `CNS MPO` 评分，清晰区分 7 种分区稳定与 7 种区间敏感化合物。",
        "**d** *FOLH1* 的跨物种细胞特异性轨迹（人类 TBI 少突胶质 $\\tau = 0.989$ 至 0.986），对比极性屏障受限的 `2-PMPA`（`CNS MPO` $= 2.64$）与口服硫醇类似物 `2-MPPA`（`CNS MPO` $= 4.82$）。",
        "**e** 18 项已完成或终止的急性脑损伤分子药物临床试验描述性审计（4 项 III 期疗效失败对比 14 项未标记试验），鼠源伤后最低特异性中位数分别为 0.382 与 0.515，差异未达显著（Mann-Whitney $P = 0.285$，Fisher 精确检验 $P = 0.576$）。",
    ])
    new_fig5_zh = "\n".join([
        "**Fig. 5 | 匹配分类器临床靶点排序、统一 Chrono-BBB 化合物分流与描述性临床试验审计。**",
        "**a** 2,068 个可观测 CNS 靶点（417 临床阳性、1,183 旁系同源家族）在 5 折留一旁系家族交叉验证与匹配 `L2` 逻辑回归下的折外经验精度-召回曲线。",
        "**b** 三类匹配分类器（`L2` 逻辑回归、50/50 线性树融合模型与 `LightGBM`）横跨 7 组特征集（`F0` 至 `F6`）的折外 `AUPRC` 及 95% 旁系家族自助法置信区间。",
        "**c** `L2` 逻辑回归下 `ChronoSpec` 相对静态协变量（+0.052，$P = 0.002$）、`edgeR` 动态 $\\tau$（+0.044，$P = 0.002$）及差异表达与通路基线（+0.033，$P = 0.030$；全组合 +0.033，$P = 0.014$）的 1,000 次成对旁系家族簇自助法 $\\Delta\\mathrm{AUPRC}$ 分布。",
        "**d** 14 种精选化合物的统一规则 `Chrono-BBB` 二维敏感性分流平面：横轴为 PubChem `CNS MPO` 评分，纵轴为伤后靶点特异性中位数及跨队列最小值至最大值区间，清晰区分 7 种分区稳定与 7 种区间敏感化合物。",
        "**e** *FOLH1* 的跨物种细胞特异性轨迹（人类 TBI 少突胶质 $\\tau = 0.989$ 至 0.986），对比极性屏障受限的 `2-PMPA`（`CNS MPO` $= 2.64$）与口服硫醇类似物 `2-MPPA`（`CNS MPO` $= 4.82$）。",
        "**f** 18 项已完成或终止的急性脑损伤分子药物临床试验描述性审计（4 项 III 期疗效失败对比 14 项未标记试验），鼠源伤后最低特异性中位数分别为 0.382 与 0.515，差异未达显著（Mann-Whitney $P = 0.285$，Fisher 精确检验 $P = 0.576$）。",
    ])
    txt = must_replace(txt, old_fig5_zh, new_fig5_zh, "ZH Fig5 legend")

    txt = must_replace(
        txt,
        "**d** `GSE63808` 人类癫痫海马批量转录组与 `GSE209552` 人类 TBI 皮层在重塑基因与全部共享基因上的跨基因 Spearman 表达一致性。",
        "**d** `GSE63808` 人类癫痫海马微阵列与 `GSE209552` 人类 TBI 皮层在全部 15,551 个共享基因（$\\rho = 0.473$）与 243 个实际重塑基因（$\\rho = 0.102$）上的全转录组表达一致性。",
        "ZH SuppFig4d legend",
    )
    txt = must_replace(txt, "Additional_file_1_Supplementary_Tables_S1_to_S4_v4.1.xlsx", "Additional_file_1_Supplementary_Tables_S1_to_S4_v4.2.xlsx", "ZH AddFile1")
    txt = must_replace(txt, "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.1_EN.docx", "Additional_file_2_Supplementary_Figures_S1_to_S6_v4.2_EN.docx", "ZH AddFile2")

    (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.2_ZH.md").write_text(txt, encoding="utf-8")
    print("Synced Manuscript_ChronoSpec_GenomeBiol_v4.2_ZH.md")


def sync_citation_ledger_and_pkg_builder():
    # Sync CITATION_CLAIM_AUDIT_v42.json from v41 using citation_claim_fidelity_gate fingerprinter
    import importlib.util
    spec = importlib.util.spec_from_file_location("cf", Path("C:/Users/sheng/.claude/scripts/citation_claim_fidelity_gate.py"))
    cf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cf)

    ledger = json.loads((MS / "CITATION_CLAIM_AUDIT_v41.json").read_text(encoding="utf-8"))
    en_v42 = (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.2_EN.md").read_text(encoding="utf-8")
    ms_refs, ms_cites = cf.parse_manuscript_references_and_citations(en_v42)
    assert len(ms_refs) == 46 and set(ms_refs) == set(ms_cites) == set(range(1, 47))
    for entry in ledger["references"]:
        n = int(entry["ref_num"])
        entry["citing_sentences_en"] = ms_cites[n]
        entry["citing_sentence_fingerprints"] = sorted(cf._norm_sent_fingerprint(s) for s in ms_cites[n])
    ledger["manuscript"] = str(MS / "Manuscript_ChronoSpec_GenomeBiol_v4.2_EN.md")
    (MS / "CITATION_CLAIM_AUDIT_v42.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    (MS / "CITATION_CLAIM_AUDIT_ChronoSpec_GenomeBiol_v4.2_EN.json").write_text(
        json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Synced CITATION_CLAIM_AUDIT_v42.json (46 refs)")

    # Sync root MANUSCRIPT_STATE.json & numbers_ledger.csv to v4.2
    (MS / "MANUSCRIPT_STATE.json").write_text((MS / "MANUSCRIPT_STATE_v42.json").read_text(encoding="utf-8"), encoding="utf-8")
    (MS / "numbers_ledger.csv").write_text((MS / "numbers_ledger_v42.csv").read_text(encoding="utf-8"), encoding="utf-8")

    # Build scripts/v42_06_build_genome_biology_submission_package.py from v41_06
    b_txt = (SCRIPTS / "v41_06_build_genome_biology_submission_package.py").read_text(encoding="utf-8")
    b_txt = b_txt.replace("figures_v41", "figures_v42")
    b_txt = b_txt.replace("submission_package_GenomeBiol_v4.1", "submission_package_GenomeBiol_v4.2")
    b_txt = b_txt.replace("scratch/v41_06_gate", "scratch/v42_06_gate")
    b_txt = b_txt.replace(
        "ChronoSpec_GenomeBiol_手稿全文中文审阅版_v4.1_九阶段终修改动标黄.docx",
        "ChronoSpec_GenomeBiol_手稿全文中文审阅版_v4.2_图表顶刊重构标黄.docx",
    )
    b_txt = must_replace(
        b_txt,
        'PREVIOUS = MS / "Manuscript_ChronoSpec_GenomeBiol_v3.2_ZH.md"',
        'PREVIOUS = MS / "Manuscript_ChronoSpec_GenomeBiol_v4.1_ZH.md"',
        "Pkg PREVIOUS",
    )
    b_txt = b_txt.replace("_v4.1_EN", "_v4.2_EN")
    b_txt = b_txt.replace("_v4.1.xlsx", "_v4.2.xlsx")
    b_txt = b_txt.replace("MANUSCRIPT_STATE_v41.json", "MANUSCRIPT_STATE_v42.json")
    b_txt = b_txt.replace("numbers_ledger_v41.csv", "numbers_ledger_v42.csv")
    b_txt = b_txt.replace("CITATION_CLAIM_AUDIT_v41.json", "CITATION_CLAIM_AUDIT_v42.json")
    b_txt = b_txt.replace('"v4.1"', '"v4.2"')
    b_txt = b_txt.replace("v4.1 source counts", "v4.2 source counts")
    b_txt = b_txt.replace(".v41-", ".v42-")
    b_txt = must_replace(
        b_txt,
        '("v40_*.py", "v40_*.R", "v41_*.py")',
        '("v40_*.py", "v40_*.R", "v41_*.py", "v42_*.py", "visual_tokens_v42.py")',
        "Pkg ZIP scripts",
    )
    b_txt = must_replace(
        b_txt,
        "whereas Fig. 5d plots the paired two-arm longitudinal contrast estimate",
        "whereas Fig. 5e plots the paired two-arm longitudinal contrast estimate",
        "Pkg Table 3 footnote",
    )
    (SCRIPTS / "v42_06_build_genome_biology_submission_package.py").write_text(b_txt, encoding="utf-8")
    print("Created scripts/v42_06_build_genome_biology_submission_package.py")


def main():
    canary_gate(lambda: (MS / "Manuscript_ChronoSpec_GenomeBiol_v4.1_EN.md").is_file(), "v4.1 EN source")
    sync_en_manuscript()
    sync_zh_manuscript()
    sync_citation_ledger_and_pkg_builder()


if __name__ == "__main__":
    main()
