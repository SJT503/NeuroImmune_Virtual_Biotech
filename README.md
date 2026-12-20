# ChronoSpec (`chronospec` v0.4.0)

Open-source `scverse`-compatible Empirical-Bayes Python package, reproducible benchmark & multi-cohort scripts, and derived source tables accompanying the *Genome Biology* (`Methodology`) manuscript:

> **ChronoSpec resolves single-cell specificity dynamics and lineage swaps in acute brain injury**  
> Jiangtao Sheng\*, Xueer Liu, Runmin Lin, Qiaochu Sun, Xiaoxuan Chen, Kangsheng Li, and Weiqiang Chen\*

This public repository mirrors **Additional file 3** (`Additional_file_3_ChronoSpec_Software_v0.4.0.zip`) and **Additional file 1** source CSV tables (`tables_v40/`).

## Software Metadata

- **Project name:** ChronoSpec (`chronospec`)
- **Archived version:** `v0.4.0`
- **Project home page:** https://github.com/SJT503/NeuroImmune_Virtual_Biotech
- **Operating system(s):** Platform-independent (Linux, macOS, Windows)
- **Programming language:** Python 3.10 or higher (`numpy`, `scipy`, `pandas`, `anndata`, `scverse` ecosystem)
- **License:** MIT License (`LICENSE`)

## Quick Installation & Unit Tests

```bash
git clone https://github.com/SJT503/NeuroImmune_Virtual_Biotech.git
cd NeuroImmune_Virtual_Biotech
pip install -e ./chronospec_pkg
pytest chronospec_pkg/tests
```

## Public Datasets Analyzed (12 Public Transcriptomic Cohorts)

- **10 primary central nervous system (CNS) injury, *in vivo* drug perturbation, and human neurosurgical cohorts (NCBI GEO):** `GSE180862`, `GSE247339`, `GSE226207`, `GSE269748`, `GSE277487`, `GSE209552`, `GSE167459`, `GSE330624`, `GSE319769`, and `GSE63808`.
- **2 external peripheral organ injury generalization cohorts (NCBI GEO):** `GSE141259` (murine bleomycin lung injury `scRNA-seq`) and `GSE139107` (murine renal ischemia-reperfusion `snRNA-seq`).
- **Translational & pharmacological reference resources:** Open Targets Platform v4 (`https://platform.opentargets.org`), ClinicalTrials.gov (`https://clinicaltrials.gov`), and PubChem (`https://pubchem.ncbi.nlm.nih.gov`).

## Complete Repository File Manifest (1:1 Match)

### Root Files
- `.gitignore`
- `LICENSE`
- `README.md`

### 1. `chronospec_pkg/` (11 files — Core Python Package `v0.4.0` & Statistical Guarantee Unit Tests)
- `chronospec_pkg/.gitignore`
- `chronospec_pkg/README.md`
- `chronospec_pkg/pyproject.toml`
- `chronospec_pkg/src/chronospec/__init__.py`
- `chronospec_pkg/src/chronospec/constitution.py`
- `chronospec_pkg/src/chronospec/pl.py`
- `chronospec_pkg/src/chronospec/pp.py`
- `chronospec_pkg/src/chronospec/tl.py`
- `chronospec_pkg/tests/test_chronospec_v04.py`
- `chronospec_pkg/tests/test_gates_g1_g3.py`
- `chronospec_pkg/tests/test_v40_statistical_guarantees.py`

### 2. `reproduction_scripts/` (34 files — 90,000-Trajectory Simulation, R `edgeR` Baselines, 12-Cohort Sweep, Translational Benchmarks & Publication Figures)
- `reproduction_scripts/v40_00_fix_gse180862_ingest.py`
- `reproduction_scripts/v40_01_resweep_all_12_cohorts.py`
- `reproduction_scripts/v40_02_edger_real_cohorts.R`
- `reproduction_scripts/v40_02_matched_benchmarks_and_clinical_audit.py`
- `reproduction_scripts/v40_03_causal_spillover_sri_and_pharmacology.py`
- `reproduction_scripts/v40_06_build_genome_biology_submission_package.py`
- `reproduction_scripts/v40_audit_sim_benchmark_diag.py`
- `reproduction_scripts/v40_plot_fig1_fig2.py`
- `reproduction_scripts/v40_plot_fig3_fig4_fig5.py`
- `reproduction_scripts/v40_plot_sim_benchmark_diag.py`
- `reproduction_scripts/v40_plot_supp_figs_s1_to_s6.py`
- `reproduction_scripts/v40_run_edger_baselines.R`
- `reproduction_scripts/v40_sim_benchmark_chronospec_vs_edger.py`
- `reproduction_scripts/v41_06_build_genome_biology_submission_package.py`
- `reproduction_scripts/v41_plot_fig1_fig2.py`
- `reproduction_scripts/v41_plot_fig3_fig4_fig5.py`
- `reproduction_scripts/v41_plot_supp_figs_s1_to_s6.py`
- `reproduction_scripts/v42_00_prepare_plot_caches.py`
- `reproduction_scripts/v42_05_sync_manuscript_and_pkg_builder.py`
- `reproduction_scripts/v42_06_build_genome_biology_submission_package.py`
- `reproduction_scripts/v42_plot_fig1_fig2.py`
- `reproduction_scripts/v42_plot_fig3_fig4_fig5.py`
- `reproduction_scripts/v42_plot_supp_figs_s1_to_s6.py`
- `reproduction_scripts/v43_05_sync_manuscript_and_pkg_builder.py`
- `reproduction_scripts/v43_06_build_genome_biology_submission_package.py`
- `reproduction_scripts/v43_plot_fig1_fig2.py`
- `reproduction_scripts/v43_plot_fig3_fig4_fig5.py`
- `reproduction_scripts/v43_plot_supp_figs_s1_to_s6.py`
- `reproduction_scripts/v44_05_sync_title_abstract_and_pkg_builder.py`
- `reproduction_scripts/v44_06_build_genome_biology_submission_package.py`
- `reproduction_scripts/v45_05_sync_body_audit_and_pkg_builder.py`
- `reproduction_scripts/v45_06_build_genome_biology_submission_package.py`
- `reproduction_scripts/visual_tokens_v42.py`
- `reproduction_scripts/visual_tokens_v43.py`

### 3. `tables_v40/` (13 files — Source CSV Tables Underlying Main Tables 1–3, Supplementary Tables S1–S4 & Figures 1–5 / S1–S6)
- `tables_v40/SimBenchmark_v40_Planted_DeltaTau_ByScenario.csv`
- `tables_v40/SimBenchmark_v40_Planted_DeltaTau_Stratified.csv`
- `tables_v40/v40_ClinicalTrials_Full_PRISMA_Ledger.csv`
- `tables_v40/v40_ClinicalTrials_Target_Audit.csv`
- `tables_v40/v40_Cohort_Atlas_12Cohorts_Summary.csv`
- `tables_v40/v40_Full_Ortholog_Target_Ranking_Ledger.csv`
- `tables_v40/v40_Gene_Longitudinal_Remodeling_Catalog.csv`
- `tables_v40/v40_RealData_Subcluster_Invariance_Audit.csv`
- `tables_v40/v40_Spillover_Causal_LOCO_and_Human.csv`
- `tables_v40/v40_Table1_Target_ChronoBBB_Exemplars.csv`
- `tables_v40/v40_Table2_Perturbation_SRI_Orthogonal.csv`
- `tables_v40/v40_Table3_Matched_Translational_Benchmark.csv`
- `tables_v40/v40_TableS4_ChronoBBB_Sensitivity_Ledger.csv`
