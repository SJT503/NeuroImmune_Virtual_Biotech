# ChronoSpec v0.4.0

An open-source scverse-compatible Empirical-Bayes Python package and source-code archive accompanying *ChronoSpec resolves abundance-specificity decoupling and lineage swaps in acute brain injury* (Jiangtao Sheng, Xueer Liu, Runmin Lin, Qiaochu Sun, Xiaoxuan Chen, Kangsheng Li, and Weiqiang Chen).

## Release scope and provenance

This is the **public software, analysis scripts and 13 derived source tables**. The original public source snapshot is retained in Git history at [f579f7d](https://github.com/SJT503/NeuroImmune_Virtual_Biotech/tree/f579f7d59412a9448e8bea429204b65f88148b0f). This maintenance release restores the original runtime layout (scripts/ and tables/), preserves the frozen statistical source/table bytes, restores the operational gate interfaces and the v4.0 prototype code, supports Rscript discovery, clarifies dependencies and corrects a supplementary donor-timeline title and graphical-abstract layout. Statistical results and the Python package's scientific implementation are unchanged. Line endings are intentionally preserved with .gitattributes because the analysis preflights verify source-file SHA256 values. The original snapshot remains available; references to the former reproduction_scripts/ and tables_v40/ locations can use that pinned revision.

The public repository **does not contain the private frozen figure-replay inputs, human-derived intermediate files, or historic comparator ZIP** needed by the complete figure and reanalysis workflows. It is not a standalone raw-data-to-results archive. Contact the authors about access to the missing inputs; access and data-sharing requirements apply. Do not substitute empty/synthetic caches or disable assertions to force figure checks to pass.

## Install and test the core package

Python 3.10+ for the package, Python 3.11+ for figure scripts (tested environment: environment_tested.txt).

    python -m pip install -e "./chronospec_pkg[test]"
    python -m pytest chronospec_pkg/tests/test_chronospec_v04.py chronospec_pkg/tests/test_gates_g1_g3.py -q
    python verify_release.py

The two historical compatibility test filenames contain identical test implementations; this command runs the 13 distinct tests. The source manifest verifies the public snapshot only.

## Figure replay

    python -m pip install -e "./chronospec_pkg[render]"
    python verify_release.py --replay-inputs

The replay preflight lists the precise missing relative inputs. Once the authorized, original frozen files have been placed at those locations, run:

    python scripts/v46_plot_fig1_fig2.py --check
    python scripts/v46_plot_fig3_fig4_fig5.py --check
    python scripts/v46_plot_supp_figs_s1_to_s6.py --check
    python scripts/v46_plot_graphical_abstract.py

Remove --check for figure rendering. Figure 3 still refits exemplars against frozen source values, and figure scripts retain their actual validation gates. A separate author-side replay with the original frozen inputs rendered all 12 figures successfully; that verified replay bundle is not publicly deposited here. The source-only public checkout cannot reproduce all figures by itself. The public code/source tables, private figure replay and complete raw-data regeneration are deliberately distinct validation levels.

## Complete reanalysis

The scripts require the original public GEO cohorts and their exact preprocessing/intermediate inputs, historical v0.3.2 comparator archive, R/Bioconductor (edgeR, limma, DESeq2, ashr, BiocParallel) and benchmark dependencies. Set RSCRIPT_EXE if Rscript is not on PATH. The full raw-data end-to-end rebuild has not been independently verified in this maintenance update.

GEO CNS injury / perturbation / human cohorts: GSE180862, GSE247339, GSE226207, GSE269748, GSE277487, GSE209552, GSE167459, GSE330624, GSE319769 and GSE63808. External peripheral calibration: GSE141259, GSE139107. Translational reference sources: Open Targets Platform v4, ClinicalTrials.gov and PubChem.

## File layout

- chronospec_pkg/: package, MIT license and regression tests.
- scripts/: simulations, ingestion, analysis and figure code (no private data).
- tables/: 13 public derived CSV tables, byte-preserved from the original release source tables.
- SOURCE_MANIFEST.json: SHA256 and size for the public source release, generated after all modifications.
- environment_tested.txt: authors' tested figure-replay Python environment, not a universal lockfile.
- LICENSE: MIT.

The archived core package remains at version 0.4.0. This update is a reproducibility and packaging maintenance change, not a new scientific analysis.
