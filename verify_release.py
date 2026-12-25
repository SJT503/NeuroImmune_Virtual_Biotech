"""Verify public source bytes and optionally list missing figure-replay inputs."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parent
REPLAY_INPUTS = ['data/stage0_tensors/sim_v40_planted_deltatau_summary.json', 'data/stage0_tensors/v40_12cohorts_master_summary.json', 'data/stage0_tensors/v40_p2_2_benchmark_summary.json', 'data/stage0_tensors/v40_p2_3_loco_sri_bbb_summary.json', 'data/stage0_tensors/GSE209552_human_15unique_donors_0_192h_trajectory.csv', 'data/stage0_tensors/GSE247339_pseudobulk.h5ad', 'data/stage0_tensors/gate_g3_placebo_null_800trials.csv', 'data/stage0_tensors/v40_cns_spillover_trajectories.csv', 'data/stage0_tensors/GSE180862_natural_history_chronospec.h5ad', 'data/stage0_tensors/GSE269748_natural_history_chronospec.h5ad', 'data/stage0_tensors/GSE209552_Human_15Donors_chronospec.h5ad', 'scratch/v42_plot_cache/fig1_sim_7500_core_d4_phi20.npz', 'scratch/v42_plot_cache/fig2c_panorama_matrix.npz', 'scratch/v42_plot_cache/fig5_pr_roc_and_bootstraps.npz', 'scratch/v42_plot_cache/suppfig4d_human_concordance.npz', 'figures_v42/cortex_provenance.json', 'scratch/v40_fig2a_real_k26_cache.csv']

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-inputs", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    errors = []
    for name, rec in manifest.items():
        p = ROOT / name
        if not p.is_file():
            errors.append(f"{name}: missing")
        elif p.stat().st_size != rec["bytes"] or hashlib.sha256(p.read_bytes()).hexdigest() != rec["sha256"]:
            errors.append(f"{name}: digest mismatch")
    if errors:
        print("\n".join(errors))
        return 1
    print(f"PASS: {len(manifest)} public source files match SHA256.")
    if args.replay_inputs:
        missing = [name for name in REPLAY_INPUTS if not (ROOT / name).is_file()]
        if missing:
            print("The public source release excludes frozen figure inputs. Missing:")
            print("\n".join(missing))
            print("Obtain the authorized original inputs; do not fabricate replacements.")
            return 2
        print("All listed replay inputs are present; figure scripts will perform their provenance checks.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
