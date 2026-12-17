#!/bin/bash
# Preprocessing of the patient ablation (src/patient_ablation.py --prepare), CPU only: one array task per fraction,
# Chronicle's ablation_<f>/ -> data_dir/ablation_<f>.pkl. Submitted by "bash scripts/patient_ablation.sbatch" (before
# the training), not on its own. A fraction already preprocessed from the current Chronicle files is skipped.
#SBATCH --job-name=strats_pabl_prep
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=strats_pabl_prep-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
[[ -f src/main.py ]] || { echo "Submit with: bash scripts/patient_ablation.sbatch (from the repo root)" >&2; exit 1; }
[[ -n "${SLURM_ARRAY_TASK_ID:-}" ]] || { echo "Submit with: bash scripts/patient_ablation.sbatch" >&2; exit 1; }
config=${CONFIG:-configs/patient_ablation.yaml}
[[ "$config" = /* ]] || config="$SLURM_SUBMIT_DIR/$config"
source ~/venvs/strats/bin/activate
cd src
python patient_ablation.py --config "$config" --prepare "$SLURM_ARRAY_TASK_ID" \
    --array_min "$SLURM_ARRAY_TASK_MIN" --array_max "$SLURM_ARRAY_TASK_MAX"
