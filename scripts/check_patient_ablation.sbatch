#!/bin/bash
# Check of the patient ablation (src/check_patient_ablation.py), CPU only, no training: is every fraction tested on the
# same test patients and test days as the normal run? Needs the prepared data (the preparation jobs of
# scripts/patient_ablation.sbatch). From the repo root:
#   sbatch scripts/check_patient_ablation.sbatch
#   CONFIG=configs/other.yaml sbatch scripts/check_patient_ablation.sbatch
# Output: check_patient_ablation-<job id>.out (one line OK / DIFF per fraction x target, summary at the end)
#SBATCH --job-name=strats_pabl_check
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=check_patient_ablation-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
[[ -f src/main.py ]] || { echo "Submit from the repo root (sbatch scripts/check_patient_ablation.sbatch)" >&2; exit 1; }
config=${CONFIG:-configs/patient_ablation.yaml}
[[ "$config" = /* ]] || config="$SLURM_SUBMIT_DIR/$config"
source ~/venvs/strats/bin/activate
cd src
python check_patient_ablation.py --config "$config"
