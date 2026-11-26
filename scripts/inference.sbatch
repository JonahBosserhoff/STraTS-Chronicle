#!/bin/bash
# Inference only: adds the raw (not mapped back) test predictions to finished run folders (src/inference.py), one GPU.
# Submit from the repo root, arguments are passed on (relative paths are relative to src/):
#   sbatch scripts/inference.sbatch                                          # every finished run in outputs/chronicle
#   sbatch scripts/inference.sbatch --targets label_febrile_neutropenia_21d
#   sbatch scripts/inference.sbatch --run_dir '<run folder>'                 # quote it, the name contains |
#SBATCH --job-name=strats_inference
#SBATCH --partition=gpu_nodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=strats_inference-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
[[ -f src/main.py ]] || { echo "Submit from the repo root (sbatch scripts/inference.sbatch)" >&2; exit 1; }
source ~/venvs/strats/bin/activate
export USE_TF=0   # transformers must not import TensorFlow
cd src

python inference.py "$@"
