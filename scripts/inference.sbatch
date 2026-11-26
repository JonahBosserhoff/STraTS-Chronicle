#!/bin/bash
# Inference only: adds the raw (unscaled) test predictions to finished training runs (src/inference.py), one GPU.
# Settings in configs/inference.yaml. Submit from the repo root:
#   sbatch scripts/inference.sbatch
#   CONFIG=configs/inference_other.yaml sbatch scripts/inference.sbatch   # path relative to the repo root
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
config=${CONFIG:-configs/inference.yaml}
[[ "$config" = /* ]] || config="$SLURM_SUBMIT_DIR/$config"
source ~/venvs/strats/bin/activate
export USE_TF=0   # transformers must not import TensorFlow
cd src

python inference.py --config "$config"
