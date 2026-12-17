#!/bin/bash
# Patient ablation of STraTS (src/patient_ablation.py): trained on every dataset of Chronicle's patient ablation (the
# same train / val / test patients as Chronicle at every fraction), every fraction x target x run, one GPU per run.
# Everything with one command, from the repo root (with bash, not sbatch):
#
#   bash scripts/patient_ablation.sbatch          # checks the inputs, submits the preprocessing (one CPU job per
#                                                 # fraction, scripts/patient_ablation_prep.sbatch) and the training
#                                                 # (job array, starts when the preprocessing has succeeded)
#   bash scripts/patient_ablation.sbatch --list   # checks the inputs and shows the training runs, submits nothing
#   CONFIG=configs/other.yaml bash scripts/patient_ablation.sbatch   # another config (path relative to the repo root)
#
# Settings in configs/patient_ablation.yaml. The jobs use a copy of it (outputs/submitted_configs/), so it can be
# edited while they wait. Finished runs are skipped (overwrite: false), so after a failure just submit again.
# Output: outputs/chronicle/patient_ablation/ablation_<f>/<run folder>/, logs strats_pabl_prep-<job id>_<fraction>.out
# and strats_pabl-<job id>_<task>.out (first line: fraction, target and run).
#SBATCH --job-name=strats_pabl
#SBATCH --partition=gpu_nodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=strats_pabl-%j.out

set -eo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    # started with bash: check, then submit the preprocessing and the training (after it)
    repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
    cd "$repo"
    config=${CONFIG:-configs/patient_ablation.yaml}
    [[ "$config" = /* ]] || config="$repo/$config"
    [[ -f "$config" ]] || { echo "Config not found: $config" >&2; exit 1; }
    source ~/venvs/strats/bin/activate
    if [[ "${1:-}" == "--list" ]]; then
        cd src && exec python patient_ablation.py --config "$config" --list
    fi
    [[ -z "${1:-}" ]] || { echo "Unknown argument: $1 (only --list)" >&2; exit 1; }
    (cd src && python patient_ablation.py --config "$config" --check)
    counts=$(cd src && python patient_ablation.py --config "$config" --count)
    read -r num_fractions num_tasks max_parallel <<< "$counts"
    mkdir -p outputs/submitted_configs
    snapshot="$repo/outputs/submitted_configs/patient_ablation-$(date +%Y%m%d-%H%M%S)-$$.yaml"
    cp "$config" "$snapshot"
    prep=$(CONFIG="$snapshot" sbatch --parsable --array=0-$(( num_fractions - 1 )) \
        --output=strats_pabl_prep-%A_%a.out "$repo/scripts/patient_ablation_prep.sbatch")
    prep=${prep%%;*}
    train=$(CONFIG="$snapshot" sbatch --parsable --dependency=afterok:"$prep" --kill-on-invalid-dep=yes \
        --array=0-$(( num_tasks - 1 ))%"$max_parallel" --output=strats_pabl-%A_%a.out \
        "$repo/scripts/patient_ablation.sbatch")
    train=${train%%;*}
    echo "Submitted: preprocessing job $prep ($num_fractions fractions), training job $train ($num_tasks runs, at" \
         "most $max_parallel at a time, starts when the preprocessing has succeeded). Config copy: $snapshot"
    exit 0
fi

# in a SLURM job: one training run (the array task, or the only run of the config)
cd "$SLURM_SUBMIT_DIR"
[[ -f src/main.py ]] || { echo "Submit from the repo root" >&2; exit 1; }
config=${CONFIG:-configs/patient_ablation.yaml}
[[ "$config" = /* ]] || config="$SLURM_SUBMIT_DIR/$config"
source ~/venvs/strats/bin/activate
export USE_TF=0   # transformers must not import TensorFlow
cd src
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    python patient_ablation.py --config "$config" --task "$SLURM_ARRAY_TASK_ID" \
        --array_min "$SLURM_ARRAY_TASK_MIN" --array_max "$SLURM_ARRAY_TASK_MAX"
else
    python patient_ablation.py --config "$config"
fi
