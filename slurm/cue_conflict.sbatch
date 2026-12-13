#!/usr/bin/env bash
#SBATCH --job-name=cue-conflict
#SBATCH --partition=MGPU-TC2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=05:50:00
#SBATCH --output=slurm/logs/cue-conflict-%j.out
#SBATCH --error=slurm/logs/cue-conflict-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
config=${1:-configs/pilot_llama2_retrain.yaml}
if [[ $# -gt 0 ]]; then shift; fi
python_bin=${PYTHON_BIN:-$HOME/LLM_Haloscope/.venv/bin/python}
export PYTHONPATH="$PWD/src:${PEFT_OVERLAY:-$HOME/peft-probe-overlay}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$OMP_NUM_THREADS
test -f "$config" || { echo "Missing cluster config $config" >&2; exit 1; }
exec "$python_bin" -m peft_probe.cue_conflict --config "$config" "$@"
