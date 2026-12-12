#!/usr/bin/env bash
#SBATCH --job-name=memory-swap
#SBATCH --partition=MGPU-TC2
#SBATCH --array=0-1%1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=05:50:00
#SBATCH --output=slurm/logs/memory-swap-%A_%a.out
#SBATCH --error=slurm/logs/memory-swap-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
CONFIG=${1:-configs/pilot_llama2_retrain.yaml}
if [[ $# -gt 0 ]]; then shift; fi
PYTHON_BIN=${PYTHON_BIN:-$HOME/LLM_Haloscope/.venv/bin/python}
export PYTHONPATH="$PWD/src:${PEFT_OVERLAY:-$HOME/peft-probe-overlay}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export MKL_NUM_THREADS=$OMP_NUM_THREADS
test -f "$CONFIG" || { echo "Missing cluster config $CONFIG" >&2; exit 1; }
case "${SLURM_ARRAY_TASK_ID}" in
  0) world=original ;;
  1) world=swapped ;;
  *) echo "Expected array task 0 or 1" >&2; exit 1 ;;
esac
echo "Job ${SLURM_JOB_ID} | $world | $PYTHON_BIN | $CONFIG"
"$PYTHON_BIN" -m peft_probe.memory_swap --config "$CONFIG" "$@" --world "$world"
