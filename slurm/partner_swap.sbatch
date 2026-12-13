#!/usr/bin/env bash
#SBATCH --job-name=partner-swap
#SBATCH --partition=MGPU-TC2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=05:50:00
#SBATCH --output=slurm/logs/partner-swap-%j.out
#SBATCH --error=slurm/logs/partner-swap-%j.err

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
# A regular submission uses the runner's default, which processes all four cells in order.
# Keep the per-task mapping for callers that explicitly request an array on the command line.
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  cells=(a_original a_swapped b_original b_swapped)
  case "$SLURM_ARRAY_TASK_ID" in
    0|1|2|3) set -- "$@" --cell "${cells[SLURM_ARRAY_TASK_ID]}" ;;
    *) echo "Expected array task 0, 1, 2 or 3" >&2; exit 1 ;;
  esac
fi
echo "Job ${SLURM_JOB_ID} | $PYTHON_BIN | $CONFIG"
exec "$PYTHON_BIN" -m peft_probe.partner_swap --config "$CONFIG" "$@"
