#!/bin/bash
#SBATCH --account=def-plago
#SBATCH --gpus-per-node=1
#SBATCH --time=02:00:00
#SBATCH --job-name=gen-ctx
#SBATCH --output=/home/yxtao/links/scratch/dataset-generation/logs/gen_ctx_%j.txt
# Whole nights from a context (neighbour) model, left to right (GPU; submit from trig-login01).
# Run from the repository root:
#   sbatch submit_generate_context_nights.sh RUN_DIR [LABEL] [CHECKPOINT] [more generate_context_nights.py options]
#   sbatch submit_generate_context_nights.sh RUNS/ppg50ctx_fold0_self e20 20 --subjects $(cat fold0_train.txt)
# CHECKPOINT: last, best or an epoch number of RUN_DIR/checkpoints/ (default last). Arguments, because
# Trillium starts jobs with --export=NONE.
# Output: /home/yxtao/links/scratch/dataset-generation-ppg50/nights/<run name>_<LABEL>.
# The job pauses at 1.75 h of its 2 h and keeps what it generated; the same command continues. Queue the
# continuations at once:
#   J=$(sbatch --parsable submit_generate_context_nights.sh RUN_DIR LABEL CHECKPOINT ...)
#   for i in 1 2 3; do J=$(sbatch --parsable --dependency=afterany:$J submit_generate_context_nights.sh RUN_DIR LABEL CHECKPOINT ...); done
# (a continuation that finds every night written exits at once).

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
module load StdEnv/2023 gcc/12.3
module load python/3.11
module load scipy-stack/2024a
source ./.venv/bin/activate
export XDG_CACHE_HOME="${SLURM_TMPDIR:-/tmp}/cache" MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/matplotlib"
mkdir -p "$XDG_CACHE_HOME" "$MPLCONFIGDIR"
export BLIS_THREAD_IMPL=single BLIS_NUM_THREADS=1
export BLIS_JC_NT=1 BLIS_PC_NT=1 BLIS_IC_NT=1 BLIS_JR_NT=1 BLIS_IR_NT=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

RUN="${1:-}"
if [ -z "$RUN" ] || [ ! -d "$RUN" ]; then
  echo "Give the context run folder: sbatch submit_generate_context_nights.sh RUN_DIR [LABEL] [CHECKPOINT]" >&2
  exit 1
fi
LABEL="${2:-last}"
CHECKPOINT="${3:-last}"
shift $(( $# < 3 ? $# : 3 ))
OUT="/home/yxtao/links/scratch/dataset-generation-ppg50/nights/$(basename "$RUN")_${LABEL}"
echo "run: $RUN | checkpoint: $CHECKPOINT | output: $OUT | options: $*"
python -B -u scripts/generate_context_nights.py --run "$RUN" --checkpoint "$CHECKPOINT" --output-dir "$OUT" \
  --max-hours 1.75 "$@"
