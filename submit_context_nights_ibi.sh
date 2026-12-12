#!/bin/bash
#SBATCH --account=def-plago
#SBATCH --gpus-per-node=1
#SBATCH --time=02:00:00
#SBATCH --job-name=gen-ctx
#SBATCH --output=/home/yxtao/links/scratch/dataset-generation/logs/gen_ctx_%j.txt
# One job of a chain: whole nights from a context model, then - once every night is written - their IBI.
# Queue the chain with scripts/queue_context_nights.sh (it checks that nothing else generates there):
#   bash scripts/queue_context_nights.sh RUNS/ppg50ctxhr_fold0 e20 20
# By hand (from the repository root, on trig-login01):
#   sbatch submit_context_nights_ibi.sh RUN_DIR LABEL CHECKPOINT [more generate_context_nights.py options]
# Output: /home/yxtao/links/scratch/dataset-generation-ppg50/nights/<run name>_<LABEL>, as
# submit_generate_context_nights.sh (the same folder, so either continues the other - never both at once).
# The job generates for up to 1.75 h and keeps what it made; the next job continues. The job that finds every
# night written converts them with scripts/ppg_nights_to_ibi.py (OUT/ibi_elgendi_local_fix/), unless its
# ibi_summary.json exists already; a later job then only checks and exits.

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
LABEL="${2:-}"
CHECKPOINT="${3:-}"
if [ -z "$RUN" ] || [ ! -d "$RUN" ] || [ -z "$LABEL" ] || [ -z "$CHECKPOINT" ]; then
  echo "usage: sbatch submit_context_nights_ibi.sh RUN_DIR LABEL CHECKPOINT [generate options]" >&2
  exit 1
fi
shift 3
OUT="/home/yxtao/links/scratch/dataset-generation-ppg50/nights/$(basename "$RUN")_${LABEL}"
IBI="$OUT/ibi_elgendi_local_fix"
echo "run: $RUN | checkpoint: $CHECKPOINT | output: $OUT | options: $*"
python -B -u scripts/generate_context_nights.py --run "$RUN" --checkpoint "$CHECKPOINT" --output-dir "$OUT" \
  --max-hours 1.75 "$@"

if python -B - "$OUT" <<'EOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
subjects = json.loads((out / "generation.json").read_text(encoding="utf-8"))["options"]["subjects"]
missing = [s for s in subjects if not (out / "subjects" / f"{s}.npz").is_file()]
print(f"nights written: {len(subjects) - len(missing)} of {len(subjects)}")
sys.exit(1 if missing else 0)
EOF
then
  if [ -f "$IBI/ibi_summary.json" ]; then
    echo "IBI already converted: $IBI"
  else
    echo "every night written: converting to IBI ($(nproc) workers)"
    python -B -u scripts/ppg_nights_to_ibi.py --nights "$OUT" --workers "$(nproc)" 2>&1 | grep -v Fontconfig
    echo "IBI done: $IBI"
  fi
else
  echo "not every night written yet: the next job of the chain continues"
fi
