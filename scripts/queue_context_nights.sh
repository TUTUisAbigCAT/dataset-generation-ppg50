#!/bin/bash
# Queue a chain of whole-night generation jobs (IBI conversion at the end) for one context run, safely.
#
#   bash scripts/queue_context_nights.sh [--jobs N] [--after JOBID] RUN_DIR LABEL CHECKPOINT [generate options]
#   bash scripts/queue_context_nights.sh RUNS/ppg50ctxhr_fold0 e20 20
#   bash scripts/queue_context_nights.sh --after 1524788 RUNS/ppg50ctxhr_fold2 e20 20     # after its training
#
# Run from the repository root on trig-login01. Submits N jobs (default 4) of submit_context_nights_ibi.sh, each
# starting when the one before has ended (afterany); --after JOBID makes the first wait for that job too (e.g.
# the last training job of the fold). The jobs are named nights-<run name>_<LABEL>, so a chain is easy to find:
#   squeue -u $USER -n nights-ppg50ctxhr_fold0_e20
# Refuses (nothing submitted) when
#   - a job of that name is already queued or running (one chain per output folder);
#   - any job named gen-ctx is queued or running (an older-style generation job could write the same folder);
#   - OUT/rollout/windows.f32 changed in the last 3 minutes (a generation is running there, e.g. in a debugjob:
#     let it pause first - its log then ends with "status": "paused");
#   - without --after, the checkpoint does not exist yet.
# Jobs left over after the nights and their IBI are done exit at once.
set -euo pipefail

JOBS=4
AFTER=""
while [ $# -gt 0 ]; do
  case "$1" in
    --jobs) JOBS="$2"; shift 2 ;;
    --after) AFTER="$2"; shift 2 ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) break ;;
  esac
done
if [ $# -lt 3 ]; then
  echo "usage: bash scripts/queue_context_nights.sh [--jobs N] [--after JOBID] RUN_DIR LABEL CHECKPOINT [options]" >&2
  exit 1
fi
RUN="$1"; LABEL="$2"; CHECKPOINT="$3"; shift 3
case "$JOBS" in ''|*[!0-9]*) echo "--jobs must be a positive number" >&2; exit 1 ;; esac
[ "$JOBS" -ge 1 ] || { echo "--jobs must be a positive number" >&2; exit 1; }
[ -f submit_context_nights_ibi.sh ] || { echo "run from the repository root (submit_context_nights_ibi.sh not here)" >&2; exit 1; }
[ -d "$RUN" ] || { echo "no run folder: $RUN" >&2; exit 1; }

NAME="nights-$(basename "$RUN")_${LABEL}"
OUT="${NIGHTS_ROOT:-/home/yxtao/links/scratch/dataset-generation-ppg50/nights}/$(basename "$RUN")_${LABEL}"

if [ -n "$(squeue -u "$USER" -h -n "$NAME" -o %i)" ]; then
  echo "refused: jobs named $NAME are already queued or running:" >&2
  squeue -u "$USER" -n "$NAME" >&2
  exit 1
fi
if [ -n "$(squeue -u "$USER" -h -n gen-ctx -o %i)" ]; then
  echo "refused: jobs named gen-ctx are queued or running (they may write $OUT); cancel them or let them finish:" >&2
  squeue -u "$USER" -n gen-ctx >&2
  exit 1
fi
if [ -f "$OUT/rollout/windows.f32" ] && [ -n "$(find "$OUT/rollout/windows.f32" -mmin -3)" ]; then
  echo "refused: $OUT is being generated right now (changed in the last 3 minutes); let it pause first" >&2
  exit 1
fi
if [ -z "$AFTER" ]; then
  case "$CHECKPOINT" in
    last|best) CK="$RUN/$CHECKPOINT.pt" ;;
    *[!0-9]*) CK="$CHECKPOINT" ;;
    *) CK="$RUN/checkpoints/$(printf 'epoch_%03d.pt' "$CHECKPOINT")" ;;
  esac
  [ -f "$CK" ] || { echo "refused: no checkpoint $CK yet (give --after JOBID to wait for the training)" >&2; exit 1; }
fi

DEP=()
[ -n "$AFTER" ] && DEP=(--dependency="afterany:$AFTER")
IDS=()
for i in $(seq 1 "$JOBS"); do
  J=$(sbatch --parsable -J "$NAME" ${DEP[@]+"${DEP[@]}"} submit_context_nights_ibi.sh "$RUN" "$LABEL" "$CHECKPOINT" "$@")
  J="${J%%;*}"
  IDS+=("$J")
  DEP=(--dependency="afterany:$J")
done
echo "$NAME: ${IDS[*]}${AFTER:+ (first waits for $AFTER)}"
echo "output: $OUT  |  progress: squeue -u $USER -n $NAME;  grep -h '\"event\"' /home/yxtao/links/scratch/dataset-generation/logs/gen_ctx_<job>.txt | tail -n 2"
