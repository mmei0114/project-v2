#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=results/period3-final-extension
name=period3-final-extension
mkdir -p "$d"/{monitor,manifest,tasks,reports,summaries,figures,environment,beamer-ready}
case "${1:-start}" in
start)
  if tmux has-session -t "$name" 2>/dev/null; then exit 0; fi
  rm -f "$d/monitor/STOP"
  tmux new-session -d -s "$name" "bash research-notes/period3-final-extension/launch.sh foreground >> $d/monitor/service.log 2>&1"
  ;;
stop) touch "$d/monitor/STOP" ;;
foreground)
  export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1 MPLBACKEND=Agg
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
  exec /root/miniconda3/envs/myconda/bin/python research-notes/period3-final-extension/scheduler.py
  ;;
esac
