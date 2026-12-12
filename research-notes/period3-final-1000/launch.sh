#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=results/period3-final-1000
name=period3-final-1000
mkdir -p "$d"/{monitor,benchmark,checkpoints,replications,summaries,reports,figures}
case "${1:-start}" in
  start)
    if tmux has-session -t "$name" 2>/dev/null; then
      echo "Existing session $name"
      exit 0
    fi
    rm -f "$d/monitor/STOP"
    tmux new-session -d -s "$name" "bash research-notes/period3-final-1000/launch.sh foreground >> $d/monitor/service.log 2>&1"
    ;;
  stop) touch "$d/monitor/STOP" ;;
  foreground)
    sha256sum -c "$d/code_snapshot/sources.sha256" >/dev/null
    sha256sum -c "$d/manifest/seeds.sha256" >/dev/null
    export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
    export MPLBACKEND=Agg
    exec /root/miniconda3/bin/conda run --no-capture-output -n myconda python research-notes/period3-final-1000/schedule.py
    ;;
  *) echo "Usage: $0 {start|stop|foreground}" >&2; exit 2 ;;
esac
