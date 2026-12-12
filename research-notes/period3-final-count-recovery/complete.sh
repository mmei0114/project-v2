#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root=results/period3-final-count-recovery
while ! grep -q '"state": "FINISHED"' "$root/monitor/queue.json" 2>/dev/null; do
    sleep 20
done
if [ -f "$root/monitor/queue-poisson.json" ]; then
    while ! grep -q '"state": "FINISHED"' "$root/monitor/queue-poisson.json"; do sleep 20; done
fi
while pgrep -f '[p]ython research-notes/period3-final-count-recovery/(oracle_probe|move_audit).py' >/dev/null; do
    sleep 20
done
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
p=/root/miniconda3/envs/myconda/bin/python
"$p" research-notes/period3-final-count-recovery/recovery_report.py
touch "$root/monitor/STOP"
sleep 22
mkdir -p "$root/manifest"
mkdir -p "$root/attempt-history"
mkdir -p "$root/code-snapshot"
tar -czf "$root/code-snapshot/recovery.tar.gz" --exclude=__pycache__ research-notes/period3-final-count-recovery
sha256sum src/{model,mcem,adaptive_mcem,convergence_reference,guarded_validation,validate_fixed_endpoint,joint_information,endpoint_certificate}.py > "$root/code-snapshot/original-source.sha256"
(cd "$root" && find diagnostics cases attempt-history config code-snapshot -type f ! -name '*.tmp' -print0 | sort -z | xargs -0 sha256sum) > "$root/manifest/remote-results.sha256.tmp"
mv "$root/manifest/remote-results.sha256.tmp" "$root/manifest/remote-results.sha256"
