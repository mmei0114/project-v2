#!/usr/bin/env bash
# Incremental case copies plus independent SHA-256 and task ID verification.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=results/period3-final-extension
remote=/root/period3-extension-project/$root
host=root@px2-jcy.matpool.com
sock=${PERIOD3_EXTENSION_SOCKET:-/tmp/period3-extension-28419.sock}
rsh="ssh -S $sock -p 28419 -o BatchMode=yes -o ConnectTimeout=8"
mkdir -p "$root/monitor"
loop=${1:-once}
i=0
while :; do
  if rsync -a --timeout=65 -e "$rsh" "$host:$remote/monitor/" "$root/monitor/" --exclude='*.lock'; then
    if ((i % 12 == 0)) || [[ "$loop" != loop ]] ||
       grep -q '^Status: FINISHED' "$root/monitor/progress.log" 2>/dev/null; then
      scratch=$(mktemp -d /tmp/p3-ext-sync.XXXXXX)
      shcmd="cd $remote && find tasks -name status.json -print | sort"
      if $rsh "$host" "$shcmd" > "$scratch/all"; then
        if [[ ! -f "$root/monitor/local-verified.txt" ]]; then touch "$root/monitor/local-verified.txt"; fi
        LC_ALL=C sort -u "$scratch/all" > "$scratch/sorted"
        if grep -q '^Status: FINISHED' "$root/monitor/progress.log" 2>/dev/null; then
          sed 's@/status.json$@/@' "$scratch/sorted" > "$scratch/new"
        else
          LC_ALL=C sort -u "$root/monitor/local-verified.txt" > "$scratch/known"
          comm -23 "$scratch/sorted" "$scratch/known" | sed 's@/status.json$@/@' > "$scratch/new"
        fi
        if [[ -s "$scratch/new" ]]; then
          rsync -ar --timeout=120 --partial -e "$rsh" --files-from="$scratch/new" "$host:$remote/" "$root/"
        fi
        rsync -a --timeout=120 --exclude='*.lock' --exclude='/tasks/' --exclude='/monitor/' -e "$rsh" "$host:$remote/" "$root/"
        conda run --no-capture-output -n yellow python research-notes/period3-final-extension/verify.py || { sleep 15; continue; }
        n=$(wc -l < "$root/monitor/local-verified.txt" | tr -d ' ')
        printf '{"utc":"%s","verified":%s}\n' "$(date -u +%FT%TZ)" "$n" | $rsh "$host" "cd $remote/monitor && cat > local-sync.tmp && mv local-sync.tmp local-sync.json"
      fi
      rm -rf "$scratch"
    fi
  fi
  if [[ "$loop" != loop ]]; then exit 0; fi
  if [[ -f "$root/manifest/final.sha256" && -f "$root/summaries/local-final-validation.json" ]]; then exit 0; fi
  i=$((i+1))
  sleep 50
done
