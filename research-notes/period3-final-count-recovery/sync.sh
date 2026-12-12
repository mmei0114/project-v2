#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
root=results/period3-final-count-recovery
remote=/root/period3-extension-project/$root
host=root@px2-jcy.matpool.com
rsh="ssh -S /tmp/period3-count-recovery.sock -p 28419 -o BatchMode=yes -o ConnectTimeout=8"
while :; do
    if rsync -a --partial --timeout=60 -e "$rsh" "$host:$remote/" "$root/" \
          --exclude='/review-package/' --exclude='/reports/' --exclude='/config/' --exclude='/monitor/sync-local.log'; then
        date '+%F %T %Z' | $rsh "$host" "cat > $remote/monitor/local-sync.txt"
    fi
    [ "${1:-once}" = loop ] || exit 0
    if [ -f "$root/manifest/remote-results.sha256" ]; then
        rsync -a --timeout=60 -e "$rsh" "$host:$remote/reports/COUNT_RECOVERY_REPORT.md" "$root/reports/COUNT_RECOVERY_REPORT.md"
        (cd "$root" && shasum -a 256 -c manifest/remote-results.sha256) > "$root/manifest/local-check.log"
        break
    fi
    sleep 50
done
