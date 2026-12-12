#!/usr/bin/env bash
set -eu
d=results/period3-final-count-recovery
prior_cpu=$(cat /sys/fs/cgroup/cpuacct/cpuacct.usage 2>/dev/null || echo 0)
prior_time=$(date +%s)
while :; do
    cpu=$(cat /sys/fs/cgroup/cpuacct/cpuacct.usage 2>/dev/null || echo 0)
    now=$(date +%s)
    {
        echo 'PERIOD-3 COUNT RESPONSE RECOVERY'
        date '+Last updated: %F %T %Z'
        for f in poisson nb; do
            if [ -f "$d/diagnostics/$f-local.json" ]; then
                echo "$f local validation: checkpoint available"
            elif [ -f "$d/diagnostics/$f.json" ]; then
                echo "$f: archived diagnosis available, local test pending"
            else
                echo "$f: archived diagnosis running"
            fi
        done
        if [ -f "$d/monitor/stage.txt" ]; then cat "$d/monitor/stage.txt"; fi
        if [ -f "$d/monitor/stage-poisson.txt" ]; then cat "$d/monitor/stage-poisson.txt"; fi
        processes=$(ps -eo pid,etimes,pcpu,rss,args | grep -E '[p]ython research-notes/period3-final-count-recovery/' || true)
        printf '%s\n' "$processes" | awk 'NF{n++;print} END{print "Active workers: " n+0 " / 12"}'
        awk -v cpu="$cpu" -v old="$prior_cpu" -v time="$((now-prior_time))" 'BEGIN{if(time>0 && cpu>0) printf "CPU utilization: %.1f%%\n",100*(cpu-old)/(time*12e9);else print "CPU utilization: sample pending"}'
        printf 'Last local sync: '; cat "$d/monitor/local-sync.txt" 2>/dev/null || echo pending
    } > "$d/monitor/progress.tmp"
    mv "$d/monitor/progress.tmp" "$d/monitor/progress.log"
    prior_cpu=$cpu
    prior_time=$now
    [ ! -e "$d/monitor/STOP" ] || exit 0
    sleep 20
done
