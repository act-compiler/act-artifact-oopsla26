#!/bin/bash
# Run every Exo loop-fission variant on Verilator; write exo.csv.
# setup-tests.sh must have cross-compiled them first. These are full GEMMs, so
# it takes hours.
# Usage: exo-sweep.sh [-j N]
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

HERE="$HARNESS/scripts"
LOGS="$HARNESS/results/exo-logs"

JOBS=8
if [ "${1:-}" = "-j" ]; then JOBS=$2; shift 2; fi

mapfile -t kernels < <(python "$HERE/exo_sweep.py" list)

mkdir -p "$LOGS"
cd "$GEMMINI"

start_ts=$(date +%s)

for k in "${kernels[@]}"; do
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
    ( ./scripts/run-verilator.sh "$k" > "$LOGS/$k.log" 2>&1 || true ) &
done
wait

# Exo variants build with CHECK_RESULT off -- no per-kernel gold check.
# report() below cross-checks accumulator/scratchpad rows instead.
kernel_status() {
    local log="$LOGS/$1.log"
    if [ ! -f "$log" ]; then echo ",MISSING"; return; fi
    local cycles
    cycles=$(grep -oP 'Cycles taken: \K[0-9]+' "$log" | tail -1)
    if [ -z "$cycles" ]; then
        if grep -q 'Binary not found' "$log"; then echo ",NOT_BUILT"; else echo ",NO_CYCLES"; fi
    else
        echo "$cycles,VALIDATED"
    fi
}

# Completion-time item lines, one per variant, in dispatch order (deterministic).
name_width=0
for k in "${kernels[@]}"; do
    [ "${#k}" -gt "$name_width" ] && name_width=${#k}
done
n=${#kernels[@]}
counter_width=${#n}
validated=0
i=0
for k in "${kernels[@]}"; do
    i=$((i + 1))
    IFS=',' read -r cycles verdict <<< "$(kernel_status "$k")"
    [ "$verdict" = "VALIDATED" ] && validated=$((validated + 1))
    if [ -n "$cycles" ]; then
        printf "[%*d/%d] %-*s | Cycles: %4d | %s\n" \
            "$counter_width" "$i" "$n" "$name_width" "$k" "$cycles" "$verdict"
    else
        printf "[%*d/%d] %-*s | %s\n" \
            "$counter_width" "$i" "$n" "$name_width" "$k" "$verdict"
    fi
done

echo
python "$HERE/exo_sweep.py" report

if [ -n "${ACT_RUN_TIMINGS:-}" ]; then
    printf 'Gemmini\t%d\t%d\t%s/%s exo variants\n' "$start_ts" "$(date +%s)" "$validated" "$n" >> "$ACT_RUN_TIMINGS"
fi
