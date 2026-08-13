#!/bin/bash
# Run the ACT Gemmini kernels and their baselines on Verilator; write swlib.csv.
# Usage: run-sweep.sh [-j N] [kernel ...]
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

SWLIB=$(cat <<'EOF'
supported,AxB+C,AxB_plus_C,AxB_plus_C_library
supported,AxB,AxB,AxB_library
supported,A+B,A_plus_B,A_plus_B_library
composite,A+B+C,A_plus_B_plus_C,A_plus_B_plus_C_library
composite,A+B+C+D,A_plus_B_plus_C_plus_D,A_plus_B_plus_C_plus_D_library
composite,AxB+AxC,AxB_plus_AxC,AxB_plus_AxC_library
composite,AxB+C+D,AxB_plus_C_plus_D,AxB_plus_C_plus_D_library
composite,AxBxC,AxBxC,AxBxC_library
composite,AxBxC+A,AxBxC_plus_A,AxBxC_plus_A_library
composite,AxBxC+D,AxBxC_plus_D,AxBxC_plus_D_library
composite,AxBxCxA,AxBxCxA,AxBxCxA_library
composite,AxBxCxD,AxBxCxD,AxBxCxD_library
not supported,broadcast,broadcast,broadcast_library
not supported,reverse,reverse,reverse_library
not supported,reduce,reduce,reduce_library
EOF
)

RESULTS="$HARNESS/results"
LOGS="$RESULTS/swlib-logs"

JOBS=8
if [ "${1:-}" = "-j" ]; then JOBS=$2; shift 2; fi

if [ $# -gt 0 ]; then
    kernels=("$@")
else
    mapfile -t kernels < <(echo "$SWLIB" | cut -d, -f3,4 | tr ',' '\n' | sort -u)
fi

mkdir -p "$LOGS"
cd "$GEMMINI"

start_ts=$(date +%s)

for k in "${kernels[@]}"; do
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
    ( ./scripts/run-verilator.sh "$k" > "$LOGS/$k.log" 2>&1 || true ) &
done
wait

# Cycle count and gold-check status for one kernel.
kernel_status() {
    local log="$LOGS/$1.log"
    if [ ! -f "$log" ]; then echo ",MISSING"; return; fi
    local cycles
    cycles=$(grep -oP 'Cycles taken: \K[0-9]+' "$log" | tail -1)
    if [ -z "$cycles" ]; then
        if grep -q 'Binary not found' "$log"; then echo ",NOT_BUILT"; else echo ",NO_CYCLES"; fi
    elif grep -q 'Success' "$log"; then
        echo "$cycles,OK"
    else
        echo "$cycles,UNCHECKED"
    fi
}

# A kernel is only trusted when it both printed a cycle count and passed its own
# gold check; kernels built with CHECK_RESULT 0 print no "Success" line.
measure() {
    for k in "${kernels[@]}"; do
        echo "$k,$(kernel_status "$k")"
    done
}

echo "$SWLIB" | awk -F, -v OFS=, '
    NR == FNR { cyc[$1] = $2; st[$1] = $3; next }
    FNR == 1 { print "class,label,kernel,cycles,baseline,baseline_cycles,status" }
    {
        a = cyc[$3]; b = cyc[$4]
        if (a == "" || b == "") print $1, $2, $3, a, $4, b, "INCOMPLETE"
        else print $1, $2, $3, a, $4, b, st[$3] "/" st[$4]
    }
' <(measure) - > "$RESULTS/swlib.csv"

# Completion-time item lines, one per kernel, in dispatch order (deterministic).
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
    IFS=',' read -r cycles status <<< "$(kernel_status "$k")"
    kind="ACT-Gemmini"
    [[ "$k" == *_library ]] && kind="Library"
    case "$status" in
        OK) verdict="VALIDATED"; validated=$((validated + 1)) ;;
        UNCHECKED) verdict="MISMATCH" ;;
        *) verdict="$status" ;;
    esac
    if [ -n "$cycles" ]; then
        printf "[%*d/%d] %-*s | %-11s | Cycles: %4d | %s\n" \
            "$counter_width" "$i" "$n" "$name_width" "$k" "$kind" "$cycles" "$verdict"
    else
        printf "[%*d/%d] %-*s | %-11s | %s\n" \
            "$counter_width" "$i" "$n" "$name_width" "$k" "$kind" "$verdict"
    fi
done

echo
awk -F, '
    NR == 1 { next }
    {
        n++; cls[n] = $1; lbl[n] = $2; act[n] = $4; base[n] = $6
        if ($4 != "" && $6 != "" && $4 + 0 > 0) {
            spd[n] = $6 / $4
            log_sum += log(spd[n]); log_n++
        }
    }
    END {
        w1 = length("Class"); w2 = length("Kernel"); w3 = length("ACT-Gemmini")
        w4 = length("Library"); w5 = length("Speedup")
        for (i = 1; i <= n; i++) {
            if (length(cls[i]) > w1) w1 = length(cls[i])
            if (length(lbl[i]) > w2) w2 = length(lbl[i])
            if (length(act[i]) > w3) w3 = length(act[i])
            if (length(base[i]) > w4) w4 = length(base[i])
            sp[i] = (i in spd) ? sprintf("%.2fx", spd[i]) : ""
            if (length(sp[i]) > w5) w5 = length(sp[i])
        }
        geomean = (log_n > 0) ? sprintf("%.2fx", exp(log_sum / log_n)) : ""
        if (length(geomean) > w5) w5 = length(geomean)

        fmt = "%-" w1 "s  %-" w2 "s  %" w3 "s  %" w4 "s  %" w5 "s\n"
        printf fmt, "Class", "Kernel", "ACT-Gemmini", "Library", "Speedup"
        printf "%s  %s  %s  %s  %s\n", bar(w1), bar(w2), bar(w3), bar(w4), bar(w5)
        for (i = 1; i <= n; i++) printf fmt, cls[i], lbl[i], act[i], base[i], sp[i]
        printf "%s  %s  %s  %s  %s\n", bar(w1), bar(w2), bar(w3), bar(w4), bar(w5)
        printf "%-" w1 "s  %-" w2 "s  %" w3 "s  %" w4 "s  %" w5 "s\n", "", "geomean", "", "", geomean
    }
    function bar(w,    s, i) { s = ""; for (i = 0; i < w; i++) s = s "-"; return s }
' "$RESULTS/swlib.csv"

echo
echo "Cycle counts saved to evaluation/gemmini/results/swlib.csv."

if [ -n "${ACT_RUN_TIMINGS:-}" ]; then
    printf 'Gemmini\t%d\t%d\t%s/%s simulated\n' "$start_ts" "$(date +%s)" "$validated" "$n" >> "$ACT_RUN_TIMINGS"
fi
