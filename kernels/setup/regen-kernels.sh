#!/bin/bash

set -e

export PYTHONUNBUFFERED=1

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
KERNELS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# Shipped corpus sizes; a partial regeneration must not pass as a full one.
TPU_EXPECTED=1055
STRESS_EXPECTED=3
FUZZ_EXPECTED=100

START=$(date +%s)

# Xs / XmYYs / XhYYm elapsed formatting
fmt_elapsed() {
    local s=$1
    if [ "$s" -ge 3600 ]; then
        printf '%dh %02dm' $((s / 3600)) $((s % 3600 / 60))
    elif [ "$s" -ge 60 ]; then
        printf '%dm %02ds' $((s / 60)) $((s % 60))
    else
        printf '%ds' "$s"
    fi
}

# Generator chatter goes to the run log dir, as the Gemmini stage does.
LOGDIR=""
if [ -n "${ACT_RUN_LOGS:-}" ]; then
    LOGDIR="$ACT_RUN_LOGS"
    mkdir -p "$LOGDIR"
fi

# Quiet to a log when the run dir is set; surface the tail on failure.
run_setup() {
    local script="$1" log="$2"
    if [ -z "$LOGDIR" ]; then
        "$script"
    elif ! "$script" > "$LOGDIR/$log" 2>&1; then
        echo "Error: $(basename "$script") failed; last lines of $log:" >&2
        tail -20 "$LOGDIR/$log" >&2
        exit 1
    fi
}

count_gen() {
    find "$1" -maxdepth 1 -name '*.gen.hlo' 2>/dev/null | wc -l
}

# A short corpus means a generator gave up partway; that must fail the run.
check_count() {
    local label="$1" got="$2" want="$3"
    if [ "$got" -ne "$want" ]; then
        echo "Error: $label holds $got kernels after regeneration, expected $want." >&2
        exit 1
    fi
}

echo
echo "########## (0) Kernels ##########"

echo
echo "(0.1) Regenerating the NKI corpus from the TPUGraphs tile dataset..."
run_setup "$SCRIPT_DIR/tpugraphs/setup_tpugraphs.sh" kernels-tpugraphs.log
TPU_N=$(count_gen "$KERNELS_DIR/nki/tpugraphs")
STRESS_N=$(count_gen "$KERNELS_DIR/nki/stress")
check_count "kernels/nki/tpugraphs" "$TPU_N" "$TPU_EXPECTED"
check_count "kernels/nki/stress" "$STRESS_N" "$STRESS_EXPECTED"
printf '      kernels/nki/tpugraphs: %s kernels | kernels/nki/stress: %s kernels\n' \
    "$TPU_N" "$STRESS_N"

echo
echo "(0.2) Regenerating the Gemmini fuzz corpus with NNSmith..."
run_setup "$SCRIPT_DIR/nnsmith/setup_nnsmith.sh" kernels-nnsmith.log
FUZZ_N=$(count_gen "$KERNELS_DIR/gemmini/fuzz")
check_count "kernels/gemmini/fuzz" "$FUZZ_N" "$FUZZ_EXPECTED"
printf '      kernels/gemmini/fuzz: %s kernels | kernels/gemmini/summary.csv rewritten\n' "$FUZZ_N"

SUMMARY="${TPU_N} tpugraphs, ${STRESS_N} stress, ${FUZZ_N} fuzz"

END=$(date +%s)
ELAPSED=$((END - START))

echo
echo "########## (0) Kernels Complete -- ${SUMMARY} | $(fmt_elapsed $ELAPSED) ##########"

if [ -n "${ACT_RUN_TIMINGS:-}" ]; then
    printf 'Kernels\t%d\t%d\t%s\n' "$START" "$END" "$SUMMARY" >> "$ACT_RUN_TIMINGS"
fi
