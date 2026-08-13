#!/bin/bash
trap "exit" INT TERM
trap 'rc=$?; trap "" TERM; kill 0 2>/dev/null; exit $rc' EXIT

set -e

export PYTHONUNBUFFERED=1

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

# integer ms parsed from a captured "[STATS] <key>=<num>(m?s)" line
stat_ms() {
    printf '%s\n' "$1" | awk -v key="$2" '
        $0 ~ "^\\[STATS\\] " key "=" {
            line = $0
            sub("^\\[STATS\\] " key "=", "", line)
            if (line ~ /ms$/) { sub(/ms$/, "", line); ms = line }
            else { sub(/s$/, "", line); ms = line * 1000 }
            printf "%d", int(ms + 0.5)
            exit
        }
    '
}

NEURONXCC=""
for arg in "$@"; do
    case "$arg" in
        --rerun-neuronxcc) NEURONXCC="--rerun-neuronxcc" ;;
        *) echo "Unknown flag: $arg"; exit 1 ;;
    esac
done

echo
echo "########## (3) Compiler: ACT-NKI ##########"

pip install -e /act --quiet --root-user-action=ignore

echo
echo "(3.1) Generating the ACT-NKI backend from its TAIDL ISA specification..."

cd /act/accelerators/
python nki.py

TPU_TOTAL_CORPUS=$(ls /act/kernels/nki/tpugraphs/*.hlo | wc -l)

echo
printf '(3.2) Experiment: TPUGraphs coverage -- compilation and correctness\n'
printf '      %-9s%s\n' 'Corpus:' "kernels/nki/tpugraphs (${TPU_TOTAL_CORPUS} kernels)"
printf '      %-9s%s\n' 'Metric:' 'compile with ACT-NKI, then check on the AWS NKI simulator vs a jaxlib XLA oracle'
printf '      %-9s%s\n' 'Figure:' '20(a)'
echo

mkdir -p /act/compiled_asm/nki/tpugraphs
python /act/evaluation/nki/eval_nki.py $NEURONXCC

# tpugraphs pass count for the stage-complete footer, from eval_nki.py's summary log
COVERAGE_LOG=/act/compiled_asm/nki/coverage_results.log
SUMMARY_LINE=$(grep '^SUMMARY' "$COVERAGE_LOG" | tail -1)
TPU_TOTAL=$(printf '%s' "$SUMMARY_LINE" | sed -n 's/.*total=\([0-9]*\).*/\1/p')
TPU_CORRECT=$(printf '%s' "$SUMMARY_LINE" | sed -n 's/.*act_correct=\([0-9]*\).*/\1/p')

mkdir -p /act/compiled_asm/nki/stress
STRESS_FILES=(/act/kernels/nki/stress/*.hlo)
STRESS_TOTAL=${#STRESS_FILES[@]}
NAME_WIDTH=0
for f in "${STRESS_FILES[@]}"; do
    n=$(basename -- "$f"); n="${n%.gen.hlo}"
    [ "${#n}" -gt "$NAME_WIDTH" ] && NAME_WIDTH=${#n}
done
CTR_WIDTH=${#STRESS_TOTAL}

echo
printf '(3.3) Experiment: stress kernels -- compilation time\n'
printf '      %-9s%s\n' 'Corpus:' "kernels/nki/stress (${STRESS_TOTAL} kernels, .gen.hlo stripped from names)"
printf '      %-9s%s\n' 'Metric:' 'end-to-end compilation time, stop at first lowering'
printf '      %-9s%s\n' 'Figure:' '23'
echo

STRESS_STATS=/act/compiled_asm/nki/stress/stats.log
> "$STRESS_STATS"

STRESS_COMPILED=0
i=0
for file in "${STRESS_FILES[@]}"; do
    i=$((i + 1))
    filename=$(basename -- "$file")
    name="${filename%.gen.hlo}"

    rc=0
    output=$(timeout 3 /act/accelerators/backends/NKI \
        --input "$file" \
        --output "/act/compiled_asm/nki/stress/${filename%.hlo}.asm.py" \
        --stats --stop-at-first 2>&1) || rc=$?

    {
        echo "=== ${name} ==="
        echo "$output"
    } >> "$STRESS_STATS"

    if [ "$rc" -eq 0 ]; then
        STRESS_COMPILED=$((STRESS_COMPILED + 1))
        ms=$(stat_ms "$output" total_time)
        printf '[%*d/%d] %-*s | Compile: %4dms | COMPILED\n' \
            "$CTR_WIDTH" "$i" "$STRESS_TOTAL" "$NAME_WIDTH" "$name" "$ms"
    else
        case $rc in
            124) verdict="TIMEOUT" ;;
            2|3|4|5|6) verdict="NO_LOWERING (exit $rc)" ;;
            7) verdict="BAD_ASM (exit $rc)" ;;
            *) verdict="CRASH (exit $rc)" ;;
        esac
        printf '[%*d/%d] %-*s | %s\n' "$CTR_WIDTH" "$i" "$STRESS_TOTAL" "$NAME_WIDTH" "$name" "$verdict"
        echo "$output" | grep '^Error:' | head -1 | sed 's/^/      /' || true
    fi
done

END=$(date +%s)
ELAPSED=$((END - START))
echo
echo "########## (3) ACT-NKI Complete -- ${TPU_CORRECT}/${TPU_TOTAL} validated, ${STRESS_COMPILED}/${STRESS_TOTAL} compiled | $(fmt_elapsed $ELAPSED) ##########"

if [ -n "${ACT_RUN_TIMINGS:-}" ]; then
    printf 'NKI\t%d\t%d\t%s\n' "$START" "$END" "${TPU_CORRECT}/${TPU_TOTAL} validated, ${STRESS_COMPILED}/${STRESS_TOTAL} compiled" >> "$ACT_RUN_TIMINGS"
fi
