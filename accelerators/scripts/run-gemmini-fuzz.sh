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

pip install -e /act --quiet --root-user-action=ignore

# corpus size and name-column width, computed from the kernel files themselves
FUZZ_FILES=(/act/kernels/gemmini/fuzz/*.hlo)
FUZZ_TOTAL=${#FUZZ_FILES[@]}
NAME_WIDTH=0
for f in "${FUZZ_FILES[@]}"; do
    n=$(basename -- "$f"); n="${n%.gen.hlo}"
    [ "${#n}" -gt "$NAME_WIDTH" ] && NAME_WIDTH=${#n}
done
CTR_WIDTH=${#FUZZ_TOTAL}

echo
printf '(2.4) Experiment: fuzz kernels -- compilation time\n'
printf '      %-9s%s\n' 'Corpus:' "kernels/gemmini/fuzz (${FUZZ_TOTAL} kernels, .gen.hlo stripped from names)"
printf '      %-9s%s\n' 'Metric:' 'end-to-end compilation time, stop at first lowering'
printf '      %-9s%s\n' 'Figure:' '23'
echo

FUZZ_STATS=/act/compiled_asm/gemmini/fuzz/stats.log
> "$FUZZ_STATS"

i=0
for file in "${FUZZ_FILES[@]}"; do
    i=$((i + 1))
    filename=$(basename -- "$file")
    name="${filename%.gen.hlo}"

    rc=0
    output=$(/act/accelerators/backends/Gemmini \
        --input "$file" \
        --output "/act/compiled_asm/gemmini/fuzz/${filename%.hlo}.asm.py" \
        --stats \
        --stop-at-first 2>&1) || rc=$?

    {
        echo "=== ${name} ==="
        echo "$output"
    } >> "$FUZZ_STATS"

    if [ "$rc" -ne 0 ]; then
        case $rc in
            124) verdict="TIMEOUT" ;;
            2|3|4|5|6) verdict="NO_LOWERING (exit $rc)" ;;
            7) verdict="BAD_ASM (exit $rc)" ;;
            *) verdict="CRASH (exit $rc)" ;;
        esac
        printf '[%*d/%d] %-*s | %s\n' "$CTR_WIDTH" "$i" "$FUZZ_TOTAL" "$NAME_WIDTH" "$name" "$verdict"
        echo "$output" | grep '^Error:' | head -1 | sed 's/^/      /' || true
        exit "$rc"
    fi

    ms=$(stat_ms "$output" total_time)
    printf '[%*d/%d] %-*s | Compile: %4dms | COMPILED\n' \
        "$CTR_WIDTH" "$i" "$FUZZ_TOTAL" "$NAME_WIDTH" "$name" "$ms"
done

echo
echo "Statistics saved to compiled_asm/gemmini/fuzz/stats.log."

SWLIB_TOTAL=$(ls /act/kernels/gemmini/swlib/*.hlo | wc -l)
TOTAL=$((SWLIB_TOTAL + FUZZ_TOTAL))
END=$(date +%s)
ELAPSED=$((END - START))
echo
echo "########## (2) ACT-Gemmini Complete -- ${TOTAL}/${TOTAL} compiled | $(fmt_elapsed $ELAPSED) ##########"

if [ -n "${ACT_RUN_TIMINGS:-}" ]; then
    printf 'Gemmini\t%d\t%d\t%s\n' "$START" "$END" "${TOTAL}/${TOTAL} compiled" >> "$ACT_RUN_TIMINGS"
fi
