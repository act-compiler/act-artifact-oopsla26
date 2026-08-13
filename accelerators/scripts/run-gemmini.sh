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

echo
echo "########## (2) Compiler: ACT-Gemmini ##########"

pip install -e /act --quiet --root-user-action=ignore

echo
echo "(2.1) Generating the ACT-Gemmini backend from its TAIDL ISA specification..."

cd /act/accelerators/
python gemmini.py

rm -rf /act/compiled_asm/gemmini
mkdir -p /act/compiled_asm/gemmini/swlib /act/compiled_asm/gemmini/fuzz

# corpus size and name-column width, computed from the kernel files themselves
SWLIB_FILES=(/act/kernels/gemmini/swlib/*.hlo)
SWLIB_TOTAL=${#SWLIB_FILES[@]}
NAME_WIDTH=0
for f in "${SWLIB_FILES[@]}"; do
    n=$(basename -- "$f"); n="${n%.hlo}"
    [ "${#n}" -gt "$NAME_WIDTH" ] && NAME_WIDTH=${#n}
done
CTR_WIDTH=${#SWLIB_TOTAL}

echo
printf '(2.2) Experiment: SW-library kernels -- compilation and RTL performance\n'
printf '      %-9s%s\n' 'Corpus:' "kernels/gemmini/swlib (${SWLIB_TOTAL} kernels, .hlo stripped from names)"
printf '      %-9s%s\n' 'Metric:' 'Verilator cycle counts vs the Gemmini SW library'
printf '      %-9s%s\n' 'Figure:' '21(b), Appendix G'

echo
echo "  (2.2.1) Compiling the ${SWLIB_TOTAL} kernels (full search)..."

STATS_LOG=/act/compiled_asm/gemmini/swlib/stats.log
> "$STATS_LOG"

i=0
for file in "${SWLIB_FILES[@]}"; do
    i=$((i + 1))
    filename=$(basename -- "$file")
    name="${filename%.hlo}"

    rc=0
    output=$(/act/accelerators/backends/Gemmini \
        --input "$file" \
        --output "/act/compiled_asm/gemmini/swlib/${name}.asm.py" \
        --stats 2>&1) || rc=$?

    {
        echo "=== ${name} ==="
        echo "$output"
    } >> "$STATS_LOG"

    if [ "$rc" -ne 0 ]; then
        case $rc in
            124) verdict="TIMEOUT" ;;
            2|3|4|5|6) verdict="NO_LOWERING (exit $rc)" ;;
            7) verdict="BAD_ASM (exit $rc)" ;;
            *) verdict="CRASH (exit $rc)" ;;
        esac
        printf '[%*d/%d] %-*s | %s\n' "$CTR_WIDTH" "$i" "$SWLIB_TOTAL" "$NAME_WIDTH" "$name" "$verdict"
        echo "$output" | grep '^Error:' | head -1 | sed 's/^/      /' || true
        exit "$rc"
    fi

    ms=$(stat_ms "$output" total_time)
    printf '[%*d/%d] %-*s | Compile: %4dms | COMPILED\n' \
        "$CTR_WIDTH" "$i" "$SWLIB_TOTAL" "$NAME_WIDTH" "$name" "$ms"
done

echo
echo "  (2.2.2) Lowering the compiled assembly into C test kernels..."

python /act/evaluation/gemmini/codegen/asm_to_c.py

echo "      Staged ${SWLIB_TOTAL} C kernels in evaluation/gemmini/tests/"

END=$(date +%s)
if [ -n "${ACT_RUN_TIMINGS:-}" ]; then
    printf 'Gemmini\t%d\t%d\t%s\n' "$START" "$END" "" >> "$ACT_RUN_TIMINGS"
fi
