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
echo "########## (1) Compiler: ACT-QKV ##########"

pip install -e /act --quiet --root-user-action=ignore

echo
echo "(1.1) Generating the ACT-QKV backend from its TAIDL ISA specification..."

cd /act/accelerators/
python qkv.py

echo
echo "(1.2) Compiling the QKV attention kernel..."

rm -rf /act/compiled_asm/qkv
mkdir -p /act/compiled_asm/qkv

rc=0
output=$(/act/accelerators/backends/QKV \
    --input /act/kernels/qkv/qkv.hlo \
    --output /act/compiled_asm/qkv/qkv.asm.py \
    --stats 2>&1) || rc=$?

{
    echo "=== qkv.hlo ==="
    echo "$output"
} >> /act/compiled_asm/qkv/stats.log

if [ "$rc" -ne 0 ]; then
    echo "$output" >&2
    exit "$rc"
fi

ms=$(stat_ms "$output" total_time)
printf '[1/1] qkv.hlo | Compile: %4dms | COMPILED\n' "$ms"

echo
echo "Assembly saved to compiled_asm/qkv/qkv.asm.py."

END=$(date +%s)
ELAPSED=$((END - START))
echo
echo "########## (1) ACT-QKV Complete -- 1/1 compiled | $(fmt_elapsed $ELAPSED) ##########"

if [ -n "${ACT_RUN_TIMINGS:-}" ]; then
    printf 'QKV\t%d\t%d\t%s\n' "$START" "$END" "1/1 compiled" >> "$ACT_RUN_TIMINGS"
fi
