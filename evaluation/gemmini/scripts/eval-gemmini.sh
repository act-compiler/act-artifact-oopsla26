#!/bin/bash
# Cross-compile the Gemmini kernels and measure them on Verilator.
# Runs in the baseline image; accelerators/scripts/run-gemmini.sh must run first.
# Usage: eval-gemmini.sh [-j N] [--rerun-exo-sweep]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HARNESS="$(cd "$HERE/.." && pwd)"
TESTS="$HARNESS/tests"

JOBS=$(( $(nproc) > 2 ? $(nproc) - 2 : 1 ))
EXO_SWEEP=0
while [ $# -gt 0 ]; do
    case $1 in
        -j) JOBS=$2; shift 2 ;;
        --rerun-exo-sweep) EXO_SWEEP=1; shift ;;
        *) echo "Usage: $0 [-j N] [--rerun-exo-sweep]"; exit 1 ;;
    esac
done

# Formats elapsed seconds as Xs / XmYYs / XhYYm.
format_elapsed() {
    local s=$1
    if [ "$s" -ge 3600 ]; then printf '%dh %02dm' $((s / 3600)) $(((s % 3600) / 60))
    elif [ "$s" -ge 60 ]; then printf '%dm %02ds' $((s / 60)) $((s % 60))
    else printf '%ds' "$s"; fi
}

# Third-party output goes to its own log file.
if [ -n "${ACT_RUN_LOGS:-}" ]; then
    LOGDIR="$ACT_RUN_LOGS"
else
    LOGDIR="$HARNESS/results"
fi

if [ -z "$(ls "$TESTS"/*.c 2>/dev/null)" ]; then
    echo "No Gemmini C kernels found. Run accelerators/scripts/run-gemmini.sh first."
    exit 1
fi

mkdir -p "$LOGDIR"

# Cross-compiles tests/*.c; both streams go to log_name.
crosscompile() {
    local log_name=$1 log t0 t1 built
    log="$LOGDIR/$log_name"
    t0=$(date +%s)
    "$HERE/setup-tests.sh" > "$log" 2>&1
    t1=$(date +%s)
    # Each kernel builds baremetal, linux, and pk variants -- count only baremetal.
    built=$(awk '/^Built binaries in/ { f = 1; next } f && /-baremetal$/ { n++ } END { print n + 0 }' "$log")
    echo "        Built $built baremetal binaries | riscv64-unknown-elf, $JOBS jobs | $(format_elapsed $((t1 - t0)))"
}

echo
echo "  (2.2.3) Cross-compiling the C kernels for the Gemmini SoC..."
crosscompile "gemmini-crosscompile.log"

echo
echo "  (2.2.4) Running the SW-library kernels on Verilator..."
"$HERE/run-sweep.sh" -j "$JOBS"

echo
echo "(2.3) Experiment: Exo loop-fission sweep -- RTL performance"
echo "      Corpus:  evaluation/gemmini/templates/exo (112 variants)"
echo "      Metric:  Verilator cycle counts vs the Exo library"
echo "      Figure:  21(a), Appendix F"
if [ "$EXO_SWEEP" = 1 ]; then
    echo
    echo "  (2.3.1) Generating the Exo loop-fission variants..."
    python "$HERE/exo_sweep.py" generate

    echo
    echo "  (2.3.2) Cross-compiling the Exo variants for the Gemmini SoC..."
    crosscompile "gemmini-exo-crosscompile.log"

    echo
    echo "  (2.3.3) Running the Exo loop-fission sweep on Verilator..."
    "$HERE/exo-sweep.sh" -j "$JOBS"
else
    echo "      SKIPPED -- reusing plots/paper_data/gemmini_exo_perf.csv"
    echo "      Pass --rerun-exo-sweep to measure all 112 again (more than a day)."
fi

rm -f "$TESTS"/*.c
