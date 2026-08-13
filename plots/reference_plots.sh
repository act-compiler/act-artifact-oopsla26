#!/bin/bash

# Regenerates the paper figures from a directory of CSV tables.
# Usage: reference_plots.sh [data_dir] [output_dir]

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"

# Both default to plots/paper_data/; full.sh points them at its own run folder.
DATA="${1:-$HERE/paper_data}"
OUTPUT="${2:-$DATA}"

REL_OUTPUT="${OUTPUT#"$REPO"/}"

# full.sh runs this as stage 5; kick-tires.sh exports 2 for its own numbering.
ACT_FIGURES_STAGE="${ACT_FIGURES_STAGE:-5}"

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

echo
echo "########## (${ACT_FIGURES_STAGE}) Figures ##########"

echo
echo "(${ACT_FIGURES_STAGE}.1) Redrawing the paper figures from the measured tables..."
printf "      %-27s| %-11s| %s\n" "perf-summary.pdf" "Figure 20" "NKI coverage and geomean speedup"
printf "      %-27s| %-11s| %s\n" "perf-gemmini.pdf" "Figure 21" "speedup over Exo and the SW library"
printf "      %-27s| %-11s| %s\n" "compilation_time.pdf" "Figure 23" "compilation-time breakdown"
printf "      %-27s| %-11s| %s\n" "perf-gemmini-appendix.pdf" "Appendix G" \
    "speedup and relative data movement"

# Each script's own "Wrote <abspath>" line is dropped -- the table above already
# names every figure, and the run dir is a container path when full.sh calls in.
python3 -B "$HERE/perf-summary.py" --data "$DATA" --output "$OUTPUT" | sed '/^Wrote /d'
python3 -B "$HERE/perf-gemmini.py" --data "$DATA" --output "$OUTPUT" | sed '/^Wrote /d'
python3 -B "$HERE/perf-gemmini-appendix.py" --data "$DATA" --output "$OUTPUT" | sed '/^Wrote /d'
python3 -B "$HERE/compilation_time.py" --data "$DATA" --output "$OUTPUT" | sed '/^Wrote /d'

echo
echo "Completed drawing figures: 4 PDFs written."
echo "Figures saved to $REL_OUTPUT."
if [ "$DATA" = "$HERE/paper_data" ]; then
    echo
    echo "Note that this script does not rerun any benchmarks locally."
    echo "It uses data from the authors' final benchmarking runs to regenerate plots in the paper."
fi

END=$(date +%s)
ELAPSED=$((END - START))
echo
echo "########## (${ACT_FIGURES_STAGE}) Figures Complete -- 4 PDFs written" \
    "| $(fmt_elapsed $ELAPSED) ##########"

if [ -n "${ACT_RUN_TIMINGS:-}" ]; then
    printf "Figures\t%d\t%d\t4 PDFs written\n" "$START" "$END" >> "$ACT_RUN_TIMINGS"
fi
