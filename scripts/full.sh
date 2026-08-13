#!/bin/bash

set -e

RERUN_EXO_SWEEP=""
RERUN_NEURONXCC=""
REGEN_KERNELS=""
JOBS_FLAG=""
JOBS_N=""

while [ $# -gt 0 ]; do
    case "$1" in
        --rerun-exo-sweep) RERUN_EXO_SWEEP="--rerun-exo-sweep"; shift ;;
        --rerun-neuronxcc) RERUN_NEURONXCC="--rerun-neuronxcc"; shift ;;
        --regen-kernels) REGEN_KERNELS=1; shift ;;
        -j) JOBS_FLAG="-j $2"; JOBS_N="$2"; shift 2 ;;
        *) echo "Usage: $0 [-j N] [--regen-kernels] [--rerun-exo-sweep] [--rerun-neuronxcc]"; exit 1 ;;
    esac
done

START_TS=$(date +%s)

docker stop act-main >/dev/null 2>&1 || true

cd "$(dirname "$0")/../"
HOST_MOUNT="$(pwd)"

UID_N="$(id -u)"
GID_N="$(id -g)"

ACT_FULL_IMAGE="devanshdvj/act-oopsla26-artifact:baseline-amd64"

RUN_NAME="full_run_$(date +%Y%m%d_%H%M%S)"
LOG_NAME="$RUN_NAME.log"
LOG_FILE="$HOST_MOUNT/$LOG_NAME"
exec > >(tee -a "$LOG_FILE") 2>&1

if ! docker image inspect "$ACT_FULL_IMAGE" >/dev/null 2>&1; then
    echo
    echo "Error: $ACT_FULL_IMAGE is not available."
    echo "Build it first using: ./scripts/setup.sh --full"
    echo "That builds Chipyard, the RISC-V toolchain and Verilator from source,"
    echo "which can take a few hours and needs 60 GB of free disk."
    exit 1
fi

# The container writes as root; hand the tree back however this script exits.
restore_ownership() {
    docker run --rm -v "$HOST_MOUNT:/act" "$ACT_FULL_IMAGE" \
        bash -c "chown -R $UID_N:$GID_N /act/*" >/dev/null 2>&1 ||
        echo "Warning: could not restore ownership of $HOST_MOUNT to $UID_N:$GID_N." >&2
}
trap restore_ownership EXIT

RUN_DIR="plots/$RUN_NAME"
mkdir -p "$HOST_MOUNT/$RUN_DIR/logs"
cp "$HOST_MOUNT"/plots/paper_data/*.csv "$HOST_MOUNT/$RUN_DIR/"

# Same formula as evaluation/gemmini/scripts/eval-gemmini.sh:10.
[ -z "$JOBS_N" ] && JOBS_N=$(( $(nproc) > 2 ? $(nproc) - 2 : 1 ))

EXO_STATUS="reusing paper data (--rerun-exo-sweep)"
if [ -n "$RERUN_EXO_SWEEP" ]; then
    EXO_STATUS="measuring 112 GEMMs -- over a day (--rerun-exo-sweep)"
fi
NEURONXCC_STATUS="reusing paper data (--rerun-neuronxcc)"
if [ -n "$RERUN_NEURONXCC" ]; then
    NEURONXCC_STATUS="measuring (--rerun-neuronxcc)"
fi
KERNELS_STATUS="using the shipped corpora (--regen-kernels)"
STAGES="(1) ACT-QKV  (2) ACT-Gemmini  (3) ACT-NKI  (4) Results  (5) Figures"
if [ -n "$REGEN_KERNELS" ]; then
    KERNELS_STATUS="regenerating from TPUGraphs and NNSmith (--regen-kernels)"
    STAGES="(0) Kernels  $STAGES"
fi

echo
echo "=== ACT Full Evaluation Started at $(date) ==="
printf "%-10s%s\n" "Image:" "$ACT_FULL_IMAGE"
printf "%-10s%s\n" "Output:" "$RUN_DIR"
printf "%-10s%s\n" "Log:" "$LOG_NAME"
printf "%-10s%s\n" "Jobs:" "$JOBS_N parallel simulator jobs"
printf "%-10s%-24s%s\n" "Optional:" "Input kernels:" "$KERNELS_STATUS"
printf "%-10s%-24s%s\n" "" "Exo loop-fission sweep:" "$EXO_STATUS"
printf "%-10s%-24s%s\n" "" "neuronx-cc baseline:" "$NEURONXCC_STATUS"
printf "%-10s%s\n" "Stages:" "$STAGES"

# Container-side paths for the timing/log records the stage scripts write.
TIMINGS_C="/act/$RUN_DIR/timings.tsv"
LOGS_C="/act/$RUN_DIR/logs"

# Stage (0) regenerates the input corpora in place before anything compiles.
REGEN_CMD=""
if [ -n "$REGEN_KERNELS" ]; then
    REGEN_CMD="./kernels/setup/regen-kernels.sh && "
fi

if docker run --rm --name act-main \
    -v "$HOST_MOUNT:/act" \
    -w /act \
    -e ACT_RUN_TIMINGS="$TIMINGS_C" \
    -e ACT_RUN_LOGS="$LOGS_C" \
    -e PYTHONUNBUFFERED=1 \
    $ACT_FULL_IMAGE \
    bash -c "$REGEN_CMD./accelerators/scripts/run-qkv.sh && \
    ./accelerators/scripts/run-gemmini.sh && \
    ./evaluation/gemmini/scripts/eval-gemmini.sh $JOBS_FLAG $RERUN_EXO_SWEEP && \
    ./accelerators/scripts/run-gemmini-fuzz.sh && \
    ./accelerators/scripts/run-nki.sh $RERUN_NEURONXCC && \
    python evaluation/collect_results.py --run-dir $RUN_DIR $RERUN_NEURONXCC && \
    bash plots/reference_plots.sh /act/$RUN_DIR /act/$RUN_DIR"; then
    RC=0
else
    RC=$?
fi

END_TS=$(date +%s)
TOTAL_SECS=$((END_TS - START_TS))

fmt_elapsed() {
    local s=$1
    if [ "$s" -lt 60 ]; then
        printf "%ds" "$s"
    elif [ "$s" -lt 3600 ]; then
        printf "%dm %02ds" $((s / 60)) $((s % 60))
    else
        printf "%dh %02dm" $((s / 3600)) $(((s % 3600) / 60))
    fi
}

# Reads a timings.tsv of <label>\t<start_epoch>\t<end_epoch>\t<summary>
# records (integer Unix seconds) and prints the closing stage table.
# A stage can span several records (Gemmini: run-gemmini.sh, eval-gemmini.sh,
# run-gemmini-fuzz.sh, each appending its own); span = max(end) - min(start)
# across that label's records, so double-counting is impossible by
# construction. Never crashes: non-integer or short/garbled lines are
# skipped, a missing file just yields an empty table.
print_stage_summary() {
    local tsv_path="$1" total_secs="$2"

    local -a KNOWN_LABELS=(Kernels QKV Gemmini NKI Results Figures)
    local -A DISPLAY_NAME=([Kernels]="Kernels" [QKV]="ACT-QKV" [Gemmini]="ACT-Gemmini" \
        [NKI]="ACT-NKI" [Results]="Results" [Figures]="Figures")
    # Stage numbers are fixed, not positional: Kernels is the optional (0).
    local -A STAGE_NUM=([Kernels]=0 [QKV]=1 [Gemmini]=2 [NKI]=3 [Results]=4 [Figures]=5)

    local -A MIN_START MAX_END SUMMARY SEEN
    local -a LABEL_ORDER
    local label start end summary

    if [ -f "$tsv_path" ]; then
        while IFS=$'\t' read -r label start end summary || [ -n "$label" ]; do
            [ -z "$label" ] && continue
            # Guard: only plain-digit epochs reach any arithmetic below.
            case "$start" in ''|*[!0-9]*) continue ;; esac
            case "$end" in ''|*[!0-9]*) continue ;; esac
            if [ -z "${SEEN[$label]:-}" ]; then
                SEEN[$label]=1
                LABEL_ORDER+=("$label")
                MIN_START[$label]=$start
                MAX_END[$label]=$end
                SUMMARY[$label]=""
            else
                [ "$start" -lt "${MIN_START[$label]}" ] && MIN_START[$label]=$start
                [ "$end" -gt "${MAX_END[$label]}" ] && MAX_END[$label]=$end
            fi
            if [ -n "$summary" ]; then
                if [ -z "${SUMMARY[$label]}" ]; then
                    SUMMARY[$label]="$summary"
                else
                    SUMMARY[$label]="${SUMMARY[$label]}, $summary"
                fi
            fi
        done < "$tsv_path"
    fi

    # Known stages first, in stage-number order; any label none of the five
    # claimed prints after, in first-seen order, so nothing is dropped.
    local -a ROW_NUM ROW_LABEL ROW_SUMMARY ROW_SECS
    local i lbl num elapsed
    for i in "${!KNOWN_LABELS[@]}"; do
        lbl="${KNOWN_LABELS[$i]}"
        [ -z "${SEEN[$lbl]:-}" ] && continue
        num="${STAGE_NUM[$lbl]}"
        elapsed=$((MAX_END[$lbl] - MIN_START[$lbl]))
        [ "$elapsed" -lt 0 ] && elapsed=0
        ROW_NUM+=("($num) ")
        ROW_LABEL+=("${DISPLAY_NAME[$lbl]}")
        ROW_SUMMARY+=("${SUMMARY[$lbl]}")
        ROW_SECS+=("$elapsed")
    done
    for lbl in "${LABEL_ORDER[@]}"; do
        case " ${KNOWN_LABELS[*]} " in *" $lbl "*) continue ;; esac
        elapsed=$((MAX_END[$lbl] - MIN_START[$lbl]))
        [ "$elapsed" -lt 0 ] && elapsed=0
        ROW_NUM+=("")
        ROW_LABEL+=("$lbl")
        ROW_SUMMARY+=("${SUMMARY[$lbl]}")
        ROW_SECS+=("$elapsed")
    done

    # Column widths, capped so no row exceeds 100 columns.
    local label_w=7 full_label
    for i in "${!ROW_LABEL[@]}"; do
        full_label="${ROW_NUM[$i]}${ROW_LABEL[$i]}"
        [ ${#full_label} -gt "$label_w" ] && label_w=${#full_label}
    done
    local max_row=100 fixed_w=$((2 + label_w + 2 + 8))
    local summary_w=$((max_row - fixed_w))
    [ "$summary_w" -lt 10 ] && summary_w=10

    local s
    for i in "${!ROW_LABEL[@]}"; do
        full_label="${ROW_NUM[$i]}${ROW_LABEL[$i]}"
        s="${ROW_SUMMARY[$i]}"
        if [ ${#s} -gt "$summary_w" ]; then
            s="${s:0:$((summary_w - 3))}..."
        fi
        printf "  %-*s  %-*s%8s\n" "$label_w" "$full_label" "$summary_w" "$s" \
            "$(fmt_elapsed "${ROW_SECS[$i]}")"
    done
    printf "  %*s%8s\n" $((label_w + 2 + summary_w)) "total" "$(fmt_elapsed "$total_secs")"
}

echo
echo "=== ACT Full Evaluation Completed at $(date) ==="
echo
echo "Stage summary"

TIMINGS_TSV="$HOST_MOUNT/$RUN_DIR/timings.tsv"
print_stage_summary "$TIMINGS_TSV" "$TOTAL_SECS"

echo
echo "Figures and tables: $RUN_DIR/"
echo "Stage logs:         $RUN_DIR/logs/"
echo "Log:                $LOG_NAME"

exit $RC
