#!/bin/bash

set -e

docker stop act-main >/dev/null 2>&1 || true

cd "$(dirname "$0")/../"
HOST_MOUNT="$(pwd)"

UID_N="$(id -u)"
GID_N="$(id -g)"

ARCH="$(uname -m)"
if [[ "$ARCH" == "x86_64" ]]; then
    ACT_QUICK_IMAGE="devanshdvj/act-oopsla26-artifact:amd64"
elif [[ "$ARCH" == "arm64" || "$ARCH" == "aarch64" ]]; then
    ACT_QUICK_IMAGE="devanshdvj/act-oopsla26-artifact:arm64"
else
    echo "Error: Unsupported architecture: $ARCH"
    exit 1
fi

$HOST_MOUNT/scripts/setup.sh

# The container writes as root; hand the tree back however this script exits.
restore_ownership() {
    docker run --rm -v "$HOST_MOUNT:/act" "$ACT_QUICK_IMAGE" \
        bash -c "chown -R $UID_N:$GID_N /act/*" >/dev/null 2>&1 ||
        echo "Warning: could not restore ownership of $HOST_MOUNT to $UID_N:$GID_N." >&2
}
trap restore_ownership EXIT

START_TS=$(date +%s)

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
echo "=== ACT Kick-Tires Started at $(date) ==="
printf "%-10s%s\n" "Image:" "$ACT_QUICK_IMAGE"
printf "%-10s%s\n" "Output:" "plots/paper_data"
printf "%-10s%s\n" "Stages:" "(1) ACT-QKV  (2) Figures"

if docker run --rm --name act-main \
    -v "$HOST_MOUNT:/act" \
    -w /act \
    -e ACT_FIGURES_STAGE=2 \
    $ACT_QUICK_IMAGE \
    bash -c "./accelerators/scripts/run-qkv.sh && \
    bash plots/reference_plots.sh"; then
    RC=0
else
    RC=$?
fi

END_TS=$(date +%s)

echo
echo "=== ACT Kick-Tires Completed at $(date) ==="
echo
echo "Figures and tables: plots/paper_data/"
printf "%-10s%s\n" "Total:" "$(fmt_elapsed $((END_TS - START_TS)))"

exit $RC
