#!/bin/bash
# Run one cross-compiled kernel and print its output, including the
# "Cycles taken:" line the kernels emit via read_cycles().
# Usage: run-kernel.sh [--spike] <kernel>
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

SIM=verilator
KERNEL=""
while [ $# -gt 0 ]; do
    case $1 in
        --spike) SIM=spike ;;
        --verilator) SIM=verilator ;;
        *) KERNEL=$1 ;;
    esac
    shift
done

if [ -z "$KERNEL" ]; then
    echo "Usage: $0 [--spike] <kernel>"
    exit 1
fi

cd "$GEMMINI"
./scripts/run-$SIM.sh "$KERNEL"
