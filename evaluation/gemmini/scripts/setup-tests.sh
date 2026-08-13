#!/bin/bash
# Copy the baselines into $GEMMINI_TESTS_DIR alongside the kernels generated from
# templates/, and cross-compile them all to RISC-V baremetal binaries.
# gemmini-rocc-tests builds whatever is symlinked at software/gemmini-rocc-tests/local.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

cp "$HARNESS/changes/Makefile.in" "$GEMMINI/software/gemmini-rocc-tests/Makefile.in"
cp "$HARNESS/changes/run-spike.sh" "$GEMMINI/scripts/run-spike.sh"
cp "$HARNESS/changes/run-verilator.sh" "$GEMMINI/scripts/run-verilator.sh"

mkdir -p "$GEMMINI_TESTS_DIR"
cp "$HARNESS/baselines"/*.c "$GEMMINI_TESTS_DIR"

rm -rf "$GEMMINI/software/gemmini-rocc-tests/local"
ln -sfn "$GEMMINI_TESTS_DIR" "$GEMMINI/software/gemmini-rocc-tests/local"

cd "$GEMMINI/software/gemmini-rocc-tests"
rm -rf ./build/
./build.sh

echo "Built binaries in $GEMMINI/software/gemmini-rocc-tests/build/local:"
ls "$GEMMINI/software/gemmini-rocc-tests/build/local"
