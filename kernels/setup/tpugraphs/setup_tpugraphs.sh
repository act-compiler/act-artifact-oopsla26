#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="$SCRIPT_DIR/data"
COVERAGE_DIR="$SCRIPT_DIR/../../nki/tpugraphs"
STRESS_DIR="$SCRIPT_DIR/../../nki/stress"

TPUGRAPHS_BASE_URL="http://download.tensorflow.org/data/tpu_graphs/v0"

# The dataset is scratch; the kernels are the product. Drop it however we exit.
trap 'rm -rf "$DATA_DIR"' EXIT

echo "=== TPUGraphs Setup ==="
echo "Data dir: $DATA_DIR"
echo

# Step 1: Clean and re-download train and valid tile splits
rm -rf "$DATA_DIR"
mkdir -p "$DATA_DIR"

for split in train valid; do
    TAR_NAME="npz_tile_xla_${split}.tar"
    TAR_URL="${TPUGRAPHS_BASE_URL}/${TAR_NAME}"

    # Progress bar only on a terminal; it would spam the full-run log.
    echo "Downloading $TAR_NAME..."
    if [ -t 1 ]; then
        wget -q --show-progress "$TAR_URL" -O "$DATA_DIR/$TAR_NAME"
    else
        wget -q "$TAR_URL" -O "$DATA_DIR/$TAR_NAME"
    fi

    echo "Extracting $TAR_NAME..."
    tar xf "$DATA_DIR/$TAR_NAME" -C "$DATA_DIR"
    rm "$DATA_DIR/$TAR_NAME"

    echo "$split: $(ls "$DATA_DIR/npz/tile/xla/$split/"*.npz 2>/dev/null | wc -l) files"
done

echo

# Step 2: Generate coverage HLO files (1055 kernels)
echo "=== Generating coverage kernels ==="
python3 "$SCRIPT_DIR/unpack_tpugraphs.py" --coverage --output_dir "$COVERAGE_DIR"

echo

# Step 3: Generate stress HLO files (3 large kernels)
echo "=== Generating stress kernels ==="
python3 "$SCRIPT_DIR/unpack_tpugraphs.py" --stress --output_dir "$STRESS_DIR"

COVERAGE_N=$(ls "$COVERAGE_DIR"/*.gen.hlo 2>/dev/null | wc -l)
STRESS_N=$(ls "$STRESS_DIR"/*.gen.hlo 2>/dev/null | wc -l)

# Generation swallows per-kernel errors, so an empty corpus exits 0 otherwise.
if [ "$COVERAGE_N" -eq 0 ]; then
    echo "Error: no coverage kernels were generated." >&2
    exit 1
fi

if [ "$STRESS_N" -eq 0 ]; then
    echo "Error: no stress kernels were generated." >&2
    exit 1
fi

echo
echo "=== TPUGraphs Setup Complete ==="
echo "Coverage: $COVERAGE_N files in $COVERAGE_DIR"
echo "Stress: $STRESS_N files in $STRESS_DIR"
