#!/bin/bash
set -e

cd "$(dirname "$0")/../"

# Every generated path; also run as root inside the image below.
clean_tree() {
    local rc=0

    # Generated backends.
    rm -rf accelerators/targets/ accelerators/backends/ || rc=1

    # Emitted assembly and logs.
    rm -rf compiled_asm/ || rc=1

    # Figures, not the CSVs beside them.
    find ./plots/paper_data -maxdepth 1 -name "*.pdf" -delete || rc=1

    # Per-run output folders.
    rm -rf plots/full_run_*/ || rc=1

    # Staged kernels and raw cycle counts.
    rm -f evaluation/gemmini/tests/*.c || rc=1
    rm -rf evaluation/gemmini/results/ || rc=1

    # Dataset and tool scratch a killed regeneration left behind.
    rm -rf kernels/setup/tpugraphs/data/ || rc=1
    rm -rf kernels/setup/nnsmith/nnsmith_output/ kernels/setup/nnsmith/outputs/ || rc=1

    # Run logs.
    rm -f full_run_*.log || rc=1

    # Python caches.
    find . -type d -name "__pycache__" -prune -exec rm -rf {} + || rc=1
    find . -type d -name "*.egg-info" -prune -exec rm -rf {} + || rc=1

    return $rc
}

# First image tag present locally, empty if none.
local_image() {
    local tag
    for tag in amd64 arm64 baseline-amd64; do
        if docker image inspect "devanshdvj/act-oopsla26-artifact:$tag" >/dev/null 2>&1; then
            echo "devanshdvj/act-oopsla26-artifact:$tag"
            return
        fi
    done
}

echo "Cleaning generated files..."

# A run killed before its chown leaves root-owned files behind.
if ! ERRORS="$(clean_tree 2>&1 >/dev/null)"; then
    IMAGE="$(local_image)"
    if [ -z "$IMAGE" ]; then
        printf '%s\n' "$ERRORS" >&2
        echo "Error: the files above are owned by root and no image is available to remove them." >&2
        echo "Pull an image with ./scripts/setup.sh, or remove them with sudo." >&2
        exit 1
    fi
    echo "Removing files a killed run left owned by root..."
    docker run --rm -v "$(pwd):/act" -w /act "$IMAGE" \
        bash -c "$(declare -f clean_tree); clean_tree"
fi

echo "Done."
