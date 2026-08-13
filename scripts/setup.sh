#!/bin/bash

set -e

# Detect architecture
ARCH=$(uname -m)

ACT_QUICK_FOLDER="docker/artifact-act"
ACT_FULL_FOLDER="docker/artifact-baseline"

if [ "$ARCH" = "x86_64" ]; then
    ACT_QUICK_IMAGE="devanshdvj/act-oopsla26-artifact:amd64"
    ACT_FULL_IMAGE="devanshdvj/act-oopsla26-artifact:baseline-amd64"
elif [ "$ARCH" = "arm64" ] || [ "$ARCH" = "aarch64" ]; then
    ACT_QUICK_IMAGE="devanshdvj/act-oopsla26-artifact:arm64"
    ACT_FULL_IMAGE=""
else
    echo "Error: Unsupported architecture: $ARCH"
    exit 1
fi

cd "$(dirname "$0")/../"
REPO_DIR="$(pwd)"

prune() {
    echo
    echo "Cleaning up dangling Docker images..."
    docker image prune -f
}

FULL=""
BUILD=""
for arg in "$@"; do
    case "$arg" in
        --full) FULL="1" ;;
        --build) BUILD="1" ;;
        *) echo "Usage: $0 [--full] [--build]"; exit 1 ;;
    esac
done

if [[ -n "$FULL" && -z "$ACT_FULL_IMAGE" ]]; then
    echo "Error: the baseline image requires amd64 (chipyard)."
    exit 1
fi

if [[ -n "$FULL" ]]; then
    IMAGE="$ACT_FULL_IMAGE"
    FOLDER="$ACT_FULL_FOLDER"
else
    IMAGE="$ACT_QUICK_IMAGE"
    FOLDER="$ACT_QUICK_FOLDER"
fi

if [[ -n "$BUILD" ]]; then
    echo "Building $IMAGE locally."
    if [[ -n "$FULL" ]]; then
        echo "This builds Chipyard, the RISC-V toolchain and Verilator from source."
        echo "It can take a few hours depending on the machine, and needs 60 GB of free disk."
    fi
    echo

    $REPO_DIR/$FOLDER/build.sh

    prune
    exit 0
fi

if docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "$IMAGE is already present."
    exit 0
fi

echo
echo "Pulling $IMAGE from Docker Hub."
docker pull $IMAGE || {
    echo "Error: Failed to pull $IMAGE from Docker Hub."
    if [[ -n "$FULL" ]]; then
        echo "You can build the image locally using: ./scripts/setup.sh --full --build"
        echo "This builds Chipyard, the RISC-V toolchain and Verilator from source,"
        echo "which can take a few hours and needs 60 GB of free disk."
    else
        echo "You can build the image locally using: ./scripts/setup.sh --build"
    fi
    exit 1
}

prune
