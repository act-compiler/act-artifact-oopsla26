#!/bin/bash

set -e

IMAGE_NAME="devanshdvj/act-oopsla26-artifact:baseline-amd64"

cd $(dirname "$0")

if [[ "$(uname -m)" != "x86_64" ]]; then
    echo "Error: the baseline image requires amd64 (chipyard)."
    exit 1
fi

echo "Building Gemmini simulator image $IMAGE_NAME (includes Chipyard and Verilator build - around an hour)"
docker build -t "$IMAGE_NAME" .
