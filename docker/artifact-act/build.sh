#!/bin/bash

set -e

cd "$(dirname "$0")"

ARCH="$(uname -m)"

if [[ "$ARCH" == "x86_64" ]]; then
    DOCKERFILE="Dockerfile.amd64"
    IMAGE_NAME="devanshdvj/act-oopsla26-artifact:amd64"
elif [[ "$ARCH" == "arm64" || "$ARCH" == "aarch64" ]]; then
    DOCKERFILE="Dockerfile.arm64"
    IMAGE_NAME="devanshdvj/act-oopsla26-artifact:arm64"
else
    echo "Error: Unsupported architecture: $ARCH"
    exit 1
fi

echo "Building ACT artifact image $IMAGE_NAME"
docker build -f "$DOCKERFILE" -t "$IMAGE_NAME" .
