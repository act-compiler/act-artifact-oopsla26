# -------------------------
# Stage 1: base -- apt deps for Chipyard, the RISC-V toolchain, and Verilator
# -------------------------
FROM amd64/ubuntu:jammy AS base

ENV DEBIAN_FRONTEND=noninteractive

# Base dependencies for Chipyard, the RISC-V toolchain, and Verilator
RUN apt-get update \
  && apt-get install -y wget curl git file cmake make autoconf build-essential g++ cpio device-tree-compiler xz-utils ninja-build zlib1g-dev libabsl-dev \
  && apt-get clean -y \
  && rm -rf /var/lib/apt/lists/*

# -------------------------
# Stage 2: ortools -- build OR-Tools from source (consistent with the ACT image)
#   All build-time clutter (source tree, vendored Abseil/protobuf builds) lives in this
#   stage and is discarded; only /opt/ortools is copied into the final image.
# -------------------------
FROM base AS ortools

ENV ORTOOLS_DIR=/opt/ortools
ENV ORTOOLS_VERSION=v9.12
RUN apt-get update && \
  apt-get install -y pkg-config && \
  rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch ${ORTOOLS_VERSION} https://github.com/google/or-tools.git /tmp/or-tools && \
  cmake -S /tmp/or-tools -B /tmp/or-tools/build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=$ORTOOLS_DIR \
    -DBUILD_DEPS=ON \
    -DBUILD_SAMPLES=OFF \
    -DBUILD_EXAMPLES=OFF \
    -DBUILD_PYTHON=OFF \
    -DBUILD_FLATZINC=OFF \
    -DBUILD_TESTING=OFF && \
  cmake --build /tmp/or-tools/build -j$(nproc) && \
  cmake --install /tmp/or-tools/build && \
  rm -rf /tmp/or-tools

# -------------------------
# Stage 3: final -- runtime image (Chipyard/Gemmini simulator + ACT toolchain)
# -------------------------
FROM base AS final

RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-py311_24.11.1-0-Linux-x86_64.sh -O miniconda.sh \
  && chmod +x miniconda.sh \
  && ./miniconda.sh -b -u -p /opt/miniconda \
  && rm miniconda.sh \
  && /opt/miniconda/bin/conda init bash

COPY helper/requirements.yml /tmp/requirements.yml

ENV CONDA_PLUGINS_AUTO_ACCEPT_TOS="yes"
RUN /opt/miniconda/bin/conda env create -f /tmp/requirements.yml \
  && /opt/miniconda/bin/conda clean -afy

# conda-lock hangs instead of erroring if it finds no solver on PATH
ENV PATH=/opt/miniconda/envs/chipyard/bin:/opt/miniconda/bin:$PATH

SHELL ["/bin/bash", "-c"]

# Setup Chipyard; the skipped steps are ctags, FireSim and FireMarshal
WORKDIR /gemmini
RUN git clone https://github.com/ucb-bar/chipyard.git
WORKDIR /gemmini/chipyard
RUN git checkout 1.9.1
RUN ./build-setup.sh riscv-tools -f -s 4 -s 5 -s 6 -s 7 -s 8 -s 9 -s 10
ENV RISCV=/gemmini/chipyard/.conda-env/riscv-tools

# Setup Gemmini; must follow build-setup.sh, which resets this submodule
WORKDIR /gemmini/chipyard/generators/gemmini
RUN git config remote.origin.fetch "+refs/heads/*:refs/remotes/origin/*" \
  && git fetch --no-recurse-submodules --tags \
  && git checkout v0.7.1 \
  && git submodule update --init --recursive

# 16x16 mesh configuration
COPY helper/CustomConfigs.scala src/main/scala/gemmini/CustomConfigs.scala
COPY helper/gemmini_params.h software/gemmini-rocc-tests/include/gemmini_params.h
RUN source /gemmini/chipyard/.conda-env/etc/profile.d/conda.sh \
  && conda activate /gemmini/chipyard/.conda-env \
  && make -C software/libgemmini install \
  && ./scripts/setup-paths.sh

# Build Verilator (cycle-accurate) and Spike (functional only)
RUN source /gemmini/chipyard/.conda-env/etc/profile.d/conda.sh \
  && conda activate /gemmini/chipyard/.conda-env \
  && ulimit -Sn $(ulimit -Hn) \
  && ./scripts/build-verilator.sh -j $(nproc)
RUN source /gemmini/chipyard/.conda-env/etc/profile.d/conda.sh \
  && conda activate /gemmini/chipyard/.conda-env \
  && ./scripts/build-spike.sh

# Create conda env using requirements.yml
COPY requirements.yml /requirements.yml
RUN /opt/miniconda/bin/conda env create -f /requirements.yml \
  && /opt/miniconda/bin/conda clean -afy

# Install Rust (rustup)
ENV RUSTUP_HOME=/opt/rustup
ENV CARGO_HOME=/opt/cargo
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path && \
  /opt/cargo/bin/rustup default stable && \
  chmod -R a+rx /opt/cargo /opt/rustup

# Pull OR-Tools from the ortools builder stage
ENV ORTOOLS_DIR=/opt/ortools
COPY --from=ortools /opt/ortools /opt/ortools

# nlohmann/json
ENV NLOHMANN_JSON_DIR=/opt/nlohmann_json
RUN wget -q https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz -O /tmp/json.tar.xz && \
    mkdir -p $NLOHMANN_JSON_DIR && \
    tar -xf /tmp/json.tar.xz -C $NLOHMANN_JSON_DIR --strip-components=1 && \
    rm -rf /tmp/json.tar.xz

# Non-interactive `bash -c` runs skip .bashrc, so PATH/LD_LIBRARY_PATH are set here directly.
# The env's libpython registers via ldconfig, after system dirs, so bash keeps its own libtinfo.
RUN echo "/opt/miniconda/envs/act/lib" > /etc/ld.so.conf.d/act-conda.conf && ldconfig
ENV PATH="/opt/miniconda/envs/act/bin:/opt/miniconda/envs/chipyard/bin:/opt/miniconda/bin:/opt/cargo/bin:$PATH"
ENV LD_LIBRARY_PATH="$ORTOOLS_DIR/lib"

WORKDIR /act

CMD ["bash"]
