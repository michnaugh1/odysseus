# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# CUDA toolkit source stage. We never run this image; it exists only so the
# `gpu` stage below can copy a real CUDA toolkit (nvcc + headers + libs) out
# of it. Tag matches the host driver (nvidia-smi reported CUDA 13.3) and is
# new enough for Debian 13's gcc 14 (nvcc accepts gcc 14 from CUDA >= 12.8).
# ---------------------------------------------------------------------------
FROM nvidia/cuda:13.3.0-devel-ubuntu24.04 AS cuda

# ---------------------------------------------------------------------------
# base: the CPU image. Identical to the original single-stage build. This is
# the default target (see docker-compose.yml `target: base`), so CPU-only
# users and upstream parity are unaffected by the GPU stage below.
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS base

# System deps. tmux is required by Cookbook for background downloads/serves.
# openssh-client is required for Cookbook remote server tests, setup, probes,
# downloads, and serves from Docker installs.
# git/cmake are required when Cookbook builds llama.cpp on first llama.cpp
# launch inside Docker.
# nodejs/npm provide npx for the optional built-in Browser MCP server.
# gosu lets the entrypoint drop privileges cleanly so signals still reach
# uvicorn directly (no extra shell layer like `su`/`sudo` would add).
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    curl \
    git \
    nodejs \
    npm \
    tmux \
    openssh-client \
    gosu \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app code
COPY . .

# Create data directory (mount a volume here for persistence)
RUN mkdir -p data logs services/cache/search

# Entrypoint that drops to PUID/PGID (default 1000:1000) and repairs
# ownership on the bind-mounted /app/data and /app/logs. Without this,
# the container runs as root and writes root-owned files into host
# bind mounts — any later non-root run (or a host user trying to
# update them) silently fails on EPERM, breaking skill extraction,
# prefs persistence, mail attachments, etc.
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

EXPOSE 7000

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7000"]

# ---------------------------------------------------------------------------
# gpu: base + a real CUDA toolkit so Cookbook's first-launch `llama.cpp` build
# detects nvcc and compiles with -DGGML_CUDA=ON instead of falling back to a
# CPU-only build. Selected via the docker/gpu.nvidia.yml overlay
# (`target: gpu`). The host GPU itself is passed through at runtime by that
# same overlay's device reservations; this stage only supplies the build/run
# toolchain (nvcc, CUDA headers, cudart/cublas) that the slim image lacks.
# ---------------------------------------------------------------------------
FROM base AS gpu

# Copy the toolkit by its versioned path, then recreate the conventional
# /usr/local/cuda symlink. Copying the versioned dir avoids ambiguity around
# whether COPY dereferences the /usr/local/cuda -> cuda-13.x symlink.
COPY --from=cuda /usr/local/cuda-13.3 /usr/local/cuda-13.3
RUN ln -sfn /usr/local/cuda-13.3 /usr/local/cuda

# Put nvcc on PATH and CUDA runtime libs on the loader path for every process
# in the container — including Cookbook's tmux-launched build and serve shells.
# A profile.d entry covers login shells (`sh -lc`) that re-derive PATH.
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=/usr/local/cuda/bin:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64
RUN printf '%s\n' \
    'export CUDA_HOME=/usr/local/cuda' \
    'export PATH=/usr/local/cuda/bin:$PATH' \
    'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' \
    > /etc/profile.d/cuda.sh
