#!/usr/bin/env bash
# Builds a single self-contained MyAgent binary with in-process llama.cpp
# inference. Produces bin/myagent (Linux/macOS). For Windows run
# scripts/build_windows.ps1. The llama.cpp C++ build runs here, so this needs
# cmake + a C/C++ toolchain; the Go binary links a static libllama and needs no
# Python at runtime.
#
# Usage: build_native.sh [--llama-version V] [--jobs N] [--embed-model]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_VERSION="${LLAMA_VERSION:-v1.1.0}"
LLAMA_DIR="${ROOT}/third_party/llama.cpp"
BUILD_DIR="${ROOT}/build/llama"
JOBS="${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)}"
EMBED_MODEL=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --embed-model) EMBED_MODEL=1; shift ;;
        --llama-version) LLAMA_VERSION="$2"; shift 2 ;;
        --jobs) JOBS="$2"; shift 2 ;;
        *) echo "[build] unknown option: $1" >&2; exit 1 ;;
    esac
done

# 1. Fetch llama.cpp at the pinned tag if not already present.
if [ ! -d "${LLAMA_DIR}/.git" ]; then
    echo "[build] fetching llama.cpp ${LLAMA_VERSION}"
    mkdir -p "${ROOT}/third_party"
    git clone --depth 1 --branch "${LLAMA_VERSION}" \
        https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
fi

# 2. Build the static llama library. OpenMP is off so the binary carries no
# libgomp/OMP dependency; ggml falls back to its own thread pool.
echo "[build] cmake configure"
cmake -S "${LLAMA_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_TOOLS=OFF \
    -DGGML_NATIVE=OFF \
    -DGGML_OPENMP=OFF

echo "[build] cmake build (jobs=${JOBS})"
cmake --build "${BUILD_DIR}" --target llama -j "${JOBS}"

# 3. llama.cpp scatters its archives across config subdirectories, so pin the
# result at the path the CGO LDFLAGS expect.
for lib in libllama.a libggml-cpu.a libggml-base.a libggml.a; do
    ARCHIVE="$(find "${BUILD_DIR}" -path '*/src/*' -name "${lib}" -print -quit)"
    if [ -z "${ARCHIVE}" ] || [ ! -f "${ARCHIVE}" ]; then
        echo "[build] ERROR: ${lib} not found under ${BUILD_DIR}" >&2
        exit 1
    fi
    cp -f "${ARCHIVE}" "${BUILD_DIR}/${lib}"
    echo "[build] static lib: ${ARCHIVE} -> ${BUILD_DIR}/${lib}"
done

# 4. Build the Go agent with the llama engine. The GGUF is staged under
# internal/engine/models/ and compiled into the binary (tag llama_embed) when
# `--embed-model` is passed OR a .gguf model is present under data/models; the
# built-in model is then the default. Otherwise the binary loads the model from
# its configured path.
GO_TAGS=""
if [ "$EMBED_MODEL" = "1" ] || ls "${ROOT}"/data/models/*.gguf >/dev/null 2>&1; then
    echo "[build] embedding GGUF model"
    mkdir -p "${ROOT}/internal/engine/models"
    if ! cp -f "${ROOT}"/data/models/*.gguf "${ROOT}/internal/engine/models/" 2>/dev/null; then
        echo "[build] ERROR: no .gguf model under data/models to embed" >&2
        exit 1
    fi
    GO_TAGS="llama_embed"
fi

if [ -n "${GO_TAGS}" ]; then
    echo "[build] go build -tags ${GO_TAGS}"
else
    echo "[build] go build"
fi
cd "${ROOT}"
CGO_CFLAGS="-I${LLAMA_DIR}/include -I${LLAMA_DIR}/ggml/include" \
go build -tags "${GO_TAGS}" -o bin/myagent ./cmd/agent

echo "[build] done: ${ROOT}/bin/myagent"
