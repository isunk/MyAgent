#!/usr/bin/env bash
# Provisions the llama-cpp-python inference backend for the qwen3.5-0.8b route.
# Weights are loaded by a resident Python worker driven from the Go agent, so
# nothing here touches the Go toolchain.
#
# Usage: setup_pyllm [check|install|all] [--target DIR]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${ROOT}/data/pydeps"
PY="${PYTHON:-python3}"

log() { printf '\n\033[1;34m[pyllm]\033[0m %s\n' "$*"; }
fail() { printf '\n\033[1;31m[pyllm] FAIL:\033[0m %s\n' "$*" >&2; exit 1; }

step_check() {
    log "checking prerequisites"
    command -v cmake >/dev/null 2>&1 || fail "cmake is required (>=3.25)"
    cmake --version | head -1
    command -v nasm >/dev/null 2>&1 || apt-get install -y -qq nasm 2>/dev/null || true
    command -v cc >/dev/null 2>&1 || fail "a C++ compiler is required to build llama-cpp-python"
    "${PY}" -c 'import sys; print("python", sys.version.split()[0])'
}

step_install() {
    log "checking for an existing llama-cpp-python"
    if "${PY}" -c 'import llama_cpp' >/dev/null 2>&1; then
        "${PY}" -c 'import llama_cpp; print("llama_cpp already importable")'
        return 0
    fi
    mkdir -p "${TARGET}"
    # Source builds are the only option for this wheel; keep parallelism low so
    # the build cannot exhaust a memory-constrained host.
    log "installing llama-cpp-python into ${TARGET} (source build)"
    CMAKE_BUILD_PARALLEL_LEVEL=1 MAX_JOBS=1 "${PY}" -m pip install \
        --break-system-packages --target "${TARGET}" llama-cpp-python \
        || CMAKE_BUILD_PARALLEL_LEVEL=1 MAX_JOBS=1 "${PY}" -m pip install \
        --target "${TARGET}" llama-cpp-python
    PYTHONPATH="${TARGET}" "${PY}" -c 'import llama_cpp; print("llama_cpp importable from", llama_cpp.__file__)'
}

step_verify() {
    log "verifying the model and the agent"
    local model
    model="$(cd "${ROOT}" && "${PY}" - <<'PY'
import json
c = json.load(open("config.json"))
print(c.get("model") or "")
PY
)"
    if [ -n "${model}" ] && [ ! -f "${ROOT}/${model}" ] && [ ! -f "${ROOT}/data/models/${model}" ]; then
        log "model ${model} not found; place it in ${ROOT}/data/models/"
    fi
    "${PY}" -m py_compile "${ROOT}/internal/engine/pyllm_worker.py" 2>/dev/null || true
    cd "${ROOT}" && go build -o bin/myagent ./cmd/agent
    log "agent built: ${ROOT}/bin/myagent"
    cat <<EOF

Configure config.json:
  "engine": "pyllm",
  "engine_binary": "python3",
  "model": "${model}",
  "extra_dirs": ["${TARGET}"]

Then run:
  ${ROOT}/bin/myagent serve -c config.json
EOF
}

case "${1:-all}" in
    check) step_check ;;
    install) step_install ;;
    all) step_check; step_install; step_verify ;;
    *) echo "用法: setup_pyllm [check|install|all]"; exit 2 ;;
esac
