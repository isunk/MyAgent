# Builds a single self-contained MyAgent.exe with in-process llama.cpp
# inference on Windows (native MSVC or MinGW toolchain). Run from a Developer
# PowerShell or a shell with cmake + a C/C++ compiler on PATH. The Go binary
# links a static libllama and needs no Python at runtime.
#
# Usage: .\scripts\build_windows.ps1 [-LlamaVersion v1.1.0] [-Jobs N]
param(
    [string]$LlamaVersion = "v1.1.0",
    [int]$Jobs = $env:NUMBER_OF_PROCESSORS
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
$LlamaDir = Join-Path $Root "third_party\llama.cpp"
$BuildDir = Join-Path $Root "build\llama"

Write-Host "[build] fetching llama.cpp $LlamaVersion"
if (-not (Test-Path (Join-Path $LlamaDir ".git"))) {
    New-Item -ItemType Directory -Force -Path (Join-Path $Root "third_party") | Out-Null
    git clone --depth 1 --branch $LlamaVersion https://github.com/ggml-org/llama.cpp.git $LlamaDir
}

Write-Host "[build] cmake configure"
cmake -S $LlamaDir -B $BuildDir `
    -DCMAKE_BUILD_TYPE=Release `
    -DBUILD_SHARED_LIBS=OFF `
    -DLLAMA_BUILD_TESTS=OFF `
    -DLLAMA_BUILD_EXAMPLES=OFF `
    -DLLAMA_BUILD_SERVER=OFF `
    -DLLAMA_BUILD_TOOLS=OFF `
    -DGGML_NATIVE=OFF

Write-Host "[build] cmake build (jobs=$Jobs)"
cmake --build $BuildDir --target llama --config Release -j $Jobs

Write-Host "[build] go build -tags llama"
Push-Location $Root
try {
    go build -tags llama -o bin\myagent.exe ./cmd/agent
} finally {
    Pop-Location
}
Write-Host "[build] done: $Root\bin\myagent.exe"
