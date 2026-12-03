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
# OpenMP off so the binary carries no libgomp/OMP dependency; ggml uses its own
# thread pool instead.
cmake -S $LlamaDir -B $BuildDir `
    -DCMAKE_BUILD_TYPE=Release `
    -DBUILD_SHARED_LIBS=OFF `
    -DLLAMA_BUILD_TESTS=OFF `
    -DLLAMA_BUILD_EXAMPLES=OFF `
    -DLLAMA_BUILD_SERVER=OFF `
    -DLLAMA_BUILD_TOOLS=OFF `
    -DGGML_NATIVE=OFF `
    -DGGML_OPENMP=OFF

Write-Host "[build] cmake build (jobs=$Jobs)"
cmake --build $BuildDir --target llama --config Release -j $Jobs

# llama.cpp scatters archives across config subdirectories, so pin the result at
# the path the CGO LDFLAGS expect.
$Archive = Get-ChildItem -Path $BuildDir -Recurse -Include "libllama.a", "llama.lib" -ErrorAction SilentlyContinue |
    Select-Object -First 1
if (-not $Archive) {
    throw "[build] ERROR: libllama archive not found under $BuildDir"
}
Copy-Item $Archive.FullName (Join-Path $BuildDir "libllama.a") -Force
Write-Host "[build] static lib: $($Archive.FullName) -> $BuildDir\libllama.a"

Push-Location $Root
try {
    New-Item -ItemType Directory -Force -Path bin | Out-Null

    # Prefer a fully static link so the exe needs no mingw DLLs; fall back to a
    # dynamic link when the static runtime is unavailable.
    Write-Host "[build] go build -tags llama (static)"
    go build -tags llama -ldflags "-extldflags=-static" -o bin\myagent.exe ./cmd/agent
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[build] static link unavailable, retrying dynamic"
        go build -tags llama -o bin\myagent.exe ./cmd/agent
        if ($LASTEXITCODE -ne 0) { throw "[build] go build failed" }
    }
} finally {
    Pop-Location
}
Write-Host "[build] done: $Root\bin\myagent.exe"
