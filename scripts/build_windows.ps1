# Builds a single self-contained MyAgent.exe with in-process llama.cpp
# inference on Windows. Requires MinGW (gcc/g++) plus either ninja or
# mingw32-make on PATH. The Go binary links a static libllama and needs no
# Python at runtime.
#
# The llama.cpp library MUST be built with MinGW here: go build links through
# gcc on Windows, so a libllama compiled by MSVC (cl.exe) exposes MSVC C++
# runtime symbols that the MinGW linker cannot resolve.
#
# Usage: .\scripts\build_windows.ps1 [-LlamaVersion v1.1.0] [-Jobs N] [-EmbedModel]
param(
    [string]$LlamaVersion = "v1.1.0",
    [int]$Jobs = $env:NUMBER_OF_PROCESSORS,
    [switch]$EmbedModel
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
$LlamaDir = Join-Path $Root "third_party\llama.cpp"
$BuildDir = Join-Path $Root "build\llama-win-mingw"
$LinkDir = Join-Path $Root "build\llama"

if (-not (Get-Command g++ -ErrorAction SilentlyContinue)) {
    throw "[build] g++ not found on PATH; install MinGW-w64 first"
}

# Prefer ninja, fall back to the MinGW make program.
if (Get-Command ninja -ErrorAction SilentlyContinue) {
    $Generator = "Ninja"
} elseif (Get-Command mingw32-make -ErrorAction SilentlyContinue) {
    $Generator = "MinGW Makefiles"
} else {
    throw "[build] neither ninja nor mingw32-make found on PATH"
}

Write-Host "[build] fetching llama.cpp $LlamaVersion"
if (-not (Test-Path (Join-Path $LlamaDir ".git"))) {
    New-Item -ItemType Directory -Force -Path (Join-Path $Root "third_party") | Out-Null
    git clone --depth 1 --branch $LlamaVersion https://github.com/ggml-org/llama.cpp.git $LlamaDir
}

Write-Host "[build] cmake configure (generator=$Generator, MinGW gcc)"
# OpenMP off so the binary carries no libgomp/OMP dependency; ggml uses its own
# thread pool instead. C/CXX compilers are pinned to MinGW gcc on purpose.
cmake -G $Generator -S $LlamaDir -B $BuildDir `
    -DCMAKE_BUILD_TYPE=Release `
    -DCMAKE_C_COMPILER=gcc `
    -DCMAKE_CXX_COMPILER=g++ `
    -DBUILD_SHARED_LIBS=OFF `
    -DLLAMA_BUILD_TESTS=OFF `
    -DLLAMA_BUILD_EXAMPLES=OFF `
    -DLLAMA_BUILD_SERVER=OFF `
    -DLLAMA_BUILD_TOOLS=OFF `
    -DGGML_NATIVE=OFF `
    -DGGML_OPENMP=OFF

Write-Host "[build] cmake build (jobs=$Jobs)"
cmake --build $BuildDir --target llama -j $Jobs

# llama.cpp scatters its archives across config subdirectories, so pin the
# result at the path the CGO LDFLAGS expect.
New-Item -ItemType Directory -Force -Path $LinkDir | Out-Null
# CMake prefixes "lib" to Unix static libs but leaves Windows archives unprefixed
# (ggml-cpu.a instead of libggml-cpu.a), so accept both spellings and pin every
# archive at the exact filename the CGO LDFLAGS reference.
$ArchiveAliases = [ordered]@{
    "libllama.a"     = @("libllama.a", "llama.lib")
    "libggml-cpu.a"  = @("libggml-cpu.a", "ggml-cpu.a")
    "libggml-base.a" = @("libggml-base.a", "ggml-base.a")
    "libggml.a"      = @("libggml.a", "ggml.a")
}
foreach ($pinned in $ArchiveAliases.Keys) {
    $Source = $null
    foreach ($alias in $ArchiveAliases[$pinned]) {
        $Source = Get-ChildItem -Path $BuildDir -Recurse -Filter $alias -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -match '[\\/]src[\\/]' } |
            Select-Object -First 1
        if ($Source) { break }
    }
    if (-not $Source) {
        throw "[build] ERROR: $pinned not found under $BuildDir"
    }
    Copy-Item $Source.FullName (Join-Path $LinkDir $pinned) -Force
    Write-Host "[build] static lib: $($Source.FullName) -> $LinkDir\$pinned"
}

Push-Location $Root
try {
    New-Item -ItemType Directory -Force -Path bin | Out-Null

    # The GGUF is staged under internal\engine\models\ and compiled into the
    # exe (tag llama_embed) when -EmbedModel is passed OR a .gguf model exists
    # under data\models; the built-in model is then the default. Otherwise the
    # exe loads the model from its configured path.
    $GoTags = ""
    $PresentModels = Get-ChildItem -Path (Join-Path $Root "data\models") -Filter *.gguf -ErrorAction SilentlyContinue
    if ($EmbedModel -or $PresentModels) {
        Write-Host "[build] embedding GGUF model"
        New-Item -ItemType Directory -Force -Path (Join-Path $Root "internal\engine\models") | Out-Null
        $Models = Get-ChildItem -Path (Join-Path $Root "data\models") -Filter *.gguf -ErrorAction SilentlyContinue
        if (-not $Models) {
            throw "[build] ERROR: no .gguf model under data\models to embed (-EmbedModel)"
        }
        foreach ($m in $Models) {
            Copy-Item $m.FullName (Join-Path $Root "internal\engine\models") -Force
        }
        $GoTags = "llama_embed"
    }

    # Prefer a fully static link so the exe needs no mingw DLLs; fall back to a
    # dynamic link when the static runtime is unavailable.
    if ($GoTags) {
        Write-Host "[build] go build -tags $GoTags (static)"
        go build -tags $GoTags -ldflags "-extldflags=-static" -o bin\myagent.exe ./cmd/agent
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[build] static link unavailable, retrying dynamic"
            go build -tags $GoTags -o bin\myagent.exe ./cmd/agent
            if ($LASTEXITCODE -ne 0) { throw "[build] go build failed" }
        }
    } else {
        Write-Host "[build] go build (static)"
        go build -ldflags "-extldflags=-static" -o bin\myagent.exe ./cmd/agent
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[build] static link unavailable, retrying dynamic"
            go build -o bin\myagent.exe ./cmd/agent
            if ($LASTEXITCODE -ne 0) { throw "[build] go build failed" }
        }
    }
} finally {
    Pop-Location
}
Write-Host "[build] done: $Root\bin\myagent.exe"
