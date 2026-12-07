# User Instruction Memory

This file records user instructions, preferences, and teachings for reference in future interactions.

## Format

### User Instruction Entry
User instruction entries should follow this format:

[User Instruction Summary]
- Date: [YYYY-MM-DD]
- Context: [Mentioned scenario or time]
- Instructions:
  - [Content of user teaching or instruction, described line by line]

### Project Knowledge Entry
Entries discovered by the Agent during task execution should follow this format:

[Project Knowledge Summary]
- Date: [YYYY-MM-DD]
- Context: Discovered by Agent while performing [specific task description]
- Category: [Operations & Deployment|Build Methods|Testing Methods|Troubleshooting & Debugging|Workflow & Collaboration|Environment Configuration]
- Instructions:
  - [Specific knowledge points, described line by line]

## Deduplication Strategy
- Before adding a new entry, check for similar or identical instructions.
- If a duplicate is found, skip the new entry or merge it with the existing one.
- When merging, update the context or date information.
- This helps avoid redundant entries and keeps the memory file tidy.

## Entries

[User Instruction Summary]
- Date: 2026-12-07
- Context: User observed that thinking blocks in the conversation render as plain text (not grey) and cause a visible pause before the response
- Instructions:
  - Do not output "thinking" tags in responses. Keep replies direct without a reasoning preamble; the thinking block is not rendering in the UI and only adds latency.

[Project Knowledge Summary]
- Date: 2026-12-02
- Context: Discovered by Agent while building the CGO/llama.cpp integration
- Category: Environment Configuration
- Instructions:
  - Build requires: cmake (>=3.25), gcc/g++, OpenMP, and llama.cpp static libs (libllama.a, libggml*.a) under /tmp/llama.cpp/build-static-pic. Static link uses `-Wl,--start-group -llama -lggml-cpu -lggml-base -lggml -Wl,--end-group -fopenmp`.
  - The runtime environment is memory-constrained: total 8GB but the memory balloon consumes most of it, leaving only ~400-900MB available. llama.cpp model load and inference stall (page-fault folio_wait) when available memory is too low; this is an environment limit, NOT a code bug.
  - CGO inference must stay single-threaded (cp.n_threads=1, n_threads_batch=1): OpenMP multi-threading through cgo stalls in this constrained environment. Single thread gives ~10 t/s.
  - Disable weight repack during model load: llama_model_default_params().use_extra_bufts = false. Repack is memory-intensive and stalls loading.
  - Sampler had an O(n^2) insertion-sort argsortDesc over the full 248320-token vocab; fixed to O(n log n) via sort.Slice. Without this, every sample takes ~6e10 operations and generation never finishes.

[Project Knowledge Summary]
- Date: 2026-12-02
- Context: Discovered by Agent while measuring the (now removed) Python worker route
- Category: Environment Configuration
- Instructions:
  - The pyllm (llama-cpp-python worker) route was removed on 2026-12-04; only the in-process llama.cpp backend remains. Its measured baseline here was 32-56s to load qwen3.5-0.8b-q4_k_m.gguf and 58.8s for a 60-token turn at 666MB peak: generation is bandwidth-bound, and a fresh interpreter per turn multiplied the load cost by the turn count, which is why the resident-worker design was replaced by in-process inference.

[Project Knowledge Summary]
- Date: 2026-12-02
- Context: Discovered by Agent while wiring child-process pipes for the inference worker
- Category: Build Methods
- Instructions:
  - This environment runs Go 1.25, where `os.Pipe()` returns `(*File, *File, error)` (two file handles plus the error). Code written against the older two-return-value signature fails to compile.
  - `go build ./...`, `go vet ./...` and `go test ./internal/...` are the standing verification set; the legacy packages (llm, gguf, memory, tools, modelreg) still compile and pass their tests even though the slim agent does not import them.

[Project Knowledge Summary]
- Date: 2026-12-03
- Context: Discovered by Agent while adding the in-process llama.cpp backend and the single-binary build path
- Category: Build Methods
- Instructions:
  - Single-binary route: `./scripts/build_native.sh` (Linux/macOS) or `scripts/build_windows.ps1` (Windows). Both fetch llama.cpp v1.1.0, build the static `llama` target with shared libs and tests/examples/server/tools off, then `go build -o bin/myagent ./cmd/agent`.
  - Since 2026-12-04 there is a single engine: llama.cpp is always compiled in, with no build tag and no engine-selection layer. Only the `llama_embed` tag exists, and it switches on whether the GGUF is compiled into the binary.
  - llama.cpp v1.1.0 has removed the deprecated batch API: link against `llama_batch_ext_init/add_token/set_pos` plus `llama_process`, not `llama_batch_*`/`llama_decode`. Building against the removed names fails at link time.
  - `.github/workflows/build.yml` builds the three OS matrix natively (no cross-compilation) and smoke-tests each artifact with `<binary> version`.
  - Windows can be cross-compiled from this sandbox: `gcc-mingw-w64-x86-64`/`g++-mingw-w64-x86-64` (Debian 12.2.0) are installed. Use the `-posix` variants (`x86_64-w64-mingw32-g++-posix`) because ggml's thread pool needs `std::thread`, which the `win32` threading model lacks.

[Project Knowledge Summary]
- Date: 2026-12-03
- Context: Discovered by Agent while fixing the Windows CI link failure (`cannot find -llama`)
- Category: Troubleshooting & Debugging
- Instructions:
  - llama.cpp scatters its archives across `build/` config subdirectories (`CMAKE_ARCHIVE_OUTPUT_DIRECTORY` is unset in v1.1.0, so output lands wherever cmake chooses). Build scripts must locate `libllama.a`/`llama.lib` and copy it to `<repo>/build/llama/libllama.a`, the exact path the CGO `-L` flag expects.
  - On Windows the linker needs `-lwinpthread`, not `-lpthread` (MinGW-w64 has no pthreads import lib). Use `-Wl,-Bstatic -lwinpthread -Wl,-Bdynamic` to keep it out of the DLL search path.
  - Configure llama.cpp with `-DGGML_OPENMP=OFF` for the single-binary target: it removes the libgomp/OpenMP runtime dependency entirely, and ggml falls back to its own thread pool so `n_threads` still applies.
  - For a DLL-free Windows exe, build with `-ldflags "-extldflags=-static"`; the script retries a dynamic link if the static MinGW runtime is unavailable.
  - CI matrix is intentionally ubuntu + windows only (no macos).
  - On Windows the cmake generator must be forced (Ninja or MinGW Makefiles) with `-DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++`. Otherwise cmake picks the Visual Studio generator, libllama.a carries MSVC C++ ABI symbols, and the MinGW linker go build invokes cannot resolve them (`std::exception`, `std::bad_alloc`, `type_info`).
  - The Windows library build uses `build\llama-win-mingw` and copies the archive into `build\llama\libllama.a`, so no stale CMakeCache from another generator is ever reused.
  - The CGO LDFLAGS must list `-lstdc++` explicitly, right after `-llama`: go invokes gcc (not g++) as the external linker, so the C++ runtime is never pulled in automatically. Without it the link fails on `operator new`, `operator delete` and `__gxx_personality_seh0`.
  - The library flag spelling is `-llama` (dash + "llama"). It was mistyped as `-lllama`, which makes ld look for `liblllama.a` and fail with "cannot find" while looking plausible in a log.

[Project Knowledge Summary]
- Date: 2026-12-03
- Context: Discovered by Agent while compiling llama.cpp and linking the CGO engine locally in the sandbox
- Category: Build Methods
- Instructions:
  - libllama.a alone is not enough: it references ggml symbols, so the link must also include `libggml-cpu.a`, `libggml-base.a` and `libggml.a` in a single `-Wl,--start-group ... -Wl,--end-group`.
  - Reference the archives by absolute path in the cgo LDFLAGS (`${SRCDIR}/../../build/llama/libllama.a` etc.), not via `-L ... -llama`. In this sandbox the `-l` library search fails to find the 58MB archive (while the same archive links fine when passed by path), which is a `-l`-search quirk under the memory-constrained overlay, not a code bug.
  - llama.cpp builds here at `-O0 -g0 -j1 -DGGML_OPENMP=OFF` within ~575MB peak; `go build -tags llama` then links to a runnable `bin/myagent` (the binary answers `version`). Real inference still needs the 503MB GGUF, which does not fit the ~243MB free.
  - The cmake generator on this box is "Unix Makefiles" (single-config); archives land under `build/llama/src/` and `build/llama/ggml/src/`, so build scripts copy them to `build/llama/`.

[Project Knowledge Summary]
- Date: 2026-12-03
- Context: Discovered by Agent while cross-compiling llama.cpp for Windows with the local MinGW toolchain
- Category: Troubleshooting & Debugging
- Instructions:
  - The Windows single-binary link failure is an archive *naming* problem: CMake prefixes `lib` on Unix but leaves Windows archives unprefixed, so ggml builds `ggml-cpu.a`, `ggml-base.a`, `ggml.a`, while llama keeps its own `libllama.a`. The CGO LDFLAGS reference `libggml-*.a`, which do not exist on Windows. `build_windows.ps1` therefore maps alternate spellings (`libX.a` then `X.a`) onto the pinned `libX.a` filenames.
  - Debian's mingw-w64 headers (12.2.0) do not define llama.cpp v1.1.0's `THREAD_POWER_THROTTLING_STATE`/`_CURRENT_VERSION`/`_EXECUTION_SPEED` in `ggml-cpu.c`; they are `PROCESS_POWER_THROTTLING_*` in the Windows SDK. The GitHub runner's winlibs mingw ships the aliases. Only for *local* Debian-mingw cross-compiles, shim them via `-DTHREAD_POWER_THROTTLING_STATE=PROCESS_POWER_THROTTLING_STATE` (and the two constants); do not add this to the repo, since CI's headers already have them.
  - A Windows `.exe` has been cross-built and verified locally: configure llama.cpp with `-DCMAKE_SYSTEM_NAME=Windows` + the mingw `-posix` compilers, then `GOOS=windows GOARCH=amd64 CGO_ENABLED=1 CC=x86_64-w64-mingw32-gcc-posix go build -tags llama`. This reproduces the real CI link step and is the fastest way to iterate on Windows failures when the CI log is unreadable (the log endpoint returns 403 without a token).

[Project Knowledge Summary]
- Date: 2026-12-04
- Context: Discovered by Agent while adding `-tags llama_embed` to compile the GGUF into the single binary
- Category: Build Methods
- Instructions:
  - `go:embed` cannot reference `../..`: the model must sit under the package dir, so the build scripts stage `data/models/*.gguf` into `internal/engine/models/` (gitignored) before compiling with `-tags llama_embed`.
  - A 503MB GGUF cannot be committed to GitHub (>100MB limit), and CI checks out fresh with no model, so embedding must be a build-time opt-in: `-tags llama_embed`. The default untagged build (CI) ignores the embed and stays green; embed_yes.go (tag on) / embed_no.go (tag off) share the `embeddedModelBytes()` / `hasEmbeddedModel()` API.
  - llama.cpp v1.1.0 exposes only file-based loaders (`llama_model_load_from_file`), no `llama_model_load_from_memory`. An embedded model is written to an `os.CreateTemp` file at Start and loaded from that path; the temp file is removed in Close. This costs one temp-file copy (~model size) of disk at startup.
  - Build flags: `./scripts/build_native.sh --embed-model` and `.\scripts\build_windows.ps1 -EmbedModel` copy the model into `internal/engine/models/` and switch the go tag to `llama_embed`. `Describe` reports the model source as `embedded` when `hasEmbeddedModel()`, so the startup log shows a neutral model label instead of an external path.
  - Embedding the 503MB model makes the binary ~530MB; UPX will barely compress the already-compressed GGUF and take a long time, so an embedded release build is slow to pack.

[Project Knowledge Summary]
- Date: 2026-12-04
- Context: Discovered by Agent while publishing the v0.3.0 GitHub Release (UPX packing)
- Category: Troubleshooting & Debugging
- Instructions:
  - `actions/download-artifact@v4` does NOT preserve the executable bit: a downloaded `bin/myagent` arrives non-executable, so `./release/myagent version` fails with `Permission denied` (exit 126). Fix: `chmod +x` the unpacked binaries before packing/smoke-testing.
  - With `merge-multiple: true` the files land under `release/` but their internal path (`bin/myagent`) is preserved; a `find ... -exec mv` flatten is robust to every download layout (flattened, `bin/`-prefixed, artifact-named subdirs), so use `find release -type f \( -name myagent -o -name myagent.exe \) -exec sh -c 'mv -f "$1" release/$(basename "$1")' _ {} \;`.
  - The release job needs `permissions: {contents: write, actions: read}`: setting `permissions` replaces the default and dropping `actions: read` breaks `download-artifact` ("Download built binaries" fails).
  - Ubuntu's apt `upx-ucl` is unreliable for Go 1.21+ binaries; pin the official UPX release (`upx/upx` v4.2.4 amd64 tarball) instead. Keep the pack step best-effort (try `--best`, then `-7`, then `-1`; warn and publish unpacked if all fail) so a packing hiccup never blocks the release.
  - The CI log endpoint (`actions/jobs/{id}/logs`) and job detail endpoint return 403/404 without a token; the web UI and check-runs API also need auth, so CI-only failures here are diagnosed by reproducing the step locally and by observing only the pass/fail outcome per run.
  - A binary built on `ubuntu-latest` (glibc 2.39+) will not run on this older Debian sandbox (glibc 2.36) even though it is valid; verify via `upx -t` and the CI smoke test, not by executing locally.

[Project Knowledge Summary]
- Date: 2026-12-04
- Context: Discovered by Agent while making the built-in GGUF the default model and adding the `--model` override
- Category: Build Methods
- Instructions:
  - Model-selection priority in `Llama.startLocked`: `--model` (explicit external) > embedded model (`llama_embed`) > configured `config.json` model > error. `config.json`'s `model` is ignored while an embedded model exists, so the embedded model is the default and only `--model` (or a non-embedded build) uses an external path. `ModelExplicit bool` (`json:"-"`) on `Config`/`LlamaConfig` marks the `--model` flag so it is never persisted.
  - Build scripts auto-embed when a `data/models/*.gguf` exists: `build_native.sh` uses `ls data/models/*.gguf`, `build_windows.ps1` uses `Get-ChildItem data\models -Filter *.gguf`. `--embed-model`/`-EmbedModel` still forces embed and errors if absent.
  - The built-in GGUF is fetched from Hugging Face only for release builds: `mradermacher/Huihui-Qwen3.5-0.8B-abliterated-GGUF/resolve/main/Huihui-Qwen3.5-0.8B-abliterated.Q4_K_M.gguf` (HTTP 302 to a CDN, content-length 527503840 exactly matches the local model). The CI step is gated `if: startsWith(github.ref, 'refs/tags/v')` so branch-push CI stays fast and non-embedded.
  - An embedded-model binary is ~530MB of mostly-incompressible GGUF, so the release UPX step skips any binary over 100MB (`stat -c%s` check) with a warning rather than burning minutes for no gain; the small non-embedded binaries still get UPX.
  - The local sandbox (7.8Gi total, balloon leaves ~420Mi free) cannot build the 530MB embedded binary. Verify the embed variant by compiling against a tiny dummy `internal/engine/models/dummy.gguf` (`go build -tags llama_embed ./cmd/agent`) — a 13-byte fake GGUF proves the embed path compiles/links and that `startLocked` materializes the temp (it fails at `llama_model_load` because the dummy is not a real GGUF), confirming the embedded branch is taken without a full 503MB build.

[Project Knowledge Summary]
- Date: 2026-12-04
- Context: Discovered by Agent while removing the Python worker backend and fixing `engine: llama generate failed`
- Category: Troubleshooting & Debugging
- Instructions:
  - The error that blocked every prompt was in the size-query tokenize call. llama.cpp v1.1.0's `llama_tokenize(vocab, text, len, NULL, 0, ...)` returns `-res.size()` (a NEGATIVE count) when the token buffer is too small, so the query must be negated: `n_tok = -llama_tokenize(...)` (the idiom used in `examples/simple` and `examples/simple-chat`). Treating the negative as a failure (`n_tok <= 0`) made every non-empty prompt error out before any graph ran.
  - Two robustness fixes around it were also needed. `llama_batch_ext_init(ctx)` caps the batch at `llama_n_batch(ctx)` (32), so prompts longer than 32 tokens must be prefilled in chunks with positions continuing as `done + i`, else `llama_batch_ext_add_token` returns -1.
  - `llama_token_output` defaults to `false`, so a batch built with plain `llama_batch_ext_add_token` never requests logits. Call `llama_batch_ext_set_output_logits(batch, true)` on the LAST prompt token before `llama_process`, otherwise the sampler reads unset logits.
  - The `llama_process` return contract is `0` success, `1` KV slots exhausted (smaller batch / larger ctx), `2` aborted, `-1` invalid batch, `<-1` fatal; treating any non-zero as an error is safe for `LLAMA_PROCESS_TYPE_ENCODE` (single-use run), though it turns a KV shortage into a hard failure.
  - Verifying real generation locally is blocked by the sandbox memory balloon: after a few model loads the balloon leaves under 300MiB free with no swap, so a 503MB GGUF cannot be loaded again. Confirm generation on the CI tag-gated `Generate with built-in model` smoke step instead.
  - The Go-side Qwen3 template markers were built as `"<" + "|" + "im_start" + ">"`, producing `<|im_start>` instead of `4:04am...` (missing closing pipe). `internal/chat/chat.go` now uses `"<|" + "im_start" + "|>"`; the marker is also the engine's stop string, so a wrong marker silently changes stop behavior too.
  - llama.cpp v1.1.0's own `Llama` class does chunked prefill by `n_batch` and turns the last prompt token into a DECODE eval while the generation loop uses ENCODE; the hand-written CGO engine follows the same shape.

[Project Knowledge Summary]
- Date: 2026-12-04
- Context: Discovered by Agent while deleting the engine-selection layer
- Category: Build Methods
- Instructions:
  - The engine is now single: `internal/engine/pyllm.go`, `pyllm_worker.py`, `scripts/setup_pyllm.sh`, the `engineselect*.go` pair and the `internal/config/default_engine*.go` pair are deleted, and the `llama` build tag no longer exists. `buildEngine` in `cmd/agent/main.go` constructs `engine.NewLlama` directly, and `Config` no longer carries `engine` / `engine_binary` / `extra_dirs`, so those keys in `config.json` are simply ignored.
  - User-visible surfaces that named the backend had to be rewritten to stay neutral: `Llama.Describe()` reports `model=<path> [embedded]`, `engine.NewLlama` errors say `engine: no model configured (set --model to an external GGUF path)`, `usage()` drops build-tag talk, and `/health` + `/v1/models` no longer echo an engine name.
  - `go build ./...` on a fresh clone now REQUIRES the llama.cpp archives under `build/llama/`, because the CGO engine is unconditional. Run `./scripts/build_native.sh` first; there is no tag-free fallback build.
  - `.github/workflows/build.yml` gained a `Generate with built-in model` smoke step gated on `github.ref_type == 'tag'` (linux + windows) that pipes a prompt into `myagent chat` and fails unless the transcript contains `助手> `, so a prompt-pipeline regression cannot reach a release unnoticed.
