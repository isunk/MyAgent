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

[Project Knowledge Summary]
- Date: 2026-12-02
- Context: Discovered by Agent while building the CGO/llama.cpp integration
- Category: Environment Configuration
- Instructions:
  - Build requires: cmake (>=3.25), gcc/g++, OpenMP, and llama.cpp static libs (libllama.a, libggml*.a) under /tmp/llama.cpp/build-static-pic. Static link uses `-Wl,--start-group -lllama -lggml-cpu -lggml-base -lggml -Wl,--end-group -fopenmp`.
  - The runtime environment is memory-constrained: total 8GB but the memory balloon consumes most of it, leaving only ~400-900MB available. llama.cpp model load and inference stall (page-fault folio_wait) when available memory is too low; this is an environment limit, NOT a code bug.
  - CGO inference must stay single-threaded (cp.n_threads=1, n_threads_batch=1): OpenMP multi-threading through cgo stalls in this constrained environment. Single thread gives ~10 t/s.
  - Disable weight repack during model load: llama_model_default_params().use_extra_bufts = false. Repack is memory-intensive and stalls loading.
  - Sampler had an O(n^2) insertion-sort argsortDesc over the full 248320-token vocab; fixed to O(n log n) via sort.Slice. Without this, every sample takes ~6e10 operations and generation never finishes.
