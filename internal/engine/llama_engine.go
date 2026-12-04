// Package engine: in-process inference backend.
//
// The backend links a statically-built llama.cpp (see scripts/build_native.sh)
// and runs generation in-process, so the result is a single self-contained
// binary with no Python runtime.
package engine

/*
#cgo CFLAGS: -I${SRCDIR}/../../third_party/llama.cpp/include -I${SRCDIR}/../../third_party/llama.cpp/ggml/include
#cgo linux LDFLAGS: -Wl,--start-group ${SRCDIR}/../../build/llama/libllama.a ${SRCDIR}/../../build/llama/libggml-cpu.a ${SRCDIR}/../../build/llama/libggml-base.a ${SRCDIR}/../../build/llama/libggml.a -Wl,--end-group -lstdc++ -lpthread -ldl -lm
#cgo darwin LDFLAGS: -Wl,--start-group ${SRCDIR}/../../build/llama/libllama.a ${SRCDIR}/../../build/llama/libggml-cpu.a ${SRCDIR}/../../build/llama/libggml-base.a ${SRCDIR}/../../build/llama/libggml.a -Wl,--end-group -lstdc++ -lpthread -lm
#cgo windows LDFLAGS: -Wl,--start-group ${SRCDIR}/../../build/llama/libllama.a ${SRCDIR}/../../build/llama/libggml-cpu.a ${SRCDIR}/../../build/llama/libggml-base.a ${SRCDIR}/../../build/llama/libggml.a -Wl,--end-group -lstdc++ -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic -lm
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdbool.h>
#include "llama.h"
#include "ggml.h"

typedef struct {
	struct llama_model * model;
	struct llama_context * ctx;
	const struct llama_vocab * vocab;
	struct llama_sampler * smpl;
} myagent_llama;

// Discards llama.cpp log output. llama_log_set(NULL, ...) falls back to the
// default stderr callback, so a real no-op callback is required to silence it.
static void myagent_llama_log_cb(enum ggml_log_level level, const char * text, void * user_data) {
	(void) level;
	(void) text;
	(void) user_data;
}

static myagent_llama * myagent_llama_init(
		const char * path, int n_ctx, int n_batch, int n_threads,
		float temp, float top_p, int top_k, unsigned seed, int quiet) {

	if (quiet) {
		llama_log_set(myagent_llama_log_cb, NULL);
	}

	llama_backend_init();

	struct llama_model_params mp = llama_model_default_params();
	mp.n_gpu_layers = 0; // CPU-only
	mp.check_tensors = true;

	struct llama_model * model = llama_model_load_from_file(path, mp);
	if (!model) return NULL;

	struct llama_context_params cp = llama_context_default_params();
	cp.n_ctx       = (uint32_t) n_ctx;
	cp.n_batch     = (uint32_t) n_batch;
	cp.n_ubatch    = (uint32_t) n_batch;
	cp.n_threads   = n_threads;
	cp.n_threads_batch = n_threads;

	struct llama_context * ctx = llama_init_from_model(model, cp);
	if (!ctx) { llama_model_free(model); return NULL; }

	const struct llama_vocab * vocab = llama_model_get_vocab(model);

	struct llama_sampler_chain_params sp = llama_sampler_chain_default_params();
	struct llama_sampler * smpl = llama_sampler_chain_init(sp);
	if (top_k > 0) llama_sampler_chain_add(smpl, llama_sampler_init_top_k(top_k));
	llama_sampler_chain_add(smpl, llama_sampler_init_top_p(top_p, 1));
	if (temp > 0) llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
	llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed));

	myagent_llama * h = (myagent_llama *) malloc(sizeof(myagent_llama));
	if (!h) {
		llama_sampler_free(smpl);
		llama_free(ctx);
		llama_model_free(model);
		return NULL;
	}
	h->model = model;
	h->ctx = ctx;
	h->vocab = vocab;
	h->smpl = smpl;
	return h;
}

// Fills out with generated text (not NUL-terminated, returns length). Negative
// on error. Stops at max_tokens, an EOG token, or the first stop sequence.
// The prompt is prefilled in chunks of n_batch because a llama_batch_ext holds
// at most llama_n_batch(ctx) entries.
static int myagent_llama_generate(
	myagent_llama * h, const char * prompt, int prompt_len, int max_tokens,
	int n_batch, const char ** stops, int n_stops, char * out, int out_cap) {

	int n_tok = llama_tokenize(h->vocab, prompt, prompt_len, NULL, 0, true, true);
	if (n_tok < 0) n_tok = -n_tok; // v1.1.0 returns -(needed size) when the buffer is too small
	if (n_tok <= 0) return -1;

	llama_token * toks = (llama_token *) malloc(sizeof(llama_token) * (size_t) n_tok);
	if (!toks) return -1;
	if (llama_tokenize(h->vocab, prompt, prompt_len, toks, n_tok, true, true) < 0) {
		free(toks);
		return -1;
	}
	if (n_batch <= 0) n_batch = 32;

	// Prefill the prompt in chunks. Only the very last prompt token asks for
	// logits: output is off by default, and the sampler reads the last logits.
	int done = 0;
	while (done < n_tok) {
		int n_chunk = n_tok - done;
		if (n_chunk > n_batch) n_chunk = n_batch;

		struct llama_batch_ext * batch = llama_batch_ext_init(h->ctx);
		for (int i = 0; i < n_chunk; i++) {
			int32_t idx = llama_batch_ext_add_token(batch, 0, toks[done + i]);
			if (idx < 0) { llama_batch_ext_free(batch); free(toks); return -1; }
			llama_pos pos = (llama_pos) (done + i);
			if (!llama_batch_ext_set_pos(batch, idx, &pos)) {
				llama_batch_ext_free(batch); free(toks); return -1;
			}
			if (done + i == n_tok - 1) {
				llama_batch_ext_set_output_logits(batch, idx, true);
			}
		}
		// The model is decoder-only, so prompt prefill is a decode pass. The
		// ENCODE type is reserved for encoder-decoder models and builds a
		// graph with no memory context, which crashes a decoder model.
		int rc = llama_process(h->ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
		llama_batch_ext_free(batch);
		if (rc != 0) { free(toks); return -1; }
		done += n_chunk;
	}
	free(toks);

	int out_len = 0;
	for (int i = 0; i < max_tokens; i++) {
		llama_token tok = llama_sampler_sample(h->smpl, h->ctx, -1);
		if (llama_vocab_is_eog(h->vocab, tok)) break;
		llama_sampler_accept(h->smpl, tok);

		// Decode the sampled token so the next sample reads fresh logits.
		struct llama_batch_ext * gb = llama_batch_ext_init(h->ctx);
		int32_t gidx = llama_batch_ext_add_token(gb, 0, tok);
		if (gidx >= 0) {
			llama_pos gpos = (llama_pos) (n_tok + i);
			llama_batch_ext_set_pos(gb, gidx, &gpos);
			llama_batch_ext_set_output_logits(gb, gidx, true);
		}
		int grc = llama_process(h->ctx, LLAMA_PROCESS_TYPE_DECODE, gb);
		llama_batch_ext_free(gb);
		if (grc != 0) break;

		char piece[128];
		int n = llama_token_to_piece(h->vocab, tok, piece, (int32_t) sizeof(piece), 0, false);
		if (n < 0) n = llama_token_to_piece(h->vocab, tok, piece, -n, 0, false);
		if (n <= 0) continue;
		if (out_len + n > out_cap) break;

		memcpy(out + out_len, piece, (size_t) n);
		out_len += n;

		int stop_len = 0;
		for (int s = 0; s < n_stops; s++) {
			size_t sl = strlen(stops[s]);
			if ((size_t) out_len >= sl && memcmp(out + out_len - sl, stops[s], sl) == 0) {
				stop_len = (int) sl;
				break;
			}
		}
		if (stop_len > 0) { out_len -= stop_len; break; }
	}
	return out_len;
}

static void myagent_llama_free(myagent_llama * h) {
	if (!h) return;
	if (h->smpl) llama_sampler_free(h->smpl);
	if (h->ctx) llama_free(h->ctx);
	if (h->model) llama_model_free(h->model);
	free(h);
}
*/
import "C"

import (
	"context"
	"errors"
	"fmt"
	"os"
	"sync"
	"unsafe"
)

// Llama keeps a llama.cpp model and context in-process and runs generation
// synchronously. Model loading happens in Start (or lazily on first Generate).
type Llama struct {
	cfg       LlamaConfig
	mu        sync.Mutex
	handle    *C.myagent_llama
	start     bool
	embedTemp string
}

// NewLlama validates the configuration. An empty Model is allowed when the
// binary was built with an embedded model (the default), since the embedded
// GGUF is then used at Start; otherwise a path must be supplied.
func NewLlama(cfg LlamaConfig) (*Llama, error) {
	if cfg.Model == "" && !hasEmbeddedModel() {
		return nil, errors.New("engine: no model configured (set --model to an external GGUF path)")
	}
	if cfg.Nctx <= 0 {
		cfg.Nctx = 1024
	}
	if cfg.NBatch <= 0 {
		cfg.NBatch = 32
	}
	if cfg.Threads <= 0 {
		cfg.Threads = 1
	}
	if cfg.TopK <= 0 {
		cfg.TopK = 40
	}
	if cfg.TopP <= 0 {
		cfg.TopP = 0.9
	}
	return &Llama{cfg: cfg}, nil
}

// Start loads the model into memory. It is idempotent.
func (e *Llama) Start(ctx context.Context) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.startLocked(ctx)
}

// Generate implements Engine.
func (e *Llama) Generate(ctx context.Context, prompt string, maxTokens int) (string, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.handle == nil {
		if err := e.startLocked(ctx); err != nil {
			return "", err
		}
	}
	if maxTokens <= 0 {
		maxTokens = 256
	}

	cPrompt := C.CString(prompt)
	defer C.free(unsafe.Pointer(cPrompt))

	outCap := maxTokens*16 + 64
	cOut := C.malloc(C.size_t(outCap))
	defer C.free(cOut)

	var cStopPtrs []*C.char
	for _, s := range e.cfg.Stop {
		cs := C.CString(s)
		cStopPtrs = append(cStopPtrs, cs)
		defer C.free(unsafe.Pointer(cs))
	}
	var cStops **C.char
	if len(cStopPtrs) > 0 {
		cStops = (**C.char)(unsafe.Pointer(&cStopPtrs[0]))
	}

	n := C.myagent_llama_generate(
		e.handle,
		cPrompt,
		C.int(len(prompt)),
		C.int(maxTokens),
		C.int(e.cfg.NBatch),
		cStops,
		C.int(len(cStopPtrs)),
		(*C.char)(cOut),
		C.int(outCap),
	)
	if n < 0 {
		return "", errors.New("engine: generation failed")
	}
	return C.GoStringN((*C.char)(cOut), C.int(n)), nil
}

func (e *Llama) startLocked(ctx context.Context) error {
	if e.start {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}

	// Model selection priority:
	//  1. An explicitly requested external GGUF (`--model`) always wins.
	//  2. Otherwise the built-in model compiled into the binary is the default.
	//  3. Otherwise fall back to the configured model path (config.json).
	//  4. Nothing available: error.
	var modelPath string
	useEmbedded := false

	switch {
	case e.cfg.ModelExplicit && e.cfg.Model != "":
		modelPath = e.cfg.Model
	case hasEmbeddedModel():
		useEmbedded = true
	case e.cfg.Model != "":
		modelPath = e.cfg.Model
	default:
		return errors.New("engine: no model available (set --model to an external GGUF path)")
	}

	if useEmbedded {
		b, _, err := embeddedModelBytes()
		if err != nil {
			return fmt.Errorf("engine: read embedded model: %w", err)
		}
		tmp, err := os.CreateTemp("", "myagent-embedded-*.gguf")
		if err != nil {
			return fmt.Errorf("engine: create temp model file: %w", err)
		}
		if _, err := tmp.Write(b); err != nil {
			tmp.Close()
			os.Remove(tmp.Name())
			return fmt.Errorf("engine: write embedded model: %w", err)
		}
		if err := tmp.Close(); err != nil {
			os.Remove(tmp.Name())
			return fmt.Errorf("engine: close temp model file: %w", err)
		}
		e.embedTemp = tmp.Name()
		modelPath = tmp.Name()
	}

	cpath := C.CString(modelPath)
	defer C.free(unsafe.Pointer(cpath))
	quiet := 0
	if e.cfg.Quiet {
		quiet = 1
	}
	h := C.myagent_llama_init(
		cpath,
		C.int(e.cfg.Nctx),
		C.int(e.cfg.NBatch),
		C.int(e.cfg.Threads),
		C.float(e.cfg.Temperature),
		C.float(e.cfg.TopP),
		C.int(e.cfg.TopK),
		C.uint(e.cfg.Seed),
		C.int(quiet),
	)
	if h == nil {
		if e.embedTemp != "" {
			os.Remove(e.embedTemp)
			e.embedTemp = ""
		}
		return fmt.Errorf("engine: failed to load model %s", modelPath)
	}
	e.handle = h
	e.start = true
	return nil
}

// Describe implements Engine.
func (e *Llama) Describe() string {
	e.mu.Lock()
	defer e.mu.Unlock()
	label := e.cfg.Model
	if hasEmbeddedModel() && !e.cfg.ModelExplicit {
		label = "embedded"
	}
	state := "loaded"
	if !e.start {
		state = "not loaded"
	}
	return fmt.Sprintf("model=%s, ctx=%d, threads=%d, %s", label, e.cfg.Nctx, e.cfg.Threads, state)
}

// Close releases the model and context.
func (e *Llama) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.handle != nil {
		C.myagent_llama_free(e.handle)
		e.handle = nil
	}
	if e.embedTemp != "" {
		os.Remove(e.embedTemp)
		e.embedTemp = ""
	}
	e.start = false
	return nil
}
