//go:build cgo

package llm

/*
#cgo CFLAGS: -I/tmp/llama.cpp/include -I/tmp/llama.cpp/ggml/include
#cgo LDFLAGS: -L/tmp/llama.cpp/build-static-pic/src -L/tmp/llama.cpp/build-static-pic/ggml/src -Wl,--start-group -lllama -lggml-cpu -lggml-base -lggml -Wl,--end-group -fopenmp -lstdc++ -lm -lpthread -ldl
#include <llama.h>
#include <stdlib.h>
*/
import "C"

import (
	"fmt"
	"unsafe"
)

// llamaModelImpl holds the native model and vocabulary shared across contexts.
type llamaModelImpl struct {
	model  *C.struct_llama_model
	vocab  *C.struct_llama_vocab
	nVocab int
	bos    int
	eos    int
}

func newLlamaModel(path string, threads int) (llamaModelI, error) {
	C.llama_backend_init()
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	mp := C.llama_model_default_params()
	// Disable weight repacking: in memory-constrained environments the
	// repack pass stalls badly during load. Weights remain usable as-is.
	mp.use_extra_bufts = false
	model := C.llama_model_load_from_file(cpath, mp)
	if model == nil {
		return nil, fmt.Errorf("llm: llama.cpp failed to load model")
	}
	vocab := C.llama_model_get_vocab(model)
	return &llamaModelImpl{
		model:  model,
		vocab:  vocab,
		nVocab: int(C.llama_vocab_n_tokens(vocab)),
		bos:    int(C.llama_vocab_bos(vocab)),
		eos:    int(C.llama_vocab_eos(vocab)),
	}, nil
}

func (m *llamaModelImpl) VocabSize() int { return m.nVocab }
func (m *llamaModelImpl) BosID() int     { return m.bos }
func (m *llamaModelImpl) EosID() int     { return m.eos }

func (m *llamaModelImpl) Encode(text string) ([]int, error) {
	ctext := C.CString(text)
	defer C.free(unsafe.Pointer(ctext))
	nMax := C.int32_t(len(text)*4 + 256)
	toks := make([]C.llama_token, nMax)
	n := C.llama_tokenize(m.vocab, ctext, C.int32_t(len(text)), &toks[0], nMax, C.bool(false), C.bool(true))
	if n < 0 {
		// need -n tokens, reallocate
		need := -int(n)
		toks = make([]C.llama_token, need)
		n = C.llama_tokenize(m.vocab, ctext, C.int32_t(len(text)), &toks[0], C.int32_t(need), C.bool(false), C.bool(true))
		if n < 0 {
			return nil, fmt.Errorf("llm: tokenize failed")
		}
	}
	out := make([]int, int(n))
	for i := 0; i < int(n); i++ {
		out[i] = int(toks[i])
	}
	return out, nil
}

func (m *llamaModelImpl) Decode(tokens []int) string {
	var sb []byte
	for _, id := range tokens {
		buf := make([]byte, 64)
		n := C.llama_token_to_piece(m.vocab, C.llama_token(id), (*C.char)(unsafe.Pointer(&buf[0])), C.int32_t(len(buf)), 0, C.bool(true))
		if n < 0 {
			need := int(-n)
			if need > len(buf) {
				buf = make([]byte, need)
				n = C.llama_token_to_piece(m.vocab, C.llama_token(id), (*C.char)(unsafe.Pointer(&buf[0])), C.int32_t(len(buf)), 0, C.bool(true))
			}
		}
		if n > 0 {
			sb = append(sb, buf[:n]...)
		}
	}
	return string(sb)
}

func (m *llamaModelImpl) Close() {
	if m.model != nil {
		C.llama_model_free(m.model)
		m.model = nil
	}
}

// llamaCtxImpl holds a native inference context (KV cache + batch) per session.
type llamaCtxImpl struct {
	model  *llamaModelImpl
	ctx    *C.struct_llama_context
	batch  *C.struct_llama_batch_ext
	nBatch int
	pos    int
}

func newLlamaCtx(m *Model, nCtx int) llamaCtxI {
	lm, _ := m.ll.(llamaModelI).(*llamaModelImpl)
	if lm == nil {
		return nil
	}
	if nCtx <= 0 {
		nCtx = m.P.NCtx
	}
	if nCtx > 512 {
		nCtx = 512
	}
	cp := C.llama_context_default_params()
	cp.n_ctx = C.uint32_t(nCtx)
	// Keep the compute buffer (dequant + activations, which scales with
	// n_batch) small so peak memory stays well under the balloon-limited
	// budget. Prefill is batched in 64-token chunks; generation is unaffected.
	cp.n_batch = 64
	if C.uint32_t(nCtx) < cp.n_batch {
		cp.n_batch = C.uint32_t(nCtx)
	}
	cp.n_threads = 1
	cp.n_threads_batch = 1
	cp.n_seq_max = 1
	// The native (llama.cpp/OpenMP) multi-threaded path misbehaves when
	// invoked through cgo in this constrained environment: parallel OpenMP
	// waits stall badly. Force single-threaded inference for stability.
	cp.n_threads = 1
	cp.n_threads_batch = 1
	ctx := C.llama_init_from_model(lm.model, cp)
	if ctx == nil {
		return nil
	}
	batch := C.llama_batch_ext_init(ctx)
	if batch == nil {
		C.llama_free(ctx)
		return nil
	}
	return &llamaCtxImpl{model: lm, ctx: ctx, batch: batch, nBatch: int(cp.n_batch)}
}

func (c *llamaCtxImpl) Eval(tokens []int, logits []float32) error {
	if len(tokens) == 0 {
		return nil
	}
	seqID := C.llama_seq_id(0)
	base := c.pos
	for off := 0; off < len(tokens); off += c.nBatch {
		end := off + c.nBatch
		if end > len(tokens) {
			end = len(tokens)
		}
		C.llama_batch_ext_clear(c.batch)
		var lastIdx C.int32_t
		for i := off; i < end; i++ {
			idx := C.llama_batch_ext_add_token(c.batch, seqID, C.llama_token(tokens[i]))
			p := C.llama_pos(base + i)
			C.llama_batch_ext_set_pos(c.batch, idx, &p)
			lastIdx = idx
		}
		C.llama_batch_ext_set_output_logits(c.batch, lastIdx, C.bool(true))
		rc := C.llama_process(c.ctx, C.LLAMA_PROCESS_TYPE_DECODE, c.batch)
		if rc != 0 {
			return fmt.Errorf("llm: llama_process rc=%d", int(rc))
		}
	}
	c.pos = base + len(tokens)
	lp := C.llama_get_logits_ith(c.ctx, -1)
	if lp == nil {
		return fmt.Errorf("llm: logits unavailable")
	}
	n := c.model.nVocab
	src := unsafe.Slice((*float32)(unsafe.Pointer(lp)), n)
	dst := logits
	if len(dst) > n {
		dst = dst[:n]
	}
	copy(dst, src[:len(dst)])
	return nil
}

func (c *llamaCtxImpl) Reset() {
	mem := C.llama_get_memory(c.ctx)
	if mem != nil {
		C.llama_memory_clear(mem, C.bool(true))
	}
	c.pos = 0
}

func (c *llamaCtxImpl) Close() {
	if c.batch != nil {
		C.llama_batch_ext_free(c.batch)
		c.batch = nil
	}
	if c.ctx != nil {
		C.llama_free(c.ctx)
		c.ctx = nil
	}
}
