package llm

import (
	"math"
	"runtime"
	"sync"

	"github.com/isunk/MyAgent/internal/gguf"
)

// matMulBatched computes out[t][o] = sum_j x[t][j] * w[o][j].
// w has outRows rows of nEmb columns (GGUF row-major). Parallelized over o.
func matMulBatched(x []float32, seq, nEmb int, w *gguf.Tensor, outRows int, out []float32, threads int) {
	if threads < 1 {
		threads = runtime.GOMAXPROCS(0)
	}
	if threads > outRows {
		threads = outRows
	}
	if threads < 1 {
		threads = 1
	}
	var wg sync.WaitGroup
	chunk := (outRows + threads - 1) / threads
	for start := 0; start < outRows; start += chunk {
		end := start + chunk
		if end > outRows {
			end = outRows
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			scratch := make([]float32, nEmb)
			for o := start; o < end; o++ {
				if err := gguf.DequantRow(w, o, scratch); err != nil {
					continue
				}
				base := o
				for t := 0; t < seq; t++ {
					acc := float32(0)
					xb := x[t*nEmb : t*nEmb+nEmb]
					for j := 0; j < nEmb; j++ {
						acc += xb[j] * scratch[j]
					}
					out[t*outRows+base] = acc
				}
			}
		}(start, end)
	}
	wg.Wait()
}

// matVec computes out[o] = sum_j x[j] * w[o][j].
func matVec(x []float32, w *gguf.Tensor, outRows int, out []float32, threads int) {
	matMulBatched(x, 1, len(x), w, outRows, out, threads)
}

// rmsNorm normalizes a vector in place: x *= norm / sqrt(mean(x^2)+eps).
func rmsNorm(x []float32, w []float32, eps float32) {
	n := len(x)
	sum := float32(0)
	for i := 0; i < n; i++ {
		sum += x[i] * x[i]
	}
	inv := 1.0 / float32(math.Sqrt(float64(sum/float32(n)+eps)))
	for i := 0; i < n; i++ {
		sc := w[i] * inv
		x[i] *= sc
	}
}

func silu(x float32) float32 {
	return x / (1 + float32(math.Exp(float64(-x))))
}

// rope computes interleaved RoPE rotation for one head's slice at position pos.
func rope(q []float32, pos int, ropeDim, headDim int, freqBase, freqScale float32, isQ bool) {
	// Qwen interleaved rope: rotate pairs (q[2i], q[2i+1]).
	half := ropeDim / 2
	for i := 0; i < half; i++ {
		theta := float64(pos) * math.Pow(float64(freqBase), -2*float64(i)/float64(ropeDim)) * float64(freqScale)
		c := float32(math.Cos(theta))
		s := float32(math.Sin(theta))
		a := q[2*i]
		b := q[2*i+1]
		q[2*i] = a*c - b*s
		q[2*i+1] = a*s + b*c
	}
	_ = headDim
	_ = isQ
}

// Context holds the KV cache and scratch buffers for inference.
type Context struct {
	Model *Model
	nCtx  int
	// KV cache: per layer, per position, nEmbKV floats.
	kCache []float32
	vCache []float32
	pos    int
	// Qwen3.5 runtime state
	q35 *qwen35State

	// scratch for q,k,v of the current batch
	q []float32
	k []float32
	v []float32
	// attention scratch
	scores []float32
	// residual buffers
	tmp []float32
	// ll holds a native (llama.cpp via CGO) inference context when available.
	ll llamaCtxI
}

// NewContext creates an inference context with the model's KV cache.
func NewContext(m *Model, nCtx int) *Context {
	if nCtx <= 0 {
		nCtx = m.P.NCtx
	}
	nEmbKV := m.P.NHeadKV * headDim(m.P)
	c := &Context{
		Model:  m,
		nCtx:   nCtx,
		kCache: make([]float32, m.P.NLayers*nCtx*nEmbKV),
		vCache: make([]float32, m.P.NLayers*nCtx*nEmbKV),
	}
	if m.P.Arch == ArchQwen35 {
		st, err := newQwen35State(m, nCtx)
		if err == nil {
			c.q35 = st
		}
	}
	// Prefer a native inference context (cgo) for a correct forward pass.
	c.ll = newLlamaCtx(m, nCtx)
	return c
}

// Reset clears the KV cache.
func (c *Context) Reset() {
	if c.ll != nil {
		c.ll.Reset()
	}
	c.pos = 0
}

// Eval runs a forward pass over tokens and fills logits for the last token.
func (c *Context) Eval(tokens []int, logits []float32) {
	if c.ll != nil {
		if err := c.ll.Eval(tokens, logits); err == nil {
			return
		}
	}
	c.evalTokens(tokens, logits)
}

// Close releases native resources held by the context.
func (c *Context) Close() {
	if c.ll != nil {
		c.ll.Close()
		c.ll = nil
	}
}

// evalTokens runs the forward pass for a batch of tokens, filling KV cache and
// returning logits for the last token. Used for prefill and decode.
func (c *Context) evalTokens(tokens []int, logits []float32) {
	if c.q35 != nil {
		c.q35.evalQwen35(c, tokens, logits)
		return
	}
	m := c.Model
	p := m.P
	nEmb := p.NEmb
	nEmbKV := p.NHeadKV * p.HeadDim
	seq := len(tokens)
	if c.pos+seq > c.nCtx {
		// Not enough context; simply truncate to fit (caller should manage).
		seq = c.nCtx - c.pos
		if seq <= 0 {
			return
		}
		tokens = tokens[:seq]
	}
	threads := m.threads

	// Embeddings: x[seq][nEmb]
	x := make([]float32, seq*nEmb)
	for t := 0; t < seq; t++ {
		id := tokens[t]
		if id < 0 || id >= p.VocabSize {
			id = 0
		}
		if err := gguf.DequantRow(m.TokEmb, id, x[t*nEmb:t*nEmb+nEmb]); err != nil {
			continue
		}
	}

	// Per-layer scratch
	q := make([]float32, seq*nEmb)
	k := make([]float32, seq*nEmbKV)
	v := make([]float32, seq*nEmbKV)
	normW := make([]float32, nEmb)
	ffNormW := make([]float32, nEmb)
	qNormW := make([]float32, p.HeadDim)
	kNormW := make([]float32, p.HeadDim)
	outProj := make([]float32, seq*nEmb)
	ffGate := make([]float32, seq*p.NFF)
	ffUp := make([]float32, seq*p.NFF)
	ffDown := make([]float32, seq*nEmb)

	for li := 0; li < p.NLayers; li++ {
		layer := m.Layers[li]

		// attn_norm
		if err := gguf.DequantRow(layer.AttnNorm, 0, normW); err != nil {
			panic(err)
		}
		// ffn_norm
		if err := gguf.DequantRow(layer.FFNNorm, 0, ffNormW); err != nil {
			panic(err)
		}
		if p.QKNorm {
			if err := gguf.DequantRow(layer.AttnQNorm, 0, qNormW); err != nil {
				panic(err)
			}
			if err := gguf.DequantRow(layer.AttnKNorm, 0, kNormW); err != nil {
				panic(err)
			}
		}

		// normalized input
		xn := make([]float32, seq*nEmb)
		copy(xn, x)
		for t := 0; t < seq; t++ {
			rmsNorm(xn[t*nEmb:t*nEmb+nEmb], normW, p.Eps)
		}

		// Q, K, V projections
		matMulBatched(xn, seq, nEmb, layer.AttnQ, nEmb, q, threads)
		matMulBatched(xn, seq, nEmb, layer.AttnK, nEmbKV, k, threads)
		matMulBatched(xn, seq, nEmb, layer.AttnV, nEmbKV, v, threads)

		// RoPE + QK-norm + store KV
		for t := 0; t < seq; t++ {
			pos := c.pos + t
			for h := 0; h < p.NHead; h++ {
				base := h * p.HeadDim
				qSlice := q[t*nEmb+base : t*nEmb+base+p.HeadDim]
				rope(qSlice, pos, p.RopeDim, p.HeadDim, p.RopeFreqBase, p.RopeFreqScale, true)
				if p.QKNorm {
					rmsNorm(qSlice, qNormW, p.Eps)
				}
			}
			for h := 0; h < p.NHeadKV; h++ {
				base := h * p.HeadDim
				kSlice := k[t*nEmbKV+base : t*nEmbKV+base+p.HeadDim]
				rope(kSlice, pos, p.RopeDim, p.HeadDim, p.RopeFreqBase, p.RopeFreqScale, false)
				if p.QKNorm {
					rmsNorm(kSlice, kNormW, p.Eps)
				}
			}
			// store into KV cache
			kl := c.kCache[li*c.nCtx*nEmbKV+pos*nEmbKV : li*c.nCtx*nEmbKV+(pos+1)*nEmbKV]
			vl := c.vCache[li*c.nCtx*nEmbKV+pos*nEmbKV : li*c.nCtx*nEmbKV+(pos+1)*nEmbKV]
			copy(kl, k[t*nEmbKV:(t+1)*nEmbKV])
			copy(vl, v[t*nEmbKV:(t+1)*nEmbKV])
		}

		// Attention
		attnOut := make([]float32, seq*nEmb)
		headDim := p.HeadDim
		invSqrt := float32(1.0 / math.Sqrt(float64(headDim)))
		for h := 0; h < p.NHead; h++ {
			kvHead := h % p.NHeadKV
			for t := 0; t < seq; t++ {
				// scores over [0, c.pos+t]
				upper := c.pos + t
				sc := make([]float32, upper+1)
				qSlice := q[t*nEmb+h*headDim : t*nEmb+h*headDim+headDim]
				for pp := 0; pp <= upper; pp++ {
					kl := c.kCache[li*c.nCtx*nEmbKV+pp*nEmbKV+kvHead*headDim : li*c.nCtx*nEmbKV+pp*nEmbKV+(kvHead+1)*headDim]
					acc := float32(0)
					for d := 0; d < headDim; d++ {
						acc += qSlice[d] * kl[d]
					}
					sc[pp] = acc * invSqrt
				}
				// softmax
				mx := sc[0]
				for _, s := range sc {
					if s > mx {
						mx = s
					}
				}
				sum := float32(0)
				for pp := range sc {
					sc[pp] = float32(math.Exp(float64(sc[pp] - mx)))
					sum += sc[pp]
				}
				invSum := 1.0 / sum
				// weighted sum of V
				oBase := t*nEmb + h*headDim
				for d := 0; d < headDim; d++ {
					acc := float32(0)
					for pp := 0; pp <= upper; pp++ {
						vl := c.vCache[li*c.nCtx*nEmbKV+pp*nEmbKV+kvHead*headDim+d]
						acc += sc[pp] * invSum * vl
					}
					attnOut[oBase+d] = acc
				}
			}
		}

		// attn output projection + residual
		matMulBatched(attnOut, seq, nEmb, layer.AttnOut, nEmb, outProj, threads)
		for t := 0; t < seq; t++ {
			for d := 0; d < nEmb; d++ {
				x[t*nEmb+d] += outProj[t*nEmb+d]
			}
		}

		// FFN
		xn2 := make([]float32, seq*nEmb)
		copy(xn2, x)
		for t := 0; t < seq; t++ {
			rmsNorm(xn2[t*nEmb:t*nEmb+nEmb], ffNormW, p.Eps)
		}
		matMulBatched(xn2, seq, nEmb, layer.FFNGate, p.NFF, ffGate, threads)
		matMulBatched(xn2, seq, nEmb, layer.FFNUp, p.NFF, ffUp, threads)
		for t := 0; t < seq; t++ {
			for d := 0; d < p.NFF; d++ {
				ffGate[t*p.NFF+d] *= silu(ffUp[t*p.NFF+d])
			}
		}
		matMulBatched(ffGate, seq, p.NFF, layer.FFNDown, nEmb, ffDown, threads)
		for t := 0; t < seq; t++ {
			for d := 0; d < nEmb; d++ {
				x[t*nEmb+d] += ffDown[t*nEmb+d]
			}
		}
	}

	// Final RMSNorm
	outNormW := make([]float32, nEmb)
	if err := gguf.DequantRow(m.OutNorm, 0, outNormW); err != nil {
		panic(err)
	}
	for t := 0; t < seq; t++ {
		rmsNorm(x[t*nEmb:t*nEmb+nEmb], outNormW, p.Eps)
	}

	// Output projection (logits for last token)
	last := x[(seq-1)*nEmb : seq*nEmb]
	outW := m.OutW
	if outW == nil {
		outW = m.TokEmb // tied embeddings
	}
	matVec(last, outW, p.VocabSize, logits, threads)

	c.pos += seq
}
