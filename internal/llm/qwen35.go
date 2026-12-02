package llm

import (
	"math"

	"github.com/isunk/MyAgent/internal/gguf"
)

// qwen35Params holds Qwen3.5-specific hyperparameters.
type qwen35Params struct {
	DConv            int
	DInner           int
	DState           int
	DtRank           int
	NGroup           int
	FullAttnInterval int
	RopeSections     [4]int
	RopeDim          int
	ConvChannels     int
	KeyDim           int
	ValueDim         int
	SV               int
	HV               int
}

func (q *qwen35Params) isRecr(il int) bool {
	return (il+1)%q.FullAttnInterval != 0
}

// qwen35Layer bundles tensors for one Qwen3.5 block.
type qwen35Layer struct {
	recurrent bool
	attnNorm, attnPostNorm *gguf.Tensor
	ffnGate, ffnUp, ffnDown *gguf.Tensor
	attnQ, attnK, attnV, attnOut, attnQNorm, attnKNorm *gguf.Tensor
	wqkv, wqkvGate                 *gguf.Tensor
	conv1d                         *gguf.Tensor
	ssmDt, ssmA, ssmBeta, ssmAlpha *gguf.Tensor
	ssmNorm, ssmOut                *gguf.Tensor
}

// qwen35State is the mutable per-context state for a Qwen3.5 model.
type qwen35State struct {
	params qwen35Params
	layers []qwen35Layer
	convState [][]float32 // per layer: [DConv-1][ConvChannels]
	ssmState  [][]float32 // per layer: [HV][SV][SV] transposed (row j = column j of S)
}

func newQwen35State(m *Model, nCtx int) (*qwen35State, error) {
	pre := "qwen35."
	geti := func(key string, def int) int {
		if v, ok := m.GGUF.Metadata[pre+key]; ok {
			return int(v.AsInt())
		}
		return def
	}
	q := qwen35Params{
		DConv:            geti("ssm.conv_kernel", 4),
		DInner:           geti("ssm.inner_size", 2048),
		DState:           geti("ssm.state_size", 128),
		DtRank:           geti("ssm.time_step_rank", 16),
		NGroup:           geti("ssm.group_count", 16),
		FullAttnInterval: geti("full_attention_interval", 4),
		RopeDim:          geti("rope.dimension_count", m.P.HeadDim),
	}
	q.KeyDim = q.DState * q.NGroup
	q.ValueDim = q.DInner
	q.ConvChannels = q.DInner + 2*q.NGroup*q.DState
	q.SV = q.DState
	q.HV = q.DtRank

	secs := m.GGUF.Metadata[pre+"rope.dimension_sections"].AsIntArray()
	for i := 0; i < 4 && i < len(secs); i++ {
		q.RopeSections[i] = int(secs[i])
	}

	st := &qwen35State{
		params:    q,
		layers:    make([]qwen35Layer, m.P.NLayers),
		convState: make([][]float32, m.P.NLayers),
		ssmState:  make([][]float32, m.P.NLayers),
	}
	for i := 0; i < m.P.NLayers; i++ {
		name := "blk." + itoa(i) + "."
		rec := q.isRecr(i)
		l := qwen35Layer{
			recurrent:    rec,
			attnNorm:     m.GGUF.Tensors[name+"attn_norm.weight"],
			attnPostNorm: m.GGUF.Tensors[name+"post_attention_norm.weight"],
			ffnGate:      m.GGUF.Tensors[name+"ffn_gate.weight"],
			ffnUp:        m.GGUF.Tensors[name+"ffn_up.weight"],
			ffnDown:      m.GGUF.Tensors[name+"ffn_down.weight"],
		}
		if rec {
			l.wqkv      = m.GGUF.Tensors[name+"attn_qkv.weight"]
			l.wqkvGate  = m.GGUF.Tensors[name+"attn_gate.weight"]
			l.conv1d    = m.GGUF.Tensors[name+"ssm_conv1d.weight"]
			l.ssmDt     = m.GGUF.Tensors[name+"ssm_dt.bias"]
			l.ssmA      = m.GGUF.Tensors[name+"ssm_a"]
			l.ssmBeta   = m.GGUF.Tensors[name+"ssm_beta.weight"]
			l.ssmAlpha  = m.GGUF.Tensors[name+"ssm_alpha.weight"]
			l.ssmNorm   = m.GGUF.Tensors[name+"ssm_norm.weight"]
			l.ssmOut    = m.GGUF.Tensors[name+"ssm_out.weight"]
		} else {
			l.attnQ     = m.GGUF.Tensors[name+"attn_q.weight"]
			l.attnK     = m.GGUF.Tensors[name+"attn_k.weight"]
			l.attnV     = m.GGUF.Tensors[name+"attn_v.weight"]
			l.attnOut   = m.GGUF.Tensors[name+"attn_output.weight"]
			l.attnQNorm = m.GGUF.Tensors[name+"attn_q_norm.weight"]
			l.attnKNorm = m.GGUF.Tensors[name+"attn_k_norm.weight"]
		}
		st.layers[i] = l
		if rec {
			st.convState[i] = make([]float32, (q.DConv-1)*q.ConvChannels)
			st.ssmState[i] = make([]float32, q.HV*q.SV*q.SV)
		}
	}
	return st, nil
}

func itoa(i int) string {
	if i == 0 {
		return "0"
	}
	var b [12]byte
	n := len(b)
	for i > 0 {
		n--
		b[n] = byte('0' + i%10)
		i /= 10
	}
	return string(b[n:])
}

func headDim(p Params) int {
	if p.HeadDim > 0 {
		return p.HeadDim
	}
	if p.NHead > 0 {
		return p.NEmb / p.NHead
	}
	return 0
}

// evalQwen35 runs the forward pass for a batch of tokens.
func (st *qwen35State) evalQwen35(c *Context, tokens []int, logits []float32) {
	m := c.Model
	p := m.P
	nEmb := p.NEmb
	seq := len(tokens)
	if seq <= 0 {
		return
	}
	pos0 := c.pos
	nHead := p.NHead
	nHeadKV := p.NHeadKV
	hd := headDim(p)
	nEmbKV := nHeadKV * hd
	threads := m.threads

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

	normW := make([]float32, nEmb)
	out := make([]float32, seq*nEmb)

	for li := 0; li < p.NLayers; li++ {
		layer := &st.layers[li]
		if err := gguf.DequantRow(layer.attnNorm, 0, normW); err != nil {
			panic(err)
		}
		xn := make([]float32, seq*nEmb)
		copy(xn, x)
		for t := 0; t < seq; t++ {
			rmsNorm(xn[t*nEmb:t*nEmb+nEmb], normW, p.Eps)
		}

		if layer.recurrent {
			st.evalLinearLayer(c, li, xn, seq, nEmb, threads, out)
		} else {
			st.evalFullAttnLayer(c, li, xn, seq, pos0, nEmb, nHead, nHeadKV, hd, nEmbKV, threads, out)
		}

		for t := 0; t < seq; t++ {
			for d := 0; d < nEmb; d++ {
				x[t*nEmb+d] += out[t*nEmb+d]
			}
		}

		if err := gguf.DequantRow(layer.attnPostNorm, 0, normW); err != nil {
			panic(err)
		}
		xn2 := make([]float32, seq*nEmb)
		copy(xn2, x)
		for t := 0; t < seq; t++ {
			rmsNorm(xn2[t*nEmb:t*nEmb+nEmb], normW, p.Eps)
		}
		st.evalFFN(layer, xn2, seq, nEmb, threads, out)
		for t := 0; t < seq; t++ {
			for d := 0; d < nEmb; d++ {
				x[t*nEmb+d] += out[t*nEmb+d]
			}
		}
	}

	outNormW := make([]float32, nEmb)
	if err := gguf.DequantRow(m.OutNorm, 0, outNormW); err != nil {
		panic(err)
	}
	last := make([]float32, nEmb)
	copy(last, x[(seq-1)*nEmb:seq*nEmb])
	rmsNorm(last, outNormW, p.Eps)
	outW := m.OutW
	if outW == nil {
		outW = m.TokEmb
	}
	matVec(last, outW, p.VocabSize, logits, threads)

	c.pos += seq
}

func (st *qwen35State) evalFFN(layer *qwen35Layer, xn []float32, seq, nEmb int, threads int, out []float32) {
	nFF := int(layer.ffnGate.Shape[1])
	gate := make([]float32, seq*nFF)
	up := make([]float32, seq*nFF)
	down := make([]float32, seq*nEmb)
	matMulBatched(xn, seq, nEmb, layer.ffnGate, nFF, gate, threads)
	matMulBatched(xn, seq, nEmb, layer.ffnUp, nFF, up, threads)
	for t := 0; t < seq; t++ {
		for d := 0; d < nFF; d++ {
			gate[t*nFF+d] *= silu(up[t*nFF+d])
		}
	}
	matMulBatched(gate, seq, nFF, layer.ffnDown, nEmb, down, threads)
	copy(out, down)
}

// evalFullAttnLayer processes a full-attention block.
func (st *qwen35State) evalFullAttnLayer(c *Context, li int, xn []float32, seq, pos0, nEmb, nHead, nHeadKV, hd, nEmbKV int, threads int, out []float32) {
	p := c.Model.P
	layer := &st.layers[li]

	// QG = attn_q @ xn: [nHead*2*hd, seq]; K,V separate: [nHeadKV*hd, seq]
	qg := make([]float32, seq*nHead*2*hd)
	matMulBatched(xn, seq, nEmb, layer.attnQ, nHead*2*hd, qg, threads)
	kBuf := make([]float32, seq*nHeadKV*hd)
	matMulBatched(xn, seq, nEmb, layer.attnK, nHeadKV*hd, kBuf, threads)
	vBuf := make([]float32, seq*nHeadKV*hd)
	matMulBatched(xn, seq, nEmb, layer.attnV, nHeadKV*hd, vBuf, threads)

	qBuf := make([]float32, seq*nHead*hd)
	gateBuf := make([]float32, seq*nHead*hd)
	for t := 0; t < seq; t++ {
		base := t * nHead * 2 * hd
		for h := 0; h < nHead; h++ {
			copy(qBuf[t*nHead*hd+h*hd:t*nHead*hd+h*hd+hd], qg[base+h*2*hd:base+h*2*hd+hd])
			copy(gateBuf[t*nHead*hd+h*hd:t*nHead*hd+h*hd+hd], qg[base+h*2*hd+hd:base+h*2*hd+2*hd])
		}
	}

	qNormW := make([]float32, hd)
	kNormW := make([]float32, hd)
	if err := gguf.DequantRow(layer.attnQNorm, 0, qNormW); err != nil {
		panic(err)
	}
	if err := gguf.DequantRow(layer.attnKNorm, 0, kNormW); err != nil {
		panic(err)
	}

	for t := 0; t < seq; t++ {
		pos := pos0 + t
		for h := 0; h < nHead; h++ {
			s := qBuf[t*nHead*hd+h*hd : t*nHead*hd+h*hd+hd]
			st.imrope(s, pos, p.RopeFreqBase)
			rmsNorm(s, qNormW, p.Eps)
		}
		for h := 0; h < nHeadKV; h++ {
			s := kBuf[t*nHeadKV*hd+h*hd : t*nHeadKV*hd+h*hd+hd]
			st.imrope(s, pos, p.RopeFreqBase)
			rmsNorm(s, kNormW, p.Eps)
		}
		kl := c.kCache[li*c.nCtx*nEmbKV+pos*nEmbKV : li*c.nCtx*nEmbKV+(pos+1)*nEmbKV]
		vl := c.vCache[li*c.nCtx*nEmbKV+pos*nEmbKV : li*c.nCtx*nEmbKV+(pos+1)*nEmbKV]
		copy(kl, kBuf[t*nHeadKV*hd:(t+1)*nHeadKV*hd])
		copy(vl, vBuf[t*nHeadKV*hd:(t+1)*nHeadKV*hd])
	}

	invSqrt := float32(1.0 / math.Sqrt(float64(hd)))
	attnBuf := make([]float32, seq*nHead*hd)
	for h := 0; h < nHead; h++ {
		kvHead := h % nHeadKV
		for t := 0; t < seq; t++ {
			upper := pos0 + t
			sc := make([]float32, upper+1)
			qS := qBuf[t*nHead*hd+h*hd : t*nHead*hd+h*hd+hd]
			for pp := 0; pp <= upper; pp++ {
				kl := c.kCache[li*c.nCtx*nEmbKV+pp*nEmbKV+kvHead*hd : li*c.nCtx*nEmbKV+pp*nEmbKV+(kvHead+1)*hd]
				acc := float32(0)
				for d := 0; d < hd; d++ {
					acc += qS[d] * kl[d]
				}
				sc[pp] = acc * invSqrt
			}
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
			oBase := t*nHead*hd + h*hd
			for d := 0; d < hd; d++ {
				acc := float32(0)
				for pp := 0; pp <= upper; pp++ {
					vl := c.vCache[li*c.nCtx*nEmbKV+pp*nEmbKV+kvHead*hd+d]
					acc += sc[pp] * invSum * vl
				}
				g := gateBuf[t*nHead*hd+h*hd+d]
				attnBuf[oBase+d] = acc * (1 / (1 + float32(math.Exp(float64(-g)))))
			}
		}
	}

	proj := make([]float32, seq*nEmb)
	matMulBatched(attnBuf, seq, nHead*hd, layer.attnOut, nEmb, proj, threads)
	copy(out, proj)
}

// imrope applies text-only interleaved MRoPE to a head slice.
func (st *qwen35State) imrope(x []float32, pos int, freqBase float32) {
	q := &st.params
	ropeDim := q.RopeDim
	thetaScale := float32(math.Pow(float64(freqBase), -2.0/float64(ropeDim)))
	sectDims := q.RopeSections[0] + q.RopeSections[1] + q.RopeSections[2] + q.RopeSections[3]
	thetaT := float32(pos)
	thetaH := float32(0)
	thetaW := float32(0)
	thetaE := float32(0)
	for i0 := 0; i0 < ropeDim; i0 += 2 {
		sector := (i0 / 2) % sectDims
		var theta float32
		switch {
		case sector%3 == 1 && sector < 3*q.RopeSections[1]:
			theta = thetaH
		case sector%3 == 2 && sector < 3*q.RopeSections[2]:
			theta = thetaW
		case sector%3 == 0 && sector < 3*q.RopeSections[0]:
			theta = thetaT
		default:
			theta = thetaE
		}
		c := float32(math.Cos(float64(theta)))
		s := float32(math.Sin(float64(theta)))
		a := x[i0]
		b := x[i0+1]
		x[i0] = a*c - b*s
		x[i0+1] = a*s + b*c
		thetaT *= thetaScale
		thetaH *= thetaScale
		thetaW *= thetaScale
		thetaE *= thetaScale
	}
}

// evalLinearLayer processes a recurrent gated-delta-net block.
func (st *qwen35State) evalLinearLayer(c *Context, li int, xn []float32, seq, nEmb int, threads int, out []float32) {
	p := c.Model.P
	q := &st.params
	layer := &st.layers[li]

	qkvMixed := make([]float32, seq*q.ConvChannels)
	matMulBatched(xn, seq, nEmb, layer.wqkv, q.ConvChannels, qkvMixed, threads)
	z := make([]float32, seq*q.ValueDim)
	matMulBatched(xn, seq, nEmb, layer.wqkvGate, q.ValueDim, z, threads)

	beta := make([]float32, seq*q.HV)
	alpha := make([]float32, seq*q.HV)
	matMulBatched(xn, seq, nEmb, layer.ssmBeta, q.HV, beta, threads)
	matMulBatched(xn, seq, nEmb, layer.ssmAlpha, q.HV, alpha, threads)

	dtW := make([]float32, q.HV)
	if err := gguf.DequantRow(layer.ssmDt, 0, dtW); err != nil {
		panic(err)
	}
	aW := make([]float32, q.HV)
	if err := gguf.DequantRow(layer.ssmA, 0, aW); err != nil {
		panic(err)
	}

	convW := make([]float32, q.ConvChannels*q.DConv)
	for ch := 0; ch < q.ConvChannels; ch++ {
		if err := gguf.DequantRow(layer.conv1d, ch, convW[ch*q.DConv:ch*q.DConv+q.DConv]); err != nil {
			panic(err)
		}
	}

	gate := make([]float32, seq*q.HV)
	for t := 0; t < seq; t++ {
		for h := 0; h < q.HV; h++ {
			av := alpha[t*q.HV+h] + dtW[h]
			sp := float32(math.Log(1 + math.Exp(float64(av))))
			gate[t*q.HV+h] = sp * aW[h]
		}
	}

	convOut := make([]float32, seq*q.ConvChannels)
	convInput := make([]float32, (q.DConv-1+seq)*q.ConvChannels)
	st.buildConvInput(layer, qkvMixed, seq, convInput)
	st.ssmConv(convInput, seq, convW, convOut)
	for i := range convOut {
		convOut[i] = silu(convOut[i])
	}

	sv := q.SV
	hv := q.HV
	state := st.ssmState[li]

	attnOut := make([]float32, seq*q.ValueDim)
	for t := 0; t < seq; t++ {
		for h := 0; h < hv; h++ {
			qOff := t*q.ConvChannels + h*sv
			baseQ := convOut[qOff : qOff+sv]
			kOff := t*q.ConvChannels + q.KeyDim + h*sv
			baseK := convOut[kOff : kOff+sv]
			vOff := t*q.ConvChannels + 2*q.KeyDim + h*sv
			baseV := convOut[vOff : vOff+sv]

			qN := normalizeL2(baseQ, p.Eps)
			kN := normalizeL2(baseK, p.Eps)

			st.gdnStep(state, h, qN, kN, baseV, gate[t*hv+h], beta[t*hv+h], attnOut[t*q.ValueDim+h*sv:])
		}
	}

	ssmNormW := make([]float32, sv)
	if err := gguf.DequantRow(layer.ssmNorm, 0, ssmNormW); err != nil {
		panic(err)
	}
	for t := 0; t < seq; t++ {
		for h := 0; h < hv; h++ {
			off := t*q.ValueDim + h*sv
			seg := attnOut[off : off+sv]
			rmsNorm(seg, ssmNormW, p.Eps)
			for d := 0; d < sv; d++ {
				seg[d] *= silu(z[t*q.ValueDim+h*sv+d])
			}
		}
	}

	proj := make([]float32, seq*nEmb)
	matMulBatched(attnOut, seq, q.ValueDim, layer.ssmOut, nEmb, proj, threads)
	copy(out, proj)
}

// gdnStep performs one delta-rule recurrence step.
func (st *qwen35State) gdnStep(state []float32, h int, qN, kN, vN []float32, gate, beta float32, attnOut []float32) {
	sv := st.params.SV
	head := state[h*sv*sv : (h+1)*sv*sv]
	decay := float32(math.Exp(float64(gate)))
	for j := 0; j < sv; j++ {
		row := head[j*sv : j*sv+sv]
		for i := 0; i < sv; i++ {
			row[i] *= decay
		}
	}
	delta := make([]float32, sv)
	for j := 0; j < sv; j++ {
		row := head[j*sv : j*sv+sv]
		sum := float32(0)
		for i := 0; i < sv; i++ {
			sum += row[i] * kN[i]
		}
		delta[j] = (vN[j] - sum) * beta
	}
	for j := 0; j < sv; j++ {
		row := head[j*sv : j*sv+sv]
		dj := delta[j]
		for i := 0; i < sv; i++ {
			row[i] += kN[i] * dj
		}
	}
	scale := float32(1.0 / math.Sqrt(float64(sv)))
	for j := 0; j < sv; j++ {
		row := head[j*sv : j*sv+sv]
		sum := float32(0)
		for i := 0; i < sv; i++ {
			sum += row[i] * qN[i]
		}
		attnOut[j] = sum * scale
	}
}

func normalizeL2(v []float32, eps float32) []float32 {
	out := make([]float32, len(v))
	sum := float32(0)
	for i := range v {
		sum += v[i] * v[i]
	}
	inv := 1.0 / float32(math.Sqrt(float64(sum+eps)))
	for i := range v {
		out[i] = v[i] * inv
	}
	return out
}

func (st *qwen35State) buildConvInput(layer *qwen35Layer, qkvMixed []float32, seq int, convInput []float32) {
	q := &st.params
	cs := q.ConvChannels
	state := st.convState[layerIndex(st, layer)]
	for r := 0; r < q.DConv-1; r++ {
		copy(convInput[r*cs:(r+1)*cs], state[r*cs:(r+1)*cs])
	}
	for t := 0; t < seq; t++ {
		copy(convInput[(q.DConv-1+t)*cs:(q.DConv+t)*cs], qkvMixed[t*cs:(t+1)*cs])
	}
	for r := 0; r < q.DConv-1; r++ {
		copy(state[r*cs:(r+1)*cs], convInput[(seq+r)*cs:(seq+r+1)*cs])
	}
}

func (st *qwen35State) ssmConv(convInput []float32, seq int, convW []float32, convOut []float32) {
	q := &st.params
	cs := q.ConvChannels
	dc := q.DConv
	for t := 0; t < seq; t++ {
		for ch := 0; ch < cs; ch++ {
			sum := float32(0)
			for i0 := 0; i0 < dc; i0++ {
				sum += convInput[(i0+t)*cs+ch] * convW[ch*dc+i0]
			}
			convOut[t*cs+ch] = sum
		}
	}
}

// layerIndex returns the layer index of a given layer pointer.
func layerIndex(st *qwen35State, layer *qwen35Layer) int {
	for i := range st.layers {
		if &st.layers[i] == layer {
			return i
		}
	}
	return 0
}
