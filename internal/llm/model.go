package llm

import (
	"errors"
	"fmt"

	"github.com/isunk/MyAgent/internal/gguf"
)

var errNoTokenizer = errors.New("llm: no tokenizer found in model")

// Arch identifies the model architecture family.
type Arch string

const (
	ArchQwen2   Arch = "qwen2"
	ArchQwen3   Arch = "qwen3"
	ArchQwen35  Arch = "qwen35"
)

// Params holds resolved model hyperparameters.
type Params struct {
	Arch          Arch
	NLayers       int
	NCtx          int
	NEmb          int
	NFF           int
	NHead         int
	NHeadKV       int
	HeadDim       int
	RopeDim       int
	RopeFreqBase  float32
	RopeFreqScale float32
	Eps           float32
	VocabSize     int
	QKNorm        bool
	TieEmbeddings bool
}

// Model is a loaded GGUF model with resolved hyperparameters and tensors.
type Model struct {
	GGUF    *gguf.Model
	Tok     *Tokenizer
	P       Params
	threads int
	// Path is the source GGUF file path, set by Load.
	Path string
	// ll holds a native (llama.cpp via CGO) model handle when available.
	ll llamaModelI
	// tensors
	TokEmb  *gguf.Tensor
	OutNorm *gguf.Tensor
	OutW    *gguf.Tensor // may be nil when embeddings are tied
	Layers  []*Layer
}

// Layer bundles the tensors for one transformer block.
type Layer struct {
	AttnNorm  *gguf.Tensor
	AttnQ     *gguf.Tensor
	AttnK     *gguf.Tensor
	AttnV     *gguf.Tensor
	AttnOut   *gguf.Tensor
	FFNNorm   *gguf.Tensor
	FFNGate   *gguf.Tensor
	FFNUp     *gguf.Tensor
	FFNDown   *gguf.Tensor
	AttnQNorm *gguf.Tensor // QK-norm (Qwen3)
	AttnKNorm *gguf.Tensor // QK-norm (Qwen3)
}

// Load reads a GGUF file and prepares a Model.
func Load(path string, threads int) (*Model, error) {
	m, err := gguf.ParseFile(path)
	if err != nil {
		return nil, err
	}
	model, err := FromGGUF(m, threads)
	if err != nil {
		return nil, err
	}
	model.Path = path
	// Prefer a native engine when available (cgo build): it provides both a
	// correct forward pass and a matching tokenizer for the architecture.
	if lm, lerr := newLlamaModel(path, threads); lerr == nil && lm != nil {
		model.ll = lm
		if model.Tok != nil {
			model.Tok.ll = lm
		}
	}
	return model, nil
}

// FromGGUF builds a Model from a parsed GGUF.
func FromGGUF(m *gguf.Model, threads int) (*Model, error) {
	archStr := m.Metadata["general.architecture"].AsString()
	var arch Arch
	switch archStr {
	case "qwen2":
		arch = ArchQwen2
	case "qwen3":
		arch = ArchQwen3
	case "qwen35":
		arch = ArchQwen35
	default:
		// fall back to qwen2 naming if present, otherwise error
		if _, ok := m.Metadata["qwen2.block_count"]; ok {
			arch = ArchQwen2
		} else if _, ok := m.Metadata["qwen3.block_count"]; ok {
			arch = ArchQwen3
		} else if _, ok := m.Metadata["qwen35.block_count"]; ok {
			arch = ArchQwen35
		} else {
			return nil, fmt.Errorf("llm: unsupported architecture %q", archStr)
		}
	}

	pre := string(arch) + "."
	geti := func(key string, def int) int {
		if v, ok := m.Metadata[pre+key]; ok {
			return int(v.AsInt())
		}
		return def
	}
	getf := func(key string, def float32) float32 {
		if v, ok := m.Metadata[pre+key]; ok {
			return float32(v.AsFloat())
		}
		return def
	}

	// Resolve head dim.
	headDim := geti("attention.key_length", 0)
	if headDim == 0 {
		headDim = geti("attention.value_length", 0)
	}
	nHead := geti("attention.head_count", 0)
	nEmb := geti("embedding_length", 0)
	if headDim == 0 && nHead > 0 {
		headDim = nEmb / nHead
	}

	p := Params{
		Arch:          arch,
		NLayers:       geti("block_count", 0),
		NCtx:          geti("context_length", 2048),
		NEmb:          nEmb,
		NFF:           geti("feed_forward_length", 0),
		NHead:         nHead,
		NHeadKV:       geti("attention.head_count_kv", nHead),
		HeadDim:       headDim,
		RopeDim:       geti("rope.dimension_count", headDim),
		RopeFreqBase:  getf("rope.freq_base", 10000),
		RopeFreqScale: getf("rope.freq_scale", 1.0),
		Eps:           getf("attention.layer_norm_epsilon", 1e-5),
		VocabSize:     geti("vocab_size", 0),
		QKNorm:        m.Metadata[pre+"attention.qk_norm"].AsFloat() != 0,
	}
	if v, ok := m.Metadata[pre+"attention.qk_norm"]; ok {
		p.QKNorm = v.Type == gguf.ValBool && v.Num != 0
	}
	if v, ok := m.Metadata[pre+"tie_word_embeddings"]; ok {
		p.TieEmbeddings = v.Num != 0
	}
	if p.NLayers == 0 || p.NEmb == 0 {
		return nil, errors.New("llm: missing architecture hyperparameters")
	}
	if p.VocabSize == 0 {
		if tok, ok := m.Metadata["tokenizer.ggml.tokens"]; ok && tok.Type == gguf.ValArray {
			p.VocabSize = len(tok.Arr)
		}
	}

	tok, err := NewTokenizer(m)
	if err != nil {
		return nil, err
	}

	model := &Model{
		GGUF:    m,
		Tok:     tok,
		P:       p,
		threads: threads,
	}
	if threads <= 0 {
		model.threads = 1
	}

	model.TokEmb = m.Tensors["token_embd.weight"]
	model.OutNorm = m.Tensors["output_norm.weight"]
	model.OutW = m.Tensors["output.weight"]

	model.Layers = make([]*Layer, p.NLayers)
	for i := 0; i < p.NLayers; i++ {
		name := fmt.Sprintf("blk.%d.", i)
		model.Layers[i] = &Layer{
			AttnNorm:  m.Tensors[name+"attn_norm.weight"],
			AttnQ:     m.Tensors[name+"attn_q.weight"],
			AttnK:     m.Tensors[name+"attn_k.weight"],
			AttnV:     m.Tensors[name+"attn_v.weight"],
			AttnOut:   m.Tensors[name+"attn_output.weight"],
			FFNNorm:   m.Tensors[name+"ffn_norm.weight"],
			FFNGate:   m.Tensors[name+"ffn_gate.weight"],
			FFNUp:     m.Tensors[name+"ffn_up.weight"],
			FFNDown:   m.Tensors[name+"ffn_down.weight"],
			AttnQNorm: m.Tensors[name+"attn_q_norm.weight"],
			AttnKNorm: m.Tensors[name+"attn_k_norm.weight"],
		}
		if model.Layers[i].AttnNorm == nil || model.Layers[i].AttnQ == nil ||
			model.Layers[i].AttnOut == nil || model.Layers[i].FFNNorm == nil ||
			model.Layers[i].FFNGate == nil || model.Layers[i].FFNDown == nil {
			if arch != ArchQwen35 {
				return nil, fmt.Errorf("llm: incomplete block %d in model", i)
			}
		}
	}
	if model.TokEmb == nil {
		return nil, errors.New("llm: missing token embedding")
	}

	return model, nil
}
