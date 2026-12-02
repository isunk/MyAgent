package llm

import (
	"encoding/binary"
	"math"
	"strings"

	"github.com/isunk/MyAgent/internal/gguf"
)

// ggufBuilder assembles a minimal GGUF file for tests (metadata only, no tensors).
type ggufBuilder struct {
	kv []byte
	n  uint64
}

func newBuilder() *ggufBuilder { return &ggufBuilder{} }

func (b *ggufBuilder) addString(key, val string) {
	b.addKey(key)
	b.u32(8)
	b.str(val)
}

func (b *ggufBuilder) addU32(key string, val uint32) {
	b.addKey(key)
	b.u32(4)
	b.u32(val)
}

func (b *ggufBuilder) addBool(key string, val bool) {
	b.addKey(key)
	b.u32(7)
	var v byte
	if val {
		v = 1
	}
	b.kv = append(b.kv, v)
}

func (b *ggufBuilder) addStringArray(key string, vals []string) {
	b.addKey(key)
	b.u32(9)
	b.u32(8)
	b.u64(uint64(len(vals)))
	for _, v := range vals {
		b.str(v)
	}
}

func (b *ggufBuilder) addInt32Array(key string, vals []int32) {
	b.addKey(key)
	b.u32(9)
	b.u32(5)
	b.u64(uint64(len(vals)))
	for _, v := range vals {
		b.i32(v)
	}
}

func (b *ggufBuilder) addFloat32Array(key string, vals []float32) {
	b.addKey(key)
	b.u32(9)
	b.u32(6)
	b.u64(uint64(len(vals)))
	for _, v := range vals {
		b.f32(v)
	}
}

func (b *ggufBuilder) addKey(key string) {
	b.u64(uint64(len(key)))
	b.kv = append(b.kv, key...)
	b.n++
}

func (b *ggufBuilder) u32(v uint32) {
	var t [4]byte
	binary.LittleEndian.PutUint32(t[:], v)
	b.kv = append(b.kv, t[:]...)
}
func (b *ggufBuilder) i32(v int32) {
	var t [4]byte
	binary.LittleEndian.PutUint32(t[:], uint32(v))
	b.kv = append(b.kv, t[:]...)
}
func (b *ggufBuilder) u64(v uint64) {
	var t [8]byte
	binary.LittleEndian.PutUint64(t[:], v)
	b.kv = append(b.kv, t[:]...)
}
func (b *ggufBuilder) f32(v float32) { b.u32(math.Float32bits(v)) }
func (b *ggufBuilder) str(s string) {
	b.u64(uint64(len(s)))
	b.kv = append(b.kv, s...)
}

func (b *ggufBuilder) build() []byte {
	var out []byte
	out = append(out, 0x47, 0x47, 0x55, 0x46) // "GGUF"
	var t4 [4]byte
	var t8 [8]byte
	binary.LittleEndian.PutUint32(t4[:], 3)
	out = append(out, t4[:]...)
	binary.LittleEndian.PutUint64(t8[:], 0) // tensor count
	out = append(out, t8[:]...)
	binary.LittleEndian.PutUint64(t8[:], b.n)
	out = append(out, t8[:]...)
	out = append(out, b.kv...)
	return out
}

// buildTestTokenizer creates a byte-level BPE tokenizer GGUF (metadata only).
// The vocabulary contains byte tokens plus the given extra token strings and
// merges (each merge is "left right" using byte-encoded forms).
func buildTestTokenizer(tokens []string, merges []string) []byte {
	b := newBuilder()
	b.addString("general.architecture", "qwen2")
	b.addString("tokenizer.ggml.model", "gpt2")
	b.addString("tokenizer.ggml.pre", "qwen2")
	b.addStringArray("tokenizer.ggml.tokens", tokens)
	scores := make([]float32, len(tokens))
	b.addFloat32Array("tokenizer.ggml.scores", scores)
	b.addStringArray("tokenizer.ggml.merges", merges)
	b.addString("tokenizer.ggml.bos_token_id", "151643")
	b.addString("tokenizer.ggml.eos_token_id", "151645")
	return b.build()
}

// byteTokens builds the 256 single-byte byte-encoded token strings.
func byteTokens() []string {
	out := make([]string, 256)
	for i := 0; i < 256; i++ {
		out[i] = byteEncode(string([]byte{byte(i)}))
	}
	return out
}

// testTokenizer builds a tokenizer from a generated GGUF.
func testTokenizer(tokens []string, merges []string) (*Tokenizer, error) {
	data := buildTestTokenizer(tokens, merges)
	m, err := gguf.Parse(data, int64(len(data)))
	if err != nil {
		return nil, err
	}
	return NewTokenizer(m)
}

func hasToken(tokens []string, s string) bool {
	for _, tok := range tokens {
		if tok == s {
			return true
		}
	}
	return false
}

func addMergedWords(base []string, words []string) ([]string, []string) {
	tokens := append([]string{}, base...)
	merges := []string{}
	for _, w := range words {
		enc := byteEncode(w)
		if !hasToken(tokens, enc) {
			tokens = append(tokens, enc)
		}
		// create merges that build the word from single-byte tokens
		var prev string
		for _, r := range enc {
			s := string(r)
			if prev == "" {
				prev = s
				continue
			}
			merged := prev + s
			merges = append(merges, prev+" "+s)
			prev = merged
		}
	}
	return tokens, merges
}

func roundTrip(t *Tokenizer, text string) string {
	ids := t.Encode(text)
	return t.Decode(ids)
}

var _ = strings.TrimSpace
