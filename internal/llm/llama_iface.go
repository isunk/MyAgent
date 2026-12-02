package llm

// llamaModelI is the set of model-level operations delegated to a native
// (llama.cpp via CGO) engine when available. It is implemented by the
// cgo-backed engine and is nil otherwise.
type llamaModelI interface {
	// Encode tokenizes text to token ids using the native vocabulary.
	Encode(text string) ([]int, error)
	// Decode converts token ids to text using the native vocabulary.
	Decode(tokens []int) string
	// VocabSize returns the native vocabulary size.
	VocabSize() int
	// BosID returns the beginning-of-sentence token id.
	BosID() int
	// EosID returns the end-of-sequence token id.
	EosID() int
	// Close releases native resources.
	Close()
}

// llamaCtxI is the set of per-session inference operations delegated to a
// native (llama.cpp via CGO) context when available.
type llamaCtxI interface {
	// Eval runs a forward pass over tokens, appending to the native KV cache
	// and filling logits with the last token's distribution.
	Eval(tokens []int, logits []float32) error
	// Reset clears the native KV cache and resets the position.
	Reset()
	// Close releases native resources.
	Close()
}
