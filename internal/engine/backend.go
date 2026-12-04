// Package engine abstracts the external LLM inference backend. The agent keeps
// chat history and RAG context and delegates prompt completion to a pluggable
// engine, so the agent itself carries no model weights.
package engine

// LlamaConfig configures the in-process llama.cpp backend. It is defined here
// (without a build tag) so the engine factory can reference it in every build;
// the CGO implementation lives behind the `llama` build tag.
type LlamaConfig struct {
	// Model is the external GGUF weight path.
	Model string
	// ModelExplicit marks Model as explicitly requested via --model, so it
	// takes priority over the embedded model.
	ModelExplicit bool
	Nctx          int
	NBatch      int
	Threads     int
	Temperature float64
	TopP        float64
	TopK        int
	// Stop sequences end a turn.
	Stop []string
	// Seed for the sampling RNG.
	Seed uint32
}
