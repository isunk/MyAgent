// Package engine abstracts the external LLM inference backend. The agent keeps
// chat history and RAG context and delegates prompt completion to a pluggable
// engine, so the agent itself carries no model weights.
package engine

import "context"

// Engine is an external LLM inference backend.
type Engine interface {
	// Generate completes a fully rendered prompt and returns the assistant
	// text. The prompt is already formatted with the model chat template.
	Generate(ctx context.Context, prompt string, maxTokens int) (string, error)
	// Describe returns a short human-readable backend description.
	Describe() string
	// Close releases the backend.
	Close() error
}

// Starter is implemented by engines that must warm up before serving turns.
// Engines that run synchronously need nothing here.
type Starter interface {
	Start(ctx context.Context) error
}

// Streamer is implemented by engines that can hand the generated text back
// token by token. Interactive chat uses it to print as the model thinks;
// callers that only need the finished reply use Engine.Generate.
type Streamer interface {
	GenerateStream(ctx context.Context, prompt string, maxTokens int,
		onDelta func(piece string)) (string, error)
}
