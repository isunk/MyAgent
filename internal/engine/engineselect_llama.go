//go:build llama

package engine

import (
	"fmt"
	"strings"
)

// NewBackend builds the configured inference backend. With the `llama` build
// tag the in-process llama.cpp backend is available alongside the Python one.
func NewBackend(name string, ll LlamaConfig, py PyLLMConfig) (Engine, error) {
	switch strings.ToLower(name) {
	case "llama":
		return NewLlama(ll)
	case "pyllm", "":
		return NewPyLLM(py)
	default:
		return nil, fmt.Errorf("unknown engine %q (supported: llama, pyllm)", name)
	}
}
