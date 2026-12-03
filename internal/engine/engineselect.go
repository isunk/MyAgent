//go:build !llama

package engine

import (
	"fmt"
	"strings"
)

// NewBackend builds the configured inference backend. Without the `llama`
// build tag only the Python worker backend is available.
func NewBackend(name string, ll LlamaConfig, py PyLLMConfig) (Engine, error) {
	switch strings.ToLower(name) {
	case "pyllm", "":
		return NewPyLLM(py)
	default:
		return nil, fmt.Errorf("unknown engine %q (supported: pyllm; llama requires -tags llama)", name)
	}
}
