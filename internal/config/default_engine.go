//go:build !llama

package config

// DefaultEngine is the inference backend used when the config does not name
// one. Without the `llama` build tag only the Python worker backend exists.
const DefaultEngine = "pyllm"
