//go:build llama

package config

// DefaultEngine is the inference backend used when the config does not name
// one. With the `llama` build tag the in-process llama.cpp backend is
// available and is the default; it needs no Python at runtime.
const DefaultEngine = "llama"
