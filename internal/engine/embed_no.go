//go:build !llama_embed

package engine

// embeddedModelBytes reports that no GGUF was compiled into the binary. The
// from the configured path or from `--model`.
func embeddedModelBytes() ([]byte, string, error) {
	return nil, "", nil
}

// hasEmbeddedModel reports whether a model was compiled in (always false here).
func hasEmbeddedModel() bool {
	return false
}
