//go:build llama && !llama_embed

package engine

// embeddedModelBytes reports that no GGUF was compiled into the binary. The
// default `-tags llama` build loads the model from the configured path.
func embeddedModelBytes() ([]byte, string, error) {
	return nil, "", nil
}

// hasEmbeddedModel reports whether a model was compiled in (always false here).
func hasEmbeddedModel() bool {
	return false
}
