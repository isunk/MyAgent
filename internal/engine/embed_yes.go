//go:build llama && llama_embed

package engine

import "embed"

// modelFS holds the GGUF compiled into the binary. The build scripts stage the
// model at internal/engine/models/ before compiling with `-tags llama_embed`;
// without a model file there the embed build fails with a clear "no matching
// files" error.
//
//go:embed models/*.gguf
var modelFS embed.FS

// embeddedModelBytes returns the first (lexicographically) GGUF embedded by
// `-tags llama_embed`, or (nil, "", nil) if none was compiled in.
func embeddedModelBytes() ([]byte, string, error) {
	entries, err := modelFS.ReadDir("models")
	if err != nil {
		return nil, "", err
	}
	if len(entries) == 0 {
		return nil, "", nil
	}
	name := entries[0].Name()
	b, err := modelFS.ReadFile("models/" + name)
	if err != nil {
		return nil, "", err
	}
	return b, name, nil
}

// hasEmbeddedModel reports whether a model was compiled into the binary.
func hasEmbeddedModel() bool {
	entries, err := modelFS.ReadDir("models")
	return err == nil && len(entries) > 0
}
