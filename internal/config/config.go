// Package config loads and manages agent runtime configuration.
package config

import (
	"encoding/json"
	"os"
	"path/filepath"
)

// Config is the agent runtime configuration, loaded from a JSON file or built
// from defaults. Paths may be absolute or relative to the data directory.
type Config struct {
	// DataDir is the runtime data directory (models, kb).
	DataDir string `json:"data_dir"`
	// ListenAddr is the HTTP API bind address.
	ListenAddr string `json:"listen_addr"`
	// Engine selects the inference backend: asmllm or pyllm.
	Engine string `json:"engine"`
	// EngineBinary is the inference command (asm-llm path or python path).
	EngineBinary string `json:"engine_binary"`
	// Model is the weight path (.gguf for pyllm).
	Model string `json:"model"`
	// ModelExplicit records that Model came from the `--model` flag, so it
	// overrides the built-in model. Never persisted to JSON.
	ModelExplicit bool `json:"-"`
	// ExtraDirs are prepended to PYTHONPATH so an isolated interpreter
	// install can be selected without touching the system environment.
	ExtraDirs []string `json:"extra_dirs"`
	// ContextSize is the prompt/context budget in tokens.
	ContextSize int `json:"context_size"`
	// Threads is the inference worker thread count (0 = engine default).
	Threads int `json:"threads"`
	// MaxTokens is the maximum generated tokens per turn.
	MaxTokens int `json:"max_tokens"`
	// Temperature is the sampling temperature (0 = greedy).
	Temperature float32 `json:"temperature"`
	// RAGEnabled toggles knowledge-base retrieval.
	RAGEnabled bool `json:"rag_enabled"`
	// RAGTopK is the number of chunks injected per turn.
	RAGTopK int `json:"rag_top_k"`
}

// Default returns the default configuration.
func Default() Config {
	return Config{
		DataDir:      "data",
		ListenAddr:   "127.0.0.1:11434",
		Engine:       DefaultEngine,
		EngineBinary: "python3",
		Model:        "",
		ContextSize:  1024,
		Threads:      2,
		MaxTokens:    256,
		Temperature:  0,
		RAGEnabled:   true,
		RAGTopK:      3,
	}
}

// Load reads a JSON config file, falling back to defaults.
func Load(path string) (Config, error) {
	cfg := Default()
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return cfg, nil
		}
		return cfg, err
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return cfg, err
	}
	return cfg, nil
}

// Save writes the config as JSON.
func (c Config) Save(path string) error {
	data, err := json.MarshalIndent(c, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

// AbsDataDir returns the absolute data directory.
func (c Config) AbsDataDir() string {
	if filepath.IsAbs(c.DataDir) {
		return c.DataDir
	}
	abs, err := filepath.Abs(c.DataDir)
	if err != nil {
		return c.DataDir
	}
	return abs
}

// ResolveModel returns the weight path. If Model is relative and not an
// existing file, it is resolved against the data models directory.
func (c Config) ResolveModel() string {
	if c.Model == "" {
		return ""
	}
	if filepath.IsAbs(c.Model) {
		return c.Model
	}
	if _, err := os.Stat(c.Model); err == nil {
		return c.Model
	}
	return filepath.Join(c.AbsDataDir(), "models", c.Model)
}

// KBPath returns the knowledge base storage path.
func (c Config) KBPath() string {
	return filepath.Join(c.AbsDataDir(), "kb", "kb.json")
}
