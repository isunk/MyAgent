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
	// DataDir is the runtime data directory (models, memory, kb, sessions).
	DataDir string `json:"data_dir"`
	// Model is the GGUF model path or the name of a registered model.
	Model string `json:"model"`
	// ListenAddr is the HTTP API bind address.
	ListenAddr string `json:"listen_addr"`
	// ContextSize is the KV cache length in tokens.
	ContextSize int `json:"context_size"`
	// Threads sets the number of inference worker threads (0 = auto).
	Threads int `json:"threads"`
	// Temperature is the default sampling temperature.
	Temperature float32 `json:"temperature"`
	// TopP is the default nucleus sampling probability.
	TopP float32 `json:"top_p"`
	// TopK is the default top-k sampling value.
	TopK int `json:"top_k"`
	// MaxTokens is the default maximum generated tokens.
	MaxTokens int `json:"max_tokens"`
	// Workspace is the directory the agent may search/read for tools.
	Workspace string `json:"workspace"`
	// RAGEnabled toggles knowledge-base retrieval for the agent.
	RAGEnabled bool `json:"rag_enabled"`
	// MemoryEnabled toggles long-term memory.
	MemoryEnabled bool `json:"memory_enabled"`
	// ToolsEnabled toggles tool calling.
	ToolsEnabled bool `json:"tools_enabled"`
	// AllowDownload toggles model download.
	AllowDownload bool `json:"allow_download"`
	// WebUI toggles serving the embedded frontend.
	WebUI bool `json:"web_ui"`
}

// Default returns the default configuration.
func Default() Config {
	return Config{
		DataDir:       "data",
		Model:         "",
		ListenAddr:    "127.0.0.1:11434",
		ContextSize:   2048,
		Threads:       0,
		Temperature:   0.7,
		TopP:          0.9,
		TopK:          40,
		MaxTokens:     512,
		Workspace:     ".",
		RAGEnabled:    true,
		MemoryEnabled: true,
		ToolsEnabled:  true,
		AllowDownload: true,
		WebUI:         true,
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

// ResolveModel returns the model path. If Model is relative and not an existing
// file, it is resolved against the data models directory.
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
