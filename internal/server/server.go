// Package server exposes the agent over a small OpenAI-compatible HTTP API
// plus knowledge-base management endpoints.
package server

import (
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/isunk/MyAgent/internal/agent"
	"github.com/isunk/MyAgent/internal/chat"
	"github.com/isunk/MyAgent/internal/rag"
)

// API wraps the agent behind the HTTP surface.
type API struct {
	cfg   Config
	mu    sync.Mutex
	agent *agent.Agent
	KB    *rag.KB
	model string
}

// Config carries what the API needs to describe itself.
type Config struct {
	Engine    string
	Model     string
	Context   int
	MaxTokens int
	// EngineStatus reports live backend state for /health.
	EngineStatus func() string
}

// New builds the API around a ready-to-use agent.
func New(cfg Config, a *agent.Agent, kb *rag.KB) *API {
	return &API{cfg: cfg, agent: a, KB: kb, model: cfg.Model}
}

// Handler returns the HTTP handler with all routes registered.
func (api *API) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", api.chatCompletions)
	mux.HandleFunc("GET /v1/models", api.models)
	mux.HandleFunc("POST /v1/chat/reset", api.reset)
	mux.HandleFunc("POST /rag/add", api.ragAdd)
	mux.HandleFunc("POST /rag/search", api.ragSearch)
	mux.HandleFunc("GET /health", api.health)
	return mux
}

type delta struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type choice struct {
	Index        int     `json:"index"`
	Delta        delta   `json:"delta"`
	FinishReason *string `json:"finish_reason"`
}

type chatChunk struct {
	ID      string   `json:"id"`
	Object  string   `json:"object"`
	Model   string   `json:"model"`
	Choices []choice `json:"choices"`
}

type chatRequest struct {
	Messages    []chat.Message `json:"messages"`
	MaxTokens   *int           `json:"max_tokens"`
	Temperature *float32       `json:"temperature"`
}

// chatCompletions streams one assistant turn as server-sent events.
func (api *API) chatCompletions(w http.ResponseWriter, r *http.Request) {
	var req chatRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, 4<<20)).Decode(&req); err != nil {
		httpError(w, http.StatusBadRequest, "invalid request body: "+err.Error())
		return
	}
	prompt := lastUser(req.Messages)
	if strings.TrimSpace(prompt) == "" {
		httpError(w, http.StatusBadRequest, "messages must contain a user message")
		return
	}

	api.mu.Lock()
	defer api.mu.Unlock()

	if sys := firstSystem(req.Messages); sys != "" {
		api.agent.SetSystem(sys)
	}

	start := time.Now()
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	flusher, _ := w.(interface{ Flush() })

	id := "chatcmpl-" + fmt.Sprintf("%d", start.UnixNano())
	model := api.model
	if model == "" {
		model = "offline"
	}
	send := func(text string, finish *string) {
		chunk := chatChunk{ID: id, Object: "chat.completion.chunk", Model: model}
		chunk.Choices = append(chunk.Choices, choice{
			Index: 0,
			Delta: delta{Role: string(chat.RoleAssistant), Content: text},
		})
		if finish != nil {
			chunk.Choices[0].FinishReason = finish
		}
		data, _ := json.Marshal(chunk)
		fmt.Fprintf(w, "data: %s\n\n", data)
		if flusher != nil {
			flusher.Flush()
		}
	}

	send("", nil)
	log.Printf("turn start (model=%s prompt_bytes=%d)", model, len(prompt))
	if _, err := api.agent.Reply(r.Context(), prompt, func(d string) { send(d, nil) }); err != nil {
		log.Printf("reply error: %v", err)
	}
	done := "stop"
	send("", &done)
}

func (api *API) models(w http.ResponseWriter, _ *http.Request) {
	name := api.model
	if name == "" {
		name = "offline"
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data":   []map[string]any{{"id": name, "object": "model", "owned_by": api.cfg.Engine}},
	})
}

func (api *API) reset(w http.ResponseWriter, r *http.Request) {
	var body struct {
		System string `json:"system"`
	}
	_ = json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&body)
	api.mu.Lock()
	api.agent.Reset(body.System)
	api.mu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{"status": "reset"})
}

func (api *API) ragAdd(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Text      string `json:"text"`
		Source    string `json:"source"`
		ChunkSize int    `json:"chunk_size"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 32<<20)).Decode(&body); err != nil {
		httpError(w, http.StatusBadRequest, "invalid request body: "+err.Error())
		return
	}
	if strings.TrimSpace(body.Text) == "" {
		httpError(w, http.StatusBadRequest, "text is required")
		return
	}
	if body.ChunkSize <= 0 {
		body.ChunkSize = 700
	}
	n, err := api.KB.AddDocument(body.Text, body.Source, body.ChunkSize)
	if err != nil {
		httpError(w, http.StatusInternalServerError, "ingest failed: "+err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"chunks_added": n, "chunks_total": api.KB.Count(),
	})
}

func (api *API) ragSearch(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Query string `json:"query"`
		TopK  int    `json:"top_k"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&body); err != nil {
		httpError(w, http.StatusBadRequest, "invalid request body: "+err.Error())
		return
	}
	if body.TopK <= 0 {
		body.TopK = 3
	}
	writeJSON(w, http.StatusOK, map[string]any{"results": api.KB.Search(body.Query, body.TopK)})
}

func (api *API) health(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"status":    "ok",
		"engine":    api.cfg.Engine,
		"model":     api.model,
		"kb_chunks": api.KB.Count(),
		"backend":   api.engineStatus(),
	})
}

func (api *API) engineStatus() string {
	if api.cfg.EngineStatus == nil {
		return ""
	}
	return api.cfg.EngineStatus()
}

func lastUser(msgs []chat.Message) string {
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role == chat.RoleUser {
			return msgs[i].Content
		}
	}
	return ""
}

func firstSystem(msgs []chat.Message) string {
	for _, m := range msgs {
		if m.Role == chat.RoleSystem && strings.TrimSpace(m.Content) != "" {
			return m.Content
		}
	}
	return ""
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		log.Printf("encode response: %v", err)
	}
}

func httpError(w http.ResponseWriter, code int, msg string) {
	writeJSON(w, code, map[string]any{
		"error": map[string]string{"message": msg, "type": "invalid_request_error"},
	})
}
