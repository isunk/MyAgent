// Package server exposes the agent over HTTP with an OpenAI-compatible
// chat completions endpoint plus custom management endpoints, and serves the
// embedded web UI.
package server

import (
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/isunk/MyAgent/internal/agent"
	"github.com/isunk/MyAgent/internal/chat"
	"github.com/isunk/MyAgent/internal/config"
	"github.com/isunk/MyAgent/internal/llm"
	"github.com/isunk/MyAgent/internal/memory"
	"github.com/isunk/MyAgent/internal/modelreg"
	"github.com/isunk/MyAgent/internal/rag"
	"github.com/isunk/MyAgent/internal/server/webui"
	"github.com/isunk/MyAgent/internal/tools"
)

// Manager owns the live model and coordinates reloads.
type Manager struct {
	mu    sync.RWMutex
	model *llm.Model
	reg   *modelreg.Registry
	cfg   config.Config
}

// Server is the HTTP handler.
type Server struct {
	cfg   config.Config
	reg   *modelreg.Registry
	mem   *memory.Store
	kb    *rag.KB
	mgr   *Manager
	tools *tools.Registry
	// agent state, guarded by a single mutex (inference is single-threaded)
	mu      sync.Mutex
	session *chat.Session
	agent   *agent.Agent
}

// New creates a server, loading the active model if present.
func New(cfg config.Config, reg *modelreg.Registry, mem *memory.Store, kb *rag.KB) (*Server, error) {
	s := &Server{
		cfg: cfg,
		reg: reg,
		mem: mem,
		kb:  kb,
		mgr: &Manager{reg: reg, cfg: cfg},
	}
	s.tools = tools.NewRegistry(cfg.Workspace, mem, kb)
	if err := s.loadModel(); err != nil {
		log.Printf("warning: no model loaded: %v", err)
	}
	return s, nil
}

func (s *Server) loadModel() error {
	name := s.reg.Active()
	if name == "" {
		name = s.cfg.Model
	}
	if name == "" {
		return fmt.Errorf("no model selected")
	}
	m, ok := s.reg.Get(name)
	if !ok {
		return fmt.Errorf("model %q not registered", name)
	}
	if m.BuiltIn {
		return fmt.Errorf("built-in model support requires an embed build")
	}
	threads := s.cfg.Threads
	model, err := llm.Load(m.Path, threads)
	if err != nil {
		return err
	}
	s.mgr.mu.Lock()
	s.mgr.model = model
	s.mgr.mu.Unlock()
	s.rebuildAgent(model)
	return nil
}

func (s *Server) rebuildAgent(model *llm.Model) {
	sampler := llm.SamplerConfig{
		Temperature: s.cfg.Temperature,
		TopP:        s.cfg.TopP,
		TopK:        s.cfg.TopK,
		Seed:        timeSeed(),
	}
	sess := chat.NewSession(model, s.cfg.ContextSize, sampler, s.cfg.MaxTokens, "")
	opts := agent.Options{
		MaxToolIterations: 6,
		ToolsEnabled:      s.cfg.ToolsEnabled,
		MemoryEnabled:     s.cfg.MemoryEnabled,
		RAGEnabled:        s.cfg.RAGEnabled,
		UseMemoryRecall:   s.cfg.MemoryEnabled,
		UseRAGContext:     s.cfg.RAGEnabled,
	}
	s.mu.Lock()
	s.session = sess
	s.agent = agent.New(sess, s.tools, s.mem, s.kb, opts, "")
	s.mu.Unlock()
}

// Handler returns the root HTTP handler.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/api/health", s.handleHealth)
	mux.HandleFunc("/api/chat", s.handleChat)
	mux.HandleFunc("/v1/chat/completions", s.handleOpenAI)
	mux.HandleFunc("/api/models", s.handleModels)
	mux.HandleFunc("/api/models/download", s.handleModelDownload)
	mux.HandleFunc("/api/models/switch", s.handleModelSwitch)
	mux.HandleFunc("/api/models/catalog", s.handleCatalog)
	mux.HandleFunc("/api/memory", s.handleMemory)
	mux.HandleFunc("/api/kb", s.handleKB)
	mux.HandleFunc("/api/status", s.handleStatus)
	if s.cfg.WebUI {
		mux.Handle("/", s.webHandler())
	}
	return logMiddleware(mux)
}

// ---- HTTP handlers ----

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	s.mgr.mu.RLock()
	has := s.mgr.model != nil
	s.mgr.mu.RUnlock()
	writeJSON(w, 200, map[string]any{"ok": true, "model_loaded": has})
}

func (s *Server) handleStatus(w http.ResponseWriter, r *http.Request) {
	s.mgr.mu.RLock()
	var mname string
	if s.mgr.model != nil {
		mname = string(s.mgr.model.P.Arch)
	}
	s.mgr.mu.RUnlock()
	writeJSON(w, 200, map[string]any{
		"active_model": s.reg.Active(),
		"models":       s.reg.List(),
		"memory_count": s.mem.Count(),
		"kb_count":     s.kb.Count(),
		"arch":         mname,
	})
}

func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Message string `json:"message"`
		Stream  bool   `json:"stream"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, 400, map[string]string{"error": "invalid request"})
		return
	}
	if strings.TrimSpace(req.Message) == "" {
		writeJSON(w, 400, map[string]string{"error": "message is required"})
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.agent == nil {
		writeJSON(w, 503, map[string]string{"error": "no model loaded"})
		return
	}
	if !req.Stream {
		text, err := s.agent.Reply(req.Message, nil)
		if err != nil {
			writeJSON(w, 500, map[string]string{"error": err.Error()})
			return
		}
		writeJSON(w, 200, map[string]any{"reply": text})
		return
	}
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeJSON(w, 500, map[string]string{"error": "streaming unsupported"})
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	_, err := s.agent.Reply(req.Message, func(delta string) {
		b, _ := json.Marshal(map[string]string{"delta": delta})
		fmt.Fprintf(w, "data: %s\n\n", b)
		flusher.Flush()
	})
	if err != nil {
		b, _ := json.Marshal(map[string]string{"error": err.Error()})
		fmt.Fprintf(w, "data: %s\n\n", b)
	}
	fmt.Fprintf(w, "data: [DONE]\n\n")
	flusher.Flush()
}

// OpenAI-compatible chat completions (streaming + non-streaming).
func (s *Server) handleOpenAI(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Model    string          `json:"model"`
		Messages []openAIMessage `json:"messages"`
		Stream   bool            `json:"stream"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, 400, map[string]string{"error": "invalid request"})
		return
	}
	if len(req.Messages) == 0 {
		writeJSON(w, 400, map[string]string{"error": "messages is required"})
		return
	}
	last := req.Messages[len(req.Messages)-1]
	if last.Role != "user" {
		writeJSON(w, 400, map[string]string{"error": "last message must be from user"})
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.agent == nil {
		writeJSON(w, 503, map[string]string{"error": "no model loaded"})
		return
	}

	if !req.Stream {
		text, err := s.agent.Reply(last.Content, nil)
		if err != nil {
			writeJSON(w, 500, map[string]string{"error": err.Error()})
			return
		}
		writeJSON(w, 200, openAIResponse(req.Model, text, false))
		return
	}

	flusher, ok := w.(http.Flusher)
	if !ok {
		writeJSON(w, 500, map[string]string{"error": "streaming unsupported"})
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	_, err := s.agent.Reply(last.Content, func(delta string) {
		chunk := openAIChunk(req.Model, delta)
		b, _ := json.Marshal(chunk)
		fmt.Fprintf(w, "data: %s\n\n", b)
		flusher.Flush()
	})
	if err != nil {
		b, _ := json.Marshal(map[string]any{"error": err.Error()})
		fmt.Fprintf(w, "data: %s\n\n", b)
	}
	fmt.Fprintf(w, "data: [DONE]\n\n")
	flusher.Flush()
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, 200, map[string]any{
		"active": s.reg.Active(),
		"models": s.reg.List(),
	})
}

func (s *Server) handleCatalog(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, 200, map[string]any{"catalog": modelreg.DownloadCatalog()})
}

func (s *Server) handleModelSwitch(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Name string `json:"name"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, 400, map[string]string{"error": "invalid request"})
		return
	}
	if req.Name == "" {
		writeJSON(w, 400, map[string]string{"error": "name is required"})
		return
	}
	if err := s.reg.SetActive(req.Name); err != nil {
		writeJSON(w, 404, map[string]string{"error": err.Error()})
		return
	}
	if err := s.loadModel(); err != nil {
		writeJSON(w, 500, map[string]string{"error": err.Error()})
		return
	}
	writeJSON(w, 200, map[string]any{"active": req.Name})
}

func (s *Server) handleModelDownload(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Name string `json:"name"`
		URL  string `json:"url"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, 400, map[string]string{"error": "invalid request"})
		return
	}
	if req.URL == "" {
		writeJSON(w, 400, map[string]string{"error": "url is required"})
		return
	}
	if !s.cfg.AllowDownload {
		writeJSON(w, 403, map[string]string{"error": "downloads disabled"})
		return
	}
	m, err := s.reg.Download(req.Name, req.URL, nil)
	if err != nil {
		writeJSON(w, 500, map[string]string{"error": err.Error()})
		return
	}
	writeJSON(w, 200, m)
}

func (s *Server) handleMemory(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		writeJSON(w, 200, map[string]any{"memories": s.mem.List(100)})
	case http.MethodPost:
		var req struct {
			Text string   `json:"text"`
			Tags []string `json:"tags"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			writeJSON(w, 400, map[string]string{"error": "invalid request"})
			return
		}
		m, err := s.mem.Add(req.Text, req.Tags)
		if err != nil {
			writeJSON(w, 400, map[string]string{"error": err.Error()})
			return
		}
		writeJSON(w, 200, m)
	default:
		writeJSON(w, 405, map[string]string{"error": "method not allowed"})
	}
}

func (s *Server) handleKB(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		q := r.URL.Query().Get("q")
		writeJSON(w, 200, map[string]any{"results": s.kb.Search(q, 5)})
	case http.MethodPost:
		var req struct {
			Text   string `json:"text"`
			Source string `json:"source"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			writeJSON(w, 400, map[string]string{"error": "invalid request"})
			return
		}
		n, err := s.kb.AddDocument(req.Text, req.Source, 200)
		if err != nil {
			writeJSON(w, 400, map[string]string{"error": err.Error()})
			return
		}
		writeJSON(w, 200, map[string]any{"chunks": n})
	default:
		writeJSON(w, 405, map[string]string{"error": "method not allowed"})
	}
}

// ---- helpers ----

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(v)
}

func logMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		next.ServeHTTP(w, r)
	})
}

func timeSeed() int64 {
	return int64(os.Getpid()) + timeNow()
}

// webHandler serves the embedded frontend, falling back to a minimal index.
func (s *Server) webHandler() http.Handler {
	return webui.Handler()
}

// small indirection for testability
var timeNow = func() int64 { return time.Now().Unix() }

type openAIMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

func openAIResponse(model, text string, done bool) map[string]any {
	return map[string]any{
		"id":      "chatcmpl-local",
		"object":  "chat.completion",
		"model":   model,
		"choices": []map[string]any{{"index": 0, "message": map[string]any{"role": "assistant", "content": text}, "finish_reason": "stop"}},
	}
}

func openAIChunk(model, delta string) map[string]any {
	return map[string]any{
		"id":      "chatcmpl-local",
		"object":  "chat.completion.chunk",
		"model":   model,
		"choices": []map[string]any{{"index": 0, "delta": map[string]any{"content": delta}, "finish_reason": nil}},
	}
}
