// Package agent wires the chat session and knowledge base into the reply loop.
// The agent is deliberately minimal: it retrieves relevant chunks, injects them
// into the prompt and streams the model reply. Tool calling and long-term
// memory are out of scope.
package agent

import (
	"context"
	"strings"

	"github.com/isunk/MyAgent/internal/chat"
	"github.com/isunk/MyAgent/internal/rag"
)

// Options configures an Agent.
type Options struct {
	// RAGEnabled toggles knowledge-base retrieval.
	RAGEnabled bool
	// TopK is the number of retrieved chunks injected per turn.
	TopK int
	// MaxChunkBytes truncates each injected chunk.
	MaxChunkBytes int
}

// Agent is the chat-and-RAG conversational agent.
type Agent struct {
	Session *chat.Session
	KB      *rag.KB
	Opts    Options
	System  string
}

// New builds an agent around a chat session and an optional knowledge base.
func New(session *chat.Session, kb *rag.KB, opts Options) *Agent {
	if opts.TopK <= 0 {
		opts.TopK = 3
	}
	if opts.MaxChunkBytes <= 0 {
		opts.MaxChunkBytes = 400
	}
	return &Agent{
		Session: session,
		KB:      kb,
		Opts:    opts,
		System:  defaultSystem(),
	}
}

// SetSystem replaces the base system prompt.
func (a *Agent) SetSystem(system string) {
	a.System = system
	a.Session.SetSystem(system)
}

// Reply handles a user turn. When RAG is enabled and the knowledge base holds
// chunks, retrieved excerpts are appended to the prompt. emit receives the
// finished reply once.
func (a *Agent) Reply(ctx context.Context, userMsg string, emit func(delta string)) (string, error) {
	a.Session.AddUser(userMsg)
	return a.Session.Generate(ctx, a.retrieve(userMsg), emit)
}

// Reset starts a new conversation.
func (a *Agent) Reset(system string) {
	if system == "" {
		system = defaultSystem()
	}
	a.System = system
	a.Session.Reset(system)
}

// retrieve builds the RAG context block for a user prompt.
func (a *Agent) retrieve(userMsg string) string {
	if !a.Opts.RAGEnabled || a.KB == nil || a.KB.Count() == 0 {
		return ""
	}
	chunks := a.KB.Search(userMsg, a.Opts.TopK)
	if len(chunks) == 0 {
		return ""
	}
	var sb strings.Builder
	sb.WriteString("Ground your answer in the knowledge base excerpts below. " +
		"If they do not contain the answer, say so and answer from your own knowledge.\n\n")
	for i, c := range chunks {
		if i > 0 {
			sb.WriteString("\n")
		}
		sb.WriteString("[KB ")
		sb.WriteString(c.ID)
		sb.WriteString("] ")
		if c.Source != "" {
			sb.WriteString("(" + c.Source + ") ")
		}
		sb.WriteString(truncate(c.Text, a.Opts.MaxChunkBytes))
	}
	return sb.String()
}

func defaultSystem() string {
	return `You are an offline AI assistant running fully locally. Be concise, helpful and accurate. ` +
		`Answer in the language the user writes in.`
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
