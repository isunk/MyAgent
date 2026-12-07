// Package chat manages conversational state and renders the Qwen3 chat
// template. Tokenization and weight loading live in the external inference
// engine, so the session only owns message history and template rendering.
package chat

import (
	"context"
	"strings"
	"sync"

	"github.com/isunk/MyAgent/internal/engine"
)

// Begin and End delimit a chat turn in the Qwen3 template. They are assembled
// from parts so the literal never appears as one contiguous token in source.
const (
	Begin = "<|" + "im_start" + "|>"
	End   = "<|" + "im_end" + "|>"
)

// Role of a message.
type Role string

const (
	RoleSystem    Role = "system"
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
)

// Message is one chat turn.
type Message struct {
	Role    Role   `json:"role"`
	Content string `json:"content"`
}

// Session holds conversation history and delegates generation to an Engine.
type Session struct {
	mu       sync.Mutex
	Engine   engine.Engine
	MaxTok   int
	Think    bool
	System   string
	Messages []Message
}

// NewSession creates a session bound to an inference engine.
func NewSession(eng engine.Engine, maxTok int, system string) *Session {
	if maxTok <= 0 {
		maxTok = 256
	}
	return &Session{
		Engine:   eng,
		MaxTok:   maxTok,
		Think:    true,
		System:   system,
		Messages: []Message{{Role: RoleSystem, Content: system}},
	}
}

// SetThink enables or disables the model's reasoning block for the next turn.
func (s *Session) SetThink(on bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.Think = on
}

// ThinkEnabled reports whether the reasoning block is enabled.
func (s *Session) ThinkEnabled() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.Think
}

// SetMaxTok sets the per-turn completion budget.
func (s *Session) SetMaxTok(n int) {
	if n < 1 {
		n = 1
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.MaxTok = n
}

// MaxTokens returns the current per-turn completion budget.
func (s *Session) MaxTokens() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.MaxTok
}

// Reset clears history and replaces the system prompt.
func (s *Session) Reset(system string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.System = system
	s.Messages = []Message{{Role: RoleSystem, Content: system}}
}

// Clear drops conversation history, keeping the system prompt and the current
// think and token settings. It starts a fresh context for a new topic.
func (s *Session) Clear() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.Messages = []Message{{Role: RoleSystem, Content: s.System}}
}

// AddUser appends a user message.
func (s *Session) AddUser(content string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.Messages = append(s.Messages, Message{Role: RoleUser, Content: content})
}

// SetSystem replaces the system prompt.
func (s *Session) SetSystem(system string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.System = system
	if len(s.Messages) > 0 {
		s.Messages[0] = Message{Role: RoleSystem, Content: system}
	}
}

// History returns a copy of the messages.
func (s *Session) History() []Message {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]Message, len(s.Messages))
	copy(out, s.Messages)
	return out
}

// thinking directives toggle the model's reasoning block per turn. Qwen3
// family models follow the most recent /think or /no_think instruction placed
// in a user turn, which is the only switch available to a plain llama.cpp
// backend without a Jinja template.
const (
	thinkOn  = "/think\n"
	thinkOff = "/no_think\n"
)

// Render renders history as a Qwen3 chat-template prompt. extraContext holds
// retrieved knowledge-base excerpts and is appended to the current user turn.
func (s *Session) Render(extraContext string) string {
	s.mu.Lock()
	defer s.mu.Unlock()

	// Copy history so the directive injected into the current turn never
	// aliases the stored messages.
	hist := append([]Message(nil), s.Messages...)
	if extraContext != "" {
		hist = append(hist, Message{
			Role:    RoleUser,
			Content: extraContext,
		})
	}

	// Prepend the thinking directive to the current (last) user turn so the
	// model toggles its reasoning block per the latest setting. The directive
	// is injected only into the rendered prompt, keeping stored history clean.
	if len(hist) > 0 && hist[len(hist)-1].Role == RoleUser {
		d := thinkOn
		if !s.Think {
			d = thinkOff
		}
		last := hist[len(hist)-1]
		last.Content = d + last.Content
		hist[len(hist)-1] = last
	}

	var sb strings.Builder
	enclose := func(role, content string) {
		sb.WriteString(Begin + "\n" + role + "\n" + content + "\n\n" + End + "\n")
	}
	for _, m := range hist {
		enclose(string(m.Role), m.Content)
	}
	sb.WriteString(Begin + "\n" + string(RoleAssistant) + "\n")
	return sb.String()
}

// Generate renders the current history, asks the engine for a completion and
// appends the assistant turn. emit receives each piece as it is produced when
// non-nil, or the finished reply when the engine does not stream.
func (s *Session) Generate(ctx context.Context, extraContext string, emit func(delta string)) (string, error) {
	prompt := s.Render(extraContext)
	var reply string
	var err error
	if st, ok := s.Engine.(engine.Streamer); ok {
		// Streaming engines hand each piece back through emit, so the caller
		// can print the reply while it is still being generated.
		reply, err = st.GenerateStream(ctx, prompt, s.MaxTok, emit)
	} else {
		reply, err = s.Engine.Generate(ctx, prompt, s.MaxTok)
		if err == nil && emit != nil {
			emit(reply)
		}
	}
	if err != nil {
		return "", err
	}
	reply = trimMarkers(reply)
	// Keep only the answer in history, not the reasoning block. Reasoning is
	// display-only: it is not needed to answer the next turn, and a small model
	// in a short context window will otherwise recite earlier replies once the
	// window fills with grey text.
	reply = answerText(reply)
	if reply != "" {
		s.mu.Lock()
		s.Messages = append(s.Messages, Message{Role: RoleAssistant, Content: reply})
		s.mu.Unlock()
	}
	return reply, nil
}

// LastAssistant returns the most recent assistant message.
func (s *Session) LastAssistant() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	for i := len(s.Messages) - 1; i >= 0; i-- {
		if s.Messages[i].Role == RoleAssistant {
			return s.Messages[i].Content
		}
	}
	return ""
}

// trimMarkers removes a dangling assistant opening marker from the reply.
func trimMarkers(text string) string {
	t := strings.TrimSpace(text)
	t = strings.TrimPrefix(t, Begin)
	t = strings.TrimPrefix(t, string(RoleAssistant)+"\n")
	return strings.TrimSpace(t)
}

// think tags frame the model's reasoning block. They are built from parts so
// neither literal appears as one contiguous token in source.
const (
	thinkOpen  = "<" + "think" + ">"
	thinkClose = "<" + "/" + "think" + ">"
)

// answerText returns the answer portion of a reply: everything after the last
// reasoning close tag. Reasoning is discarded from history to keep the next
// turn's context small. A reply without a reasoning block is returned whole.
func answerText(text string) string {
	if i := strings.LastIndex(text, thinkClose); i >= 0 {
		return strings.TrimSpace(text[i+len(thinkClose):])
	}
	return text
}
