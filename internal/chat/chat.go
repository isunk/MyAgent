// Package chat manages conversational state and streaming generation using a
// Qwen-style chat template (im_start / im_end).
package chat

import (
	"strings"

	"github.com/isunk/MyAgent/internal/llm"
)

// Role of a message.
type Role string

const (
	RoleSystem    Role = "system"
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
)

// Message is one chat turn.
type Message struct {
	Role    Role   `json:"role"`
	Content string `json:"content"`
}

// Session holds conversation history and a live inference context.
type Session struct {
	Model    *llm.Model
	Context  *llm.Context
	Sampler  *llm.Sampler
	MaxTok   int
	Messages []Message
	System   string
}

// NewSession creates a session bound to a loaded model.
func NewSession(m *llm.Model, ctxSize int, sampler llm.SamplerConfig, maxTok int, system string) *Session {
	return &Session{
		Model:    m,
		Context:  llm.NewContext(m, ctxSize),
		Sampler:  llm.NewSampler(sampler),
		MaxTok:   maxTok,
		System:   system,
		Messages: []Message{{Role: RoleSystem, Content: system}},
	}
}

// Reset clears history and the KV cache.
func (s *Session) Reset(system string) {
	s.System = system
	s.Messages = []Message{{Role: RoleSystem, Content: system}}
	s.Context.Reset()
}

// AddUser appends a user message.
func (s *Session) AddUser(content string) {
	s.Messages = append(s.Messages, Message{Role: RoleUser, Content: content})
}

// History returns a copy of the messages.
func (s *Session) History() []Message {
	out := make([]Message, len(s.Messages))
	copy(out, s.Messages)
	return out
}

// Format renders the prompt for the current history using the Qwen chat template.
func (s *Session) Format() []int {
	tok := s.Model.Tok
	var ids []int
	for _, m := range s.Messages {
		role := string(m.Role)
		if m.Role == RoleTool {
			role = "tool"
		}
		ids = append(ids, tok.Encode("<|im_start|>"+role+"\n"+m.Content+"<|im_end|>\n")...)
	}
	ids = append(ids, tok.Encode("<|im_start|>assistant\n")...)
	return ids
}

// Generate streams the assistant reply. emit receives the accumulated delta text.
func (s *Session) Generate(emit func(delta string)) (string, error) {
	ids := s.Format()
	stopTokens := []int{s.Model.Tok.EosID, s.Model.Tok.ImEndID}
	var sb strings.Builder
	var prev string
	err := s.Context.Generate(ids, llm.GenerateParams{
		MaxTokens:  s.MaxTok,
		Sampler:    s.Sampler,
		StopTokens: stopTokens,
	}, func(id int, text string) bool {
		// strip a partial BOS if present
		if id == s.Model.Tok.BosID {
			return true
		}
		if strings.HasPrefix(prev, "<|") && strings.HasSuffix(prev, "|") {
			// accumulate special token fragments
		}
		prev = text
		sb.WriteString(text)
		if emit != nil {
			emit(text)
		}
		return true
	})
	content := sb.String()
	// Trim trailing chat markers
	content = strings.TrimSuffix(content, "<|im_end|>")
	content = strings.TrimSuffix(content, "<|endoftext|>")
	if content != "" {
		s.Messages = append(s.Messages, Message{Role: RoleAssistant, Content: content})
	}
	return content, err
}

// LastAssistant returns the most recent assistant message.
func (s *Session) LastAssistant() string {
	for i := len(s.Messages) - 1; i >= 0; i-- {
		if s.Messages[i].Role == RoleAssistant {
			return s.Messages[i].Content
		}
	}
	return ""
}
