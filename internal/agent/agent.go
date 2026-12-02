// Package agent wires the model, chat session, tools, memory and knowledge base
// into a tool-calling agent loop.
package agent

import (
	"fmt"
	"strings"
	"time"

	"github.com/isunk/MyAgent/internal/chat"
	"github.com/isunk/MyAgent/internal/llm"
	"github.com/isunk/MyAgent/internal/memory"
	"github.com/isunk/MyAgent/internal/rag"
	"github.com/isunk/MyAgent/internal/tools"
)

// Options configures an Agent.
type Options struct {
	MaxToolIterations int
	ToolsEnabled      bool
	MemoryEnabled     bool
	RAGEnabled        bool
	UseMemoryRecall   bool
	UseRAGContext     bool
}

// Agent is the tool-calling conversational agent.
type Agent struct {
	Session *chat.Session
	Tools   *tools.Registry
	Mem     *memory.Store
	KB      *rag.KB
	Opts    Options
	System  string
}

// New builds an agent around a model and supporting services.
func New(session *chat.Session, reg *tools.Registry, mem *memory.Store, kb *rag.KB, opts Options, system string) *Agent {
	if opts.MaxToolIterations <= 0 {
		opts.MaxToolIterations = 6
	}
	if system == "" {
		system = defaultSystem()
	}
	return &Agent{
		Session: session,
		Tools:   reg,
		Mem:     mem,
		KB:      kb,
		Opts:    opts,
		System:  system,
	}
}

// systemPrompt builds the system prompt with tools, memory and KB context.
func (a *Agent) systemPrompt(userPrompt string) string {
	var sb strings.Builder
	sb.WriteString(a.System)
	sb.WriteString("\n")

	if a.Opts.ToolsEnabled && a.Tools != nil {
		sb.WriteString("\nAvailable tools:\n")
		for _, t := range a.Tools.All() {
			sb.WriteString("  " + t.Describe() + "\n")
		}
		sb.WriteString("\nTo call a tool, output exactly one JSON object on a single line with no extra text:\n")
		sb.WriteString(`{"tool":"<name>","args":{...}}` + "\n")
		sb.WriteString("Wait for the tool result, then continue. If no tool is needed, reply normally.\n")
	}

	if a.Opts.UseMemoryRecall && a.Mem != nil {
		recall := a.Mem.Search(userPrompt, false, 5)
		if len(recall) > 0 {
			sb.WriteString("\nRelevant long-term memories:\n")
			for _, m := range recall {
				sb.WriteString("- " + m.Text + "\n")
			}
		}
	}

	if a.Opts.UseRAGContext && a.KB != nil {
		chunks := a.KB.Search(userPrompt, 3)
		if len(chunks) > 0 {
			sb.WriteString("\nKnowledge base excerpts:\n")
			for _, c := range chunks {
				sb.WriteString("[KB] " + truncate(c.Text, 400) + "\n")
			}
		}
	}
	return sb.String()
}

// Reply processes a user message and streams the response. emit receives deltas
// of the final visible reply. Returns the full final text.
func (a *Agent) Reply(userMsg string, emit func(delta string)) (string, error) {
	sys := a.systemPrompt(userMsg)
	a.Session.Messages = append([]chat.Message{{Role: chat.RoleSystem, Content: sys}}, a.Session.History()[1:]...)
	a.Session.AddUser(userMsg)

	iter := 0
	var final strings.Builder
	for {
		reply, err := a.Session.Generate(nil)
		if err != nil {
			return final.String(), err
		}
		if !a.Opts.ToolsEnabled {
			final.WriteString(reply)
			if emit != nil {
				emit(reply)
			}
			return final.String(), nil
		}
		name, args, _, ok := tools.ParseToolCall(strings.TrimSpace(reply))
		if !ok || name == "" {
			final.WriteString(reply)
			if emit != nil {
				emit(reply)
			}
			return final.String(), nil
		}
		if iter >= a.Opts.MaxToolIterations {
			final.WriteString("\n[tool limit reached]")
			if emit != nil {
				emit("\n[tool limit reached]")
			}
			return final.String(), nil
		}
		iter++

		var result string
		if t := a.Tools.Get(name); t != nil {
			res, terr := a.Tools.Call(name, args)
			if terr != nil {
				result = fmt.Sprintf("tool error: %v", terr)
			} else {
				result = res
			}
		} else {
			result = fmt.Sprintf("unknown tool %q", name)
		}
		// append tool result as a user turn so the model can react
		a.Session.Messages = append(a.Session.Messages,
			chat.Message{Role: chat.RoleUser, Content: "Tool result for " + name + ":\n" + result})
	}
}

func defaultSystem() string {
	return `You are an offline AI assistant running locally. Be concise, helpful and accurate. You can use the available tools to search files, read content, store and recall long-term memory, and retrieve from a knowledge base. Prefer using tools when the user asks about files, facts you may not know, or to search. Never fabricate tool results.`
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}

// Timestamp is a helper for memory tagging.
func Timestamp() string {
	return time.Now().Format(time.RFC3339)
}

var _ = llm.DefaultSampler
