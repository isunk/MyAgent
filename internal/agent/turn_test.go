package agent

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/isunk/MyAgent/internal/chat"
	"github.com/isunk/MyAgent/internal/config"
	"github.com/isunk/MyAgent/internal/engine"
	"github.com/isunk/MyAgent/internal/rag"
)

// Real-model smoke test. It loads the embedded 0.8B model, so it only runs when
// MYAGENT_ENGINE=1 is exported; CI's default `go test ./...` stays fast.
func TestAgentMultiTurn(t *testing.T) {
	if os.Getenv("MYAGENT_ENGINE") == "" {
		t.Skip("set MYAGENT_ENGINE=1 to run the real-model smoke test")
	}

	ap, err := newTestAgent(t)
	if err != nil {
		t.Fatalf("agent: %v", err)
	}
	defer ap.Session.Engine.Close()

	turns := []string{
		"用一句话介绍你自己。",
		"刚才你说了什么？再用一句话回答。",
		"再用一句话回答。",
	}
	for i, p := range turns {
		start := time.Now()
		var got strings.Builder
		reply, err := ap.Reply(context.Background(), p, func(d string) { got.WriteString(d) })
		if err != nil {
			t.Fatalf("turn %d: %v", i+1, err)
		}
		trimmed := strings.TrimSpace(reply)
		if trimmed == "" {
			t.Fatalf("turn %d: empty reply", i+1)
		}
		if got.Len() == 0 {
			t.Fatalf("turn %d: no streamed tokens", i+1)
		}
		if strings.TrimSpace(got.String()) != trimmed {
			t.Errorf("turn %d: stream and reply disagree\n stream=%q\nreply=%q",
				i+1, got.String(), reply)
		}
		t.Logf("turn %d: stream=%d chars, %s\n %s",
			i+1, got.Len(), time.Since(start).Round(time.Millisecond), trimmed)
	}
}

func newTestAgent(t *testing.T) (*Agent, error) {
	t.Helper()
	cfg := config.Default()
	if env := os.Getenv("MYAGENT_MODEL"); env != "" {
		cfg.Model = env
		cfg.ModelExplicit = true
	}
	if cfg.Threads == 0 {
		cfg.Threads = 8
	}
	eng, err := engine.NewLlama(engine.LlamaConfig{
		Model:         cfg.ResolveModel(),
		ModelExplicit: cfg.ModelExplicit,
		Nctx:          cfg.ContextSize,
		NBatch:        32,
		Threads:       cfg.Threads,
		Temperature:   float64(cfg.Temperature),
		TopP:          0.9,
		TopK:          40,
		Stop:          []string{chat.End},
		Quiet:         os.Getenv("MYAGENT_LOUD") == "",
	})
	if err != nil {
		return nil, err
	}
	session := chat.NewSession(eng, cfg.MaxTokens, "")
	kb, err := rag.New(filepath.Join(t.TempDir(), "kb.json"))
	if err != nil {
		return nil, err
	}
	return New(session, kb, Options{}), nil
}

// TestDecodeDiagnostic runs one loud turn so llama.cpp's own log reaches stderr;
// it exists to capture the exact reason a mid-stream decode fails.
func TestDecodeDiagnostic(t *testing.T) {
	if os.Getenv("MYAGENT_ENGINE") == "" {
		t.Skip("set MYAGENT_ENGINE=1 to run the real-model smoke test")
	}
	ap, err := newTestAgent(t)
	if err != nil {
		t.Fatalf("agent: %v", err)
	}
	defer ap.Session.Engine.Close()
	start := time.Now()
	_, err = ap.Reply(context.Background(), "用一句话介绍你自己。", nil)
	t.Logf("diagnostic done in %s, err=%v", time.Since(start).Round(time.Second), err)
}
