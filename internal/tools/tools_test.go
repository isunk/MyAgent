package tools

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/isunk/MyAgent/internal/memory"
	"github.com/isunk/MyAgent/internal/rag"
)

func newTestRegistry(t *testing.T) (*Registry, *memory.Store, *rag.KB, string) {
	t.Helper()
	ws := t.TempDir()
	// create a file in workspace
	if err := os.WriteFile(filepath.Join(ws, "hello.txt"), []byte("the quick brown fox\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	os.MkdirAll(filepath.Join(ws, "sub"), 0o755)
	if err := os.WriteFile(filepath.Join(ws, "sub", "code.go"), []byte("package main\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	mem, err := memory.New(filepath.Join(t.TempDir(), "mem.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	kb, err := rag.New(filepath.Join(t.TempDir(), "kb.json"))
	if err != nil {
		t.Fatal(err)
	}
	return NewRegistry(ws, mem, kb), mem, kb, ws
}

func TestFileTools(t *testing.T) {
	reg, _, _, _ := newTestRegistry(t)
	// read_file
	out, err := reg.Call("read_file", map[string]any{"path": "hello.txt"})
	if err != nil || !strings.Contains(out, "quick brown fox") {
		t.Fatalf("read_file err=%v out=%q", err, out)
	}
	// list_dir
	out, err = reg.Call("list_dir", map[string]any{"path": "."})
	if err != nil || !strings.Contains(out, "hello.txt") {
		t.Fatalf("list_dir err=%v out=%q", err, out)
	}
	// search_files
	out, err = reg.Call("search_files", map[string]any{"pattern": "*.txt", "path": "."})
	if err != nil || !strings.Contains(out, "hello.txt") {
		t.Fatalf("search_files err=%v out=%q", err, out)
	}
	// grep_files
	out, err = reg.Call("grep_files", map[string]any{"pattern": "brown", "path": "."})
	if err != nil || !strings.Contains(out, "hello.txt") {
		t.Fatalf("grep_files err=%v out=%q", err, out)
	}
}

func TestFileToolsTraversalBlocked(t *testing.T) {
	reg, _, _, _ := newTestRegistry(t)
	// path escaping workspace must fail
	_, err := reg.Call("read_file", map[string]any{"path": "../secret"})
	if err == nil {
		t.Fatal("expected traversal error")
	}
	// absolute path outside workspace must fail
	_, err = reg.Call("read_file", map[string]any{"path": "/etc/passwd"})
	if err == nil {
		t.Fatal("expected absolute outside error")
	}
}

func TestMemoryTools(t *testing.T) {
	reg, mem, _, _ := newTestRegistry(t)
	out, err := reg.Call("memory_add", map[string]any{"text": "user likes blue", "tags": []any{"color"}})
	if err != nil {
		t.Fatal(err)
	}
	if mem.Count() != 1 {
		t.Fatalf("count=%d", mem.Count())
	}
	out, err = reg.Call("memory_search", map[string]any{"query": "blue"})
	if err != nil || !strings.Contains(out, "user likes blue") {
		t.Fatalf("memory_search err=%v out=%q", err, out)
	}
}

func TestKBTools(t *testing.T) {
	reg, _, kb, _ := newTestRegistry(t)
	out, err := reg.Call("kb_ingest", map[string]any{"text": "the company is named acme", "source": "doc"})
	if err != nil {
		t.Fatal(err)
	}
	if kb.Count() != 1 {
		t.Fatalf("count=%d", kb.Count())
	}
	out, err = reg.Call("kb_search", map[string]any{"query": "acme company"})
	if err != nil || !strings.Contains(out, "acme") {
		t.Fatalf("kb_search err=%v out=%q", err, out)
	}
}

func TestParseToolCall(t *testing.T) {
	// valid JSON args as a string (what a model emits)
	name, args, rest, ok := ParseToolCall(`{"name":"read_file","arguments":"{\"path\":\"a.txt\"}"}`)
	if !ok {
		t.Fatal("parse failed")
	}
	if name != "read_file" {
		t.Fatalf("name=%q", name)
	}
	if args["path"] != "a.txt" {
		t.Fatalf("args=%v", args)
	}
	// empty args
	name, args, _, ok = ParseToolCall(`{"name":"memory_add"}`)
	if !ok {
		t.Fatal("parse failed")
	}
	if len(args) != 0 {
		t.Fatalf("args=%v", args)
	}
	// tool/args form
	name, args, _, ok = ParseToolCall(`{"tool":"memory_add","args":{"x":1}}`)
	if !ok || name != "memory_add" || args["x"] != float64(1) {
		t.Fatalf("tool form name=%q args=%v ok=%v", name, args, ok)
	}
	// invalid
	if _, _, _, ok = ParseToolCall(`{not json}`); ok {
		t.Fatal("expected failure")
	}
	// non-json rest returns false and keeps text
	if _, _, rest, ok = ParseToolCall(`some text`); ok || rest != "some text" {
		t.Fatalf("rest=%q ok=%v", rest, ok)
	}
}
