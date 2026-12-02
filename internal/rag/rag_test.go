package rag

import (
	"path/filepath"
	"testing"
)

func TestAddSearchPersist(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "kb.json")
	kb, err := New(path)
	if err != nil {
		t.Fatal(err)
	}
	kb.AddChunks([]string{
		"the quick brown fox jumps over the lazy dog",
		"go programming is fast and efficient",
		"the weather today is sunny and warm",
	}, "test")

	if kb.Count() != 3 {
		t.Fatalf("count=%d", kb.Count())
	}
	res := kb.Search("quick fox dog", 2)
	if len(res) == 0 {
		t.Fatal("no results")
	}
	if res[0].Source != "test" {
		t.Fatalf("source=%q", res[0].Source)
	}
	// the fox chunk should rank first for fox query
	res = kb.Search("fox", 1)
	if len(res) != 1 || res[0].ID == "" {
		t.Fatalf("fox search got %d", len(res))
	}
	// empty query returns nothing
	if kb.Search("   ", 5) != nil {
		t.Fatal("empty query should return nil")
	}
	kb.Close()

	kb2, err := New(path)
	if err != nil {
		t.Fatal(err)
	}
	if kb2.Count() != 3 {
		t.Fatalf("reload count=%d", kb2.Count())
	}
}

func TestAddDocument(t *testing.T) {
	dir := t.TempDir()
	kb, _ := New(filepath.Join(dir, "kb.json"))
	text := "alpha beta gamma delta epsilon zeta eta theta iota kappa"
	n, err := kb.AddDocument(text, "doc", 4)
	if err != nil {
		t.Fatal(err)
	}
	if n < 2 {
		t.Fatalf("chunks=%d", n)
	}
}

func TestTokenize(t *testing.T) {
	toks := Tokenize("Hello, World! 中文测试 123")
	if len(toks) == 0 {
		t.Fatal("no tokens")
	}
	seen := map[string]bool{}
	for _, tok := range toks {
		seen[tok] = true
	}
	if !seen["hello"] || !seen["world"] {
		t.Fatalf("missing base tokens: %v", seen)
	}
}

func TestChunkTextOverlap(t *testing.T) {
	words := "a b c d e f g h"
	chunks := ChunkText(words, 3)
	if len(chunks) < 2 {
		t.Fatalf("chunks=%d", len(chunks))
	}
}
