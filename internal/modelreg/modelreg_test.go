package modelreg

import (
	"os"
	"path/filepath"
	"testing"
)

func TestRegistryRescanAndActive(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "qwen3-0.8b-q4_k_m.gguf"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	r, err := New(dir)
	if err != nil {
		t.Fatal(err)
	}
	list := r.List()
	if len(list) != 1 {
		t.Fatalf("list=%d", len(list))
	}
	if r.Active() != "qwen3-0.8b-q4_k_m.gguf" {
		t.Fatalf("active=%q", r.Active())
	}
	if m, ok := r.Get("qwen3-0.8b-q4_k_m.gguf"); !ok || m.Family != "qwen3" || m.Quant != "q4_k" {
		t.Fatalf("get=%+v ok=%v", m, ok)
	}
	// set active to a missing model errors
	if err := r.SetActive("nope"); err == nil {
		t.Fatal("expected error for missing model")
	}
}

func TestRegistryPersistsActive(t *testing.T) {
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "a.gguf"), []byte("x"), 0o644)
	os.WriteFile(filepath.Join(dir, "b.gguf"), []byte("x"), 0o644)
	r, _ := New(dir)
	if r.Active() != "a.gguf" {
		t.Fatalf("initial active=%q", r.Active())
	}
	if err := r.SetActive("b.gguf"); err != nil {
		t.Fatal(err)
	}
	// reload
	r2, err := New(dir)
	if err != nil {
		t.Fatal(err)
	}
	if r2.Active() != "b.gguf" {
		t.Fatalf("persisted active=%q", r2.Active())
	}
}

func TestInferModel(t *testing.T) {
	f, q := inferModel("qwen3-0.8b-Q4_K_M.gguf")
	if f != "qwen3" || q != "q4_k" {
		t.Fatalf("got %s/%s", f, q)
	}
}
