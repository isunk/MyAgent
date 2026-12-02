package memory

import (
	"path/filepath"
	"testing"
)

func TestStoreAddSearchPersist(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "mem.jsonl")
	s, err := New(path)
	if err != nil {
		t.Fatal(err)
	}
	m, err := s.Add("the user prefers dark mode", []string{"preference"})
	if err != nil {
		t.Fatal(err)
	}
	if m.ID == "" {
		t.Fatal("empty id")
	}
	if s.Count() != 1 {
		t.Fatalf("count=%d", s.Count())
	}
	// search by text
	res := s.Search("dark mode", false, 0)
	if len(res) != 1 {
		t.Fatalf("search got %d", len(res))
	}
	// search by tag
	res = s.Search("preference", true, 0)
	if len(res) != 1 {
		t.Fatalf("tag search got %d", len(res))
	}
	// update
	if err := s.Update(m.ID, "the user prefers light mode", nil); err != nil {
		t.Fatal(err)
	}
	res = s.Search("light mode", false, 0)
	if len(res) != 1 {
		t.Fatalf("update search got %d", len(res))
	}
	// delete
	if err := s.Delete(m.ID); err != nil {
		t.Fatal(err)
	}
	if s.Count() != 0 {
		t.Fatalf("count after delete=%d", s.Count())
	}
	if err := s.Delete("nope"); err != ErrNotFound {
		t.Fatalf("delete missing err=%v", err)
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestStorePersistenceReload(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "mem.jsonl")
	s, _ := New(path)
	if _, err := s.Add("remember me", nil); err != nil {
		t.Fatal(err)
	}
	s.Close()

	s2, err := New(path)
	if err != nil {
		t.Fatal(err)
	}
	if s2.Count() != 1 {
		t.Fatalf("reload count=%d", s2.Count())
	}
	res := s2.Search("remember", false, 0)
	if len(res) != 1 {
		t.Fatalf("reload search got %d", len(res))
	}
}

func TestStoreEmptyRejected(t *testing.T) {
	dir := t.TempDir()
	s, _ := New(filepath.Join(dir, "mem.jsonl"))
	if _, err := s.Add("   ", nil); err != ErrEmpty {
		t.Fatalf("empty err=%v", err)
	}
}

func TestStoreTagsDedup(t *testing.T) {
	dir := t.TempDir()
	s, _ := New(filepath.Join(dir, "mem.jsonl"))
	m, _ := s.Add("x", []string{"a", " a ", "a", "b"})
	if len(m.Tags) != 2 {
		t.Fatalf("tags=%v", m.Tags)
	}
}
