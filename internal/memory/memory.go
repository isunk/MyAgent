// Package memory provides a simple, file-backed long-term memory store.
//
// Memories are JSONL records persisted to disk, keyed by a generated id. Each
// memory has text, optional tags, and a timestamp. The store supports adding,
// searching (substring or tag-based), listing, and deleting.
package memory

import (
	"bufio"
	"encoding/json"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

// Memory is a single remembered fact.
type Memory struct {
	ID      string    `json:"id"`
	Text    string    `json:"text"`
	Tags    []string  `json:"tags,omitempty"`
	Created time.Time `json:"created"`
	Updated time.Time `json:"updated"`
}

// Store is a concurrency-safe memory store backed by a JSONL file.
type Store struct {
	mu   sync.RWMutex
	path string
	mems map[string]*Memory
}

// New opens (or creates) a store at the given path.
func New(path string) (*Store, error) {
	s := &Store{path: path, mems: make(map[string]*Memory)}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, err
	}
	if err := s.load(); err != nil {
		return nil, err
	}
	return s, nil
}

func (s *Store) load() error {
	f, err := os.Open(s.path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1024*1024), 4*1024*1024)
	for sc.Scan() {
		line := sc.Text()
		if strings.TrimSpace(line) == "" {
			continue
		}
		var m Memory
		if err := json.Unmarshal([]byte(line), &m); err != nil {
			continue
		}
		s.mems[m.ID] = &m
	}
	return sc.Err()
}

func (s *Store) persistLocked() error {
	tmp := s.path + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return err
	}
	w := bufio.NewWriter(f)
	for _, m := range s.mems {
		b, err := json.Marshal(m)
		if err != nil {
			continue
		}
		w.Write(b)
		w.WriteByte('\n')
	}
	if err := w.Flush(); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(tmp, s.path)
}

// Add inserts or updates a memory. Returns the stored memory.
func (s *Store) Add(text string, tags []string) (*Memory, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := time.Now()
	m := &Memory{
		ID:      newID(),
		Text:    strings.TrimSpace(text),
		Tags:    normalizeTags(tags),
		Created: now,
		Updated: now,
	}
	if m.Text == "" {
		return nil, ErrEmpty
	}
	s.mems[m.ID] = m
	return m, s.persistLocked()
}

// Update replaces the text/tags of an existing memory.
func (s *Store) Update(id, text string, tags []string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	m, ok := s.mems[id]
	if !ok {
		return ErrNotFound
	}
	m.Text = strings.TrimSpace(text)
	m.Tags = normalizeTags(tags)
	m.Updated = time.Now()
	return s.persistLocked()
}

// Delete removes a memory by id.
func (s *Store) Delete(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.mems[id]; !ok {
		return ErrNotFound
	}
	delete(s.mems, id)
	return s.persistLocked()
}

// Search returns memories whose text or tags match the query. If tagsOnly is
// true, only tag matches are considered. Limit <= 0 means no limit.
func (s *Store) Search(query string, tagsOnly bool, limit int) []*Memory {
	s.mu.RLock()
	defer s.mu.RUnlock()
	q := strings.ToLower(strings.TrimSpace(query))
	var out []*Memory
	for _, m := range s.mems {
		if q == "" {
			out = append(out, m)
			continue
		}
		if tagsOnly {
			if containsFold(m.Tags, q) {
				out = append(out, m)
			}
			continue
		}
		if strings.Contains(strings.ToLower(m.Text), q) || containsFold(m.Tags, q) {
			out = append(out, m)
		}
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].Updated.After(out[j].Updated)
	})
	if limit > 0 && len(out) > limit {
		out = out[:limit]
	}
	return out
}

// List returns all memories ordered by most recent update.
func (s *Store) List(limit int) []*Memory {
	return s.Search("", false, limit)
}

// Count returns the number of stored memories.
func (s *Store) Count() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.mems)
}

// Close flushes and closes the store.
func (s *Store) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.persistLocked()
}

func normalizeTags(tags []string) []string {
	var out []string
	seen := map[string]bool{}
	for _, t := range tags {
		t = strings.TrimSpace(t)
		if t == "" || seen[t] {
			continue
		}
		seen[t] = true
		out = append(out, t)
	}
	return out
}

func containsFold(tags []string, q string) bool {
	for _, t := range tags {
		if strings.Contains(strings.ToLower(t), q) {
			return true
		}
	}
	return false
}

// Errors
var (
	ErrEmpty    = &StoreError{Msg: "memory text is empty"}
	ErrNotFound = &StoreError{Msg: "memory not found"}
)

// StoreError is a store error.
type StoreError struct{ Msg string }

func (e *StoreError) Error() string { return e.Msg }
