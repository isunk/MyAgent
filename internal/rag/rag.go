// Package rag implements a lightweight, fully-offline retrieval-augmented
// knowledge base. Chunks are tokenized into TF-IDF vectors and ranked by
// cosine similarity. No external services are required.
package rag

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"unicode"
)

// Chunk is a retrievable text unit with provenance.
type Chunk struct {
	ID     string `json:"id"`
	Text   string `json:"text"`
	Source string `json:"source"`
}

// KB is a concurrency-safe knowledge base persisted as JSON.
type KB struct {
	mu      sync.RWMutex
	path    string
	chunks  []*Chunk
	vectors []sparseVec
	// idf computed lazily
	idf   map[string]float64
	dirty bool
}

type sparseVec map[string]float64

// New opens (or creates) a knowledge base at path.
func New(path string) (*KB, error) {
	kb := &KB{path: path, idf: make(map[string]float64)}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, err
	}
	if err := kb.load(); err != nil {
		return nil, err
	}
	kb.rebuildIDF()
	return kb, nil
}

func (kb *KB) load() error {
	data, err := os.ReadFile(kb.path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	var chunks []*Chunk
	if err := json.Unmarshal(data, &chunks); err != nil {
		return err
	}
	kb.chunks = chunks
	for _, c := range chunks {
		kb.vectors = append(kb.vectors, kb.tfidf(c.Text))
	}
	return nil
}

func (kb *KB) persistLocked() error {
	if !kb.dirty {
		return nil
	}
	data, err := json.MarshalIndent(kb.chunks, "", "  ")
	if err != nil {
		return err
	}
	tmp := kb.path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return err
	}
	if err := os.Rename(tmp, kb.path); err != nil {
		return err
	}
	kb.dirty = false
	return nil
}

func (kb *KB) rebuildIDF() {
	kb.idf = make(map[string]float64)
	n := float64(len(kb.chunks))
	for _, v := range kb.vectors {
		for term := range v {
			kb.idf[term]++
		}
	}
	for term, df := range kb.idf {
		kb.idf[term] = math.Log((n+1)/(df+1)) + 1
	}
}

// AddChunks ingests chunks into the knowledge base.
func (kb *KB) AddChunks(texts []string, source string) error {
	kb.mu.Lock()
	defer kb.mu.Unlock()
	for _, t := range texts {
		t = strings.TrimSpace(t)
		if t == "" {
			continue
		}
		c := &Chunk{ID: newID(), Text: t, Source: source}
		kb.chunks = append(kb.chunks, c)
		kb.vectors = append(kb.vectors, kb.tfidf(t))
	}
	kb.dirty = true
	kb.rebuildIDF()
	return kb.persistLocked()
}

// AddDocument splits a full document into chunks and adds them.
func (kb *KB) AddDocument(text, source string, chunkSize int) (int, error) {
	chunks := ChunkText(text, chunkSize)
	err := kb.AddChunks(chunks, source)
	return len(chunks), err
}

// Search returns the top-k chunks by cosine similarity to the query.
func (kb *KB) Search(query string, k int) []Chunk {
	kb.mu.RLock()
	defer kb.mu.RUnlock()
	if len(kb.chunks) == 0 || strings.TrimSpace(query) == "" {
		return nil
	}
	q := kb.tfidf(query)
	type scored struct {
		idx int
		s   float64
	}
	scores := make([]scored, 0, len(kb.chunks))
	for i, v := range kb.vectors {
		s := cosine(q, v)
		if s > 0 {
			scores = append(scores, scored{i, s})
		}
	}
	sort.Slice(scores, func(a, b int) bool {
		if scores[a].s == scores[b].s {
			return scores[a].idx < scores[b].idx
		}
		return scores[a].s > scores[b].s
	})
	if k <= 0 || k > len(scores) {
		k = len(scores)
	}
	out := make([]Chunk, 0, k)
	for i := 0; i < k; i++ {
		out = append(out, *kb.chunks[scores[i].idx])
	}
	return out
}

// Count returns the number of chunks.
func (kb *KB) Count() int {
	kb.mu.RLock()
	defer kb.mu.RUnlock()
	return len(kb.chunks)
}

// Close flushes the knowledge base.
func (kb *KB) Close() error {
	kb.mu.Lock()
	defer kb.mu.Unlock()
	return kb.persistLocked()
}

// tfidf builds a TF-IDF vector for text.
func (kb *KB) tfidf(text string) sparseVec {
	tf := make(map[string]int)
	for _, tok := range Tokenize(text) {
		tf[tok]++
	}
	v := make(sparseVec, len(tf))
	total := 0
	for _, c := range tf {
		total += c
	}
	for term, c := range tf {
		tfScore := float64(c) / float64(total)
		idf := kb.idf[term]
		if idf == 0 {
			idf = 1
		}
		v[term] = tfScore * idf
	}
	normalize(v)
	return v
}

func normalize(v sparseVec) {
	n := 0.0
	for _, x := range v {
		n += x * x
	}
	if n == 0 {
		return
	}
	inv := 1.0 / math.Sqrt(n)
	for k := range v {
		v[k] *= inv
	}
}

func cosine(a, b sparseVec) float64 {
	if len(a) > len(b) {
		a, b = b, a
	}
	s := 0.0
	for term, x := range a {
		if y, ok := b[term]; ok {
			s += x * y
		}
	}
	return s
}

// Tokenize splits text into lowercase word tokens (letters/digits).
// isCJK reports whether r is a Chinese/Japanese/Korean syllable. Such runs have
// no whitespace word boundaries, so they are indexed as bigrams.
func isCJK(r rune) bool {
	return r >= 0x4E00 && r <= 0x9FFF ||
		r >= 0x3400 && r <= 0x4DBF ||
		r >= 0xF900 && r <= 0xFAFF
}

// Tokenize splits text into index terms. Latin and digit runs stay whole words;
// CJK runs additionally yield single syllables and bigrams so short Chinese
// queries still overlap stored text.
func Tokenize(text string) []string {
	var out []string
	var word strings.Builder
	var cjk []rune
	flush := func() {
		if word.Len() > 0 {
			out = append(out, word.String())
			word.Reset()
		}
	}
	flushCJK := func() {
		if len(cjk) == 0 {
			return
		}
		for _, r := range cjk {
			out = append(out, string(r))
		}
		if len(cjk) > 1 {
			for i := 0; i+1 < len(cjk); i++ {
				out = append(out, string([]rune{cjk[i], cjk[i+1]}))
			}
		}
		cjk = cjk[:0]
	}
	for _, r := range strings.ToLower(text) {
		switch {
		case isCJK(r):
			flush()
			cjk = append(cjk, r)
		case unicode.IsLetter(r) || unicode.IsDigit(r):
			flushCJK()
			word.WriteRune(r)
		default:
			flush()
			flushCJK()
		}
	}
	flush()
	flushCJK()
	return out
}

// ChunkText splits a document into overlapping chunks of roughly chunkSize words.
func ChunkText(text string, chunkSize int) []string {
	if chunkSize <= 0 {
		chunkSize = 200
	}
	tokens := Tokenize(text)
	if len(tokens) == 0 {
		return nil
	}
	// Reassemble tokens into paragraphs separated by newlines/sentences is complex;
	// approximate chunks by word count with overlap.
	overlap := chunkSize / 4
	if overlap < 1 {
		overlap = 1
	}
	var chunks []string
	start := 0
	for start < len(tokens) {
		end := start + chunkSize
		if end > len(tokens) {
			end = len(tokens)
		}
		chunks = append(chunks, strings.Join(tokens[start:end], " "))
		if end >= len(tokens) {
			break
		}
		start = end - overlap
	}
	return chunks
}
