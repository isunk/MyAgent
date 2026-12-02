// Package modelreg manages the model registry: discovering GGUF files on disk,
// downloading models, and switching the active model.
package modelreg

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

// Model describes a registered model.
type Model struct {
	Name    string    `json:"name"`
	Path    string    `json:"path"`
	Size    int64     `json:"size"`
	Added   time.Time `json:"added"`
	BuiltIn bool      `json:"built_in"`
	Quant   string    `json:"quant,omitempty"`
	Family  string    `json:"family,omitempty"`
}

// Registry scans and tracks GGUF models in a directory.
type Registry struct {
	mu     sync.RWMutex
	dir    string
	models map[string]*Model
	active   string
	index    string
	http     *http.Client
	dl       *http.Client
}

// New creates a registry rooted at dir (the models directory).
func New(dir string) (*Registry, error) {
	r := &Registry{
		dir:    dir,
		models: make(map[string]*Model),
		index:  filepath.Join(dir, ".registry.json"),
		http:   &http.Client{Timeout: 30 * time.Second},
		dl:     &http.Client{Timeout: 60 * time.Minute},
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	if err := r.loadIndex(); err != nil {
		return nil, err
	}
	r.Rescan()
	return r, nil
}

func (r *Registry) loadIndex() error {
	data, err := os.ReadFile(r.index)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	var state struct {
		Models []*Model `json:"models"`
		Active string   `json:"active"`
	}
	if err := json.Unmarshal(data, &state); err != nil {
		return err
	}
	for _, m := range state.Models {
		r.models[m.Name] = m
	}
	r.active = state.Active
	return nil
}

func (r *Registry) saveIndexLocked() error {
	var state struct {
		Models []*Model `json:"models"`
		Active string   `json:"active"`
	}
	for _, m := range r.models {
		state.Models = append(state.Models, m)
	}
	sort.Slice(state.Models, func(i, j int) bool { return state.Models[i].Name < state.Models[j].Name })
	state.Active = r.active
	data, err := json.MarshalIndent(state, "", "  ")
	if err != nil {
		return err
	}
	tmp := r.index + ".tmp"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, r.index)
}

// Rescan scans the directory for *.gguf files and registers new ones.
func (r *Registry) Rescan() []Model {
	r.mu.Lock()
	defer r.mu.Unlock()
	entries, err := os.ReadDir(r.dir)
	if err != nil {
		return nil
	}
	seen := map[string]bool{}
	var names []string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		lower := strings.ToLower(name)
		if !strings.HasSuffix(lower, ".gguf") {
			continue
		}
		seen[name] = true
		if _, ok := r.models[name]; ok {
			continue
		}
		info, _ := e.Info()
		m := &Model{
			Name:    name,
			Path:    filepath.Join(r.dir, name),
			Size:    info.Size(),
			Added:   time.Now(),
			BuiltIn: false,
		}
		// heuristics for family/quant from filename
		m.Family, m.Quant = inferModel(name)
		r.models[name] = m
		names = append(names, name)
	}
	// remove missing
	for name := range r.models {
		if !seen[name] {
			delete(r.models, name)
		}
	}
	if r.active == "" && len(r.models) > 0 {
		r.active = r.sortedNamesLocked()[0]
	}
	r.saveIndexLocked()
	var out []Model
	for _, n := range r.sortedNamesLocked() {
		out = append(out, *r.models[n])
	}
	return out
}

func (r *Registry) sortedNamesLocked() []string {
	names := make([]string, 0, len(r.models))
	for n := range r.models {
		names = append(names, n)
	}
	sort.Strings(names)
	return names
}

// List returns all registered models sorted by name.
func (r *Registry) List() []Model {
	r.mu.RLock()
	defer r.mu.RUnlock()
	var out []Model
	for _, n := range r.sortedNamesLocked() {
		out = append(out, *r.models[n])
	}
	return out
}

// Get returns a model by name.
func (r *Registry) Get(name string) (*Model, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	m, ok := r.models[name]
	if !ok {
		return nil, false
	}
	cp := *m
	return &cp, true
}

// Active returns the active model name.
func (r *Registry) Active() string {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.active
}

// SetActive switches the active model.
func (r *Registry) SetActive(name string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, ok := r.models[name]; !ok {
		return fmt.Errorf("model %q not found", name)
	}
	r.active = name
	return r.saveIndexLocked()
}

// AddRegisters an arbitrary GGUF file (copied into the models dir).
func (r *Registry) Add(path string) (string, error) {
	info, err := os.Stat(path)
	if err != nil {
		return "", err
	}
	name := filepath.Base(path)
	dst := filepath.Join(r.dir, name)
	if err := copyFile(path, dst); err != nil {
		return "", err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	m := &Model{
		Name:  name,
		Path:  dst,
		Size:  info.Size(),
		Added: time.Now(),
	}
	m.Family, m.Quant = inferModel(name)
	r.models[name] = m
	if r.active == "" {
		r.active = name
	}
	r.saveIndexLocked()
	return name, nil
}

// RegisterBuiltIn registers a model embedded in the binary (if built with
// -tags embed_model). Kept for completeness; default builds use disk models.
func (r *Registry) RegisterBuiltIn(name string, size int64) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.models[name] = &Model{
		Name:    name,
		Path:    "", // resolved from embedded data
		Size:    size,
		Added:   time.Now(),
		BuiltIn: true,
	}
	if r.active == "" {
		r.active = name
	}
	r.saveIndexLocked()
}

// Download fetches a GGUF file from a URL into the models directory.
// progress, if non-nil, receives (downloaded, total) bytes.
func (r *Registry) Download(name, url string, progress func(done, total int64)) (*Model, error) {
	if name == "" {
		name = urlBase(url)
	}
	if !strings.HasSuffix(strings.ToLower(name), ".gguf") {
		name += ".gguf"
	}
	dst := filepath.Join(r.dir, name)

	req, err := http.NewRequest(http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	resp, err := r.dl.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("download failed: HTTP %d", resp.StatusCode)
	}

	tmp := dst + ".part"
	f, err := os.Create(tmp)
	if err != nil {
		return nil, err
	}
	total := resp.ContentLength
	var done int64
	buf := make([]byte, 256*1024)
	for {
		n, err := resp.Body.Read(buf)
		if n > 0 {
			if _, werr := f.Write(buf[:n]); werr != nil {
				f.Close()
				return nil, werr
			}
			done += int64(n)
			if progress != nil {
				progress(done, total)
			}
		}
		if err != nil {
			if err == io.EOF {
				break
			}
			f.Close()
			return nil, err
		}
	}
	if err := f.Close(); err != nil {
		return nil, err
	}
	if err := os.Rename(tmp, dst); err != nil {
		return nil, err
	}

	m := &Model{Name: name, Path: dst, Size: done, Added: time.Now()}
	m.Family, m.Quant = inferModel(name)
	r.mu.Lock()
	r.models[name] = m
	if r.active == "" {
		r.active = name
	}
	r.saveIndexLocked()
	r.mu.Unlock()
	return m, nil
}

// DownloadCatalog lists well-known small Qwen GGUF models.
func DownloadCatalog() []CatalogEntry {
	return []CatalogEntry{
		{Name: "qwen3-0.8b-q4_k.gguf", Family: "Qwen3-0.8B", Quant: "Q4_K", Size: "~0.6GB",
			URL: "https://huggingface.co/Qwen/Qwen3-0.8B-GGUF/resolve/main/Qwen3-0.8B-Q4_K_M.gguf"},
		{Name: "qwen3-0.6b-q4_k.gguf", Family: "Qwen3-0.6B", Quant: "Q4_K", Size: "~0.5GB",
			URL: "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf"},
		{Name: "qwen2.5-0.5b-q4_k.gguf", Family: "Qwen2.5-0.5B", Quant: "Q4_K", Size: "~0.4GB",
			URL: "https://huggingface.co/Qwen/Qwen2.5-0.5B-GGUF/resolve/main/qwen2.5-0.5b-q4_k.gguf"},
		{Name: "qwen2.5-1.5b-q4_k.gguf", Family: "Qwen2.5-1.5B", Quant: "Q4_K", Size: "~1.1GB",
			URL: "https://huggingface.co/Qwen/Qwen2.5-1.5B-GGUF/resolve/main/qwen2.5-1.5b-q4_k.gguf"},
	}
}

// CatalogEntry is a downloadable model option.
type CatalogEntry struct {
	Name   string `json:"name"`
	Family string `json:"family"`
	Quant  string `json:"quant"`
	Size   string `json:"size"`
	URL    string `json:"url"`
}

func inferModel(name string) (family, quant string) {
	lower := strings.ToLower(name)
	for _, part := range []string{"qwen3", "qwen2.5", "qwen2", "qwen1.5", "llama", "deepseek", "mistral", "phi"} {
		if strings.Contains(lower, part) {
			family = part
			break
		}
	}
	for _, q := range []string{"q8_0", "q6_k", "q5_k", "q5_1", "q5_0", "q4_k", "q4_1", "q4_0", "q3_k", "q2_k", "f16", "f32"} {
		if strings.Contains(lower, q) {
			quant = q
			break
		}
	}
	return family, quant
}

func urlBase(url string) string {
	parts := strings.Split(url, "/")
	last := parts[len(parts)-1]
	if i := strings.IndexAny(last, "?#"); i >= 0 {
		last = last[:i]
	}
	return last
}

func copyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.Create(dst)
	if err != nil {
		return err
	}
	defer out.Close()
	if _, err := io.Copy(out, in); err != nil {
		return err
	}
	return out.Close()
}
