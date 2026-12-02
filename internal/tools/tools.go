// Package tools defines the agent's callable tools: local file search and
// reading, plus long-term memory and knowledge-base retrieval. All tools are
// offline and operate only within the configured workspace.
package tools

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/isunk/MyAgent/internal/memory"
	"github.com/isunk/MyAgent/internal/rag"
)

// Tool is a callable agent tool.
type Tool struct {
	Name        string
	Description string
	Parameters  string // JSON Schema string
	Execute     func(args map[string]any) (string, error)
}

// Registry holds the available tools.
type Registry struct {
	tools map[string]*Tool
}

// NewRegistry builds a registry with the given dependencies.
func NewRegistry(workspace string, mem *memory.Store, kb *rag.KB) *Registry {
	r := &Registry{tools: make(map[string]*Tool)}
	r.register(fileTools(workspace)...)
	if mem != nil {
		r.register(memoryTools(mem)...)
	}
	if kb != nil {
		r.register(kbTools(kb)...)
	}
	return r
}

func (r *Registry) register(ts ...*Tool) {
	for _, t := range ts {
		r.tools[t.Name] = t
	}
}

// All returns all tools.
func (r *Registry) All() []*Tool {
	names := make([]string, 0, len(r.tools))
	for n := range r.tools {
		names = append(names, n)
	}
	sort.Strings(names)
	out := make([]*Tool, 0, len(names))
	for _, n := range names {
		out = append(out, r.tools[n])
	}
	return out
}

// Get returns a tool by name.
func (r *Registry) Get(name string) *Tool {
	return r.tools[name]
}

// Call invokes a tool by name with JSON args.
func (r *Registry) Call(name string, args map[string]any) (string, error) {
	t := r.tools[name]
	if t == nil {
		return "", fmt.Errorf("unknown tool %q", name)
	}
	return t.Execute(args)
}

// Describe renders a tool description for the prompt.
func (t *Tool) Describe() string {
	return fmt.Sprintf("- %s: %s\n  params: %s", t.Name, t.Description, t.Parameters)
}

func str(args map[string]any, key string) string {
	if v, ok := args[key]; ok {
		if s, ok := v.(string); ok {
			return s
		}
	}
	return ""
}

func intArg(args map[string]any, key string, def int) int {
	if v, ok := args[key]; ok {
		switch n := v.(type) {
		case float64:
			return int(n)
		case int:
			return n
		}
	}
	return def
}

func fileTools(workspace string) []*Tool {
	root := workspace
	abs := func(p string) (string, error) {
		if p == "" {
			p = "."
		}
		if !filepath.IsAbs(p) {
			p = filepath.Join(root, p)
		}
		abs, err := filepath.Abs(p)
		if err != nil {
			return "", err
		}
		// constrain to workspace root
		rootAbs, _ := filepath.Abs(root)
		rel, err := filepath.Rel(rootAbs, abs)
		if err != nil || strings.HasPrefix(rel, "..") {
			return "", fmt.Errorf("path outside workspace")
		}
		return abs, nil
	}

	searchFiles := &Tool{
		Name:        "search_files",
		Description: "Find files under the workspace matching a glob pattern",
		Parameters:  `{"pattern":{"type":"string"},"root":{"type":"string"}}`,
		Execute: func(args map[string]any) (string, error) {
			pat := str(args, "pattern")
			if pat == "" {
				pat = "*"
			}
			r := str(args, "root")
			base, err := abs(r)
			if err != nil {
				return "", err
			}
			var found []string
			filepath.Walk(base, func(p string, info os.FileInfo, err error) error {
				if err != nil {
					return nil
				}
				if info.IsDir() {
					if info.Name() == ".git" || info.Name() == "node_modules" {
						return filepath.SkipDir
					}
					return nil
				}
				m, _ := filepath.Match(pat, info.Name())
				if m {
					rel, _ := filepath.Rel(base, p)
					found = append(found, rel)
				}
				return nil
			})
			if len(found) > 100 {
				found = found[:100]
			}
			if len(found) == 0 {
				return "no files matched", nil
			}
			return strings.Join(found, "\n"), nil
		},
	}

	grepFiles := &Tool{
		Name:        "grep_files",
		Description: "Search file contents under the workspace for a substring/regex",
		Parameters:  `{"pattern":{"type":"string"},"glob":{"type":"string"}}`,
		Execute: func(args map[string]any) (string, error) {
			pat := str(args, "pattern")
			if pat == "" {
				return "", fmt.Errorf("pattern is required")
			}
			glob := str(args, "glob")
			base, err := abs(".")
			if err != nil {
				return "", err
			}
			var results []string
			filepath.Walk(base, func(p string, info os.FileInfo, err error) error {
				if err != nil {
					return nil
				}
				if info.IsDir() {
					if info.Name() == ".git" || info.Name() == "node_modules" {
						return filepath.SkipDir
					}
					return nil
				}
				if glob != "" {
					if m, _ := filepath.Match(glob, info.Name()); !m {
						return nil
					}
				}
				f, err := os.Open(p)
				if err != nil {
					return nil
				}
				defer f.Close()
				sc := bufio.NewScanner(f)
				sc.Buffer(make([]byte, 64*1024), 1024*1024)
				lineNo := 0
				for sc.Scan() {
					lineNo++
					if strings.Contains(sc.Text(), pat) {
						rel, _ := filepath.Rel(base, p)
						results = append(results, fmt.Sprintf("%s:%d:%s", rel, lineNo, truncate(sc.Text(), 160)))
						if len(results) >= 50 {
							break
						}
					}
				}
				return nil
			})
			if len(results) == 0 {
				return "no matches", nil
			}
			return strings.Join(results, "\n"), nil
		},
	}

	readFile := &Tool{
		Name:        "read_file",
		Description: "Read a text file under the workspace",
		Parameters:  `{"path":{"type":"string"},"max_lines":{"type":"integer"}}`,
		Execute: func(args map[string]any) (string, error) {
			p, err := abs(str(args, "path"))
			if err != nil {
				return "", err
			}
			f, err := os.Open(p)
			if err != nil {
				return "", err
			}
			defer f.Close()
			max := intArg(args, "max_lines", 200)
			sc := bufio.NewScanner(f)
			sc.Buffer(make([]byte, 64*1024), 1024*1024)
			var sb strings.Builder
			line := 0
			for sc.Scan() {
				if line >= max {
					break
				}
				sb.WriteString(sc.Text())
				sb.WriteByte('\n')
				line++
			}
			return sb.String(), nil
		},
	}

	listDir := &Tool{
		Name:        "list_dir",
		Description: "List entries of a directory under the workspace",
		Parameters:  `{"path":{"type":"string"}}`,
		Execute: func(args map[string]any) (string, error) {
			p, err := abs(str(args, "path"))
			if err != nil {
				return "", err
			}
			entries, err := os.ReadDir(p)
			if err != nil {
				return "", err
			}
			var sb strings.Builder
			for _, e := range entries {
				name := e.Name()
				if e.IsDir() {
					name += "/"
				}
				sb.WriteString(name)
				sb.WriteByte('\n')
			}
			return sb.String(), nil
		},
	}

	return []*Tool{searchFiles, grepFiles, readFile, listDir}
}

func memoryTools(mem *memory.Store) []*Tool {
	add := &Tool{
		Name:        "memory_add",
		Description: "Store a fact in long-term memory",
		Parameters:  `{"text":{"type":"string"},"tags":{"type":"array","items":{"type":"string"}}}`,
		Execute: func(args map[string]any) (string, error) {
			text := str(args, "text")
			if text == "" {
				return "", fmt.Errorf("text is required")
			}
			var tags []string
			if v, ok := args["tags"]; ok {
				if arr, ok := v.([]any); ok {
					for _, item := range arr {
						if s, ok := item.(string); ok {
							tags = append(tags, s)
						}
					}
				}
			}
			m, err := mem.Add(text, tags)
			if err != nil {
				return "", err
			}
			return fmt.Sprintf("stored memory %s", m.ID), nil
		},
	}
	search := &Tool{
		Name:        "memory_search",
		Description: "Search long-term memory",
		Parameters:  `{"query":{"type":"string"},"limit":{"type":"integer"}}`,
		Execute: func(args map[string]any) (string, error) {
			q := str(args, "query")
			limit := intArg(args, "limit", 5)
			results := mem.Search(q, false, limit)
			if len(results) == 0 {
				return "no memories found", nil
			}
			var sb strings.Builder
			for _, r := range results {
				sb.WriteString(fmt.Sprintf("- [%s] %s\n", r.ID, r.Text))
			}
			return sb.String(), nil
		},
	}
	return []*Tool{add, search}
}

func kbTools(kb *rag.KB) []*Tool {
	search := &Tool{
		Name:        "kb_search",
		Description: "Retrieve the most relevant chunks from the knowledge base",
		Parameters:  `{"query":{"type":"string"},"k":{"type":"integer"}}`,
		Execute: func(args map[string]any) (string, error) {
			q := str(args, "query")
			if q == "" {
				return "", fmt.Errorf("query is required")
			}
			k := intArg(args, "k", 3)
			chunks := kb.Search(q, k)
			if len(chunks) == 0 {
				return "no relevant chunks found", nil
			}
			var sb strings.Builder
			for i, c := range chunks {
				sb.WriteString(fmt.Sprintf("### [%d] source: %s\n%s\n\n", i+1, c.Source, truncate(c.Text, 500)))
			}
			return sb.String(), nil
		},
	}
	ingest := &Tool{
		Name:        "kb_ingest",
		Description: "Add text or a file's content to the knowledge base",
		Parameters:  `{"text":{"type":"string"},"source":{"type":"string"}}`,
		Execute: func(args map[string]any) (string, error) {
			text := str(args, "text")
			source := str(args, "source")
			if source == "" {
				source = "inline"
			}
			n, err := kb.AddDocument(text, source, 200)
			if err != nil {
				return "", err
			}
			return fmt.Sprintf("added %d chunks from %s", n, source), nil
		},
	}
	return []*Tool{search, ingest}
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}

// ParseToolCall attempts to extract a tool call from model output.
// It supports JSON: {"tool":"name","args":{...}} or {"name":"...","arguments":"{...}"}.
func ParseToolCall(text string) (name string, args map[string]any, rest string, ok bool) {
	text = strings.TrimSpace(text)
	if !strings.HasPrefix(text, "{") {
		return "", nil, text, false
	}
	var m map[string]any
	if err := json.Unmarshal([]byte(text), &m); err != nil {
		return "", nil, text, false
	}
	if v, ok := m["tool"].(string); ok {
		if a, ok := m["args"].(map[string]any); ok {
			return v, a, "", true
		}
		if a, ok := m["arguments"].(string); ok {
			var am map[string]any
			if err := json.Unmarshal([]byte(a), &am); err == nil {
				return v, am, "", true
			}
			return v, map[string]any{}, "", true
		}
		return v, map[string]any{}, "", true
	}
	if v, ok := m["name"].(string); ok {
		if a, ok := m["arguments"].(string); ok {
			var am map[string]any
			if err := json.Unmarshal([]byte(a), &am); err == nil {
				return v, am, "", true
			}
		}
		return v, map[string]any{}, "", true
	}
	return "", nil, text, false
}
