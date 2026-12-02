package engine

import (
	"bufio"
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

//go:embed pyllm_worker.py
var pyllmWorkerScript string

// PyLLMConfig configures the llama-cpp-python backend.
type PyLLMConfig struct {
	// Python is the interpreter that has llama-cpp-python importable.
	Python string
	// Model is the GGUF weight path.
	Model  string
	Nctx   int
	NBatch int
	// Threads is the worker thread count; 0 or negative means 1.
	Threads int
	// ExtraDirs are prepended to PYTHONPATH for isolated installs.
	ExtraDirs   []string
	Temperature float64
	TopP        float64
	TopK        int
	// Stop sequences end a turn.
	Stop    []string
	Timeout time.Duration
	// WorkDir holds the materialised worker script. Empty means os.TempDir().
	WorkDir string
}

// PyLLM keeps one Python worker alive with the model loaded and exchanges
// line-delimited JSON with it. Loading the weights is the dominant cost, so the
// worker is never forked per turn.
type PyLLM struct {
	cfg        PyLLMConfig
	scriptPath string
	logFile    string

	mu            sync.Mutex
	proc          *exec.Cmd
	stdin         *os.File
	stdout        *os.File
	scanner       *bufio.Scanner
	started       bool
	loadedSeconds float64
	lastErr       error
}

// NewPyLLM validates the configuration and materialises the worker script.
func NewPyLLM(cfg PyLLMConfig) (*PyLLM, error) {
	if cfg.Python == "" {
		return nil, errors.New("engine: python interpreter is empty")
	}
	if _, err := exec.LookPath(cfg.Python); err != nil {
		return nil, fmt.Errorf("engine: python %s: %w", cfg.Python, err)
	}
	if cfg.Model == "" {
		return nil, errors.New("engine: GGUF model path is empty")
	}
	if _, err := os.Stat(cfg.Model); err != nil {
		return nil, fmt.Errorf("engine: model %s: %w", cfg.Model, err)
	}
	if cfg.Nctx <= 0 {
		cfg.Nctx = 1024
	}
	if cfg.NBatch <= 0 {
		cfg.NBatch = 32
	}
	if cfg.Threads <= 0 {
		cfg.Threads = 1
	}
	if cfg.TopK <= 0 {
		cfg.TopK = 40
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = 20 * time.Minute
	}
	dir := cfg.WorkDir
	if dir == "" {
		dir = filepath.Join(os.TempDir(), "myagent-pyllm")
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, fmt.Errorf("engine: prepare work dir %s: %w", dir, err)
	}
	script := filepath.Join(dir, fmt.Sprintf("worker-%d.py", os.Getpid()))
	if err := os.WriteFile(script, []byte(pyllmWorkerScript), 0o600); err != nil {
		return nil, fmt.Errorf("engine: write worker script: %w", err)
	}
	logPath := filepath.Join(dir, fmt.Sprintf("worker-%d.stderr", os.Getpid()))
	return &PyLLM{cfg: cfg, scriptPath: script, logFile: logPath}, nil
}

// Start launches the worker and waits until it reports the model loaded.
func (e *PyLLM) Start(ctx context.Context) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.startLocked(ctx)
}

func (e *PyLLM) startLocked(ctx context.Context) error {
	if e.started {
		return nil
	}

	env := os.Environ()
	if len(e.cfg.ExtraDirs) > 0 {
		pyPath := os.Getenv("PYTHONPATH")
		if pyPath != "" {
			e.cfg.ExtraDirs = append(e.cfg.ExtraDirs, pyPath)
		}
		env = append(env, "PYTHONPATH="+strings.Join(e.cfg.ExtraDirs, string(os.PathListSeparator)))
	}
	stdinR, stdinW, err := os.Pipe()
	if err != nil {
		return fmt.Errorf("engine: stdin pipe: %w", err)
	}
	stdoutR, stdoutW, err := os.Pipe()
	if err != nil {
		stdinR.Close()
		stdinW.Close()
		return fmt.Errorf("engine: stdout pipe: %w", err)
	}
	errLog, err := os.OpenFile(e.logFile, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		stdinR.Close()
		stdinW.Close()
		stdoutR.Close()
		stdoutW.Close()
		return fmt.Errorf("engine: worker log %s: %w", e.logFile, err)
	}

	cmd := exec.CommandContext(ctx, e.cfg.Python, e.scriptPath)
	cmd.Env = env
	cmd.Stdin, cmd.Stdout, cmd.Stderr = stdinR, stdoutW, errLog

	if err := cmd.Start(); err != nil {
		stdinR.Close()
		stdinW.Close()
		stdoutR.Close()
		stdoutW.Close()
		errLog.Close()
		return fmt.Errorf("engine: start worker: %w", err)
	}
	// The child inherited every end; drop ours.
	stdinR.Close()
	stdoutW.Close()
	errLog.Close()

	e.proc = cmd
	e.stdin = stdinW
	e.stdout = stdoutR
	e.scanner = bufio.NewScanner(stdoutR)
	e.scanner.Buffer(make([]byte, 0, 64*1024), 8*1024*1024)

	writeJSONLine(e.stdin, map[string]any{
		"model":     e.cfg.Model,
		"n_ctx":     e.cfg.Nctx,
		"n_batch":   e.cfg.NBatch,
		"n_threads": e.cfg.Threads,
	})

	if !e.scanner.Scan() {
		e.teardown()
		return fmt.Errorf("engine: worker exited before ready (see %s)", e.logFile)
	}
	var ready struct {
		Ready bool    `json:"ready"`
		Error string  `json:"error"`
		Load  float64 `json:"load_seconds"`
	}
	if err := json.Unmarshal(e.scanner.Bytes(), &ready); err != nil || !ready.Ready {
		e.teardown()
		return fmt.Errorf("engine: worker not ready: %s", ready.Error)
	}
	e.started = true
	e.loadedSeconds = ready.Load
	return nil
}

// Generate implements Engine.
func (e *PyLLM) Generate(ctx context.Context, prompt string, maxTokens int) (string, error) {
	e.mu.Lock()
	if err := e.startLocked(ctx); err != nil {
		e.mu.Unlock()
		return "", err
	}
	e.mu.Unlock()

	if maxTokens <= 0 {
		maxTokens = 256
	}
	req := map[string]any{
		"id":          1,
		"prompt":      prompt,
		"max_tokens":  maxTokens,
		"temperature": e.cfg.Temperature,
		"top_p":       e.cfg.TopP,
		"top_k":       e.cfg.TopK,
	}
	if len(e.cfg.Stop) > 0 {
		req["stop"] = e.cfg.Stop
	}

	type outcome struct {
		text string
		err  error
	}
	w := e.stdin
	sc := e.scanner
	res := make(chan outcome, 1)
	go func() {
		if err := writeJSONLine(w, req); err != nil {
			res <- outcome{"", fmt.Errorf("engine: send request: %w", err)}
			return
		}
		if !sc.Scan() {
			res <- outcome{"", errors.New("engine: worker closed the stream")}
			return
		}
		var resp struct {
			ID    *int64  `json:"id"`
			Text  string  `json:"text"`
			Gen   int     `json:"gen_tokens"`
			Secc  float64 `json:"seconds"`
			TPS   float64 `json:"tokens_per_second"`
			Error string  `json:"error"`
		}
		if err := json.Unmarshal(sc.Bytes(), &resp); err != nil {
			res <- outcome{"", fmt.Errorf("engine: bad worker reply: %w", err)}
			return
		}
		if resp.Error != "" {
			res <- outcome{"", errors.New(resp.Error)}
			return
		}
		res <- outcome{resp.Text, nil}
	}()

	select {
	case out := <-res:
		if out.err != nil {
			e.lastErr = out.err
			e.mu.Lock()
			e.teardown()
			e.mu.Unlock()
			return "", out.err
		}
		return out.text, nil
	case <-ctx.Done():
		e.lastErr = ctx.Err()
		e.mu.Lock()
		e.teardown()
		e.mu.Unlock()
		return "", fmt.Errorf("engine: %w", ctx.Err())
	}
}

// Describe implements Engine.
func (e *PyLLM) Describe() string {
	e.mu.Lock()
	defer e.mu.Unlock()
	if !e.started {
		return fmt.Sprintf("pyllm (%s @ %s, not loaded)", e.cfg.Python, e.cfg.Model)
	}
	return fmt.Sprintf("pyllm (%s @ %s, ctx=%d, threads=%d, loaded in %.1fs)",
		e.cfg.Python, e.cfg.Model, e.cfg.Nctx, e.cfg.Threads, e.loadedSeconds)
}

// LastError returns the most recent backend error.
func (e *PyLLM) LastError() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.lastErr
}

// Close shuts the worker down.
func (e *PyLLM) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.stdin != nil {
		fmt.Fprintln(e.stdin)
	}
	return e.waitOrKill()
}

func (e *PyLLM) teardown() {
	e.started = false
	e.scanner = nil
	if e.stdin != nil {
		e.stdin.Close()
		e.stdin = nil
	}
	if e.stdout != nil {
		e.stdout.Close()
		e.stdout = nil
	}
	_ = e.waitOrKill()
}

func (e *PyLLM) waitOrKill() error {
	if e.proc == nil {
		return nil
	}
	done := make(chan error, 1)
	go func() { done <- e.proc.Wait() }()
	select {
	case err := <-done:
		e.proc = nil
		return err
	case <-time.After(5 * time.Second):
		e.proc.Process.Kill()
		return <-done
	}
}

func writeJSONLine(w io.Writer, v any) error {
	data, err := json.Marshal(v)
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(w, "%s\n", data)
	return err
}
