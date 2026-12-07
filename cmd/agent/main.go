// Command agent is the MyAgent offline AI agent: chat plus retrieval over a
// local knowledge base, driven by an external inference backend.
package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"

	"github.com/isunk/MyAgent/internal/agent"
	"github.com/isunk/MyAgent/internal/chat"
	"github.com/isunk/MyAgent/internal/config"
	"github.com/isunk/MyAgent/internal/engine"
	"github.com/isunk/MyAgent/internal/rag"
	"github.com/isunk/MyAgent/internal/server"
)

const version = "myagent 0.2.0 (chat + rag)"

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	var err error
	switch os.Args[1] {
	case "serve":
		err = cmdServe(os.Args[2:])
	case "chat":
		err = cmdChat(os.Args[2:])
	case "rag":
		err = cmdRAG(os.Args[2:])
	case "version":
		fmt.Println(version)
	default:
		usage()
		os.Exit(2)
	}
	if err != nil {
		log.Fatal(err)
	}
}

func usage() {
	fmt.Println(`MyAgent - offline AI agent (chat + RAG)

用法:
  myagent serve      [-c config.json] [--addr :11434] [--model model.gguf]   启动 HTTP API
  myagent chat       [-c config.json] [--model model.gguf]                  交互式命令行聊天
  myagent rag add    [--file PATH | -] [--source NAME]  导入知识
  myagent rag search <query> [--top-k N]               检索知识
  myagent rag list                                  统计知识库
  myagent version

完全离线，纯 CPU。模型已内置于二进制，零参数零外部文件即可启动；
--model 指定外部 GGUF 时改用外部模型。`)
}

type app struct {
	cfg config.Config
	a   *agent.Agent
	kb  *rag.KB
}

// open builds the engine, knowledge base and agent from a config.
func open(cfg config.Config, quiet bool) (*app, error) {
	dataDir := cfg.AbsDataDir()
	if err := os.MkdirAll(filepath.Join(dataDir, "models"), 0o755); err != nil {
		return nil, err
	}
	if err := os.MkdirAll(filepath.Dir(cfg.KBPath()), 0o755); err != nil {
		return nil, err
	}
	kb, err := rag.New(cfg.KBPath())
	if err != nil {
		return nil, fmt.Errorf("open knowledge base: %w", err)
	}

	eng, err := buildEngine(cfg, quiet)
	if err != nil {
		kb.Close()
		return nil, err
	}

	a := agent.New(chat.NewSession(eng, cfg.MaxTokens, ""), kb, agent.Options{
		RAGEnabled:    cfg.RAGEnabled,
		TopK:          cfg.RAGTopK,
		MaxChunkBytes: 400,
	})
	if !quiet {
		log.Printf("engine: %s", eng.Describe())
	}
	return &app{cfg: cfg, a: a, kb: kb}, nil
}

// buildEngine constructs the inference backend. quiet suppresses llama.cpp log
// output, used by the interactive chat mode which streams only the reply.
func buildEngine(cfg config.Config, quiet bool) (engine.Engine, error) {
	return engine.NewLlama(engine.LlamaConfig{
		Model:         cfg.ResolveModel(),
		ModelExplicit: cfg.ModelExplicit,
		Nctx:          cfg.ContextSize,
		NBatch:        32,
		Threads:       cfg.Threads,
		Temperature:   float64(cfg.Temperature),
		TopP:          0.9,
		TopK:          40,
		Stop:          []string{chat.End},
		Quiet:         quiet,
	})
}

// startEngine warms up backends that need it, so a broken backend fails at
// startup rather than on the first turn.
func startEngine(ctx context.Context, eng engine.Engine) error {
	s, ok := eng.(engine.Starter)
	if !ok {
		return nil
	}
	return s.Start(ctx)
}

func cmdServe(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ExitOnError)
	cfgPath := fs.String("c", "config.json", "config file")
	addr := fs.String("addr", "", "listen address override")
	model := fs.String("model", "", "external GGUF model path (overrides the built-in model)")
	fs.Parse(args)

	cfg, err := config.Load(*cfgPath)
	if err != nil {
		return err
	}
	if *addr != "" {
		cfg.ListenAddr = *addr
	}
	if *model != "" {
		cfg.Model = *model
		cfg.ModelExplicit = true
	}
	ap, err := open(cfg, false)
	if err != nil {
		return err
	}
	defer ap.a.Session.Engine.Close()
	defer ap.kb.Close()

	engineRef := ap.a.Session.Engine
	api := server.New(server.Config{
		Model:        cfg.ResolveModel(),
		Context:      cfg.ContextSize,
		MaxTokens:    cfg.MaxTokens,
		EngineStatus: func() string { return engineRef.Describe() },
	}, ap.a, ap.kb)

	srv := &http.Server{Addr: cfg.ListenAddr, Handler: api.Handler()}
	go func() {
		log.Printf("MyAgent listening on http://%s", cfg.ListenAddr)
		if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatal(err)
		}
	}()

	go func() {
		if err := startEngine(context.Background(), engineRef); err != nil {
			log.Printf("engine start failed: %v", err)
		}
	}()

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	<-stop
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	return srv.Shutdown(ctx)
}

func cmdChat(args []string) error {
	fs := flag.NewFlagSet("chat", flag.ExitOnError)
	cfgPath := fs.String("c", "config.json", "config file")
	model := fs.String("model", "", "external GGUF model path (overrides the built-in model)")
	fs.Parse(args)

	cfg, err := config.Load(*cfgPath)
	if err != nil {
		return err
	}
	if *model != "" {
		cfg.Model = *model
		cfg.ModelExplicit = true
	}
	ap, err := open(cfg, true)
	if err != nil {
		return err
	}
	defer ap.a.Session.Engine.Close()
	defer ap.kb.Close()

	modelLabel := filepath.Base(cfg.ResolveModel())
	if modelLabel == "" || modelLabel == "." {
		modelLabel = "内置模型"
	}
	thinkState := "开"
	if !ap.a.Session.ThinkEnabled() {
		thinkState = "关"
	}
	fmt.Printf("MyAgent 交互模式 · %s · 思考:%s · 每轮上限:%d token · 输入 'exit' 退出\n",
		modelLabel, thinkState, ap.a.Session.MaxTokens())
	sc := bufio.NewScanner(os.Stdin)
	for {
		fmt.Print("\n你> ")
		if !sc.Scan() {
			break
		}
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		if line == "exit" || line == "quit" {
			break
		}
		// In-chat slash commands tune the session without reaching the model.
		if strings.HasPrefix(line, "/") && handleSlash(line, ap.a.Session) {
			continue
		}
		// The reply is printed while it is being generated; the session keeps
		// the finished text for history. Only a failed turn is reported, on
		// stderr, so the terminal stays clean on success.
		fmt.Print("\n助手> ")
		printer := newThinkPrinter()
		if _, err := ap.a.Reply(context.Background(), line, printer.emit); err != nil {
			log.Printf("助手回复中断：%v", err)
		}
		printer.flush()
		fmt.Println()
	}
	return nil
}

// handleSlash processes an in-chat slash command against the session. It
// returns true when the line was a command, so the chat loop continues without
// sending it to the model. Unknown commands return false so they fall through
// to the model as ordinary user input.
func handleSlash(line string, sess *chat.Session) bool {
	fields := strings.Fields(line)
	switch fields[0] {
	case "/think", "/no_think":
		on := fields[0] == "/think"
		if len(fields) > 1 {
			switch fields[1] {
			case "on":
				on = true
			case "off":
				on = false
			default:
				fmt.Printf("用法: /think [on|off] · 或 /no_think\n")
				return true
			}
		}
		sess.SetThink(on)
		label := "开启"
		if !on {
			label = "关闭"
		}
		fmt.Printf("思考模式: %s\n", label)
		return true
	case "/maxtok":
		if len(fields) < 2 {
			fmt.Printf("用法: /maxtok N · 当前 %d\n", sess.MaxTokens())
			return true
		}
		n, err := strconv.Atoi(fields[1])
		if err != nil || n < 1 {
			fmt.Printf("无效 token 上限: %s\n", fields[1])
			return true
		}
		sess.SetMaxTok(n)
		fmt.Printf("每轮 token 上限: %d\n", n)
		return true
	case "/status":
		on := "开"
		if !sess.ThinkEnabled() {
			on = "关"
		}
		fmt.Printf("思考:%s · 每轮上限:%d token\n", on, sess.MaxTokens())
		return true
	case "/clear":
		sess.Clear()
		fmt.Printf("上下文已清空，可开始新话题\n")
		return true
	case "/help":
		fmt.Printf("可用命令: /think [on|off]  /no_think  /maxtok N  /status  /clear  /help  exit\n")
		return true
	}
	return false
}

const (
	ansiGrey  = "\x1b[90m"
	ansiReset = "\x1b[0m"
	// thinkOpen and thinkClose delimit the model's reasoning block. They are
	// built from parts so neither literal appears as one contiguous token in
	// source, and so the close tag is never confused with the open tag.
	thinkOpen  = "<" + "think" + ">"
	thinkClose = "<" + "/" + "think" + ">"
	// maxTag is the longest tag length; a trailing run shorter than this may be
	// the start of a tag that the next streamed piece completes.
	maxTag = len(thinkClose)
)

// thinkPrinter prints the streamed reply, stripping the model's reasoning
// delimiters and dimming the reasoning text as it arrives. Nothing is held
// back, so reasoning text appears the moment it is generated and the turn never
// stalls on the block. A trailing run that could begin a tag is carried to the
// next piece, so a tag split across token boundaries is still recognised.
type thinkPrinter struct {
	inThink bool
	carry   string
}

func newThinkPrinter() *thinkPrinter {
	return &thinkPrinter{}
}

func (p *thinkPrinter) emit(delta string) {
	s := p.carry + delta
	p.carry = ""
	for len(s) > 0 {
		switch {
		case strings.HasPrefix(s, thinkOpen):
			p.inThink = true
			fmt.Print(ansiGrey)
			s = s[len(thinkOpen):]
			continue
		case strings.HasPrefix(s, thinkClose):
			p.inThink = false
			fmt.Print(ansiReset)
			s = s[len(thinkClose):]
			continue
		}
		if next := tagIndex(s); next >= 0 {
			fmt.Print(s[:next])
			s = s[next:]
			continue
		}
		// No complete tag ahead: emit everything except a possible tag prefix
		// at the tail, which is carried to the next piece.
		if k := tagPrefixLen(s); k > 0 {
			p.carry = s[len(s)-k:]
			s = s[:len(s)-k]
		}
		if s != "" {
			fmt.Print(s)
		}
		return
	}
}

// tagIndex returns the position of the next think tag in s, or -1 when the
// piece holds no complete tag.
func tagIndex(s string) int {
	io := strings.Index(s, thinkOpen)
	ic := strings.Index(s, thinkClose)
	switch {
	case io < 0 && ic < 0:
		return -1
	case io < 0:
		return ic
	case ic < 0:
		return io
	case io < ic:
		return io
	default:
		return ic
	}
}

// tagPrefixLen reports how many trailing bytes of s could begin a think tag.
// It never returns a full tag length: a complete tag is found by tagIndex.
func tagPrefixLen(s string) int {
	if len(s) >= maxTag {
		for l := maxTag - 1; l >= 1; l-- {
			if isTagPrefix(s[len(s)-l:]) {
				return l
			}
		}
		return 0
	}
	for l := len(s); l >= 1; l-- {
		if isTagPrefix(s[len(s)-l:]) {
			return l
		}
	}
	return 0
}

func isTagPrefix(tail string) bool {
	return strings.HasPrefix(thinkOpen, tail) || strings.HasPrefix(thinkClose, tail)
}

func (p *thinkPrinter) flush() {
	p.carry = ""
	if p.inThink {
		fmt.Print(ansiReset)
		p.inThink = false
	}
}

func cmdRAG(args []string) error {
	if len(args) == 0 {
		usage()
		return fmt.Errorf("rag: 需要子命令 (add | search | list)")
	}
	sub, rest := args[0], args[1:]
	cfg, err := config.Load("config.json")
	if err != nil {
		return err
	}

	switch sub {
	case "list":
		_ = cfg
		return ragList()

	case "add":
		fs := flag.NewFlagSet("rag add", flag.ExitOnError)
		file := fs.String("file", "-", "text file to ingest (or - for stdin)")
		source := fs.String("source", "", "chunk source label")
		chunkSize := fs.Int("chunk-size", 700, "chunk size in bytes")
		fs.Parse(rest)
		return ragAdd(*file, *source, *chunkSize)

	case "search":
		if len(rest) == 0 {
			return fmt.Errorf("rag search: 需要查询文本")
		}
		return ragSearch(strings.Join(rest, " "))

	default:
		usage()
		return fmt.Errorf("rag: 未知子命令 %q", sub)
	}
}

func ragAdd(file, source string, chunkSize int) error {
	var reader io.Reader
	var src string
	if file == "-" {
		reader = os.Stdin
		src = "stdin"
	} else {
		f, err := os.Open(file)
		if err != nil {
			return err
		}
		defer f.Close()
		reader = f
		src = filepath.Base(file)
	}
	data, err := io.ReadAll(reader)
	if err != nil {
		return err
	}
	if source == "" {
		source = src
	}
	if chunkSize <= 0 {
		chunkSize = 700
	}
	kb, err := rag.New(cfgKBPath())
	if err != nil {
		return err
	}
	defer kb.Close()
	n, err := kb.AddDocument(string(data), source, chunkSize)
	if err != nil {
		return err
	}
	fmt.Printf("已添加 %d 个分块（共 %d）\n", n, kb.Count())
	return nil
}

func ragSearch(query string) error {
	kb, err := rag.New(cfgKBPath())
	if err != nil {
		return err
	}
	defer kb.Close()
	res := kb.Search(query, 3)
	if len(res) == 0 {
		fmt.Println("无结果")
		return nil
	}
	for _, c := range res {
		fmt.Printf("[%s] (%s)\n%s\n\n", c.ID, c.Source, truncate(c.Text, 400))
	}
	return nil
}

func ragList() error {
	kb, err := rag.New(cfgKBPath())
	if err != nil {
		return err
	}
	defer kb.Close()
	fmt.Printf("知识库分块数: %d\n", kb.Count())
	return nil
}

func cfgKBPath() string {
	cfg, _ := config.Load("config.json")
	return cfg.KBPath()
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
