// Command agent is the MyAgent offline AI agent single binary.
package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"

	"github.com/isunk/MyAgent/internal/agent"
	"github.com/isunk/MyAgent/internal/chat"
	"github.com/isunk/MyAgent/internal/config"
	"github.com/isunk/MyAgent/internal/llm"
	"github.com/isunk/MyAgent/internal/memory"
	"github.com/isunk/MyAgent/internal/modelreg"
	"github.com/isunk/MyAgent/internal/rag"
	"github.com/isunk/MyAgent/internal/server"
	"github.com/isunk/MyAgent/internal/tools"
)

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
	case "download":
		err = cmdDownload(os.Args[2:])
	case "models":
		err = cmdModels(os.Args[2:])
	case "info":
		err = cmdInfo(os.Args[2:])
	case "version":
		fmt.Println(version())
	default:
		usage()
		os.Exit(2)
	}
	if err != nil {
		log.Fatal(err)
	}
}

func usage() {
	fmt.Println(`MyAgent — 离线 AI Agent（单个可执行文件）

用法:
  myagent serve   [-c config.json] [--addr :11434]     启动 HTTP API + Web UI
  myagent chat    [-c config.json] [--model <gguf>]    交互式命令行聊天
  myagent download [--name x.gguf] <url>               下载 GGUF 模型
  myagent models  [-c config.json]                     列出已注册模型
  myagent info    <model.gguf>                         查看 GGUF 模型元信息

内置模型: 支持 Qwen2/Qwen3 GGUF 文件（默认内置 qwen3 0.8B 指引）。
零外部运行时依赖，纯 CPU，完全离线。`)
}

func version() string { return "myagent 0.1.0 (qwen3-0.8b builtin)" }

func loadConfig(cfgPath string) (config.Config, error) {
	return config.Load(cfgPath)
}

func cmdServe(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ExitOnError)
	cfgPath := fs.String("c", "config.json", "config file")
	addr := fs.String("addr", "", "listen address override")
	fs.Parse(args)

	cfg, err := loadConfig(*cfgPath)
	if err != nil {
		return err
	}
	if *addr != "" {
		cfg.ListenAddr = *addr
	}

	dataDir := cfg.AbsDataDir()
	os.MkdirAll(filepath.Join(dataDir, "models"), 0o755)
	os.MkdirAll(filepath.Join(dataDir, "memory"), 0o755)
	os.MkdirAll(filepath.Join(dataDir, "kb"), 0o755)

	reg, err := modelreg.New(filepath.Join(dataDir, "models"))
	if err != nil {
		return err
	}
	mem, err := memory.New(filepath.Join(dataDir, "memory", "memories.jsonl"))
	if err != nil {
		return err
	}
	defer mem.Close()
	kb, err := rag.New(filepath.Join(dataDir, "kb", "kb.json"))
	if err != nil {
		return err
	}
	defer kb.Close()

	srv, err := server.New(cfg, reg, mem, kb)
	if err != nil {
		return err
	}

	s := &http.Server{Addr: cfg.ListenAddr, Handler: srv.Handler()}
	go func() {
		log.Printf("MyAgent listening on http://%s", cfg.ListenAddr)
		if err := s.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatal(err)
		}
	}()

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	<-stop
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	return s.Shutdown(ctx)
}

func cmdChat(args []string) error {
	fs := flag.NewFlagSet("chat", flag.ExitOnError)
	cfgPath := fs.String("c", "config.json", "config file")
	modelPath := fs.String("model", "", "GGUF model path override")
	fs.Parse(args)

	cfg, err := loadConfig(*cfgPath)
	if err != nil {
		return err
	}
	if *modelPath != "" {
		cfg.Model = *modelPath
	}

	dataDir := cfg.AbsDataDir()
	mem, err := memory.New(filepath.Join(dataDir, "memory", "memories.jsonl"))
	if err != nil {
		return err
	}
	defer mem.Close()
	kb, err := rag.New(filepath.Join(dataDir, "kb", "kb.json"))
	if err != nil {
		return err
	}
	defer kb.Close()

	mpath := *modelPath
	if mpath == "" {
		reg, err := modelreg.New(filepath.Join(dataDir, "models"))
		if err != nil {
			return err
		}
		if name := reg.Active(); name != "" {
			if m, ok := reg.Get(name); ok {
				mpath = m.Path
			}
		}
	}
	if mpath == "" {
		return fmt.Errorf("no model selected (use --model or 'download')")
	}
	if _, err := os.Stat(mpath); err != nil {
		return fmt.Errorf("model not found: %s (run 'download' first)", mpath)
	}

	log.Printf("loading model %s ...", mpath)
	model, err := llm.Load(mpath, cfg.Threads)
	if err != nil {
		return err
	}
	sampler := llm.SamplerConfig{Temperature: cfg.Temperature, TopP: cfg.TopP, TopK: cfg.TopK}
	sess := chat.NewSession(model, cfg.ContextSize, sampler, cfg.MaxTokens, "")
	reg := tools.NewRegistry(cfg.Workspace, mem, kb)
	a := agent.New(sess, reg, mem, kb, agent.Options{
		MaxToolIterations: 6, ToolsEnabled: cfg.ToolsEnabled,
		MemoryEnabled: cfg.MemoryEnabled, RAGEnabled: cfg.RAGEnabled,
		UseMemoryRecall: cfg.MemoryEnabled, UseRAGContext: cfg.RAGEnabled,
	}, "")

	fmt.Printf("MyAgent 交互模式 · 模型 %s · 输入 'exit' 退出\n", filepath.Base(mpath))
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
		fmt.Print("\n助手> ")
		text, err := a.Reply(line, func(delta string) { fmt.Print(delta) })
		if err != nil {
			fmt.Printf(" [error: %v]", err)
		}
		_ = text
		fmt.Println()
	}
	return nil
}

func cmdDownload(args []string) error {
	fs := flag.NewFlagSet("download", flag.ExitOnError)
	name := fs.String("name", "", "output model file name")
	cfgPath := fs.String("c", "config.json", "config file")
	fs.Parse(args)
	if fs.NArg() < 1 {
		return fmt.Errorf("usage: download [-name x.gguf] <url>")
	}
	cfg, err := loadConfig(*cfgPath)
	if err != nil {
		return err
	}
	reg, err := modelreg.New(filepath.Join(cfg.AbsDataDir(), "models"))
	if err != nil {
		return err
	}
	url := fs.Arg(0)
	last := strings.Split(strings.Split(url, "?")[0], "/")
	file := last[len(last)-1]
	if *name != "" {
		file = *name
	}
	fmt.Printf("下载 %s -> %s\n", url, file)
	m, err := reg.Download(file, url, func(done, total int64) {
		if total > 0 {
			fmt.Printf("\r  %d / %d MB (%.0f%%)", done/1024/1024, total/1024/1024, 100*float64(done)/float64(total))
		} else {
			fmt.Printf("\r  %d MB", done/1024/1024)
		}
	})
	if err != nil {
		return err
	}
	fmt.Printf("\n完成: %s (%.1f MB)\n", m.Name, float64(m.Size)/1024/1024)
	return nil
}

func cmdModels(args []string) error {
	fs := flag.NewFlagSet("models", flag.ExitOnError)
	cfgPath := fs.String("c", "config.json", "config file")
	fs.Parse(args)
	cfg, err := loadConfig(*cfgPath)
	if err != nil {
		return err
	}
	reg, err := modelreg.New(filepath.Join(cfg.AbsDataDir(), "models"))
	if err != nil {
		return err
	}
	fmt.Printf("激活模型: %s\n", reg.Active())
	for _, m := range reg.List() {
		mark := " "
		if m.Name == reg.Active() {
			mark = "*"
		}
		fmt.Printf("%s %-40s %8.1f MB  %s/%s\n", mark, m.Name, float64(m.Size)/1024/1024, m.Family, m.Quant)
	}
	return nil
}

func cmdInfo(args []string) error {
	fs := flag.NewFlagSet("info", flag.ExitOnError)
	fs.Parse(args)
	if fs.NArg() < 1 {
		return fmt.Errorf("usage: info <model.gguf>")
	}
	model, err := llm.Load(fs.Arg(0), 1)
	if err != nil {
		return err
	}
	p := model.P
	fmt.Printf("架构: %s\n层数: %d\n嵌入维度: %d\nFFN维度: %d\n注意力头: %d (KV %d)\n头维度: %d\n上下文: %d\n词表: %d\nQK-Norm: %v\n",
		p.Arch, p.NLayers, p.NEmb, p.NFF, p.NHead, p.NHeadKV, p.HeadDim, p.NCtx, p.VocabSize, p.QKNorm)
	fmt.Printf("BOS=%d EOS=%d 特殊标记: im_start=%d im_end=%d\n", model.Tok.BosID, model.Tok.EosID, model.Tok.ImStartID, model.Tok.ImEndID)
	return nil
}
