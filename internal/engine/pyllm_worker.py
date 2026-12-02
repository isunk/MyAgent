"""Resident inference worker for MyAgent.

The Go agent embeds this script and drives it through its own stdio using a
line-delimited JSON protocol. Keeping the model loaded in one long-lived process
matters: loading the weights dominates every other cost, so forking a fresh
interpreter per turn would multiply that cost by the number of turns.

Protocol
--------
worker  ->  {"ready": true, "model": "...", "n_ctx": 1024, "threads": 1,
             "load_seconds": 31.7}
client  ->  {"id": 1, "prompt": "...", "max_tokens": 256, "temperature": 0.0,
             "top_p": 1.0, "stop": ["..."]}
worker  ->  {"id": 1, "text": "...", "prompt_tokens": 41, "gen_tokens": 12,
             "seconds": 6.2, "tokens_per_second": 1.9, "error": null}

An empty line or {"action": "quit"} ends the worker. Every request is answered
even when it fails: the worker stays up and reports through "error".
"""

from __future__ import annotations

import json
import sys
import time


def emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def load_worker(cfg: dict):
    from llama_cpp import Llama

    t0 = time.time()
    kwargs = dict(
        model_path=cfg["model"],
        n_ctx=int(cfg.get("n_ctx", 1024)),
        n_batch=int(cfg.get("n_batch", 32)),
        n_threads=max(1, int(cfg.get("n_threads", 1))),
        n_threads_batch=max(1, int(cfg.get("n_threads", 1))),
        n_gpu_layers=0,
        use_mmap=True,
        use_mlock=False,
        verbose=False,
    )
    # An unexpected context length can be rejected by the model's own limit.
    try:
        llm = Llama(**kwargs)
    except Exception:
        kwargs["n_ctx"] = 512
        kwargs["n_batch"] = 32
        llm = Llama(**kwargs)
    return llm, time.time() - t0


def complete(llm, req: dict) -> dict:
    params = dict(
        prompt=req.get("prompt", ""),
        max_tokens=int(req.get("max_tokens", 256)),
        temperature=float(req.get("temperature", 0.0)),
        top_p=float(req.get("top_p", 1.0)),
        top_k=int(req.get("top_k", 40)),
        echo=False,
        stream=False,
        repeat_penalty=1.05,
    )
    stop = req.get("stop")
    if stop:
        params["stop"] = list(stop)

    t0 = time.time()
    out = llm.create_completion(**params)
    seconds = time.time() - t0

    text = ""
    usage = {}
    if isinstance(out, dict):
        choices = out.get("choices") or []
        if choices:
            text = choices[0].get("text", "") or ""
        usage = out.get("usage") or {}
        if not usage and "prompt_tokens" in out:
            usage = {k: out[k] for k in ("prompt_tokens", "completion_tokens") if k in out}

    gen_tokens = int(usage.get("completion_tokens", 0) or 0)
    rate = (gen_tokens / seconds) if seconds > 0 else 0.0
    return {
        "id": req.get("id"),
        "text": text,
        "prompt_tokens": usage.get("prompt_tokens"),
        "gen_tokens": gen_tokens,
        "seconds": round(seconds, 3),
        "tokens_per_second": round(rate, 2),
        "error": None,
    }


def main() -> int:
    first = sys.stdin.readline()
    if not first:
        return 1
    try:
        cfg = json.loads(first)
    except json.JSONDecodeError as exc:
        emit({"ready": False, "error": f"bad config line: {exc}"})
        return 1

    try:
        llm, load_seconds = load_worker(cfg)
    except Exception as exc:
        emit({"ready": False, "error": f"model load failed: {exc}"})
        return 2

    emit({
        "ready": True,
        "model": cfg.get("model", ""),
        "n_ctx": int(cfg.get("n_ctx", 1024)),
        "threads": int(cfg.get("n_threads", 1)),
        "load_seconds": round(load_seconds, 2),
    })

    while True:
        line = sys.stdin.readline()
        if not line:
            return 0
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            emit({"id": None, "error": f"bad request line: {exc}", "text": ""})
            continue
        if req.get("action") == "quit":
            return 0
        try:
            resp = complete(llm, req)
        except Exception as exc:  # keep the worker alive across bad prompts
            resp = {"id": req.get("id"), "text": "", "error": f"completion failed: {exc}"}
        emit(resp)
        if resp.get("tokens_per_second") is not None:
            sys.stderr.write(
                json.dumps({
                    "gen_tokens": resp.get("gen_tokens"),
                    "seconds": resp.get("seconds"),
                    "tokens_per_second": resp.get("tokens_per_second"),
                }) + "\n"
            )
            sys.stderr.flush()
        if resp.get("error"):
            sys.stderr.write(f"request {resp.get('id')}: {resp['error']}\n")
            sys.stderr.flush()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:
        sys.exit(0)
    except KeyboardInterrupt:
        sys.exit(0)
