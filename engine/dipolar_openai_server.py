#!/usr/bin/env python3
"""
Dipolar E8 LLM v1.3.0 — Zero-Dependency OpenAI-Compatible Local HTTP Server

Connects OpenCode, Continue, Cline, Roo Code, Aider, Open WebUI, and VS Code (BYOM)
directly to your local GPU-Resident Dense E8 + FWHT-64 engine (Vulkan 1.1+ or Apple Metal)
with:
  - GET  /v1/models
  - GET  /health
  - POST /v1/chat/completions (streaming SSE + non-streaming JSON)
  - Automatic GPU KV-cache prefix reuse across multi-turn conversations (zero re-prefill!)
  - Automatic Qwen2.5 / Qwen3 <tool_call>...</tool_call> -> OpenAI tool_calls JSON parser
  - Temperature, top_p, and repeat_penalty via GPU Top-256 stratified sampling (0 NaN)
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_tool_calls(
    text: str,
    allowed_names: set[str] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Parse <tool_call>{...}</tool_call> blocks (or bare/fenced JSON matching declared tool names) into OpenAI tool_calls."""
    calls: list[dict[str, Any]] = []

    def _try_add(raw_json: str) -> bool:
        try:
            obj = json.loads(raw_json)
            if not isinstance(obj, dict):
                return False
            name = str(obj.get("name", "")).strip()
            if not name or "arguments" not in obj:
                return False
            if allowed_names is not None and name not in allowed_names:
                return False
            args = obj.get("arguments", {})
            args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
            calls.append({
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            })
            return True
        except Exception:
            return False

    for m in TOOL_CALL_RE.finditer(text):
        _try_add(m.group(1))
    if calls:
        return TOOL_CALL_RE.sub("", text).strip(), calls

    # Fallback for small models (e.g. 0.5B-1.5B) that emit bare or ```json``` tool call JSON without <tool_call> tags
    for m in FENCED_JSON_RE.finditer(text):
        if _try_add(m.group(1)):
            return FENCED_JSON_RE.sub("", text).strip(), calls

    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        if _try_add(stripped):
            return "", calls

    return text.strip(), []


def apply_stop_sequences(text: str, stops: list[str]) -> tuple[str, bool]:
    """Truncate text at the earliest occurrence of any stop sequence."""
    if not stops:
        return text, False
    earliest = len(text)
    hit = False
    for s in stops:
        if not s:
            continue
        idx = text.find(s)
        if idx != -1 and idx < earliest:
            earliest = idx
            hit = True
    return text[:earliest], hit


def format_chatml(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> str:
    """Format OpenAI messages (+ optional OpenAI tools schema) into ChatML for Qwen2.5/Qwen3/SmolLM2."""
    parts: list[str] = []
    has_sys = any(m.get("role") == "system" for m in messages)
    tool_block = ""
    if tools:
        tool_defs = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
        tool_block = (
            "\n\n# Tools\nYou may call one or more functions to assist with the user query.\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            f"<tools>\n{tool_defs}\n</tools>\n"
            "For each function call, return a json object with function name and arguments within "
            '<tool_call></tool_call> XML tags:\n'
            '<tool_call>\n{"name": "<function-name>", "arguments": <args-json-object>}\n</tool_call>'
        )

    if not has_sys:
        parts.append(f"<|im_start|>system\nYou are a helpful, concise AI assistant.{tool_block}<|im_end|>\n")

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = "".join(
                c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"
            )
        if role == "system":
            parts.append(f"<|im_start|>system\n{content}{tool_block}<|im_end|>\n")
            tool_block = ""
        elif role == "tool":
            parts.append(f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n")
        elif role == "assistant" and msg.get("tool_calls"):
            tc_strs = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function", {})
                args = fn.get("arguments", "{}")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        pass
                tc_strs.append(f"<tool_call>\n{json.dumps({'name': fn.get('name', ''), 'arguments': args}, ensure_ascii=False)}\n</tool_call>")
            body = (content + "\n" if content else "") + "\n".join(tc_strs)
            parts.append(f"<|im_start|>assistant\n{body}<|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


class EngineWorker:
    """Manages a persistent --serve-stdio C++/Metal GPU-resident process with safe prefix KV-cache reuse."""

    def __init__(self, cmd: list[str], model_name: str, backend: str):
        self.cmd = cmd
        self.model_name = model_name
        self.backend = backend
        self.lock = threading.Lock()
        self.last_prompt_with_reply = ""
        self.last_ctx = 0
        self.gpu_name = "Unknown GPU"
        self.vram_mib = 0.0
        self.max_seq = 4096

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        ready_line = self.proc.stdout.readline()
        if not ready_line.startswith("READY "):
            raise RuntimeError(f"Engine failed to initialize (got: {ready_line!r})")
        parts = ready_line.strip().split(" ", 3)
        self.max_seq = int(parts[1])
        self.vram_mib = float(parts[2])
        self.gpu_name = parts[3] if len(parts) > 3 else "GPU"

    def close(self) -> None:
        with self.lock:
            if self.proc.poll() is None and self.proc.stdin is not None:
                try:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=3)
                except Exception:
                    self.proc.terminate()

    def stream_completion(
        self,
        full_prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        repeat_penalty: float,
    ):
        """Yields ('tok', str) chunks and finally ('end', stats_dict)."""
        with self.lock:
            assert self.proc.stdin is not None and self.proc.stdout is not None
            ctx_reset = False
            if self.last_prompt_with_reply and full_prompt.startswith(self.last_prompt_with_reply):
                delta = full_prompt[len(self.last_prompt_with_reply):]
                # Proactive overflow guard: never send a bare delta if KV-cache would overflow inside the engine!
                est_delta_toks = max(len(delta) // 2, 16) + 48
                if self.last_ctx + est_delta_toks >= self.max_seq:
                    reset = 1
                    send_prompt = full_prompt
                    ctx_reset = True
                else:
                    reset = 0
                    send_prompt = delta
            else:
                reset = 1
                send_prompt = full_prompt

            hex_prompt = send_prompt.encode("utf-8").hex()
            req_line = f"REQ {reset} {max_tokens} {temperature:.4f} {top_p:.4f} {repeat_penalty:.4f} {hex_prompt}\n"
            self.proc.stdin.write(req_line)
            self.proc.stdin.flush()

            reply_pieces: list[str] = []
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("GPU engine process exited unexpectedly")
                line = line.strip()
                if line.startswith("TOK "):
                    piece = bytes.fromhex(line[4:]).decode("utf-8", errors="replace")
                    reply_pieces.append(piece)
                    yield ("tok", piece)
                elif line.startswith("END "):
                    p = line.split()
                    new_ctx = int(p[5])
                    prev_ctx = self.last_ctx
                    self.last_ctx = new_ctx
                    # Defensive check: if engine reset internally despite reset==0, never report kv_reused=True
                    reused = (reset == 0)
                    if reused and new_ctx < prev_ctx:
                        reused = False
                        ctx_reset = True
                        self.last_prompt_with_reply = ""
                    else:
                        self.last_prompt_with_reply = full_prompt + "".join(reply_pieces)
                    stats = {
                        "prompt_tokens": int(p[1]),
                        "completion_tokens": int(p[2]),
                        "prefill_tps": float(p[3]),
                        "decode_tps": float(p[4]),
                        "ctx": new_ctx,
                        "max_seq": int(p[6]),
                        "nan": int(p[7]),
                        "kv_reused": reused,
                        "ctx_reset": ctx_reset,
                    }
                    yield ("end", stats)
                    return


def run_openai_server(
    engine_cmd: list[str],
    model_name: str,
    backend: str,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> None:
    print(f"[Dipolar Serve] Starting {backend} GPU-resident engine...", flush=True)
    worker = EngineWorker(engine_cmd, model_name=model_name, backend=backend)
    print(
        f"[Dipolar Serve] READY | GPU: {worker.gpu_name} | Packed E8: {worker.vram_mib:.2f} MiB | "
        f"FP16 KV Ctx: {worker.max_seq} | Model: {model_name}\n"
        f"[Dipolar Serve] OpenAI-compatible endpoint: http://{host}:{port}/v1\n"
        f"[Dipolar Serve] Connect OpenCode / Continue / Cline / Open WebUI -> baseURL: http://{host}:{port}/v1",
        flush=True,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[HTTP] {self.address_string()} - {fmt % args}\n")

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._send_cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors()
            self.end_headers()

        def do_GET(self) -> None:
            if self.path in ("/health", "/"):
                self._send_json(200, {
                    "status": "ok",
                    "engine": "dipolar-e8-llm-v1.3.0",
                    "backend": worker.backend,
                    "gpu": worker.gpu_name,
                    "packed_e8_mib": worker.vram_mib,
                    "max_seq": worker.max_seq,
                    "model": worker.model_name,
                })
            elif self.path.rstrip("/") == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": worker.model_name,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "dipolar-e8-llm",
                    }],
                })
            else:
                self._send_json(404, {"error": {"message": f"Unknown route: {self.path}"}})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": f"Unknown route: {self.path}"}})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {e}"}})
                return

            messages = body.get("messages", [])
            tools = body.get("tools")
            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 256)
            temperature = float(body.get("temperature", 0.0))
            top_p = float(body.get("top_p", 0.95))
            repeat_penalty = float(body.get("repeat_penalty", 1.05 if temperature > 0 else 1.0))
            stream = bool(body.get("stream", False))
            req_model = str(body.get("model") or worker.model_name)
            raw_stop = body.get("stop") or body.get("stop_sequences")
            stops: list[str] = [raw_stop] if isinstance(raw_stop, str) else (list(raw_stop) if isinstance(raw_stop, list) else [])

            full_prompt = format_chatml(messages, tools)
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            if stream and not tools and not stops:
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for kind, val in worker.stream_completion(full_prompt, max_tokens, temperature, top_p, repeat_penalty):
                    if kind == "tok":
                        chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": {"content": val}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    elif kind == "end":
                        final_chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "usage": {
                                "prompt_tokens": val["prompt_tokens"],
                                "completion_tokens": val["completion_tokens"],
                                "total_tokens": val["prompt_tokens"] + val["completion_tokens"],
                            },
                            "timings": val,
                        }
                        self.wfile.write(f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                return

            # Non-streaming (or tool-calling / stop-sequence handling)
            tokens: list[str] = []
            stats: dict[str, Any] = {}
            for kind, val in worker.stream_completion(full_prompt, max_tokens, temperature, top_p, repeat_penalty):
                if kind == "tok":
                    tokens.append(val)
                elif kind == "end":
                    stats = val

            full_text, _ = apply_stop_sequences("".join(tokens), stops)
            allowed_names: set[str] | None = None
            if tools:
                allowed_names = {
                    str(t.get("function", {}).get("name", "")).strip()
                    for t in tools
                    if isinstance(t, dict) and isinstance(t.get("function"), dict)
                }
                allowed_names.discard("")
            cleaned, tool_calls = extract_tool_calls(full_text, allowed_names=allowed_names) if tools else (full_text, [])

            if stream:
                # Stream parsed tool_calls or text as OpenAI SSE
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                delta: dict[str, Any] = {"role": "assistant"}
                if cleaned:
                    delta["content"] = cleaned
                if tool_calls:
                    delta["tool_calls"] = [{"index": i, **tc} for i, tc in enumerate(tool_calls)]
                chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": "tool_calls" if tool_calls else "stop"}],
                    "timings": stats,
                }
                self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            msg_obj: dict[str, Any] = {"role": "assistant", "content": cleaned or (None if tool_calls else "")}
            if tool_calls:
                msg_obj["tool_calls"] = tool_calls
            self._send_json(200, {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": req_model,
                "choices": [{
                    "index": 0,
                    "message": msg_obj,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                }],
                "usage": {
                    "prompt_tokens": stats.get("prompt_tokens", 0),
                    "completion_tokens": stats.get("completion_tokens", 0),
                    "total_tokens": stats.get("prompt_tokens", 0) + stats.get("completion_tokens", 0),
                },
                "timings": stats,
            })

    server = ThreadingHTTPServer((host, port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Dipolar Serve] Shutting down...", flush=True)
    finally:
        server.server_close()
        worker.close()
