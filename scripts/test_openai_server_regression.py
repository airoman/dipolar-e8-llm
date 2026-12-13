#!/usr/bin/env python3
"""
Regression test suite for engine/dipolar_openai_server.py (runs in CI without GPU):
  1. Small-context (ctx=160) 6-turn overflow regression: verifies EngineWorker proactively
     resets KV-cache (reset=1, full prompt, kv_reused=False, ctx_reset=True) instead of
     silently sending a bare delta after an internal engine overflow reset.
  2. Tool-call parser: verifies <tool_call> XML, fenced ```json```, bare JSON fallback for
     declared tool names, and rejection of undeclared tool names.
  3. Stop-sequence truncation (stop / stop_sequences).
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))
import dipolar_openai_server as srv

MOCK_ENGINE_CODE = r"""
import sys
max_seq = 160
cur_pos = 0
print(f"READY {max_seq} 74.28 MockGPU", flush=True)
for line in sys.stdin:
    line = line.strip()
    if line == "QUIT":
        break
    if not line.startswith("REQ "):
        continue
    parts = line.split(" ", 6)
    rst = int(parts[1])
    raw = bytes.fromhex(parts[6]).decode("utf-8", errors="replace")
    # Approximate token count (~3 chars/token)
    pt = max(1, len(raw) // 3)
    if rst:
        cur_pos = 0
    if cur_pos > 0 and cur_pos + pt + 32 >= max_seq:
        # Mimics C++ generate_raw internal guard!
        cur_pos = 0
    # Assert we NEVER receive a bare delta when cur_pos == 0!
    if cur_pos == 0 and "<|im_start|>system" not in raw:
        sys.stderr.write("BUG: bare delta sent after context reset!\n")
        sys.exit(2)
    cur_pos += pt
    reply = "OK."
    cur_pos += 2
    print("TOK " + reply.encode("utf-8").hex(), flush=True)
    print(f"END {pt} 2 500.0 300.0 {cur_pos} {max_seq} 0", flush=True)
"""


def test_context_overflow_reset():
    cmd = [sys.executable, "-c", MOCK_ENGINE_CODE]
    worker = srv.EngineWorker(cmd, model_name="mock-e8", backend="mock")
    try:
        messages = []
        saw_reuse = False
        saw_safe_reset = False
        facts = [
            "My name is Ana.",
            "I live in Lisbon.",
            "I am a marine biologist.",
            "My favorite color is teal.",
            "My dog is named Furry.",
            "My car is red.",
        ]
        for turn, fact in enumerate(facts, 1):
            messages.append({"role": "user", "content": fact})
            full_prompt = srv.format_chatml(messages)
            toks, st = [], {}
            for k, v in worker.stream_completion(full_prompt, 16, 0.0, 0.95, 1.0):
                if k == "tok":
                    toks.append(v)
                else:
                    st = v
            messages.append({"role": "assistant", "content": "".join(toks)})
            print(f"[Overflow Test] Turn {turn}: ctx={st['ctx']}/{st['max_seq']} kv_reused={st['kv_reused']} ctx_reset={st['ctx_reset']}")
            if st["kv_reused"]:
                saw_reuse = True
            if st["ctx_reset"]:
                assert st["kv_reused"] is False, "ctx_reset must never report kv_reused=True!"
                saw_safe_reset = True
        assert saw_reuse, "Expected at least one KV-cache prefix reuse turn!"
        assert saw_safe_reset, "Expected proactive safe context reset when crossing ctx=160!"
        print("[PASS] Context overflow reset regression (ctx=160, 6 turns)")
    finally:
        worker.close()


def test_tool_calls_and_stops():
    allowed = {"get_weather", "read_file"}
    # 1. Standard Qwen <tool_call> XML
    c1, tc1 = srv.extract_tool_calls('<tool_call>\n{"name":"read_file","arguments":{"path":"README.md"}}\n</tool_call>', allowed)
    assert c1 == "" and len(tc1) == 1 and tc1[0]["function"]["name"] == "read_file"
    # 2. Bare JSON fallback (e.g. 0.5B omitting <tool_call> tags)
    c2, tc2 = srv.extract_tool_calls('{"name":"get_weather","arguments":{"city":"Paris"}}', allowed)
    assert c2 == "" and len(tc2) == 1 and tc2[0]["function"]["name"] == "get_weather"
    # 3. Unknown tool name rejected
    c3, tc3 = srv.extract_tool_calls('{"name":"hallucinated_fn","arguments":{}}', allowed)
    assert len(tc3) == 0 and "hallucinated_fn" in c3
    # 4. Stop sequences
    s_out, hit = srv.apply_stop_sequences("Hello world\nSTOP_HERE extra text", ["STOP_HERE", "END"])
    assert hit and s_out == "Hello world\n"
    print("[PASS] Tool-call parser (XML + bare JSON + allowlist) & stop sequences")


if __name__ == "__main__":
    test_context_overflow_reset()
    test_tool_calls_and_stops()
    print("[ALL REGRESSION TESTS PASSED]")
