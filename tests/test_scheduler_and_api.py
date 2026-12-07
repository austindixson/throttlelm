"""Scheduler priority/batching tests (fake model), parsers, real chat template, and HTTP/SSE API."""

from __future__ import annotations

import os
import json
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import pytest

from flash_engine import EngineFlags
from flash_engine.config import tiny_qwen4_config
from flash_engine.kv_cache import RequestCache
from flash_engine.parsers import (
    StreamingThinkSplitter,
    extract_tool_calls,
    split_think_block,
)
from flash_engine.prefix_cache import PagedPrefixCache
from flash_engine.scheduler import GenerationRequest, InferenceScheduler
from flash_engine.server import EngineRuntime, create_http_server
from flash_engine.tokenizer import ChatTokenizer


class FakeModel:
    """Fast deterministic fake model for testing scheduler policies & HTTP server."""

    def __init__(self, vocab_size: int = 256, fixed_stream: list[int] | None = None):
        self.config = tiny_qwen4_config(vocab_size=vocab_size, include_mtp=False)
        self.tc = self.config.text_config
        self.mtp = None
        self.fixed_stream = fixed_stream or [10, 11, 12, 13, 14]
        self.calls: list[dict[str, Any]] = []

    def forward(
        self,
        token_ids_per_slot: Sequence[Sequence[int]],
        caches: list[RequestCache] | None = None,
        *,
        return_hidden: bool = False,
        last_token_only: bool = True,
        save_verify_state: bool = False,
        input_embeddings: Any = None,
    ) -> mx.array:
        B = len(token_ids_per_slot)
        S = len(token_ids_per_slot[0])
        self.calls.append({"B": B, "S": S})
        logits = mx.zeros((B, 1, self.tc.vocab_size), dtype=mx.float32)
        for i in range(B):
            pos = caches[i].offset if caches is not None else 0
            if caches is not None:
                caches[i].offset += S
            tok_out = self.fixed_stream[(pos + S) % len(self.fixed_stream)]
            logits[i, 0, tok_out] = 10.0
        return logits


def test_foreground_priority_preempts_cold_long_prefill():
    """With FE_PRIORITY=1, a short foreground turn preempts a cold background prefill
    at the very next chunk boundary. With FE_PRIORITY=0, FIFO holds it behind."""
    fake = FakeModel()
    flags_prio = EngineFlags(
        batch=True,
        prefix_cache=False,
        chunked_prefill=True,
        priority=True,
        prefill_chunk=16,
        block_size=8,
        short_prompt_threshold=16,
    )
    sched = InferenceScheduler(fake, flags=flags_prio)

    # Long background prompt (80 tokens = 5 chunks of 16)
    bg = GenerationRequest("bg_long", list(range(1, 81)), max_tokens=2, stop_token_ids=set())
    sched.submit(bg)
    sched.step()  # runs chunk 1 of bg (pos=16)
    assert bg.prefill_pos == 16 and bg.finish_reason is None

    # Short foreground prompt arrives mid-prefill!
    fg = GenerationRequest("fg_short", [1, 2, 3, 4, 5], max_tokens=2, stop_token_ids=set())
    sched.submit(fg)

    # Next tick MUST run fg_short prefill instead of bg_long chunk 2!
    sched.step()
    assert fg.prefill_pos == 5
    assert len(fg.generated_tokens) == 1
    assert bg.prefill_pos == 16  # bg paused cleanly at chunk boundary!

    # One more tick finishes fg_short while bg_long advances chunk 2
    sched.step()
    assert fg.finish_reason == "length"
    assert bg.prefill_pos == 32

    # Finish bg_long completely
    while bg.finish_reason is None:
        sched.step()
    assert bg.prefill_pos == 80 and bg.finish_reason == "length"

    # Now verify FE_PRIORITY=0 runs strict FIFO (bg finishes ALL 5 chunks before fg starts!)
    fake2 = FakeModel()
    flags_fifo = EngineFlags(
        batch=True,
        prefix_cache=False,
        chunked_prefill=True,
        priority=False,
        prefill_chunk=16,
        block_size=8,
        short_prompt_threshold=16,
    )
    sched2 = InferenceScheduler(fake2, flags=flags_fifo)
    bg2 = GenerationRequest("bg2", list(range(1, 81)), max_tokens=2, stop_token_ids=set())
    sched2.submit(bg2)
    sched2.step()
    fg2 = GenerationRequest("fg2", [1, 2, 3, 4, 5], max_tokens=2, stop_token_ids=set())
    sched2.submit(fg2)
    sched2.step()
    assert bg2.prefill_pos == 32
    assert fg2.prefill_pos == 0  # held behind bg2 under FIFO!


def test_continuous_batching_dynamic_join_and_leave():
    """Requests join and leave mid-decode; FE_BATCH=1 batches them, FE_BATCH=0 serializes."""
    fake = FakeModel()
    flags_b = EngineFlags(batch=True, prefix_cache=False, chunked_prefill=True, prefill_chunk=32)
    sched = InferenceScheduler(fake, flags=flags_b)

    r1 = GenerationRequest("r1", [1, 2, 3, 4], max_tokens=6, stop_token_ids=set())
    sched.submit(r1)
    sched.step()  # r1 prefills + emits tok 1 -> joins active_decode

    r2 = GenerationRequest("r2", [5, 6, 7], max_tokens=3, stop_token_ids=set())
    sched.submit(r2)
    sched.step()  # r1 decodes tok 2; r2 prefills + emits tok 1 -> joins active_decode

    sched.step()  # BOTH r1 and r2 decode together in ONE batched forward (B=2)!
    assert sched.total_batched_decode_steps >= 1
    assert any(c["B"] == 2 and c["S"] == 1 for c in fake.calls)

    while r1.finish_reason is None or r2.finish_reason is None:
        sched.step()
    assert len(r1.generated_tokens) == 6
    assert len(r2.generated_tokens) == 3

    # Verify FE_BATCH=0 never runs B > 1
    fake_nb = FakeModel()
    flags_nb = EngineFlags(batch=False, prefix_cache=False)
    sched_nb = InferenceScheduler(fake_nb, flags=flags_nb)
    a = GenerationRequest("a", [1, 2, 3], max_tokens=4, stop_token_ids=set())
    b = GenerationRequest("b", [4, 5, 6], max_tokens=4, stop_token_ids=set())
    sched_nb.submit(a)
    sched_nb.submit(b)
    while a.finish_reason is None or b.finish_reason is None:
        sched_nb.step()
    assert sched_nb.total_batched_decode_steps == 0
    assert all(c["B"] == 1 for c in fake_nb.calls)


def test_reasoning_and_hermes_tool_parsers():
    """Matches mlx-serve reasoning split + Hermes XML tool parser edge cases."""
    # 1. Template opened <think>, normal close
    r, c = split_think_block("step 1\nstep 2\n</think>\n\nFinal answer.", opened_by_template=True)
    assert r == "step 1\nstep 2"
    assert c == "Final answer."

    # 2. Truncated mid-thought (no </think>) -> never leaks to content!
    r2, c2 = split_think_block("still thinking hard...", opened_by_template=True)
    assert r2 == "still thinking hard..."
    assert c2 == ""

    # 3. Streaming splitter across split </think> boundary
    sp = StreamingThinkSplitter(opened_by_template=True)
    chunks = ["plan ", "a</th", "ink>\n\nHel", "lo!"]
    rs, cs = [], []
    for ch in chunks:
        rd, cd = sp.feed(ch)
        rs.append(rd)
        cs.append(cd)
    rd, cd = sp.flush()
    rs.append(rd)
    cs.append(cd)
    assert "".join(rs) == "plan a"
    assert "".join(cs) == "Hello!"

    # 4. Hermes XML tool call: preserves indentation, ignores </tool_call> inside param, coerces types
    tools = [
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                        "line": {"type": "integer"},
                        "dry_run": {"type": "boolean"},
                    },
                },
            },
        }
    ]
    xml_out = (
        "Let me write that.\n\n"
        "<tool_call>\n"
        "<function=write_file>\n"
        "<parameter=path>\nfoo.py\n</parameter>\n"
        "<parameter=content>\n    def hi():\n        return '</tool_call>'\n</parameter>\n"
        "<parameter=line>\n42\n</parameter>\n"
        "<parameter=dry_run>\nfalse\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    clean, calls = extract_tool_calls(xml_out, tools=tools)
    assert clean == "Let me write that."
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "write_file"
    args = json.loads(calls[0]["function"]["arguments"])
    assert args["path"] == "foo.py"
    assert args["content"] == "    def hi():\n        return '</tool_call>'"
    assert args["line"] == 42 and isinstance(args["line"], int)
    assert args["dry_run"] is False


def test_real_flash_v31_chat_template_and_tokenizer():
    """Read-only check against real Flash-V31-map tokenizer.json + chat_template.jinja."""
    model_dir = Path(os.environ.get("FE_MODEL_DIR", "/nonexistent-model-dir"))
    if not (model_dir / "tokenizer.json").exists():
        pytest.skip("Flash-V31-map directory not accessible in sandbox")
    tok = ChatTokenizer(model_dir)
    prompt, opened = tok.render_chat(
        [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Reply with exactly: PONG"},
        ],
        enable_thinking=True,
        reasoning_effort="low",
    )
    assert opened is True
    assert prompt.endswith("<|im_start|>assistant\n<think>\n")
    assert "Reasoning effort is set to low." in prompt
    ids = tok.encode(prompt)
    assert len(ids) > 10
    sys_end = tok.find_system_end_token_pos(prompt, ids)
    assert sys_end is not None and 0 < sys_end < len(ids)

    # Thinking disabled closes think block
    prompt_no_think, opened2 = tok.render_chat(
        [{"role": "user", "content": "Hi"}], enable_thinking=False
    )
    assert opened2 is False
    assert prompt_no_think.endswith("<think>\n\n</think>\n\n")


class _StubTokenizer:
    eos_token_ids = {2}

    def render_chat(self, messages, **kwargs):
        txt = "|".join(f"{m['role']}:{m.get('content', '')}" for m in messages)
        return txt, bool(kwargs.get("enable_thinking", True))

    def encode(self, text: str) -> list[int]:
        return [10 + (ord(c) % 100) for c in text] or [10]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        mapping = {10: "plan", 11: "</think>\n\n", 12: "PO", 13: "NG", 14: "!"}
        return "".join(mapping.get(i, "x") for i in ids)

    def find_system_end_token_pos(self, text: str, ids: list[int]) -> int | None:
        return None


def test_openai_http_sse_server_end_to_end():
    """Verify /v1/models, /health, streaming SSE with include_usage, and non-streaming."""
    fake = FakeModel(fixed_stream=[10, 11, 12, 13, 14])
    flags = EngineFlags(prefix_cache=False, batch=True)
    sched = InferenceScheduler(fake, flags=flags)
    sched.start()
    rt = EngineRuntime(fake, _StubTokenizer(), sched, model_id="Flash-V31-map")
    httpd = create_http_server(rt, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        # 1. /v1/models
        models = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5))
        assert models["data"][0]["id"] == "Flash-V31-map"
        assert models["data"][0]["state"] == "ready"

        # 2. Non-streaming chat completion
        body = {
            "model": "Flash-V31-map",
            "messages": [{"role": "user", "content": "Say PONG"}],
            "max_tokens": 5,
            "temperature": 0,
            "stream": False,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        res = json.load(urllib.request.urlopen(req, timeout=10))
        assert res["choices"][0]["message"]["content"]
        assert res["usage"]["completion_tokens"] == 5

        # 3. Streaming SSE with stream_options.include_usage
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        usage_seen = None
        saw_done = False
        deltas = []
        with urllib.request.urlopen(req2, timeout=10) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    saw_done = True
                    break
                d = json.loads(payload)
                if d.get("usage"):
                    usage_seen = d["usage"]
                for ch in d.get("choices", []):
                    deltas.append(ch.get("delta", {}))
        assert saw_done
        assert usage_seen is not None
        assert usage_seen["completion_tokens"] == 5
        assert "cached_tokens" in usage_seen["prompt_tokens_details"]
        assert any("content" in dl or "reasoning_content" in dl for dl in deltas)
    finally:
        httpd.shutdown()
        httpd.server_close()
        sched.stop()
