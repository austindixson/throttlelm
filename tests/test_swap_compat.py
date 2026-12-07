"""Drop-in swap compatibility, structured output, concurrency, and lifecycle tests.

Covers every item in ADDENDUM_SWAP.md offline without touching live ports:
1. /health (503 while loading -> 200 ready -> 503 error) & /v1/models (context_length, max_model_len, state)
2. response_format: json_object & json_schema strict (triage schema, fence stripping, 1x repair retry)
3. OpenAI chat/stream parity: SSE + [DONE], include_usage + cached_tokens, finish_reason,
   streamed & non-streamed tool_calls (including split `<` + `tool_call>`), tool_choice,
   role="tool" / assistant tool_calls / list-of-parts content / developer role via real ChatTokenizer,
   reasoning_content + reasoning alias, stop sequences (stream + non-stream), null/ignored OpenAI fields,
   Connection: close, client disconnect abort & slot release
4. Concurrency: 8 simultaneous streaming requests over max_batch_size=4 with continuous batching & queuing
5. Clean SIGTERM shutdown while loading / serving
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest

from flash_engine import EngineFlags
from flash_engine.config import tiny_qwen4_config
from flash_engine.parsers import (
    StreamingStopFilter,
    build_response_format_instruction,
    inject_system_instruction,
    strip_code_fences,
    validate_json_response,
)
from flash_engine.scheduler import InferenceScheduler
from flash_engine.server import EngineRuntime, create_http_server
from flash_engine.tokenizer import ChatTokenizer


MODEL_DIR = Path(os.environ.get("FE_MODEL_DIR", "/nonexistent-model-dir"))


class _ScriptedCharTokenizer:
    """Deterministic single-char tokenizer for HTTP/SSE/repair/stop/tool tests."""

    def __init__(self) -> None:
        self.eos_token_ids = {2}
        self._c2i: dict[str, int] = {"\x00": 2}
        self._i2c: dict[int, str] = {2: ""}
        self._next = 10
        self.rendered_calls: list[dict[str, Any]] = []

    def _id(self, ch: str) -> int:
        if ch not in self._c2i:
            self._c2i[ch] = self._next
            self._i2c[self._next] = ch
            self._next += 1
        return self._c2i[ch]

    def encode_script(self, text: str, *, add_eos: bool = True) -> list[int]:
        ids = [self._id(c) for c in text]
        if add_eos:
            ids.append(2)
        return ids

    def render_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Any = None,
        enable_thinking: bool = False,
        reasoning_effort: Any = None,
        preserve_thinking: bool = True,
        add_generation_prompt: bool = True,
    ) -> tuple[str, bool]:
        self.rendered_calls.append(
            {
                "messages": messages,
                "tools": tools,
                "enable_thinking": enable_thinking,
                "reasoning_effort": reasoning_effort,
                "preserve_thinking": preserve_thinking,
            }
        )
        parts = [f"{m.get('role')}:{m.get('content')}" for m in messages]
        prompt = "|".join(parts)
        return prompt, bool(enable_thinking)

    def encode(self, text: str) -> list[int]:
        return [self._id(c) for c in text] or [self._id("x")]

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return "".join(self._i2c.get(i, "") for i in ids)

    def find_system_end_token_pos(self, prompt_text: str, prompt_tokens: list[int]) -> int | None:
        return None


class _ScriptedModel:
    """Fake model returning a scripted token sequence per request (in FIFO prefill order)."""

    def __init__(
        self,
        scripts: list[list[int]] | None = None,
        *,
        vocab_size: int = 2048,
        step_delay_s: float = 0.0,
    ) -> None:
        self.config = tiny_qwen4_config(vocab_size=vocab_size, include_mtp=False)
        self.tc = self.config.text_config
        self.mtp = None
        self.scripts = list(scripts or [])
        self._lock = threading.Lock()
        self.step_delay_s = step_delay_s

    def forward(
        self,
        token_batches: list[list[int]],
        caches: list[Any],
        *,
        return_hidden: bool = False,
        last_token_only: bool = True,
        save_verify_state: bool = False,
        input_embeddings: Any = None,
    ) -> mx.array:
        if self.step_delay_s > 0:
            time.sleep(self.step_delay_s)
        rows = []
        for toks, cache in zip(token_batches, caches):
            cache.offset += len(toks)
            with self._lock:
                if not hasattr(cache, "_script_seq"):
                    seq = self.scripts.pop(0) if self.scripts else [2]
                    cache._script_seq = list(seq)
                    cache._script_pos = 0
                pos = cache._script_pos
                seq = cache._script_seq
                next_tok = seq[pos] if pos < len(seq) else 2
                cache._script_pos = pos + 1
            row = [0.0] * self.tc.vocab_size
            row[next_tok] = 10.0
            rows.append(row)
        return mx.array(rows, dtype=mx.float32)[:, None, :]


def _http_req(
    port: int,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], bytes]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


def _parse_sse(raw: bytes) -> tuple[list[dict[str, Any]], bool]:
    chunks: list[dict[str, Any]] = []
    saw_done = False
    for line in raw.decode("utf-8").splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[6:].strip()
        if payload == "[DONE]":
            saw_done = True
            continue
        chunks.append(json.loads(payload))
    return chunks, saw_done


def _start_server(
    scripts: list[list[int]],
    *,
    tok: _ScriptedCharTokenizer | None = None,
    flags: EngineFlags | None = None,
    step_delay_s: float = 0.0,
) -> tuple[Any, EngineRuntime, InferenceScheduler, _ScriptedCharTokenizer, int]:
    tok = tok or _ScriptedCharTokenizer()
    model = _ScriptedModel(scripts, step_delay_s=step_delay_s)
    f = flags or EngineFlags(
        batch=True,
        prefix_cache=False,
        ssd_cache=False,
        chunked_prefill=True,
        priority=True,
        mtp=False,
        pld=False,
        max_batch_size=4,
    )
    sched = InferenceScheduler(model, flags=f, model_fp="Flash-V31-map")
    sched.start()
    rt = EngineRuntime(model, tok, sched, model_id="Flash-V31-map", context_length=32768)
    httpd = create_http_server(rt, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, rt, sched, tok, port


# ---------------------------------------------------------------------------
# 1. /health & /v1/models startup lifecycle
# ---------------------------------------------------------------------------


def test_health_503_loading_then_200_ready_and_models_context_length():
    rt = EngineRuntime(model_id="Flash-V31-map", context_length=32768, ready=False)
    httpd = create_http_server(rt, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        code, hdrs, body = _http_req(port, "GET", "/health")
        assert code == 503
        assert hdrs.get("Connection", "").lower() == "close"
        assert json.loads(body)["state"] == "loading"

        code, _, body = _http_req(port, "GET", "/v1/models")
        assert code == 200
        models = json.loads(body)["data"]
        assert b'"state":"loading"' in body
        assert len(models) == 1
        assert models[0]["id"] == "Flash-V31-map"
        assert models[0]["context_length"] == 32768
        assert models[0]["max_model_len"] == 32768
        assert models[0]["state"] == "loading"

        code, _, body = _http_req(
            port,
            "POST",
            "/v1/chat/completions",
            {"model": "Flash-V31-map", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert code == 503

        # Transition to ready
        tok = _ScriptedCharTokenizer()
        model = _ScriptedModel([tok.encode_script("ok")])
        sched = InferenceScheduler(
            model, flags=EngineFlags(prefix_cache=False, ssd_cache=False)
        )
        sched.start()
        try:
            rt.set_ready(model, tok, sched)
            code, _, body = _http_req(port, "GET", "/health")
            assert code == 200
            assert b'"status":"ok","state":"ready"' in body
            assert json.loads(body) == {"status": "ok", "state": "ready"}

            code, _, body = _http_req(port, "GET", "/v1/models")
            assert code == 200
            assert b'"state":"ready"' in body
            assert b'"state": "ready"' not in body
            m0 = json.loads(body)["data"][0]
            assert m0["state"] == "ready"
            assert m0["context_length"] == 32768
            assert m0["max_model_len"] == 32768

            # Error state
            rt.set_error("simulated load failure")
            code, _, body = _http_req(port, "GET", "/health")
            assert code == 503
            assert b'"state":"error"' in body
            assert json.loads(body)["state"] == "error"
        finally:
            sched.stop()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_compact_json_bytes_for_proxy_models_health_chat_and_sse():
    """Prefix proxy greps raw /v1/models bytes for compact `\"state\":\"ready\"` (mlx-serve compat)."""
    tok = _ScriptedCharTokenizer()
    scripts = [tok.encode_script("hi"), tok.encode_script("hi")]
    httpd, rt, sched, tok, port = _start_server(scripts, tok=tok)
    try:
        code, _, models_raw = _http_req(port, "GET", "/v1/models")
        assert code == 200
        assert b'"state":"ready"' in models_raw
        assert b'"id":"Flash-V31-map"' in models_raw
        assert b": " not in models_raw

        code, _, health_raw = _http_req(port, "GET", "/health")
        assert code == 200
        assert b'"state":"ready"' in health_raw
        assert b": " not in health_raw

        code, _, chat_raw = _http_req(
            port,
            "POST",
            "/v1/chat/completions",
            {"model": "Flash-V31-map", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
        )
        assert code == 200
        assert b'"object":"chat.completion"' in chat_raw
        assert b": " not in chat_raw

        code, _, sse_raw = _http_req(
            port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "Flash-V31-map",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "max_tokens": 16,
            },
        )
        assert code == 200
        assert b'"object":"chat.completion.chunk"' in sse_raw
        data_lines = [
            ln[6:] for ln in sse_raw.splitlines() if ln.startswith(b"data: ") and ln != b"data: [DONE]"
        ]
        assert data_lines
        for dl in data_lines:
            assert b": " not in dl

        code, _, err_raw = _http_req(port, "GET", "/no-such-path")
        assert code == 404
        assert b'{"error":' in err_raw
    finally:
        sched.stop()
        httpd.shutdown()
        httpd.server_close()


# ---------------------------------------------------------------------------
# 2. response_format (json_object & json_schema strict triage + 1x repair)
# ---------------------------------------------------------------------------


TRIAGE_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "triage_decision",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["route", "escalate", "direct"]},
                "priority": {"type": "integer"},
                "confidence": {"type": "number"},
                "targets": {"type": "array", "items": {"type": "string"}},
                "reason": {"type": "string"},
            },
            "required": ["action", "priority", "confidence", "targets", "reason"],
            "additionalProperties": False,
        },
    },
}


def test_response_format_helpers_and_validation():
    inst = build_response_format_instruction(TRIAGE_RESPONSE_FORMAT)
    assert inst is not None and "triage_decision" in inst and '"additionalProperties":false' in inst

    fenced = '```json\n{"action":"route","priority":1,"confidence":0.95,"targets":["dev"],"reason":"bug"}\n```'
    assert strip_code_fences(fenced).startswith('{"action":"route"')
    ok, cleaned, err = validate_json_response(fenced, TRIAGE_RESPONSE_FORMAT)
    assert ok and err is None
    assert json.loads(cleaned)["action"] == "route"

    # Rejects missing required field, wrong enum, extra keys
    bad_enum = '{"action":"unknown","priority":1,"confidence":0.5,"targets":[],"reason":"x"}'
    ok, _, err = validate_json_response(bad_enum, TRIAGE_RESPONSE_FORMAT)
    assert not ok and "enum" in (err or "")

    extra_key = '{"action":"route","priority":1,"confidence":0.5,"targets":[],"reason":"x","extra":1}'
    ok, _, err = validate_json_response(extra_key, TRIAGE_RESPONSE_FORMAT)
    assert not ok and "additional" in (err or "")

    # inject_system_instruction merges cleanly into existing system message
    merged = inject_system_instruction(
        [{"role": "system", "content": "Base sys"}, {"role": "user", "content": "hi"}],
        "Return JSON.",
    )
    assert len(merged) == 2 and merged[0]["role"] == "system"
    assert "Base sys" in merged[0]["content"] and "Return JSON." in merged[0]["content"]


def test_response_format_triage_fence_strip_and_repair_retry():
    tok = _ScriptedCharTokenizer()
    valid_triage = '{"action":"route","priority":1,"confidence":0.9,"targets":["dev"],"reason":"code fix"}'
    # Req 1 (non-stream): fenced valid JSON -> stripped cleanly without repair
    # Req 2 (non-stream): invalid first output -> automatic 1x repair retry -> valid JSON!
    # Req 3 (stream): invalid first output -> automatic 1x repair retry -> valid JSON streamed!
    # Req 4 (json_object): fenced json_object
    scripts = [
        tok.encode_script(f"```json\n{valid_triage}\n```"),
        tok.encode_script("Sorry, here is not json: {action: route"),
        tok.encode_script(valid_triage),
        tok.encode_script('{"action":"invalid_enum","priority":"high"}'),
        tok.encode_script(f"```\n{valid_triage}\n```"),
        tok.encode_script('```json\n{"ok": true}\n```'),
    ]
    httpd, rt, sched, tok, port = _start_server(scripts, tok=tok)
    try:
        # Req 1: fenced valid triage JSON
        code, _, body = _http_req(
            port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "Flash-V31-map",
                "messages": [{"role": "user", "content": "triage this"}],
                "response_format": TRIAGE_RESPONSE_FORMAT,
                "max_tokens": 200,
            },
        )
        assert code == 200
        d1 = json.loads(body)
        parsed1 = json.loads(d1["choices"][0]["message"]["content"])
        assert parsed1["action"] == "route"
        assert parsed1["targets"] == ["dev"]
        # Confirm schema instruction was injected into leading system prompt
        sys_msg = tok.rendered_calls[0]["messages"][0]
        assert sys_msg["role"] == "system" and "triage_decision" in sys_msg["content"]

        # Req 2: invalid JSON -> 1x repair retry succeeds
        code, _, body = _http_req(
            port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "Flash-V31-map",
                "messages": [{"role": "user", "content": "triage broken"}],
                "response_format": TRIAGE_RESPONSE_FORMAT,
                "max_tokens": 200,
            },
        )
        assert code == 200
        d2 = json.loads(body)
        parsed2 = json.loads(d2["choices"][0]["message"]["content"])
        assert parsed2 == json.loads(valid_triage)
        assert d2["usage"]["completion_tokens"] > len(valid_triage)

        # Req 3: streaming + json_schema invalid -> 1x repair retry -> valid JSON in SSE
        code, _, body = _http_req(
            port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "Flash-V31-map",
                "messages": [{"role": "user", "content": "triage stream"}],
                "response_format": TRIAGE_RESPONSE_FORMAT,
                "stream": True,
                "stream_options": {"include_usage": True},
                "max_tokens": 200,
            },
        )
        assert code == 200
        chunks, saw_done = _parse_sse(body)
        assert saw_done
        stream_text = "".join(
            c["choices"][0]["delta"].get("content", "")
            for c in chunks
            if c.get("choices")
        )
        assert json.loads(stream_text) == json.loads(valid_triage)
        assert any("usage" in c for c in chunks)

        # Req 4: json_object
        code, _, body = _http_req(
            port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "Flash-V31-map",
                "messages": [{"role": "user", "content": "return obj"}],
                "response_format": {"type": "json_object"},
                "max_tokens": 100,
            },
        )
        assert code == 200
        assert json.loads(json.loads(body)["choices"][0]["message"]["content"]) == {"ok": True}
    finally:
        sched.stop()
        httpd.shutdown()
        httpd.server_close()


# ---------------------------------------------------------------------------
# 3. Chat/stream parity: tool_calls, tool_choice, reasoning alias, stop, ignored fields
# ---------------------------------------------------------------------------


SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["city"],
            },
        },
    }
]


def test_openai_parity_stream_tools_reasoning_stop_and_ignored_fields():
    tok = _ScriptedCharTokenizer()
    tool_xml = (
        "Checking...<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nTokyo\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    scripts = [
        # 1: streamed thinking + split-char <tool_call> + usage
        tok.encode_script(f"plan first</think>\n{tool_xml}"),
        # 2: non-stream thinking + ignored OpenAI params + null temp/top_p + stop list
        tok.encode_script("thought</think>\nHello world STOP_HERE trailing"),
        # 3: stream with stop sequence mid-stream (cancels early, finish_reason=stop)
        tok.encode_script("alpha beta END_MARK gamma delta epsilon", add_eos=False),
        # 4: tool_choice="none" -> raw text kept, no tool_calls emitted
        tok.encode_script("<tool_call><function=get_weather></function></tool_call>"),
        # 5: tool_choice named function -> instruction injected
        tok.encode_script(tool_xml),
    ]
    httpd, rt, sched, tok, port = _start_server(scripts, tok=tok)
    try:
        # 1: Streamed reasoning_content + reasoning alias + char-by-char split <tool_call>
        code, hdrs, body = _http_req(
            port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "Flash-V31-map",
                "messages": [{"role": "user", "content": "weather in Tokyo?"}],
                "tools": SAMPLE_TOOLS,
                "enable_thinking": True,
                "reasoning_effort": "low",
                "stream": True,
                "stream_options": {"include_usage": True},
                "max_completion_tokens": 300,
            },
        )
        assert code == 200
        assert hdrs.get("Connection", "").lower() == "close"
        chunks, saw_done = _parse_sse(body)
        assert saw_done
        rc = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks if c.get("choices"))
        r_alias = "".join(c["choices"][0]["delta"].get("reasoning", "") for c in chunks if c.get("choices"))
        content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c.get("choices"))
        tcs = [
            tc
            for c in chunks
            if c.get("choices")
            for tc in c["choices"][0]["delta"].get("tool_calls", [])
        ]
        finishes = [c["choices"][0]["finish_reason"] for c in chunks if c.get("choices") and c["choices"][0]["finish_reason"]]
        assert rc == "plan first"
        assert r_alias == "plan first"
        assert content == "Checking..."
        assert "<" not in content
        assert len(tcs) == 1
        assert tcs[0]["function"]["name"] == "get_weather"
        assert json.loads(tcs[0]["function"]["arguments"]) == {"city": "Tokyo", "days": 3}
        assert finishes == ["tool_calls"]
        usage_chunks = [c["usage"] for c in chunks if "usage" in c]
        assert len(usage_chunks) == 1
        assert "cached_tokens" in usage_chunks[0]["prompt_tokens_details"]

        # 2: Non-stream reasoning alias + stop list + ignored OpenAI params + null scalars
        code, _, body = _http_req(
            port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "Flash-V31-map",
                "messages": [{"role": "user", "content": "hello"}],
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"},
                "stop": ["STOP_HERE", "OTHER"],
                "max_tokens": 200,
                "temperature": None,
                "top_p": None,
                "top_k": None,
                "seed": 42,
                "n": 1,
                "presence_penalty": 0.1,
                "frequency_penalty": 0.2,
                "user": "tester",
                "logit_bias": {"10": 1.0},
                "logprobs": False,
                "top_logprobs": None,
                "parallel_tool_calls": True,
                "store": False,
                "metadata": {"trace": "abc"},
                "service_tier": "default",
            },
        )
        assert code == 200
        d2 = json.loads(body)
        msg2 = d2["choices"][0]["message"]
        assert msg2["reasoning_content"] == "thought"
        assert msg2["reasoning"] == "thought"
        assert msg2["content"] == "Hello world "
        assert d2["choices"][0]["finish_reason"] == "stop"

        # 3: Mid-stream stop sequence truncates cleanly & sets finish_reason=stop
        code, _, body = _http_req(
            port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "Flash-V31-map",
                "messages": [{"role": "user", "content": "count"}],
                "stop": ["END_MARK"],
                "stream": True,
                "max_tokens": 100,
            },
        )
        assert code == 200
        chunks3, saw_done3 = _parse_sse(body)
        assert saw_done3
        c3 = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks3 if c.get("choices"))
        fin3 = [c["choices"][0]["finish_reason"] for c in chunks3 if c.get("choices") and c["choices"][0]["finish_reason"]]
        assert c3 == "alpha beta "
        assert fin3 == ["stop"]

        # 4: tool_choice="none" suppresses tool injection & parsing
        code, _, body = _http_req(
            port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "Flash-V31-map",
                "messages": [{"role": "user", "content": "no tools"}],
                "tools": SAMPLE_TOOLS,
                "tool_choice": "none",
                "max_tokens": 100,
            },
        )
        assert code == 200
        d4 = json.loads(body)
        assert tok.rendered_calls[-1]["tools"] is None
        assert "tool_calls" not in d4["choices"][0]["message"]
        assert d4["choices"][0]["finish_reason"] == "stop"

        # 5: Named tool_choice injects requirement & parses tool_calls
        code, _, body = _http_req(
            port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "Flash-V31-map",
                "messages": [{"role": "user", "content": "call weather"}],
                "tools": SAMPLE_TOOLS,
                "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
                "max_tokens": 200,
            },
        )
        assert code == 200
        d5 = json.loads(body)
        assert "get_weather" in tok.rendered_calls[-1]["messages"][0]["content"]
        assert d5["choices"][0]["finish_reason"] == "tool_calls"
        assert d5["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
    finally:
        sched.stop()
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.skipif(not MODEL_DIR.exists(), reason="Flash-V31-map tokenizer dir not present")
def test_real_chat_template_tool_history_list_parts_and_developer_role():
    tok = ChatTokenizer(MODEL_DIR)
    messages = [
        {"role": "developer", "content": "You are terse."},
        {"role": "system", "content": [{"type": "text", "text": "Always be accurate."}]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Check weather "},
                {"type": "text", "text": "in Paris."},
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "reasoning": "Need weather tool.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "get_weather",
            "content": [{"type": "text", "text": '{"temp_c": 18}'}],
        },
    ]
    prompt, opened = tok.render_chat(
        messages, tools=SAMPLE_TOOLS, enable_thinking=False, add_generation_prompt=True
    )
    assert not opened
    assert "You are terse." in prompt
    assert "Always be accurate." in prompt
    assert "Check weather in Paris." in prompt
    assert "<function=get_weather>" in prompt
    assert "<parameter=city>\nParis\n</parameter>" in prompt
    assert '<tool_response>\n{"temp_c": 18}\n</tool_response>' in prompt


def test_streaming_stop_filter_across_split_chunks():
    sf = StreamingStopFilter(["STOP!", "END"])
    out = []
    for ch in "hello world ST":
        s, hit = sf.feed(ch)
        assert not hit
        out.append(s)
    s, hit = sf.feed("OP! more")
    assert hit
    out.append(s)
    assert "".join(out) == "hello world "
    assert sf.flush() == ""


# ---------------------------------------------------------------------------
# 4. Client disconnect aborts generation and frees the slot
# ---------------------------------------------------------------------------


def test_client_disconnect_aborts_generation_and_frees_slot():
    tok = _ScriptedCharTokenizer()
    # Long 200-token script with 5ms per step so client can disconnect mid-stream
    scripts = [tok.encode_script("A" * 200, add_eos=False)]
    httpd, rt, sched, tok, port = _start_server(scripts, tok=tok, step_delay_s=0.005)
    try:
        payload = json.dumps(
            {
                "model": "Flash-V31-map",
                "messages": [{"role": "user", "content": "long stream"}],
                "stream": True,
                "max_tokens": 200,
            }
        ).encode("utf-8")
        sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        http_req = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(payload)}\r\n".encode("ascii")
            + b"Connection: close\r\n\r\n"
            + payload
        )
        sock.sendall(http_req)
        # Read initial headers + at least one SSE chunk, then abruptly close!
        received = b""
        while b"data: " not in received:
            chunk = sock.recv(4096)
            if not chunk:
                break
            received += chunk
        assert b"data: " in received
        sock.close()

        # Wait briefly for scheduler to observe disconnect & drop active slot
        deadline = time.perf_counter() + 3.0
        while time.perf_counter() < deadline:
            if not sched._active_decode and not sched._waiting_prefill:
                break
            time.sleep(0.02)

        assert len(sched._active_decode) == 0
        assert len(sched._waiting_prefill) == 0
        # Should have stopped well before generating all 200 tokens
        assert sched.total_decode_steps < 120
    finally:
        sched.stop()
        httpd.shutdown()
        httpd.server_close()


# ---------------------------------------------------------------------------
# 5. Concurrency: 8 simultaneous streaming requests over max_batch_size=4
# ---------------------------------------------------------------------------


def test_8_concurrent_streaming_requests_continuous_batching_no_deadlock():
    tok = _ScriptedCharTokenizer()
    n_reqs = 8
    scripts = [tok.encode_script(f"reply-{i:02d}-" + "z" * 16) for i in range(n_reqs)]
    flags = EngineFlags(
        batch=True,
        prefix_cache=False,
        ssd_cache=False,
        chunked_prefill=True,
        priority=True,
        mtp=False,
        pld=False,
        max_batch_size=4,
    )
    httpd, rt, sched, tok, port = _start_server(scripts, tok=tok, flags=flags, step_delay_s=0.002)
    try:
        def _run_one(idx: int) -> tuple[int, str, bool]:
            code, _, body = _http_req(
                port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "Flash-V31-map",
                    "messages": [{"role": "user", "content": f"req {idx}"}],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "max_tokens": 64,
                },
                timeout=15.0,
            )
            chunks, saw_done = _parse_sse(body)
            text = "".join(
                c["choices"][0]["delta"].get("content", "")
                for c in chunks
                if c.get("choices")
            )
            return code, text, saw_done

        with ThreadPoolExecutor(max_workers=n_reqs) as pool:
            results = list(pool.map(_run_one, range(n_reqs)))

        for code, text, saw_done in results:
            assert code == 200
            assert saw_done
            assert text.startswith("reply-") and text.endswith("z" * 16)
        assert sched.total_batched_decode_steps > 0
        assert len(sched._active_decode) == 0
        assert len(sched._waiting_prefill) == 0
    finally:
        sched.stop()
        httpd.shutdown()
        httpd.server_close()


# ---------------------------------------------------------------------------
# 6. Clean SIGTERM shutdown (even while loading)
# ---------------------------------------------------------------------------


def test_clean_sigterm_exit_while_loading():
    code_snippet = """
import signal, sys, threading, time
from flash_engine.server import EngineRuntime, create_http_server

rt = EngineRuntime(model_id="Flash-V31-map", context_length=32768, ready=False)
httpd = create_http_server(rt, host="127.0.0.1", port=0)
port = httpd.server_address[1]
shutdown_ev = threading.Event()

def _on_term(signum, _frame):
    if not shutdown_ev.is_set():
        shutdown_ev.set()
        threading.Thread(target=httpd.shutdown, daemon=True).start()

signal.signal(signal.SIGTERM, _on_term)
signal.signal(signal.SIGINT, _on_term)
print(f"PORT={port}", flush=True)
try:
    httpd.serve_forever()
finally:
    httpd.server_close()
"""
    env = dict(os.environ)
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = f"{src_dir}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    proc = subprocess.Popen(
        [sys.executable, "-c", code_snippet],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert proc.stdout is not None and proc.stderr is not None
        line = proc.stdout.readline().strip()
        if not line.startswith("PORT="):
            err_out = proc.stderr.read()
            pytest.fail(f"unexpected startup line: {line!r}, rc={proc.poll()}, stderr={err_out!r}")
        port = int(line.split("=", 1)[1])

        code, _, body = _http_req(port, "GET", "/health")
        assert code == 503
        assert json.loads(body)["state"] == "loading"

        t0 = time.perf_counter()
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=5.0)
        elapsed = time.perf_counter() - t0
        assert rc == 0, f"expected clean exit 0 on SIGTERM, got {rc}"
        assert elapsed < 3.0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)
