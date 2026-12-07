"""Hardening tests (zero full-model loads):
1. opencode-style multi-turn tool-call SSE streaming against real Flash-V31-map chat_template.jinja
2. SSD-tier LRU + byte-budget eviction (disk file unlinking, meta.json persistence, LRU promotion)
3. Concurrent HTTP priority preemption where a short foreground turn arrives mid cold prefill
4. Batched MoE + GDN equivalence at batch_size = 4 (with persistent BatchedSSMGroup + slot exit)
5. Memory-budget pre-flight guard refusing startup when free RAM < model footprint
"""

from __future__ import annotations

import os
import json
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import numpy as np
import pytest

from flash_engine import EngineFlags
from flash_engine.config import tiny_qwen4_config
from flash_engine.kv_cache import BlockData, HybridCheckpoint, RequestCache
from flash_engine.loader import (
    build_tiny_test_model,
    check_memory_budget,
    estimate_model_weight_bytes,
    get_system_memory_info,
    parse_vm_stat_available_bytes,
)
from flash_engine.prefix_cache import PagedPrefixCache, compute_block_hashes
from flash_engine.scheduler import GenerationRequest, InferenceScheduler
from flash_engine.server import EngineRuntime, create_http_server
from flash_engine.tokenizer import ChatTokenizer


# ---------------------------------------------------------------------------
# 1. opencode-style tool-call streaming test against real chat_template.jinja
# ---------------------------------------------------------------------------


class _ScriptedModel:
    """Fake model that emits a scripted token sequence (e.g., real Flash-V31-map tool call)."""

    def __init__(self, vocab_size: int, emit_tokens: list[int], eos_id: int, delay_s: float = 0.0):
        self.config = tiny_qwen4_config(vocab_size=vocab_size, include_mtp=False)
        self.tc = self.config.text_config
        self.mtp = None
        self._emit = list(emit_tokens) + [eos_id]
        self._idx: dict[int, int] = {}
        self.delay_s = delay_s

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
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        B = len(token_ids_per_slot)
        S = len(token_ids_per_slot[0])
        logits = mx.zeros((B, 1, self.tc.vocab_size), dtype=mx.float32)
        for i in range(B):
            cid = id(caches[i]) if caches is not None else i
            if caches is not None:
                caches[i].offset += S
            # Only advance emission counter once prefill finishes (we track calls per cache)
            pos = self._idx.get(cid, 0)
            tok = self._emit[min(pos, len(self._emit) - 1)]
            self._idx[cid] = pos + 1
            logits[i, 0, tok] = 10.0
        return logits


def test_opencode_tool_call_sse_streaming_real_template():
    """Full opencode-style multi-turn request with tools, prior tool_calls/tool_response,
    rendered through real Flash-V31-map/chat_template.jinja and streamed over SSE."""
    model_dir = Path(os.environ.get("FE_MODEL_DIR", "/nonexistent-model-dir"))
    if not (model_dir / "tokenizer.json").exists():
        pytest.skip("Flash-V31-map tokenizer not accessible")

    tok = ChatTokenizer(model_dir)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Edit a source file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "line": {"type": "integer"},
                        "code": {"type": "string"},
                    },
                    "required": ["path", "code"],
                },
            },
        }
    ]
    messages = [
        {"role": "system", "content": "You are opencode, an expert coding agent."},
        {"role": "user", "content": "Read main.py and fix the return value."},
        {
            "role": "assistant",
            "reasoning_content": "Let me inspect main.py first.",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_prev_1",
                    "type": "function",
                    "function": {"name": "edit_file", "arguments": '{"path": "main.py", "line": 1, "code": "x = 1"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_prev_1", "content": "OK: updated main.py"},
        {"role": "user", "content": "Now update line 10 with indented helper."},
    ]

    # Verify template renders prior tool_calls + tool_response properly
    rendered, opened = tok.render_chat(
        messages, tools=tools, enable_thinking=True, reasoning_effort="low"
    )
    assert opened is True
    assert "<tools>" in rendered and "<tool_response>" in rendered
    assert "<function=edit_file>" in rendered

    # Scripted model output: reasoning -> </think> -> Hermes XML tool_call with indented code
    model_reply = (
        "Need to preserve 4-space indentation.\n</think>\n\n"
        "Applying the edit now.\n\n"
        "<tool_call>\n"
        "<function=edit_file>\n"
        "<parameter=path>\nsrc/app.py\n</parameter>\n"
        "<parameter=line>\n10\n</parameter>\n"
        "<parameter=code>\n    def helper():\n        return 42\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    emit_ids = tok.encode(model_reply)
    eos_id = 248046
    fake = _ScriptedModel(vocab_size=248320, emit_tokens=emit_ids, eos_id=eos_id)
    flags = EngineFlags(prefix_cache=False, batch=True, chunked_prefill=False)
    sched = InferenceScheduler(fake, flags=flags)
    sched.start()
    rt = EngineRuntime(fake, tok, sched, model_id="Flash-V31-map")
    httpd = create_http_server(rt, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        body = {
            "model": "Flash-V31-map",
            "messages": messages,
            "tools": tools,
            "enable_thinking": True,
            "reasoning_effort": "low",
            "max_tokens": len(emit_ids) + 10,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        tool_calls_out: list[dict[str, Any]] = []
        finish_reason = None
        usage = None
        saw_done = False

        with urllib.request.urlopen(req, timeout=20) as resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    saw_done = True
                    break
                ev = json.loads(payload)
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices", []):
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    dl = ch.get("delta", {})
                    if dl.get("reasoning_content"):
                        reasoning_parts.append(dl["reasoning_content"])
                    if dl.get("content"):
                        content_parts.append(dl["content"])
                    if dl.get("tool_calls"):
                        tool_calls_out.extend(dl["tool_calls"])

        assert saw_done is True
        assert finish_reason == "tool_calls"
        assert "preserve 4-space indentation" in "".join(reasoning_parts)
        assert "Applying the edit now." in "".join(content_parts)
        assert len(tool_calls_out) == 1
        fn = tool_calls_out[0]["function"]
        assert fn["name"] == "edit_file"
        parsed_args = json.loads(fn["arguments"])
        assert parsed_args["path"] == "src/app.py"
        assert parsed_args["line"] == 10 and isinstance(parsed_args["line"], int)
        assert parsed_args["code"] == "    def helper():\n        return 42"
        assert usage is not None and usage["prompt_tokens"] == len(tok.encode(rendered))
        assert usage["completion_tokens"] == len(emit_ids)
    finally:
        httpd.shutdown()
        httpd.server_close()
        sched.stop()


# ---------------------------------------------------------------------------
# 2. SSD-tier LRU & byte-budget eviction tests
# ---------------------------------------------------------------------------


def _make_dummy_block(h: str, n_floats: int = 2048) -> BlockData:
    arr = mx.ones((1, 2, 8, n_floats // 16), dtype=mx.bfloat16)
    p = mx.ones((1, 2, 16), dtype=mx.bfloat16)
    mx.eval(arr, p)
    return BlockData(
        block_hash=h,
        block_size=8,
        kv_bits=16,
        kv_group_size=64,
        keys=[arr],
        values=[arr],
        idx_pooled=[p],
    )


def _make_dummy_cp(h: str, pos: int = 8) -> HybridCheckpoint:
    ssm = mx.ones((1, 4, 16, 16), dtype=mx.float32)
    conv = mx.ones((1, 3, 64), dtype=mx.bfloat16)
    ple = mx.ones((1, 9, 64), dtype=mx.bfloat16)
    mx.eval(ssm, conv, ple)
    return HybridCheckpoint(
        block_hash=h,
        pos=pos,
        gdn_ssm={0: ssm},
        gdn_conv={0: conv},
        ple_conv=ple,
        ple_prev=(2, 2),
    )


def test_ssd_tier_lru_eviction_and_persistence(tmp_path: Path):
    """Verify RAM->SSD spillover under ram_budget, SSD byte-budget LRU eviction with file
    deletion on disk, LRU touch ordering, and index persistence across restart."""
    ssd_dir = tmp_path / "cache_ssd"
    # Tiny RAM budget (only fits ~1 entry) and tight SSD budget (fits ~2 entries)
    probe_blk = _make_dummy_block("probe")
    probe_cp = _make_dummy_cp("probe")
    pair_bytes = probe_blk.nbytes + probe_cp.nbytes

    pc = PagedPrefixCache(
        block_size=8,
        ram_budget_bytes=pair_bytes + 4096,
        ssd_enabled=True,
        ssd_dir=ssd_dir,
        ssd_budget_bytes=int(pair_bytes * 2.4),  # fits ~2 pairs (4 files), forces eviction on 3rd!
        model_fp="lru_test",
    )

    toks_a = [10, 11, 12, 13, 14, 15, 16, 17, 99]
    toks_b = [20, 21, 22, 23, 24, 25, 26, 27, 99]
    toks_c = [30, 31, 32, 33, 34, 35, 36, 37, 99]
    toks_d = [40, 41, 42, 43, 44, 45, 46, 47, 99]

    ha = compute_block_hashes(toks_a, 8, model_fp="lru_test")[0]
    hb = compute_block_hashes(toks_b, 8, model_fp="lru_test")[0]
    hc = compute_block_hashes(toks_c, 8, model_fp="lru_test")[0]
    hd = compute_block_hashes(toks_d, 8, model_fp="lru_test")[0]

    # Insert A then B -> A spills from RAM to SSD!
    pc.put_block(_make_dummy_block(ha))
    pc.put_checkpoint(_make_dummy_cp(ha))
    pc.put_block(_make_dummy_block(hb))
    pc.put_checkpoint(_make_dummy_cp(hb))
    assert pc.evictions_to_ssd >= 1

    # Touch A (lookup from SSD -> promotes A to MRU!)
    blks_a, cp_a = pc.lookup(toks_a)
    assert len(blks_a) == 1 and cp_a is not None

    # Insert C and D and flush RAM to SSD -> exceeds SSD budget so LRU entries get unlinked!
    pc.put_block(_make_dummy_block(hc))
    pc.put_checkpoint(_make_dummy_cp(hc))
    pc.put_block(_make_dummy_block(hd))
    pc.put_checkpoint(_make_dummy_cp(hd))
    pc.flush_ram_to_ssd()

    st = pc.stats()
    assert st["ssd_evictions"] > 0, "Expected SSD LRU evictions when exceeding ssd_budget_bytes"
    assert st["ssd_mb"] <= st["ssd_budget_mb"] + 0.05

    # Verify disk files match index (evicted files were unlinked)
    on_disk = list((ssd_dir / "lru_test").rglob("*.safetensors"))
    assert len(on_disk) == st["ssd_entries"]

    # New PagedPrefixCache reloads meta.json and serves MRU entry D from SSD!
    pc_reloaded = PagedPrefixCache(
        block_size=8,
        ram_budget_bytes=pair_bytes * 4,
        ssd_enabled=True,
        ssd_dir=ssd_dir,
        ssd_budget_bytes=int(pair_bytes * 2.4),
        model_fp="lru_test",
    )
    blks_d, cp_d = pc_reloaded.lookup(toks_d)
    assert len(blks_d) == 1 and cp_d is not None
    assert pc_reloaded.ssd_block_hits == 1 and pc_reloaded.ssd_cp_hits == 1


# ---------------------------------------------------------------------------
# 3. Concurrent HTTP priority preemption (short turn arrives mid cold prefill)
# ---------------------------------------------------------------------------


def test_http_short_turn_preempts_mid_cold_prefill():
    """End-to-end concurrent HTTP test: background 96-token cold prefill takes 6 chunks;
    short foreground turn arrives after chunk 1 and finishes BEFORE background completes!"""
    class _ChunkDelayModel:
        def __init__(self):
            self.config = tiny_qwen4_config(vocab_size=256, include_mtp=False)
            self.tc = self.config.text_config
            self.mtp = None

        def forward(self, token_ids_per_slot, caches=None, **kwargs):
            B = len(token_ids_per_slot)
            S = len(token_ids_per_slot[0])
            # Simulate realistic chunk latency (~60ms per 16-tok chunk, ~2ms per short/decode)
            time.sleep(0.06 if S >= 16 else 0.002)
            if caches is not None:
                for c in caches:
                    c.offset += S
            logits = mx.zeros((B, 1, self.tc.vocab_size), dtype=mx.float32)
            logits[:, 0, 12] = 10.0
            return logits

    class _CharTok:
        eos_token_ids = {2}
        def render_chat(self, messages, **kwargs):
            return "".join(m.get("content", "") for m in messages), False
        def encode(self, text: str) -> list[int]:
            return [10 + (ord(c) % 100) for c in text] or [10]
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "PONG"[: len(ids)]
        def find_system_end_token_pos(self, text: str, ids: list[int]) -> int | None:
            return None

    fake = _ChunkDelayModel()
    flags = EngineFlags(
        batch=True,
        prefix_cache=False,
        chunked_prefill=True,
        priority=True,
        prefill_chunk=16,
        block_size=8,
        short_prompt_threshold=12,
    )
    sched = InferenceScheduler(fake, flags=flags)
    sched.start()
    rt = EngineRuntime(fake, _CharTok(), sched, model_id="Flash-V31-map")
    httpd = create_http_server(rt, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    th_srv = threading.Thread(target=httpd.serve_forever, daemon=True)
    th_srv.start()

    try:
        results: dict[str, dict[str, float]] = {}

        def _req(tag: str, content: str):
            t0 = time.perf_counter()
            body = {
                "model": "Flash-V31-map",
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 3,
                "temperature": 0,
                "stream": False,
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                json.dumps(body).encode(),
                {"Content-Type": "application/json"},
            )
            json.load(urllib.request.urlopen(req, timeout=15))
            results[tag] = {"start": t0, "end": time.perf_counter()}

        # Start cold 160-token background prefill (10 chunks * 60ms = ~600ms)
        t_bg = threading.Thread(target=_req, args=("bg", "A" * 160))
        t_bg.start()
        time.sleep(0.08)  # let chunk 1 start!

        # Fire short 4-token foreground turn mid-prefill
        _req("fg", "PONG")
        t_bg.join()

        fg_lat = results["fg"]["end"] - results["fg"]["start"]
        bg_lat = results["bg"]["end"] - results["bg"]["start"]
        # Foreground MUST finish well before background completes!
        assert results["fg"]["end"] < results["bg"]["end"], (
            f"FG did not preempt BG! fg_end={results['fg']['end']:.3f}, bg_end={results['bg']['end']:.3f}"
        )
        assert fg_lat < bg_lat * 0.5, f"FG latency {fg_lat:.3f}s too close to BG {bg_lat:.3f}s"
    finally:
        httpd.shutdown()
        httpd.server_close()
        sched.stop()


# ---------------------------------------------------------------------------
# 4. Batched MoE + GDN equivalence at batch_size = 4 (incl. persistent SSM group + exit)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("quantize_mixed", [False, True])
def test_batched_moe_gdn_equivalence_batch4(quantize_mixed: bool):
    """Verify batch=4 continuous batched decode (with persistent BatchedSSMGroup across
    multiple ticks, followed by dynamic slot exit B=4 -> B=3) matches solo [1, 1] decode."""
    cfg = tiny_qwen4_config(indexer_budget=16, indexer_compress_ratio=4)
    flags = EngineFlags(fused_kernels=True, mtp=False)
    model = build_tiny_test_model(cfg, seed=808, flags=flags, quantize_mixed=quantize_mixed)

    rng = np.random.default_rng(42)
    # 4 distinct lengths: 11 (dense), 21 (sparse), 33 (sparse), 47 (sparse)
    prompts = [rng.integers(5, 200, size=L).tolist() for L in (11, 21, 33, 47)]
    steps_per_slot = [8, 5, 8, 8]  # slot 1 exits early after 5 tokens -> tests B=4 -> B=3!

    # Solo reference
    solo_toks: list[list[int]] = []
    solo_logits: list[list[mx.array]] = []
    for p, n_gen in zip(prompts, steps_per_slot):
        c = RequestCache(model.tc, block_size=8)
        lg = model.forward([p], [c], last_token_only=True)
        mx.eval(lg)
        ts = [int(mx.argmax(lg[0, -1]).item())]
        lgs = [lg[0, -1]]
        for _ in range(n_gen - 1):
            lg = model.forward([[ts[-1]]], [c], last_token_only=True)
            mx.eval(lg)
            ts.append(int(mx.argmax(lg[0, -1]).item()))
            lgs.append(lg[0, -1])
        solo_toks.append(ts)
        solo_logits.append(lgs)

    # Batched execution with persistent BatchedSSMGroup + dynamic slot exit
    caches = [RequestCache(model.tc, block_size=8) for _ in prompts]
    batched_toks: list[list[int]] = [[] for _ in prompts]
    batched_logits: list[list[mx.array]] = [[] for _ in prompts]
    for i, p in enumerate(prompts):
        lg = model.forward([p], [caches[i]], last_token_only=True)
        mx.eval(lg)
        batched_toks[i].append(int(mx.argmax(lg[0, -1]).item()))
        batched_logits[i].append(lg[0, -1])

    active = [0, 1, 2, 3]
    for step_i in range(1, max(steps_per_slot)):
        # Drop any finished slot (slot 1 leaves at step_i == 5!)
        next_active = [i for i in active if len(batched_toks[i]) < steps_per_slot[i]]
        if next_active != active:
            model.flush_ssm_group()
            active = next_active
        tok_rows = [[batched_toks[i][-1]] for i in active]
        act_caches = [caches[i] for i in active]
        lg = model.forward(tok_rows, act_caches, last_token_only=True)
        mx.eval(lg)
        for bi, slot_i in enumerate(active):
            batched_toks[slot_i].append(int(mx.argmax(lg[bi, -1]).item()))
            batched_logits[slot_i].append(lg[bi, -1])

    model.flush_ssm_group()

    for i in range(4):
        assert batched_toks[i] == solo_toks[i], f"Batch4 slot {i} greedy mismatch"
        for s_idx in range(steps_per_slot[i]):
            diff = float(
                mx.max(
                    mx.abs(
                        batched_logits[i][s_idx].astype(mx.float32)
                        - solo_logits[i][s_idx].astype(mx.float32)
                    )
                ).item()
            )
            assert diff < 2e-2, f"Batch4 slot {i} step {s_idx} diff={diff}"


# ---------------------------------------------------------------------------
# 5. Memory-budget pre-flight guard tests
# ---------------------------------------------------------------------------


def test_memory_budget_preflight_refuses_when_low(monkeypatch):
    """Engine MUST refuse to load if available memory < model footprint (prevents IOGPU wedge)."""
    monkeypatch.delenv("FE_SKIP_MEM_PREFLIGHT", raising=False)

    # 85 GiB model + 4 GiB cache + 2 GiB workspace = 91 GiB required
    req_weights = 85 * (1 << 30)
    # Only 35 GiB available (e.g. live mlx-serve still running!) -> MUST raise MemoryError
    with pytest.raises(MemoryError, match="Refusing to load model"):
        check_memory_budget(
            req_weights,
            ram_cache_gb=4.0,
            workspace_gb=2.0,
            available_bytes_override=35 * (1 << 30),
        )

    # 110 GiB available -> MUST pass
    rep = check_memory_budget(
        req_weights,
        ram_cache_gb=4.0,
        workspace_gb=2.0,
        available_bytes_override=110 * (1 << 30),
    )
    assert rep["available_gb"] == 110.0
    assert rep["required_gb"] == 91.0

    # Parse sample macOS vm_stat output accurately
    sample_vm = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                               100000.\n"
        "Pages active:                             500000.\n"
        "Pages inactive:                           200000.\n"
        "Pages speculative:                         50000.\n"
        "Pages wired down:                         120000.\n"
        "Pages purgeable:                           50000.\n"
    )
    parsed = parse_vm_stat_available_bytes(sample_vm)
    assert parsed["page_size"] == 16384
    assert parsed["available_bytes"] == (100000 + 200000 + 50000 + 50000) * 16384

    # Real macOS vm_stat + Flash-V31-map index estimate (read-only metadata!)
    live_mem = get_system_memory_info()
    assert live_mem["page_size"] > 0 and live_mem["available_bytes"] > 0
    model_dir = Path(os.environ.get("FE_MODEL_DIR", "/nonexistent-model-dir"))
    if (model_dir / "model.safetensors.index.json").exists():
        est = estimate_model_weight_bytes(model_dir, load_mtp=True)
        # 84.69 GB == 78.87 GiB
        assert 75 * (1 << 30) < est < 85 * (1 << 30)


# ---------------------------------------------------------------------------
# 6. Real tiny Qwen4ExpModel + scheduler worker thread + HTTP (stream & non-stream)
# ---------------------------------------------------------------------------


def test_real_tiny_model_http_worker_thread_stream_and_nonstream(tmp_path: Path):
    """End-to-end regression test for MLX thread-local GPU stream bug:
    loads real Qwen4ExpModel on the main thread, runs InferenceScheduler in its
    worker thread, serves HTTP stream + non-stream + prefix cache + SSD reload,
    and asserts ZERO errors."""
    cfg = tiny_qwen4_config(indexer_budget=16, indexer_compress_ratio=4, include_mtp=True)
    flags = EngineFlags(
        batch=True,
        prefix_cache=True,
        ssd_cache=True,
        ssd_cache_dir=str(tmp_path / "ssd_http"),
        chunked_prefill=True,
        priority=True,
        fused_kernels=True,
        mtp=False,
        block_size=8,
        checkpoint_stride=8,
        prefill_chunk=16,
    )
    model = build_tiny_test_model(cfg, seed=909, flags=flags, quantize_mixed=True)

    class _TinyTok:
        eos_token_ids = {2}
        def render_chat(self, messages, **kwargs):
            return "|".join(m.get("content", "") for m in messages), False
        def encode(self, text: str) -> list[int]:
            return [10 + (ord(c) % 200) for c in text] or [10]
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(65 + (i % 26)) for i in ids)
        def find_system_end_token_pos(self, text: str, ids: list[int]) -> int | None:
            return None

    sched = InferenceScheduler(model, flags=flags, model_fp="tiny_http")
    sched.start()
    rt = EngineRuntime(model, _TinyTok(), sched, model_id="Flash-V31-map")
    httpd = create_http_server(rt, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        prompt_text = "A" * 24  # 24 tokens = 3 blocks of 8
        # 1. Non-stream request on worker thread
        b1 = {
            "model": "Flash-V31-map",
            "messages": [{"role": "user", "content": prompt_text}],
            "max_tokens": 5,
            "temperature": 0,
            "stream": False,
        }
        r1 = json.load(
            urllib.request.urlopen(
                urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    json.dumps(b1).encode(),
                    {"Content-Type": "application/json"},
                ),
                timeout=20,
            )
        )
        assert "error" not in r1
        assert r1["usage"]["completion_tokens"] == 5
        assert len(r1["choices"][0]["message"]["content"]) == 5

        # 2. Flush RAM to SSD, then run SSE stream request hitting SSD cache in worker thread!
        urllib.request.urlopen(
            urllib.request.Request(f"http://127.0.0.1:{port}/v1/cache/flush_ram", b"{}", method="POST"),
            timeout=10,
        ).read()
        b2 = dict(b1, stream=True, stream_options={"include_usage": True})
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json.dumps(b2).encode(),
            {"Content-Type": "application/json"},
        )
        stream_text = ""
        usage = None
        saw_done = False
        with urllib.request.urlopen(req2, timeout=20) as resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                pl = line[5:].strip()
                if pl == "[DONE]":
                    saw_done = True
                    break
                ev = json.loads(pl)
                assert "error" not in ev, f"StreamEvent error: {ev}"
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices", []):
                    dl = ch.get("delta", {})
                    stream_text += dl.get("content") or ""
        assert saw_done
        assert usage is not None
        assert usage["completion_tokens"] == 5
        assert usage["prompt_tokens_details"]["cached_tokens"] == 16
        assert stream_text == r1["choices"][0]["message"]["content"]
    finally:
        httpd.shutdown()
        httpd.server_close()
        sched.stop()


# ---------------------------------------------------------------------------
# 7. Cross-bot concurrent shared-prefix reuse + round-robin cold interleaving
# ---------------------------------------------------------------------------


def test_concurrent_shared_prefix_reuses_all_checkpoint_boundaries(tmp_path: Path):
    """Two concurrent bots sharing an N-block prefix + divergent suffixes:
    leader prefills the shared prefix once, follower reuses ALL N shared checkpoint blocks!"""
    cfg = tiny_qwen4_config(indexer_budget=16, indexer_compress_ratio=4)
    flags = EngineFlags(
        batch=True,
        prefix_cache=True,
        ssd_cache=False,
        chunked_prefill=True,
        priority=True,
        fused_kernels=True,
        block_size=8,
        checkpoint_stride=16,
        prefill_chunk=16,
    )
    model = build_tiny_test_model(cfg, seed=1111, flags=flags)
    pc = PagedPrefixCache(
        block_size=8, ram_budget_bytes=64 * (1 << 20), ssd_enabled=False, model_fp="shared_rr"
    )
    sched = InferenceScheduler(model, flags=flags, prefix_cache=pc, model_fp="shared_rr")

    # 3 checkpoints = 48 shared tokens + 12 divergent suffix tokens each (total 60)
    shared = list(range(10, 58))
    p_a = shared + list(range(100, 112))
    p_b = shared + list(range(150, 162))

    req_a = GenerationRequest("botA", p_a, max_tokens=4, stop_token_ids=set())
    req_b = GenerationRequest("botB", p_b, max_tokens=4, stop_token_ids=set())
    req_b.created_at = req_a.created_at + 0.01  # arrived right after botA!
    sched.submit(req_a)
    sched.submit(req_b)

    while req_a.finish_reason is None or req_b.finish_reason is None:
        sched.step()

    assert req_a.cached_tokens == 0
    # Bot B MUST reuse ALL 48 shared tokens (3 full checkpoint strides!) even though submitted concurrently!
    assert req_b.cached_tokens == 48, f"Expected 48 cached tokens for concurrent Bot B, got {req_b.cached_tokens}"

    # Verify numerical parity of Bot B against solo recompute
    c_ref = RequestCache(model.tc, block_size=8)
    for i in range(0, len(p_b), 16):
        lg = model.forward([p_b[i : i + 16]], [c_ref], last_token_only=True)
        mx.eval(lg)
    ref_toks = [int(mx.argmax(lg[0, -1]).item())]
    for _ in range(3):
        lg = model.forward([[ref_toks[-1]]], [c_ref], last_token_only=True)
        mx.eval(lg)
        ref_toks.append(int(mx.argmax(lg[0, -1]).item()))
    assert req_b.generated_tokens == ref_toks


def test_round_robin_interleaves_unique_cold_prefills_and_drains_fg():
    """Unique cold prefills interleave chunks round-robin (A, B, A, B),
    and a foreground priority-0 turn drains its decode tokens without waiting behind bg chunks."""
    class _FastFake:
        def __init__(self):
            self.config = tiny_qwen4_config(vocab_size=256, include_mtp=False)
            self.tc = self.config.text_config
            self.mtp = None

        def forward(self, token_ids_per_slot, caches=None, **kwargs):
            B = len(token_ids_per_slot)
            S = len(token_ids_per_slot[0])
            if caches is not None:
                for c in caches:
                    c.offset += S
            logits = mx.zeros((B, 1, 256), dtype=mx.float32)
            logits[:, 0, 15] = 10.0
            return logits

    flags = EngineFlags(
        batch=True,
        prefix_cache=False,
        chunked_prefill=True,
        priority=True,
        prefill_chunk=16,
        block_size=8,
        short_prompt_threshold=12,
    )
    sched = InferenceScheduler(_FastFake(), flags=flags)
    r1 = GenerationRequest("u1", list(range(1, 65)), max_tokens=2, stop_token_ids=set())
    r2 = GenerationRequest("u2", list(range(101, 165)), max_tokens=2, stop_token_ids=set())
    sched.submit(r1)
    sched.submit(r2)

    # First 4 ticks must strictly alternate u1, u2, u1, u2!
    for _ in range(4):
        sched.step()
    prefill_order = [e["req"] for e in sched.step_trace if e["kind"] == "prefill"]
    assert prefill_order[:4] == ["u1", "u2", "u1", "u2"], f"Expected RR interleaving, got {prefill_order}"

    # Now submit a short foreground turn mid-prefill (max_tokens=3)
    fg = GenerationRequest("fg", [5, 6, 7, 8], max_tokens=3, stop_token_ids=set())
    sched.submit(fg)
    trace_start = len(sched.step_trace)
    # Run 3 ticks: fg prefills (tok 1), decodes tok 2, decodes tok 3 (finishing) with ZERO bg prefills in between!
    for _ in range(3):
        sched.step()
    assert fg.finish_reason == "length" and len(fg.generated_tokens) == 3
    sub_trace = sched.step_trace[trace_start:]
    fg_events = [i for i, e in enumerate(sub_trace) if e.get("req") == "fg" or "fg" in e.get("reqs", [])]
    assert len(fg_events) == 3  # 1 prefill + 2 decodes
    # Zero background prefill chunks between fg's first event and fg's completion!
    between = sub_trace[fg_events[0] : fg_events[-1] + 1]
    assert not any(e["kind"] == "prefill" and e["req"] != "fg" for e in between), f"BG ran mid-FG: {between}"


def test_pld_ngram_lookup_spec_gate_and_greedy_equivalence():
    """Verify PLD reverse n-gram matching, prompt-time & runtime spec-gates (with mid-request
    re-enable), and exact greedy equivalence of FE_PLD=1 + FE_MTP=1 vs plain decode."""
    from flash_engine.pld import (
        SpecGateState,
        find_pld_match,
        ngram_repeat_score,
        tail_match_fraction,
    )

    # 1. Reverse n-gram lookup returns latest prior match
    committed = [1, 2, 3, 10, 11, 1, 2, 3, 20, 21, 22, 1, 2, 3]
    assert find_pld_match(committed, key_len=3, max_draft=5) == [20, 21, 22, 1, 2]
    assert find_pld_match([1, 2, 3, 4, 5, 6], key_len=3, max_draft=5) is None

    # 2. Prompt-time gate disables novel prompts and enables repetitive prompts
    echo_prompt = [5, 6, 7, 8, 9] * 20
    novel_prompt = list(range(100, 200))
    assert ngram_repeat_score(echo_prompt, 3) > 0.5
    assert ngram_repeat_score(novel_prompt, 3) == 0.0
    g_echo = SpecGateState.for_request(echo_prompt, enable_pld=True, enable_mtp=False, use_spec_gate=True)
    g_novel = SpecGateState.for_request(novel_prompt, enable_pld=True, enable_mtp=False, use_spec_gate=True)
    assert not g_echo.pld_disabled_runtime
    assert g_novel.pld_disabled_runtime

    # 3. Runtime yield gate disables on low yield, then mid-request re-enable turns PLD back on
    for _ in range(8):
        g_echo.record_pld_step(used_lookup=False, accepted=0)
    assert g_echo.pld_disabled_runtime
    echo_tail = novel_prompt + [100, 101, 102, 103, 104, 105, 106, 107] * 4
    assert tail_match_fraction(echo_tail, window=32, key_len=3) >= 0.25
    re_enabled = False
    for _ in range(32):
        if g_echo.should_try_pld(echo_tail, generated_len=32, key_len=3):
            re_enabled = True
            break
    assert re_enabled and not g_echo.pld_disabled_runtime

    # 4. End-to-end tiny model greedy parity: FE_PLD=1 + FE_MTP=1 == plain decode
    cfg = tiny_qwen4_config(vocab_size=256, include_mtp=True)
    m_plain = build_tiny_test_model(cfg, seed=808, flags=EngineFlags(mtp=False, pld=False))
    m_spec = build_tiny_test_model(cfg, seed=808, flags=EngineFlags(mtp=True, mtp_depth=3, pld=True, pld_draft_len=5, spec_gate=False))
    prompt = ([10, 11, 12, 13, 14, 15] * 4) + [10, 11, 12]

    sp = InferenceScheduler(m_plain, flags=EngineFlags(prefix_cache=False, mtp=False, pld=False))
    rp = GenerationRequest("plain", prompt, max_tokens=10, stop_token_ids=set())
    sp.submit(rp)
    while rp.finish_reason is None:
        sp.step()

    ss = InferenceScheduler(m_spec, flags=EngineFlags(prefix_cache=False, mtp=True, mtp_depth=3, pld=True, pld_draft_len=5, spec_gate=False))
    rs = GenerationRequest("spec", prompt, max_tokens=10, stop_token_ids=set())
    ss.submit(rs)
    while rs.finish_reason is None:
        ss.step()

    assert rs.generated_tokens == rp.generated_tokens
    assert (ss.pld_total_drafts + ss.mtp_total_drafts) > 0


def test_iter4_metal_kernels_exact_vs_reference():
    """Verify fe_hc_write_group_norm, fe_moe_router_topk, fe_moe_unsort_weighted_sum,
    and fe_gated_delta_capture_seq match reference MLX ops."""
    from flash_engine import kernels

    mx.random.seed(123)
    # 1. fe_hc_write_group_norm
    h = mx.random.normal((1, 8, 4 * 256)).astype(mx.bfloat16) * 0.5
    bo = mx.random.normal((1, 8, 256)).astype(mx.bfloat16) * 0.2
    inj = mx.random.uniform(0.0, 2.0, (1, 8, 4)).astype(mx.bfloat16)
    nw = mx.ones((4 * 256,), dtype=mx.bfloat16)
    hn_k, nrm_k = kernels.fused_hc_write_group_norm(h, bo, inj, nw, 4, 256, 1e-6)
    hn_r = kernels.compiled_hc_write(h, bo, inj)
    nrm_r = kernels.compiled_group_rmsnorm(hn_r, nw, 256, 1e-6)
    mx.eval(hn_k, nrm_k, hn_r, nrm_r)
    assert float(mx.max(mx.abs(hn_k.astype(mx.float32) - hn_r.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(nrm_k.astype(mx.float32) - nrm_r.astype(mx.float32))).item()) < 2e-3

    # 2. fe_moe_router_topk (exact expert set + 0.0 weight diff!)
    lg = mx.random.normal((1, 8, 512)).astype(mx.bfloat16) * 2.0
    ik, wk = kernels.fused_moe_router_topk(lg, 10)
    ir, wr = kernels.compiled_moe_route(lg, 10)
    mx.eval(ik, wk, ir, wr)
    for t in range(8):
        assert sorted(ik[0, t].tolist()) == sorted(ir[0, t].tolist())
        mk = dict(zip(ik[0, t].tolist(), wk[0, t].astype(mx.float32).tolist()))
        mr = dict(zip(ir[0, t].tolist(), wr[0, t].astype(mx.float32).tolist()))
        for e in mk:
            assert abs(mk[e] - mr[e]) == 0.0

    # 3. fe_gated_delta_capture_seq matches step-by-step state_out at every intermediate t!
    B, T, Hk, Hv, D = 1, 5, 4, 8, 128
    q = mx.random.normal((B, T, Hk, D)).astype(mx.bfloat16) * 0.1
    k = mx.random.normal((B, T, Hk, D)).astype(mx.bfloat16) * 0.1
    v = mx.random.normal((B, T, Hv, D)).astype(mx.bfloat16) * 0.1
    a = mx.random.normal((B, T, Hv)).astype(mx.bfloat16) * 0.2
    b = mx.random.normal((B, T, Hv)).astype(mx.bfloat16) * 0.2
    Al = mx.random.normal((Hv,)).astype(mx.float32) * 0.1
    db = mx.ones((Hv,), dtype=mx.bfloat16) * 0.5
    s0 = mx.random.normal((B, Hv, D, D)).astype(mx.float32) * 0.05
    y_cap, s_fin, s_seq = kernels.gated_delta_update_capture_seq(q, k, v, a, b, Al, db, state=s0, use_kernel=True)
    mx.eval(y_cap, s_fin, s_seq)
    assert s_seq is not None and s_seq.shape == (T, B, Hv, D, D)
    for t_keep in (1, 2, 3, 4):
        _, s_ref = kernels.gated_delta_update(q[:, :t_keep], k[:, :t_keep], v[:, :t_keep], a[:, :t_keep], b[:, :t_keep], Al, db, state=s0, use_kernel=True)
        mx.eval(s_ref)
        assert float(mx.max(mx.abs(s_seq[t_keep - 1] - s_ref)).item()) < 1e-5
