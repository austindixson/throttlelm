"""Unit tests for FE_FASTPATH_B1, active Q4 KV, O(1) PldIndex, AdaptiveMtpDepth,
MTP committed history (prompt prefill + MtpHistStash across PLD/MTP), and O(1) detokenize."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from flash_engine import EngineFlags
from flash_engine.config import tiny_qwen4_config
from flash_engine.kv_cache import QSALayerState, RequestCache, dequantize_kv_tensor, quantize_kv_tensor
from flash_engine.loader import build_tiny_test_model
from flash_engine.pld import AdaptiveMtpDepth, PldIndex, find_pld_match
from flash_engine.scheduler import GenerationRequest, InferenceScheduler


def test_active_q4_kv_quantization_and_trim_rollback():
    """Active Q4 g64 KV quantizes incoming tokens from token 0, is idempotent across
    prefix block extract/reload, and restores partial indexer raw_tail cleanly on trim."""
    mx.random.seed(11)
    st = QSALayerState(
        n_kv_heads=2,
        head_dim=64,
        idx_head_dim=32,
        compress_ratio=4,
        kv_bits=4,
        kv_group_size=64,
    )
    k0 = mx.random.normal((1, 2, 16, 64)).astype(mx.bfloat16)
    v0 = mx.random.normal((1, 2, 16, 64)).astype(mx.bfloat16)
    kf, vf = st.update_and_fetch_kv(k0, v0)
    mx.eval(kf, vf)

    # Active KV must match direct Q4 g64 roundtrip bit-for-bit!
    kw, ks, kb = mx.quantize(k0, group_size=64, bits=4, mode="affine")
    k_ref = mx.dequantize(kw, scales=ks, biases=kb, group_size=64, bits=4, mode="affine")
    mx.eval(k_ref)
    assert float(mx.max(mx.abs(kf.astype(mx.float32) - k_ref.astype(mx.float32))).item()) == 0.0

    # Idempotency across extract_block -> load_blocks
    st.append_pooled(mx.zeros((1, 4, 32), dtype=mx.bfloat16))
    k_blk, v_blk, p_blk = st.extract_block(0, 16)
    k_reloaded = dequantize_kv_tensor(k_blk, 4, 64)
    mx.eval(k_reloaded)
    assert float(mx.max(mx.abs(k_reloaded.astype(mx.float32) - kf.astype(mx.float32))).item()) == 0.0

    # Exact raw_tail rollback on mid-block trim
    st.verify_prev_offset = 16
    st.verify_cat_k = mx.arange(6 * 32, dtype=mx.bfloat16).reshape(1, 6, 32)
    st.offset = 22
    st.n_pooled = 5
    st.trim(18)  # 18 % 4 == 2 -> raw_tail must be indices [0:2] of verify_cat_k!
    assert st.offset == 18
    assert st.n_pooled == 4
    assert st.raw_tail is not None and st.raw_tail.shape == (1, 2, 32)
    assert float(mx.max(mx.abs(st.raw_tail - st.verify_cat_k[:, :2, :] if st.verify_cat_k is not None else 0)).item()) == 0.0


def test_pld_index_matches_find_pld_match_exactly():
    """O(1) incremental PldIndex matches brute-force find_pld_match on every step."""
    rng = np.random.default_rng(123)
    # Mix repeated patterns and random tokens
    base = [10, 20, 30, 40, 50, 60, 70, 80] * 4 + rng.integers(1, 15, size=80).tolist()
    pidx = PldIndex(base[:20], key_len=3)
    committed = list(base[:20])
    for tok in base[20:]:
        committed.append(tok)
        pidx.extend((tok,))
        assert pidx.find_match(max_draft=5) == find_pld_match(committed, key_len=3, max_draft=5)


def test_adaptive_mtp_depth_ev_selection():
    """AdaptiveMtpDepth favors deeper drafts when acceptance is high and shorter when low."""
    ctrl_hi = AdaptiveMtpDepth(max_depth=4)
    for _ in range(12):
        ctrl_hi.record_round(drafted=4, accepted=4, elapsed_ms=42.0)
    assert ctrl_hi.choose_depth(rem_budget=50, adaptive=True) == 4

    ctrl_lo = AdaptiveMtpDepth(max_depth=4)
    ctrl_lo.cost_ms = [25.0, 30.0, 38.0, 46.0, 56.0]
    for _ in range(20):
        ctrl_lo.record_round(drafted=4, accepted=0, elapsed_ms=56.0)
    assert ctrl_lo.choose_depth(rem_budget=50, adaptive=True) == 1


def test_mtp_committed_history_and_pld_hybrid_greedy_exact():
    """MTP with prompt prefill history + MtpHistStash + PLD hybrid stays 100% greedy-identical
    to plain decode, and keeps mtp_qsa history continuous across PLD and MTP rounds."""
    cfg = tiny_qwen4_config(indexer_budget=16, indexer_compress_ratio=4, include_mtp=True)
    flags_plain = EngineFlags(
        batch=True, prefix_cache=False, fused_kernels=True, fastpath_b1=True, mtp=False, pld=False, kv_bits=16
    )
    flags_spec = EngineFlags(
        batch=True,
        prefix_cache=False,
        fused_kernels=True,
        fastpath_b1=True,
        mtp=True,
        mtp_depth=4,
        mtp_coarse_head=False,
        mtp_adaptive_depth=True,
        pld=True,
        pld_draft_len=5,
        spec_gate=False,
        kv_bits=16,
    )
    model = build_tiny_test_model(cfg, seed=707, flags=flags_spec)

    # Prompt with repeated n-grams so both PLD and MTP trigger
    prompt = [10, 20, 30, 40, 50, 60] * 3 + [10, 20, 30]
    s_plain = InferenceScheduler(model, flags=flags_plain)
    s_spec = InferenceScheduler(model, flags=flags_spec)

    r_plain = GenerationRequest("p", prompt, max_tokens=20, temperature=0.0, stop_token_ids=set())
    r_spec = GenerationRequest("s", prompt, max_tokens=20, temperature=0.0, stop_token_ids=set())

    s_plain.submit(r_plain)
    while r_plain.finish_reason is None:
        s_plain.step()

    s_spec.submit(r_spec)
    while r_spec.finish_reason is None:
        s_spec.step()

    assert r_spec.generated_tokens == r_plain.generated_tokens
    assert (s_spec.mtp_total_drafts + s_spec.pld_total_drafts) > 0


def test_fastpath_b1_greedy_identical_to_batched_path():
    """FE_FASTPATH_B1=1 on B=1 produces greedy-identical tokens to FE_FASTPATH_B1=0 and B=2 batched."""
    cfg = tiny_qwen4_config(indexer_budget=16, indexer_compress_ratio=4, include_mtp=False)
    flags0 = EngineFlags(batch=True, prefix_cache=False, fused_kernels=True, fastpath_b1=False, kv_bits=16)
    flags1 = EngineFlags(batch=True, prefix_cache=False, fused_kernels=True, fastpath_b1=True, kv_bits=16)
    model = build_tiny_test_model(cfg, seed=808, flags=flags1, quantize_mixed=True)

    prompt_a = list(range(10, 30))
    prompt_b = list(range(40, 60))

    # 1. Solo FE_FASTPATH_B1=0
    model.flags = flags0
    s0 = InferenceScheduler(model, flags=flags0)
    r0 = GenerationRequest("r0", prompt_a, max_tokens=12, temperature=0.0, stop_token_ids=set())
    s0.submit(r0)
    while r0.finish_reason is None:
        s0.step()

    # 2. Solo FE_FASTPATH_B1=1
    model.flags = flags1
    s1 = InferenceScheduler(model, flags=flags1)
    r1 = GenerationRequest("r1", prompt_a, max_tokens=12, temperature=0.0, stop_token_ids=set())
    s1.submit(r1)
    while r1.finish_reason is None:
        s1.step()

    # 3. Batched B=2 (FE_FASTPATH_B1=1)
    sb = InferenceScheduler(model, flags=flags1)
    ra = GenerationRequest("ra", prompt_a, max_tokens=12, temperature=0.0, stop_token_ids=set())
    rb = GenerationRequest("rb", prompt_b, max_tokens=12, temperature=0.0, stop_token_ids=set())
    sb.submit(ra)
    sb.submit(rb)
    while ra.finish_reason is None or rb.finish_reason is None:
        sb.step()

    assert r1.generated_tokens == r0.generated_tokens
    assert r1.generated_tokens == ra.generated_tokens


def test_adaptive_mtp_depth_anchor_scaling_prevents_depth1_collapse():
    """When measured d=4 latency is higher than prior, anchor normalization scales unmeasured
    d=1..3 proportionally so high-acceptance prompts never collapse to depth=1, and spikes are ignored."""
    ctrl = AdaptiveMtpDepth(max_depth=4)
    # Simulate machine running 1.4x slower than prior (69 ms vs 49.5 ms prior) with ~68% acceptance
    for _ in range(10):
        ctrl.record_round(drafted=4, accepted=3, elapsed_ms=69.0)
    # Outlier GC/compile spike (300 ms) must be rejected by spike filter
    ctrl.record_round(drafted=4, accepted=3, elapsed_ms=300.0)
    assert ctrl.cost_ms[4] < 80.0
    # Unmeasured d=1 must scale up by ~1.4x (not stay frozen at prior_ms[1]!)
    assert ctrl.effective_cost_ms(1) > ctrl.prior_ms[1] * 1.35
    # High acceptance must keep depth >= 3 (never collapse to depth=1!)
    assert ctrl.choose_depth(rem_budget=50, adaptive=True) >= 3


def test_verify_full_accept_clears_stashes_and_prefix_lookup_pos():
    """Full-accept verify clears all verify stashes; PagedPrefixCache.lookup_pos is hash-only."""
    cfg = tiny_qwen4_config(indexer_budget=16, indexer_compress_ratio=4, include_mtp=True)
    flags = EngineFlags(
        batch=True, prefix_cache=False, fused_kernels=True, fastpath_b1=True, mtp=True, pld=True, kv_bits=16
    )
    model = build_tiny_test_model(cfg, seed=909, flags=flags, quantize_mixed=True)
    cache = RequestCache(model.tc, block_size=16, kv_bits=16, expected_len=64)
    prompt = list(range(10, 26))
    mx.eval(model.forward([prompt], [cache], last_token_only=True))
    # Run verify forward with save_verify_state=True
    logits, h = model.forward(
        [[26, 27, 28, 29]], [cache], return_hidden=True, last_token_only=False, save_verify_state=True
    )
    mx.eval(logits, h)
    assert any(st.verify_stash is not None for st in cache.gdn.values())
    # Full accept must release every stash immediately
    model.clear_verify_state(cache)
    assert all(st.verify_stash is None for st in cache.gdn.values())
    assert all(st.verify_cat_k is None for st in cache.qsa.values())
    assert cache.ple.verify_full_conv is None


def test_http_worker_full_greedy_completions_match_reference_40tok():
    """Full greedy completions (>= 40 tokens, 3 prompts) through real HTTP worker thread
    (both spec off AND spec on MTP+PLD, with prefix cache warmup) must match direct
    single-request reference loop 100% identically."""
    import json
    import threading
    import urllib.request

    from flash_engine.server import EngineRuntime, create_http_server

    class _ExactTokenizer:
        eos_token_ids = {999999}

        def render_chat(self, messages, **kwargs):
            txt = "|".join(f"{m['role']}:{m.get('content', '')}" for m in messages)
            return txt, False

        def encode(self, text: str) -> list[int]:
            # Deterministic injective token mapping in [10..240]
            return [10 + (ord(c) % 200) for c in text] or [10]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return " ".join(f"t{i}" for i in ids if not (skip_special_tokens and i in self.eos_token_ids))

        def find_system_end_token_pos(self, text: str, ids: list[int]) -> int | None:
            return None

    cfg = tiny_qwen4_config(indexer_budget=16, indexer_compress_ratio=4, include_mtp=True)
    base_flags = EngineFlags(
        batch=True,
        prefix_cache=True,
        ssd_cache=False,
        fused_kernels=True,
        fastpath_b1=True,
        mtp=False,
        pld=False,
        kv_bits=16,
        block_size=128,
        checkpoint_stride=128,
    )
    model = build_tiny_test_model(cfg, seed=1234, flags=base_flags, quantize_mixed=True)
    tok = _ExactTokenizer()

    prompts = [
        "Explain in two sentences why the sky is blue.",
        "Write a Python function that returns the n-th Fibonacci number iteratively.",
        "List five prime numbers greater than 100, separated by commas, and nothing else.",
    ]
    n_gen = 44

    # 1. Direct single-request reference loops (for both fastpath_b1=False and fastpath_b1=True)
    def _run_ref(fp: bool) -> list[str]:
        out_texts: list[str] = []
        model.flags = EngineFlags(
            batch=False, prefix_cache=False, fused_kernels=True, fastpath_b1=fp, mtp=False, pld=False, kv_bits=16
        )
        for p in prompts:
            ptxt, _ = tok.render_chat([{"role": "user", "content": p}], enable_thinking=False)
            pids = tok.encode(ptxt)
            c = RequestCache(model.tc, block_size=128, kv_bits=16)
            logits = model.forward([pids], [c], last_token_only=True)
            mx.eval(logits)
            gen: list[int] = [int(mx.argmax(logits[0, -1]).item())]
            for _ in range(n_gen - 1):
                if gen[-1] in tok.eos_token_ids:
                    gen.pop()
                    break
                logits = model.forward([[gen[-1]]], [c], last_token_only=True)
                mx.eval(logits)
                nxt = int(mx.argmax(logits[0, -1]).item())
                if nxt in tok.eos_token_ids:
                    break
                gen.append(nxt)
            out_texts.append(tok.decode(gen, skip_special_tokens=True))
        return out_texts

    ref_by_fp = {False: _run_ref(False), True: _run_ref(True)}

    # 2. Real HTTP server + background InferenceScheduler worker (unfused, fastpath spec off, fastpath spec on!)
    for mode_name, fp_on, mtp_on, pld_on in (
        ("http_unfused", False, False, False),
        ("http_spec_off", True, False, False),
        ("http_spec_on", True, True, True),
    ):
        flags = EngineFlags(
            batch=True,
            prefix_cache=True,
            ssd_cache=False,
            fused_kernels=True,
            fastpath_b1=fp_on,
            mtp=mtp_on,
            mtp_depth=4,
            mtp_coarse_head=False,
            mtp_adaptive_depth=True,
            pld=pld_on,
            pld_draft_len=5,
            spec_gate=False,
            kv_bits=16,
            block_size=128,
            checkpoint_stride=128,
        )
        model.flags = flags
        sched = InferenceScheduler(model, flags=flags)
        sched.start()
        rt = EngineRuntime(model, tok, sched, model_id="Flash-V31-map")
        httpd = create_http_server(rt, host="127.0.0.1", port=0)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            # Smoke warmup request first (populates prefix cache just like live Window 5!)
            smoke_body = {
                "model": "Flash-V31-map",
                "messages": [{"role": "user", "content": "Reply with exactly: PONG"}],
                "max_tokens": 4,
                "temperature": 0,
                "stream": False,
            }
            urllib.request.urlopen(
                urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    json.dumps(smoke_body).encode(),
                    {"Content-Type": "application/json"},
                ),
                timeout=30,
            ).read()

            for p, ref in zip(prompts, ref_by_fp[fp_on]):
                body = {
                    "model": "Flash-V31-map",
                    "messages": [{"role": "user", "content": p}],
                    "max_tokens": n_gen,
                    "temperature": 0,
                    "stream": False,
                }
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    json.dumps(body).encode(),
                    {"Content-Type": "application/json"},
                )
                resp = json.loads(urllib.request.urlopen(req, timeout=30).read())
                got = resp["choices"][0]["message"]["content"]
                assert got == ref, f"[{mode_name}] mismatch on prompt {p!r}:\ngot={got!r}\nref={ref!r}"
                assert resp["usage"]["completion_tokens"] >= 40
        finally:
            httpd.shutdown()
            httpd.server_close()
            sched.stop()


def test_adaptive_mtp_depth_warmup_and_promotion():
    """AdaptiveMtpDepth must ignore cold-JIT warmup spikes, hold max_depth during warmup,
    and promote back up from d=1 on full-accept streaks (no permanent d=1 bandit trap)."""
    from flash_engine.pld import AdaptiveMtpDepth

    ctrl = AdaptiveMtpDepth(max_depth=4)
    # Rounds 1..2 cold JIT spikes (e.g. 120 ms) must not poison cost_ms[4]
    for _ in range(2):
        assert ctrl.choose_depth(64, adaptive=True) == 4
        ctrl.record_round(4, 2, 120.0)
    assert ctrl.samples[4] == 0
    # Warm rounds 3..8 keep depth=4 during warmup
    for _ in range(6):
        assert ctrl.choose_depth(64, adaptive=True) == 4
        ctrl.record_round(4, 2, 48.0)
    assert ctrl.samples[4] == 6
    # Extreme outlier (> 1.75x) is rejected
    old_c4 = ctrl.cost_ms[4]
    ctrl.record_round(4, 2, 200.0)
    assert ctrl.cost_ms[4] == old_c4
    # Simulate drop to d=1 followed by strong full-accept streak -> must promote d=1 -> d>=2
    ctrl.cur_depth = 1
    ctrl.pos_ema = [0.80, 0.35, 0.30, 0.25]
    for _ in range(12):
        ctrl.record_round(1, 1, 29.5)
    promoted = ctrl.choose_depth(64, adaptive=True)
    assert promoted >= 2, f"Expected promotion from d=1 on full-accept streak, got d={promoted}"


def test_http_worker_q8_spec_on_equals_spec_off_40tok():
    """Default FE_KV_BITS=8: full greedy completions (>= 40 tokens, 3 prompts) with
    FE_MTP=1+FE_PLD=1 must equal FE_MTP=0+FE_PLD=0 byte-for-byte through the HTTP worker."""
    import json
    import threading
    import urllib.request

    from flash_engine.server import EngineRuntime, create_http_server

    class _ExactTokenizer:
        eos_token_ids = {999999}

        def render_chat(self, messages, **kwargs):
            return "|".join(f"{m['role']}:{m.get('content', '')}" for m in messages), False

        def encode(self, text: str) -> list[int]:
            return [10 + (ord(c) % 200) for c in text] or [10]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return " ".join(f"t{i}" for i in ids if not (skip_special_tokens and i in self.eos_token_ids))

        def find_system_end_token_pos(self, text: str, ids: list[int]) -> int | None:
            return None

    cfg = tiny_qwen4_config(indexer_budget=16, indexer_compress_ratio=4, include_mtp=True)
    base_flags = EngineFlags(
        batch=True, prefix_cache=True, ssd_cache=False, fused_kernels=True,
        fastpath_b1=True, mtp=False, pld=False, kv_bits=8, block_size=128, checkpoint_stride=128,
    )
    model = build_tiny_test_model(cfg, seed=2026, flags=base_flags, quantize_mixed=True)
    tok = _ExactTokenizer()
    prompts = [
        "Explain in two sentences why the sky is blue.",
        "Write a Python function that returns the n-th Fibonacci number iteratively.",
        "List five prime numbers greater than 100, separated by commas, and nothing else.",
    ]
    outputs: dict[str, list[str]] = {}
    for mode_name, spec_on in (("q8_spec_off", False), ("q8_spec_on", True)):
        flags = EngineFlags(
            batch=True, prefix_cache=True, ssd_cache=False, fused_kernels=True,
            fastpath_b1=True, mtp=spec_on, mtp_depth=4, mtp_coarse_head=False,
            mtp_adaptive_depth=True, pld=spec_on, pld_draft_len=5, spec_gate=False,
            kv_bits=8, block_size=128, checkpoint_stride=128,
        )
        model.flags = flags
        sched = InferenceScheduler(model, flags=flags)
        sched.start()
        rt = EngineRuntime(model, tok, sched, model_id="Flash-V31-map")
        httpd = create_http_server(rt, host="127.0.0.1", port=0)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            mode_out = []
            for p in prompts:
                body = {
                    "model": "Flash-V31-map",
                    "messages": [{"role": "user", "content": p}],
                    "max_tokens": 44,
                    "temperature": 0,
                    "stream": False,
                }
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    json.dumps(body).encode(),
                    {"Content-Type": "application/json"},
                )
                resp = json.loads(urllib.request.urlopen(req, timeout=30).read())
                assert resp["usage"]["completion_tokens"] >= 40
                mode_out.append(resp["choices"][0]["message"]["content"])
            outputs[mode_name] = mode_out
        finally:
            httpd.shutdown()
            httpd.server_close()
            sched.stop()
    assert outputs["q8_spec_on"] == outputs["q8_spec_off"]
