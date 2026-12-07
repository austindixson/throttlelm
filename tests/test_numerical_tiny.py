"""Numerical unit tests on tiny random-weight qwen4_exp configs (NO full model load).

Verifies:
1. Batched decode [N, 1] == per-request decode [1, 1] across dense AND sparse QSA lengths
2. Prefix-cache hit (KV blocks + GDN/PLE/QSA checkpoint) == full recompute
3. Chunked prefill == one-shot prefill
4. SSD safetensors round-trip (F_NOCACHE + CPU load) == RAM bit-for-bit
5. Fused Metal kernels (FE_FUSED_KERNELS=1, incl. Dk=128 packed GDN) == unfused reference
6. Q8/Q4 KV block quantization + SSD round-trip
7. MTP speculative decode + zero-weight-read rollback == plain greedy decode
8. PLE EOS boundary reset & deterministic hashing
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from flash_engine import EngineFlags
from flash_engine.config import Qwen4ExpConfig, tiny_qwen4_config
from flash_engine.kernels import gated_delta_ops, gated_delta_update
from flash_engine.kv_cache import RequestCache
from flash_engine.loader import build_tiny_test_model
from flash_engine.ple import NgramHash
from flash_engine.prefix_cache import PagedPrefixCache, compute_block_hashes
from flash_engine.scheduler import GenerationRequest, InferenceScheduler


def _greedy_run_solo(
    model, prompt: list[int], n_gen: int, *, chunk_size: int | None = None
) -> tuple[list[int], list[mx.array], RequestCache]:
    cache = RequestCache(model.tc, block_size=8)
    if chunk_size is None:
        logits = model.forward([prompt], [cache], last_token_only=True)
        mx.eval(logits)
    else:
        logits = None
        for i in range(0, len(prompt), chunk_size):
            logits = model.forward([prompt[i : i + chunk_size]], [cache], last_token_only=True)
            mx.eval(logits)
        assert logits is not None

    out_toks: list[int] = []
    out_logits: list[mx.array] = [logits[0, -1]]
    tok = int(mx.argmax(logits[0, -1]).item())
    out_toks.append(tok)
    for _ in range(n_gen - 1):
        logits = model.forward([[tok]], [cache], last_token_only=True)
        mx.eval(logits)
        out_logits.append(logits[0, -1])
        tok = int(mx.argmax(logits[0, -1]).item())
        out_toks.append(tok)
    return out_toks, out_logits, cache


@pytest.mark.parametrize("quantize_mixed", [False, True])
def test_batched_decode_matches_per_request(quantize_mixed: bool):
    """3 requests of lengths 13 (dense QSA), 29 (sparse QSA > 19), 41 (sparse QSA)
    decoded simultaneously in `[3, 1]` match per-request `[1, 1]` decode."""
    cfg = tiny_qwen4_config(indexer_budget=16, indexer_compress_ratio=4)
    flags = EngineFlags(fused_kernels=True, mtp=False)
    model = build_tiny_test_model(cfg, seed=101, flags=flags, quantize_mixed=quantize_mixed)

    rng = np.random.default_rng(7)
    prompts = [
        rng.integers(5, 200, size=13).tolist(),
        rng.integers(5, 200, size=29).tolist(),
        rng.integers(5, 200, size=41).tolist(),
    ]
    n_gen = 6

    # Solo reference per request
    solo_toks = []
    solo_logits = []
    for p in prompts:
        t, lg, _ = _greedy_run_solo(model, p, n_gen)
        solo_toks.append(t)
        solo_logits.append(lg)

    # Batched: prefill each request into its own RequestCache, then decode all 3 in ONE pass
    caches = [RequestCache(model.tc, block_size=8) for _ in prompts]
    cur_toks = []
    batched_toks = [[] for _ in prompts]
    batched_logits = [[] for _ in prompts]
    for i, p in enumerate(prompts):
        lg = model.forward([p], [caches[i]], last_token_only=True)
        mx.eval(lg)
        batched_logits[i].append(lg[0, -1])
        t = int(mx.argmax(lg[0, -1]).item())
        cur_toks.append(t)
        batched_toks[i].append(t)

    for _ in range(n_gen - 1):
        lg = model.forward([[t] for t in cur_toks], caches, last_token_only=True)
        mx.eval(lg)
        next_cur = []
        for i in range(len(prompts)):
            batched_logits[i].append(lg[i, -1])
            t = int(mx.argmax(lg[i, -1]).item())
            next_cur.append(t)
            batched_toks[i].append(t)
        cur_toks = next_cur

    for i in range(len(prompts)):
        assert batched_toks[i] == solo_toks[i], f"Slot {i} greedy mismatch"
        for step_idx in range(n_gen):
            diff = float(
                mx.max(
                    mx.abs(
                        batched_logits[i][step_idx].astype(mx.float32)
                        - solo_logits[i][step_idx].astype(mx.float32)
                    )
                ).item()
            )
            assert diff < 2e-2, f"Slot {i} step {step_idx} max logit diff={diff}"


def test_chunked_prefill_matches_oneshot():
    """Prefilling 60 tokens in chunks of 16 matches one-shot 60-token prefill."""
    cfg = tiny_qwen4_config(indexer_budget=16, indexer_compress_ratio=4)
    flags = EngineFlags(fused_kernels=True)
    model = build_tiny_test_model(cfg, seed=202, flags=flags)

    prompt = list(range(10, 70))  # 60 tokens (> indexer_budget + ratio - 1 = 19)
    toks_one, lg_one, c_one = _greedy_run_solo(model, prompt, n_gen=5, chunk_size=None)
    toks_chk, lg_chk, c_chk = _greedy_run_solo(model, prompt, n_gen=5, chunk_size=16)

    assert toks_chk == toks_one
    for step_idx in range(5):
        diff = float(
            mx.max(
                mx.abs(lg_one[step_idx].astype(mx.float32) - lg_chk[step_idx].astype(mx.float32))
            ).item()
        )
        assert diff < 3e-2, f"Chunked prefill step {step_idx} diff={diff}"

    # Verify GDN SSM states match closely too
    for li in model.tc.linear_attention_layers:
        s_diff = float(
            mx.max(mx.abs(c_one.gdn[li].ssm_state - c_chk.gdn[li].ssm_state)).item()
        )
        assert s_diff < 1e-2, f"GDN layer {li} ssm_state diff={s_diff}"


def test_prefix_cache_hit_matches_recompute(tmp_path: Path):
    """Shared 32-token prefix + divergent suffixes hits RAM prefix cache and matches recompute."""
    cfg = tiny_qwen4_config(indexer_budget=16, indexer_compress_ratio=4)
    flags = EngineFlags(
        prefix_cache=True,
        ssd_cache=False,
        chunked_prefill=True,
        prefill_chunk=16,
        block_size=8,
        checkpoint_stride=16,
        fused_kernels=True,
    )
    model = build_tiny_test_model(cfg, seed=303, flags=flags)

    shared = list(range(20, 52))  # 32 tokens (4 blocks of 8; checkpoints at 16 and 32)
    prompt_a = shared + list(range(100, 115))  # 47 tokens
    prompt_b = shared + list(range(150, 172))  # 54 tokens

    # Reference recompute for prompt_b (with identical canonical chunking)
    ref_b_toks, ref_b_lg, _ = _greedy_run_solo(model, prompt_b, n_gen=5, chunk_size=16)

    # Run via InferenceScheduler: A populates cache, B hits 32 cached tokens!
    pc = PagedPrefixCache(
        block_size=8, ram_budget_bytes=64 * (1 << 20), ssd_enabled=False, model_fp="tiny"
    )
    sched = InferenceScheduler(model, flags=flags, prefix_cache=pc, model_fp="tiny")

    req_a = GenerationRequest("req_a", prompt_a, max_tokens=4, stop_token_ids=set())
    sched.submit(req_a)
    while req_a.finish_reason is None:
        sched.step()
    assert req_a.cached_tokens == 0

    req_b = GenerationRequest("req_b", prompt_b, max_tokens=5, stop_token_ids=set())
    sched.submit(req_b)
    while req_b.finish_reason is None:
        sched.step()

    assert req_b.cached_tokens == 32, f"Expected 32 cached tokens, got {req_b.cached_tokens}"
    assert req_b.generated_tokens == ref_b_toks
    assert pc.ram_block_hits >= 4
    assert pc.ram_cp_hits >= 1


def test_ssd_roundtrip_bit_identical_to_ram(tmp_path: Path):
    """Spilling RAM blocks & checkpoints to cache_ssd/ (F_NOCACHE safetensors) and reloading
    into a brand-new PagedPrefixCache reproduces bit-identical tensors and continuation logits."""
    cfg = tiny_qwen4_config(indexer_budget=16, indexer_compress_ratio=4)
    flags = EngineFlags(
        prefix_cache=True,
        ssd_cache=True,
        ssd_cache_dir=str(tmp_path / "cache_ssd"),
        chunked_prefill=True,
        prefill_chunk=16,
        block_size=8,
        checkpoint_stride=16,
        fused_kernels=True,
    )
    model = build_tiny_test_model(cfg, seed=404, flags=flags)

    shared = list(range(15, 47))  # 32 tokens
    prompt = shared + list(range(80, 96))  # 48 tokens

    # 1. Populate RAM cache
    pc1 = PagedPrefixCache(
        block_size=8,
        ram_budget_bytes=64 * (1 << 20),
        ssd_enabled=True,
        ssd_dir=tmp_path / "cache_ssd",
        ssd_budget_bytes=128 * (1 << 20),
        model_fp="tiny_ssd",
    )
    sched1 = InferenceScheduler(model, flags=flags, prefix_cache=pc1, model_fp="tiny_ssd")
    req1 = GenerationRequest("r1", prompt, max_tokens=5, stop_token_ids=set())
    sched1.submit(req1)
    while req1.finish_reason is None:
        sched1.step()

    # Grab RAM blocks + checkpoint before flush for bit-exact tensor comparison
    ram_blocks, ram_cp = pc1.lookup(prompt)
    assert ram_cp is not None and len(ram_blocks) == 4

    flushed = pc1.flush_ram_to_ssd()
    assert flushed >= 5  # >= 4 blocks + >= 1 checkpoint
    assert pc1.stats()["ram_blocks"] == 0
    assert pc1.stats()["ssd_entries"] >= 5

    # 2. Brand-new PagedPrefixCache (simulating cold RAM / server restart) loads from SSD!
    pc2 = PagedPrefixCache(
        block_size=8,
        ram_budget_bytes=64 * (1 << 20),
        ssd_enabled=True,
        ssd_dir=tmp_path / "cache_ssd",
        ssd_budget_bytes=128 * (1 << 20),
        model_fp="tiny_ssd",
    )
    ssd_blocks, ssd_cp = pc2.lookup(prompt)
    assert ssd_cp is not None and len(ssd_blocks) == len(ram_blocks)
    assert pc2.ssd_block_hits == len(ram_blocks)
    assert pc2.ssd_cp_hits == 1

    # Verify BIT-IDENTICAL tensors after SSD round-trip
    for rb, sb in zip(ram_blocks, ssd_blocks):
        for rk, sk, rv, sv, rp, sp in zip(
            rb.keys, sb.keys, rb.values, sb.values, rb.idx_pooled, sb.idx_pooled
        ):
            assert float(mx.max(mx.abs(rk - sk)).item()) == 0.0
            assert float(mx.max(mx.abs(rv - sv)).item()) == 0.0
            assert float(mx.max(mx.abs(rp - sp)).item()) == 0.0
    assert ssd_cp.ple_prev == ram_cp.ple_prev
    assert float(mx.max(mx.abs(ssd_cp.ple_conv - ram_cp.ple_conv)).item()) == 0.0
    for li in ram_cp.gdn_ssm:
        assert float(mx.max(mx.abs(ssd_cp.gdn_ssm[li] - ram_cp.gdn_ssm[li])).item()) == 0.0
        assert float(mx.max(mx.abs(ssd_cp.gdn_conv[li] - ram_cp.gdn_conv[li])).item()) == 0.0

    # Verify continuation via scheduler produces identical tokens
    sched2 = InferenceScheduler(model, flags=flags, prefix_cache=pc2, model_fp="tiny_ssd")
    req2 = GenerationRequest("r2", prompt, max_tokens=5, stop_token_ids=set())
    sched2.submit(req2)
    while req2.finish_reason is None:
        sched2.step()
    assert req2.cached_tokens == 32
    assert req2.generated_tokens == req1.generated_tokens


def test_fused_kernels_match_unfused_and_packed_dk128():
    """FE_FUSED_KERNELS=1 matches FE_FUSED_KERNELS=0, and packed Dk=128 Metal GDN matches ops."""
    cfg = tiny_qwen4_config(indexer_budget=16, indexer_compress_ratio=4)
    model_f = build_tiny_test_model(cfg, seed=505, flags=EngineFlags(fused_kernels=True))
    model_u = build_tiny_test_model(cfg, seed=505, flags=EngineFlags(fused_kernels=False))

    prompt = list(range(12, 42))
    t_f, lg_f, _ = _greedy_run_solo(model_f, prompt, n_gen=4)
    t_u, lg_u, _ = _greedy_run_solo(model_u, prompt, n_gen=4)
    assert t_f == t_u
    for step_idx in range(4):
        diff = float(
            mx.max(mx.abs(lg_f[step_idx].astype(mx.float32) - lg_u[step_idx].astype(mx.float32))).item()
        )
        assert diff < 2e-2

    # Direct test of Dk=128 packed Metal kernel (exact Flash-V31-map GDN dims!)
    mx.random.seed(99)
    B, T, Hk, Hv, D = 2, 17, 4, 12, 128
    q = mx.random.normal((B, T, Hk, D)).astype(mx.bfloat16) * 0.1
    k = mx.random.normal((B, T, Hk, D)).astype(mx.bfloat16) * 0.1
    v = mx.random.normal((B, T, Hv, D)).astype(mx.bfloat16) * 0.1
    a = mx.random.normal((B, T, Hv)).astype(mx.bfloat16) * 0.2
    b = mx.random.normal((B, T, Hv)).astype(mx.bfloat16) * 0.2
    A_log = mx.random.normal((Hv,)).astype(mx.float32) * 0.1
    dt_bias = mx.ones((Hv,), dtype=mx.bfloat16) * 0.5
    s0 = mx.random.normal((B, Hv, D, D)).astype(mx.float32) * 0.05

    y_k, s_k = gated_delta_update(q, k, v, a, b, A_log, dt_bias, state=s0, use_kernel=True)
    y_o, s_o = gated_delta_update(q, k, v, a, b, A_log, dt_bias, state=s0, use_kernel=False)
    mx.eval(y_k, s_k, y_o, s_o)
    assert float(mx.max(mx.abs(y_k.astype(mx.float32) - y_o.astype(mx.float32))).item()) < 5e-3
    assert float(mx.max(mx.abs(s_k - s_o)).item()) < 1e-4

    # Direct test of blocked-T (T >= 64, TB=32 with ragged tail) prefill Metal kernel
    T_blk = 73
    qb = mx.random.normal((1, T_blk, Hk, D)).astype(mx.bfloat16) * 0.1
    kb = mx.random.normal((1, T_blk, Hk, D)).astype(mx.bfloat16) * 0.1
    vb = mx.random.normal((1, T_blk, Hv, D)).astype(mx.bfloat16) * 0.1
    ab = mx.random.normal((1, T_blk, Hv)).astype(mx.bfloat16) * 0.2
    bb = mx.random.normal((1, T_blk, Hv)).astype(mx.bfloat16) * 0.2
    sb0 = mx.random.normal((1, Hv, D, D)).astype(mx.float32) * 0.05
    yb_k, sb_k = gated_delta_update(qb, kb, vb, ab, bb, A_log, dt_bias, state=sb0, use_kernel=True)
    yb_o, sb_o = gated_delta_update(qb, kb, vb, ab, bb, A_log, dt_bias, state=sb0, use_kernel=False)
    mx.eval(yb_k, sb_k, yb_o, sb_o)
    assert float(mx.max(mx.abs(yb_k.astype(mx.float32) - yb_o.astype(mx.float32))).item()) < 5e-3
    assert float(mx.max(mx.abs(sb_k - sb_o)).item()) < 2e-4


@pytest.mark.parametrize("kv_bits", [8, 4])
def test_kv_quantization_ssd_roundtrip(tmp_path: Path, kv_bits: int):
    """Verify Q8 and Q4 affine KV blocks serialize/deserialize through SSD cleanly."""
    cfg = tiny_qwen4_config(indexer_budget=16, indexer_compress_ratio=4)
    flags = EngineFlags(
        prefix_cache=True,
        ssd_cache=True,
        ssd_cache_dir=str(tmp_path / f"ssd_q{kv_bits}"),
        kv_bits=kv_bits,
        kv_group_size=32,
        block_size=8,
        checkpoint_stride=8,
        prefill_chunk=16,
    )
    model = build_tiny_test_model(cfg, seed=606, flags=flags)
    pc = PagedPrefixCache(
        block_size=8,
        kv_bits=kv_bits,
        kv_group_size=32,
        ram_budget_bytes=32 * (1 << 20),
        ssd_enabled=True,
        ssd_dir=tmp_path / f"ssd_q{kv_bits}",
        model_fp=f"tiny_q{kv_bits}",
    )
    sched = InferenceScheduler(model, flags=flags, prefix_cache=pc, model_fp=f"tiny_q{kv_bits}")
    prompt = list(range(10, 34))
    r1 = GenerationRequest("q1", prompt, max_tokens=3, stop_token_ids=set())
    sched.submit(r1)
    while r1.finish_reason is None:
        sched.step()
    assert pc.flush_ram_to_ssd() > 0

    r2 = GenerationRequest("q2", prompt, max_tokens=3, stop_token_ids=set())
    sched.submit(r2)
    while r2.finish_reason is None:
        sched.step()
    assert r2.cached_tokens == 16
    assert pc.ssd_block_hits >= 2
    assert len(r2.generated_tokens) == 3


def test_mtp_speculative_matches_plain_greedy():
    """FE_MTP=1 with speculative draft + verify + rollback produces identical greedy tokens."""
    cfg = tiny_qwen4_config(indexer_budget=16, indexer_compress_ratio=4, include_mtp=True)
    flags_plain = EngineFlags(prefix_cache=False, mtp=False, fused_kernels=True)
    flags_mtp = EngineFlags(prefix_cache=False, mtp=True, mtp_depth=3, fused_kernels=True)

    # Use identical weights (build with mtp=True then toggle flag)
    model = build_tiny_test_model(cfg, seed=707, flags=flags_mtp)

    prompt = list(range(5, 25))
    model.flags = flags_plain
    sched_plain = InferenceScheduler(model, flags=flags_plain)
    r_plain = GenerationRequest("plain", prompt, max_tokens=8, stop_token_ids=set())
    sched_plain.submit(r_plain)
    while r_plain.finish_reason is None:
        sched_plain.step()

    model.flags = flags_mtp
    sched_mtp = InferenceScheduler(model, flags=flags_mtp)
    r_mtp = GenerationRequest("mtp", prompt, max_tokens=8, stop_token_ids=set())
    sched_mtp.submit(r_mtp)
    while r_mtp.finish_reason is None:
        sched_mtp.step()

    assert r_mtp.generated_tokens == r_plain.generated_tokens


def test_ple_eos_reset_semantics():
    """EOS token resets rolling n-gram context exactly like mlx-serve NgramHash.rowIds."""
    cfg = tiny_qwen4_config()
    h = NgramHash(cfg.text_config)
    eos = h.eos

    # Two sequences: fresh [10, 20, 30] vs [99, 88, eos, 10, 20, 30]
    rows_fresh, prev_fresh = h.row_ids_and_advance(h.initial_prev(), [10, 20, 30])
    rows_after_eos, prev_after = h.row_ids_and_advance(
        h.initial_prev(), [99, 88, eos, 10, 20, 30]
    )
    assert np.array_equal(rows_fresh, rows_after_eos[3:])
    assert prev_fresh == prev_after == (20, 30)

    # Chunked hashing equals one-shot hashing
    r1, p1 = h.row_ids_and_advance(h.initial_prev(), [99, 88, eos])
    r2, p2 = h.row_ids_and_advance(p1, [10, 20, 30])
    assert np.array_equal(np.concatenate([r1, r2], axis=0), rows_after_eos)
    assert p2 == prev_after
