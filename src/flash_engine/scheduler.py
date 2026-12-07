"""Continuous batching + chunked prefill + foreground priority scheduler.

Core loop invariants:
1. Single GPU owner thread (or synchronous `step()` for deterministic unit tests).
2. Prefix cache lookup happens immediately on admission:
   - Restores matched blocks + HybridCheckpoint (`pos < len(prompt_tokens)`).
   - Computes `remaining_prefill = len(prompt_tokens) - pos`.
3. Foreground priority (`FE_PRIORITY=1`):
   - Requests with `remaining_prefill <= FE_SHORT_PROMPT_THRESHOLD` get priority 0
     (foreground); cold long prefills get priority 1 (background).
   - At EVERY scheduler tick, foreground requests jump ahead of partially-prefilled
     background requests cleanly at chunk boundaries without losing background state!
4. Chunked prefill interleaved with decode (`FE_CHUNKED_PREFILL=1`):
   - Tick runs: (a) 1 continuous batched decode step for all active decode slots `[N, 1]`
     (up to `FE_MAX_BATCH_SIZE`, or 1 when `FE_BATCH=0`), AND (b) 1 prefill chunk of
     up to `FE_PREFILL_CHUNK` tokens (aligned to canonical block/checkpoint boundaries).
   - Newly completed prefill emits its first token immediately (lowest TTFT) and joins
     `active_decode` on the very next tick!
5. Optional MTP speculative decode (`FE_MTP=1`) on solo decode with exact rollback.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import mlx.core as mx

from flash_engine import EngineFlags
from flash_engine.kv_cache import RequestCache
from flash_engine.pld import AdaptiveMtpDepth, PldIndex, SpecGateState, find_pld_match
from flash_engine.prefix_cache import PagedPrefixCache, compute_block_hashes


def sample_next_token(
    logits: mx.array,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
) -> int:
    """Sample next token ID from `[V]` logits (greedy when temperature <= 0)."""
    if logits.ndim > 1:
        logits = logits.reshape(-1)
    if temperature <= 0.0:
        return int(mx.argmax(logits).item())
    scaled = logits.astype(mx.float32) / float(temperature)
    if top_k > 0 and top_k < scaled.shape[0]:
        vals = mx.topk(scaled, top_k)
        thresh = vals[-1]
        scaled = mx.where(scaled >= thresh, scaled, mx.array(-mx.inf, dtype=mx.float32))
    probs = mx.softmax(scaled, axis=-1)
    if 0.0 < top_p < 1.0:
        order = mx.argsort(-probs)
        sorted_p = probs[order]
        cum_p = mx.cumsum(sorted_p)
        keep = cum_p - sorted_p <= top_p
        filtered = mx.where(keep, sorted_p, mx.array(0.0, dtype=mx.float32))
        filtered = filtered / mx.maximum(filtered.sum(), mx.array(1e-9, dtype=mx.float32))
        pick = int(mx.random.categorical(mx.log(mx.maximum(filtered, 1e-12))).item())
        return int(order[pick].item())
    return int(mx.random.categorical(mx.log(mx.maximum(probs, 1e-12))).item())


@dataclass
class StreamEvent:
    token_id: int | None = None
    finish_reason: str | None = None
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    ttft_s: float = 0.0
    total_s: float = 0.0
    error: str | None = None


@dataclass
class GenerationRequest:
    request_id: str
    prompt_tokens: list[int]
    max_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    stop_token_ids: set[int] = field(default_factory=lambda: {248046, 248044})
    # Scheduling state
    created_at: float = field(default_factory=time.perf_counter)
    priority: int = 1  # 0 = foreground, 1 = background
    prefill_pos: int = 0
    cached_tokens: int = 0
    generated_tokens: list[int] = field(default_factory=list)
    cache: RequestCache | None = None
    last_hidden: mx.array | None = None  # [1, 1, hc*D] for MTP
    first_token_at: float | None = None
    finished_at: float | None = None
    finish_reason: str | None = None
    cancelled: bool = False
    # Streaming event queue
    events: queue.Queue[StreamEvent] = field(default_factory=queue.Queue)
    # Tracking block hashes for this prompt
    prompt_block_hashes: list[str] = field(default_factory=list)
    last_checkpoint_pos: int = 0
    # Extra checkpoint positions (e.g. system prompt boundary)
    extra_checkpoint_positions: set[int] = field(default_factory=set)
    # Speculative decoding gate state (PLD + MTP)
    spec_gate: SpecGateState | None = None
    pld_index: PldIndex | None = None
    mtp_depth_ctrl: AdaptiveMtpDepth | None = None
    # Deferred committed MTP history (mlx-serve MtpHistStash equivalent)
    mtp_hist_hiddens: mx.array | None = None
    mtp_hist_ids: list[int] = field(default_factory=list)
    mtp_hist_trim_to: int | None = None
    prev_chunk_last_hidden: mx.array | None = None
    pixel_values: list | None = None
    has_images: bool = False

    @property
    def remaining_prefill(self) -> int:
        return len(self.prompt_tokens) - self.prefill_pos


class InferenceScheduler:
    """Continuous batching engine scheduler with chunked prefill & foreground priority."""

    def __init__(
        self,
        model: Any,
        *,
        flags: EngineFlags | None = None,
        prefix_cache: PagedPrefixCache | None = None,
        model_fp: str = "Flash-V31-map",
    ):
        self.model = model
        self.flags = flags or EngineFlags.from_env()
        self.model_fp = model_fp
        self.prefix_cache = prefix_cache
        if self.prefix_cache is None and self.flags.prefix_cache:
            self.prefix_cache = PagedPrefixCache(
                block_size=self.flags.block_size,
                kv_bits=self.flags.kv_bits,
                kv_group_size=self.flags.kv_group_size,
                ram_budget_bytes=int(self.flags.ram_cache_gb * (1 << 30)),
                ssd_enabled=self.flags.ssd_cache,
                ssd_dir=self.flags.ssd_cache_dir,
                ssd_budget_bytes=int(self.flags.ssd_cache_gb * (1 << 30)),
                model_fp=model_fp,
            )

        self._incoming: queue.Queue[GenerationRequest] = queue.Queue()
        self._waiting_prefill: list[GenerationRequest] = []
        self._active_decode: list[GenerationRequest] = []
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None

        # Telemetry / testing hooks
        self.total_decode_steps = 0
        self.total_batched_decode_steps = 0
        self.total_prefill_chunks = 0
        self.mtp_total_drafts = 0
        self.mtp_total_accepted = 0
        self.pld_total_drafts = 0
        self.pld_total_accepted = 0
        self.pld_total_hits = 0
        self.mtp_depth_counts: dict[int, int] = {}
        self.step_trace: list[dict[str, Any]] = []
        self._emitted_since_cache_clear = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="flash-engine-scheduler", daemon=True
        )
        self._thread.start()

    def _release_request(self, req: GenerationRequest) -> None:
        req.cache = None
        req.last_hidden = None
        req.mtp_hist_hiddens = None
        req.prev_chunk_last_hidden = None

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            self._thread = None
        # Unblock any waiting HTTP request handlers cleanly on shutdown
        pending: list[GenerationRequest] = []
        while True:
            try:
                pending.append(self._incoming.get_nowait())
            except queue.Empty:
                break
        pending.extend(self._waiting_prefill)
        pending.extend(self._active_decode)
        self._waiting_prefill.clear()
        self._active_decode.clear()
        for req in pending:
            req.cancelled = True
            self._release_request(req)
            if req.finish_reason is None:
                req.events.put(StreamEvent(finish_reason="stop", error="Server shutting down"))

    def submit(self, req: GenerationRequest) -> None:
        self._incoming.put(req)
        self._wake_event.set()

    def _run_loop(self) -> None:
        # MLX streams are thread-local: create & bind a dedicated stream inside the
        # scheduler worker thread, and materialize any non-param model buffers safely.
        stream = mx.new_stream(mx.gpu) if mx.metal.is_available() else mx.new_stream(mx.cpu)
        mx.set_default_stream(stream)
        with mx.stream(stream):
            while not self._stop_event.is_set():
                try:
                    did_work = self.step()
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    did_work = False
                if not did_work:
                    self._wake_event.wait(timeout=0.005)
                    self._wake_event.clear()

    def _admit_incoming(self) -> None:
        while True:
            try:
                req = self._incoming.get_nowait()
            except queue.Empty:
                break
            if req.cancelled:
                continue
            self._prepare_request(req)
            self._waiting_prefill.append(req)

    def _prepare_request(self, req: GenerationRequest) -> None:
        tc = self.model.tc
        cache = RequestCache(
            tc,
            block_size=self.flags.block_size,
            kv_bits=self.flags.kv_bits,
            kv_group_size=self.flags.kv_group_size,
            expected_len=len(req.prompt_tokens) + min(req.max_tokens, 512),
        )
        req.cache = cache
        pc_kv_bits = (
            self.prefix_cache.kv_bits if self.prefix_cache is not None else self.flags.kv_bits
        )
        pc_kv_gs = (
            self.prefix_cache.kv_group_size
            if self.prefix_cache is not None
            else self.flags.kv_group_size
        )
        if req.has_images:
            # Image pads all share the same token id, so a token-hash prefix cache would mix images up.
            req.prompt_block_hashes = []
        else:
            req.prompt_block_hashes = compute_block_hashes(
                req.prompt_tokens,
                self.flags.block_size,
                model_fp=self.model_fp,
                kv_bits=pc_kv_bits,
                kv_group_size=pc_kv_gs,
            )

        if req.has_images:
            req.spec_gate = SpecGateState.for_request(
                req.prompt_tokens,
                enable_pld=False,
                enable_mtp=False,
                use_spec_gate=False,
                key_len=self.flags.pld_key_len,
            )
            req.pld_index = None
            req.mtp_depth_ctrl = None
            if self.flags.priority:
                req.priority = 0
            return

        if self.flags.prefix_cache and self.prefix_cache is not None:
            blocks, cp = self.prefix_cache.lookup(req.prompt_tokens)
            if blocks and cp is not None:
                cache.restore_from_prefix(blocks, cp)
                req.prefill_pos = cp.pos
                req.cached_tokens = cp.pos
                req.last_checkpoint_pos = cp.pos

        # Initialize per-request PLD + MTP spec-gate (prompt-time 3-gram density check)
        req.spec_gate = SpecGateState.for_request(
            req.prompt_tokens,
            enable_pld=self.flags.pld,
            enable_mtp=bool(self.flags.mtp and self.model.mtp is not None),
            use_spec_gate=self.flags.spec_gate,
            key_len=self.flags.pld_key_len,
        )
        req.pld_index = (
            PldIndex(req.prompt_tokens, key_len=self.flags.pld_key_len)
            if self.flags.pld
            else None
        )
        req.mtp_depth_ctrl = (
            AdaptiveMtpDepth(max_depth=self.flags.mtp_depth)
            if (self.flags.mtp and self.model.mtp is not None)
            else None
        )

        # Classify priority based on REMAINING uncached tokens!
        # Short prompts AND warm prefix-hit turns both get foreground priority 0.
        if self.flags.priority and req.remaining_prefill <= self.flags.short_prompt_threshold:
            req.priority = 0
        else:
            req.priority = 1

    def _refresh_prefix_hit(self, req: GenerationRequest) -> int:
        """Re-check prefix cache right before running a prefill chunk.

        Enables concurrent requests sharing a prefix (e.g. 2-bot/4-bot cold shared system prompt)
        to immediately reuse every 2048-token block + checkpoint committed by an earlier leader!
        Returns the number of additional tokens skipped.
        """
        if not self.flags.prefix_cache or self.prefix_cache is None or req.cache is None or req.has_images:
            return 0
        blocks, cp = self.prefix_cache.lookup(req.prompt_tokens)
        if blocks and cp is not None and cp.pos > req.prefill_pos:
            gained = cp.pos - req.prefill_pos
            req.cache.restore_from_prefix(blocks, cp)
            req.prefill_pos = cp.pos
            req.cached_tokens = max(req.cached_tokens, cp.pos)
            req.last_checkpoint_pos = cp.pos
            if self.flags.priority and req.remaining_prefill <= self.flags.short_prompt_threshold:
                req.priority = 0
            return gained
        return 0

    def _commit_completed_blocks_and_checkpoints(
        self, req: GenerationRequest, *, force_checkpoint: bool = False
    ) -> None:
        if not self.flags.prefix_cache or self.prefix_cache is None or req.cache is None or req.has_images:
            return
        cache = req.cache
        bs = self.flags.block_size
        # Recompute hashes if generation extended beyond prompt_block_hashes
        all_tokens = req.prompt_tokens + req.generated_tokens
        n_full_blocks = min(cache.offset // bs, len(all_tokens) // bs)
        if n_full_blocks > len(req.prompt_block_hashes):
            req.prompt_block_hashes = compute_block_hashes(
                all_tokens,
                bs,
                model_fp=self.model_fp,
                kv_bits=self.prefix_cache.kv_bits,
                kv_group_size=self.prefix_cache.kv_group_size,
            )

        for b_idx in range(cache.committed_block_count, n_full_blocks):
            h = req.prompt_block_hashes[b_idx]
            blk = cache.extract_block(b_idx, h)
            self.prefix_cache.put_block(blk)
            cache.committed_block_count = b_idx + 1

        # Save HybridCheckpoint if we are right at a block boundary that merits a checkpoint
        if cache.offset > 0 and cache.offset % bs == 0 and cache.offset <= n_full_blocks * bs:
            stride = max(bs, self.flags.checkpoint_stride)
            at_stride = (cache.offset % stride == 0)
            at_extra = (cache.offset in req.extra_checkpoint_positions)
            if (at_stride or at_extra or force_checkpoint) and cache.offset > req.last_checkpoint_pos:
                if hasattr(self.model, "flush_ssm_group"):
                    self.model.flush_ssm_group()
                b_idx = (cache.offset // bs) - 1
                h = req.prompt_block_hashes[b_idx]
                cp = cache.snapshot_checkpoint(h)
                self.prefix_cache.put_checkpoint(cp)
                req.last_checkpoint_pos = cache.offset

    def _next_prefill_chunk_len(self, req: GenerationRequest) -> int:
        rem = req.remaining_prefill
        if req.has_images:
            return rem
        if not self.flags.chunked_prefill:
            return rem
        chunk_budget = max(1, self.flags.prefill_chunk)
        if rem <= chunk_budget:
            # Align up to last full block boundary before final tail if we want a clean
            # checkpoint at the last block boundary of a long prompt (canonical cut!).
            bs = self.flags.block_size
            stride = max(bs, self.flags.checkpoint_stride)
            pos = req.prefill_pos
            next_cp = ((pos // stride) + 1) * stride
            # Also check any extra checkpoint boundary (e.g. sys_end)
            for ep in sorted(req.extra_checkpoint_positions):
                if pos < ep < len(req.prompt_tokens):
                    next_cp = min(next_cp, ep)
                    break
            if pos < next_cp < len(req.prompt_tokens) and (next_cp - pos) <= chunk_budget:
                return next_cp - pos
            return rem

        # Align chunk end to canonical stride / block boundary within budget
        bs = self.flags.block_size
        stride = max(bs, self.flags.checkpoint_stride)
        pos = req.prefill_pos
        target = pos + chunk_budget
        # Prefer landing cleanly on next checkpoint stride or extra checkpoint boundary
        next_cp = ((pos // stride) + 1) * stride
        for ep in sorted(req.extra_checkpoint_positions):
            if pos < ep <= target and ep < len(req.prompt_tokens):
                return ep - pos
        if pos < next_cp <= target and next_cp < len(req.prompt_tokens):
            return next_cp - pos
        # Otherwise align down to block boundary if possible
        aligned = (target // bs) * bs
        if aligned > pos:
            return aligned - pos
        return chunk_budget

    def _finish_request(self, req: GenerationRequest, reason: str) -> None:
        req.finish_reason = reason
        req.finished_at = time.perf_counter()
        self._commit_completed_blocks_and_checkpoints(req)
        ttft = (
            (req.first_token_at - req.created_at)
            if req.first_token_at is not None
            else (req.finished_at - req.created_at)
        )
        req.events.put(
            StreamEvent(
                token_id=None,
                finish_reason=reason,
                prompt_tokens=len(req.prompt_tokens),
                cached_tokens=req.cached_tokens,
                completion_tokens=len(req.generated_tokens),
                ttft_s=ttft,
                total_s=req.finished_at - req.created_at,
            )
        )
        # Release active slot GPU buffers immediately
        req.cache = None
        req.last_hidden = None
        req.mtp_hist_hiddens = None
        req.prev_chunk_last_hidden = None

    def _emit_token(self, req: GenerationRequest, tok: int) -> bool:
        """Record & stream one generated token. Returns True if request finished."""
        now = time.perf_counter()
        if req.first_token_at is None:
            req.first_token_at = now
        if tok in req.stop_token_ids:
            self._finish_request(req, "stop")
            return True
        req.generated_tokens.append(tok)
        if req.pld_index is not None:
            req.pld_index.extend((tok,))
        req.events.put(StreamEvent(token_id=tok))
        if len(req.generated_tokens) >= req.max_tokens:
            self._finish_request(req, "length")
            return True
        return False

    def _run_prefill_step(self, req: GenerationRequest) -> None:
        assert req.cache is not None
        # Re-check prefix cache in case a concurrent leader committed shared blocks/checkpoints!
        self._refresh_prefix_hit(req)
        chunk_len = self._next_prefill_chunk_len(req)
        chunk_tokens = req.prompt_tokens[req.prefill_pos : req.prefill_pos + chunk_len]
        is_final_chunk = (req.prefill_pos + chunk_len) >= len(req.prompt_tokens)
        want_hidden = bool(self.flags.mtp and self.model.mtp is not None)

        input_emb = None
        if req.pixel_values and self.model.has_vision:
            input_emb = self.model.embed_with_images(chunk_tokens, req.pixel_values)
            req.pixel_values = None  # only used once
        out = self.model.forward(
            [chunk_tokens],
            [req.cache],
            return_hidden=want_hidden,
            last_token_only=True,
            input_embeddings=input_emb,
        )
        if want_hidden:
            logits, hidden = out
            # Populate MTP KV cache with full true committed prompt history (h_prev, next_tok)
            # matching mlx-serve mtp_history_window_override=0 (+14 acceptance points!)
            mtp_qsa = req.cache.ensure_mtp_cache()
            if mtp_qsa.offset == 0 and req.prev_chunk_last_hidden is None:
                req.cache.mtp_pos_base = req.prefill_pos
            hist_h: mx.array | None = None
            hist_toks: list[int] = []
            if req.prev_chunk_last_hidden is not None:
                if len(chunk_tokens) > 1:
                    hist_h = mx.concatenate([req.prev_chunk_last_hidden, hidden[:, :-1, :]], axis=1)
                else:
                    hist_h = req.prev_chunk_last_hidden
                hist_toks = chunk_tokens
            elif len(chunk_tokens) > 1:
                hist_h = hidden[:, :-1, :]
                hist_toks = chunk_tokens[1:]
            if hist_h is not None and hist_toks:
                self.model.mtp.prefill_history(
                    hist_h,
                    hist_toks,
                    self.model.embed_tokens,
                    mtp_qsa,
                    pos_base=req.cache.mtp_pos_base,
                    fused=self.flags.fused_kernels,
                )
            last_h = mx.contiguous(hidden[:, -1:, :])
            eval_targets: list[mx.array] = [logits, last_h]
            if mtp_qsa.keys is not None and mtp_qsa.values is not None:
                eval_targets.extend([mtp_qsa.keys, mtp_qsa.values])
            mx.eval(*eval_targets)
            if is_final_chunk:
                req.last_hidden = last_h
                req.prev_chunk_last_hidden = None
            else:
                req.prev_chunk_last_hidden = last_h
        else:
            logits = out
            mx.eval(logits)

        req.prefill_pos += chunk_len
        self.total_prefill_chunks += 1
        self.step_trace.append(
            {
                "kind": "prefill",
                "req": req.request_id,
                "priority": req.priority,
                "chunk_len": chunk_len,
                "pos": req.prefill_pos,
            }
        )

        # Save blocks + checkpoint at canonical boundaries (and at end of prompt if block-aligned)
        self._commit_completed_blocks_and_checkpoints(req)

        if is_final_chunk:
            next_tok = sample_next_token(
                logits[0, -1],
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
            )
            finished = self._emit_token(req, next_tok)
            if req in self._waiting_prefill:
                self._waiting_prefill.remove(req)
            if not finished:
                self._active_decode.append(req)
        else:
            # Round-robin rotation: move req to back of waiting_prefill so unique cold
            # prefills interleave chunks fairly (shared-prefix followers stay deferred via leader check)
            if req in self._waiting_prefill:
                self._waiting_prefill.remove(req)
                self._waiting_prefill.append(req)
        # Keep MLX temporary workspace clean only after large prefill chunks when cache grows big
        if chunk_len >= 2048 or mx.get_cache_memory() > (768 << 20):
            mx.clear_cache()

    def _verify_draft_solo(
        self,
        req: GenerationRequest,
        draft_toks: list[int],
        *,
        source: str,
        mtp_qsa: Any = None,
        off_after_step0: int = 0,
        old_last_hidden: mx.array | None = None,
    ) -> int:
        """Verify `[last_committed_tok] + draft_toks` in ONE trunk forward with O(1) rollback.
        Maintains exact true-trunk committed history in `mtp_qsa` across both MTP and PLD rounds.
        Returns `n_accepted_drafts`."""
        assert req.cache is not None
        want_hidden = bool(self.flags.mtp and self.model.mtp is not None)
        old_t_cur = req.generated_tokens[-1]
        verify_seq = [old_t_cur] + draft_toks
        out = self.model.forward(
            [verify_seq],
            [req.cache],
            return_hidden=want_hidden,
            last_token_only=False,
            save_verify_state=True,
        )
        if want_hidden:
            v_logits, v_hidden = out
        else:
            v_logits, v_hidden = out, None

        # Compute greedy argmax on GPU in one vectorized op (no host logits copy!)
        if req.temperature <= 0.0:
            target_ids_mx = mx.argmax(v_logits[0], axis=-1)
            if v_hidden is not None:
                mx.eval(target_ids_mx, v_hidden)
            else:
                mx.eval(target_ids_mx)
            target_ids = [int(t) for t in target_ids_mx.tolist()]
        else:
            if v_hidden is not None:
                mx.eval(v_logits, v_hidden)
            else:
                mx.eval(v_logits)
            target_ids = [
                sample_next_token(
                    v_logits[0, idx],
                    temperature=req.temperature,
                    top_p=req.top_p,
                    top_k=req.top_k,
                )
                for idx in range(len(verify_seq))
            ]

        n_accepted_drafts = 0
        bonus_tok: int | None = None
        for idx in range(len(draft_toks)):
            target_tok = target_ids[idx]
            if req.temperature <= 0.0 and target_tok == draft_toks[idx]:
                n_accepted_drafts += 1
            else:
                bonus_tok = target_tok
                break
        if bonus_tok is None:
            bonus_tok = target_ids[len(draft_toks)]

        n_keep = 1 + n_accepted_drafts
        if n_keep < len(verify_seq):
            self.model.rollback_verify(req.cache, n_keep, verify_seq)
            # Kick off GDN replay asynchronously so it overlaps with CPU emit + next MTP draft graph!
            rb_arrs = [
                st.ssm_state
                for st in req.cache.gdn.values()
                if st.ssm_state is not None
            ]
            if rb_arrs:
                mx.async_eval(*rb_arrs)
        elif hasattr(self.model, "clear_verify_state"):
            # Release verify stashes on full accept so verify graphs/buffers are never pinned!
            self.model.clear_verify_state(req.cache)

        # Update exact MTP committed history (mlx-serve MtpHistStash semantics)
        if want_hidden and v_hidden is not None:
            new_last_h = mx.contiguous(v_hidden[:, n_keep - 1 : n_keep, :])
            eval_hist: list[mx.array] = [new_last_h]
            if source == "mtp" and mtp_qsa is not None:
                # Step 0 already wrote true (old_last_hidden, old_t_cur) at off_after_step0 - 1!
                if n_accepted_drafts == 0:
                    mtp_qsa.trim(off_after_step0)
                    req.mtp_hist_trim_to = None
                    req.mtp_hist_hiddens = None
                    req.mtp_hist_ids = []
                else:
                    req.mtp_hist_trim_to = off_after_step0
                    req.mtp_hist_hiddens = mx.contiguous(v_hidden[:, :n_accepted_drafts, :])
                    req.mtp_hist_ids = list(draft_toks[:n_accepted_drafts])
                    eval_hist.append(req.mtp_hist_hiddens)
            elif source == "pld":
                # Preserve MTP KV across PLD steps by appending true trunk hiddens to stash,
                # flushing into mtp_qsa periodically so consecutive PLD rounds never chain lazy graphs!
                new_hs: list[mx.array] = []
                new_ids: list[int] = []
                if req.mtp_hist_hiddens is not None and req.mtp_hist_ids:
                    new_hs.append(req.mtp_hist_hiddens)
                    new_ids.extend(req.mtp_hist_ids)
                if old_last_hidden is not None:
                    new_hs.append(old_last_hidden)
                    new_ids.append(old_t_cur)
                if n_accepted_drafts > 0:
                    new_hs.append(mx.contiguous(v_hidden[:, :n_accepted_drafts, :]))
                    new_ids.extend(draft_toks[:n_accepted_drafts])
                if new_hs:
                    cat_h = mx.concatenate(new_hs, axis=1) if len(new_hs) > 1 else new_hs[0]
                    if len(new_ids) >= 8 and self.model.mtp is not None:
                        mtp_q = req.cache.ensure_mtp_cache()
                        if req.mtp_hist_trim_to is not None:
                            mtp_q.trim(req.mtp_hist_trim_to)
                        elif mtp_q.offset == 0:
                            req.cache.mtp_pos_base = max(0, req.cache.offset - len(new_ids) - 1)
                        self.model.mtp.prefill_history(
                            cat_h,
                            new_ids,
                            self.model.embed_tokens,
                            mtp_q,
                            pos_base=req.cache.mtp_pos_base,
                            fused=self.flags.fused_kernels,
                        )
                        if mtp_q.keys is not None and mtp_q.values is not None:
                            eval_hist.extend([mtp_q.keys, mtp_q.values])
                        req.mtp_hist_hiddens = None
                        req.mtp_hist_ids = []
                        req.mtp_hist_trim_to = None
                    else:
                        req.mtp_hist_hiddens = cat_h
                        req.mtp_hist_ids = new_ids
                        eval_hist.append(cat_h)
                        if req.mtp_hist_trim_to is None and req.cache.mtp_qsa is not None:
                            req.mtp_hist_trim_to = req.cache.mtp_qsa.offset
            mx.async_eval(*eval_hist)
            req.last_hidden = new_last_h

        emitted = draft_toks[:n_accepted_drafts] + [bonus_tok]
        self._emitted_since_cache_clear += len(emitted)
        if self._emitted_since_cache_clear >= 256:
            self._emitted_since_cache_clear = 0
            mx.clear_cache()
        self.total_decode_steps += 1
        if source == "pld":
            self.pld_total_hits += 1
            self.pld_total_drafts += len(draft_toks)
            self.pld_total_accepted += n_accepted_drafts
        else:
            self.mtp_total_drafts += len(draft_toks)
            self.mtp_total_accepted += n_accepted_drafts
        self.step_trace.append(
            {
                "kind": f"{source}_decode",
                "req": req.request_id,
                "drafted": len(draft_toks),
                "accepted": n_accepted_drafts,
                "emitted": len(emitted),
            }
        )
        for tok in emitted:
            if self._emit_token(req, tok):
                self._active_decode.remove(req)
                break
        return n_accepted_drafts

    def _run_speculative_decode_solo(self, req: GenerationRequest) -> None:
        """Hybrid PLD + MTP solo speculative decode matching mlx-serve."""
        assert req.cache is not None
        rem_budget = req.max_tokens - len(req.generated_tokens)
        if rem_budget <= 1:
            self._run_plain_decode_batch([req])
            return

        gate = req.spec_gate
        mtp_avail = bool(
            self.flags.mtp and self.model.mtp is not None and req.last_hidden is not None
        )

        # 1. Try O(1) CPU PLD n-gram lookup first when enabled & gate permits
        pld_tried = False
        if (
            self.flags.pld
            and gate is not None
            and gate.should_try_pld(
                req.pld_index.tokens if req.pld_index is not None else (req.prompt_tokens + req.generated_tokens),
                len(req.generated_tokens),
                key_len=self.flags.pld_key_len,
            )
        ):
            pld_tried = True
            max_d = min(self.flags.pld_draft_len, rem_budget - 1)
            if max_d >= 1:
                if req.pld_index is not None:
                    pld_draft = req.pld_index.find_match(max_draft=max_d)
                else:
                    pld_draft = find_pld_match(
                        req.prompt_tokens + req.generated_tokens,
                        key_len=self.flags.pld_key_len,
                        max_draft=max_d,
                    )
            else:
                pld_draft = None
            # When MTP is also available, only take PLD on >= 2-token matches (1-token match loses to MTP depth=4)
            min_pld = 2 if mtp_avail else 1
            if pld_draft and len(pld_draft) >= min_pld:
                clipped: list[int] = []
                for t in pld_draft:
                    clipped.append(t)
                    if t in req.stop_token_ids:
                        break
                old_h = req.last_hidden
                accepted = self._verify_draft_solo(
                    req, clipped, source="pld", old_last_hidden=old_h
                )
                gate.record_pld_step(used_lookup=True, accepted=accepted)
                return

        # 2. Otherwise run MTP neural drafting (single lazy graph + coarse 3-bit shortlist + MtpHistStash!)
        if mtp_avail:
            assert req.last_hidden is not None
            if pld_tried and gate is not None:
                gate.record_pld_step(used_lookup=False, accepted=0)
            if req.mtp_depth_ctrl is not None:
                depth = req.mtp_depth_ctrl.choose_depth(
                    rem_budget, adaptive=self.flags.mtp_adaptive_depth
                )
            else:
                depth = min(self.flags.mtp_depth, rem_budget - 1)
            if depth <= 0:
                self._run_plain_decode_batch([req])
                return
            self.mtp_depth_counts[depth] = self.mtp_depth_counts.get(depth, 0) + 1
            t_rd0 = time.perf_counter()
            mtp_qsa = req.cache.ensure_mtp_cache()
            if mtp_qsa.offset == 0 and req.mtp_hist_trim_to is None:
                req.cache.mtp_pos_base = max(0, req.cache.offset - 1)
            hist_h = req.mtp_hist_hiddens
            hist_ids = req.mtp_hist_ids
            hist_trim = req.mtp_hist_trim_to
            req.mtp_hist_hiddens = None
            req.mtp_hist_ids = []
            req.mtp_hist_trim_to = None

            draft_mx, off_after_step0 = self.model.mtp.draft_chain(
                req.last_hidden,
                req.generated_tokens[-1],
                depth,
                self.model.embed_tokens,
                self.model.lm_head,
                mtp_qsa,
                req.cache.mtp_pos_base,
                fused=self.flags.fused_kernels,
                fastpath=self.flags.fastpath_b1,
                coarse_lm_head=self.model.get_coarse_lm_head(),
                hist_hiddens=hist_h,
                hist_ids=hist_ids,
                hist_trim_to=hist_trim,
            )
            mx.eval(draft_mx)
            raw_drafts = [int(t) for t in draft_mx.tolist()]
            draft_toks: list[int] = []
            for t in raw_drafts:
                draft_toks.append(t)
                if t in req.stop_token_ids:
                    break
            accepted = self._verify_draft_solo(
                req,
                draft_toks,
                source="mtp",
                mtp_qsa=mtp_qsa,
                off_after_step0=off_after_step0,
            )
            if req.mtp_depth_ctrl is not None:
                req.mtp_depth_ctrl.record_round(
                    len(draft_toks), accepted, (time.perf_counter() - t_rd0) * 1000.0
                )
            return

        # 3. No PLD hit & no MTP -> plain decode step (and update PLD yield gate)
        if pld_tried and gate is not None:
            gate.record_pld_step(used_lookup=False, accepted=0)
        self._run_plain_decode_batch([req])

    def _run_plain_decode_batch(self, batch: list[GenerationRequest]) -> None:
        if not batch:
            return
        caches = [r.cache for r in batch]
        assert all(c is not None for c in caches)
        token_rows = [[r.generated_tokens[-1]] for r in batch]
        want_hidden = bool(
            self.flags.mtp and self.model.mtp is not None and len(batch) == 1
        )
        out = self.model.forward(
            token_rows,
            caches,  # type: ignore[arg-type]
            return_hidden=want_hidden,
            last_token_only=True,
        )
        # Fast-path B=1 greedy: fold argmax into the single mx.eval (zero 2nd GPU sync!)
        fast_greedy_tok: int | None = None
        if len(batch) == 1 and batch[0].temperature <= 0.0:
            if want_hidden:
                logits, hidden = out
                tok_mx = mx.argmax(logits[0, -1])
                last_h = mx.contiguous(hidden[:, -1:, :])
                mx.eval(tok_mx, last_h)
                batch[0].last_hidden = last_h
                fast_greedy_tok = int(tok_mx.item())
            else:
                logits = out
                tok_mx = mx.argmax(logits[0, -1])
                mx.eval(tok_mx)
                fast_greedy_tok = int(tok_mx.item())
        elif want_hidden:
            logits, hidden = out
            mx.eval(logits, hidden)
            batch[0].last_hidden = hidden[:, -1:, :]
        else:
            logits = out
            mx.eval(logits)

        self.total_decode_steps += 1
        if len(batch) > 1:
            self.total_batched_decode_steps += 1
        self.step_trace.append(
            {"kind": "decode", "reqs": [r.request_id for r in batch], "batch_size": len(batch)}
        )

        finished_reqs: list[GenerationRequest] = []
        bs = self.flags.block_size
        for i, req in enumerate(batch):
            if req.cancelled:
                self._release_request(req)
                finished_reqs.append(req)
                continue
            if fast_greedy_tok is not None:
                tok = fast_greedy_tok
            else:
                tok = sample_next_token(
                    logits[i, -1],
                    temperature=req.temperature,
                    top_p=req.top_p,
                    top_k=req.top_k,
                )
            if self._emit_token(req, tok):
                finished_reqs.append(req)
            elif req.cache is not None and req.cache.offset % bs == 0:
                # Commit any newly completed block during long decode
                self._commit_completed_blocks_and_checkpoints(req)

        for r in finished_reqs:
            if r in self._active_decode:
                self._active_decode.remove(r)
        if finished_reqs and hasattr(self.model, "flush_ssm_group"):
            self.model.flush_ssm_group()

    def _is_shared_prefix_follower(
        self, req: GenerationRequest, *, eff_pos_map: dict[int, int] | None = None
    ) -> bool:
        """True if another waiting request is leading prefill toward the exact same next
        checkpoint boundary `next_cp` (guaranteed by hash-chain equality at `next_cp`),
        so `req` will immediately reuse the checkpoint instead of redundantly prefilling."""
        if not self.flags.prefix_cache or not req.prompt_block_hashes:
            return False
        bs = self.flags.block_size
        stride = max(bs, self.flags.checkpoint_stride)
        my_pos = eff_pos_map.get(id(req), req.prefill_pos) if eff_pos_map else req.prefill_pos
        next_cp = ((my_pos // stride) + 1) * stride
        if next_cp >= len(req.prompt_tokens):
            return False
        cp_blk_idx = (next_cp // bs) - 1
        if cp_blk_idx < 0 or cp_blk_idx >= len(req.prompt_block_hashes):
            return False
        target_h = req.prompt_block_hashes[cp_blk_idx]
        for other in self._waiting_prefill:
            if other is req or other.cancelled:
                continue
            other_pos = (
                eff_pos_map.get(id(other), other.prefill_pos) if eff_pos_map else other.prefill_pos
            )
            if other_pos >= next_cp:
                continue
            if cp_blk_idx < len(other.prompt_block_hashes) and other.prompt_block_hashes[cp_blk_idx] == target_h:
                if (other_pos > my_pos) or (
                    other_pos == my_pos and other.created_at < req.created_at
                ):
                    return True
        return False

    def _pick_next_prefill(self) -> GenerationRequest | None:
        # Prune cancelled requests and release their allocated caches immediately
        kept: list[GenerationRequest] = []
        for r in self._waiting_prefill:
            if r.cancelled:
                self._release_request(r)
            else:
                kept.append(r)
        self._waiting_prefill = kept
        if not self._waiting_prefill:
            return None
        # O(1) hash-only prefix check (ZERO tensor restore while waiting!).
        # Actual restore_from_prefix happens ONCE inside _run_prefill_step when selected.
        eff_pos_map: dict[int, int] = {}
        if self.flags.prefix_cache and self.prefix_cache is not None:
            for r in self._waiting_prefill:
                avail = self.prefix_cache.lookup_pos(
                    r.prompt_tokens, hashes=r.prompt_block_hashes
                )
                eff_pos = max(r.prefill_pos, avail)
                eff_pos_map[id(r)] = eff_pos
                if self.flags.priority and (len(r.prompt_tokens) - eff_pos) <= self.flags.short_prompt_threshold:
                    r.priority = 0

        # Pick eligible non-follower requests first (prevents redundant shared-prefix prefill!)
        eligible = [
            r
            for r in self._waiting_prefill
            if not self._is_shared_prefix_follower(r, eff_pos_map=eff_pos_map)
        ]
        pool = eligible if eligible else self._waiting_prefill

        if self.flags.priority:
            # Foreground (priority 0) ALWAYS preempts background (priority 1);
            # within the same priority tier, preserve round-robin queue order!
            fg = [r for r in pool if r.priority == 0]
            if fg:
                return fg[0]
            return pool[0]
        # Strict FIFO/RR when FE_PRIORITY=0
        return pool[0]

    def step(self) -> bool:
        """Execute one scheduler tick: admit -> decode batch -> up to 1 prefill chunk."""
        self._admit_incoming()
        did_work = False

        # Drop cancelled active requests and free their slots immediately
        for r in list(self._active_decode):
            if r.cancelled:
                self._active_decode.remove(r)
                self._release_request(r)

        # 1. Continuous batched decode for active decode slots
        if self._active_decode:
            max_b = self.flags.max_batch_size if self.flags.batch else 1
            batch = self._active_decode[:max_b]
            try:
                can_spec = (
                    len(batch) == 1
                    and batch[0].temperature <= 0.0
                    and not batch[0].has_images
                    and (
                        self.flags.pld
                        or (
                            self.flags.mtp
                            and self.model.mtp is not None
                            and batch[0].last_hidden is not None
                        )
                    )
                )
                if can_spec:
                    self._run_speculative_decode_solo(batch[0])
                else:
                    self._run_plain_decode_batch(batch)
                did_work = True
            except Exception as e:
                for r in list(batch):
                    r.events.put(StreamEvent(error=str(e), finish_reason="error"))
                    if r in self._active_decode:
                        self._active_decode.remove(r)
                    r.cache = None
                raise

        # Re-check incoming so a foreground turn arriving during decode gets scheduled NOW
        self._admit_incoming()

        # 2. Prefill quantum (interleaved with decode; foreground preempts background!)
        max_slots = self.flags.max_batch_size if self.flags.batch else 1
        # Allow prefilling when there's room in the batch (or always allow a foreground request
        # to prefill so interactive short turns never wait behind long decode!)
        prefill_req = self._pick_next_prefill()
        if prefill_req is not None:
            # Foreground decode drain: if a priority-0 foreground turn is actively decoding,
            # don't stall its next tokens behind a multi-second background (priority-1) prefill chunk!
            fg_decoding = self.flags.priority and any(r.priority == 0 for r in self._active_decode)
            if fg_decoding and prefill_req.priority > 0:
                return did_work
            can_admit = len(self._active_decode) < max_slots
            # When FE_BATCH=0, finish current active decode before starting next request
            if not self.flags.batch and self._active_decode:
                can_admit = False
            if can_admit:
                try:
                    self._run_prefill_step(prefill_req)
                    did_work = True
                except Exception as e:
                    prefill_req.events.put(StreamEvent(error=str(e), finish_reason="error"))
                    if prefill_req in self._waiting_prefill:
                        self._waiting_prefill.remove(prefill_req)
                    prefill_req.cache = None
                    raise

        return did_work
