"""Paged KV block representation, hybrid state checkpoints, and per-request caches.

Key design invariants:
- Fixed-size KV blocks (`block_size`, default 256) store K, V AND QSA indexer pooled keys
  (`block_size // compress_ratio` rows) across all full-attention layers.
- Active request slots keep a contiguous preallocated KV + indexer buffer for O(1) slice
  append during decode (zero per-step block concatenation), while freezing immutable
  `BlockData` chunks at block boundaries into the shared prefix cache.
- Supports BF16 (`kv_bits=16`), Q8 (`kv_bits=8`), and Q4 (`kv_bits=4`) affine KV storage.
- HybridCheckpoint captures all non-trimmable state at a block boundary `pos`:
    36 GDN `ssm_state` (fp32) + `conv_state` (bf16), Layer 1 PLE `conv_state` + `ple_prev`,
    and any unpooled QSA indexer tail keys (empty whenever `pos % compress_ratio == 0`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx

from flash_engine.config import Qwen4ExpTextConfig


def _array_nbytes(arr: Any) -> int:
    if arr is None:
        return 0
    if isinstance(arr, (tuple, list)):
        return sum(_array_nbytes(x) for x in arr)
    return int(arr.nbytes)


def quantize_kv_tensor(x: mx.array, bits: int, group_size: int) -> Any:
    if bits == 16 or x.shape[-1] % group_size != 0:
        return x
    return tuple(mx.quantize(x, group_size=group_size, bits=bits, mode="affine"))


def dequantize_kv_tensor(q: Any, bits: int, group_size: int) -> mx.array:
    if bits == 16 or not isinstance(q, (tuple, list)):
        return q
    w, s, b = q
    return mx.dequantize(w, scales=s, biases=b, group_size=group_size, bits=bits, mode="affine")


@dataclass
class BlockData:
    """One immutable fixed-size block (`block_size` tokens) across all full-attention layers."""

    block_hash: str
    block_size: int
    kv_bits: int
    kv_group_size: int
    # Per full-attention layer index (0..num_full-1):
    # If kv_bits == 16: mx.array [1, Hkv, B, head_dim] bf16
    # If kv_bits in (4, 8): tuple (w, s, b) from mx.quantize
    keys: list[Any]
    values: list[Any]
    # Per full-attention layer: [1, B // compress_ratio, idx_head_dim] bf16
    idx_pooled: list[mx.array]
    nbytes: int = 0

    def __post_init__(self) -> None:
        if self.nbytes == 0:
            self.nbytes = self.compute_nbytes()

    def compute_nbytes(self) -> int:
        total = 0
        for k, v, p in zip(self.keys, self.values, self.idx_pooled):
            total += _array_nbytes(k) + _array_nbytes(v) + _array_nbytes(p)
        return total


@dataclass
class HybridCheckpoint:
    """Non-trimmable recurrent + conv + PLE state snapshot at a block boundary `pos`."""

    block_hash: str
    pos: int
    # Keyed by 0-based model layer index (all linear_attention layers)
    gdn_ssm: dict[int, mx.array]   # [1, Hv, Dv, Dk] float32
    gdn_conv: dict[int, mx.array]  # [1, K-1, conv_dim] bf16
    ple_conv: mx.array | None      # [1, (ple_k-1)*ngram_size, hc*D] bf16
    ple_prev: tuple[int, ...]      # length ngram_size - 1
    # Unpooled raw QSA indexer keys per full-attention layer (empty if pos % ratio == 0)
    qsa_idx_raw_tail: dict[int, mx.array] = field(default_factory=dict)
    nbytes: int = 0

    def __post_init__(self) -> None:
        if self.nbytes == 0:
            self.nbytes = self.compute_nbytes()

    def compute_nbytes(self) -> int:
        total = 0
        for a in self.gdn_ssm.values():
            total += _array_nbytes(a)
        for a in self.gdn_conv.values():
            total += _array_nbytes(a)
        if self.ple_conv is not None:
            total += _array_nbytes(self.ple_conv)
        for a in self.qsa_idx_raw_tail.values():
            total += _array_nbytes(a)
        return total


class QSALayerState:
    """Contiguous preallocated KV + QSA indexer state for one full-attention layer."""

    STEP = 256

    def __init__(
        self,
        n_kv_heads: int,
        head_dim: int,
        idx_head_dim: int,
        compress_ratio: int,
        *,
        kv_bits: int = 16,
        kv_group_size: int = 64,
        dtype: mx.Dtype = mx.bfloat16,
        expected_len: int = 0,
    ):
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.idx_head_dim = idx_head_dim
        self.compress_ratio = compress_ratio
        self.kv_bits = kv_bits
        self.kv_group_size = kv_group_size
        self.dtype = dtype
        self.expected_len = max(0, int(expected_len))

        self.keys: mx.array | None = None        # [1, Hkv, cap, head_dim] bf16
        self.values: mx.array | None = None      # [1, Hkv, cap, head_dim] bf16
        # Exact quantized active KV storage when kv_bits in (4, 8): zero re-quantization on prefill extract_block!
        self.keys_q: tuple[mx.array, mx.array, mx.array] | None = None
        self.values_q: tuple[mx.array, mx.array, mx.array] | None = None
        self._q_valid_end: int = 0
        self.offset: int = 0

        # QSA indexer state:
        # - pooled_keys: [1, cap_blk, idx_head_dim] bf16 (already normed + roped)
        # - n_pooled: number of complete 4-token blocks pooled so far (== offset // ratio)
        # - raw_tail: [1, tail_len, idx_head_dim] bf16 (0 <= tail_len < ratio)
        self.pooled_keys: mx.array | None = None
        self.n_pooled: int = 0
        self.raw_tail: mx.array | None = None
        # Stash for exact indexer tail rollback on speculative verify
        self.verify_cat_k: mx.array | None = None
        self.verify_prev_offset: int = 0

    def _ensure_kv_cap(self, needed: int, dtype: mx.Dtype) -> None:
        if self.keys is None or needed > self.keys.shape[2]:
            cur_cap = 0 if self.keys is None else self.keys.shape[2]
            if cur_cap == 0 and self.expected_len > needed:
                target = self.expected_len
            elif cur_cap > 0:
                grow = min(max(cur_cap // 2, self.STEP), 8192)
                target = max(needed, cur_cap + grow)
            else:
                target = needed
            new_cap = ((target + self.STEP - 1) // self.STEP) * self.STEP
            new_k = mx.zeros((1, self.n_kv_heads, new_cap, self.head_dim), dtype=dtype)
            new_v = mx.zeros((1, self.n_kv_heads, new_cap, self.head_dim), dtype=dtype)
            if self.keys is not None and self.offset > 0:
                new_k[..., : self.offset, :] = self.keys[..., : self.offset, :]
                new_v[..., : self.offset, :] = self.values[..., : self.offset, :]
            self.keys = new_k
            self.values = new_v
            if self.kv_bits in (4, 8) and self.head_dim % self.kv_group_size == 0:
                w_cols = (self.head_dim * self.kv_bits) // 32
                s_cols = self.head_dim // self.kv_group_size
                nk_w = mx.zeros((1, self.n_kv_heads, new_cap, w_cols), dtype=mx.uint32)
                nk_s = mx.zeros((1, self.n_kv_heads, new_cap, s_cols), dtype=dtype)
                nk_b = mx.zeros((1, self.n_kv_heads, new_cap, s_cols), dtype=dtype)
                nv_w = mx.zeros((1, self.n_kv_heads, new_cap, w_cols), dtype=mx.uint32)
                nv_s = mx.zeros((1, self.n_kv_heads, new_cap, s_cols), dtype=dtype)
                nv_b = mx.zeros((1, self.n_kv_heads, new_cap, s_cols), dtype=dtype)
                if self.keys_q is not None and self.values_q is not None and self.offset > 0:
                    o = self.offset
                    nk_w[..., :o, :] = self.keys_q[0][..., :o, :]
                    nk_s[..., :o, :] = self.keys_q[1][..., :o, :]
                    nk_b[..., :o, :] = self.keys_q[2][..., :o, :]
                    nv_w[..., :o, :] = self.values_q[0][..., :o, :]
                    nv_s[..., :o, :] = self.values_q[1][..., :o, :]
                    nv_b[..., :o, :] = self.values_q[2][..., :o, :]
                self.keys_q = (nk_w, nk_s, nk_b)
                self.values_q = (nv_w, nv_s, nv_b)

    def _ensure_pooled_cap(self, needed_blocks: int, dtype: mx.Dtype) -> None:
        step_blk = max(64, self.STEP // self.compress_ratio)
        if self.pooled_keys is None or needed_blocks > self.pooled_keys.shape[1]:
            cur_cap = 0 if self.pooled_keys is None else self.pooled_keys.shape[1]
            exp_blk = self.expected_len // self.compress_ratio
            if cur_cap == 0 and exp_blk > needed_blocks:
                target = exp_blk
            elif cur_cap > 0:
                target = max(needed_blocks, cur_cap + max(cur_cap // 2, step_blk))
            else:
                target = needed_blocks
            new_cap = ((target + step_blk - 1) // step_blk) * step_blk
            new_p = mx.zeros((1, new_cap, self.idx_head_dim), dtype=dtype)
            if self.pooled_keys is not None and self.n_pooled > 0:
                new_p[:, : self.n_pooled, :] = self.pooled_keys[:, : self.n_pooled, :]
            self.pooled_keys = new_p

    def update_and_fetch_kv(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        """Append k, v [1, Hkv, S, head_dim] and return views [1, Hkv, offset+S, head_dim].

        When `kv_bits < 16` (e.g. `FE_KV_BITS=4` matching `mlx-serve --kv-quant 4`), applies
        exact affine quantization to incoming tokens starting from token 0 and retains the exact
        quantized `(w, s, b)` tuples for bit-exact zero-requantization prefix block extraction.
        """
        use_q = self.kv_bits in (4, 8) and k.shape[-1] % self.kv_group_size == 0
        kq: tuple[mx.array, mx.array, mx.array] | None = None
        vq: tuple[mx.array, mx.array, mx.array] | None = None
        if use_q:
            kw, ks, kb = mx.quantize(
                k, group_size=self.kv_group_size, bits=self.kv_bits, mode="affine"
            )
            kq = (kw, ks, kb)
            k = mx.dequantize(
                kw, scales=ks, biases=kb, group_size=self.kv_group_size, bits=self.kv_bits, mode="affine"
            )
            vw, vs, vb = mx.quantize(
                v, group_size=self.kv_group_size, bits=self.kv_bits, mode="affine"
            )
            vq = (vw, vs, vb)
            v = mx.dequantize(
                vw, scales=vs, biases=vb, group_size=self.kv_group_size, bits=self.kv_bits, mode="affine"
            )
        S = k.shape[2]
        prev = self.offset
        end = prev + S
        self._ensure_kv_cap(end, k.dtype)
        assert self.keys is not None and self.values is not None
        self.keys[..., prev:end, :] = k
        self.values[..., prev:end, :] = v
        if (
            use_q
            and S >= 16
            and kq is not None
            and vq is not None
            and self.keys_q is not None
            and self.values_q is not None
        ):
            self.keys_q[0][..., prev:end, :] = kq[0]
            self.keys_q[1][..., prev:end, :] = kq[1]
            self.keys_q[2][..., prev:end, :] = kq[2]
            self.values_q[0][..., prev:end, :] = vq[0]
            self.values_q[1][..., prev:end, :] = vq[1]
            self.values_q[2][..., prev:end, :] = vq[2]
            if prev <= self._q_valid_end:
                self._q_valid_end = end
        self.offset = end
        return self.keys[..., :end, :], self.values[..., :end, :]

    def append_pooled(self, new_pooled: mx.array) -> None:
        nb = new_pooled.shape[1]
        if nb == 0:
            return
        end = self.n_pooled + nb
        self._ensure_pooled_cap(end, new_pooled.dtype)
        assert self.pooled_keys is not None
        self.pooled_keys[:, self.n_pooled : end, :] = new_pooled
        self.n_pooled = end

    def get_pooled(self) -> mx.array | None:
        if self.pooled_keys is None or self.n_pooled == 0:
            return None
        return self.pooled_keys[:, : self.n_pooled, :]

    def trim(self, new_offset: int) -> None:
        """Truncate KV + pooled indexer state back to `new_offset` (used by MTP rollback)."""
        if new_offset >= self.offset:
            self.verify_cat_k = None
            return
        self.offset = new_offset
        self._q_valid_end = min(self._q_valid_end, new_offset)
        r = self.compress_ratio
        new_nb = new_offset // r
        self.n_pooled = min(self.n_pooled, new_nb)
        rem = new_offset % r
        if rem == 0:
            self.raw_tail = None
        elif self.verify_cat_k is not None:
            # Exact restoration of partial indexer tail from stashed cat_k!
            cat_base = (self.verify_prev_offset // r) * r
            start_in_cat = new_nb * r - cat_base
            end_in_cat = start_in_cat + rem
            if 0 <= start_in_cat and end_in_cat <= self.verify_cat_k.shape[1]:
                self.raw_tail = mx.contiguous(self.verify_cat_k[:, start_in_cat:end_in_cat, :])
        self.verify_cat_k = None

    def extract_block(self, start_tok: int, block_size: int) -> tuple[Any, Any, mx.array]:
        """Slice an immutable block `[start_tok : start_tok + block_size]`."""
        assert self.keys is not None and self.values is not None
        end_tok = start_tok + block_size
        if (
            self.kv_bits in (4, 8)
            and self.keys_q is not None
            and self.values_q is not None
            and end_tok <= self._q_valid_end
        ):
            k_store = tuple(mx.contiguous(t[..., start_tok:end_tok, :]) for t in self.keys_q)
            v_store = tuple(mx.contiguous(t[..., start_tok:end_tok, :]) for t in self.values_q)
        else:
            k_blk = mx.contiguous(self.keys[..., start_tok:end_tok, :])
            v_blk = mx.contiguous(self.values[..., start_tok:end_tok, :])
            k_store = quantize_kv_tensor(k_blk, self.kv_bits, self.kv_group_size)
            v_store = quantize_kv_tensor(v_blk, self.kv_bits, self.kv_group_size)
        b0 = start_tok // self.compress_ratio
        b1 = end_tok // self.compress_ratio
        assert self.pooled_keys is not None
        p_blk = mx.contiguous(self.pooled_keys[:, b0:b1, :])
        return k_store, v_store, p_blk

    def load_blocks(
        self,
        k_blocks: list[Any],
        v_blocks: list[Any],
        p_blocks: list[mx.array],
        kv_bits: int,
        kv_group_size: int,
        raw_tail: mx.array | None = None,
    ) -> None:
        if not k_blocks:
            self.keys = None
            self.values = None
            self.offset = 0
            self.pooled_keys = None
            self.n_pooled = 0
            self.raw_tail = raw_tail
            return
        ks = [dequantize_kv_tensor(kb, kv_bits, kv_group_size) for kb in k_blocks]
        vs = [dequantize_kv_tensor(vb, kv_bits, kv_group_size) for vb in v_blocks]
        cat_k = mx.concatenate(ks, axis=2) if len(ks) > 1 else ks[0]
        cat_v = mx.concatenate(vs, axis=2) if len(vs) > 1 else vs[0]
        total_tok = cat_k.shape[2]
        self.keys = None
        self.values = None
        self.keys_q = None
        self.values_q = None
        self.offset = 0
        self._ensure_kv_cap(total_tok, cat_k.dtype)
        assert self.keys is not None and self.values is not None
        self.keys[..., :total_tok, :] = cat_k
        self.values[..., :total_tok, :] = cat_v
        if (
            self.kv_bits in (4, 8)
            and self.keys_q is not None
            and self.values_q is not None
            and isinstance(k_blocks[0], (tuple, list))
            and kv_bits == self.kv_bits
            and kv_group_size == self.kv_group_size
        ):
            for idx_p in range(3):
                ck = mx.concatenate([kb[idx_p] for kb in k_blocks], axis=2) if len(k_blocks) > 1 else k_blocks[0][idx_p]
                cv = mx.concatenate([vb[idx_p] for vb in v_blocks], axis=2) if len(v_blocks) > 1 else v_blocks[0][idx_p]
                self.keys_q[idx_p][..., :total_tok, :] = ck
                self.values_q[idx_p][..., :total_tok, :] = cv
            self._q_valid_end = total_tok
        else:
            self._q_valid_end = 0
        self.offset = total_tok

        cat_p = mx.concatenate(p_blocks, axis=1) if len(p_blocks) > 1 else p_blocks[0]
        n_blk = cat_p.shape[1]
        self.pooled_keys = None
        self.n_pooled = 0
        self._ensure_pooled_cap(n_blk, cat_p.dtype)
        assert self.pooled_keys is not None
        self.pooled_keys[:, :n_blk, :] = cat_p
        self.n_pooled = n_blk
        self.raw_tail = mx.contiguous(raw_tail) if raw_tail is not None else None


@dataclass
class GDNLayerState:
    conv_state: mx.array | None = None  # [1, K-1, conv_dim] bf16
    ssm_state: mx.array | None = None   # [1, Hv, Dv, Dk] float32
    # Lightweight stash for zero-weight-read MTP verify rollback
    verify_stash: tuple[Any, ...] | None = None


@dataclass
class PLELayerState:
    conv_state: mx.array | None = None  # [1, (ple_k-1)*ngram_size, hc*D] bf16
    prev: tuple[int, ...] = ()          # last (ngram_size - 1) tokens
    verify_full_conv: mx.array | None = None
    verify_prev: tuple[int, ...] | None = None


class RequestCache:
    """Complete hybrid cache for one active request slot (GDN + PLE + QSA + optional MTP)."""

    def __init__(
        self,
        cfg: Qwen4ExpTextConfig,
        *,
        block_size: int = 256,
        kv_bits: int = 16,
        kv_group_size: int = 64,
        expected_len: int = 0,
    ):
        self.cfg = cfg
        self.block_size = block_size
        self.kv_bits = kv_bits
        self.kv_group_size = kv_group_size
        self.expected_len = max(0, int(expected_len))
        self.offset: int = 0

        self.full_layers = cfg.full_attention_layers
        self.linear_layers = cfg.linear_attention_layers
        self.full_layer_to_slot = {li: idx for idx, li in enumerate(self.full_layers)}

        self.qsa: dict[int, QSALayerState] = {
            li: QSALayerState(
                n_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                idx_head_dim=cfg.indexer_head_dim,
                compress_ratio=cfg.indexer_compress_ratio,
                kv_bits=kv_bits,
                kv_group_size=kv_group_size,
                expected_len=self.expected_len,
            )
            for li in self.full_layers
        }
        self.gdn: dict[int, GDNLayerState] = {
            li: GDNLayerState() for li in self.linear_layers
        }
        eos = cfg.eos_id
        self.ple: PLELayerState = PLELayerState(
            conv_state=None,
            prev=(eos,) * (cfg.ngram_size - 1),
        )
        # Optional 1-layer QSA cache for MTP head
        self.mtp_qsa: QSALayerState | None = None
        self.mtp_pos_base: int = 0
        # Track block hashes already committed to prefix cache
        self.committed_block_count: int = 0
        self.block_hashes: list[str] = []

    def ensure_mtp_cache(self) -> QSALayerState:
        if self.mtp_qsa is None:
            self.mtp_qsa = QSALayerState(
                n_kv_heads=self.cfg.num_key_value_heads,
                head_dim=self.cfg.head_dim,
                idx_head_dim=self.cfg.indexer_head_dim,
                compress_ratio=self.cfg.indexer_compress_ratio,
                kv_bits=16,
                kv_group_size=self.kv_group_size,
            )
        return self.mtp_qsa

    def extract_block(self, block_idx: int, block_hash: str) -> BlockData:
        """Freeze immutable `BlockData` for `[block_idx*B : (block_idx+1)*B]`."""
        start_tok = block_idx * self.block_size
        assert self.offset >= start_tok + self.block_size
        ks, vs, ps = [], [], []
        to_eval: list[mx.array] = []
        for li in self.full_layers:
            k_s, v_s, p_s = self.qsa[li].extract_block(start_tok, self.block_size)
            ks.append(k_s)
            vs.append(v_s)
            ps.append(p_s)
            for item in (k_s, v_s, p_s):
                if isinstance(item, (tuple, list)):
                    to_eval.extend(item)
                else:
                    to_eval.append(item)
        if to_eval:
            mx.eval(to_eval)
        eff_bits = (
            self.kv_bits
            if (self.kv_bits == 16 or self.cfg.head_dim % self.kv_group_size == 0)
            else 16
        )
        return BlockData(
            block_hash=block_hash,
            block_size=self.block_size,
            kv_bits=eff_bits,
            kv_group_size=self.kv_group_size,
            keys=ks,
            values=vs,
            idx_pooled=ps,
        )

    def snapshot_checkpoint(self, block_hash: str) -> HybridCheckpoint:
        """Snapshot all non-trimmable recurrent states at current `self.offset`."""
        gdn_ssm = {
            li: mx.contiguous(st.ssm_state)
            for li, st in self.gdn.items()
            if st.ssm_state is not None
        }
        gdn_conv = {
            li: mx.contiguous(st.conv_state)
            for li, st in self.gdn.items()
            if st.conv_state is not None
        }
        ple_conv = (
            mx.contiguous(self.ple.conv_state)
            if self.ple.conv_state is not None
            else None
        )
        raw_tails = {
            li: mx.contiguous(st.raw_tail)
            for li, st in self.qsa.items()
            if st.raw_tail is not None and st.raw_tail.shape[1] > 0
        }
        to_eval = list(gdn_ssm.values()) + list(gdn_conv.values()) + list(raw_tails.values())
        if ple_conv is not None:
            to_eval.append(ple_conv)
        if to_eval:
            mx.eval(to_eval)
        return HybridCheckpoint(
            block_hash=block_hash,
            pos=self.offset,
            gdn_ssm=gdn_ssm,
            gdn_conv=gdn_conv,
            ple_conv=ple_conv,
            ple_prev=tuple(self.ple.prev),
            qsa_idx_raw_tail=raw_tails,
        )

    def restore_from_prefix(
        self,
        blocks: list[BlockData],
        checkpoint: HybridCheckpoint,
    ) -> None:
        """Restore full hybrid state from matched prefix blocks + checkpoint."""
        assert checkpoint.pos == len(blocks) * self.block_size
        for slot_idx, li in enumerate(self.full_layers):
            k_blks = [b.keys[slot_idx] for b in blocks]
            v_blks = [b.values[slot_idx] for b in blocks]
            p_blks = [b.idx_pooled[slot_idx] for b in blocks]
            raw_tail = checkpoint.qsa_idx_raw_tail.get(li)
            kv_bits = blocks[0].kv_bits if blocks else self.kv_bits
            kv_gs = blocks[0].kv_group_size if blocks else self.kv_group_size
            self.qsa[li].load_blocks(k_blks, v_blks, p_blks, kv_bits, kv_gs, raw_tail)

        for li in self.linear_layers:
            self.gdn[li].ssm_state = (
                mx.contiguous(checkpoint.gdn_ssm[li])
                if li in checkpoint.gdn_ssm
                else None
            )
            self.gdn[li].conv_state = (
                mx.contiguous(checkpoint.gdn_conv[li])
                if li in checkpoint.gdn_conv
                else None
            )
            self.gdn[li].verify_stash = None

        self.ple.conv_state = (
            mx.contiguous(checkpoint.ple_conv)
            if checkpoint.ple_conv is not None
            else None
        )
        self.ple.prev = tuple(checkpoint.ple_prev)
        self.offset = checkpoint.pos
        self.committed_block_count = len(blocks)
        self.block_hashes = [b.block_hash for b in blocks]
        self.mtp_qsa = None
        self.mtp_pos_base = 0
