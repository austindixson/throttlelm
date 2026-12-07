"""Zero-copy mmap 4-bit g32 PLE n-gram embedding table (Flash-V31-map ngram_table.bin).

Matches mlx-serve `src/plugins/qwen4_exp/qwen4_exp.zig` exactly:
- SplitMix64 multipliers (or exact buffers loaded from checkpoint)
- EOS boundary reset (`prev` resets to `[eos, eos]` when `tok == eos`)
- `ngram_table.bin` safetensors format:
    weight: U32 [total_rows, dim * bits // 32] (for Flash-V31-map: [320001536, 20])
    scales: BF16 [total_rows, dim // group_size] ([320001536, 5])
    biases: BF16 [total_rows, dim // group_size] ([320001536, 5])
- CPU-side hoisted lookup before layer 0 (zero GPU->CPU sync mid-graph; 0 GiB GPU wired).
- Also supports an in-memory random table for tiny unit tests.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import numpy as np

from flash_engine.config import Qwen4ExpTextConfig

_MASK64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


def _nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


def _splitmix64(v: int) -> int:
    v = (v + _GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * _M1) & _MASK64
    v = ((v ^ (v >> 27)) * _M2) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def derive_ngram_params(
    cfg: Qwen4ExpTextConfig, ple_layer_index: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Derive exact multipliers, per-head vocab sizes, offsets, and aligned total_rows."""
    ngram_size = cfg.ngram_size
    n_heads = (ngram_size - 1) * cfg.heads_per_ngram
    max_long = (1 << 63) - 1
    half_bound = max(1, (max_long // max(cfg.vocab_size, 1)) // 2)
    base_seed = (cfg.seed + _PRIME_1 * ple_layer_index) & _MASK64
    mults = [
        2 * (_splitmix64((base_seed + _GAMMA * (i + 1)) & _MASK64) % half_bound) + 1
        for i in range(ngram_size)
    ]
    sizes: list[int] = []
    offsets: list[int] = []
    total = 0
    for h in range(n_heads):
        g = ple_layer_index * n_heads + h
        sz = _nth_prime_after(cfg.ngram_vocab_size_base - 1, g + 1)
        sizes.append(sz)
        offsets.append(total)
        total += sz
    div = max(1, cfg.make_ngram_vocab_size_divisible_by)
    total_rows = ((total + div - 1) // div) * div
    return (
        np.array(mults, dtype=np.int64),
        np.array(sizes, dtype=np.int64),
        np.array(offsets, dtype=np.int64),
        total_rows,
    )


class NgramHash:
    """Exact Qwen4 n-gram row-id hasher matching mlx-serve NgramHash.rowIds."""

    def __init__(
        self,
        cfg: Qwen4ExpTextConfig,
        *,
        ple_layer_index: int = 0,
        multipliers: np.ndarray | None = None,
        vocab_sizes: np.ndarray | None = None,
        offsets: np.ndarray | None = None,
    ):
        self.ngram_size = cfg.ngram_size
        self.heads_per_ngram = cfg.heads_per_ngram
        self.n_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ctx_len = self.ngram_size - 1
        self.eos = cfg.eos_id
        d_mults, d_sizes, d_offsets, self.total_rows = derive_ngram_params(
            cfg, ple_layer_index=ple_layer_index
        )
        self.multipliers = (
            np.asarray(multipliers, dtype=np.int64).copy()
            if multipliers is not None
            else d_mults
        )
        self.vocab_sizes = (
            np.asarray(vocab_sizes, dtype=np.int64).copy()
            if vocab_sizes is not None
            else d_sizes
        )
        self.offsets = (
            np.asarray(offsets, dtype=np.int64).copy()
            if offsets is not None
            else d_offsets
        )

    def load_checkpoint_buffers(
        self,
        multipliers: mx.array | np.ndarray,
        offsets: mx.array | np.ndarray,
        vocab_sizes: mx.array | np.ndarray,
    ) -> None:
        self.multipliers = np.asarray(multipliers, dtype=np.int64).reshape(-1).copy()
        self.offsets = np.asarray(offsets, dtype=np.int64).reshape(-1).copy()
        self.vocab_sizes = np.asarray(vocab_sizes, dtype=np.int64).reshape(-1).copy()

    def initial_prev(self) -> tuple[int, ...]:
        return (self.eos,) * self.ctx_len

    def row_ids_and_advance(
        self, prev: Sequence[int], ids: Sequence[int]
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        """Vectorized NumPy n-gram row-id hasher matching mlx-serve `NgramHash.rowIds`.

        Exact wrapping 64-bit signed multiply + XOR + Euclidean mod + EOS reset rule.
        ~50x faster than Python loop on 2048-token prefill chunks (<0.3 ms).
        """
        ctx = self.ctx_len
        n_tok = len(ids)
        assert len(prev) == ctx, f"Expected prev len {ctx}, got {len(prev)}"
        if n_tok == 0:
            return np.empty((0, self.n_heads), dtype=np.int64), tuple(int(x) for x in prev)

        seq = np.empty(ctx + n_tok, dtype=np.int64)
        for i in range(ctx):
            seq[i] = int(prev[i])
        seq[ctx:] = np.asarray(ids, dtype=np.int64)

        eos = int(self.eos)
        # Compute index of most recent EOS strictly before each position t
        eos_pos = np.where(seq == eos, np.arange(ctx + n_tok, dtype=np.int64), -1)
        last_eos_incl = np.maximum.accumulate(eos_pos)
        # last_eos strictly before t (for t=0 it is -1)
        last_eos_prev = np.empty(ctx + n_tok, dtype=np.int64)
        last_eos_prev[0] = -1
        last_eos_prev[1:] = last_eos_incl[:-1]

        t_idx = np.arange(ctx, ctx + n_tok, dtype=np.int64)
        seg_pos = t_idx - (last_eos_prev[ctx:] + 1)

        # Wrapping 64-bit multiply via uint64 view (avoids numpy int64 overflow warnings)
        mults_u64 = self.multipliers.astype(np.uint64)
        cur_u64 = seq[ctx:].astype(np.uint64)
        mixed_u64 = cur_u64 * mults_u64[0]

        out = np.empty((n_tok, self.n_heads), dtype=np.int64)
        pos = 1
        for n in range(2, self.ngram_size + 1):
            while pos < n:
                valid = seg_pos >= pos
                shifted = np.where(valid, seq[t_idx - pos], eos).astype(np.uint64)
                mixed_u64 = np.bitwise_xor(mixed_u64, shifted * mults_u64[pos])
                pos += 1
            mixed_i64 = mixed_u64.view(np.int64)  # exact two's complement i64
            h0 = (n - 2) * self.heads_per_ngram
            h1 = h0 + self.heads_per_ngram
            # NumPy `%` on signed int64 with positive divisor returns Euclidean remainder in [0, v)
            out[:, h0:h1] = (
                mixed_i64[:, None] % self.vocab_sizes[None, h0:h1]
            ) + self.offsets[None, h0:h1]

        new_prev = tuple(int(x) for x in seq[-ctx:])
        return out, new_prev


def _read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    return 8 + hdr_len, hdr


class MmapNgramTable:
    """Zero-copy mmap 4-bit affine g32 n-gram table backed by `ngram_table.bin`."""

    def __init__(
        self,
        cfg: Qwen4ExpTextConfig,
        *,
        ple_layer_index: int = 0,
        bits: int = 4,
        group_size: int = 32,
    ):
        self.cfg = cfg
        self.hasher = NgramHash(cfg, ple_layer_index=ple_layer_index)
        self.n_heads = self.hasher.n_heads
        self.head_dim = cfg.ple_embed_dim // self.n_heads
        self.bits = bits
        self.group_size = group_size
        # Backing arrays (either np.memmap from ngram_table.bin or in-memory numpy for tests)
        self._weight: np.ndarray | None = None  # [R, head_dim * bits // 32] uint32 OR [R, head_dim] float32
        self._scales: np.ndarray | None = None  # [R, head_dim // gs] uint16 (bf16 bits)
        self._biases: np.ndarray | None = None  # [R, head_dim // gs] uint16 (bf16 bits)
        self._dense_bf16: np.ndarray | None = None  # optional unquantized bf16 (uint16 bits) [R, head_dim]
        self._mounted = False

    def mount_ngram_bin(self, path: str | Path) -> None:
        """Mount Flash-V31-map `ngram_table.bin` read-only via np.memmap."""
        p = Path(path)
        data_start, hdr = _read_safetensors_header(p)
        meta_root = hdr.get("__metadata__", {})
        self.bits = int(meta_root.get("bits", self.bits))
        self.group_size = int(meta_root.get("group_size", self.group_size))

        w_meta = hdr["weight"]
        w_off0, _ = w_meta["data_offsets"]
        w_shape = tuple(w_meta["shape"])
        if w_meta["dtype"] == "BF16":
            self._dense_bf16 = np.memmap(
                p, dtype=np.uint16, mode="r", offset=data_start + w_off0, shape=w_shape
            )
            self._weight = None
            self._scales = None
            self._biases = None
        else:
            assert w_meta["dtype"] == "U32", f"Unexpected ngram weight dtype: {w_meta['dtype']}"
            s_meta = hdr["scales"]
            b_meta = hdr["biases"]
            self._weight = np.memmap(
                p, dtype=np.uint32, mode="r", offset=data_start + w_off0, shape=w_shape
            )
            self._scales = np.memmap(
                p,
                dtype=np.uint16,
                mode="r",
                offset=data_start + s_meta["data_offsets"][0],
                shape=tuple(s_meta["shape"]),
            )
            self._biases = np.memmap(
                p,
                dtype=np.uint16,
                mode="r",
                offset=data_start + b_meta["data_offsets"][0],
                shape=tuple(b_meta["shape"]),
            )
            self._dense_bf16 = None
        self._mounted = True

    def init_random_for_test(self, seed: int = 42, *, quantized: bool = True) -> None:
        """Initialize a small in-memory table for tiny unit tests."""
        rng = np.random.default_rng(seed)
        rows = self.hasher.total_rows
        if quantized and self.head_dim % self.group_size == 0 and (self.head_dim * self.bits) % 32 == 0:
            w_cols = (self.head_dim * self.bits) // 32
            s_cols = self.head_dim // self.group_size
            self._weight = rng.integers(0, 1 << 32, size=(rows, w_cols), dtype=np.uint32)
            scales_f32 = (rng.uniform(0.01, 0.05, size=(rows, s_cols))).astype(np.float32)
            biases_f32 = (rng.uniform(-0.1, 0.1, size=(rows, s_cols))).astype(np.float32)
            # Truncate f32 to bf16 uint16
            self._scales = (scales_f32.view(np.uint32) >> 16).astype(np.uint16)
            self._biases = (biases_f32.view(np.uint32) >> 16).astype(np.uint16)
            self._dense_bf16 = None
        else:
            vals = rng.normal(0.0, 0.05, size=(rows, self.head_dim)).astype(np.float32)
            self._dense_bf16 = (vals.view(np.uint32) >> 16).astype(np.uint16)
            self._weight = None
            self._scales = None
            self._biases = None
        self._mounted = True

    def gather_rows(self, row_ids: np.ndarray) -> mx.array:
        """Gather & dequantize `row_ids` [..., n_heads] -> mx.array [..., ple_embed_dim] bf16.

        Uses MLX's native `mx.dequantize` on the small gathered rows (only B*S*16 rows),
        so dequantization matches MLX affine 4-bit g32 bit-for-bit with zero custom drift!
        """
        assert self._mounted, "MmapNgramTable must be mounted or initialized before use"
        prefix_shape = row_ids.shape[:-1]
        flat_ids = row_ids.reshape(-1)
        n_rows = flat_ids.shape[0]

        if self._dense_bf16 is not None:
            gathered = np.ascontiguousarray(self._dense_bf16[flat_ids])
            arr = mx.array(gathered).view(mx.bfloat16)
            return arr.reshape(*prefix_shape, self.n_heads * self.head_dim)

        assert self._weight is not None and self._scales is not None and self._biases is not None
        # Gather only the touched rows from mmap on CPU (~100 bytes/row -> 1.6 KB/token!)
        w_np = np.ascontiguousarray(self._weight[flat_ids])
        s_np = np.ascontiguousarray(self._scales[flat_ids])
        b_np = np.ascontiguousarray(self._biases[flat_ids])

        w_mx = mx.array(w_np)
        s_mx = mx.array(s_np).view(mx.bfloat16)
        b_mx = mx.array(b_np).view(mx.bfloat16)
        deq = mx.dequantize(
            w_mx,
            scales=s_mx,
            biases=b_mx,
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
        )
        return deq.reshape(*prefix_shape, self.n_heads * self.head_dim)

    def lookup_batch(
        self,
        token_ids_per_slot: Sequence[Sequence[int]],
        prev_per_slot: Sequence[Sequence[int]],
    ) -> tuple[mx.array, list[tuple[int, ...]]]:
        """Hoisted batched PLE lookup across B slots of equal length S.

        Returns:
          emb: mx.array [B, S, ple_embed_dim] bfloat16
          new_prevs: list of updated prev tuples per slot
        """
        B = len(token_ids_per_slot)
        S = len(token_ids_per_slot[0])
        all_rows = np.empty((B, S, self.n_heads), dtype=np.int64)
        new_prevs: list[tuple[int, ...]] = []
        for i in range(B):
            rows_i, prev_i = self.hasher.row_ids_and_advance(
                prev_per_slot[i], token_ids_per_slot[i]
            )
            all_rows[i] = rows_i
            new_prevs.append(prev_i)
        emb = self.gather_rows(all_rows)
        return emb, new_prevs
