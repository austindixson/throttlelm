"""Two-tier hash-chained paged prefix cache (RAM LRU + SSD F_NOCACHE safetensors LRU).

Design:
- Fixed-size blocks (`block_size`, default 256 tokens) with SHA-256 hash chains:
    H_0 = sha256(header || tokens[0:B])
    H_i = sha256(H_{i-1} || tokens[i*B:(i+1)*B])
- Each block holds K, V (BF16 / Q8 / Q4) and QSA indexer pooled keys for all full-attention layers.
- Hybrid state checkpoints (`HybridCheckpoint`: GDN SSM + conv, PLE conv + prev, QSA raw tail)
  are stored keyed by the boundary block hash `H_k`.
- Strict `< len(tokens)` lookup ensures at least 1 prompt token is always evaluated for fresh logits.
- RAM tier: LRU OrderedDict under `ram_budget_bytes`. On eviction, spills to SSD tier when enabled.
- SSD tier (`cache_ssd/<model_fp>/`): safetensors files written & read with `F_NOCACHE` so disk
  cache traffic never pollutes macOS page cache or evicts the mmapped `ngram_table.bin`.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import struct
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import numpy as np

from flash_engine.kv_cache import BlockData, HybridCheckpoint

_F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48)

_MX_TO_ST_DTYPE: dict[mx.Dtype, tuple[str, Any]] = {
    mx.float32: ("F32", np.float32),
    mx.float16: ("F16", np.float16),
    mx.bfloat16: ("BF16", np.uint16),
    mx.uint32: ("U32", np.uint32),
    mx.int32: ("I32", np.int32),
    mx.int64: ("I64", np.int64),
    mx.uint8: ("U8", np.uint8),
}

_ST_TO_MX_DTYPE: dict[str, tuple[Any, mx.Dtype | None]] = {
    "F32": (np.float32, None),
    "F16": (np.float16, None),
    "BF16": (np.uint16, mx.bfloat16),
    "U32": (np.uint32, None),
    "I32": (np.int32, None),
    "I64": (np.int64, None),
    "U8": (np.uint8, None),
}


def compute_block_hashes(
    tokens: Sequence[int],
    block_size: int,
    *,
    model_fp: str = "default",
    kv_bits: int = 16,
    kv_group_size: int = 64,
) -> list[str]:
    """Compute hash-chained block IDs for every complete `block_size` chunk of `tokens`."""
    n_blocks = len(tokens) // block_size
    if n_blocks == 0:
        return []
    seed = f"FE_V1|{model_fp}|B{block_size}|Q{kv_bits}g{kv_group_size}".encode("utf-8")
    parent = hashlib.sha256(seed).digest()
    hashes: list[str] = []
    for i in range(n_blocks):
        chunk = tokens[i * block_size : (i + 1) * block_size]
        raw = struct.pack(f"<{block_size}I", *(int(t) & 0xFFFFFFFF for t in chunk))
        digest = hashlib.sha256(parent + raw).digest()
        hashes.append(digest.hex()[:32])
        parent = digest
    return hashes


def save_safetensors_nocache(
    path: Path,
    tensors: dict[str, mx.array],
    metadata: dict[str, str] | None = None,
) -> int:
    """Write a safetensors file atomically via tmp + rename using `F_NOCACHE`."""
    # Note: callers (extract_block / snapshot_checkpoint) already materialized GPU arrays;
    # run all serialization ops strictly on CPU stream so any HTTP thread can flush safely.
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    blobs: list[bytes] = []
    offset = 0
    with mx.stream(mx.cpu):
        for name, arr in tensors.items():
            if arr.dtype not in _MX_TO_ST_DTYPE:
                raise ValueError(f"Unsupported dtype {arr.dtype} for safetensors export ({name})")
            st_dtype, np_dtype = _MX_TO_ST_DTYPE[arr.dtype]
            if arr.dtype == mx.bfloat16:
                # View raw bf16 bits as uint16 on CPU stream (safe from any HTTP thread!)
                arr_u16 = arr.view(mx.uint16)
                mx.eval(arr_u16)
                raw = np.asarray(arr_u16, dtype=np.uint16).tobytes()
            else:
                mx.eval(arr)
                raw = np.asarray(arr, dtype=np_dtype).tobytes()
            end = offset + len(raw)
            header[name] = {
                "dtype": st_dtype,
                "shape": list(arr.shape),
                "data_offsets": [offset, end],
            }
            blobs.append(raw)
            offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # 8-byte align header
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    prefix = struct.pack("<Q", len(hdr_bytes))

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    total_written = 0
    try:
        try:
            fcntl.fcntl(fd, _F_NOCACHE, 1)
        except OSError:
            pass
        for part in (prefix, hdr_bytes, *blobs):
            mv = memoryview(part)
            while mv:
                w = os.write(fd, mv)
                total_written += w
                mv = mv[w:]
    finally:
        os.close(fd)
    os.replace(tmp_path, path)
    return total_written


def load_safetensors_cpu_nocache(path: Path) -> tuple[dict[str, mx.array], dict[str, str]]:
    """Load safetensors on CPU via `F_NOCACHE` (never pollutes OS page cache or GPU load)."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        try:
            fcntl.fcntl(fd, _F_NOCACHE, 1)
        except OSError:
            pass
        hdr_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
        hdr = json.loads(os.pread(fd, hdr_len, 8))
        data_start = 8 + hdr_len
        meta = dict(hdr.get("__metadata__", {}))
        out: dict[str, mx.array] = {}
        ordered = sorted(
            ((v["data_offsets"][0], k, v) for k, v in hdr.items() if k != "__metadata__"),
            key=lambda x: x[0],
        )
        for _, k, info in ordered:
            np_dtype, view_dtype = _ST_TO_MX_DTYPE[info["dtype"]]
            b0, b1 = info["data_offsets"]
            raw = os.pread(fd, b1 - b0, data_start + b0)
            arr_np = np.frombuffer(raw, dtype=np_dtype).reshape(tuple(info["shape"])).copy()
            with mx.stream(mx.cpu):
                arr_mx = mx.array(arr_np)
                if view_dtype is not None:
                    arr_mx = arr_mx.view(view_dtype)
            out[k] = arr_mx
        return out, meta
    finally:
        os.close(fd)


def _serialize_block(block: BlockData) -> tuple[dict[str, mx.array], dict[str, str]]:
    tensors: dict[str, mx.array] = {}
    for i, (k, v, p) in enumerate(zip(block.keys, block.values, block.idx_pooled)):
        if block.kv_bits == 16:
            tensors[f"l{i}.k"] = k
            tensors[f"l{i}.v"] = v
        else:
            tensors[f"l{i}.kw"], tensors[f"l{i}.ks"], tensors[f"l{i}.kb"] = k
            tensors[f"l{i}.vw"], tensors[f"l{i}.vs"], tensors[f"l{i}.vb"] = v
        tensors[f"l{i}.p"] = p
    meta = {
        "block_hash": block.block_hash,
        "block_size": str(block.block_size),
        "kv_bits": str(block.kv_bits),
        "kv_group_size": str(block.kv_group_size),
        "num_layers": str(len(block.keys)),
    }
    return tensors, meta


def _deserialize_block(tensors: dict[str, mx.array], meta: dict[str, str]) -> BlockData:
    n_layers = int(meta["num_layers"])
    kv_bits = int(meta["kv_bits"])
    kv_gs = int(meta["kv_group_size"])
    ks, vs, ps = [], [], []
    for i in range(n_layers):
        if kv_bits == 16:
            ks.append(tensors[f"l{i}.k"])
            vs.append(tensors[f"l{i}.v"])
        else:
            ks.append((tensors[f"l{i}.kw"], tensors[f"l{i}.ks"], tensors[f"l{i}.kb"]))
            vs.append((tensors[f"l{i}.vw"], tensors[f"l{i}.vs"], tensors[f"l{i}.vb"]))
        ps.append(tensors[f"l{i}.p"])
    return BlockData(
        block_hash=meta["block_hash"],
        block_size=int(meta["block_size"]),
        kv_bits=kv_bits,
        kv_group_size=kv_gs,
        keys=ks,
        values=vs,
        idx_pooled=ps,
    )


def _serialize_checkpoint(cp: HybridCheckpoint) -> tuple[dict[str, mx.array], dict[str, str]]:
    tensors: dict[str, mx.array] = {}
    for li, arr in cp.gdn_ssm.items():
        tensors[f"gdn.{li}.ssm"] = arr
    for li, arr in cp.gdn_conv.items():
        tensors[f"gdn.{li}.conv"] = arr
    if cp.ple_conv is not None:
        tensors["ple.conv"] = cp.ple_conv
    for li, arr in cp.qsa_idx_raw_tail.items():
        tensors[f"qsa.{li}.raw_tail"] = arr
    meta = {
        "block_hash": cp.block_hash,
        "pos": str(cp.pos),
        "ple_prev": json.dumps(list(cp.ple_prev)),
        "gdn_layers": json.dumps(sorted(cp.gdn_ssm.keys())),
        "qsa_tail_layers": json.dumps(sorted(cp.qsa_idx_raw_tail.keys())),
        "has_ple": "1" if cp.ple_conv is not None else "0",
    }
    return tensors, meta


def _deserialize_checkpoint(
    tensors: dict[str, mx.array], meta: dict[str, str]
) -> HybridCheckpoint:
    gdn_layers = json.loads(meta["gdn_layers"])
    qsa_tail_layers = json.loads(meta.get("qsa_tail_layers", "[]"))
    gdn_ssm = {int(li): tensors[f"gdn.{li}.ssm"] for li in gdn_layers}
    gdn_conv = {
        int(li): tensors[f"gdn.{li}.conv"]
        for li in gdn_layers
        if f"gdn.{li}.conv" in tensors
    }
    ple_conv = tensors["ple.conv"] if meta.get("has_ple") == "1" else None
    ple_prev = tuple(int(x) for x in json.loads(meta["ple_prev"]))
    qsa_tails = {
        int(li): tensors[f"qsa.{li}.raw_tail"]
        for li in qsa_tail_layers
        if f"qsa.{li}.raw_tail" in tensors
    }
    return HybridCheckpoint(
        block_hash=meta["block_hash"],
        pos=int(meta["pos"]),
        gdn_ssm=gdn_ssm,
        gdn_conv=gdn_conv,
        ple_conv=ple_conv,
        ple_prev=ple_prev,
        qsa_idx_raw_tail=qsa_tails,
    )


class PagedPrefixCache:
    """Two-tier (RAM LRU + SSD safetensors LRU) paged KV + hybrid checkpoint cache."""

    def __init__(
        self,
        *,
        block_size: int = 256,
        kv_bits: int = 16,
        kv_group_size: int = 64,
        ram_budget_bytes: int = 4 * (1 << 30),
        ssd_enabled: bool = True,
        ssd_dir: str | Path = "cache_ssd",
        ssd_budget_bytes: int = 16 * (1 << 30),
        model_fp: str = "Flash-V31-map",
    ):
        self.block_size = block_size
        self.kv_bits = kv_bits
        self.kv_group_size = kv_group_size
        self.ram_budget_bytes = max(0, int(ram_budget_bytes))
        self.ssd_enabled = ssd_enabled
        self.ssd_budget_bytes = max(0, int(ssd_budget_bytes))
        self.model_fp = model_fp

        self._lock = threading.RLock()
        # RAM tier LRU maps (keyed by block_hash)
        self._ram_blocks: OrderedDict[str, BlockData] = OrderedDict()
        self._ram_checkpoints: OrderedDict[str, HybridCheckpoint] = OrderedDict()
        self._ram_bytes: int = 0

        # SSD tier index (keyed by "b:<hash>" or "c:<hash>" -> file size in bytes)
        self._ssd_root = Path(ssd_dir) / model_fp
        self._ssd_blocks_dir = self._ssd_root / "blocks"
        self._ssd_cps_dir = self._ssd_root / "checkpoints"
        self._ssd_meta_path = self._ssd_root / "meta.json"
        self._ssd_index: OrderedDict[str, int] = OrderedDict()
        self._ssd_bytes: int = 0

        # Stats
        self.ram_block_hits = 0
        self.ssd_block_hits = 0
        self.ram_cp_hits = 0
        self.ssd_cp_hits = 0
        self.evictions_to_ssd = 0
        self.ssd_evictions = 0

        if self.ssd_enabled:
            self._load_ssd_index()

    def _ssd_path(self, key: str) -> Path:
        kind, h = key.split(":", 1)
        if kind == "b":
            return self._ssd_blocks_dir / f"{h}.safetensors"
        return self._ssd_cps_dir / f"{h}.safetensors"

    def _load_ssd_index(self) -> None:
        if not self._ssd_meta_path.exists():
            return
        try:
            data = json.loads(self._ssd_meta_path.read_text(encoding="utf-8"))
            for key, sz in data.get("entries", []):
                p = self._ssd_path(key)
                if p.exists():
                    actual = p.stat().st_size
                    self._ssd_index[key] = actual
                    self._ssd_bytes += actual
        except Exception:
            self._ssd_index.clear()
            self._ssd_bytes = 0

    def _save_ssd_index(self) -> None:
        if not self.ssd_enabled:
            return
        self._ssd_root.mkdir(parents=True, exist_ok=True)
        tmp = self._ssd_meta_path.with_suffix(".json.tmp")
        payload = {
            "model_fp": self.model_fp,
            "block_size": self.block_size,
            "entries": list(self._ssd_index.items()),
        }
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, self._ssd_meta_path)

    def _ssd_put_block(self, block: BlockData) -> None:
        if not self.ssd_enabled or self.ssd_budget_bytes <= 0:
            return
        key = f"b:{block.block_hash}"
        if key in self._ssd_index:
            self._ssd_index.move_to_end(key)
            return
        tensors, meta = _serialize_block(block)
        sz = save_safetensors_nocache(self._ssd_path(key), tensors, meta)
        self._ssd_index[key] = sz
        self._ssd_bytes += sz
        self._enforce_ssd_budget(keep_key=key)
        self._save_ssd_index()

    def _ssd_put_checkpoint(self, cp: HybridCheckpoint) -> None:
        if not self.ssd_enabled or self.ssd_budget_bytes <= 0:
            return
        key = f"c:{cp.block_hash}"
        if key in self._ssd_index:
            self._ssd_index.move_to_end(key)
            return
        tensors, meta = _serialize_checkpoint(cp)
        sz = save_safetensors_nocache(self._ssd_path(key), tensors, meta)
        self._ssd_index[key] = sz
        self._ssd_bytes += sz
        self._enforce_ssd_budget(keep_key=key)
        self._save_ssd_index()

    def _enforce_ssd_budget(self, keep_key: str | None = None) -> None:
        while self._ssd_bytes > self.ssd_budget_bytes and self._ssd_index:
            oldest_key, oldest_sz = next(iter(self._ssd_index.items()))
            if oldest_key == keep_key and len(self._ssd_index) == 1:
                break
            self._ssd_index.pop(oldest_key)
            self._ssd_bytes -= oldest_sz
            try:
                self._ssd_path(oldest_key).unlink(missing_ok=True)
            except OSError:
                pass
            self.ssd_evictions += 1

    def _enforce_ram_budget(self, protect_hashes: set[str] | None = None) -> None:
        protect = protect_hashes or set()
        # Evict oldest checkpoints first (110 MiB each), then oldest blocks (6 MiB each)
        while self._ram_bytes > self.ram_budget_bytes:
            evicted = False
            for h in list(self._ram_checkpoints.keys()):
                if h in protect:
                    continue
                cp = self._ram_checkpoints.pop(h)
                self._ram_bytes -= cp.nbytes
                if self.ssd_enabled:
                    self._ssd_put_checkpoint(cp)
                    self.evictions_to_ssd += 1
                evicted = True
                break
            if evicted:
                continue
            for h in list(self._ram_blocks.keys()):
                if h in protect:
                    continue
                blk = self._ram_blocks.pop(h)
                self._ram_bytes -= blk.nbytes
                if self.ssd_enabled:
                    self._ssd_put_block(blk)
                    self.evictions_to_ssd += 1
                evicted = True
                break
            if not evicted:
                break

    def put_block(self, block: BlockData) -> None:
        with self._lock:
            h = block.block_hash
            if h in self._ram_blocks:
                self._ram_blocks.move_to_end(h)
                return
            self._ram_blocks[h] = block
            self._ram_bytes += block.nbytes
            self._enforce_ram_budget(protect_hashes={h})

    def put_checkpoint(self, cp: HybridCheckpoint) -> None:
        with self._lock:
            h = cp.block_hash
            if h in self._ram_checkpoints:
                self._ram_checkpoints.move_to_end(h)
                return
            self._ram_checkpoints[h] = cp
            self._ram_bytes += cp.nbytes
            self._enforce_ram_budget(protect_hashes={h})

    def flush_ram_to_ssd(self) -> int:
        """Spill all RAM blocks & checkpoints to SSD and clear RAM (useful for SSD testing)."""
        with self._lock:
            if not self.ssd_enabled:
                return 0
            count = 0
            for blk in self._ram_blocks.values():
                self._ssd_put_block(blk)
                count += 1
            for cp in self._ram_checkpoints.values():
                self._ssd_put_checkpoint(cp)
                count += 1
            self._ram_blocks.clear()
            self._ram_checkpoints.clear()
            self._ram_bytes = 0
            mx.clear_cache()
            return count

    def _has_block(self, h: str) -> bool:
        return h in self._ram_blocks or (self.ssd_enabled and f"b:{h}" in self._ssd_index)

    def _has_checkpoint(self, h: str) -> bool:
        return h in self._ram_checkpoints or (self.ssd_enabled and f"c:{h}" in self._ssd_index)

    def _get_block(self, h: str) -> BlockData:
        if h in self._ram_blocks:
            self._ram_blocks.move_to_end(h)
            self.ram_block_hits += 1
            return self._ram_blocks[h]
        key = f"b:{h}"
        tensors, meta = load_safetensors_cpu_nocache(self._ssd_path(key))
        blk = _deserialize_block(tensors, meta)
        self._ssd_index.move_to_end(key)
        self.ssd_block_hits += 1
        # Promote back to RAM
        self._ram_blocks[h] = blk
        self._ram_bytes += blk.nbytes
        return blk

    def _get_checkpoint(self, h: str) -> HybridCheckpoint:
        if h in self._ram_checkpoints:
            self._ram_checkpoints.move_to_end(h)
            self.ram_cp_hits += 1
            return self._ram_checkpoints[h]
        key = f"c:{h}"
        tensors, meta = load_safetensors_cpu_nocache(self._ssd_path(key))
        cp = _deserialize_checkpoint(tensors, meta)
        self._ssd_index.move_to_end(key)
        self.ssd_cp_hits += 1
        self._ram_checkpoints[h] = cp
        self._ram_bytes += cp.nbytes
        return cp

    def lookup_pos(
        self,
        tokens: Sequence[int],
        *,
        hashes: Sequence[str] | None = None,
    ) -> int:
        """O(1) hash-only prefix check returning longest cached checkpoint position
        `P = k * block_size < len(tokens)` WITHOUT loading/dequantizing any tensors."""
        with self._lock:
            if hashes is None:
                hashes = compute_block_hashes(
                    tokens,
                    self.block_size,
                    model_fp=self.model_fp,
                    kv_bits=self.kv_bits,
                    kv_group_size=self.kv_group_size,
                )
            if not hashes:
                return 0
            max_usable_blocks = (len(tokens) - 1) // self.block_size
            if max_usable_blocks <= 0:
                return 0
            best_k = 0
            for idx in range(min(len(hashes), max_usable_blocks)):
                h = hashes[idx]
                if not self._has_block(h):
                    break
                if self._has_checkpoint(h):
                    best_k = idx + 1
            return best_k * self.block_size

    def lookup(
        self, tokens: Sequence[int]
    ) -> tuple[list[BlockData], HybridCheckpoint | None]:
        """Find longest matched prefix `P = k * block_size < len(tokens)` with a valid checkpoint.

        Strict `< len(tokens)` ensures at least 1 token is always evaluated through the model.
        """
        with self._lock:
            hashes = compute_block_hashes(
                tokens,
                self.block_size,
                model_fp=self.model_fp,
                kv_bits=self.kv_bits,
                kv_group_size=self.kv_group_size,
            )
            if not hashes:
                return [], None

            # Maximum matched prefix must leave >= 1 uncached token
            max_usable_blocks = (len(tokens) - 1) // self.block_size
            if max_usable_blocks <= 0:
                return [], None

            # Walk contiguous chain of present blocks and track highest block with a checkpoint
            best_k = 0
            for idx in range(min(len(hashes), max_usable_blocks)):
                h = hashes[idx]
                if not self._has_block(h):
                    break
                if self._has_checkpoint(h):
                    best_k = idx + 1

            if best_k == 0:
                return [], None

            matched_hashes = hashes[:best_k]
            blocks = [self._get_block(h) for h in matched_hashes]
            cp = self._get_checkpoint(matched_hashes[-1])
            self._enforce_ram_budget(protect_hashes=set(matched_hashes))
            return blocks, cp

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ram_blocks": len(self._ram_blocks),
                "ram_checkpoints": len(self._ram_checkpoints),
                "ram_mb": round(self._ram_bytes / (1 << 20), 2),
                "ram_budget_mb": round(self.ram_budget_bytes / (1 << 20), 2),
                "ssd_enabled": self.ssd_enabled,
                "ssd_entries": len(self._ssd_index),
                "ssd_mb": round(self._ssd_bytes / (1 << 20), 2),
                "ssd_budget_mb": round(self.ssd_budget_bytes / (1 << 20), 2),
                "ram_block_hits": self.ram_block_hits,
                "ssd_block_hits": self.ssd_block_hits,
                "ram_cp_hits": self.ram_cp_hits,
                "ssd_cp_hits": self.ssd_cp_hits,
                "evictions_to_ssd": self.evictions_to_ssd,
                "ssd_evictions": self.ssd_evictions,
            }
