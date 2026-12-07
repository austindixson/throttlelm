"""Read-only F_NOCACHE safetensors loader for Flash-V31-map + tiny test model builder.

Critical invariants handled automatically:
1. Never modifies model files, never writes beside the model.
2. Uses macOS `fcntl(fd, F_NOCACHE, 1)` + sequential offset reads so loading 84.7 GB of
   safetensors never pollutes OS page cache or triggers swap.
3. Infers exact per-tensor `(bits, group_size)` directly from safetensors header shapes
   (`weight.shape[-1]` and `scales.shape[-1]` vs known `in_dim`), supporting mixed
   4b g64 / 5b g32 / 5b g64 / 8b g64 across embed, trunk linear, router, switch_mlp, and MTP.
4. Maps `language_model.model.*`, `language_model.lm_head.*`, `language_model.mtp.*` cleanly.
5. Mounts `ngram_table.bin` read-only via `np.memmap` and loads exact PLE hash buffers.
6. Calls `model.eval()` so native packed Metal `gated_delta_kernel` is always active.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import struct
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from flash_engine import EngineFlags
from flash_engine.config import Qwen4ExpConfig
from flash_engine.model import Qwen4ExpModel, QuantizedSwitchLinear, SwitchLinear

_F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48)

_ST_DTYPE_MAP: dict[str, tuple[Any, Any]] = {
    "U32": (np.uint32, None),
    "I32": (np.int32, None),
    "I64": (np.int64, None),
    "U8": (np.uint8, None),
    "F32": (np.float32, None),
    "F16": (np.float16, None),
    "BF16": (np.uint16, mx.bfloat16),
}


def read_safetensors_header(path: str | Path) -> tuple[int, dict[str, Any]]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    return 8 + hdr_len, hdr


def load_safetensors_nocache(
    path: str | Path,
    keep_keys: Iterable[str],
) -> list[tuple[str, mx.array]]:
    """Read selected tensors from a safetensors shard with `F_NOCACHE` direct I/O."""
    keep = set(keep_keys)
    if not keep:
        return []
    fd = os.open(str(path), os.O_RDONLY)
    try:
        try:
            fcntl.fcntl(fd, _F_NOCACHE, 1)
        except OSError:
            pass
        hdr_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
        hdr = json.loads(os.pread(fd, hdr_len, 8))
        data_start = 8 + hdr_len

        ordered = sorted(
            ((hdr[k]["data_offsets"][0], k) for k in keep if k in hdr),
            key=lambda x: x[0],
        )
        out: list[tuple[str, mx.array]] = []
        for _, k in ordered:
            meta = hdr[k]
            st_dtype = meta["dtype"]
            if st_dtype not in _ST_DTYPE_MAP:
                raise ValueError(f"Unsupported safetensors dtype {st_dtype} for {k}")
            np_dtype, view_dtype = _ST_DTYPE_MAP[st_dtype]
            begin, end = meta["data_offsets"]
            raw = os.pread(fd, end - begin, data_start + begin)
            arr_np = np.frombuffer(raw, dtype=np_dtype).reshape(tuple(meta["shape"]))
            arr_mx = mx.array(arr_np)
            if view_dtype is not None:
                arr_mx = arr_mx.view(view_dtype)
            out.append((k, arr_mx))
        return out
    finally:
        os.close(fd)


def _strip_prefix(key: str) -> str | None:
    """Map Flash-V31-map safetensors keys onto `Qwen4ExpModel` attribute paths."""
    if key.startswith("language_model.model."):
        return key[len("language_model.model.") :]
    if key.startswith("language_model.lm_head."):
        return key[len("language_model.") :]
    if key.startswith("language_model.mtp."):
        return key[len("language_model.") :]
    if key.startswith("model.visual."):
        return "vision_tower." + key[len("model.visual."):]
    if key.startswith("vision_tower."):
        return key
    # Unprefixed fallback (e.g. unit-test checkpoints)
    if key.startswith("model."):
        return key[len("model.") :]
    return key


def _get_parent_and_attr(root: Any, dotted: str) -> tuple[Any, str]:
    parts = dotted.split(".")
    cur = root
    for p in parts[:-1]:
        if isinstance(cur, list):
            cur = cur[int(p)]
        else:
            cur = getattr(cur, p)
    return cur, parts[-1]


def _set_attr(parent: Any, name: str, val: Any) -> None:
    if isinstance(parent, list):
        parent[int(name)] = val
    else:
        setattr(parent, name, val)


def _configure_mixed_quant_modules(
    model: Qwen4ExpModel,
    tensor_shapes: dict[str, tuple[int, ...]],
) -> None:
    """Inspect header shapes and replace every quantized Linear/Embedding/SwitchLinear
    with its exact inferred `(bits, group_size)` quantized counterpart."""
    # Find every module path that has `.scales` in the checkpoint
    quant_prefixes = sorted(
        k[: -len(".scales")] for k in tensor_shapes if k.endswith(".scales")
    )
    for prefix in quant_prefixes:
        w_key = f"{prefix}.weight"
        s_key = f"{prefix}.scales"
        if w_key not in tensor_shapes or s_key not in tensor_shapes:
            continue
        w_shape = tensor_shapes[w_key]
        s_shape = tensor_shapes[s_key]
        try:
            parent, attr = _get_parent_and_attr(model, prefix)
            mod = parent[int(attr)] if isinstance(parent, list) else getattr(parent, attr)
        except (AttributeError, IndexError, ValueError):
            continue

        if isinstance(mod, nn.Linear):
            in_dim = mod.weight.shape[1]
            out_dim = mod.weight.shape[0]
            group_size = in_dim // s_shape[-1]
            bits = (w_shape[-1] * 32) // in_dim
            qmod = nn.QuantizedLinear(
                in_dim, out_dim, bias=("bias" in mod), group_size=group_size, bits=bits, mode="affine"
            )
            _set_attr(parent, attr, qmod)
        elif isinstance(mod, nn.Embedding):
            num_emb, dims = mod.weight.shape
            group_size = dims // s_shape[-1]
            bits = (w_shape[-1] * 32) // dims
            qmod = nn.QuantizedEmbedding(
                num_emb, dims, group_size=group_size, bits=bits, mode="affine"
            )
            _set_attr(parent, attr, qmod)
        elif isinstance(mod, SwitchLinear):
            num_exp, out_dim, in_dim = mod.weight.shape
            group_size = in_dim // s_shape[-1]
            bits = (w_shape[-1] * 32) // in_dim
            qmod = QuantizedSwitchLinear(
                in_dim, out_dim, num_exp, bits=bits, group_size=group_size, mode="affine"
            )
            _set_attr(parent, attr, qmod)


def parse_vm_stat_available_bytes(vm_stat_text: str) -> dict[str, int]:
    """Parse macOS `vm_stat` output into byte counts.

    Reclaimable/available RAM on Apple Silicon unified memory =
      free + inactive + speculative + purgeable pages.
    """
    m_ps = re.search(r"page size of (\d+) bytes", vm_stat_text)
    page_size = int(m_ps.group(1)) if m_ps else 16384

    def _pages(label: str) -> int:
        m = re.search(rf"^{re.escape(label)}:\s+(\d+)\.", vm_stat_text, re.MULTILINE)
        return int(m.group(1)) if m else 0

    free_p = _pages("Pages free")
    inactive_p = _pages("Pages inactive")
    spec_p = _pages("Pages speculative")
    purge_p = _pages("Pages purgeable")
    active_p = _pages("Pages active")
    wired_p = _pages("Pages wired down")
    return {
        "page_size": page_size,
        "free_bytes": free_p * page_size,
        "inactive_bytes": inactive_p * page_size,
        "speculative_bytes": spec_p * page_size,
        "purgeable_bytes": purge_p * page_size,
        "active_bytes": active_p * page_size,
        "wired_bytes": wired_p * page_size,
        "available_bytes": (free_p + inactive_p + spec_p + purge_p) * page_size,
    }


def get_system_memory_info() -> dict[str, int]:
    """Query current macOS unified memory availability via `vm_stat` + `sysctl`."""
    out = subprocess.check_output(["vm_stat"], text=True, timeout=5)
    info = parse_vm_stat_available_bytes(out)
    try:
        total_str = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=5).strip()
        info["total_bytes"] = int(total_str)
    except Exception:
        info["total_bytes"] = 0
    return info


def estimate_model_weight_bytes(model_dir: str | Path, *, load_mtp: bool = False, load_vision: bool = False) -> int:
    """Estimate resident weight bytes from model.safetensors.index.json without loading weights."""
    model_path = Path(model_dir)
    idx_path = model_path / "model.safetensors.index.json"
    if idx_path.exists():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        total = int(idx.get("metadata", {}).get("total_size", 0))
        if total > 0:
            # MTP weights are ~1.9 GiB inside total_size
            return total if load_mtp else max(0, total - int(1.9 * (1 << 30)))
    return sum(
        p.stat().st_size
        for p in model_path.glob("*.safetensors")
        if load_vision or "vision" not in p.name
    )


def check_memory_budget(
    required_weight_bytes: int,
    *,
    ram_cache_gb: float = 4.0,
    workspace_gb: float = 2.0,
    available_bytes_override: int | None = None,
) -> dict[str, float]:
    """Refuse to load a model if available unified RAM < required footprint.

    Prevents launching a second 82+ GB model alongside live mlx-serve on 128 GB
    (which would trigger the unrecoverable IOGPU swap-thrashing wedge).
    """
    required_total = int(required_weight_bytes + (ram_cache_gb + workspace_gb) * (1 << 30))
    if available_bytes_override is not None:
        avail = int(available_bytes_override)
    else:
        avail = get_system_memory_info()["available_bytes"]
    report = {
        "available_gb": round(avail / (1 << 30), 2),
        "required_gb": round(required_total / (1 << 30), 2),
        "weights_gb": round(required_weight_bytes / (1 << 30), 2),
    }
    skip = os.environ.get("FE_SKIP_MEM_PREFLIGHT", "0").strip().lower() in ("1", "true", "yes")
    if not skip and avail < required_total:
        raise MemoryError(
            f"Refusing to load model: available memory {report['available_gb']:.2f} GiB "
            f"< required footprint {report['required_gb']:.2f} GiB "
            f"(weights={report['weights_gb']:.2f} GiB + cache={ram_cache_gb:.1f} GiB "
            f"+ workspace={workspace_gb:.1f} GiB). Stop live :11234 via window_down.sh first "
            f"or set FE_SKIP_MEM_PREFLIGHT=1 to override."
        )
    return report


def load_flash_v31_model(
    model_dir: str | Path,
    *,
    flags: EngineFlags | None = None,
    strict: bool = True,
) -> Qwen4ExpModel:
    """Load Flash-V31-map read-only with F_NOCACHE direct reads and memmapped PLE."""
    t0 = time.perf_counter()
    model_path = Path(model_dir)
    flags = flags or EngineFlags.from_env()
    config = Qwen4ExpConfig.from_path(model_path)

    # Pre-flight unified memory guard BEFORE allocating any weight tensors
    est_bytes = estimate_model_weight_bytes(model_path, load_mtp=flags.mtp, load_vision=flags.vision)
    mem_rep = check_memory_budget(est_bytes, ram_cache_gb=flags.ram_cache_gb)
    print(
        f"[loader] memory preflight OK: avail={mem_rep['available_gb']:.2f} GiB "
        f">= req={mem_rep['required_gb']:.2f} GiB",
        flush=True,
    )

    # Wire model + workspace in GPU-resident RAM (up to 96 GiB, safely below OS max_recommended_working_set_size)
    # so macOS VM compressor never pages out Metal buffers between heavy prefill & MTP decode!
    if mx.metal.is_available():
        mx.set_cache_limit(2 << 30)  # 2 GiB reusable decode/prefill workspace
        if hasattr(mx, "set_wired_limit"):
            try:
                max_rec = int(mx.device_info().get("max_recommended_working_set_size", 0))
                if max_rec > 0:
                    mx.set_wired_limit(min(max_rec, 96 << 30))
            except Exception:
                pass

    model = Qwen4ExpModel(config, load_mtp=flags.mtp, flags=flags)
    if flags.vision:
        model.init_vision()

    idx_path = model_path / "model.safetensors.index.json"
    if idx_path.exists():
        with open(idx_path, "r", encoding="utf-8") as f:
            weight_map: dict[str, str] = json.load(f)["weight_map"]
        shard_files = sorted(set(weight_map.values()))
    else:
        shard_files = sorted(p.name for p in model_path.glob("*.safetensors"))
        weight_map = {}

    # 1. Scan safetensors headers ONLY (fast, ~50 ms, zero weight bytes read)
    mapped_shapes: dict[str, tuple[int, ...]] = {}
    shard_key_map: dict[str, list[tuple[str, str]]] = {}
    ple_buf_keys: dict[str, tuple[str, str]] = {}

    for fname in shard_files:
        _, hdr = read_safetensors_header(model_path / fname)
        pairs: list[tuple[str, str]] = []
        for raw_k, meta in hdr.items():
            if raw_k == "__metadata__":
                continue
            mapped = _strip_prefix(raw_k)
            if mapped is None:
                continue
            if mapped.startswith("vision_tower.") and not flags.vision:
                continue
            if mapped.startswith("mtp.") and not flags.mtp:
                continue
            if ".ple.ple_embedding." in mapped:
                ple_buf_keys[mapped] = (fname, raw_k)
                continue
            mapped_shapes[mapped] = tuple(meta["shape"])
            pairs.append((raw_k, mapped))
        if pairs:
            shard_key_map[fname] = pairs

    # 2. Configure exact per-tensor mixed quantization BEFORE loading weights
    _configure_mixed_quant_modules(model, mapped_shapes)

    expected_keys = {k for k, _ in tree_flatten(model.parameters())}
    loaded_keys: set[str] = set()

    # 3. Stream shards sequentially with F_NOCACHE + per-shard eval & clear_cache
    for fname in shard_files:
        pairs = shard_key_map.get(fname, [])
        if not pairs:
            continue
        raw_to_mapped = {
            raw_k: mapped for raw_k, mapped in pairs if mapped in expected_keys
        }
        if not raw_to_mapped:
            continue
        raw_tensors = load_safetensors_nocache(model_path / fname, raw_to_mapped.keys())
        load_list: list[tuple[str, mx.array]] = []
        for raw_k, arr in raw_tensors:
            mapped = raw_to_mapped[raw_k]
            # Keep 1D norm weights in bfloat16 (prevents accidental FP32 promotion)
            if mapped.endswith("norm.weight") or mapped.endswith("layernorm.weight") or ".norm_" in mapped:
                if arr.dtype == mx.float32:
                    arr = arr.astype(mx.bfloat16)
            if mapped == "vision_tower.patch_embed.proj.weight" and getattr(arr, "ndim", 0) == 5:
                arr = arr.reshape(arr.shape[0], -1)
            load_list.append((mapped, arr))
        if load_list:
            model.load_weights(load_list, strict=False)
            loaded_keys.update(k for k, _ in load_list)
            mx.eval([v for _, v in load_list])
            del load_list, raw_tensors
            mx.clear_cache()

    missing = expected_keys - loaded_keys
    if strict and missing:
        raise ValueError(
            f"Missing {len(missing)} model weights, first 10: {sorted(missing)[:10]}"
        )

    # 4. Mount ngram_table.bin read-only via mmap + load exact PLE hash constants
    ple_lyr = model.ple_layer
    if ple_lyr is not None:
        ngram_file = (
            config.ngram_table.file if config.ngram_table is not None else "ngram_table.bin"
        )
        ple_lyr.ngram_table.mount_ngram_bin(model_path / ngram_file)
        if ple_buf_keys:
            buf_vals: dict[str, mx.array] = {}
            by_shard: dict[str, list[tuple[str, str]]] = {}
            for mapped, (fname, raw_k) in ple_buf_keys.items():
                by_shard.setdefault(fname, []).append((raw_k, mapped))
            for fname, items in by_shard.items():
                raw_map = {rk: mk for rk, mk in items}
                for rk, arr in load_safetensors_nocache(model_path / fname, raw_map.keys()):
                    buf_vals[raw_map[rk].split(".")[-1]] = arr
            if {"layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"} <= set(
                buf_vals
            ):
                ple_lyr.ngram_table.hasher.load_checkpoint_buffers(
                    buf_vals["layer_multipliers"],
                    buf_vals["ngram_heads_offsets"],
                    buf_vals["ngram_heads_vocab_sizes"],
                )

    mx.eval(model.parameters())
    model.eval_buffers()
    mx.clear_cache()
    # CRITICAL: model.eval() unlocks native packed Metal gated_delta_kernel!
    model.eval()
    dt = time.perf_counter() - t0
    print(
        f"[loader] loaded {len(loaded_keys)} tensors + mmap PLE in {dt:.1f}s "
        f"(mtp={flags.mtp}, fused={flags.fused_kernels}, vision={flags.vision})",
        flush=True,
    )
    return model


def get_memory_pressure_free_pct() -> int:
    """Return macOS `memory_pressure` system-wide memory free percentage (0..100)."""
    out = subprocess.check_output(["memory_pressure"], text=True, timeout=10)
    m = re.search(r"System-wide memory free percentage:\s*(\d+)%", out)
    if not m:
        raise RuntimeError(f"Could not parse memory_pressure output: {out[:200]}")
    return int(m.group(1))


def load_flash_v31_slice(
    model_dir: str | Path,
    *,
    num_layers: int = 4,
    layer_indices: list[int] | None = None,
    include_lm_head: bool = False,
    load_mtp: bool = False,
    max_resident_gb: float = 8.0,
    min_free_pct: int = 35,
    flags: EngineFlags | None = None,
) -> Qwen4ExpModel:
    """Load a read-only SLICE of Flash-V31-map (`embed_tokens + selected layers + mixer`
    + optional `mtp`) capped strictly under `max_resident_gb` (default 8.0 GB decimal)
    when `memory_pressure` free >= `min_free_pct` (default 35%).

    Used for safe real-weight testing alongside live :11234 without ever loading the full 82.5 GB model.
    """
    t0 = time.perf_counter()
    free_pct = get_memory_pressure_free_pct()
    if free_pct < min_free_pct:
        raise MemoryError(
            f"Refusing slice load: memory_pressure free {free_pct}% < {min_free_pct}% required"
        )

    model_path = Path(model_dir)
    flags = flags or EngineFlags.from_env()
    config = Qwen4ExpConfig.from_path(model_path)
    selected = list(layer_indices) if layer_indices is not None else list(range(num_layers))
    orig_to_slice = {orig_i: new_i for new_i, orig_i in enumerate(selected)}

    # Remap config to selected layers (preserving layer_types and PLE layer position!)
    orig_types = list(config.text_config.layer_types)
    config.text_config.num_hidden_layers = len(selected)
    config.text_config.layer_types = [orig_types[i] for i in selected]
    # Remap 1-indexed ple_layer_ids to new 1-indexed positions
    new_ple_ids = [orig_to_slice[pid - 1] + 1 for pid in config.text_config.ple_layer_ids if (pid - 1) in orig_to_slice]
    config.text_config.ple_layer_ids = new_ple_ids
    if not load_mtp:
        config.text_config.mtp = None
        config.text_config.mtp_num_hidden_layers = 0

    if mx.metal.is_available():
        mx.set_cache_limit(256 << 20)  # 256 MiB cap for tight slice testing

    model = Qwen4ExpModel(config, load_mtp=load_mtp, flags=flags)
    if not include_lm_head:
        mx.random.seed(2026)
        small_head = nn.Linear(config.text_config.hidden_size, 256, bias=False)
        small_head.weight = small_head.weight.astype(mx.bfloat16)
        model.lm_head = small_head

    idx_path = model_path / "model.safetensors.index.json"
    weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    allowed_prefixes = ("embed_tokens.", "hyper_connection_mixer.") + tuple(
        f"layers.{i}." for i in selected
    )
    if include_lm_head:
        allowed_prefixes = allowed_prefixes + ("lm_head.",)
    if load_mtp:
        allowed_prefixes = allowed_prefixes + ("mtp.",)

    def _remap_slice_key(mapped: str) -> str:
        if mapped.startswith("layers."):
            parts = mapped.split(".", 2)
            orig_idx = int(parts[1])
            return f"layers.{orig_to_slice[orig_idx]}.{parts[2]}"
        return mapped

    # Identify ONLY the shards containing our slice keys
    needed_shards: set[str] = set()
    for raw_k, fname in weight_map.items():
        mapped = _strip_prefix(raw_k)
        if mapped is not None and mapped.startswith(allowed_prefixes):
            needed_shards.add(fname)

    mapped_shapes: dict[str, tuple[int, ...]] = {}
    shard_key_map: dict[str, list[tuple[str, str]]] = {}
    ple_buf_keys: dict[str, tuple[str, str]] = {}
    slice_bytes = 0

    for fname in sorted(needed_shards):
        _, hdr = read_safetensors_header(model_path / fname)
        pairs: list[tuple[str, str]] = []
        for raw_k, meta in hdr.items():
            if raw_k == "__metadata__":
                continue
            mapped = _strip_prefix(raw_k)
            if mapped is None or not mapped.startswith(allowed_prefixes):
                continue
            remapped = _remap_slice_key(mapped)
            if ".ple.ple_embedding." in remapped:
                ple_buf_keys[remapped] = (fname, raw_k)
                continue
            b0, b1 = meta["data_offsets"]
            slice_bytes += b1 - b0
            mapped_shapes[remapped] = tuple(meta["shape"])
            pairs.append((raw_k, remapped))
        if pairs:
            shard_key_map[fname] = pairs

    slice_gb_dec = slice_bytes / 1e9
    if slice_gb_dec > max_resident_gb:
        raise MemoryError(
            f"Refusing slice load: {len(selected)}-layer slice (mtp={load_mtp}) is "
            f"{slice_gb_dec:.2f} GB > cap {max_resident_gb:.2f} GB"
        )

    _configure_mixed_quant_modules(model, mapped_shapes)
    expected_keys = {
        k for k, _ in tree_flatten(model.parameters())
        if include_lm_head or not k.startswith("lm_head.")
    }
    loaded_keys: set[str] = set()

    for fname in sorted(shard_key_map):
        raw_to_mapped = {
            rk: mk for rk, mk in shard_key_map[fname] if mk in expected_keys
        }
        if not raw_to_mapped:
            continue
        raw_tensors = load_safetensors_nocache(model_path / fname, raw_to_mapped.keys())
        load_list: list[tuple[str, mx.array]] = []
        for rk, arr in raw_tensors:
            mk = raw_to_mapped[rk]
            if mk.endswith("norm.weight") or mk.endswith("layernorm.weight") or ".norm_" in mk:
                if arr.dtype == mx.float32:
                    arr = arr.astype(mx.bfloat16)
            if mk == "vision_tower.patch_embed.proj.weight" and getattr(arr, "ndim", 0) == 5:
                arr = arr.reshape(arr.shape[0], -1)
            load_list.append((mk, arr))
        if load_list:
            model.load_weights(load_list, strict=False)
            loaded_keys.update(k for k, _ in load_list)
            mx.eval([v for _, v in load_list])
            del load_list, raw_tensors
            mx.clear_cache()

    missing = expected_keys - loaded_keys
    if missing:
        raise ValueError(f"Missing {len(missing)} slice weights: {sorted(missing)[:10]}")

    ple_lyr = model.ple_layer
    if ple_lyr is not None:
        ngram_file = (
            config.ngram_table.file if config.ngram_table is not None else "ngram_table.bin"
        )
        ple_lyr.ngram_table.mount_ngram_bin(model_path / ngram_file)
        if ple_buf_keys:
            buf_vals: dict[str, mx.array] = {}
            by_shard: dict[str, list[tuple[str, str]]] = {}
            for mk, (fn, rk) in ple_buf_keys.items():
                by_shard.setdefault(fn, []).append((rk, mk))
            for fn, items in by_shard.items():
                rm = {rk: mk for rk, mk in items}
                for rk, arr in load_safetensors_nocache(model_path / fn, rm.keys()):
                    buf_vals[rm[rk].split(".")[-1]] = arr
            if {"layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"} <= set(buf_vals):
                ple_lyr.ngram_table.hasher.load_checkpoint_buffers(
                    buf_vals["layer_multipliers"],
                    buf_vals["ngram_heads_offsets"],
                    buf_vals["ngram_heads_vocab_sizes"],
                )

    mx.eval(model.parameters())
    model.eval_buffers()
    mx.clear_cache()
    model.eval()
    dt = time.perf_counter() - t0
    print(
        f"[slice-loader] loaded {len(selected)}-layer Flash-V31-map slice "
        f"(layers={selected}, mtp={load_mtp}, {slice_gb_dec:.2f} GB / {slice_bytes/(1<<30):.2f} GiB, "
        f"{len(loaded_keys)} tensors) in {dt:.1f}s (free_pct={free_pct}%)",
        flush=True,
    )
    return model


def build_tiny_test_model(
    config: Qwen4ExpConfig,
    *,
    seed: int = 123,
    flags: EngineFlags | None = None,
    quantize_mixed: bool = False,
) -> Qwen4ExpModel:
    """Create a deterministic tiny random-weight qwen4_exp model for unit tests."""
    mx.random.seed(seed)
    flags = flags or EngineFlags()
    model = Qwen4ExpModel(config, load_mtp=flags.mtp, flags=flags)

    # Cast float weights to bfloat16 (keeping GDN A_log in float32) to mirror Flash-V31-map
    cast_list: list[tuple[str, mx.array]] = []
    for k, v in tree_flatten(model.parameters()):
        if k.endswith(".A_log"):
            cast_list.append((k, v.astype(mx.float32)))
        elif v.dtype == mx.float32:
            cast_list.append((k, v.astype(mx.bfloat16)))
    if cast_list:
        model.load_weights(cast_list, strict=False)

    if quantize_mixed:
        # Quantize Linear/Embedding layers with 8-bit/4-bit affine to test mixed precision
        def _pred(path: str, mod: nn.Module) -> bool | dict[str, int]:
            if isinstance(mod, nn.Embedding):
                return {"bits": 4, "group_size": 32}
            if isinstance(mod, nn.Linear):
                if mod.weight.shape[0] >= 32 and mod.weight.shape[1] % 32 == 0:
                    return {"bits": 8, "group_size": 32}
            return False

        nn.quantize(model, class_predicate=_pred)

    if model.ple_layer is not None:
        model.ple_layer.ngram_table.init_random_for_test(seed=seed + 1, quantized=True)

    mx.eval(model.parameters())
    model.eval_buffers()
    model.eval()
    return model
