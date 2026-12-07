"""throttlelm: Mac MLX inference engine for Flash-V31-map (qwen4_exp)."""

from __future__ import annotations

import os
from dataclasses import dataclass

__version__ = "0.2.0"


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() not in ("0", "false", "no", "off", "")


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    if val is None or not val.strip():
        return default
    return int(val.strip())


def _env_float(name: str, default: float) -> float:
    val = os.environ.get(name)
    if val is None or not val.strip():
        return default
    return float(val.strip())


@dataclass
class EngineFlags:
    """Runtime feature flags read from FE_* environment variables."""

    batch: bool = True
    prefix_cache: bool = True
    ssd_cache: bool = True
    chunked_prefill: bool = True
    priority: bool = True
    fused_kernels: bool = True
    fastpath_b1: bool = True
    mtp: bool = False
    mtp_depth: int = 4
    mtp_coarse_head: bool = True
    mtp_adaptive_depth: bool = True
    pld: bool = False
    pld_draft_len: int = 5
    pld_key_len: int = 3
    spec_gate: bool = True
    kv_bits: int = 8
    kv_group_size: int = 64
    prefill_chunk: int = 2048
    block_size: int = 256
    checkpoint_stride: int = 2048
    short_prompt_threshold: int = 512
    ram_cache_gb: float = 4.0
    ssd_cache_gb: float = 16.0
    ssd_cache_dir: str = "cache_ssd"
    max_batch_size: int = 8
    vision: bool = False

    @classmethod
    def from_env(cls) -> "EngineFlags":
        block_size = _env_int("FE_BLOCK_SIZE", 256)
        prefill_chunk = _env_int("FE_PREFILL_CHUNK", 2048)
        checkpoint_stride = _env_int("FE_CHECKPOINT_STRIDE", 2048)
        return cls(
            batch=_env_bool("FE_BATCH", True),
            prefix_cache=_env_bool("FE_PREFIX_CACHE", True),
            ssd_cache=_env_bool("FE_SSD_CACHE", True),
            chunked_prefill=_env_bool("FE_CHUNKED_PREFILL", True),
            priority=_env_bool("FE_PRIORITY", True),
            fused_kernels=_env_bool("FE_FUSED_KERNELS", True),
            fastpath_b1=_env_bool("FE_FASTPATH_B1", True),
            mtp=_env_bool("FE_MTP", False),
            mtp_depth=_env_int("FE_MTP_DEPTH", 4),
            mtp_coarse_head=_env_bool("FE_MTP_COARSE_HEAD", True),
            mtp_adaptive_depth=_env_bool("FE_MTP_ADAPTIVE_DEPTH", True),
            pld=_env_bool("FE_PLD", False),
            pld_draft_len=_env_int("FE_PLD_DRAFT_LEN", 5),
            pld_key_len=_env_int("FE_PLD_KEY_LEN", 3),
            spec_gate=_env_bool("FE_SPEC_GATE", True),
            kv_bits=_env_int("FE_KV_BITS", 8),
            kv_group_size=_env_int("FE_KV_GROUP_SIZE", 64),
            prefill_chunk=prefill_chunk,
            block_size=block_size,
            checkpoint_stride=checkpoint_stride,
            short_prompt_threshold=_env_int("FE_SHORT_PROMPT_THRESHOLD", 512),
            ram_cache_gb=_env_float("FE_RAM_CACHE_GB", 4.0),
            ssd_cache_gb=_env_float("FE_SSD_CACHE_GB", 16.0),
            ssd_cache_dir=os.environ.get("FE_SSD_CACHE_DIR", "cache_ssd"),
            max_batch_size=_env_int("FE_MAX_BATCH_SIZE", 8),
            vision=_env_bool("FE_VISION", False),
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "FE_BATCH": self.batch,
            "FE_PREFIX_CACHE": self.prefix_cache,
            "FE_SSD_CACHE": self.ssd_cache,
            "FE_CHUNKED_PREFILL": self.chunked_prefill,
            "FE_PRIORITY": self.priority,
            "FE_FUSED_KERNELS": self.fused_kernels,
            "FE_FASTPATH_B1": self.fastpath_b1,
            "FE_MTP": self.mtp,
            "FE_MTP_DEPTH": self.mtp_depth,
            "FE_MTP_COARSE_HEAD": self.mtp_coarse_head,
            "FE_MTP_ADAPTIVE_DEPTH": self.mtp_adaptive_depth,
            "FE_PLD": self.pld,
            "FE_PLD_DRAFT_LEN": self.pld_draft_len,
            "FE_PLD_KEY_LEN": self.pld_key_len,
            "FE_SPEC_GATE": self.spec_gate,
            "FE_KV_BITS": self.kv_bits,
            "FE_KV_GROUP_SIZE": self.kv_group_size,
            "FE_PREFILL_CHUNK": self.prefill_chunk,
            "FE_BLOCK_SIZE": self.block_size,
            "FE_CHECKPOINT_STRIDE": self.checkpoint_stride,
            "FE_SHORT_PROMPT_THRESHOLD": self.short_prompt_threshold,
            "FE_RAM_CACHE_GB": self.ram_cache_gb,
            "FE_SSD_CACHE_GB": self.ssd_cache_gb,
            "FE_SSD_CACHE_DIR": self.ssd_cache_dir,
            "FE_MAX_BATCH_SIZE": self.max_batch_size,
            "FE_VISION": self.vision,
        }
