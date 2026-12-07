"""Configuration parser for qwen4_exp (Flash-V31-map) covering every field in config.json."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class QuantConfig:
    bits: int = 4
    group_size: int = 64
    mode: str = "affine"
    calibration: str | None = None


@dataclass
class NgramTableConfig:
    file: str = "ngram_table.bin"
    bits: int = 4
    group_size: int = 32


@dataclass
class MTPConfig:
    hybrid: bool = True
    layer_types: list[str] = field(default_factory=lambda: ["full_attention"])
    mtp_use_hidden_state_from_layer: int | None = None
    num_hidden_layers: int = 1
    rope_theta: float = 10_000_000.0


@dataclass
class RopeParameters:
    mrope_interleaved: bool = True
    mrope_section: list[int] = field(default_factory=lambda: [11, 11, 10])
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0
    rope_type: str = "default"


@dataclass
class Qwen4ExpTextConfig:
    model_type: str = "qwen4_exp_text"
    vocab_size: int = 248320
    hidden_size: int = 2560
    num_hidden_layers: int = 48
    full_attention_interval: int = 4
    layer_types: list[str] = field(default_factory=list)
    # Full attention (QSA)
    num_attention_heads: int = 24
    num_key_value_heads: int = 2
    head_dim: int = 256
    attention_bias: bool = False
    attention_dropout: float = 0.0
    # QSA sparse indexer
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    indexer_head_dim: int = 128
    indexer_kv_heads: int = 1
    indexer_n_heads: int = 4
    # Gated DeltaNet (linear attention)
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 48
    linear_value_head_dim: int = 128
    mamba_ssm_dtype: str = "float32"
    output_gate_type: str = "sigmoid"
    # Hyper-Connections
    hc_count: int = 4
    hc_lowrank: int = 320
    # MoE
    num_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 640
    shared_expert_intermediate_size: int = 640
    hidden_act: str = "silu"
    output_router_logits: bool = False
    router_aux_loss_coef: float = 0.001
    # PLE / N-gram embeddings
    ngram_size: int = 3
    ngram_vocab_size_base: int = 20_000_000
    heads_per_ngram: int = 8
    make_ngram_vocab_size_divisible_by: int = 128
    split_ngram_parts: int = 128
    ple_conv_kernel_size: int = 4
    ple_embed_dim: int = 2560
    ple_layer_ids: list[int] = field(default_factory=lambda: [2])
    seed: int = 1234
    # Norms / RoPE / Tokens
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 262144
    partial_rotary_factor: float = 0.25
    rope_parameters: RopeParameters = field(default_factory=RopeParameters)
    bos_token_id: int = 248044
    eos_token_id: int | list[int] = 248044
    pad_token_id: int | None = None
    dtype: str = "bfloat16"
    initializer_range: float = 0.02
    tie_word_embeddings: bool = False
    use_cache: bool = True
    # MTP
    mtp: MTPConfig | None = field(default_factory=MTPConfig)
    mtp_num_hidden_layers: int = 1
    mtp_use_dedicated_embeddings: bool = False

    def __post_init__(self) -> None:
        if not self.layer_types:
            self.layer_types = [
                "full_attention"
                if (i + 1) % self.full_attention_interval == 0
                else "linear_attention"
                for i in range(self.num_hidden_layers)
            ]

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.rope_parameters.partial_rotary_factor)

    @property
    def rope_theta(self) -> float:
        return float(self.rope_parameters.rope_theta)

    @property
    def full_attention_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "full_attention"]

    @property
    def linear_attention_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "linear_attention"]

    @property
    def ple_layer_idx_0based(self) -> list[int]:
        # config.json ple_layer_ids is 1-indexed (e.g. [2] -> layer 1).
        return [lid - 1 for lid in self.ple_layer_ids]

    @property
    def eos_id(self) -> int:
        if isinstance(self.eos_token_id, list):
            return int(self.eos_token_id[0])
        return int(self.eos_token_id)


@dataclass
class Qwen4ExpConfig:
    architectures: list[str] = field(
        default_factory=lambda: ["Qwen4ExpForConditionalGeneration"]
    )
    model_type: str = "qwen4_exp"
    language_model_only: bool = False
    tie_word_embeddings: bool = False
    image_token_id: int = 248056
    video_token_id: int = 248057
    vision_start_token_id: int = 248053
    vision_end_token_id: int = 248054
    text_config: Qwen4ExpTextConfig = field(default_factory=Qwen4ExpTextConfig)
    quantization: QuantConfig | None = None
    ngram_table: NgramTableConfig | None = None
    vision_config: dict[str, Any] | None = None
    # Whether RMSNorm weights already have +1.0 folded (True for Flash-V31-map).
    rmsnorm_folded_one: bool = True

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Qwen4ExpConfig":
        tc_raw = raw.get("text_config", raw)
        rp_raw = tc_raw.get("rope_parameters", {})
        rope_params = RopeParameters(
            mrope_interleaved=rp_raw.get("mrope_interleaved", True),
            mrope_section=list(rp_raw.get("mrope_section", [11, 11, 10])),
            partial_rotary_factor=float(
                rp_raw.get(
                    "partial_rotary_factor",
                    tc_raw.get("partial_rotary_factor", 0.25),
                )
            ),
            rope_theta=float(rp_raw.get("rope_theta", 10_000_000.0)),
            rope_type=rp_raw.get("rope_type", "default"),
        )
        mtp_raw = tc_raw.get("mtp")
        mtp_cfg = (
            MTPConfig(
                hybrid=bool(mtp_raw.get("hybrid", True)),
                layer_types=list(mtp_raw.get("layer_types", ["full_attention"])),
                mtp_use_hidden_state_from_layer=mtp_raw.get(
                    "mtp_use_hidden_state_from_layer"
                ),
                num_hidden_layers=int(mtp_raw.get("num_hidden_layers", 1)),
                rope_theta=float(mtp_raw.get("rope_theta", rope_params.rope_theta)),
            )
            if mtp_raw is not None
            else None
        )
        tc = Qwen4ExpTextConfig(
            model_type=tc_raw.get("model_type", "qwen4_exp_text"),
            vocab_size=int(tc_raw.get("vocab_size", 248320)),
            hidden_size=int(tc_raw.get("hidden_size", 2560)),
            num_hidden_layers=int(tc_raw.get("num_hidden_layers", 48)),
            full_attention_interval=int(tc_raw.get("full_attention_interval", 4)),
            layer_types=list(tc_raw.get("layer_types", [])),
            num_attention_heads=int(tc_raw.get("num_attention_heads", 24)),
            num_key_value_heads=int(tc_raw.get("num_key_value_heads", 2)),
            head_dim=int(tc_raw.get("head_dim", 256)),
            attention_bias=bool(tc_raw.get("attention_bias", False)),
            attention_dropout=float(tc_raw.get("attention_dropout", 0.0)),
            indexer_budget=int(tc_raw.get("indexer_budget", 2048)),
            indexer_compress_ratio=int(tc_raw.get("indexer_compress_ratio", 4)),
            indexer_head_dim=int(tc_raw.get("indexer_head_dim", 128)),
            indexer_kv_heads=int(tc_raw.get("indexer_kv_heads", 1)),
            indexer_n_heads=int(tc_raw.get("indexer_n_heads", 4)),
            linear_conv_kernel_dim=int(tc_raw.get("linear_conv_kernel_dim", 4)),
            linear_key_head_dim=int(tc_raw.get("linear_key_head_dim", 128)),
            linear_num_key_heads=int(tc_raw.get("linear_num_key_heads", 16)),
            linear_num_value_heads=int(tc_raw.get("linear_num_value_heads", 48)),
            linear_value_head_dim=int(tc_raw.get("linear_value_head_dim", 128)),
            mamba_ssm_dtype=tc_raw.get("mamba_ssm_dtype", "float32"),
            output_gate_type=tc_raw.get("output_gate_type", "sigmoid"),
            hc_count=int(tc_raw.get("hc_count", 4)),
            hc_lowrank=int(tc_raw.get("hc_lowrank", 320)),
            num_experts=int(tc_raw.get("num_experts", 512)),
            num_experts_per_tok=int(tc_raw.get("num_experts_per_tok", 10)),
            moe_intermediate_size=int(tc_raw.get("moe_intermediate_size", 640)),
            shared_expert_intermediate_size=int(
                tc_raw.get("shared_expert_intermediate_size", 640)
            ),
            hidden_act=tc_raw.get("hidden_act", "silu"),
            output_router_logits=bool(tc_raw.get("output_router_logits", False)),
            router_aux_loss_coef=float(tc_raw.get("router_aux_loss_coef", 0.001)),
            ngram_size=int(tc_raw.get("ngram_size", 3)),
            ngram_vocab_size_base=int(tc_raw.get("ngram_vocab_size_base", 20_000_000)),
            heads_per_ngram=int(tc_raw.get("heads_per_ngram", 8)),
            make_ngram_vocab_size_divisible_by=int(
                tc_raw.get("make_ngram_vocab_size_divisible_by", 128)
            ),
            split_ngram_parts=int(tc_raw.get("split_ngram_parts", 128)),
            ple_conv_kernel_size=int(tc_raw.get("ple_conv_kernel_size", 4)),
            ple_embed_dim=int(tc_raw.get("ple_embed_dim", tc_raw.get("hidden_size", 2560))),
            ple_layer_ids=list(tc_raw.get("ple_layer_ids", [2])),
            seed=int(tc_raw.get("seed", 1234)),
            rms_norm_eps=float(tc_raw.get("rms_norm_eps", 1e-6)),
            max_position_embeddings=int(tc_raw.get("max_position_embeddings", 262144)),
            partial_rotary_factor=float(tc_raw.get("partial_rotary_factor", 0.25)),
            rope_parameters=rope_params,
            bos_token_id=int(tc_raw.get("bos_token_id", 248044)),
            eos_token_id=tc_raw.get("eos_token_id", 248044),
            pad_token_id=tc_raw.get("pad_token_id"),
            dtype=tc_raw.get("dtype", "bfloat16"),
            initializer_range=float(tc_raw.get("initializer_range", 0.02)),
            tie_word_embeddings=bool(tc_raw.get("tie_word_embeddings", False)),
            use_cache=bool(tc_raw.get("use_cache", True)),
            mtp=mtp_cfg,
            mtp_num_hidden_layers=int(tc_raw.get("mtp_num_hidden_layers", 1)),
            mtp_use_dedicated_embeddings=bool(
                tc_raw.get("mtp_use_dedicated_embeddings", False)
            ),
        )
        q_raw = raw.get("quantization") or raw.get("quantization_config")
        quant = (
            QuantConfig(
                bits=int(q_raw.get("bits", 4)),
                group_size=int(q_raw.get("group_size", 64)),
                mode=q_raw.get("mode", "affine"),
                calibration=q_raw.get("calibration"),
            )
            if q_raw is not None
            else None
        )
        ng_raw = raw.get("ngram_table")
        ngram_tbl = (
            NgramTableConfig(
                file=ng_raw.get("file", "ngram_table.bin"),
                bits=int(ng_raw.get("bits", 4)),
                group_size=int(ng_raw.get("group_size", 32)),
            )
            if ng_raw is not None
            else None
        )
        return cls(
            architectures=list(
                raw.get("architectures", ["Qwen4ExpForConditionalGeneration"])
            ),
            model_type=raw.get("model_type", "qwen4_exp"),
            language_model_only=bool(raw.get("language_model_only", False)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            image_token_id=int(raw.get("image_token_id", 248056)),
            video_token_id=int(raw.get("video_token_id", 248057)),
            vision_start_token_id=int(raw.get("vision_start_token_id", 248053)),
            vision_end_token_id=int(raw.get("vision_end_token_id", 248054)),
            text_config=tc,
            quantization=quant,
            ngram_table=ngram_tbl,
            vision_config=raw.get("vision_config"),
            rmsnorm_folded_one=True,
        )

    @classmethod
    def from_path(cls, model_dir: str | Path) -> "Qwen4ExpConfig":
        cfg_path = Path(model_dir) / "config.json"
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return cls.from_dict(raw)


def tiny_qwen4_config(
    *,
    num_layers: int = 4,
    hidden_size: int = 128,
    vocab_size: int = 256,
    indexer_budget: int = 16,
    indexer_compress_ratio: int = 4,
    include_mtp: bool = True,
) -> Qwen4ExpConfig:
    """Tiny random-weight config with identical architecture to Flash-V31-map for unit tests."""
    tc = Qwen4ExpTextConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        full_attention_interval=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        indexer_budget=indexer_budget,
        indexer_compress_ratio=indexer_compress_ratio,
        indexer_head_dim=32,
        indexer_kv_heads=1,
        indexer_n_heads=2,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=6,
        linear_value_head_dim=32,
        hc_count=4,
        hc_lowrank=32,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        ngram_size=3,
        ngram_vocab_size_base=64,
        heads_per_ngram=2,  # 4 heads total -> 128 // 4 = 32 dims/head
        make_ngram_vocab_size_divisible_by=16,
        ple_conv_kernel_size=4,
        ple_embed_dim=hidden_size,
        ple_layer_ids=[2],  # 1-indexed -> 0-based layer 1
        rms_norm_eps=1e-6,
        max_position_embeddings=2048,
        partial_rotary_factor=0.25,
        rope_parameters=RopeParameters(
            mrope_interleaved=True,
            mrope_section=[2, 1, 1],
            partial_rotary_factor=0.25,
            rope_theta=10_000.0,
        ),
        bos_token_id=2,
        eos_token_id=2,
        mtp=MTPConfig(num_hidden_layers=1, rope_theta=10_000.0) if include_mtp else None,
        mtp_num_hidden_layers=1 if include_mtp else 0,
    )
    return Qwen4ExpConfig(
        text_config=tc,
        quantization=None,
        ngram_table=None,
        rmsnorm_folded_one=True,
    )
