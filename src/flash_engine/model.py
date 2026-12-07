"""Exact qwen4_exp (Flash-V31-map) model implementation in MLX.

Supports:
- Single-request prefill / chunked prefill `[1, S]` with `RequestCache`
- Continuous batched decode `[N, 1]` across N independent `RequestCache` slots
- Per-tensor mixed precision (QuantizedLinear, QuantizedEmbedding, QuantizedSwitchLinear)
- Zero-copy mmap PLE n-gram table with hoisted CPU hashing
- Native Metal packed gated_delta_kernel + compiled HC4/MoE ops gated by `FE_FUSED_KERNELS`
- Real 4-stream Qwen4 MTP head with zero-weight-read rollback hooks
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn

from flash_engine import EngineFlags
from flash_engine.config import Qwen4ExpConfig, Qwen4ExpTextConfig
from flash_engine.kernels import (
    compiled_group_rmsnorm,
    compiled_hc_down_silu,
    compiled_hc_inj_scale,
    compiled_hc_mix,
    compiled_hc_write,
    compiled_moe_combine,
    compiled_moe_route,
    compiled_mul_sigmoid,
    compiled_rmsnorm_gated_sigmoid,
    compiled_rmsnorm_gated_silu,
    compiled_swiglu_split,
    fused_hc_write_group_norm,
    fused_moe_router_topk,
    fused_moe_unsort_weighted_sum,
    gated_delta_update,
    gated_delta_update_capture_seq,
    normalize_qk,
)
from flash_engine.fast_kernels import (
    fused_gdn_decode_k1,
    fused_gdn_norm_gate,
    fused_gdn_replay_k1s,
    fused_gdn_verify_k1s,
    fused_hc_decode2,
    fused_moe_decode_rows,
    fused_vqmm_8b,
    get_sig_table,
)


def _verify_qlinear(mod: nn.Module, x: mx.array, *, verify_vqmm: bool) -> mx.array:
    """Use row-invariant 8-bit `fe_vqmm_8b` ONLY on `2 <= B*S <= 8` verify rounds so
    verify logits bit-match S=1 stock `qmv` with ZERO overhead on plain S=1 or batched B>=2!"""
    if verify_vqmm and isinstance(mod, nn.QuantizedLinear) and mod.bits == 8:
        nrows = x.shape[0] * x.shape[1]
        if 2 <= nrows <= 8:
            res = fused_vqmm_8b(
                x, mod.weight, mod.scales, mod.biases, group_size=mod.group_size, bits=8
            )
            if res is not None:
                return res
    return mod(x)
from flash_engine.kv_cache import GDNLayerState, PLELayerState, QSALayerState, RequestCache
from flash_engine.ple import MmapNgramTable
from flash_engine import sparse_attn


def _keep_last(x: mx.array, n: int) -> mx.array:
    return mx.contiguous(x[:, -n:])


def _apply_partial_rope_positions(
    x: mx.array,
    positions: mx.array,
    rotary_dim: int,
    inv_freq: mx.array,
) -> mx.array:
    """Apply non-traditional partial RoPE at arbitrary positions in f32 (single cast to x.dtype),
    matching mlx_fast_rope / qsaPooledRopeComposed."""
    angles = positions.astype(mx.float32)[..., None] * inv_freq  # [..., rotary_dim // 2]
    cos = mx.cos(angles)
    sin = mx.sin(angles)
    if x.ndim == 4:
        if cos.ndim == 2:
            cos = cos[None, None, :, :]
            sin = sin[None, None, :, :]
        else:
            cos = cos[:, None, :, :]
            sin = sin[:, None, :, :]
    elif x.ndim == 3 and cos.ndim == 2:
        cos = cos[None, :, :]
        sin = sin[None, :, :]
    half = rotary_dim // 2
    x1 = x[..., :half].astype(mx.float32)
    x2 = x[..., half:rotary_dim].astype(mx.float32)
    rot = mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).astype(x.dtype)
    if rotary_dim < x.shape[-1]:
        return mx.concatenate([rot, x[..., rotary_dim:]], axis=-1)
    return rot


class RMSNorm(nn.Module):
    """RMSNorm (optional grouped per-stream norm). Weight already holds folded `1 + w`."""

    def __init__(self, dim: int, *, group_size: int | None = None, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((dim,), dtype=mx.bfloat16)
        self.eps = eps
        self.group_size = group_size

    def __call__(self, x: mx.array, *, fused: bool = True) -> mx.array:
        if self.group_size is None:
            return mx.fast.rms_norm(x, self.weight, eps=self.eps)
        if fused:
            return compiled_group_rmsnorm(x, self.weight, self.group_size, self.eps)
        shape = x.shape
        y = x.reshape(*shape[:-1], -1, self.group_size)
        y = mx.fast.rms_norm(y, None, eps=self.eps).reshape(shape)
        return y * self.weight


class RMSNormGated(nn.Module):
    def __init__(self, dim: int, *, activation: str = "sigmoid", eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((dim,), dtype=mx.bfloat16)
        self.eps = eps
        self.activation = activation

    def __call__(self, x: mx.array, gate: mx.array, *, fused: bool = True) -> mx.array:
        if fused:
            if self.activation == "sigmoid":
                return compiled_rmsnorm_gated_sigmoid(x, self.weight, gate, self.eps)
            return compiled_rmsnorm_gated_silu(x, self.weight, gate, self.eps)
        act = mx.sigmoid if self.activation == "sigmoid" else nn.silu
        out = mx.fast.rms_norm(x, self.weight, eps=self.eps)
        return out * act(gate)


class SwitchLinear(nn.Module):
    """Dense expert linear `[num_experts, output_dims, input_dims]` using `mx.gather_mm`."""

    def __init__(self, input_dims: int, output_dims: int, num_experts: int):
        super().__init__()
        scale = math.sqrt(1.0 / input_dims)
        self.weight = mx.random.uniform(
            low=-scale,
            high=scale,
            shape=(num_experts, output_dims, input_dims),
            dtype=mx.bfloat16,
        )

    def __call__(
        self, x: mx.array, indices: mx.array, sorted_indices: bool = False
    ) -> mx.array:
        return mx.gather_mm(
            x,
            self.weight.swapaxes(-1, -2),
            rhs_indices=indices,
            sorted_indices=sorted_indices,
        )


class QuantizedSwitchLinear(nn.Module):
    """Mixed-precision affine quantized expert linear using `mx.gather_qmm`."""

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        num_experts: int,
        *,
        bits: int = 4,
        group_size: int = 64,
        mode: str = "affine",
    ):
        super().__init__()
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.num_experts = num_experts
        self.bits = bits
        self.group_size = group_size
        self.mode = mode
        w_cols = (input_dims * bits) // 32
        s_cols = input_dims // group_size
        self.weight = mx.zeros((num_experts, output_dims, w_cols), dtype=mx.uint32)
        self.scales = mx.ones((num_experts, output_dims, s_cols), dtype=mx.bfloat16)
        self.biases = mx.zeros((num_experts, output_dims, s_cols), dtype=mx.bfloat16)
        self._one_expert_views: tuple[mx.array, mx.array, mx.array] | None = None

    def get_one_expert_views(self) -> tuple[mx.array, mx.array, mx.array]:
        """Zero-copy 1-expert slice views `[1, out, ...]` pointing to the full expert bank base.
        Prevents MLX Metal command-buffer billing from forcing per-layer commits on 419 MB banks."""
        if self._one_expert_views is None:
            v = (self.weight[0:1], self.scales[0:1], self.biases[0:1])
            mx.eval(*v)
            self._one_expert_views = v
        return self._one_expert_views

    def __call__(
        self, x: mx.array, indices: mx.array, sorted_indices: bool = False
    ) -> mx.array:
        return mx.gather_qmm(
            x,
            self.weight,
            self.scales,
            self.biases,
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            sorted_indices=sorted_indices,
        )


class SwitchGLU(nn.Module):
    """Routed SwiGLU MoE over `num_experts` with automatic sorting for large batches."""

    def __init__(self, input_dims: int, hidden_dims: int, num_experts: int):
        super().__init__()
        self.gate_proj: SwitchLinear | QuantizedSwitchLinear = SwitchLinear(
            input_dims, hidden_dims, num_experts
        )
        self.up_proj: SwitchLinear | QuantizedSwitchLinear = SwitchLinear(
            input_dims, hidden_dims, num_experts
        )
        self.down_proj: SwitchLinear | QuantizedSwitchLinear = SwitchLinear(
            hidden_dims, input_dims, num_experts
        )

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        # x: [B, S, D], indices: [B, S, K] -> returns [B, S, K, D]
        x_exp = mx.expand_dims(x, (-2, -3))  # [B, S, 1, 1, D]
        # Avoid 2x argsort + gather overhead on small decode/verify widths (B*S <= 8)
        do_sort = (x.shape[0] * x.shape[1] >= 9) or (indices.size >= 96)
        if do_sort:
            flat_idx = indices.reshape(-1)
            order = mx.argsort(flat_idx)
            inv_order = mx.argsort(order)
            sorted_idx = flat_idx[order]
            k = indices.shape[-1]
            # Gather inputs in expert-sorted order so weights are read once per expert!
            x_flat = x.reshape(-1, 1, x.shape[-1])  # [N, 1, D]
            x_sorted = x_flat[order // k]           # [N*K, 1, D]
            g = self.gate_proj(x_sorted, sorted_idx, sorted_indices=True)
            u = self.up_proj(x_sorted, sorted_idx, sorted_indices=True)
            h = nn.silu(g) * u
            out_sorted = self.down_proj(h, sorted_idx, sorted_indices=True)
            out_flat = out_sorted[inv_order].squeeze(-2)  # [N*K, D]
            return out_flat.reshape(*indices.shape, x.shape[-1])

        g = self.gate_proj(x_exp, indices, sorted_indices=False)
        u = self.up_proj(x_exp, indices, sorted_indices=False)
        h = nn.silu(g) * u
        out = self.down_proj(h, indices, sorted_indices=False)
        return out.squeeze(-2)

    def forward_weighted(
        self, x: mx.array, indices: mx.array, weights: mx.array, *, fused: bool = True
    ) -> mx.array:
        """Compute routed expert weighted sum `[B, S, D]`. On sorted prefill/verify (`S > 1`),
        fuses unsort gather + weighted sum in one Metal kernel (eliminates 105 MB/layer `out_flat` copy)."""
        do_sort = (x.shape[0] * x.shape[1] > 1) or (indices.size >= 64)
        if do_sort and fused:
            flat_idx = indices.reshape(-1)
            order = mx.argsort(flat_idx)
            inv_order = mx.argsort(order)
            sorted_idx = flat_idx[order]
            k = indices.shape[-1]
            x_flat = x.reshape(-1, 1, x.shape[-1])
            x_sorted = x_flat[order // k]
            g = self.gate_proj(x_sorted, sorted_idx, sorted_indices=True)
            u = self.up_proj(x_sorted, sorted_idx, sorted_indices=True)
            h = nn.silu(g) * u
            out_sorted = self.down_proj(h, sorted_idx, sorted_indices=True)
            return fused_moe_unsort_weighted_sum(out_sorted, inv_order, weights)
        routed = self(x, indices)
        return (routed * weights[..., None]).sum(axis=-2)


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate_proj: nn.Module = nn.Linear(dim, hidden, bias=False)
        self.up_proj: nn.Module = nn.Linear(dim, hidden, bias=False)
        self.down_proj: nn.Module = nn.Linear(hidden, dim, bias=False)
        self._fused_gu: tuple[mx.array, mx.array, mx.array, int, int] | None = None

    def _get_fused_gu(self) -> tuple[mx.array, mx.array, mx.array, int, int] | None:
        if self._fused_gu is not None:
            return self._fused_gu
        if not (
            isinstance(self.gate_proj, nn.QuantizedLinear)
            and isinstance(self.up_proj, nn.QuantizedLinear)
            and self.gate_proj.bits == self.up_proj.bits
            and self.gate_proj.group_size == self.up_proj.group_size
        ):
            return None
        w = mx.concatenate([self.gate_proj.weight, self.up_proj.weight], axis=0)
        s = mx.concatenate([self.gate_proj.scales, self.up_proj.scales], axis=0)
        b = mx.concatenate([self.gate_proj.biases, self.up_proj.biases], axis=0)
        mx.eval(w, s, b)
        self._fused_gu = (w, s, b, self.gate_proj.group_size, self.gate_proj.bits)
        return self._fused_gu

    def __call__(
        self,
        x: mx.array,
        *,
        fused: bool = True,
        fastpath: bool = False,
        save_verify_state: bool = False,
    ) -> mx.array:
        nrows = x.shape[0] * x.shape[1]
        verify_vqmm = bool(fused and fastpath and save_verify_state and 2 <= nrows <= 8)
        if fused and (nrows == 1 or verify_vqmm):
            fgu = self._get_fused_gu()
            if fgu is not None:
                w, sc, bi, gs, bits = fgu
                gu = (
                    fused_vqmm_8b(x, w, sc, bi, group_size=gs, bits=bits)
                    if (verify_vqmm and bits == 8)
                    else (
                        mx.quantized_matmul(
                            x, w, scales=sc, biases=bi, transpose=True, group_size=gs, bits=bits, mode="affine"
                        )
                        if nrows == 1
                        else None
                    )
                )
                if gu is not None:
                    h_act = compiled_swiglu_split(gu)
                    use_vq_down = verify_vqmm or (
                        fused
                        and fastpath
                        and nrows == 1
                        and isinstance(self.down_proj, nn.QuantizedLinear)
                        and self.down_proj.bits == 8
                        and h_act.shape[-1] % 256 != 0
                    )
                    if use_vq_down and isinstance(self.down_proj, nn.QuantizedLinear) and self.down_proj.bits == 8:
                        res_d = fused_vqmm_8b(
                            h_act,
                            self.down_proj.weight,
                            self.down_proj.scales,
                            self.down_proj.biases,
                            group_size=self.down_proj.group_size,
                            bits=8,
                        )
                        if res_d is not None:
                            return res_d
                    return self.down_proj(h_act)
        return _verify_qlinear(
            self.down_proj,
            nn.silu(_verify_qlinear(self.gate_proj, x, verify_vqmm=verify_vqmm))
            * _verify_qlinear(self.up_proj, x, verify_vqmm=verify_vqmm),
            verify_vqmm=verify_vqmm,
        )


class SparseMoeBlock(nn.Module):
    def __init__(self, cfg: Qwen4ExpTextConfig):
        super().__init__()
        self.top_k = cfg.num_experts_per_tok
        self.gate: nn.Module = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
        self.switch_mlp = SwitchGLU(
            cfg.hidden_size, cfg.moe_intermediate_size, cfg.num_experts
        )
        self.shared_expert = MLP(cfg.hidden_size, cfg.shared_expert_intermediate_size)
        self.shared_expert_gate: nn.Module = nn.Linear(cfg.hidden_size, 1, bias=False)

    def __call__(
        self,
        x: mx.array,
        *,
        fused: bool = True,
        fastpath: bool = False,
        save_verify_state: bool = False,
    ) -> mx.array:
        # Exact match of mlx-serve sdk/blocks/moe/routing.zig:15-58:
        # keep router logits in bf16, full-512 softmax(precise=True) -> bf16 top-k norm & sum!
        nrows = x.shape[0] * x.shape[1]
        verify_vqmm = bool(fused and fastpath and save_verify_state and 2 <= nrows <= 8)
        logits = _verify_qlinear(self.gate, x, verify_vqmm=verify_vqmm)
        if fused:
            idx, w = fused_moe_router_topk(logits, self.top_k)
            B, S = x.shape[0], x.shape[1]
            nrows = B * S
            # Fused MoE wins on B=1 (S=1..8 solo & verify) and B=2 (2-bot 57.8 tok/s);
            # for B >= 3 batched decode (D4 4-bot), sorted SwitchGLU wins (>= 74 tok/s)!
            use_fused_moe = fastpath and ((B == 1 and 1 <= S <= 8) or (S == 1 and 1 <= B <= 2))
            if use_fused_moe:
                sw = self.switch_mlp
                gp, up, dp = sw.gate_proj, sw.up_proj, sw.down_proj
                if (
                    isinstance(gp, QuantizedSwitchLinear)
                    and isinstance(up, QuantizedSwitchLinear)
                    and isinstance(dp, QuantizedSwitchLinear)
                    and gp.bits == up.bits
                    and gp.group_size == up.group_size
                    and gp.bits in (4, 5, 8)
                    and dp.bits in (4, 5, 8)
                ):
                    sh_out = self.shared_expert(
                        x, fused=True, fastpath=True, save_verify_state=save_verify_state
                    )
                    if verify_vqmm and B == 1 and S > 1:
                        glog = mx.concatenate(
                            [self.shared_expert_gate(x[:, t : t + 1, :]) for t in range(S)],
                            axis=1,
                        )
                    else:
                        glog = self.shared_expert_gate(x)
                    gw_v, gs_v, gb_v = gp.get_one_expert_views()
                    uw_v, us_v, ub_v = up.get_one_expert_views()
                    dw_v, ds_v, db_v = dp.get_one_expert_views()
                    fast_out = fused_moe_decode_rows(
                        x,
                        idx,
                        w,
                        gw=gw_v,
                        gs_arr=gs_v,
                        gb=gb_v,
                        uw=uw_v,
                        us_arr=us_v,
                        ub=ub_v,
                        dw=dw_v,
                        ds_arr=ds_v,
                        db=db_v,
                        gu_bits=gp.bits,
                        gu_gs=gp.group_size,
                        d_bits=dp.bits,
                        d_gs=dp.group_size,
                        inter=gp.output_dims,
                        hidden=gp.input_dims,
                        sdown=sh_out,
                        glog=glog,
                    )
                    if fast_out is not None:
                        return fast_out
            if nrows >= 256 or (S == 1 and B >= 3):
                routed_sum = self.switch_mlp.forward_weighted(x, idx, w, fused=True)
                sh_out = self.shared_expert(x, fused=True)
                return routed_sum + mx.sigmoid(self.shared_expert_gate(x)) * sh_out
            routed = self.switch_mlp(x, idx)
            return compiled_moe_combine(
                routed, w, self.shared_expert_gate(x), self.shared_expert(x, fused=True)
            )
        idx = mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., : self.top_k]
        probs = mx.softmax(logits, axis=-1, precise=True)
        top_w = mx.take_along_axis(probs, idx, axis=-1)
        w = top_w / top_w.sum(axis=-1, keepdims=True)
        out = (self.switch_mlp(x, idx) * w[..., None]).sum(axis=-2)
        return out + mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(
            x, fused=False
        )


class GatedResidual(nn.Module):
    """4-stream Hyper-Connections matching `hc.zig` with separate `block_inject_weight`."""

    def __init__(self, cfg: Qwen4ExpTextConfig, *, use_combine: bool = True):
        super().__init__()
        self.hc = cfg.hc_count
        self.d = cfg.hidden_size
        self.lowrank = cfg.hc_lowrank
        self.use_combine = use_combine
        hc_dim = self.hc * self.d
        self.hc_norm = RMSNorm(hc_dim, group_size=self.d, eps=cfg.rms_norm_eps)
        self.input_mix_weight_down: nn.Module = nn.Linear(
            hc_dim, self.lowrank, bias=False
        )
        self.input_mix_weight_up: nn.Module = nn.Linear(
            self.lowrank, hc_dim, bias=False
        )
        if use_combine:
            self.block_inject_weight: nn.Module | None = nn.Linear(
                hc_dim, self.hc, bias=False
            )
        else:
            self.block_inject_weight = None
        self._hc2_params: tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array | None, int, int] | None = None
        self._hc2_checked: bool = False

    def _get_hc2_params(
        self,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array | None, int, int] | None:
        if self._hc2_checked:
            return self._hc2_params
        self._hc2_checked = True
        dm = self.input_mix_weight_down
        um = self.input_mix_weight_up
        if not (
            isinstance(dm, nn.QuantizedLinear)
            and isinstance(um, nn.QuantizedLinear)
            and dm.bits == um.bits == 8
            and dm.group_size == um.group_size
            and self.hc == 4
            and self.d % 256 == 0
            and self.lowrank % 64 == 0
        ):
            return None
        inv_hc = mx.array(1.0 / self.hc, dtype=dm.scales.dtype)
        dw_s = dm.scales * inv_hc
        dw_b = dm.biases * inv_hc
        iw_t: mx.array | None = None
        if self.use_combine:
            im = self.block_inject_weight
            if not isinstance(im, nn.Linear):
                return None
            iw_t = mx.contiguous((im.weight * inv_hc).T)
            mx.eval(dw_s, dw_b, iw_t)
        else:
            mx.eval(dw_s, dw_b)
        self._hc2_params = (
            dm.weight,
            dw_s,
            dw_b,
            um.weight,
            um.scales,
            um.biases,
            iw_t,
            dm.bits,
            dm.group_size,
        )
        return self._hc2_params

    def read_fast(
        self,
        hyper: mx.array,
        *,
        pending_out: mx.array | None = None,
        pending_inj: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None, mx.array] | None:
        params = self._get_hc2_params()
        if params is None:
            return None
        dw_q, dw_s, dw_b, uw_q, uw_s, uw_b, iw_t, bits, gs = params
        return fused_hc_decode2(
            hyper,
            self.hc_norm.weight,
            dw_q,
            dw_s,
            dw_b,
            uw_q,
            uw_s,
            uw_b,
            iw_t,
            eps=self.hc_norm.eps,
            hc=self.hc,
            d=self.d,
            lowrank=self.lowrank,
            bits=bits,
            group_size=gs,
            pending_out=pending_out,
            pending_inj=pending_inj,
        )

    def from_normed(
        self, normed: mx.array, *, fused: bool = True
    ) -> mx.array | tuple[mx.array, mx.array]:
        down = self.input_mix_weight_down(normed)
        if fused:
            w_in = compiled_hc_down_silu(down, self.hc)
            w_up = self.input_mix_weight_up(w_in)
            mixed = compiled_hc_mix(normed, w_up, self.hc, self.d)
            if not self.use_combine:
                return mixed
            assert self.block_inject_weight is not None
            raw_inj = self.block_inject_weight(normed)
            inj = compiled_hc_inj_scale(raw_inj, self.hc)
            return mixed, inj

        w_in = nn.silu(down / self.hc)
        w_up = mx.sigmoid(self.input_mix_weight_up(w_in)).reshape(
            *normed.shape[:-1], self.hc, self.d
        )
        mixed = (w_up * normed.reshape(*normed.shape[:-1], self.hc, self.d)).mean(axis=-2)
        if not self.use_combine:
            return mixed
        assert self.block_inject_weight is not None
        inj = 2.0 * mx.sigmoid(self.block_inject_weight(normed) / self.hc)
        return mixed, inj

    def __call__(
        self, hyper: mx.array, *, fused: bool = True
    ) -> mx.array | tuple[mx.array, mx.array]:
        normed = self.hc_norm(hyper, fused=fused)
        return self.from_normed(normed, fused=fused)


def hc_write(hyper: mx.array, x: mx.array, inject: mx.array, *, fused: bool = True) -> mx.array:
    if fused:
        return compiled_hc_write(hyper, x, inject)
    return hyper + (x[..., None, :] * inject[..., None]).reshape(*x.shape[:-1], -1)


class PLELayer(nn.Module):
    """Per-Layer N-gram Embedding injection at layer 1 (`ple_layer_ids=[2]`)."""

    def __init__(
        self,
        cfg: Qwen4ExpTextConfig,
        *,
        ple_layer_index: int = 0,
        bits: int = 4,
        group_size: int = 32,
    ):
        super().__init__()
        self.d = cfg.hidden_size
        self.hc = cfg.hc_count
        hc_dim = self.d * self.hc
        self.ngram_table = MmapNgramTable(
            cfg, ple_layer_index=ple_layer_index, bits=bits, group_size=group_size
        )
        k = cfg.ple_conv_kernel_size
        dilation = cfg.ngram_size
        self.dilation = dilation
        self.short_conv_state_len = (k - 1) * dilation

        self.key_proj: nn.Module = nn.Linear(cfg.ple_embed_dim, hc_dim, bias=False)
        self.value_proj: nn.Module = nn.Linear(cfg.ple_embed_dim, self.d, bias=False)
        self.norm_key = RMSNorm(hc_dim, group_size=self.d, eps=cfg.rms_norm_eps)
        self.norm_query = RMSNorm(hc_dim, group_size=self.d, eps=cfg.rms_norm_eps)
        self.norm_conv = RMSNorm(hc_dim, group_size=self.d, eps=cfg.rms_norm_eps)
        self.conv1d = nn.Conv1d(
            hc_dim,
            hc_dim,
            kernel_size=k,
            groups=hc_dim,
            dilation=dilation,
            bias=False,
        )
        self._conv_w_t: mx.array | None = None

    def _get_conv_w_t(self) -> mx.array:
        if self._conv_w_t is None:
            # [hc_dim, K, 1] -> [1, K, hc_dim]
            self._conv_w_t = mx.contiguous(self.conv1d.weight.squeeze(-1).T)[None, :, :]
        return self._conv_w_t

    def __call__(
        self,
        hidden: mx.array,
        ple_emb: mx.array,
        ple_states: list[PLELayerState] | None,
        *,
        fused: bool = True,
        save_verify_state: bool = False,
        merged_conv_holder: list[mx.array | None] | None = None,
    ) -> mx.array:
        B, S, hc_dim = hidden.shape
        verify_vqmm = bool(fused and save_verify_state and B == 1 and 2 <= S <= 8)
        key = self.norm_key(_verify_qlinear(self.key_proj, ple_emb, verify_vqmm=verify_vqmm), fused=fused).reshape(
            B, S, self.hc, self.d
        )
        value = _verify_qlinear(self.value_proj, ple_emb, verify_vqmm=verify_vqmm)  # [B, S, d]
        query = self.norm_query(hidden, fused=fused).reshape(B, S, self.hc, self.d)

        # Keep scalar constants in activation dtype (matching ple.zig:440-469)
        inv_sqrt_d = mx.array(1.0 / math.sqrt(self.d), dtype=hidden.dtype)
        eps_floor = mx.array(1e-6, dtype=hidden.dtype)
        gate = (key * query).sum(axis=-1, keepdims=True) * inv_sqrt_d
        gate = mx.sqrt(mx.maximum(mx.abs(gate), eps_floor)) * mx.sign(gate)
        gated = (mx.sigmoid(gate) * value[:, :, None, :]).reshape(B, S, hc_dim)
        gvn = self.norm_conv(gated, fused=fused)

        n_state = self.short_conv_state_len
        if merged_conv_holder is not None and merged_conv_holder[0] is not None:
            conv_state = merged_conv_holder[0]
        elif ple_states is not None:
            prev_list = [
                st.conv_state
                if st.conv_state is not None
                else mx.zeros((1, n_state, hc_dim), dtype=hidden.dtype)
                for st in ple_states
            ]
            conv_state = prev_list[0] if B == 1 else mx.concatenate(prev_list, axis=0)
        else:
            conv_state = mx.zeros((B, n_state, hc_dim), dtype=hidden.dtype)

        full = mx.concatenate([conv_state, gvn], axis=1)
        if fused and (S == 1 or verify_vqmm):
            # Accumulate conv dot in f32, cast to bf16 FIRST, then apply silu in bf16 (matches mlx-serve)
            w_t = self._get_conv_w_t().astype(mx.float32)
            if S == 1:
                taps = full[:, :: self.dilation, :].astype(mx.float32)  # [B, K, hc_dim]
                conv_raw = (taps * w_t).sum(axis=1, keepdims=True).astype(hidden.dtype)
            else:
                parts = [
                    (full[:, t : t + n_state + 1 : self.dilation, :].astype(mx.float32) * w_t)
                    .sum(axis=1, keepdims=True)
                    .astype(hidden.dtype)
                    for t in range(S)
                ]
                conv_raw = mx.concatenate(parts, axis=1)
            conv_out = nn.silu(conv_raw)
        else:
            conv_out = nn.silu(self.conv1d(full))

        if merged_conv_holder is not None:
            merged_conv_holder[0] = _keep_last(full, n_state)
        elif ple_states is not None:
            new_state = _keep_last(full, n_state)
            if B == 1:
                ple_states[0].conv_state = new_state
                if save_verify_state:
                    ple_states[0].verify_full_conv = full
            else:
                for i, st in enumerate(ple_states):
                    st.conv_state = mx.contiguous(new_state[i : i + 1])

        return gated + conv_out


class GatedDeltaNet(nn.Module):
    """Gated DeltaNet layer supporting both single-request `[1, S]` and batched `[N, 1]`."""

    def __init__(self, cfg: Qwen4ExpTextConfig):
        super().__init__()
        self.n_k = cfg.linear_num_key_heads
        self.n_v = cfg.linear_num_value_heads
        self.dk = cfg.linear_key_head_dim
        self.dv = cfg.linear_value_head_dim
        self.key_dim = self.dk * self.n_k
        self.value_dim = self.dv * self.n_v
        self.conv_kernel_size = cfg.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        d = cfg.hidden_size

        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=0,
        )
        self.in_proj_qkv: nn.Module = nn.Linear(d, self.conv_dim, bias=False)
        self.in_proj_z: nn.Module = nn.Linear(d, self.value_dim, bias=False)
        self.in_proj_b: nn.Module = nn.Linear(d, self.n_v, bias=False)
        self.in_proj_a: nn.Module = nn.Linear(d, self.n_v, bias=False)
        self.dt_bias = mx.ones((self.n_v,), dtype=mx.bfloat16)
        self.A_log = mx.zeros((self.n_v,), dtype=mx.float32)
        self.norm = RMSNormGated(
            self.dv, activation=cfg.output_gate_type or "sigmoid", eps=cfg.rms_norm_eps
        )
        self.out_proj: nn.Module = nn.Linear(self.value_dim, d, bias=False)
        self._fused_in_proj: tuple[mx.array, mx.array, mx.array, int, int] | None = None
        self._conv_w_t: mx.array | None = None
        self._conv_w_flat: mx.array | None = None

    def _get_conv_w_t(self) -> mx.array:
        if self._conv_w_t is None:
            # [conv_dim, K, 1] -> [1, K, conv_dim]
            self._conv_w_t = mx.contiguous(self.conv1d.weight.squeeze(-1).T)[None, :, :]
        return self._conv_w_t

    def _get_conv_w_flat(self) -> mx.array:
        if self._conv_w_flat is None:
            self._conv_w_flat = mx.contiguous(self.conv1d.weight.squeeze(-1))
            mx.eval(self._conv_w_flat)
        return self._conv_w_flat

    def _get_fused_in_proj(self) -> tuple[mx.array, mx.array, mx.array, int, int] | None:
        if self._fused_in_proj is not None:
            return self._fused_in_proj
        projs = (self.in_proj_qkv, self.in_proj_z, self.in_proj_a, self.in_proj_b)
        if not all(isinstance(p, nn.QuantizedLinear) for p in projs):
            return None
        bits0 = projs[0].bits
        gs0 = projs[0].group_size
        if not all(p.bits == bits0 and p.group_size == gs0 for p in projs):
            return None
        w = mx.concatenate([p.weight for p in projs], axis=0)
        s = mx.concatenate([p.scales for p in projs], axis=0)
        b = mx.concatenate([p.biases for p in projs], axis=0)
        mx.eval(w, s, b)
        self._fused_in_proj = (w, s, b, gs0, bits0)
        return self._fused_in_proj

    def __call__(
        self,
        x: mx.array,
        gdn_states: list[GDNLayerState] | None,
        *,
        fused: bool = True,
        fastpath: bool = False,
        save_verify_state: bool = False,
        merged_gdn: list[mx.array | None] | None = None,
    ) -> mx.array:
        B, S, _ = x.shape
        nrows = B * S
        verify_vqmm = bool(fused and fastpath and save_verify_state and 2 <= nrows <= 8)
        if fused and (nrows == 1 or verify_vqmm):
            fp = self._get_fused_in_proj()
            if fp is not None:
                w, sc, bi, gs, bits = fp
                all_proj = (
                    fused_vqmm_8b(x, w, sc, bi, group_size=gs, bits=bits)
                    if (verify_vqmm and bits == 8)
                    else (
                        mx.quantized_matmul(
                            x, w, scales=sc, biases=bi, transpose=True, group_size=gs, bits=bits, mode="affine"
                        )
                        if nrows == 1
                        else None
                    )
                )
                if all_proj is not None:
                    s1 = self.conv_dim
                    s2 = s1 + self.value_dim
                    s3 = s2 + self.n_v
                    mixed_qkv = all_proj[..., :s1]
                    z = all_proj[..., s1:s2].reshape(B, S, self.n_v, self.dv)
                    a = all_proj[..., s2:s3]
                    b = all_proj[..., s3:]
                else:
                    mixed_qkv = _verify_qlinear(self.in_proj_qkv, x, verify_vqmm=verify_vqmm)
                    z = _verify_qlinear(self.in_proj_z, x, verify_vqmm=verify_vqmm).reshape(B, S, self.n_v, self.dv)
                    a = _verify_qlinear(self.in_proj_a, x, verify_vqmm=verify_vqmm)
                    b = _verify_qlinear(self.in_proj_b, x, verify_vqmm=verify_vqmm)
            else:
                mixed_qkv = _verify_qlinear(self.in_proj_qkv, x, verify_vqmm=verify_vqmm)
                z = _verify_qlinear(self.in_proj_z, x, verify_vqmm=verify_vqmm).reshape(B, S, self.n_v, self.dv)
                a = _verify_qlinear(self.in_proj_a, x, verify_vqmm=verify_vqmm)
                b = _verify_qlinear(self.in_proj_b, x, verify_vqmm=verify_vqmm)
        else:
            mixed_qkv = self.in_proj_qkv(x)
            z = self.in_proj_z(x).reshape(B, S, self.n_v, self.dv)
            a = self.in_proj_a(x)
            b = self.in_proj_b(x)

        n_conv = self.conv_kernel_size - 1
        if merged_gdn is not None:
            conv_state = merged_gdn[0]
            prev_ssm = merged_gdn[1]
            if conv_state is None:
                conv_state = mx.zeros((B, n_conv, self.conv_dim), dtype=x.dtype)
        elif gdn_states is not None:
            conv_list = [
                st.conv_state
                if st.conv_state is not None
                else mx.zeros((1, n_conv, self.conv_dim), dtype=x.dtype)
                for st in gdn_states
            ]
            conv_state = conv_list[0] if B == 1 else mx.concatenate(conv_list, axis=0)
            ssm_list = [
                st.ssm_state
                if st.ssm_state is not None
                else mx.zeros((1, self.n_v, self.dv, self.dk), dtype=mx.float32)
                for st in gdn_states
            ]
            prev_ssm = ssm_list[0] if B == 1 else mx.concatenate(ssm_list, axis=0)
        else:
            conv_state = mx.zeros((B, n_conv, self.conv_dim), dtype=x.dtype)
            prev_ssm = None

        # Fast-path fused Metal GDN (S=1 K1 & S=2..8 K1S verify: 2 dispatches instead of ~18,
        # bit-identical per-token simd_sum reduction across S=1 and S=2..8!)
        if (
            fused
            and fastpath
            and B == 1
            and merged_gdn is None
            and not self.training
            and self.dk == 128
            and self.dv == 128
            and self.conv_kernel_size == 4
        ):
            ssm_in = (
                prev_ssm
                if prev_ssm is not None
                else mx.zeros((1, self.n_v, self.dv, self.dk), dtype=mx.float32)
            )
            conv_w_flat = self._get_conv_w_flat()
            if S == 1 and not save_verify_state:
                k1_res = fused_gdn_decode_k1(
                    mixed_qkv,
                    a,
                    b,
                    conv_state,
                    ssm_in,
                    conv_w_flat,
                    self.A_log,
                    self.dt_bias,
                    hk=self.n_k,
                    hv=self.n_v,
                    dk=self.dk,
                    dv=self.dv,
                )
                if k1_res is not None:
                    y_k1, new_conv_k1, new_ssm_k1 = k1_res
                    if gdn_states is not None:
                        gdn_states[0].conv_state = new_conv_k1
                        gdn_states[0].ssm_state = new_ssm_k1
                    ng_out = fused_gdn_norm_gate(y_k1, z, self.norm.weight, self.norm.eps)
                    if ng_out is None:
                        ng_out = self.norm(y_k1, gate=z, fused=True).reshape(B, S, -1)
                    return self.out_proj(ng_out)
            elif 2 <= S <= 8 and save_verify_state and gdn_states is not None:
                k1s_res = fused_gdn_verify_k1s(
                    mixed_qkv,
                    a,
                    b,
                    conv_state,
                    ssm_in,
                    conv_w_flat,
                    self.A_log,
                    self.dt_bias,
                    hk=self.n_k,
                    hv=self.n_v,
                    dk=self.dk,
                    dv=self.dv,
                )
                if k1s_res is not None:
                    y_k1s, new_conv_k1s, conv_in_k1s, new_ssm_k1s = k1s_res
                    gdn_states[0].conv_state = new_conv_k1s
                    gdn_states[0].ssm_state = new_ssm_k1s
                    # Zero-memory verify stash (~3.5 MB total across 36L vs 566 MB state_seq!)
                    gdn_states[0].verify_stash = (
                        "replay_k1s",
                        ssm_in,
                        conv_state,
                        conv_in_k1s,
                        mixed_qkv,
                        a,
                        b,
                    )
                    ng_out = fused_gdn_norm_gate(y_k1s, z, self.norm.weight, self.norm.eps)
                    if ng_out is None:
                        ng_out = self.norm(y_k1s, gate=z, fused=True).reshape(B, S, -1)
                    return _verify_qlinear(self.out_proj, ng_out, verify_vqmm=verify_vqmm)

        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        if fused and S == 1:
            # Accumulate conv dot in f32, cast to bf16 FIRST, then apply silu in bf16 (matches mlx-serve)
            conv_raw = (
                conv_input.astype(mx.float32) * self._get_conv_w_t().astype(mx.float32)
            ).sum(axis=1, keepdims=True).astype(x.dtype)
            conv_out = nn.silu(conv_raw)
        else:
            conv_out = nn.silu(self.conv1d(conv_input))

        q, k, v = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
        q = q.reshape(B, S, self.n_k, self.dk)
        k = k.reshape(B, S, self.n_k, self.dk)
        v = v.reshape(B, S, self.n_v, self.dv)
        q, k = normalize_qk(q, k, inv_scale=self.dk**-0.5, eps=1e-6)

        if save_verify_state and gdn_states is not None and B == 1:
            out, new_ssm, state_seq = gated_delta_update_capture_seq(
                q,
                k,
                v,
                a=a,
                b=b,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                state=prev_ssm,
                use_kernel=fused and (not self.training),
            )
            if state_seq is not None:
                # O(1) zero-compute slice rollback stash!
                gdn_states[0].verify_stash = ("seq", conv_input, state_seq)
            else:
                gdn_states[0].verify_stash = ("replay", prev_ssm, conv_input, q, k, v, a, b)
        else:
            out, new_ssm = gated_delta_update(
                q,
                k,
                v,
                a=a,
                b=b,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                state=prev_ssm,
                mask=None,
                use_kernel=fused and (not self.training),
            )

        if merged_gdn is not None:
            merged_gdn[0] = _keep_last(conv_input, n_conv)
            merged_gdn[1] = new_ssm
        elif gdn_states is not None:
            new_conv = _keep_last(conv_input, n_conv)
            if B == 1:
                gdn_states[0].conv_state = new_conv
                gdn_states[0].ssm_state = new_ssm
            else:
                for i, st in enumerate(gdn_states):
                    st.conv_state = mx.contiguous(new_conv[i : i + 1])
                    st.ssm_state = mx.contiguous(new_ssm[i : i + 1])

        y = self.norm(out, gate=z, fused=fused).reshape(B, S, -1)
        return _verify_qlinear(self.out_proj, y, verify_vqmm=verify_vqmm)

    def rollback_verify(
        self, st: GDNLayerState, n_keep: int, *, fused: bool = True
    ) -> None:
        assert st.verify_stash is not None
        n_conv = self.conv_kernel_size - 1
        kind = st.verify_stash[0]
        if kind == "replay_k1s":
            _, prev_ssm, prev_conv, conv_in, mixed_qkv, a, b = st.verify_stash
            st.conv_state = mx.contiguous(conv_in[:, n_keep : n_keep + n_conv])
            new_ssm = fused_gdn_replay_k1s(
                mx.contiguous(mixed_qkv[:, :n_keep]),
                mx.contiguous(a[:, :n_keep]),
                mx.contiguous(b[:, :n_keep]),
                prev_conv,
                prev_ssm,
                self._get_conv_w_flat(),
                self.A_log,
                self.dt_bias,
                hk=self.n_k,
                hv=self.n_v,
                dk=self.dk,
                dv=self.dv,
            )
            assert new_ssm is not None
            st.ssm_state = new_ssm
            st.verify_stash = None
            return
        if kind == "seq":
            _, conv_input, state_seq = st.verify_stash
            st.conv_state = mx.contiguous(conv_input[:, n_keep : n_keep + n_conv])
            # Zero-compute rollback: slice exact captured intermediate state!
            st.ssm_state = mx.contiguous(state_seq[n_keep - 1])
            st.verify_stash = None
            return
        _, prev_ssm, conv_input, q, k, v, a, b = st.verify_stash
        st.conv_state = mx.contiguous(conv_input[:, n_keep : n_keep + n_conv])
        _, new_ssm = gated_delta_update(
            q[:, :n_keep],
            k[:, :n_keep],
            v[:, :n_keep],
            a=a[:, :n_keep],
            b=b[:, :n_keep],
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            state=prev_ssm,
            mask=None,
            use_kernel=fused and (not self.training),
        )
        st.ssm_state = new_ssm
        st.verify_stash = None


class QSAIndexer(nn.Module):
    """Exact QSA sparse block indexer matching `qsa/indexer.zig`."""

    def __init__(self, cfg: Qwen4ExpTextConfig, *, rope_theta: float | None = None):
        super().__init__()
        self.n_heads = cfg.indexer_n_heads
        self.kv_heads = cfg.indexer_kv_heads
        self.head_dim = cfg.indexer_head_dim
        self.token_budget = cfg.indexer_budget
        self.compress_ratio = cfg.indexer_compress_ratio
        self.block_topk = self.token_budget // self.compress_ratio
        self.rotary_dim = cfg.rotary_dim
        self.rope_theta = rope_theta if rope_theta is not None else cfg.rope_theta
        self._inv_freq = 1.0 / (
            self.rope_theta
            ** (mx.arange(0, self.rotary_dim, 2, dtype=mx.float32) / self.rotary_dim)
        )

        self.index_qk_proj: nn.Module = nn.Linear(
            cfg.hidden_size,
            (self.n_heads + self.kv_heads) * self.head_dim,
            bias=False,
        )
        self.q_layernorm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_layernorm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def update_slot_and_select(
        self,
        qk_slot: mx.array,
        qsa_state: QSALayerState,
        pos_start: int,
        *,
        pos_base: int = 0,
        fused: bool = True,
        save_verify_state: bool = False,
    ) -> tuple[mx.array, mx.array] | None:
        """Update one slot's indexer state with `qk_slot [1, S, (n+1)*hd]` and return
        `(tok_indices [1, S, M], valid_mask [1, S, M])` or `None` if dense causal applies.

        Exact match of `qsa/indexer.zig`:
        - Complete 4-token blocks: `f32 mean -> bf16 -> k_layernorm -> partial RoPE at block-start position`.
        - Early exit when `kv_len <= token_budget + compress_ratio - 1`.
        - Past threshold: `scores = sum_h relu(q_h @ pooled^T)` in fp32, top `block_topk`
          complete blocks with `blk * r + (r - 1) <= q_cache_pos`, plus query's own tail block.
        """
        _, S, _ = qk_slot.shape
        r = self.compress_ratio
        split = self.n_heads * self.head_dim
        q_raw = qk_slot[..., :split].reshape(1, S, self.n_heads, self.head_dim)
        k_raw = qk_slot[..., split:].reshape(1, S, self.head_dim)

        # Concatenate unpooled tail from previous calls + new raw keys
        if qsa_state.raw_tail is not None and qsa_state.raw_tail.shape[1] > 0:
            cat_k = mx.concatenate([qsa_state.raw_tail, k_raw], axis=1)
        else:
            cat_k = k_raw

        if save_verify_state:
            qsa_state.verify_cat_k = cat_k
            qsa_state.verify_prev_offset = pos_start

        total_new_raw = cat_k.shape[1]
        n_complete_new = total_new_raw // r
        rem = total_new_raw % r

        if n_complete_new > 0:
            start_blk = qsa_state.n_pooled
            kb4 = cat_k[:, : n_complete_new * r, :].reshape(
                1, n_complete_new, r, self.head_dim
            )
            pooled = kb4.astype(mx.float32).mean(axis=2).astype(k_raw.dtype)
            pooled = self.k_layernorm(pooled, fused=fused)
            blk_positions = pos_base + (mx.arange(start_blk, start_blk + n_complete_new) * r)
            pooled = _apply_partial_rope_positions(
                pooled, blk_positions, self.rotary_dim, self._inv_freq
            )
            qsa_state.append_pooled(pooled)

        if rem > 0:
            qsa_state.raw_tail = mx.contiguous(cat_k[:, n_complete_new * r :, :])
        else:
            qsa_state.raw_tail = None

        kv_len = qsa_state.offset  # already updated by Attention.update_and_fetch_kv
        if kv_len <= self.token_budget + r - 1:
            return None

        block_keys = qsa_state.get_pooled()  # [1, n_blocks, hd]
        assert block_keys is not None
        n_blocks = block_keys.shape[1]

        q_norm = self.q_layernorm(q_raw, fused=fused).transpose(0, 2, 1, 3)  # [1, H_idx, S, hd]
        q_roped = mx.fast.rope(
            q_norm,
            self.rotary_dim,
            traditional=False,
            base=self.rope_theta,
            scale=1.0,
            offset=pos_base + pos_start,
        ).astype(mx.float32)

        # scores: [1, S, n_blocks]
        # sum_{h} relu(q[1, H, S, D] @ K[1, 1, D, n_blocks])
        k_f32 = block_keys[:, None, :, :].astype(mx.float32).swapaxes(-1, -2)
        scores = mx.maximum(q_roped @ k_f32, 0.0).sum(axis=1)  # [1, S, n_blocks]

        # Complete block `b` is visible for query cache-position `p = pos_start + s` iff b*r + r - 1 <= p
        # i.e. b < (p + 1) // r
        q_cache_pos = pos_start + mx.arange(S)  # [S]
        n_complete_vis = (q_cache_pos + 1) // r  # [S]
        cols = mx.arange(n_blocks)[None, None, :]  # [1, 1, n_blocks]
        vis_mask = cols < n_complete_vis[None, :, None]
        # Deterministic tie-breaker favoring lower block index (matches mlx-serve select.zig:25-27)
        tie_bias = cols.astype(mx.float32) * 1e-7
        scores_masked = mx.where(vis_mask, scores - tie_bias, mx.array(-mx.inf, dtype=mx.float32))

        k_sel = min(self.block_topk, n_blocks)
        top_ids = mx.argpartition(-scores_masked, k_sel - 1, axis=-1)[..., :k_sel]
        top_scores = mx.take_along_axis(scores_masked, top_ids, axis=-1)

        # Always include each query's own partial/current block `q_cache_pos // r`
        cur_blk = (q_cache_pos // r)[None, :, None]  # [1, S, 1]
        all_blks = mx.concatenate([top_ids, cur_blk], axis=-1)  # [1, S, k_sel+1]
        picked_blk = mx.concatenate(
            [top_scores > -mx.inf, mx.ones((1, S, 1), dtype=mx.bool_)], axis=-1
        )
        tok = (all_blks[..., None] * r + mx.arange(r)).reshape(1, S, -1)
        valid = mx.repeat(picked_blk, r, axis=-1) & (tok <= q_cache_pos[None, :, None])
        return mx.minimum(tok, kv_len - 1), valid


def _selection_to_mask(tok: mx.array, valid: mx.array, kv_len: int) -> mx.array:
    """Build bool mask [1, 1, S, kv_len] for prefill with sparse selection."""
    _, S, _ = tok.shape
    tok_safe = mx.where(valid, tok, kv_len)
    keep = mx.zeros((1, S, kv_len + 1), dtype=mx.bool_)
    return mx.put_along_axis(keep, tok_safe, mx.array(True), axis=-1)[:, None, :, :kv_len]


class Attention(nn.Module):
    """QSA Full Attention supporting single prefill `[1, S]` and continuous batched decode `[N, 1]`."""

    def __init__(self, cfg: Qwen4ExpTextConfig, *, rope_theta: float | None = None):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim**-0.5
        self.rotary_dim = cfg.rotary_dim
        self.rope_theta = rope_theta if rope_theta is not None else cfg.rope_theta
        self._inv_freq = 1.0 / (
            self.rope_theta
            ** (mx.arange(0, self.rotary_dim, 2, dtype=mx.float32) / self.rotary_dim)
        )
        d = cfg.hidden_size
        self.q_proj: nn.Module = nn.Linear(d, self.n_heads * self.head_dim * 2, bias=False)
        self.k_proj: nn.Module = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj: nn.Module = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj: nn.Module = nn.Linear(self.n_heads * self.head_dim, d, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.indexer = QSAIndexer(cfg, rope_theta=self.rope_theta)
        self._fused_qkvi: tuple[mx.array, mx.array, mx.array, int, int] | None = None

    def _get_fused_qkvi(self) -> tuple[mx.array, mx.array, mx.array, int, int] | None:
        if self._fused_qkvi is not None:
            return self._fused_qkvi
        projs = (self.q_proj, self.k_proj, self.v_proj, self.indexer.index_qk_proj)
        if not all(isinstance(p, nn.QuantizedLinear) for p in projs):
            return None
        b0, g0 = projs[0].bits, projs[0].group_size
        if not all(p.bits == b0 and p.group_size == g0 for p in projs):
            return None
        w = mx.concatenate([p.weight for p in projs], axis=0)
        s = mx.concatenate([p.scales for p in projs], axis=0)
        b = mx.concatenate([p.biases for p in projs], axis=0)
        mx.eval(w, s, b)
        self._fused_qkvi = (w, s, b, g0, b0)
        return self._fused_qkvi

    def _sparse_decode_sdpa(
        self,
        q: mx.array,
        k_all: mx.array,
        v_all: mx.array,
        tok: mx.array,
        valid: mx.array,
    ) -> mx.array:
        """Fast sparse gather SDPA for S == 1 decode: gathers only <=2052 selected KV rows."""
        # q: [1, H, 1, D], k_all/v_all: [1, Hkv, kv_len, D], tok/valid: [1, 1, M]
        idx = tok[0, 0]  # [M]
        k_sel = mx.take(k_all, idx, axis=2)  # [1, Hkv, M, D]
        v_sel = mx.take(v_all, idx, axis=2)  # [1, Hkv, M, D]
        return mx.fast.scaled_dot_product_attention(
            q, k_sel, v_sel, scale=self.scale, mask=valid[:, None, :, :]
        )

    def _single_slot_sdpa(
        self,
        q_i: mx.array,
        k_i: mx.array,
        v_i: mx.array,
        idx_qk_i: mx.array,
        qsa_state: QSALayerState | None,
        pos_base: int,
        fused: bool,
        save_verify_state: bool = False,
    ) -> mx.array:
        S = q_i.shape[2]
        offset = qsa_state.offset if qsa_state is not None else 0
        # Exact match of mlx-serve trunk/attn.zig:214-276: native mlx.fast.rope (f32 cos/sin -> bf16)
        q_i = mx.fast.rope(
            q_i,
            self.rotary_dim,
            traditional=False,
            base=self.rope_theta,
            scale=1.0,
            offset=pos_base + offset,
        )
        k_i = mx.fast.rope(
            k_i,
            self.rotary_dim,
            traditional=False,
            base=self.rope_theta,
            scale=1.0,
            offset=pos_base + offset,
        )

        if qsa_state is not None:
            k_full, v_full = qsa_state.update_and_fetch_kv(k_i, v_i)
            selection = self.indexer.update_slot_and_select(
                idx_qk_i,
                qsa_state,
                offset,
                pos_base=pos_base,
                fused=fused,
                save_verify_state=save_verify_state,
            )
            kv_len = qsa_state.offset
        else:
            k_full, v_full = k_i, v_i
            selection = None
            kv_len = S

        if selection is not None:
            tok, valid = selection
            if S == 1:
                return self._sparse_decode_sdpa(q_i, k_full, v_full, tok, valid)
            if 2 <= S <= 8 and save_verify_state:
                # Exact S=1 sdpa_vector parity per verify token (0/12800 drift vs sequential S=1!)
                parts = [
                    self._sparse_decode_sdpa(
                        q_i[:, :, t : t + 1, :],
                        k_full,
                        v_full,
                        tok[:, t : t + 1, :],
                        valid[:, t : t + 1, :],
                    )
                    for t in range(S)
                ]
                return mx.concatenate(parts, axis=2)
            # Fused Metal sparse prefill (O(2052) instead of O(kv_len) dense bool mask!)
            if fused and not self.training:
                idx = mx.where(valid, tok, -1).squeeze(0)
                sp_out = sparse_attn.indexed_attention(
                    q_i.squeeze(0), k_full.squeeze(0), v_full.squeeze(0), idx, self.scale
                )
                if sp_out is not None:
                    return sp_out[None]
            mask = _selection_to_mask(tok, valid, kv_len)
            return mx.fast.scaled_dot_product_attention(
                q_i, k_full, v_full, scale=self.scale, mask=mask
            )
        if 2 <= S <= 8 and save_verify_state:
            # Exact S=1 sdpa_vector per verify token: eliminates 9,411/12,800 steel_attention drift!
            parts = [
                mx.fast.scaled_dot_product_attention(
                    q_i[:, :, t : t + 1, :],
                    k_full[:, :, : offset + t + 1, :],
                    v_full[:, :, : offset + t + 1, :],
                    scale=self.scale,
                    mask=None,
                )
                for t in range(S)
            ]
            return mx.concatenate(parts, axis=2)
        mask = "causal" if S > 1 else None
        return mx.fast.scaled_dot_product_attention(
            q_i, k_full, v_full, scale=self.scale, mask=mask
        )

    def __call__(
        self,
        x: mx.array,
        qsa_states: list[QSALayerState] | None,
        *,
        pos_bases: Sequence[int] | None = None,
        fused: bool = True,
        fastpath: bool = False,
        save_verify_state: bool = False,
    ) -> mx.array:
        B, S, _ = x.shape
        nrows = B * S
        verify_vqmm = bool(fused and fastpath and save_verify_state and 2 <= nrows <= 8)
        # Match mlx-serve trunk/attn.zig:88 rowGroupServes(B*S <= 1):
        # row-joined q|k|v|idx uses stock qmv at B*S==1 and row-invariant fe_vqmm_8b on S=2..8 verify!
        if fused and (nrows == 1 or verify_vqmm):
            fp = self._get_fused_qkvi()
            if fp is not None:
                w, sc, bi, gs, bits = fp
                all_proj = (
                    fused_vqmm_8b(x, w, sc, bi, group_size=gs, bits=bits)
                    if (verify_vqmm and bits == 8)
                    else (
                        mx.quantized_matmul(
                            x, w, scales=sc, biases=bi, transpose=True, group_size=gs, bits=bits, mode="affine"
                        )
                        if nrows == 1
                        else None
                    )
                )
                if all_proj is not None:
                    q_dim = self.n_heads * self.head_dim * 2
                    kv_dim = self.n_kv_heads * self.head_dim
                    q_raw = all_proj[..., :q_dim]
                    k_raw = all_proj[..., q_dim : q_dim + kv_dim]
                    v_raw = all_proj[..., q_dim + kv_dim : q_dim + 2 * kv_dim]
                    idx_qk = all_proj[..., q_dim + 2 * kv_dim :]
                else:
                    q_raw = _verify_qlinear(self.q_proj, x, verify_vqmm=verify_vqmm)
                    k_raw = _verify_qlinear(self.k_proj, x, verify_vqmm=verify_vqmm)
                    v_raw = _verify_qlinear(self.v_proj, x, verify_vqmm=verify_vqmm)
                    idx_qk = _verify_qlinear(self.indexer.index_qk_proj, x, verify_vqmm=verify_vqmm)
            else:
                q_raw = _verify_qlinear(self.q_proj, x, verify_vqmm=verify_vqmm)
                k_raw = _verify_qlinear(self.k_proj, x, verify_vqmm=verify_vqmm)
                v_raw = _verify_qlinear(self.v_proj, x, verify_vqmm=verify_vqmm)
                idx_qk = _verify_qlinear(self.indexer.index_qk_proj, x, verify_vqmm=verify_vqmm)
        else:
            q_raw = self.q_proj(x)
            k_raw = self.k_proj(x)
            v_raw = self.v_proj(x)
            idx_qk = self.indexer.index_qk_proj(x)

        q, gate = mx.split(q_raw.reshape(B, S, self.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(B, S, -1)
        q = self.q_norm(q, fused=fused).transpose(0, 2, 1, 3)  # [B, H, S, D]
        k = self.k_norm(
            k_raw.reshape(B, S, self.n_kv_heads, self.head_dim), fused=fused
        ).transpose(0, 2, 1, 3)
        v = v_raw.reshape(B, S, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        if B == 1:
            pb = pos_bases[0] if pos_bases is not None else 0
            st = qsa_states[0] if qsa_states is not None else None
            attn_out = self._single_slot_sdpa(
                q, k, v, idx_qk, st, pb, fused, save_verify_state=save_verify_state
            )
        else:
            assert qsa_states is not None and len(qsa_states) == B
            slot_outs = []
            for i in range(B):
                pb = pos_bases[i] if pos_bases is not None else 0
                slot_outs.append(
                    self._single_slot_sdpa(
                        q[i : i + 1],
                        k[i : i + 1],
                        v[i : i + 1],
                        idx_qk[i : i + 1],
                        qsa_states[i],
                        pb,
                        fused,
                    )
                )
            attn_out = mx.concatenate(slot_outs, axis=0)

        out = attn_out.transpose(0, 2, 1, 3).reshape(B, S, -1)
        gated_out = compiled_mul_sigmoid(out, gate) if fused else (out * mx.sigmoid(gate))
        return _verify_qlinear(self.o_proj, gated_out, verify_vqmm=verify_vqmm)


class DecoderLayer(nn.Module):
    def __init__(
        self,
        cfg: Qwen4ExpTextConfig,
        *,
        layer_idx: int,
        layer_type: str | None = None,
        rope_theta: float | None = None,
        ple_bits: int = 4,
        ple_group_size: int = 32,
        enable_ple: bool = True,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = layer_type or cfg.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn: GatedDeltaNet | None = GatedDeltaNet(cfg)
            self.self_attn: Attention | None = None
        else:
            self.linear_attn = None
            self.self_attn = Attention(cfg, rope_theta=rope_theta)
        self.mlp = SparseMoeBlock(cfg)
        self.attn_hyper_connection = GatedResidual(cfg, use_combine=True)
        self.mlp_hyper_connection = GatedResidual(cfg, use_combine=True)
        if enable_ple and (layer_idx + 1) in cfg.ple_layer_ids:
            ple_index = cfg.ple_layer_ids.index(layer_idx + 1)
            self.ple: PLELayer | None = PLELayer(
                cfg,
                ple_layer_index=ple_index,
                bits=ple_bits,
                group_size=ple_group_size,
            )
        else:
            self.ple = None

    def __call__(
        self,
        h: mx.array,
        caches: list[RequestCache] | None,
        *,
        precomputed_ple_emb: mx.array | None = None,
        fused: bool = True,
        fastpath: bool = False,
        save_verify_state: bool = False,
        merged_gdn: list[mx.array | None] | None = None,
        merged_ple_conv: list[mx.array | None] | None = None,
        pending_write: tuple[mx.array, mx.array] | None = None,
        return_pending: bool = False,
    ) -> mx.array | tuple[mx.array, tuple[mx.array, mx.array]]:
        nrows = h.shape[0] * h.shape[1]
        if self.ple is not None:
            if pending_write is not None:
                h = hc_write(h, pending_write[0], pending_write[1], fused=fused)
                pending_write = None
            assert precomputed_ple_emb is not None
            ple_states = [c.ple for c in caches] if caches is not None else None
            h = h + self.ple(
                h,
                precomputed_ple_emb,
                ple_states,
                fused=fused,
                save_verify_state=save_verify_state,
                merged_conv_holder=merged_ple_conv,
            )

        if fused and fastpath and 1 <= nrows <= 16:
            hc_res = self.attn_hyper_connection.read_fast(
                h,
                pending_out=pending_write[0] if pending_write is not None else None,
                pending_inj=pending_write[1] if pending_write is not None else None,
            )
            if hc_res is not None:
                x, inj, h = hc_res
                assert inj is not None
            else:
                if pending_write is not None:
                    h = hc_write(h, pending_write[0], pending_write[1], fused=fused)
                x, inj = self.attn_hyper_connection(h, fused=fused)
        elif pending_write is not None and fused and h.shape[1] >= 256:
            ahc = self.attn_hyper_connection
            h, normed_a = fused_hc_write_group_norm(
                h, pending_write[0], pending_write[1], ahc.hc_norm.weight, ahc.hc, ahc.d, ahc.hc_norm.eps
            )
            x, inj = ahc.from_normed(normed_a, fused=True)
        else:
            if pending_write is not None:
                h = hc_write(h, pending_write[0], pending_write[1], fused=fused)
            x, inj = self.attn_hyper_connection(h, fused=fused)

        if self.layer_type == "linear_attention":
            assert self.linear_attn is not None
            gdn_states = (
                [caches[0].gdn[self.layer_idx]]
                if (caches is not None and len(caches) == 1)
                else ([c.gdn[self.layer_idx] for c in caches] if caches is not None else None)
            )
            attn_out = self.linear_attn(
                x,
                gdn_states,
                fused=fused,
                fastpath=fastpath,
                save_verify_state=save_verify_state,
                merged_gdn=merged_gdn,
            )
        else:
            assert self.self_attn is not None
            qsa_states = (
                [caches[0].qsa[self.layer_idx]]
                if (caches is not None and len(caches) == 1)
                else ([c.qsa[self.layer_idx] for c in caches] if caches is not None else None)
            )
            attn_out = self.self_attn(
                x, qsa_states, fused=fused, fastpath=fastpath, save_verify_state=save_verify_state
            )

        if fused and fastpath and 1 <= nrows <= 16:
            hc_m = self.mlp_hyper_connection.read_fast(
                h, pending_out=attn_out, pending_inj=inj
            )
            if hc_m is not None:
                xm, inj_m, h = hc_m
                assert inj_m is not None
            else:
                h = hc_write(h, attn_out, inj, fused=fused)
                xm, inj_m = self.mlp_hyper_connection(h, fused=fused)
        elif fused and h.shape[1] >= 256:
            mhc = self.mlp_hyper_connection
            h, normed_m = fused_hc_write_group_norm(
                h, attn_out, inj, mhc.hc_norm.weight, mhc.hc, mhc.d, mhc.hc_norm.eps
            )
            xm, inj_m = mhc.from_normed(normed_m, fused=True)
        else:
            h = hc_write(h, attn_out, inj, fused=fused)
            xm, inj_m = self.mlp_hyper_connection(h, fused=fused)

        mlp_out = self.mlp(
            xm, fused=fused, fastpath=fastpath, save_verify_state=save_verify_state
        )
        if return_pending:
            return h, (mlp_out, inj_m)
        return hc_write(h, mlp_out, inj_m, fused=fused)


class CoarseLMHead:
    """3-bit g64 coarse shortlist + top-32 exact 8-bit lm_head rerank for MTP drafting.

    Matches mlx-serve `sdk/spec/mtp/mtp.zig:720-797` (`DRAFT_HEAD_BITS=3`, `RERANK_K=32`):
    cuts draft lm_head memory bandwidth ~2.5x (~644 MB -> ~265 MB) while verifying exact
    8-bit logits on the top-32 shortlist. Never affects greedy output (trunk still verifies
    with the full exact 8-bit lm_head).
    """

    def __init__(self, exact_lm_head: nn.QuantizedLinear, *, bits: int = 3, group_size: int = 64, top_k: int = 32):
        self.exact = exact_lm_head
        self.bits = bits
        self.group_size = group_size
        self.top_k = top_k
        w_deq = mx.dequantize(
            exact_lm_head.weight,
            scales=exact_lm_head.scales,
            biases=exact_lm_head.biases,
            group_size=exact_lm_head.group_size,
            bits=exact_lm_head.bits,
            mode="affine",
        )
        cw, cs, cb = mx.quantize(w_deq, group_size=group_size, bits=bits, mode="affine")
        mx.eval(cw, cs, cb)
        del w_deq
        self.weight = cw
        self.scales = cs
        self.biases = cb

    def argmax_shortlist(self, x: mx.array) -> mx.array:
        """Compute greedy next token `[1]` int32 from `x [1, 1, D]` via 3-bit shortlist + 8-bit top-32 rerank."""
        coarse_logits = mx.quantized_matmul(
            x,
            self.weight,
            scales=self.scales,
            biases=self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
        )  # [1, 1, V]
        k = self.top_k
        top_idx = mx.argpartition(-coarse_logits[:, -1, :], k - 1, axis=-1)[:, :k]  # [1, K]
        idx_1d = top_idx[0]
        w_sub = self.exact.weight[idx_1d]
        s_sub = self.exact.scales[idx_1d]
        b_sub = self.exact.biases[idx_1d]
        exact_sub = mx.quantized_matmul(
            x,
            w_sub,
            scales=s_sub,
            biases=b_sub,
            transpose=True,
            group_size=self.exact.group_size,
            bits=self.exact.bits,
            mode="affine",
        )[:, -1, :]  # [1, K]
        best = mx.argmax(exact_sub, axis=-1)
        return mx.take_along_axis(top_idx, best[:, None], axis=-1)[:, 0].astype(mx.int32)


class Qwen4MTPHead(nn.Module):
    """Exact 4-stream Qwen4 MTP head matching `mtp.zig:879-960`."""

    def __init__(self, cfg: Qwen4ExpTextConfig):
        super().__init__()
        self.cfg = cfg
        self.hc = cfg.hc_count
        self.d = cfg.hidden_size
        hc_dim = self.hc * self.d
        self.pre_fc_norm_embedding = RMSNorm(self.d, eps=cfg.rms_norm_eps)
        # CRITICAL: ONE flat RMSNorm over all hc * hidden dims (mtp.zig:905)!
        self.pre_fc_norm_hidden = RMSNorm(hc_dim, group_size=None, eps=cfg.rms_norm_eps)
        self.fc_embedding: nn.Module = nn.Linear(self.d, self.d, bias=False)
        self.fc_hidden: nn.Module = nn.Linear(self.d, self.d, bias=False)
        mtp_theta = cfg.mtp.rope_theta if cfg.mtp is not None else cfg.rope_theta
        self.layers = [
            DecoderLayer(
                cfg,
                layer_idx=0,
                layer_type="full_attention",
                rope_theta=mtp_theta,
                enable_ple=False,
            )
        ]
        self.hyper_connection_mixer = GatedResidual(cfg, use_combine=False)

    def _run_mtp_layer(
        self,
        stream_prev: mx.array,
        token_ids: mx.array,
        embed_tokens: nn.Module,
        mtp_qsa: QSALayerState,
        pos_base: int,
        *,
        fused: bool = True,
        fastpath: bool = False,
    ) -> mx.array:
        B, S = token_ids.shape
        e = embed_tokens(token_ids)  # [B, S, d]
        ep = self.fc_embedding(self.pre_fc_norm_embedding(e, fused=fused))  # [B, S, d]
        hn = self.pre_fc_norm_hidden(stream_prev, fused=fused)  # [B, S, hc*d]
        hp = self.fc_hidden(hn.reshape(B, S, self.hc, self.d))  # [B, S, hc, d]
        h = (hp + ep[:, :, None, :]).reshape(B, S, self.hc * self.d)

        layer = self.layers[0]
        assert layer.self_attn is not None
        use_fp = fused and fastpath and 1 <= B * S <= 8
        if use_fp:
            hc_a = layer.attn_hyper_connection.read_fast(h)
            if hc_a is not None:
                x, inj, h = hc_a
                assert inj is not None
            else:
                x, inj = layer.attn_hyper_connection(h, fused=fused)
        else:
            x, inj = layer.attn_hyper_connection(h, fused=fused)

        attn_out = layer.self_attn(x, [mtp_qsa], pos_bases=[pos_base], fused=fused)

        if use_fp:
            hc_m = layer.mlp_hyper_connection.read_fast(h, pending_out=attn_out, pending_inj=inj)
            if hc_m is not None:
                xm, inj_m, h = hc_m
                assert inj_m is not None
            else:
                h = hc_write(h, attn_out, inj, fused=fused)
                xm, inj_m = layer.mlp_hyper_connection(h, fused=fused)
        else:
            h = hc_write(h, attn_out, inj, fused=fused)
            xm, inj_m = layer.mlp_hyper_connection(h, fused=fused)

        mlp_out = layer.mlp(xm, fused=fused, fastpath=use_fp)
        return hc_write(h, mlp_out, inj_m, fused=fused)

    def forward_step(
        self,
        stream_prev: mx.array,
        token_ids: mx.array,
        embed_tokens: nn.Module,
        lm_head: nn.Module,
        mtp_qsa: QSALayerState,
        pos_base: int,
        *,
        fused: bool = True,
        fastpath: bool = False,
        project_logits: bool = True,
    ) -> tuple[mx.array | None, mx.array]:
        h = self._run_mtp_layer(
            stream_prev,
            token_ids,
            embed_tokens,
            mtp_qsa,
            pos_base,
            fused=fused,
            fastpath=fastpath,
        )
        if not project_logits:
            return None, h
        mixed = self._mix_last(h, fused=fused, fastpath=fastpath)
        logits = lm_head(mixed)
        return logits, h

    def _mix_last(self, h: mx.array, *, fused: bool = True, fastpath: bool = False) -> mx.array:
        h_last = h[:, -1:, :] if h.shape[1] > 1 else h
        if fused and fastpath:
            res = self.hyper_connection_mixer.read_fast(h_last)
            if res is not None:
                return res[0]
        return self.hyper_connection_mixer(h_last, fused=fused)

    def prefill_history(
        self,
        h_prev: mx.array,
        token_ids: Sequence[int],
        embed_tokens: nn.Module,
        mtp_qsa: QSALayerState,
        pos_base: int,
        *,
        fused: bool = True,
    ) -> None:
        """Populate MTP KV cache with true committed prompt `(h_prev, next_tok)` pairs
        (`mtp_history_window_override=0`, matching mlx-serve generate.zig:132-136)."""
        if not token_ids:
            return
        tok_mx = mx.array([list(token_ids)], dtype=mx.int32)
        self._run_mtp_layer(
            h_prev,
            tok_mx,
            embed_tokens,
            mtp_qsa,
            pos_base,
            fused=fused,
            fastpath=False,
        )

    def draft_chain(
        self,
        stream_prev: mx.array,
        start_token_id: int,
        depth: int,
        embed_tokens: nn.Module,
        lm_head: nn.Module,
        mtp_qsa: QSALayerState,
        pos_base: int,
        *,
        fused: bool = True,
        fastpath: bool = False,
        coarse_lm_head: CoarseLMHead | None = None,
        hist_hiddens: mx.array | None = None,
        hist_ids: Sequence[int] | None = None,
        hist_trim_to: int | None = None,
    ) -> tuple[mx.array, int]:
        """Run all `depth` greedy MTP draft steps in ONE lazy MLX graph (zero mid-chain CPU syncs!).

        If deferred committed history `(hist_hiddens, hist_ids)` is provided, trims stale draft
        entries back to `hist_trim_to` and merges history + Step 0 into ONE `(n_hist + 1)`-row
        forward (exact match of mlx-serve `chain_build.zig:63-97`).

        Returns `(draft_ids [depth] int32, off_after_step0)` where `off_after_step0` is the
        committed `mtp_qsa.offset` immediately after Step 0's true `(stream_prev, start_token_id)`.
        """
        if hist_trim_to is not None:
            mtp_qsa.trim(hist_trim_to)

        drafts: list[mx.array] = []
        off_after_step0 = mtp_qsa.offset

        for step_i in range(depth):
            if step_i == 0:
                if hist_hiddens is not None and hist_ids:
                    merged_h = mx.concatenate([hist_hiddens, stream_prev], axis=1)
                    merged_toks = mx.array([list(hist_ids) + [int(start_token_id)]], dtype=mx.int32)
                    m_h_full = self._run_mtp_layer(
                        merged_h,
                        merged_toks,
                        embed_tokens,
                        mtp_qsa,
                        pos_base,
                        fused=fused,
                        fastpath=fastpath,
                    )
                    m_hidden = m_h_full[:, -1:, :]
                else:
                    cur_tok = mx.array([[int(start_token_id)]], dtype=mx.int32)
                    m_hidden = self._run_mtp_layer(
                        stream_prev,
                        cur_tok,
                        embed_tokens,
                        mtp_qsa,
                        pos_base,
                        fused=fused,
                        fastpath=fastpath,
                    )
                off_after_step0 = mtp_qsa.offset
            else:
                m_hidden = self._run_mtp_layer(
                    m_hidden,
                    cur_tok,
                    embed_tokens,
                    mtp_qsa,
                    pos_base,
                    fused=fused,
                    fastpath=fastpath,
                )

            mixed = self._mix_last(m_hidden, fused=fused, fastpath=fastpath)
            if coarse_lm_head is not None:
                nxt = coarse_lm_head.argmax_shortlist(mixed)  # [1] int32
            else:
                m_logits = lm_head(mixed)
                nxt = mx.argmax(m_logits[:, -1, :], axis=-1).astype(mx.int32)  # [1]
            drafts.append(nxt)
            cur_tok = nxt[:, None]  # [1, 1]

        return mx.concatenate(drafts, axis=0), off_after_step0


class Qwen4ExpModel(nn.Module):
    """Top-level `qwen4_exp` model (trunk + lm_head + optional MTP head)."""

    def __init__(
        self,
        config: Qwen4ExpConfig,
        *,
        load_mtp: bool = False,
        flags: EngineFlags | None = None,
    ):
        super().__init__()
        self.config = config
        self.tc = config.text_config
        self.flags = flags or EngineFlags()
        self.hc = self.tc.hc_count

        ple_bits = config.ngram_table.bits if config.ngram_table is not None else 4
        ple_gs = config.ngram_table.group_size if config.ngram_table is not None else 32

        self.embed_tokens: nn.Module = nn.Embedding(
            self.tc.vocab_size, self.tc.hidden_size
        )
        self.layers = [
            DecoderLayer(
                self.tc,
                layer_idx=i,
                ple_bits=ple_bits,
                ple_group_size=ple_gs,
                enable_ple=True,
            )
            for i in range(self.tc.num_hidden_layers)
        ]
        self.hyper_connection_mixer = GatedResidual(self.tc, use_combine=False)
        self.lm_head: nn.Module = nn.Linear(
            self.tc.hidden_size, self.tc.vocab_size, bias=False
        )
        self.mtp: Qwen4MTPHead | None = (
            Qwen4MTPHead(self.tc)
            if (load_mtp and self.tc.mtp_num_hidden_layers > 0)
            else None
        )
        self.vision_tower = None

        # Find PLE layer (layer 1 for Flash-V31-map)
        self.ple_layer_idx: int | None = None
        for i, lyr in enumerate(self.layers):
            if lyr.ple is not None:
                self.ple_layer_idx = i
                break

        # Persistent merged GDN + PLE state group across batched decode ticks (0 copy/step!)
        self._ssm_group_ids: tuple[int, ...] = ()
        self._ssm_group_caches: list[RequestCache] = []
        self._ssm_group_gdn: dict[int, list[mx.array | None]] = {}
        self._ssm_group_ple: list[mx.array | None] = [None]
        # Optional 3-bit coarse lm_head for fast MTP shortlist drafting
        self._coarse_lm_head: CoarseLMHead | None = None

    def get_coarse_lm_head(self) -> CoarseLMHead | None:
        if self._coarse_lm_head is not None:
            return self._coarse_lm_head
        if (
            not self.flags.mtp_coarse_head
            or not isinstance(self.lm_head, nn.QuantizedLinear)
            or self.lm_head.bits < 6
            or self.lm_head.weight.shape[0] < 4096
        ):
            return None
        self._coarse_lm_head = CoarseLMHead(self.lm_head, bits=3, group_size=64, top_k=32)
        return self._coarse_lm_head

    def eval_buffers(self) -> None:
        """Materialize all non-parameter buffers (e.g. `_inv_freq`, fast-kernel views/caches)
        on the loading thread so worker threads never inherit lazy nodes bound to main Stream(gpu, 0)."""
        bufs: list[mx.array] = []
        if mx.metal.is_available():
            get_sig_table(mx.bfloat16)
        for lyr in self.layers:
            if lyr.self_attn is not None:
                bufs.append(lyr.self_attn._inv_freq)
                bufs.append(lyr.self_attn.indexer._inv_freq)
            if self.flags.fused_kernels and self.flags.fastpath_b1:
                lyr.attn_hyper_connection._get_hc2_params()
                lyr.mlp_hyper_connection._get_hc2_params()
                if lyr.linear_attn is not None:
                    lyr.linear_attn._get_conv_w_flat()
                    lyr.linear_attn._get_fused_in_proj()
                if lyr.self_attn is not None:
                    lyr.self_attn._get_fused_qkvi()
                lyr.mlp.shared_expert._get_fused_gu()
                sw = lyr.mlp.switch_mlp
                for p in (sw.gate_proj, sw.up_proj, sw.down_proj):
                    if isinstance(p, QuantizedSwitchLinear):
                        p.get_one_expert_views()
        if self.flags.fused_kernels and self.flags.fastpath_b1:
            self.hyper_connection_mixer._get_hc2_params()
        if self.mtp is not None:
            for lyr in self.mtp.layers:
                if lyr.self_attn is not None:
                    bufs.append(lyr.self_attn._inv_freq)
                    bufs.append(lyr.self_attn.indexer._inv_freq)
                if self.flags.fused_kernels and self.flags.fastpath_b1:
                    lyr.attn_hyper_connection._get_hc2_params()
                    lyr.mlp_hyper_connection._get_hc2_params()
                    if lyr.self_attn is not None:
                        lyr.self_attn._get_fused_qkvi()
                    lyr.mlp.shared_expert._get_fused_gu()
                    sw = lyr.mlp.switch_mlp
                    for p in (sw.gate_proj, sw.up_proj, sw.down_proj):
                        if isinstance(p, QuantizedSwitchLinear):
                            p.get_one_expert_views()
            if self.flags.fused_kernels and self.flags.fastpath_b1:
                self.mtp.hyper_connection_mixer._get_hc2_params()
            if self.flags.mtp_coarse_head:
                self.get_coarse_lm_head()
        if self.vision_tower is not None and getattr(self.vision_tower, "_inv_freq", None) is not None:
            bufs.append(self.vision_tower._inv_freq)
        if bufs:
            mx.eval(bufs)
        # Pre-warm verify/replay/vqmm Metal kernels at startup so first MTP/PLD rounds
        # never suffer cold-JIT latency spikes (nor poison AdaptiveMtpDepth cost estimates).
        if (
            self.flags.fused_kernels
            and self.flags.fastpath_b1
            and (self.flags.mtp or self.flags.pld)
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        ):
            self._prewarm_spec_kernels()

    def _prewarm_spec_kernels(self) -> None:
        warm_arrs: list[mx.array] = []
        gdn_lyr = next((l.linear_attn for l in self.layers if l.linear_attn is not None), None)
        if (
            gdn_lyr is not None
            and gdn_lyr.dk == 128
            and gdn_lyr.dv == 128
            and gdn_lyr.conv_kernel_size == 4
        ):
            dt = self.embed_tokens.weight.dtype if hasattr(self.embed_tokens, "weight") and not isinstance(self.embed_tokens, nn.QuantizedEmbedding) else mx.bfloat16
            cw = gdn_lyr._get_conv_w_flat()
            conv0 = mx.zeros((1, 3, gdn_lyr.conv_dim), dtype=dt)
            ssm0 = mx.zeros((1, gdn_lyr.n_v, gdn_lyr.dv, gdn_lyr.dk), dtype=mx.float32)
            max_tl = max(2, min(6, max(self.flags.mtp_depth, self.flags.pld_draft_len) + 1))
            for tl in range(2, max_tl + 1):
                qkv = mx.zeros((1, tl, gdn_lyr.conv_dim), dtype=dt)
                a0 = mx.zeros((1, tl, gdn_lyr.n_v), dtype=dt)
                b0 = mx.zeros((1, tl, gdn_lyr.n_v), dtype=dt)
                r = fused_gdn_verify_k1s(
                    qkv, a0, b0, conv0, ssm0, cw, gdn_lyr.A_log, gdn_lyr.dt_bias,
                    hk=gdn_lyr.n_k, hv=gdn_lyr.n_v, dk=gdn_lyr.dk, dv=gdn_lyr.dv,
                )
                if r is not None:
                    warm_arrs.append(r[0])
            for tl in range(1, max_tl):
                qkv = mx.zeros((1, tl, gdn_lyr.conv_dim), dtype=dt)
                a0 = mx.zeros((1, tl, gdn_lyr.n_v), dtype=dt)
                b0 = mx.zeros((1, tl, gdn_lyr.n_v), dtype=dt)
                r2 = fused_gdn_replay_k1s(
                    qkv, a0, b0, conv0, ssm0, cw, gdn_lyr.A_log, gdn_lyr.dt_bias,
                    hk=gdn_lyr.n_k, hv=gdn_lyr.n_v, dk=gdn_lyr.dk, dv=gdn_lyr.dv,
                )
                if r2 is not None:
                    warm_arrs.append(r2)
        # Pre-warm fe_vqmm_8b for EVERY real (K, group_size) in the model (N is runtime w_q_shape[0],
        # so prewarming each distinct K once eliminates ALL live Metal shader JIT during D1 & D1_CODE!)
        vq_shapes: set[tuple[int, int]] = set()
        if isinstance(self.lm_head, nn.QuantizedLinear) and self.lm_head.bits == 8:
            vq_shapes.add((self.tc.hidden_size, self.lm_head.group_size))
        for lyr in self.layers[:4]:
            if lyr.linear_attn is not None and isinstance(lyr.linear_attn.out_proj, nn.QuantizedLinear) and lyr.linear_attn.out_proj.bits == 8:
                vq_shapes.add((lyr.linear_attn.value_dim, lyr.linear_attn.out_proj.group_size))
            if lyr.self_attn is not None and isinstance(lyr.self_attn.o_proj, nn.QuantizedLinear) and lyr.self_attn.o_proj.bits == 8:
                vq_shapes.add((lyr.self_attn.n_heads * lyr.self_attn.head_dim, lyr.self_attn.o_proj.group_size))
            dp = lyr.mlp.shared_expert.down_proj
            if isinstance(dp, nn.QuantizedLinear) and dp.bits == 8:
                vq_shapes.add((self.tc.shared_expert_intermediate_size, dp.group_size))
        max_m = max(2, min(6, max(self.flags.mtp_depth, self.flags.pld_draft_len) + 1))
        for K, gs in sorted(vq_shapes):
            if K % gs == 0 and K % 32 == 0:
                w_tiny = mx.zeros((8, K // 4), dtype=mx.uint32)
                s_tiny = mx.ones((8, K // gs), dtype=mx.bfloat16)
                b_tiny = mx.zeros((8, K // gs), dtype=mx.bfloat16)
                for m in range(1, max_m + 1):
                    x0 = mx.zeros((1, m, K), dtype=mx.bfloat16)
                    y0 = fused_vqmm_8b(x0, w_tiny, s_tiny, b_tiny, group_size=gs, bits=8)
                    if y0 is not None:
                        warm_arrs.append(y0)
        if warm_arrs:
            mx.eval(warm_arrs)

    def flush_ssm_group(self) -> None:
        """Split persistent batched GDN/PLE state back into individual RequestCache slots."""
        if not self._ssm_group_caches:
            return
        caches = self._ssm_group_caches
        for li, pair in self._ssm_group_gdn.items():
            conv_all, ssm_all = pair[0], pair[1]
            for i, c in enumerate(caches):
                if conv_all is not None:
                    c.gdn[li].conv_state = mx.contiguous(conv_all[i : i + 1])
                if ssm_all is not None:
                    c.gdn[li].ssm_state = mx.contiguous(ssm_all[i : i + 1])
        if self._ssm_group_ple[0] is not None:
            ple_all = self._ssm_group_ple[0]
            for i, c in enumerate(caches):
                c.ple.conv_state = mx.contiguous(ple_all[i : i + 1])
        self._ssm_group_ids = ()
        self._ssm_group_caches = []
        self._ssm_group_gdn = {}
        self._ssm_group_ple = [None]

    def _bind_ssm_group(self, caches: list[RequestCache]) -> bool:
        """Keep batched GDN/PLE state merged across ticks when slot membership is unchanged."""
        ids = tuple(id(c) for c in caches)
        if len(caches) <= 1:
            if self._ssm_group_caches:
                self.flush_ssm_group()
            return False
        if ids == self._ssm_group_ids:
            return True
        if self._ssm_group_caches:
            self.flush_ssm_group()
        # Merge once on batch membership change
        B = len(caches)
        n_conv = self.tc.linear_conv_kernel_dim - 1
        conv_dim = (
            self.tc.linear_num_key_heads * self.tc.linear_key_head_dim * 2
            + self.tc.linear_num_value_heads * self.tc.linear_value_head_dim
        )
        n_v = self.tc.linear_num_value_heads
        dv = self.tc.linear_value_head_dim
        dk = self.tc.linear_key_head_dim
        merged_gdn: dict[int, list[mx.array | None]] = {}
        for li in self.tc.linear_attention_layers:
            c_list = [
                c.gdn[li].conv_state
                if c.gdn[li].conv_state is not None
                else mx.zeros((1, n_conv, conv_dim), dtype=mx.bfloat16)
                for c in caches
            ]
            s_list = [
                c.gdn[li].ssm_state
                if c.gdn[li].ssm_state is not None
                else mx.zeros((1, n_v, dv, dk), dtype=mx.float32)
                for c in caches
            ]
            merged_gdn[li] = [mx.concatenate(c_list, axis=0), mx.concatenate(s_list, axis=0)]
        ple_lyr = self.ple_layer
        merged_ple: list[mx.array | None] = [None]
        if ple_lyr is not None:
            n_st = ple_lyr.short_conv_state_len
            hc_dim = self.tc.hc_count * self.tc.hidden_size
            p_list = [
                c.ple.conv_state
                if c.ple.conv_state is not None
                else mx.zeros((1, n_st, hc_dim), dtype=mx.bfloat16)
                for c in caches
            ]
            merged_ple[0] = mx.concatenate(p_list, axis=0)

        self._ssm_group_ids = ids
        self._ssm_group_caches = list(caches)
        self._ssm_group_gdn = merged_gdn
        self._ssm_group_ple = merged_ple
        return True

    @property
    def ple_layer(self) -> PLELayer | None:
        if self.ple_layer_idx is None:
            return None
        return self.layers[self.ple_layer_idx].ple


    def init_vision(self) -> None:
        """Build the ViT (weights loaded afterwards). No-op if already present."""
        if self.vision_tower is not None:
            return
        from flash_engine.vision import VisionArgs, VisionModel
        args = VisionArgs.from_dict(self.config.vision_config)
        if args.out_hidden_size != self.tc.hidden_size:
            raise ValueError(
                f"vision out_hidden_size {args.out_hidden_size} != text hidden_size {self.tc.hidden_size}"
            )
        self.vision_tower = VisionModel(args)

    @property
    def has_vision(self) -> bool:
        return self.vision_tower is not None

    def embed_with_images(self, token_ids: Sequence[int], pixel_values: list) -> mx.array:
        """Token embeddings with vision rows spliced into <|image_pad|> positions. Prefill only."""
        import numpy as np
        from flash_engine.vision_input import IMAGE_PAD_ID

        ids_mx = mx.array([list(token_ids)], dtype=mx.int32)
        h = self.embed_tokens(ids_mx)
        pixels = []
        for p in pixel_values:
            if not isinstance(p, mx.array):
                p = mx.array(p)
            pixels.append(p)
        rows = mx.concatenate([self.vision_tower(p) for p in pixels], axis=0)
        token_id = int(getattr(self.config, "image_token_id", IMAGE_PAD_ID) or IMAGE_PAD_ID)
        idx = np.flatnonzero(np.array(token_ids, dtype=np.int32) == token_id)
        if idx.size != int(rows.shape[0]):
            raise ValueError(f"image pads {idx.size} != vision rows {int(rows.shape[0])}")
        parts = []
        h_flat = h.reshape(-1, h.shape[-1])
        prev = 0
        for i, pos in enumerate(idx.tolist()):
            if pos > prev:
                parts.append(h_flat[prev:pos])
            parts.append(rows[i : i + 1])
            prev = pos + 1
        if prev < h_flat.shape[0]:
            parts.append(h_flat[prev:])
        return mx.concatenate(parts, axis=0).reshape(h.shape)

    def forward(
        self,
        token_ids_per_slot: Sequence[Sequence[int]],
        caches: list[RequestCache] | None = None,
        *,
        return_hidden: bool = False,
        last_token_only: bool = True,
        save_verify_state: bool = False,
        input_embeddings: mx.array | None = None,
    ) -> mx.array | tuple[mx.array, mx.array]:
        """Unified forward for single prefill `[1, S]`, verify `[1, K+1]`, or batched decode `[N, 1]`.

        Hoists CPU PLE n-gram hashing/lookup BEFORE layer 0 so there is zero GPU<->CPU
        sync inside the 48-layer loop.
        """
        fused = self.flags.fused_kernels
        B = len(token_ids_per_slot)
        S = len(token_ids_per_slot[0])
        assert all(len(row) == S for row in token_ids_per_slot), "All batch rows must have equal S"

        # 1. Hoisted CPU PLE lookup (0 GPU syncs mid-graph!)
        ple_emb: mx.array | None = None
        ple_lyr = self.ple_layer
        if ple_lyr is not None:
            if caches is not None:
                prevs = [c.ple.prev for c in caches]
            else:
                init_p = ple_lyr.ngram_table.hasher.initial_prev()
                prevs = [init_p for _ in range(B)]
            ple_emb, new_prevs = ple_lyr.ngram_table.lookup_batch(
                token_ids_per_slot, prevs
            )
            if caches is not None:
                for c, old_p, np_ in zip(caches, prevs, new_prevs):
                    if save_verify_state:
                        c.ple.verify_prev = old_p
                    c.ple.prev = np_

        # 2. Token embeddings -> repeat across hc=4 residual streams
        # input_embeddings is only set for image prefills; text-only leaves this None (same path as before).
        ids_mx = mx.array(token_ids_per_slot, dtype=mx.int32)
        e = input_embeddings if input_embeddings is not None else self.embed_tokens(ids_mx)  # [B, S, d]
        h = mx.tile(e, (1, 1, self.hc))  # [B, S, hc*d]

        # 3. 48 transformer layers (36 GDN + 12 QSA, PLE injected at layer 1)
        use_fastpath = (
            fused
            and self.flags.fastpath_b1
            and ((B == 1 and 1 <= S <= 8) or (S == 1 and 1 <= B <= 8))
        )
        use_group = (
            caches is not None and B > 1 and S == 1 and not save_verify_state
            and self._bind_ssm_group(caches)
        )
        if not use_group and caches is not None and self._ssm_group_caches:
            self.flush_ssm_group()
        pending: tuple[mx.array, mx.array] | None = None
        n_layers = len(self.layers)
        for idx_l, lyr in enumerate(self.layers):
            h, pending = lyr(
                h,
                caches,
                precomputed_ple_emb=ple_emb if lyr.ple is not None else None,
                fused=fused,
                fastpath=use_fastpath,
                save_verify_state=save_verify_state,
                merged_gdn=self._ssm_group_gdn.get(lyr.layer_idx) if use_group else None,
                merged_ple_conv=self._ssm_group_ple if (use_group and lyr.ple is not None) else None,
                pending_write=pending,
                return_pending=True,
            )
            # 4-layer async ladder (matching mlx-serve QWEN4_DECODE_ASYNC_LADDER_DEFAULT=4 & PREFILL_EVAL_CADENCE=4):
            # submits completed 4-layer slices to Metal asynchronously so GPU executes while Python builds next layers!
            if S >= 256 and ((idx_l + 1) % 4 == 0 or (idx_l + 1) == n_layers):
                eval_list = [h, pending[0], pending[1]]
                if caches is not None:
                    for c in caches:
                        for li in range(max(0, idx_l - 3), idx_l + 1):
                            if li in c.gdn and c.gdn[li].conv_state is not None:
                                eval_list.append(c.gdn[li].conv_state)
                                if c.gdn[li].ssm_state is not None:
                                    eval_list.append(c.gdn[li].ssm_state)
                            if li in c.qsa and c.qsa[li].keys is not None:
                                eval_list.append(c.qsa[li].keys)
                                eval_list.append(c.qsa[li].values)
                                if c.qsa[li].keys_q is not None and c.qsa[li].values_q is not None:
                                    eval_list.extend(c.qsa[li].keys_q)
                                    eval_list.extend(c.qsa[li].values_q)
                        if idx_l >= 1 and idx_l - 3 <= 1 and c.ple.conv_state is not None:
                            eval_list.append(c.ple.conv_state)
                mx.async_eval(eval_list)
            elif S <= 16 and (idx_l + 1) % 4 == 0 and (idx_l + 1) < n_layers:
                # 4-layer async ladder overlaps Python 48L graph build with Metal GPU execution!
                mx.async_eval(h, pending[0], pending[1])

        if caches is not None:
            for c in caches:
                c.offset += S

        # 4. Final hyper-connection mixer + lm_head (fuse last pending write directly into mixer!)
        if use_fastpath and not (last_token_only and S > 1):
            hc_fin = self.hyper_connection_mixer.read_fast(
                h,
                pending_out=pending[0] if pending is not None else None,
                pending_inj=pending[1] if pending is not None else None,
            )
            if hc_fin is not None:
                mixed, _, h = hc_fin
            else:
                if pending is not None:
                    h = hc_write(h, pending[0], pending[1], fused=fused)
                mixed = self.hyper_connection_mixer(h, fused=fused)
        elif return_hidden:
            if pending is not None:
                h = hc_write(h, pending[0], pending[1], fused=fused)
                pending = None
            h_for_head = h[:, -1:, :] if (last_token_only and S > 1) else h
            if use_fastpath:
                hc_fin = self.hyper_connection_mixer.read_fast(h_for_head)
                mixed = hc_fin[0] if hc_fin is not None else self.hyper_connection_mixer(h_for_head, fused=fused)
            else:
                mixed = self.hyper_connection_mixer(h_for_head, fused=fused)
        elif pending is not None and fused and S >= 256 and (not (last_token_only and S > 1)):
            mhc = self.hyper_connection_mixer
            _, normed_fin = fused_hc_write_group_norm(
                h, pending[0], pending[1], mhc.hc_norm.weight, mhc.hc, mhc.d, mhc.hc_norm.eps
            )
            mixed = mhc.from_normed(normed_fin, fused=True)
        else:
            if pending is not None:
                h = hc_write(h, pending[0], pending[1], fused=fused)
            h_for_head = h[:, -1:, :] if (last_token_only and S > 1) else h
            mixed = self.hyper_connection_mixer(h_for_head, fused=fused)
        logits = _verify_qlinear(
            self.lm_head, mixed, verify_vqmm=bool(use_fastpath and save_verify_state)
        )

        if return_hidden:
            return logits, h
        return logits

    def clear_verify_state(self, cache: RequestCache) -> None:
        """Release all verify rollback stashes on full accept (prevents pinning verify graphs!)."""
        for li in self.tc.full_attention_layers:
            if li in cache.qsa:
                cache.qsa[li].verify_cat_k = None
        for li in self.tc.linear_attention_layers:
            if li in cache.gdn:
                cache.gdn[li].verify_stash = None
        cache.ple.verify_full_conv = None
        cache.ple.verify_prev = None

    def rollback_verify(
        self, cache: RequestCache, n_keep: int, accepted_tokens: Sequence[int]
    ) -> None:
        """Exact zero-weight-read rollback after MTP verify of `K+1` tokens when `n_keep` accepted."""
        fused = self.flags.fused_kernels
        eval_targets: list[mx.array] = []
        # Trim QSA full-attention caches
        new_offset = cache.offset - (len(accepted_tokens) - n_keep)
        for li in self.tc.full_attention_layers:
            qst = cache.qsa[li]
            qst.trim(new_offset)
            if qst.raw_tail is not None:
                eval_targets.append(qst.raw_tail)
        # Roll back GDN layers
        for li in self.tc.linear_attention_layers:
            lyr = self.layers[li]
            assert lyr.linear_attn is not None
            gst = cache.gdn[li]
            lyr.linear_attn.rollback_verify(gst, n_keep, fused=fused)
            if gst.conv_state is not None:
                eval_targets.append(gst.conv_state)
            if gst.ssm_state is not None:
                eval_targets.append(gst.ssm_state)
        # Roll back PLE conv + n-gram history
        ple_lyr = self.ple_layer
        if ple_lyr is not None and cache.ple.verify_full_conv is not None:
            n_st = ple_lyr.short_conv_state_len
            cache.ple.conv_state = mx.contiguous(
                cache.ple.verify_full_conv[:, n_keep : n_keep + n_st]
            )
            eval_targets.append(cache.ple.conv_state)
            cache.ple.verify_full_conv = None
            prev = cache.ple.verify_prev or ple_lyr.ngram_table.hasher.initial_prev()
            ctx = ple_lyr.ngram_table.hasher.ctx_len
            hist = list(prev) + [int(t) for t in accepted_tokens[:n_keep]]
            cache.ple.prev = tuple(hist[-ctx:])
            cache.ple.verify_prev = None
        cache.offset = new_offset
        if eval_targets:
            mx.async_eval(*eval_targets)
