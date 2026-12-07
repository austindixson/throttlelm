"""Custom Metal kernels and compiled MLX primitives for qwen4_exp.

Includes:
- Native Metal gated_delta_kernel (generic + Dk=128 packed 8-row-per-SIMDgroup)
  ported from ml-explore/mlx-lm PR #2141 (MIT) and a Qwen4 MLX fused runtime.
- Pure-MLX reference gated_delta_ops (used when FE_FUSED_KERNELS=0 or Dk < 32).
- Compiled HC4, MoE routing/combine, and gated RMSNorm elementwise ops.
"""

from __future__ import annotations

from functools import partial
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn


@partial(mx.compile, shapeless=True)
def compute_g(A_log: mx.array, a: mx.array, dt_bias: mx.array) -> mx.array:
    return mx.exp(-mx.exp(A_log.astype(mx.float32)) * nn.softplus(a.astype(mx.float32) + dt_bias.astype(mx.float32)))


def normalize_qk(
    q: mx.array, k: mx.array, *, inv_scale: float, eps: float = 1e-6
) -> Tuple[mx.array, mx.array]:
    """L2-normalize q/k and fold head_dim**-0.5 readout scale into q.

    Matches mlx-serve trunk/gdn.zig:
      q = (1 / dk) * rms_norm(q, ones, eps)
      k = (1 / sqrt(dk)) * rms_norm(k, ones, eps)
    """
    q = (inv_scale * inv_scale) * mx.fast.rms_norm(q, None, eps)
    k = inv_scale * mx.fast.rms_norm(k, None, eps)
    return q, k


def _make_gated_delta_kernel(has_mask: bool = False):
    if not mx.metal.is_available():
        return None
    mask_source = "mask[b_idx * T + t]" if has_mask else "true"
    source = f"""
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;

        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;

        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {{
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = static_cast<float>(i_state[s_idx]);
        }}

        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {{
          if ({mask_source}) {{
            float kv_mem = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {{
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = state[i] * static_cast<float>(g_[hv_idx]);
              kv_mem += state[i] * static_cast<float>(k_[s_idx]);
            }}
            kv_mem = simd_sum(kv_mem);

            auto delta = (static_cast<float>(v_[dv_idx]) - kv_mem) * static_cast<float>(beta_[hv_idx]);

            float out = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {{
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = state[i] + static_cast<float>(k_[s_idx]) * delta;
              out += state[i] * static_cast<float>(q_[s_idx]);
            }}
            out = simd_sum(out);
            if (thread_index_in_simdgroup == 0) {{
              y[dv_idx] = static_cast<InT>(out);
            }}
          }} else {{
            y[dv_idx] = static_cast<InT>(0);
          }}
          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }}
        for (int i = 0; i < n_per_t; ++i) {{
          auto s_idx = n_per_t * dk_idx + i;
          o_state[s_idx] = static_cast<StT>(state[i]);
        }}
    """
    inputs = ["q", "k", "v", "g", "beta", "state_in", "T"]
    if has_mask:
        inputs.append("mask")
    suffix = "_mask" if has_mask else ""
    return mx.fast.metal_kernel(
        name=f"fe_gated_delta_step{suffix}",
        input_names=inputs,
        output_names=["y", "state_out"],
        source=source,
    )


def _make_gated_delta_packed_kernel():
    """Scalar-gate Dk=128 specialization packing 8 value rows per SIMDgroup."""
    if not mx.metal.is_available():
        return None
    source = r"""
        constexpr int lanes_per_row = 4;
        constexpr int rows_per_simdgroup = 32 / lanes_per_row;
        constexpr int values_per_lane = Dk / lanes_per_row;
        constexpr int partials_per_lane = values_per_lane / 4;

        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);

        auto lane = thread_index_in_simdgroup;
        auto row_in_simdgroup = lane / lanes_per_row;
        auto lane_in_row = lane & (lanes_per_row - 1);
        auto row_group = thread_position_in_grid.y;
        auto dv_idx = row_group * rows_per_simdgroup + row_in_simdgroup;

        auto q_ = q + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
        auto k_ = k + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
        auto v_ = v + (b_idx * T * Hv + hv_idx) * Dv;
        y += (b_idx * T * Hv + hv_idx) * Dv;

        auto i_state = state_in + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;

        float state[values_per_lane];
        for (int i = 0; i < values_per_lane; ++i) {
          state[i] = static_cast<float>(i_state[i]);
        }

        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {
          float gt = static_cast<float>(g_[hv_idx]);

          float part[partials_per_lane];
          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] * gt;
              acc += state[e] * static_cast<float>(k_[e]);
            }
            part[pb] = acc;
          }
          float kv_mem =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          kv_mem += simd_shuffle_xor(kv_mem, 1);
          kv_mem += simd_shuffle_xor(kv_mem, 2);

          auto delta =
              (static_cast<float>(v_[dv_idx]) - kv_mem) *
              static_cast<float>(beta_[hv_idx]);

          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] + static_cast<float>(k_[e]) * delta;
              acc += state[e] * static_cast<float>(q_[e]);
            }
            part[pb] = acc;
          }
          float out =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          out += simd_shuffle_xor(out, 1);
          out += simd_shuffle_xor(out, 2);
          if (lane_in_row == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }

          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }

        for (int i = 0; i < values_per_lane; ++i) {
          o_state[i] = static_cast<StT>(state[i]);
        }
    """
    return mx.fast.metal_kernel(
        name="fe_gated_delta_step_packed_btree",
        input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
        output_names=["y", "state_out"],
        source=source,
    )


def _make_gated_delta_blocked_kernel():
    """Threadgroup-staged blocked-T Metal kernel for GDN prefill (T >= 64, Dk == 128, Dv % 32 == 0).

    Stages TB=32 tokens of k, q, v, g, beta cooperatively in threadgroup memory (256 threads =
    32 dv rows x 8 threads/row, 16 state elements per thread in float4[4] registers), eliminating
    repeated global reads of k/q across dv rows during chunked prefill.
    """
    source = """
        constexpr int DB = 32;
        constexpr int TB = 32;
        const int tid = thread_position_in_threadgroup.x;
        const int blk = threadgroup_position_in_grid.x;
        const int hv  = threadgroup_position_in_grid.y;
        const int b   = threadgroup_position_in_grid.z;
        const int hk  = hv / (Hv / Hk);
        const int dv0 = blk * DB;

        const int dvr = tid / 8;
        const int seg = tid % 8;
        const int d0  = seg * 16;

        threadgroup InT k_s[TB][Dk + 8];
        threadgroup InT q_s[TB][Dk + 8];
        threadgroup InT v_s[TB][DB + 8];
        threadgroup float g_s[TB];
        threadgroup float b_s[TB];

        auto k_base = k + ((size_t)b * T * Hk + hk) * Dk;
        auto q_base = q + ((size_t)b * T * Hk + hk) * Dk;
        auto v_base = v + ((size_t)b * T * Hv + hv) * Dv + dv0;
        const size_t krow = (size_t)Hk * Dk;

        float4 st[4];
        {
            const device vec<StT,4>* S_in = (const device vec<StT,4>*)(
                state_in + (((size_t)b * Hv + hv) * Dv + dv0 + dvr) * Dk + d0);
            for (int i = 0; i < 4; ++i) st[i] = float4(S_in[i]);
        }

        device InT* y_base = y + ((size_t)b * T * Hv + hv) * Dv + dv0;

        for (int t0 = 0; t0 < T; t0 += TB) {
            const int tt = min(TB, T - t0);
            for (int p = tid; p < tt * Dk; p += 256) {
                const int r = p / Dk, d = p % Dk;
                k_s[r][d] = k_base[(size_t)(t0 + r) * krow + d];
                q_s[r][d] = q_base[(size_t)(t0 + r) * krow + d];
            }
            for (int p = tid; p < tt * DB; p += 256) {
                const int r = p / DB, d = p % DB;
                v_s[r][d] = v_base[(size_t)(t0 + r) * Hv * Dv + d];
            }
            for (int p = tid; p < tt; p += 256) {
                g_s[p] = static_cast<float>(g[((size_t)b * T + t0 + p) * Hv + hv]);
                b_s[p] = static_cast<float>(beta[((size_t)b * T + t0 + p) * Hv + hv]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int t = 0; t < tt; ++t) {
                const float gt = g_s[t];
                const float bt = b_s[t];
                const threadgroup vec<InT,4>* k4 =
                    (const threadgroup vec<InT,4>*)&k_s[t][d0];
                const threadgroup vec<InT,4>* q4 =
                    (const threadgroup vec<InT,4>*)&q_s[t][d0];
                float4 kf[4];
                for (int i = 0; i < 4; ++i) kf[i] = float4(k4[i]);
                float4 p4 = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[i] *= gt;
                    p4 += st[i] * kf[i];
                }
                float part = p4.x + p4.y + p4.z + p4.w;
                part += simd_shuffle_down(part, 4);
                part += simd_shuffle_down(part, 2);
                part += simd_shuffle_down(part, 1);
                const float kv_mem = simd_shuffle(part, (tid % 32) / 8 * 8);
                const float delta = (static_cast<float>(v_s[t][dvr]) - kv_mem) * bt;

                float4 o4 = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[i] += kf[i] * delta;
                    o4 += st[i] * float4(q4[i]);
                }
                float out = o4.x + o4.y + o4.z + o4.w;
                out += simd_shuffle_down(out, 4);
                out += simd_shuffle_down(out, 2);
                out += simd_shuffle_down(out, 1);
                if (seg == 0) {
                    y_base[(size_t)(t0 + t) * Hv * Dv + dvr] = static_cast<InT>(out);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        {
            device vec<StT,4>* S_out = (device vec<StT,4>*)(
                state_out + (((size_t)b * Hv + hv) * Dv + dv0 + dvr) * Dk + d0);
            for (int i = 0; i < 4; ++i) S_out[i] = vec<StT,4>(st[i]);
        }
    """
    return mx.fast.metal_kernel(
        name="fe_gated_delta_blocked_t32",
        input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
        output_names=["y", "state_out"],
        source=source,
    )


def _make_gated_delta_capture_seq_kernel():
    """Verify-pass Metal GDN kernel emitting per-position `state_seq [T, B, Hv, Dv, Dk]`
    so partial-accept MTP/PLD rollback is a zero-compute slice (matches `gated_delta_seq_write.metal`)."""
    source = """
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;

        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;
        auto seq_base = (size_t)(n * Dv + dv_idx) * Dk;

        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = static_cast<float>(i_state[s_idx]);
        }

        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {
          float kv_mem = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] * static_cast<float>(g_[hv_idx]);
            kv_mem += state[i] * static_cast<float>(k_[s_idx]);
          }
          kv_mem = simd_sum(kv_mem);

          auto delta = (static_cast<float>(v_[dv_idx]) - kv_mem) * static_cast<float>(beta_[hv_idx]);

          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] + static_cast<float>(k_[s_idx]) * delta;
            out += state[i] * static_cast<float>(q_[s_idx]);
          }
          out = simd_sum(out);
          if (thread_index_in_simdgroup == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }
          if (t + 1 < T) {
            auto dst = state_seq + (size_t)t * (size_t)seq_stride + seq_base;
            for (int i = 0; i < n_per_t; ++i) {
              dst[n_per_t * dk_idx + i] = static_cast<StT>(state[i]);
            }
          }
          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          o_state[s_idx] = static_cast<StT>(state[i]);
        }
    """
    return mx.fast.metal_kernel(
        name="fe_gated_delta_capture_seq",
        input_names=["q", "k", "v", "g", "beta", "state_in", "T", "seq_stride"],
        output_names=["y", "state_seq", "state_out"],
        source=source,
    )


def _make_hc_write_group_norm_kernel():
    """Fused Metal kernel: `h_next = h + out * inj` AND grouped `rms_norm(h_next, w, eps)`
    in a single pass over `[N, HC, D]` (256 threads per `(row, hc_stream)` vector)."""
    source = """
        const int tid = thread_position_in_threadgroup.x; // 0..255
        const int sg  = tid / 32;                         // 0..7
        const int ln  = tid % 32;                         // 0..31
        const int hc_idx  = threadgroup_position_in_grid.y; // 0..HC-1
        const int row_idx = threadgroup_position_in_grid.z; // 0..N-1

        const size_t stream_off = ((size_t)row_idx * HC + hc_idx) * D;
        const size_t out_off    = (size_t)row_idx * D;
        const float inj_val = static_cast<float>(inj[(size_t)row_idx * HC + hc_idx]);

        const device InT* h_ptr   = h + stream_off;
        const device InT* o_ptr   = blk_out + out_off;
        const device InT* w_ptr   = norm_w + (size_t)hc_idx * D;
        device InT* hn_ptr        = h_next + stream_off;
        device InT* nrm_ptr       = normed + stream_off;

        float sq_sum = 0.0f;
        for (int d = tid; d < D; d += 256) {
            // Exact bf16 arithmetic matching hc_write: bf16(h + bf16(out * inj))
            InT add_v = static_cast<InT>(static_cast<float>(o_ptr[d]) * inj_val);
            InT hv = static_cast<InT>(static_cast<float>(h_ptr[d]) + static_cast<float>(add_v));
            hn_ptr[d] = hv;
            float fv = static_cast<float>(hv);
            sq_sum += fv * fv;
        }
        sq_sum = simd_sum(sq_sum);
        threadgroup float sg_sums[8];
        if (ln == 0) sg_sums[sg] = sq_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        if (sg == 0) {
            total = (ln < 8) ? sg_sums[ln] : 0.0f;
            total = simd_sum(total);
            if (ln == 0) sg_sums[0] = 1.0f / metal::precise::sqrt(total / (float)D + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sg_sums[0];
        for (int d = tid; d < D; d += 256) {
            InT nv = static_cast<InT>(static_cast<float>(hn_ptr[d]) * inv_rms);
            nrm_ptr[d] = static_cast<InT>(static_cast<float>(nv) * static_cast<float>(w_ptr[d]));
        }
    """
    return mx.fast.metal_kernel(
        name="fe_hc_write_group_norm",
        input_names=["h", "blk_out", "inj", "norm_w", "eps"],
        output_names=["h_next", "normed"],
        source=source,
    )


def _make_moe_router_topk_kernel():
    """Single-dispatch Metal MoE router: precise softmax + top-K (lowest-index tie-break) + bf16 renorm.
    Matches `mlx-serve` `router.fmt.metal` arithmetic bit-for-bit."""
    source = """
        const int tid = thread_position_in_threadgroup.x; // 0..255
        const int sg  = tid / 32;
        const int ln  = tid % 32;
        const int row = threadgroup_position_in_grid.y;

        const device InT* row_in = logits + (size_t)row * NE;
        threadgroup float vals[NE];
        threadgroup float sg_buf[8];
        threadgroup int   sg_idx[8];

        float tmax = -INFINITY;
        for (int e = tid; e < NE; e += 256) {
            float v = static_cast<float>(row_in[e]);
            vals[e] = v;
            if (v > tmax) tmax = v;
        }
        tmax = simd_max(tmax);
        if (ln == 0) sg_buf[sg] = tmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float m = (ln < 8) ? sg_buf[ln] : -INFINITY;
            m = simd_max(m);
            if (ln == 0) sg_buf[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float row_max = sg_buf[0];

        float tsum = 0.0f;
        for (int e = tid; e < NE; e += 256) {
            float p = metal::precise::exp(vals[e] - row_max);
            vals[e] = p;
            tsum += p;
        }
        tsum = simd_sum(tsum);
        if (ln == 0) sg_buf[sg] = tsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float s = (ln < 8) ? sg_buf[ln] : 0.0f;
            s = simd_sum(s);
            if (ln == 0) sg_buf[0] = 1.0f / s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_sum = sg_buf[0];

        // Round softmax probs to InT (bf16) matching mx.softmax(logits, precise=True)
        for (int e = tid; e < NE; e += 256) {
            vals[e] = static_cast<float>(static_cast<InT>(vals[e] * inv_sum));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Select top-K by raw logit (exact tie-break to lowest index)
        threadgroup float raw_l[NE];
        for (int e = tid; e < NE; e += 256) raw_l[e] = static_cast<float>(row_in[e]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup int   picked_i[TK];
        threadgroup float picked_w[TK];

        for (int k = 0; k < TK; ++k) {
            float best_v = -INFINITY;
            int   best_i = NE;
            for (int e = tid; e < NE; e += 256) {
                float v = raw_l[e];
                if (v > best_v || (v == best_v && e < best_i)) {
                    best_v = v;
                    best_i = e;
                }
            }
            // Reduce within simdgroup
            for (int off = 16; off > 0; off >>= 1) {
                float ov = simd_shuffle_down(best_v, off);
                int   oi = simd_shuffle_down(best_i, off);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (ln == 0) {
                sg_buf[sg] = best_v;
                sg_idx[sg] = best_i;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float bv = -INFINITY;
                int   bi = NE;
                for (int s = 0; s < 8; ++s) {
                    if (sg_buf[s] > bv || (sg_buf[s] == bv && sg_idx[s] < bi)) {
                        bv = sg_buf[s];
                        bi = sg_idx[s];
                    }
                }
                picked_i[k] = bi;
                picked_w[k] = vals[bi];
                raw_l[bi] = -INFINITY;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid < TK) {
            // Renormalize top-K weights in bf16 (matching MLX bf16 sum: top_w / top_w.sum(-1))
            InT sum_bf = static_cast<InT>(0.0f);
            for (int k = 0; k < TK; ++k) {
                sum_bf = static_cast<InT>(static_cast<float>(sum_bf) + picked_w[k]);
            }
            out_idx[(size_t)row * TK + tid] = static_cast<uint32_t>(picked_i[tid]);
            out_w[(size_t)row * TK + tid] = static_cast<InT>(picked_w[tid] / static_cast<float>(sum_bf));
        }
    """
    return mx.fast.metal_kernel(
        name="fe_moe_router_topk",
        input_names=["logits"],
        output_names=["out_idx", "out_w"],
        source=source,
    )


def _make_moe_unsort_weighted_sum_kernel():
    """Fused Metal gather + weighted expert sum for sorted SwitchGLU (`S > 1`).
    Eliminates materializing `[N*K, D]` `out_flat` (105 MB/layer = 5 GB/chunk!)."""
    source = """
        const int d = thread_position_in_grid.x;
        const int t = thread_position_in_grid.y;
        if (d >= D || t >= N) return;
        float acc = 0.0f;
        const size_t base = (size_t)t * TK;
        for (int k = 0; k < TK; ++k) {
            uint32_t src_row = inv_order[base + k];
            InT prod = static_cast<InT>(
                static_cast<float>(out_sorted[(size_t)src_row * D + d]) *
                static_cast<float>(weights[base + k])
            );
            acc += static_cast<float>(prod);
        }
        out[(size_t)t * D + d] = static_cast<InT>(acc);
    """
    return mx.fast.metal_kernel(
        name="fe_moe_unsort_weighted_sum",
        input_names=["out_sorted", "inv_order", "weights"],
        output_names=["out"],
        source=source,
    )


_KERNELS_INIT = False
_GDN_KERNEL = None
_GDN_KERNEL_MASKED = None
_GDN_KERNEL_PACKED = None
_GDN_KERNEL_BLOCKED = None
_GDN_KERNEL_CAPTURE_SEQ = None
_HC_WRITE_NORM_KERNEL = None
_MOE_ROUTER_KERNEL = None
_MOE_UNSORT_SUM_KERNEL = None


def _ensure_kernels() -> None:
    global _KERNELS_INIT, _GDN_KERNEL, _GDN_KERNEL_MASKED, _GDN_KERNEL_PACKED
    global _GDN_KERNEL_BLOCKED, _GDN_KERNEL_CAPTURE_SEQ
    global _HC_WRITE_NORM_KERNEL, _MOE_ROUTER_KERNEL, _MOE_UNSORT_SUM_KERNEL
    if _KERNELS_INIT:
        return
    _KERNELS_INIT = True
    if mx.metal.is_available():
        _GDN_KERNEL = _make_gated_delta_kernel(has_mask=False)
        _GDN_KERNEL_MASKED = _make_gated_delta_kernel(has_mask=True)
        _GDN_KERNEL_PACKED = _make_gated_delta_packed_kernel()
        _GDN_KERNEL_BLOCKED = _make_gated_delta_blocked_kernel()
        _GDN_KERNEL_CAPTURE_SEQ = _make_gated_delta_capture_seq_kernel()
        _HC_WRITE_NORM_KERNEL = _make_hc_write_group_norm_kernel()
        _MOE_ROUTER_KERNEL = _make_moe_router_topk_kernel()
        _MOE_UNSORT_SUM_KERNEL = _make_moe_unsort_weighted_sum_kernel()


@mx.compile
def _gated_delta_step_ops(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
    mask: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    old_state = state
    state = state * g[..., None, None]
    kv_mem = (state * k[..., None, :]).sum(axis=-1)
    delta = (v.astype(mx.float32) - kv_mem) * beta[..., None].astype(mx.float32)
    state = state + k[..., None, :].astype(mx.float32) * delta[..., None]
    y = (state * q[..., None, :].astype(mx.float32)).sum(axis=-1)
    if mask is not None:
        m = mx.expand_dims(mask, axis=(1, 2, 3))
        state = mx.where(m, state, old_state)
        y = mx.where(mask[:, None, None], y, 0.0)
    return y.astype(q.dtype), state


def gated_delta_ops(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: Optional[mx.array] = None,
    mask: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    if (rep := Hv // Hk) > 1:
        q = mx.repeat(q, rep, axis=-2)
        k = mx.repeat(k, rep, axis=-2)
    ys = []
    for t in range(T):
        y, state = _gated_delta_step_ops(
            q[:, t],
            k[:, t],
            v[:, t],
            g[:, t],
            beta[:, t],
            state,
            None if mask is None else mask[:, t],
        )
        ys.append(y)
    return mx.stack(ys, axis=1), state


def gated_delta_update(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    a: mx.array,
    b: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    state: Optional[mx.array] = None,
    mask: Optional[mx.array] = None,
    *,
    use_kernel: bool = True,
) -> Tuple[mx.array, mx.array]:
    """Gated DeltaNet recurrence supporting arbitrary batch size B and length T."""
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    # Exact match of mlx-serve trunk/gdn.zig:497-501: beta computed directly in bf16
    beta = mx.sigmoid(b)
    g = compute_g(A_log, a, dt_bias)
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)

    if (
        not use_kernel
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or Dk < 32
        or Dk % 32 != 0
    ):
        return gated_delta_ops(q, k, v, g, beta, state, mask)

    _ensure_kernels()
    blocked_ok = (
        mask is None
        and _GDN_KERNEL_BLOCKED is not None
        and T >= 64
        and Dk == 128
        and Dv % 32 == 0
        and q.dtype in (mx.bfloat16, mx.float16)
        and g.dtype == mx.float32
        and state.dtype == mx.float32
    )
    packed_ok = (
        mask is None
        and _GDN_KERNEL_PACKED is not None
        and Dk == 128
        and Dv % 8 == 0
        and g.dtype == mx.float32
        and state.dtype == mx.float32
    )
    if blocked_ok:
        kernel = _GDN_KERNEL_BLOCKED
        inputs = [q, k, v, g, beta, state, T]
        grid = (256 * (Dv // 32), Hv, B)
        threadgroup = (256, 1, 1)
    elif packed_ok:
        kernel = _GDN_KERNEL_PACKED
        inputs = [q, k, v, g, beta, state, T]
        grid = (32, Dv // 8, B * Hv)
        threadgroup = (32, 2, 1)
    else:
        kernel = _GDN_KERNEL_MASKED if mask is not None else _GDN_KERNEL
        if kernel is None:
            return gated_delta_ops(q, k, v, g, beta, state, mask)
        inputs = [q, k, v, g, beta, state, T]
        if mask is not None:
            inputs.append(mask)
        grid = (32, Dv, B * Hv)
        threadgroup = (32, 4, 1)

    return kernel(
        inputs=inputs,
        template=[
            ("InT", q.dtype),
            ("StT", state.dtype),
            ("Dk", Dk),
            ("Dv", Dv),
            ("Hk", Hk),
            ("Hv", Hv),
        ],
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=[(B, T, Hv, Dv), state.shape],
        output_dtypes=[q.dtype, state.dtype],
    )


def gated_delta_update_capture_seq(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    a: mx.array,
    b: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    state: Optional[mx.array] = None,
    *,
    use_kernel: bool = True,
) -> Tuple[mx.array, mx.array, Optional[mx.array]]:
    """Verify-pass GDN recurrence returning `(y, final_state, state_seq)` where
    `state_seq[t]` holds the state after token `t` (`0 <= t < T-1`) for O(1) slice rollback."""
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    beta = mx.sigmoid(b)
    g = compute_g(A_log, a, dt_bias)
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)

    _ensure_kernels()
    if (
        not use_kernel
        or T <= 1
        or _GDN_KERNEL_CAPTURE_SEQ is None
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or Dk < 32
        or Dk % 32 != 0
    ):
        y, new_s = gated_delta_update(
            q, k, v, a, b, A_log, dt_bias, state=state, use_kernel=use_kernel
        )
        return y, new_s, None

    seq_stride = B * Hv * Dv * Dk
    y, state_seq, state_out = _GDN_KERNEL_CAPTURE_SEQ(
        inputs=[q, k, v, g, beta, state, T, seq_stride],
        template=[
            ("InT", q.dtype),
            ("StT", state.dtype),
            ("Dk", Dk),
            ("Dv", Dv),
            ("Hk", Hk),
            ("Hv", Hv),
        ],
        grid=(32, Dv, B * Hv),
        threadgroup=(32, 4, 1),
        output_shapes=[(B, T, Hv, Dv), (T, B, Hv, Dv, Dk), state.shape],
        output_dtypes=[q.dtype, state.dtype, state.dtype],
    )
    return y, state_out, state_seq


def fused_hc_write_group_norm(
    h: mx.array,
    blk_out: mx.array,
    inj: mx.array,
    norm_w: mx.array,
    hc: int,
    d: int,
    eps: float,
) -> Tuple[mx.array, mx.array]:
    """Single-pass Metal `h_next = h + blk_out * inj` + grouped `rms_norm(h_next, norm_w, eps)`."""
    _ensure_kernels()
    if (
        _HC_WRITE_NORM_KERNEL is None
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    ):
        h_next = compiled_hc_write(h, blk_out, inj)
        return h_next, compiled_group_rmsnorm(h_next, norm_w, d, eps)
    B, S, _ = h.shape
    N = B * S
    h_next, normed = _HC_WRITE_NORM_KERNEL(
        inputs=[h, blk_out, inj, norm_w, mx.array(eps, dtype=mx.float32)],
        template=[("InT", h.dtype), ("HC", hc), ("D", d)],
        grid=(256, hc, N),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, S, hc * d), (B, S, hc * d)],
        output_dtypes=[h.dtype, h.dtype],
    )
    return h_next, normed


def fused_moe_router_topk(logits: mx.array, top_k: int) -> Tuple[mx.array, mx.array]:
    """Single-dispatch Metal MoE router matching `compiled_moe_route` bit-for-bit."""
    _ensure_kernels()
    ne = logits.shape[-1]
    if (
        _MOE_ROUTER_KERNEL is None
        or ne > 1024
        or top_k > 16
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    ):
        return compiled_moe_route(logits, top_k)
    prefix = logits.shape[:-1]
    rows = 1
    for dim in prefix:
        rows *= dim
    idx_flat, w_flat = _MOE_ROUTER_KERNEL(
        inputs=[logits.reshape(rows, ne)],
        template=[("InT", logits.dtype), ("NE", ne), ("TK", top_k)],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, top_k), (rows, top_k)],
        output_dtypes=[mx.uint32, logits.dtype],
    )
    return idx_flat.reshape(*prefix, top_k), w_flat.reshape(*prefix, top_k)


def fused_moe_unsort_weighted_sum(
    out_sorted: mx.array, inv_order: mx.array, weights: mx.array
) -> mx.array:
    """Fused Metal gather + weighted sum directly from sorted expert outputs (`[N*K, 1, D]`)."""
    _ensure_kernels()
    prefix = weights.shape[:-1]
    tk = weights.shape[-1]
    d = out_sorted.shape[-1]
    n = 1
    for dim in prefix:
        n *= dim
    if (
        _MOE_UNSORT_SUM_KERNEL is None
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    ):
        out_flat = out_sorted[inv_order].squeeze(-2).reshape(*prefix, tk, d)
        return (out_flat * weights[..., None]).sum(axis=-2)
    out_2d = out_sorted.reshape(n * tk, d)
    inv_u32 = inv_order.astype(mx.uint32).reshape(n * tk)
    w_2d = weights.reshape(n, tk)
    gx = ((d + 255) // 256) * 256
    (res,) = _MOE_UNSORT_SUM_KERNEL(
        inputs=[out_2d, inv_u32, w_2d],
        template=[("InT", out_sorted.dtype), ("N", n), ("TK", tk), ("D", d)],
        grid=(gx, n, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n, d)],
        output_dtypes=[out_sorted.dtype],
    )
    return res.reshape(*prefix, d)


# ---- Compiled elementwise primitives (enabled when FE_FUSED_KERNELS=1) ----


@mx.compile
def compiled_group_rmsnorm(
    x: mx.array, weight: mx.array, group_size: int, eps: float
) -> mx.array:
    shape = x.shape
    y = x.reshape(*shape[:-1], -1, group_size)
    y = mx.fast.rms_norm(y, None, eps=eps).reshape(shape)
    return y * weight


@mx.compile
def compiled_rmsnorm_gated_sigmoid(
    x: mx.array, weight: mx.array, gate: mx.array, eps: float
) -> mx.array:
    # Exact match of mlx-serve trunk/gdn.zig:672-681: bf16 rms_norm * bf16 sigmoid(gate)
    out = mx.fast.rms_norm(x, weight, eps=eps)
    return out * mx.sigmoid(gate)


@mx.compile
def compiled_rmsnorm_gated_silu(
    x: mx.array, weight: mx.array, gate: mx.array, eps: float
) -> mx.array:
    out = mx.fast.rms_norm(x, weight, eps=eps)
    return out * nn.silu(gate)


@mx.compile
def compiled_hc_down_silu(down: mx.array, hc: int) -> mx.array:
    return nn.silu(down / hc)


@mx.compile
def compiled_hc_mix(
    normed: mx.array, w_up: mx.array, hc: int, d: int
) -> mx.array:
    w = mx.sigmoid(w_up).reshape(*w_up.shape[:-1], hc, d)
    return (w * normed.reshape(*normed.shape[:-1], hc, d)).mean(axis=-2)


@mx.compile
def compiled_hc_inj_scale(raw_inj: mx.array, hc: int) -> mx.array:
    return 2.0 * mx.sigmoid(raw_inj / hc)


@mx.compile
def compiled_hc_write(
    hyper: mx.array, x: mx.array, inject: mx.array
) -> mx.array:
    return hyper + (x[..., None, :] * inject[..., None]).reshape(*x.shape[:-1], -1)


@mx.compile
def compiled_mul_sigmoid(out: mx.array, gate: mx.array) -> mx.array:
    return out * mx.sigmoid(gate)


def compiled_swiglu_split(gu: mx.array) -> mx.array:
    # Uncompiled to avoid @mx.compile fast-math bf16 -6.84375 rounding drift (mlx-serve fused_activations.zig:22-36)
    mid = gu.shape[-1] // 2
    return nn.silu(gu[..., :mid]) * gu[..., mid:]


@mx.compile
def compiled_moe_route(logits: mx.array, top_k: int) -> Tuple[mx.array, mx.array]:
    # Exact match of mlx-serve sdk/blocks/moe/routing.zig:15-58:
    # full-512 softmax(precise=True) in bf16 -> gather top-k -> renormalize in bf16.
    idx = mx.argpartition(-logits, top_k - 1, axis=-1)[..., :top_k]
    probs = mx.softmax(logits, axis=-1, precise=True)
    top_w = mx.take_along_axis(probs, idx, axis=-1)
    w = top_w / top_w.sum(axis=-1, keepdims=True)
    return idx, w


@mx.compile
def compiled_moe_combine(
    routed: mx.array, w: mx.array, shared_gate: mx.array, shared_out: mx.array
) -> mx.array:
    # Weighted sum in activation dtype (bf16), matching mlx-serve trunk/moe.zig
    out = (routed * w[..., None]).sum(axis=-2)
    return out + mx.sigmoid(shared_gate) * shared_out
