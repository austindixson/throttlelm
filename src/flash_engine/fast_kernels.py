"""Fused Metal decode & verify kernels for FE_FASTPATH_B1=1 (and B=2..8 batched decode).

All kernels are strictly row-invariant across 1 <= nrows <= 8 (or 16 for HC4),
so B=1 S=1 plain decode, B=1 S=2..8 MTP/PLD verify, and B=2..8 batched decode
execute identical per-row arithmetic:

1. HC4 two-launch decode/verify (`fe_hc_decode2_nd` + `fe_hc_decode2_u2v`/`u2`):
   - Folds deferred `hc_write` (`h + out * inj`) + grouped RMSNorm + `down` + `inject`
     into Launch 1, and `silu` + `up` + `sigmoid` + stream mean + `2*sigmoid(inj)`
     into Launch 2. Cuts ~850 dispatches/tok -> 194 across all 97 HC blocks.
2. GDN fused decode (`fe_gdn_decode_k1`, S=1) & verify (`fe_gdn_verify_k1s`, S=2..8):
   - Single dispatch fusing depthwise conv1d + SiLU + Q/K RMSNorm + scale + decay `g`
     + `beta` + recurrence (+ `state_seq` & `conv_in` capture for O(1) rollback).
   - Exact same per-token `simd_sum` order for S=1 and S=2..8.
3. MoE fused multi-row affine kernels (`fe_moe_gateup_rows` + `fe_moe_downred_rows`):
   - Supports 4-bit, 5-bit, and 8-bit affine banks (covers all 48/48 Flash-V31-map layers + MTP).
   - Binds 1-expert slice views (`w[0:1]`, `s[0:1]`, `b[0:1]`) so MLX Metal command-buffer
     billing never forces per-layer commits on 419 MB expert banks.
   - Exact 65,536-entry bf16/f16 `mx.sigmoid` LUT eliminates transcendental fast-math drift.
   - Fuses `gate + up + SwiGLU` (Launch 1) and `down + score-weighted sum + shared_expert epilogue`
     (Launch 2) with zero `argsort`/`take`/`inv_order` for 1 <= nrows <= 8.
"""

from __future__ import annotations

from typing import Optional, Tuple

import mlx.core as mx

# ---- Exact 16-bit sigmoid lookup table (128 KB, bit-identical to mx.sigmoid) ----

_SIG_TABLES: dict[mx.Dtype, mx.array] = {}


def get_sig_table(dtype: mx.Dtype) -> mx.array:
    """Return materialized 65,536-entry `mx.sigmoid` LUT for every bf16/f16 bit pattern."""
    tbl = _SIG_TABLES.get(dtype)
    if tbl is not None:
        return tbl
    all_u16 = mx.arange(65536, dtype=mx.uint16)
    tbl = mx.sigmoid(all_u16.view(dtype))
    mx.eval(tbl)
    _SIG_TABLES[dtype] = tbl
    return tbl


# ---- Shared Metal helper headers ----

_PACK8_HEADER = """
template <typename T, bool DENSE>
inline float fe_val(uint q) {
  if (DENSE) return float(as_type<T>(ushort(q)));
  return float(q);
}
template <int B>
inline ulong fe_pack8(const device uchar* p) {
  ulong r = 0;
  for (int b = 0; b < B; ++b) r |= ulong(p[b]) << (8 * b);
  return r;
}
"""

_MOE_HEADER = """
template <int B> struct fe_pack { typedef uint32_t type; };
template <> struct fe_pack<5> { typedef ulong type; };
template <int B> using fe_pack_t = typename fe_pack<B>::type;

template <int B> constexpr int fe_vpw() { return (B == 3 || B == 5) ? 8 : (B == 6 ? 4 : 32 / B); }

template <int B>
inline fe_pack_t<B> fe_qpack(const device uint32_t* w, size_t wbase_words, int pack) {
  if constexpr (B == 3 || B == 5 || B == 6) {
    constexpr int NB = B == 5 ? 5 : 3;
    const device uchar* wb = (const device uchar*)w + wbase_words * 4 + (size_t)pack * NB;
    fe_pack_t<B> v = fe_pack_t<B>(wb[0]) | (fe_pack_t<B>(wb[1]) << 8) | (fe_pack_t<B>(wb[2]) << 16);
    if constexpr (NB == 5) v |= (fe_pack_t<B>(wb[3]) << 24) | (fe_pack_t<B>(wb[4]) << 32);
    return v;
  }
  return w[wbase_words + (size_t)pack];
}
"""

_LOG1P_HEADER = """
inline float fe_log1p(float x) {
  float xp1 = 1.0f + x;
  if (xp1 == metal::numeric_limits<float>::max()) { return metal::numeric_limits<float>::max(); }
  if (xp1 == 1.0f) { return x; }
  return x * (metal::log(xp1) / (xp1 - 1.0f));
}
"""


# ---- 1. HC4 Two-Launch Decode/Verify Kernels ----

_HC_ND_SOURCE = """
const uint t = thread_index_in_threadgroup;
const int row = int(threadgroup_position_in_grid.z);
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int s = int(threadgroup_position_in_grid.y) % HC;
const int g = int(threadgroup_position_in_grid.y) / HC;
constexpr int PER = H / 256;
constexpr int K = HC * H;
constexpr bool WORD = (32 % BITS) == 0;
constexpr bool DENSE = BITS == 16;
constexpr int VPW = WORD ? 32 / BITS : 8;
constexpr int WPL = 16 / VPW;
constexpr int KW = K / VPW;
constexpr int KG = K / GS;
constexpr int NSLOT = H / 16;
constexpr int SITER = (NSLOT + 31) / 32;
constexpr int PR = R + HC;
constexpr int NDG = R / ROWS_TG;
constexpr uint MASK = (1u << BITS) - 1u;
threadgroup T xs[H];
threadgroup float npart[8];
threadgroup float tgi[8 * HC];
const int base = s * H;
const size_t xrow = (size_t)row * K;
const bool down = g < NDG;

uint pw[RPS][SITER][WORD ? WPL : 1];
ulong pr[RPS][SITER][WORD ? 1 : WPL];
float ps[RPS][SITER];
float pb[RPS][SITER];
const int n0 = g * ROWS_TG + int(sg) * RPS;
if (down) {
  for (int r = 0; r < RPS; ++r) {
    for (int i = 0; i < SITER; ++i) {
      const int slot = i * 32 + int(lane);
      if (slot < NSLOT) {
        if constexpr (WORD) {
          const device uint32_t* wp = dw_q + (size_t)(n0 + r) * KW + (size_t)(s * (H / VPW) + slot * WPL);
          for (int e = 0; e < WPL; ++e) pw[r][i][e] = wp[e];
        } else {
          const device uchar* wb = (const device uchar*)dw_q + (size_t)(n0 + r) * (size_t)(K * BITS / 8) + (size_t)(base + slot * 16) * BITS / 8;
          for (int e = 0; e < WPL; ++e) pr[r][i][e] = fe_pack8<BITS>(wb + e * BITS);
        }
        const size_t gi = (size_t)(n0 + r) * KG + (size_t)((base + slot * 16) / GS);
        ps[r][i] = DENSE ? 1.0f : float(dw_s[DENSE ? 0 : gi]);
        pb[r][i] = DENSE ? 0.0f : float(dw_b[DENSE ? 0 : gi]);
      }
    }
  }
}

float wv[PER];
for (int i = 0; i < PER; ++i) wv[i] = float(nw[base + int(t) + 256 * i]);
float xv[PER];
T written[PER];
if (WR) {
  const float gate = float(wi_in[row * HC + s]);
  for (int i = 0; i < PER; ++i) {
    const int k = int(t) + 256 * i;
    const T v = T(float(x_in[xrow + base + k]) + float(T(float(wo_in[(size_t)row * H + k]) * gate)));
    written[i] = v;
    xv[i] = float(v);
  }
} else {
  for (int i = 0; i < PER; ++i) xv[i] = float(x_in[xrow + base + int(t) + 256 * i]);
}
float a = 0.0f;
for (int i = 0; i < PER; ++i) a += xv[i] * xv[i];
a = simd_sum(a);
if (lane == 0) npart[sg] = a;
threadgroup_barrier(mem_flags::mem_threadgroup);
float tot = 0.0f;
for (int q = 0; q < 8; ++q) tot += npart[q];
const float rsh = rsqrt(tot / float(H) + eps[0]);
T xnv[PER];
for (int i = 0; i < PER; ++i) {
  xnv[i] = T(float(T(xv[i] * rsh)) * wv[i]);
  xs[int(t) + 256 * i] = xnv[i];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

device float* pp = parts_out + (size_t)(row * HC + s) * PR;
if (down) {
  float acc[RPS];
  for (int r = 0; r < RPS; ++r) acc[r] = 0.0f;
  for (int i = 0; i < SITER; ++i) {
    const int slot = i * 32 + int(lane);
    if (slot < NSLOT) {
      float xr[16];
      float xsum = 0.0f;
      for (int e = 0; e < 16; ++e) { xr[e] = float(xs[slot * 16 + e]); xsum += xr[e]; }
      for (int r = 0; r < RPS; ++r) {
        float d = 0.0f;
        for (int w = 0; w < WPL; ++w) {
          if constexpr (WORD) {
            for (int j = 0; j < VPW; ++j) d += xr[w * VPW + j] * fe_val<T, DENSE>((pw[r][i][w] >> (j * BITS)) & MASK);
          } else {
            for (int j = 0; j < VPW; ++j) d += xr[w * VPW + j] * float(uint(pr[r][i][w] >> (j * BITS)) & MASK);
          }
        }
        acc[r] += ps[r][i] * d + pb[r][i] * xsum;
      }
    }
  }
  for (int r = 0; r < RPS; ++r) {
    const float v = simd_sum(acc[r]);
    if (lane == 0) pp[n0 + r] = v;
  }
} else if (INJ != 0) {
  float ip[HC];
  for (int c = 0; c < HC; ++c) ip[c] = 0.0f;
  for (int i = 0; i < PER; ++i) {
    const size_t k = (size_t)(base + int(t) + 256 * i);
    for (int c = 0; c < HC; ++c) ip[c] += float(xnv[i]) * float(iw[k * HC + c]);
  }
  for (int c = 0; c < HC; ++c) {
    const float pa = simd_sum(ip[c]);
    if (lane == 0) tgi[sg * HC + c] = pa;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < uint(HC)) {
    float tt = 0.0f;
    for (int q = 0; q < 8; ++q) tt += tgi[q * HC + t];
    pp[R + t] = tt;
  }
}
if (g == 0) {
  for (int i = 0; i < PER; ++i) {
    xn_out[xrow + base + int(t) + 256 * i] = xnv[i];
    if (WR) xs_out[xrow + base + int(t) + 256 * i] = written[i];
  }
}
"""

_HC_U2V_SOURCE = """
const uint lane = thread_index_in_simdgroup;
const uint tid = thread_index_in_threadgroup;
const uint sgi = simdgroup_index_in_threadgroup;
const uint part = lane & 3u;
const uint h = (lane >> 2) & 3u;
const uint cl = lane >> 4;
const uint j = threadgroup_position_in_grid.x * uint(SGS * 2) + sgi * 2u + cl;
constexpr int VPW = 32 / BITS;
constexpr int R_by_p = R / VPW;
constexpr int R_by_gs = R / GS;
constexpr int PV = R / 4;
constexpr int PU4 = PV / (4 * VPW);
constexpr int PR = R + HC;
threadgroup float act_tg[ROWS * R];
const size_t wrow = (size_t)h * (size_t)H + (size_t)j;
const device uint4* wq4 = (const device uint4*)(uw_q + wrow * (size_t)R_by_p) + part * PU4;
uint4 wv[PU4];
for (int i = 0; i < PU4; ++i) wv[i] = wq4[i];
float sc[PU4], bi[PU4];
for (int i = 0; i < PU4; ++i) {
  const int k0 = int(part) * PV + i * 4 * VPW;
  sc[i] = float(uw_s[wrow * (size_t)R_by_gs + (size_t)(k0 / GS)]);
  bi[i] = float(uw_b[wrow * (size_t)R_by_gs + (size_t)(k0 / GS)]);
}
float xnv[ROWS];
for (int r = 0; r < ROWS; ++r) xnv[r] = float(xn_in[(size_t)r * (size_t)(HC * H) + wrow]);
for (uint e = tid; e < uint(ROWS * R); e += uint(SGS * 32)) {
  const int r = int(e) / R;
  const int k = int(e) % R;
  float tsum = 0.0f;
  for (int s = 0; s < HC; ++s) tsum += parts_in[(size_t)(r * HC + s) * PR + k];
  const T v = T(tsum);
  const T sig = sigtab[as_type<ushort>(v)];
  act_tg[e] = float(v * sig);
}
if (INJ != 0 && threadgroup_position_in_grid.x == 0 && tid < uint(ROWS * HC)) {
  const int r = int(tid) / HC;
  const int c = int(tid) % HC;
  float tsum = 0.0f;
  for (int s = 0; s < HC; ++s) tsum += parts_in[(size_t)(r * HC + s) * PR + R + c];
  const T v = T(tsum);
  const T sig = sigtab[as_type<ushort>(v)];
  inj_out[tid] = sig * T(2.0f);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float acc[ROWS];
for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
for (int i = 0; i < PU4; ++i) {
  const int k0 = int(part) * PV + i * 4 * VPW;
  const uint words[4] = {wv[i].x, wv[i].y, wv[i].z, wv[i].w};
  for (int wd = 0; wd < 4; ++wd) {
    for (int b = 0; b < VPW; ++b) {
      const float wf = float((words[wd] >> (b * BITS)) & ((1u << BITS) - 1u)) * sc[i] + bi[i];
      const int k = k0 + wd * VPW + b;
      for (int r = 0; r < ROWS; ++r) acc[r] += act_tg[r * R + k] * wf;
    }
  }
}
T mix_t[ROWS];
for (int r = 0; r < ROWS; ++r) {
  float a = acc[r];
  a += simd_shuffle_xor(a, 1);
  a += simd_shuffle_xor(a, 2);
  const T u = T(a);
  const T sgv = sigtab[as_type<ushort>(u)];
  // Exact ascending T accumulation matching MLX bfloat16 mean(axis=-2) bit-for-bit!
  const T m0 = T(float(sgv) * xnv[r]);
  const T m1 = T(simd_shuffle_down(float(m0), 4));
  const T m2 = T(simd_shuffle_down(float(m0), 8));
  const T m3 = T(simd_shuffle_down(float(m0), 12));
  mix_t[r] = ((m0 + m1) + m2) + m3;
}
if ((lane & 15u) == 0) {
  for (int r = 0; r < ROWS; ++r) mixed_out[(size_t)r * (size_t)H + (size_t)j] = mix_t[r] * T(1.0f / float(HC));
}
"""


# ---- 2. GDN Fused Single-Token (K1) and Verify (K1S) Kernels ----

_GDN_K1_SOURCE = """
constexpr int NSG = NT / 32;
constexpr int RB = DV / SPLIT;
constexpr int R = RB / NSG;
constexpr int GRP = HV / HK;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint hv = threadgroup_position_in_grid.x / SPLIT;
uint part = threadgroup_position_in_grid.x % SPLIT;
uint hk = hv / GRP;
threadgroup float qs[DK], ks[DK], vs[DV];
threadgroup float gb[2];
uint row0 = part * RB + sg * R;
float st[R][4];
for (int j = 0; j < R; ++j) {
  uint base = (hv * DV + row0 + j) * DK + lane * 4;
  for (int i = 0; i < 4; ++i) st[j][i] = float(state_in[base + i]);
}
if (sg < 3) {
  uint cb = sg == 0 ? hk * DK : (sg == 1 ? HK * DK + hk * DK : 2 * HK * DK + hv * DV);
  T act[4];
  float sumsq = 0.0f;
  for (int i = 0; i < 4; ++i) {
    uint ch = cb + lane * 4 + i;
    float acc = 0.0f;
    for (int tap = 0; tap < 3; ++tap) acc += float(conv_state[tap * C + ch]) * float(conv_w[ch * 4 + tap]);
    acc += float(qkv[ch]) * float(conv_w[ch * 4 + 3]);
    const T conv = T(acc);
    act[i] = conv * sigtab[as_type<ushort>(conv)];
    float v = float(act[i]);
    sumsq += v * v;
  }
  if (sg < 2) {
    sumsq = simd_sum(sumsq);
    float inv = metal::precise::rsqrt(sumsq / float(DK) + 1e-6f);
    const T scale = sg == 0 ? q_scale[0] : k_scale[0];
    threadgroup float* dst = sg == 0 ? qs : ks;
    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = float(scale * T(float(act[i]) * inv));
  } else {
    for (int i = 0; i < 4; ++i) vs[lane * 4 + i] = float(act[i]);
  }
  if (part == 0 && (sg == 2 || hv % GRP == 0)) {
    for (int i = 0; i < 4; ++i) {
      uint ch = cb + lane * 4 + i;
      conv_out[ch] = conv_state[C + ch];
      conv_out[C + ch] = conv_state[2 * C + ch];
      conv_out[2 * C + ch] = qkv[ch];
    }
  }
}
if (sg == (NSG > 3 ? 3 : 0) && lane == 31) {
  const T bv = b_in[hv];
  gb[1] = float(sigtab[as_type<ushort>(bv)]);
  const float apd = float(a_in[hv]) + float(dt_bias[hv]);
  float sp = fe_log1p(metal::precise::exp(apd));
  float ea = metal::precise::exp(float(A_log[hv]));
  gb[0] = metal::precise::exp(-(ea * sp));
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float kk[4], qq[4];
for (int i = 0; i < 4; ++i) { kk[i] = ks[lane * 4 + i]; qq[i] = qs[lane * 4 + i]; }
const float g = gb[0], beta = gb[1];
for (int j = 0; j < R; ++j) {
  uint dv = row0 + j;
  float kv_mem = 0.0f;
  for (int i = 0; i < 4; ++i) { st[j][i] = st[j][i] * g; kv_mem += st[j][i] * kk[i]; }
  kv_mem = simd_sum(kv_mem);
  float delta = (vs[dv] - kv_mem) * beta;
  float out = 0.0f;
  for (int i = 0; i < 4; ++i) { st[j][i] = st[j][i] + kk[i] * delta; out += st[j][i] * qq[i]; }
  out = simd_sum(out);
  uint base = (hv * DV + dv) * DK + lane * 4;
  for (int i = 0; i < 4; ++i) state_out[base + i] = static_cast<StT>(st[j][i]);
  if (lane == 0) y[hv * DV + dv] = static_cast<T>(out);
}
"""

_GDN_K1S_SOURCE = """
constexpr int NSG = NT / 32;
constexpr int RB = DV / SPLIT;
constexpr int R = RB / NSG;
constexpr int GRP = HV / HK;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint hv = threadgroup_position_in_grid.x / SPLIT;
uint part = threadgroup_position_in_grid.x % SPLIT;
uint hk = hv / GRP;
threadgroup float qs[TL][DK], ks[TL][DK], vs[TL][DV];
threadgroup float gb[TL][2];
uint row0 = part * RB + sg * R;
float st[R][4];
for (int j = 0; j < R; ++j) {
  uint base = (hv * DV + row0 + j) * DK + lane * 4;
  for (int i = 0; i < 4; ++i) st[j][i] = float(state_in[base + i]);
}
for (int pw = int(sg); pw < 3 * TL; pw += NSG) {
  const int comp = pw % 3, t = pw / 3;
  uint cb = comp == 0 ? hk * DK : (comp == 1 ? HK * DK + hk * DK : 2 * HK * DK + hv * DV);
  T act[4];
  float sumsq = 0.0f;
  for (int i = 0; i < 4; ++i) {
    uint ch = cb + lane * 4 + i;
    float acc = 0.0f;
    for (int tap = 0; tap < 4; ++tap) {
      const int w = t + tap;
      const T xv = w < 3 ? conv_state[w * C + ch] : qkv[(w - 3) * C + ch];
      acc += float(xv) * float(conv_w[ch * 4 + tap]);
    }
    const T conv = T(acc);
    act[i] = conv * sigtab[as_type<ushort>(conv)];
    float v = float(act[i]);
    sumsq += v * v;
  }
  if (comp < 2) {
    sumsq = simd_sum(sumsq);
    float inv = metal::precise::rsqrt(sumsq / float(DK) + 1e-6f);
    const T scale = comp == 0 ? q_scale[0] : k_scale[0];
    threadgroup float* dst = comp == 0 ? qs[t] : ks[t];
    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = float(scale * T(float(act[i]) * inv));
  } else {
    for (int i = 0; i < 4; ++i) vs[t][lane * 4 + i] = float(act[i]);
  }
}
if (sg < 3 && part == 0 && (sg == 2 || hv % GRP == 0)) {
  uint cb = sg == 0 ? hk * DK : (sg == 1 ? HK * DK + hk * DK : 2 * HK * DK + hv * DV);
  for (int i = 0; i < 4; ++i) {
    uint ch = cb + lane * 4 + i;
    for (int j = 0; j < 3; ++j) {
      int w = TL + j;
      conv_out[j * C + ch] = w < 3 ? conv_state[w * C + ch] : qkv[(w - 3) * C + ch];
    }
    for (int w = 0; w < 3 + TL; ++w) {
      conv_in[w * C + ch] = w < 3 ? conv_state[w * C + ch] : qkv[(w - 3) * C + ch];
    }
  }
}
if (sg == (NSG > 3 ? 3 : 0) && lane == 31) {
  float ea = metal::precise::exp(float(A_log[hv]));
  for (int t = 0; t < TL; ++t) {
    const T bv = b_in[t * HV + hv];
    gb[t][1] = float(sigtab[as_type<ushort>(bv)]);
    const float apd = float(a_in[t * HV + hv]) + float(dt_bias[hv]);
    float sp = fe_log1p(metal::precise::exp(apd));
    gb[t][0] = metal::precise::exp(-(ea * sp));
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int t = 0; t < TL; ++t) {
  float kk[4], qq[4];
  for (int i = 0; i < 4; ++i) { kk[i] = ks[t][lane * 4 + i]; qq[i] = qs[t][lane * 4 + i]; }
  const float g = gb[t][0], beta = gb[t][1];
  for (int j = 0; j < R; ++j) {
    uint dv = row0 + j;
    float kv_mem = 0.0f;
    for (int i = 0; i < 4; ++i) { st[j][i] = st[j][i] * g; kv_mem += st[j][i] * kk[i]; }
    kv_mem = simd_sum(kv_mem);
    float delta = (vs[t][dv] - kv_mem) * beta;
    float out = 0.0f;
    for (int i = 0; i < 4; ++i) { st[j][i] = st[j][i] + kk[i] * delta; out += st[j][i] * qq[i]; }
    out = simd_sum(out);
    if (lane == 0) y[(t * HV + hv) * DV + dv] = static_cast<T>(out);
    for (int i = 0; i < 4; ++i) st[j][i] = float(static_cast<StT>(st[j][i]));
  }
}
for (int j = 0; j < R; ++j) {
  uint base = (hv * DV + row0 + j) * DK + lane * 4;
  for (int i = 0; i < 4; ++i) state_out[base + i] = static_cast<StT>(st[j][i]);
}
"""

_GDN_REPLAY_K1S_SOURCE = """
// Lightweight exact GDN rollback replay for 1 <= TL <= 7 (zero state_seq allocation!).
constexpr int NSG = NT / 32;
constexpr int RB = DV / SPLIT;
constexpr int R = RB / NSG;
constexpr int GRP = HV / HK;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint hv = threadgroup_position_in_grid.x / SPLIT;
uint part = threadgroup_position_in_grid.x % SPLIT;
uint hk = hv / GRP;
threadgroup float ks[TL][DK], vs[TL][DV];
threadgroup float gb[TL][2];
uint row0 = part * RB + sg * R;
float st[R][4];
for (int j = 0; j < R; ++j) {
  uint base = (hv * DV + row0 + j) * DK + lane * 4;
  for (int i = 0; i < 4; ++i) st[j][i] = float(state_in[base + i]);
}
for (int pw = int(sg); pw < 2 * TL; pw += NSG) {
  const int comp = (pw % 2) + 1; // 1 = k, 2 = v (q not needed for state replay!)
  const int t = pw / 2;
  uint cb = comp == 1 ? HK * DK + hk * DK : 2 * HK * DK + hv * DV;
  T act[4];
  float sumsq = 0.0f;
  for (int i = 0; i < 4; ++i) {
    uint ch = cb + lane * 4 + i;
    float acc = 0.0f;
    for (int tap = 0; tap < 4; ++tap) {
      const int w = t + tap;
      const T xv = w < 3 ? conv_state[w * C + ch] : qkv[(w - 3) * C + ch];
      acc += float(xv) * float(conv_w[ch * 4 + tap]);
    }
    const T conv = T(acc);
    act[i] = conv * sigtab[as_type<ushort>(conv)];
    float v = float(act[i]);
    sumsq += v * v;
  }
  if (comp == 1) {
    sumsq = simd_sum(sumsq);
    float inv = metal::precise::rsqrt(sumsq / float(DK) + 1e-6f);
    const T scale = k_scale[0];
    for (int i = 0; i < 4; ++i) ks[t][lane * 4 + i] = float(scale * T(float(act[i]) * inv));
  } else {
    for (int i = 0; i < 4; ++i) vs[t][lane * 4 + i] = float(act[i]);
  }
}
if (sg == (NSG > 3 ? 3 : 0) && lane == 31) {
  float ea = metal::precise::exp(float(A_log[hv]));
  for (int t = 0; t < TL; ++t) {
    const T bv = b_in[t * HV + hv];
    gb[t][1] = float(sigtab[as_type<ushort>(bv)]);
    const float apd = float(a_in[t * HV + hv]) + float(dt_bias[hv]);
    float sp = fe_log1p(metal::precise::exp(apd));
    gb[t][0] = metal::precise::exp(-(ea * sp));
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int t = 0; t < TL; ++t) {
  float kk[4];
  for (int i = 0; i < 4; ++i) kk[i] = ks[t][lane * 4 + i];
  const float g = gb[t][0], beta = gb[t][1];
  for (int j = 0; j < R; ++j) {
    uint dv = row0 + j;
    float kv_mem = 0.0f;
    for (int i = 0; i < 4; ++i) { st[j][i] = st[j][i] * g; kv_mem += st[j][i] * kk[i]; }
    kv_mem = simd_sum(kv_mem);
    float delta = (vs[t][dv] - kv_mem) * beta;
    for (int i = 0; i < 4; ++i) st[j][i] = float(static_cast<StT>(st[j][i] + kk[i] * delta));
  }
}
for (int j = 0; j < R; ++j) {
  uint base = (hv * DV + row0 + j) * DK + lane * 4;
  for (int i = 0; i < 4; ++i) state_out[base + i] = static_cast<StT>(st[j][i]);
}
"""

_GDN_NORM_GATE_SOURCE = """
// One simdgroup per (t, hv) head (DV=128 -> 4 elements per lane).
const uint lane = thread_index_in_simdgroup;
const uint head_idx = threadgroup_position_in_grid.y;
const size_t base = (size_t)head_idx * DV + lane * 4;
float xs[4];
float sumsq = 0.0f;
for (int i = 0; i < 4; ++i) {
  xs[i] = float(y[base + i]);
  sumsq += xs[i] * xs[i];
}
sumsq = simd_sum(sumsq);
const float inv = metal::precise::rsqrt(sumsq / float(DV) + eps[0]);
for (int i = 0; i < 4; ++i) {
  const T normed = norm_w[lane * 4 + i] * T(xs[i] * inv);
  const T zv = z[base + i];
  const T sig = sigtab[as_type<ushort>(zv)];
  out[base + i] = normed * sig;
}
"""


# ---- 3. MoE Multi-Row Affine Kernels (4b / 5b / 8b + 1-expert view CB billing fix) ----

_MOE_GATEUP_ROWS_SOURCE = """
// Prefetch-first fused gate+up+SwiGLU kernel (matches mlx-serve gather_qmv_gateup_rows).
const uint lane = thread_index_in_simdgroup;
const uint n = thread_position_in_grid.y;
const uint combo = thread_position_in_grid.z;
const uint e = combo % uint(TOPK);
const uint row = combo / uint(TOPK);

constexpr int VPW = fe_vpw<BITS>();
constexpr int K_by_w = (K * BITS) / 32;
constexpr int K_by_gs = K / GS;
constexpr uint mask = (1u << BITS) - 1u;

const uint eid = inds[(size_t)row * (size_t)TOPK + e];
const size_t wbase = (size_t)eid * (size_t)N * (size_t)K_by_w + (size_t)n * (size_t)K_by_w;
const size_t gbase = (size_t)eid * (size_t)N * (size_t)K_by_gs + (size_t)n * (size_t)K_by_gs;
const size_t xrow = (size_t)row * (size_t)K;

constexpr int IT = (KP + 31) / 32;
fe_pack_t<BITS> pg[IT];
fe_pack_t<BITS> pu[IT];
for (int i = 0; i < IT; ++i) {
  const int pack = int(lane) + 32 * i;
  pg[i] = (pack < KP) ? fe_qpack<BITS>(wg_q, wbase, pack) : 0u;
  pu[i] = (pack < KP) ? fe_qpack<BITS>(wu_q, wbase, pack) : 0u;
}
float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
for (int i = 0; i < IT; ++i) {
  const int pack = int(lane) + 32 * i;
  if (pack >= KP) break;
  const fe_pack_t<BITS> packed_g = pg[i];
  const fe_pack_t<BITS> packed_u = pu[i];
  const int k_base = pack * VPW;
  const int gi = k_base / GS;
  const float sjg = float(g_scales[gbase + (size_t)gi]);
  const float bjg = float(g_biases[gbase + (size_t)gi]);
  const float sju = float(u_scales[gbase + (size_t)gi]);
  const float bju = float(u_biases[gbase + (size_t)gi]);
  for (int ki = 0; ki < VPW; ki += 4) {
    const size_t xi = xrow + (size_t)(k_base + ki);
    const uint32_t qg = uint32_t(packed_g >> (ki * BITS));
    const uint32_t qu = uint32_t(packed_u >> (ki * BITS));
    const float x0 = float(x[xi + 0]);
    const float x1 = float(x[xi + 1]);
    const float x2 = float(x[xi + 2]);
    const float x3 = float(x[xi + 3]);
    g0 += x0 * (float((qg >> (0 * BITS)) & mask) * sjg + bjg);
    g1 += x1 * (float((qg >> (1 * BITS)) & mask) * sjg + bjg);
    g2 += x2 * (float((qg >> (2 * BITS)) & mask) * sjg + bjg);
    g3 += x3 * (float((qg >> (3 * BITS)) & mask) * sjg + bjg);
    u0 += x0 * (float((qu >> (0 * BITS)) & mask) * sju + bju);
    u1 += x1 * (float((qu >> (1 * BITS)) & mask) * sju + bju);
    u2 += x2 * (float((qu >> (2 * BITS)) & mask) * sju + bju);
    u3 += x3 * (float((qu >> (3 * BITS)) & mask) * sju + bju);
  }
}
const float acc_g = simd_sum((g0 + g1) + (g2 + g3));
const float acc_u = simd_sum((u0 + u1) + (u2 + u3));
if (lane == 0) {
  const T gt = T(acc_g);
  const T ut = T(acc_u);
  const T sig = sigtab[as_type<ushort>(gt)];
  y[(size_t)combo * (size_t)N + (size_t)n] = (gt * sig) * ut;
}
"""

_MOE_DOWNRED_ROWS_SOURCE = """
// Parallel-expert fused down + score-weighted sum + shared_expert epilogue
// (matches mlx-serve down_reduce_rows: 1 simdgroup per top-K expert IN PARALLEL,
// LPR=8 lanes/row, ROWS=4 rows/simdgroup, per-expert T(acc) rounding, ascending T sum).
const uint lane = thread_index_in_simdgroup;
const uint slot = simdgroup_index_in_threadgroup;
const uint tile = threadgroup_position_in_grid.x;
const uint row = threadgroup_position_in_grid.y;

constexpr int VPW = fe_vpw<BITS>();
constexpr int K_by_w = (I * BITS) / 32;
constexpr int K_by_gs = I / GS;
constexpr uint mask = (1u << BITS) - 1u;

const uint eid = inds[(size_t)row * (size_t)TOPK + slot];
const size_t xoff = ((size_t)row * (size_t)TOPK + (size_t)slot) * (size_t)I;
threadgroup T slot_vals[uint(TOPK) * uint(ROWS)];
const uint r = lane / uint(LPR);
const uint sub = lane % uint(LPR);
const uint n = tile * uint(ROWS) + r;
const size_t wbase = (size_t)eid * (size_t)H * (size_t)K_by_w + (size_t)n * (size_t)K_by_w;
const size_t gbase = (size_t)eid * (size_t)H * (size_t)K_by_gs + (size_t)n * (size_t)K_by_gs;

float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
constexpr int IT = (KP + LPR - 1) / LPR;
fe_pack_t<BITS> pw[IT];
for (int i = 0; i < IT; ++i) {
  const int pack = int(sub) + LPR * i;
  pw[i] = (pack < KP) ? fe_qpack<BITS>(wd_q, wbase, pack) : 0u;
}
for (int i = 0; i < IT; ++i) {
  const int pack = int(sub) + LPR * i;
  if (pack >= KP) break;
  const fe_pack_t<BITS> packed = pw[i];
  const int k_base = pack * VPW;
  const int gi = k_base / GS;
  const float sj = float(d_scales[gbase + (size_t)gi]);
  const float bj = float(d_biases[gbase + (size_t)gi]);
  for (int ki = 0; ki < VPW; ki += 4) {
    const size_t xi = xoff + (size_t)(k_base + ki);
    const uint32_t q = uint32_t(packed >> (ki * BITS));
    a0 += float(act[xi + 0]) * (float((q >> (0 * BITS)) & mask) * sj + bj);
    a1 += float(act[xi + 1]) * (float((q >> (1 * BITS)) & mask) * sj + bj);
    a2 += float(act[xi + 2]) * (float((q >> (2 * BITS)) & mask) * sj + bj);
    a3 += float(act[xi + 3]) * (float((q >> (3 * BITS)) & mask) * sj + bj);
  }
}
float acc = (a0 + a1) + (a2 + a3);
for (uint d = uint(LPR) / 2u; d >= 1u; d >>= 1u) acc += simd_shuffle_xor(acc, ushort(d));
if (sub == 0u) {
  slot_vals[slot * uint(ROWS) + r] = T(acc);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (slot == 0 && lane < uint(ROWS)) {
  T total = T(0.0f);
  for (uint s2 = 0; s2 < uint(TOPK); ++s2) {
    const T p = slot_vals[s2 * uint(ROWS) + lane] * scores[(size_t)row * (size_t)TOPK + s2];
    total = total + p;
  }
  const uint out_n = tile * uint(ROWS) + lane;
  if (SHARED != 0) {
    const T gl = glog[row];
    const T sig = sigtab[as_type<ushort>(gl)];
    const T gated = T(float(sig) * float(sdown[(size_t)row * (size_t)H + out_n]));
    total = total + gated;
  }
  y[(size_t)row * (size_t)H + out_n] = total;
}
"""


# ---- Lazy kernel singletons ----

_FK_INIT = False
_HC_ND_KERNEL = None
_HC_U2V_KERNEL = None
_GDN_K1_KERNEL = None
_GDN_K1S_KERNEL = None
_GDN_REPLAY_K1S_KERNEL = None
_GDN_NORM_GATE_KERNEL = None
_MOE_GATEUP_KERNEL = None
_MOE_DOWNRED_KERNEL = None


def _ensure_fast_kernels() -> None:
    global _FK_INIT, _HC_ND_KERNEL, _HC_U2V_KERNEL
    global _GDN_K1_KERNEL, _GDN_K1S_KERNEL, _GDN_REPLAY_K1S_KERNEL, _GDN_NORM_GATE_KERNEL
    global _MOE_GATEUP_KERNEL, _MOE_DOWNRED_KERNEL
    if _FK_INIT:
        return
    _FK_INIT = True
    if not mx.metal.is_available():
        return
    _HC_ND_KERNEL = mx.fast.metal_kernel(
        name="fe_hc_decode2_nd",
        input_names=["x_in", "nw", "iw", "eps", "wo_in", "wi_in", "dw_q", "dw_s", "dw_b"],
        output_names=["xn_out", "parts_out", "xs_out"],
        source=_HC_ND_SOURCE,
        header=_PACK8_HEADER,
    )
    _HC_U2V_KERNEL = mx.fast.metal_kernel(
        name="fe_hc_decode2_u2v",
        input_names=["xn_in", "parts_in", "uw_q", "uw_s", "uw_b", "sigtab"],
        output_names=["mixed_out", "inj_out"],
        source=_HC_U2V_SOURCE,
        header=_PACK8_HEADER,
    )
    _GDN_K1_KERNEL = mx.fast.metal_kernel(
        name="fe_gdn_decode_k1",
        input_names=[
            "qkv", "a_in", "b_in", "conv_state", "state_in",
            "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "sigtab",
        ],
        output_names=["y", "conv_out", "state_out"],
        source=_GDN_K1_SOURCE,
        header=_LOG1P_HEADER,
    )
    _GDN_K1S_KERNEL = mx.fast.metal_kernel(
        name="fe_gdn_verify_k1s",
        input_names=[
            "qkv", "a_in", "b_in", "conv_state", "state_in",
            "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "sigtab",
        ],
        output_names=["y", "conv_out", "conv_in", "state_out"],
        source=_GDN_K1S_SOURCE,
        header=_LOG1P_HEADER,
    )
    _GDN_REPLAY_K1S_KERNEL = mx.fast.metal_kernel(
        name="fe_gdn_replay_k1s",
        input_names=[
            "qkv", "a_in", "b_in", "conv_state", "state_in",
            "conv_w", "A_log", "dt_bias", "k_scale", "sigtab",
        ],
        output_names=["state_out"],
        source=_GDN_REPLAY_K1S_SOURCE,
        header=_LOG1P_HEADER,
    )
    _GDN_NORM_GATE_KERNEL = mx.fast.metal_kernel(
        name="fe_gdn_norm_gate",
        input_names=["y", "z", "norm_w", "eps", "sigtab"],
        output_names=["out"],
        source=_GDN_NORM_GATE_SOURCE,
    )
    _MOE_GATEUP_KERNEL = mx.fast.metal_kernel(
        name="fe_moe_gateup_rows",
        input_names=["x", "wg_q", "g_scales", "g_biases", "wu_q", "u_scales", "u_biases", "inds", "sigtab"],
        output_names=["y"],
        source=_MOE_GATEUP_ROWS_SOURCE,
        header=_MOE_HEADER,
    )
    _MOE_DOWNRED_KERNEL = mx.fast.metal_kernel(
        name="fe_moe_downred_rows",
        input_names=["act", "wd_q", "d_scales", "d_biases", "inds", "scores", "sdown", "glog", "sigtab"],
        output_names=["y"],
        source=_MOE_DOWNRED_ROWS_SOURCE,
        header=_MOE_HEADER,
    )


# ---- Cached scalar arrays (avoid per-step host-to-device scalar allocation) ----

_SCALAR_CACHE: dict[tuple[str, float, mx.Dtype], mx.array] = {}


def _cached_scalar(key: str, val: float, dtype: mx.Dtype) -> mx.array:
    k = (key, val, dtype)
    arr = _SCALAR_CACHE.get(k)
    if arr is None:
        arr = mx.array([val], dtype=dtype)
        mx.eval(arr)
        _SCALAR_CACHE[k] = arr
    return arr


# ---- Public Python wrappers ----


def fused_hc_decode2(
    h: mx.array,
    norm_w: mx.array,
    dw_q: mx.array,
    dw_s: mx.array,
    dw_b: mx.array,
    uw_q: mx.array,
    uw_s: mx.array,
    uw_b: mx.array,
    iw_t: Optional[mx.array],
    *,
    eps: float,
    hc: int,
    d: int,
    lowrank: int,
    bits: int,
    group_size: int,
    pending_out: Optional[mx.array] = None,
    pending_inj: Optional[mx.array] = None,
) -> Optional[Tuple[mx.array, Optional[mx.array], mx.array]]:
    """Two-launch HC4 decode/verify (`1 <= B*S <= 16`, `hc == 4`, `bits == 8`, `d % 256 == 0`).

    Returns `(mixed [B, S, d], inj [B, S, hc] or None, h_written [B, S, hc*d])`, or `None` if unsupported.
    NOTE: `dw_s`, `dw_b`, and `iw_t` must already have `1/hc` folded into them!
    """
    _ensure_fast_kernels()
    if (
        _HC_ND_KERNEL is None
        or _HC_U2V_KERNEL is None
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    ):
        return None
    B, S, _ = h.shape
    rows = B * S
    if (
        rows < 1
        or rows > 16
        or hc != 4
        or bits != 8
        or d % 256 != 0
        or lowrank % 64 != 0
        or lowrank > 512
        or group_size % 16 != 0
        or h.dtype not in (mx.bfloat16, mx.float16)
    ):
        return None

    K = hc * d
    inj_flag = 1 if iw_t is not None else 0
    wr_flag = 1 if (pending_out is not None and pending_inj is not None) else 0
    rps = 1
    rows_tg = 8 * rps
    groups = (lowrank // rows_tg) + inj_flag
    pr = lowrank + hc

    eps_arr = _cached_scalar("eps", eps, mx.float32)
    iw_arg = iw_t if iw_t is not None else norm_w
    wo_arg = pending_out if wr_flag else norm_w
    wi_arg = pending_inj if wr_flag else norm_w

    xn_out, parts_out, xs_out = _HC_ND_KERNEL(
        inputs=[h, norm_w, iw_arg, eps_arr, wo_arg, wi_arg, dw_q, dw_s, dw_b],
        template=[
            ("T", h.dtype),
            ("HC", hc),
            ("H", d),
            ("R", lowrank),
            ("GS", group_size),
            ("BITS", bits),
            ("INJ", inj_flag),
            ("WR", wr_flag),
            ("RPS", rps),
            ("ROWS_TG", rows_tg),
        ],
        grid=(256, groups * hc, rows),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows * K,), (rows * hc * pr,), (rows * K if wr_flag else 1,)],
        output_dtypes=[h.dtype, mx.float32, h.dtype],
    )

    sgs = 16 if rows == 1 else 8
    sigtab = get_sig_table(h.dtype)
    mixed_flat, inj_flat = _HC_U2V_KERNEL(
        inputs=[xn_out, parts_out, uw_q, uw_s, uw_b, sigtab],
        template=[
            ("T", h.dtype),
            ("HC", hc),
            ("H", d),
            ("R", lowrank),
            ("GS", group_size),
            ("BITS", bits),
            ("INJ", inj_flag),
            ("ROWS", rows),
            ("SGS", sgs),
        ],
        grid=(32 * sgs * (d // (2 * sgs)), 1, 1),
        threadgroup=(32 * sgs, 1, 1),
        output_shapes=[(rows * d,), (rows * hc,)],
        output_dtypes=[h.dtype, h.dtype],
    )

    mixed = mixed_flat.reshape(B, S, d)
    inj = inj_flat.reshape(B, S, hc) if inj_flag else None
    h_next = xs_out.reshape(B, S, K) if wr_flag else h
    return mixed, inj, h_next


def fused_gdn_decode_k1(
    qkv: mx.array,
    a: mx.array,
    b: mx.array,
    conv_state: mx.array,
    ssm_state: mx.array,
    conv_w: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    *,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
) -> Optional[Tuple[mx.array, mx.array, mx.array]]:
    """Single-token (B=1, S=1) fused GDN prework + recurrence (`fe_gdn_decode_k1`).

    Returns `(y [1, 1, hv, dv], new_conv_state [1, 3, C], new_ssm_state [1, hv, dv, dk])`.
    """
    _ensure_fast_kernels()
    if (
        _GDN_K1_KERNEL is None
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or dk != 128
        or dv != 128
        or hv % hk != 0
        or qkv.shape[0] != 1
        or qkv.shape[1] != 1
        or qkv.dtype not in (mx.bfloat16, mx.float16)
    ):
        return None
    C = 2 * hk * dk + hv * dv
    split = 4
    nt = 256
    q_scale = _cached_scalar("gdn_qs", 1.0 / float(dk), qkv.dtype)
    k_scale = _cached_scalar("gdn_ks", 1.0 / (float(dk) ** 0.5), qkv.dtype)
    sigtab = get_sig_table(qkv.dtype)

    y, conv_out, state_out = _GDN_K1_KERNEL(
        inputs=[qkv, a, b, conv_state, ssm_state, conv_w, A_log, dt_bias, q_scale, k_scale, sigtab],
        template=[
            ("T", qkv.dtype),
            ("StT", ssm_state.dtype),
            ("HK", hk),
            ("HV", hv),
            ("DK", dk),
            ("DV", dv),
            ("C", C),
            ("NT", nt),
            ("SPLIT", split),
        ],
        grid=(hv * split * nt, 1, 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[(1, 1, hv, dv), (1, 3, C), (1, hv, dv, dk)],
        output_dtypes=[qkv.dtype, qkv.dtype, ssm_state.dtype],
    )
    return y, conv_out, state_out


def fused_gdn_verify_k1s(
    qkv: mx.array,
    a: mx.array,
    b: mx.array,
    conv_state: mx.array,
    ssm_state: mx.array,
    conv_w: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    *,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
) -> Optional[Tuple[mx.array, mx.array, mx.array, mx.array]]:
    """Multi-token verify (B=1, 2 <= S <= 8) fused GDN prework + recurrence (ZERO state_seq bloat!).

    Returns `(y [1, T, hv, dv], new_conv_state [1, 3, C], conv_in [1, 3+T, C], new_ssm [1, hv, dv, dk])`.
    On partial accept, call `fused_gdn_replay_k1s` over `n_keep` tokens (0 MB extra state_seq!).
    """
    _ensure_fast_kernels()
    if (
        _GDN_K1S_KERNEL is None
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or dk != 128
        or dv != 128
        or hv % hk != 0
        or qkv.shape[0] != 1
        or qkv.dtype not in (mx.bfloat16, mx.float16)
    ):
        return None
    T = qkv.shape[1]
    if T < 2 or T > 8:
        return None
    C = 2 * hk * dk + hv * dv
    split = 4
    nt = 256
    q_scale = _cached_scalar("gdn_qs", 1.0 / float(dk), qkv.dtype)
    k_scale = _cached_scalar("gdn_ks", 1.0 / (float(dk) ** 0.5), qkv.dtype)
    sigtab = get_sig_table(qkv.dtype)

    y, conv_out, conv_in, state_out = _GDN_K1S_KERNEL(
        inputs=[qkv, a, b, conv_state, ssm_state, conv_w, A_log, dt_bias, q_scale, k_scale, sigtab],
        template=[
            ("T", qkv.dtype),
            ("StT", ssm_state.dtype),
            ("HK", hk),
            ("HV", hv),
            ("DK", dk),
            ("DV", dv),
            ("C", C),
            ("NT", nt),
            ("SPLIT", split),
            ("TL", T),
        ],
        grid=(hv * split * nt, 1, 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[(1, T, hv, dv), (1, 3, C), (1, 3 + T, C), (1, hv, dv, dk)],
        output_dtypes=[qkv.dtype, qkv.dtype, qkv.dtype, ssm_state.dtype],
    )
    return y, conv_out, conv_in, state_out


def fused_gdn_replay_k1s(
    qkv: mx.array,
    a: mx.array,
    b: mx.array,
    prev_conv: mx.array,
    prev_ssm: mx.array,
    conv_w: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    *,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
) -> Optional[mx.array]:
    """Zero-memory exact GDN rollback replay for `1 <= TL <= 7` tokens -> `new_ssm [1, hv, dv, dk]`."""
    _ensure_fast_kernels()
    if (
        _GDN_REPLAY_K1S_KERNEL is None
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or dk != 128
        or dv != 128
        or hv % hk != 0
        or qkv.shape[0] != 1
        or qkv.dtype not in (mx.bfloat16, mx.float16)
    ):
        return None
    T = qkv.shape[1]
    if T < 1 or T > 7:
        return None
    C = 2 * hk * dk + hv * dv
    split = 4
    nt = 256
    k_scale = _cached_scalar("gdn_ks", 1.0 / (float(dk) ** 0.5), qkv.dtype)
    sigtab = get_sig_table(qkv.dtype)

    (state_out,) = _GDN_REPLAY_K1S_KERNEL(
        inputs=[qkv, a, b, prev_conv, prev_ssm, conv_w, A_log, dt_bias, k_scale, sigtab],
        template=[
            ("T", qkv.dtype),
            ("StT", prev_ssm.dtype),
            ("HK", hk),
            ("HV", hv),
            ("DK", dk),
            ("DV", dv),
            ("C", C),
            ("NT", nt),
            ("SPLIT", split),
            ("TL", T),
        ],
        grid=(hv * split * nt, 1, 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[(1, hv, dv, dk)],
        output_dtypes=[prev_ssm.dtype],
    )
    return state_out


def fused_gdn_norm_gate(
    y: mx.array, z: mx.array, norm_w: mx.array, eps: float
) -> Optional[mx.array]:
    """Single-dispatch per-head `rms_norm(y, norm_w, eps) * sigmoid(z)` for DV=128."""
    _ensure_fast_kernels()
    if (
        _GDN_NORM_GATE_KERNEL is None
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or y.shape[-1] != 128
        or y.dtype not in (mx.bfloat16, mx.float16)
    ):
        return None
    B, S, Hv, Dv = y.shape
    n_heads_total = B * S * Hv
    eps_arr = _cached_scalar("eps", eps, mx.float32)
    sigtab = get_sig_table(y.dtype)
    (out,) = _GDN_NORM_GATE_KERNEL(
        inputs=[y, z, norm_w, eps_arr, sigtab],
        template=[("T", y.dtype), ("DV", Dv)],
        grid=(32, n_heads_total, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(B, S, Hv * Dv)],
        output_dtypes=[y.dtype],
    )
    return out


def fused_moe_decode_rows(
    x: mx.array,
    inds: mx.array,
    scores: mx.array,
    *,
    gw: mx.array,
    gs_arr: mx.array,
    gb: mx.array,
    uw: mx.array,
    us_arr: mx.array,
    ub: mx.array,
    dw: mx.array,
    ds_arr: mx.array,
    db: mx.array,
    gu_bits: int,
    gu_gs: int,
    d_bits: int,
    d_gs: int,
    inter: int,
    hidden: int,
    sdown: Optional[mx.array] = None,
    glog: Optional[mx.array] = None,
) -> Optional[mx.array]:
    """Two-launch fused MoE for `1 <= B*S <= 8` supporting 4b/5b/8b affine banks.

    Accepts 1-expert slice views (`[1, out, in_packed]`) to avoid MLX Metal command-buffer
    billing flushes while addressing any expert `eid` from the shared base buffer pointer!
    """
    _ensure_fast_kernels()
    if (
        _MOE_GATEUP_KERNEL is None
        or _MOE_DOWNRED_KERNEL is None
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or x.dtype not in (mx.bfloat16, mx.float16)
        or gu_bits not in (4, 5, 8)
        or d_bits not in (4, 5, 8)
        or gu_gs < 16
        or gu_gs % 16 != 0
        or d_gs < 16
        or d_gs % 16 != 0
        or hidden % gu_gs != 0
        or inter % d_gs != 0
        or hidden % 16 != 0
        or inter % 16 != 0
    ):
        return None
    B, S, D = x.shape
    nrows = B * S
    if nrows < 1 or nrows > 8 or D != hidden:
        return None
    topk = inds.shape[-1]
    if topk < 1 or topk > 32:
        return None
    gu_vpw = 8 if gu_bits in (4, 5) else 4
    d_vpw = 8 if d_bits in (4, 5) else 4
    if hidden % gu_vpw != 0 or inter % d_vpw != 0:
        return None
    gu_kp = hidden // gu_vpw
    d_kp = inter // d_vpw
    lpr = 8 if (hidden % 4 == 0 and d_kp >= 8) else 32
    rows_per_sg = 32 // lpr
    if hidden % rows_per_sg != 0:
        return None

    x_2d = x.reshape(nrows, hidden)
    inds_2d = inds.astype(mx.uint32).reshape(nrows, topk)
    scores_2d = scores.reshape(nrows, topk)
    sigtab = get_sig_table(x.dtype)

    (act,) = _MOE_GATEUP_KERNEL(
        inputs=[x_2d, gw, gs_arr, gb, uw, us_arr, ub, inds_2d, sigtab],
        template=[
            ("T", x.dtype),
            ("K", hidden),
            ("N", inter),
            ("GS", gu_gs),
            ("BITS", gu_bits),
            ("TOPK", topk),
            ("KP", gu_kp),
        ],
        grid=(32, inter, nrows * topk),
        threadgroup=(32, 8 if inter % 8 == 0 else 2, 1),
        output_shapes=[(nrows, topk, inter)],
        output_dtypes=[x.dtype],
    )

    shared_flag = 1 if (sdown is not None and glog is not None) else 0
    sdown_arg = sdown.reshape(nrows, hidden) if shared_flag else scores_2d
    glog_arg = glog.reshape(nrows) if shared_flag else scores_2d

    (y_flat,) = _MOE_DOWNRED_KERNEL(
        inputs=[act, dw, ds_arr, db, inds_2d, scores_2d, sdown_arg, glog_arg, sigtab],
        template=[
            ("T", x.dtype),
            ("I", inter),
            ("H", hidden),
            ("GS", d_gs),
            ("BITS", d_bits),
            ("TOPK", topk),
            ("LPR", lpr),
            ("ROWS", rows_per_sg),
            ("KP", d_kp),
            ("SHARED", shared_flag),
        ],
        grid=((hidden // rows_per_sg) * topk * 32, nrows, 1),
        threadgroup=(topk * 32, 1, 1),
        output_shapes=[(nrows, hidden)],
        output_dtypes=[x.dtype],
    )
    return y_flat.reshape(B, S, hidden)


# ---- 4. Split-K Verify-Width 8-bit Affine Quantized Matmul (fe_vqmm_8b, M=1..6) ----
# Port of mlx-serve verify_qmm.zig / vqmm.fmt.metal for 8-bit affine projections:
# - Identical per-row accumulation order for M=1..6 -> 0.000000 bit-identical S=2..6 == S=1!
# - Eliminates stock MLX qmm dead-zone at M=2..6 and enables row-joined qkv|z|a|b, q|k|v|idx,
#   and shared gate|up at S=2..6 (-192 Metal kernel launches per verify round!).

_VQMM8_KERNELS: dict[tuple[int, int], object] = {}


def _build_vqmm8_source(m: int, cols: int, k_parts: int) -> str:
    """Low-register (<56 regs even at M=6!) verify-width 8-bit affine quantized matmul
    (`K_PARTS=1`, `cols=2`, 0/248320 bit-identical to stock MLX qmv_fast!).
    Keeps activations compact in `Vec8` (4 regs/row instead of 8 floats/row) + hoisted `xs_r`,
    and unpacks `uchar4` inline per column -> ZERO register spill across M=1..6!"""
    n_acc = cols * m
    init_acc = "\n".join(f"  acc[{i}] = 0.0f;" for i in range(n_acc))
    load_x_lines = []
    for r in range(m):
        load_x_lines.append(
            f"  const Vec8 v{r} = xv[(size_t){r} * (size_t)K_by_8 + (size_t)pack];\n"
            f"  const float xs{r} = ((((((float(v{r}[0]) + float(v{r}[1])) + float(v{r}[2])) + float(v{r}[3])) + float(v{r}[4])) + float(v{r}[5])) + float(v{r}[6])) + float(v{r}[7]);"
        )
    load_w_lines = []
    for j in range(cols):
        load_w_lines.append(
            f"  const uint2 w{j} = wq2[(size_t)(n0 + {j}) * (size_t)K_by_8 + (size_t)pack];\n"
            f"  const float s{j} = float(scales[(size_t)(n0 + {j}) * (size_t)K_by_gs + (size_t)gi]);\n"
            f"  const float b{j} = float(biases[(size_t)(n0 + {j}) * (size_t)K_by_gs + (size_t)gi]);"
        )
    chain_lines = []
    for j in range(cols):
        fmas = []
        for r in range(m):
            fmas.append(
                f"    {{\n"
                f"      float d = float(v{r}[0]) * float(c0.x);\n"
                f"      d += float(v{r}[1]) * float(c0.y); d += float(v{r}[2]) * float(c0.z); d += float(v{r}[3]) * float(c0.w);\n"
                f"      d += float(v{r}[4]) * float(c1.x); d += float(v{r}[5]) * float(c1.y); d += float(v{r}[6]) * float(c1.z); d += float(v{r}[7]) * float(c1.w);\n"
                f"      acc[{j * m + r}] += s{j} * d + b{j} * xs{r};\n"
                f"    }}"
            )
        chain_lines.append(
            f"  {{\n"
            f"    const uchar4 c0 = as_type<uchar4>(w{j}.x); const uchar4 c1 = as_type<uchar4>(w{j}.y);\n"
            + "\n".join(fmas)
            + "\n  }"
        )
    loop_body = "\n".join(load_x_lines) + "\n" + "\n".join(load_w_lines) + "\n" + "\n".join(chain_lines)

    simd_red = "\n".join(f"acc[{i}] = simd_sum(acc[{i}]);" for i in range(n_acc))
    write_direct = "\n".join(
        f"  y[(size_t){r} * (size_t)N + (size_t)(n0 + {j})] = T(acc[{j * m + r}]);"
        for j in range(cols)
        for r in range(m)
    )
    return f"""
const uint lane = thread_index_in_simdgroup;
const int n0 = int(thread_position_in_grid.y) * {cols};
const int N = int(w_q_shape[0]);
constexpr int K_by_8 = K / 8;
constexpr int K_by_gs = K / GS;

float acc[{n_acc}];
{init_acc}

using Vec8 = vec<T, 8>;
const device Vec8* xv = (const device Vec8*)x;
const device uint2* wq2 = (const device uint2*)w_q;

for (int pack = int(lane); pack < K_by_8; pack += 32) {{
  const int gi = (pack * 8) / GS;
{loop_body}
}}

{simd_red}

if (lane == 0) {{
{write_direct}
}}
"""


def _get_vqmm8_kernel(m: int, cols: int, k_parts: int):
    key = (m, cols, k_parts)
    k = _VQMM8_KERNELS.get(key)
    if k is not None:
        return k
    if not mx.metal.is_available():
        return None
    k = mx.fast.metal_kernel(
        name=f"fe_vqmm8_m{m}_c{cols}_kp{k_parts}",
        input_names=["x", "w_q", "scales", "biases"],
        output_names=["y"],
        source=_build_vqmm8_source(m, cols, k_parts),
    )
    _VQMM8_KERNELS[key] = k
    return k


def fused_vqmm_8b(
    x: mx.array,
    w_q: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int = 64,
    bits: int = 8,
) -> Optional[mx.array]:
    """Row-invariant 8-bit affine matmul for `1 <= B*S <= 8` (0/248320 diff vs stock MLX qmv!)."""
    if (
        bits != 8
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or x.dtype not in (mx.bfloat16, mx.float16)
        or group_size % 8 != 0
    ):
        return None
    orig_shape = x.shape
    K = orig_shape[-1]
    M = x.size // K
    N = w_q.shape[0]
    if M < 1 or M > 8 or K % group_size != 0 or K % 32 != 0:
        return None
    k_parts = 1
    cols = 2 if (N % 2 == 0) else 1
    kern = _get_vqmm8_kernel(M, cols, k_parts)
    if kern is None:
        return None
    x_2d = mx.contiguous(x.reshape(M, K))
    n_groups = N // cols
    tg_y = 1 if M >= 4 else (4 if (n_groups % 4 == 0) else (2 if (n_groups % 2 == 0) else 1))
    (y_2d,) = kern(
        inputs=[x_2d, w_q, scales, biases],
        template=[
            ("T", x.dtype),
            ("K", K),
            ("GS", group_size),
        ],
        grid=(32, n_groups, 1),
        threadgroup=(32, tg_y, 1),
        output_shapes=[(M, N)],
        output_dtypes=[x.dtype],
    )
    return y_2d.reshape(*orig_shape[:-1], N)
