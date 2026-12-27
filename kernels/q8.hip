// q8.h's matvec and rounding behind include/osmos/gpu/q8.h (the driver: q8_experts.hip)
#include <cmath>
#include <cstdlib>

#include "launch.h"
#include "q8_launch.h"

extern "C" {
#include "osmos/gpu/mv.h"
#include "osmos/gpu/q8.h"
#include "osmos/model/qtype.h"
}

static_assert(LANE_Q8_VALUES == q8::kWave, "q8_round: a lane a value of a block");
static_assert(Q8_MAX_TOKENS == 16, "q8_group_tok instantiates up to 16 tokens");

namespace q8 {

// rows of x to int8 a block at a time: a wave a block (lane i its value i), the block's max magnitude by the wave's
// tree, each lane's code, four lanes' bytes a word; d the block's scale
__global__ __launch_bounds__(kWave* kWavesPerBlock) void round_kernel(const float* __restrict__ x, uint32_t rows,
                                                                       uint32_t cols, uint32_t xs,
                                                                       int8_t* __restrict__ q, float* __restrict__ d) {
  const uint32_t nblk = cols / LANE_Q8_VALUES;
  const uint64_t blk = (uint64_t) blockIdx.x * kWavesPerBlock + threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  if (blk >= (uint64_t) rows * nblk) return;  // the whole wave
  const uint32_t r = (uint32_t) (blk / nblk), s = (uint32_t) (blk % nblk);
  const float v = x[(uint64_t) r * xs + (uint64_t) s * LANE_Q8_VALUES + lane];
  round_wave(v, lane, q + (uint64_t) r * cols + (uint64_t) s * LANE_Q8_VALUES, d + (uint64_t) r * nblk + s);
}

// round only the active entry rows (xrow[m] .. xrow[m] + cnt[m] - 1) so split ready/cold launches never double-round
// or touch uninitialized cold rows
__global__ __launch_bounds__(kWave* kWavesPerBlock) void round_entries_kernel(const float* __restrict__ x,
                                                                               const int32_t* __restrict__ xrow,
                                                                               const int32_t* __restrict__ cnt,
                                                                               uint32_t cols, uint32_t xs,
                                                                               int8_t* __restrict__ q,
                                                                               float* __restrict__ d) {
  const uint32_t m = blockIdx.y;
  const int32_t c = cnt[m];
  if (c <= 0) return;
  const uint32_t nblk = cols / LANE_Q8_VALUES;
  const uint64_t blk = (uint64_t) blockIdx.x * kWavesPerBlock + threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  if (blk >= (uint64_t) (uint32_t) c * nblk) return;
  const uint32_t r = (uint32_t) xrow[m] + (uint32_t) (blk / nblk), s = (uint32_t) (blk % nblk);
  const float v = x[(uint64_t) r * xs + (uint64_t) s * LANE_Q8_VALUES + lane];
  round_wave(v, lane, q + (uint64_t) r * cols + (uint64_t) s * LANE_Q8_VALUES, d + (uint64_t) r * nblk + s);
}

#if !defined(__CUDACC__)
// Q4_128 single-token 3-block burst preload for cols == 1536 (nblk == 48, 3 chunks/lane at L=16):
// 4 waves/block (128 threads, 12 waves/EU), exact same fmaf + shfl_xor order as group_tok_kernel<kQ4_128, 1, 16>.
__global__ __launch_bounds__(kWave * 4) osmos_waves_per_eu(12)
void group_tok_q4_128_1536_kernel(const uint8_t* const* __restrict__ w, const int32_t* __restrict__ cnt,
                                  const int32_t* __restrict__ xrow, const int32_t* __restrict__ xin, uint32_t rows,
                                  const int8_t* __restrict__ q, const float* __restrict__ d, float* __restrict__ y,
                                  uint32_t ys, int32_t lo, int32_t hi) {
  const uint32_t m = blockIdx.y;
  const int32_t cm = cnt[m];
  if (cm <= lo || cm > hi) return;
  const int lane = threadIdx.x & 31, ll = lane & 15;
  const uint32_t row = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 2u + (uint32_t) (lane >> 4);
  const uint32_t r0 = (uint32_t) xrow[m];
  const uint32_t xri = xin ? (uint32_t) xin[r0] : r0;
  constexpr uint32_t cols = 1536u, nblk = 48u;
  constexpr uint64_t rbytes = 12u * 68u;
  const uint8_t* rb = w[m] + (uint64_t) (row < rows ? row : 0u) * rbytes;
  const int sub = ll & 3;
  const RawQ4_128 r0w = load_raw_q4_128(rb + ((uint32_t) ll / 4u) * 68u, sub);
  const RawQ4_128 r1w = load_raw_q4_128(rb + (((uint32_t) ll + 16u) / 4u) * 68u, sub);
  const RawQ4_128 r2w = load_raw_q4_128(rb + (((uint32_t) ll + 32u) / 4u) * 68u, sub);
  float acc = 0.0f;
  Codes c;
  {
    const uint32_t s = (uint32_t) ll;
    const int4* xp = (const int4*) (q + (uint64_t) xri * cols + (uint64_t) s * LANE_Q8_VALUES);
    const int4 a = xp[0], b = xp[1];
    const float xd = d[(uint64_t) xri * nblk + s];
    const int x[kWords] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    decode_raw_q4_128(r0w, c);
    acc = fmaf(xd, block_sum<quant::kQ4_128>(c, x), acc);
  }
  {
    const uint32_t s = (uint32_t) ll + 16u;
    const int4* xp = (const int4*) (q + (uint64_t) xri * cols + (uint64_t) s * LANE_Q8_VALUES);
    const int4 a = xp[0], b = xp[1];
    const float xd = d[(uint64_t) xri * nblk + s];
    const int x[kWords] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    decode_raw_q4_128(r1w, c);
    acc = fmaf(xd, block_sum<quant::kQ4_128>(c, x), acc);
  }
  {
    const uint32_t s = (uint32_t) ll + 32u;
    const int4* xp = (const int4*) (q + (uint64_t) xri * cols + (uint64_t) s * LANE_Q8_VALUES);
    const int4 a = xp[0], b = xp[1];
    const float xd = d[(uint64_t) xri * nblk + s];
    const int x[kWords] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    decode_raw_q4_128(r2w, c);
    acc = fmaf(xd, block_sum<quant::kQ4_128>(c, x), acc);
  }
  for (int o = 8; o > 0; o >>= 1) acc += __shfl_xor(acc, o, kWave);
  if (ll == 0 && row < rows) y[(uint64_t) r0 * ys + row] = acc;
}

// Q4_128 single-token 3-block burst preload fused gate+up+round for cols == 1536 (nblk == 48):
// 8 waves/block (256 threads, 2 passes x 16 rows = 32 rows/block), preloads x once across both passes and bursts
// gate's 3 blocks then up's 3 blocks sequentially (DRAM row-buffer locality; 0-ULP identical to gate_up_fused_16_kernel).
__global__ __launch_bounds__(kWave * 8) osmos_waves_per_eu(8)
void gate_up_fused_16_q4_128_1536_kernel(const uint8_t* const* __restrict__ wg, const uint8_t* const* __restrict__ wu,
                                         const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
                                         const int32_t* __restrict__ xin, uint32_t rows, const int8_t* __restrict__ q,
                                         const float* __restrict__ d, int act_kind, ActArgs act,
                                         int8_t* __restrict__ hq, float* __restrict__ hqd, int32_t lo, int32_t hi) {
  const uint32_t m = blockIdx.y;
  const int32_t cm = cnt[m];
  if (cm <= lo || cm > hi) return;
  __shared__ float lds_h[32];
  const uint32_t row0 = blockIdx.x * 32u, r0 = (uint32_t) xrow[m];
  const uint32_t xri = xin ? (uint32_t) xin[r0] : r0;
  const int lane = threadIdx.x & 31, ll = lane & 15, wave = threadIdx.x >> 5;
  constexpr uint32_t cols = 1536u, nblk = 48u;
  constexpr uint64_t rbytes = 12u * 68u;
  const uint8_t *wg_m = wg[m], *wu_m = wu[m];
  int4 xa[3], xb[3];
  float xd[3];
#pragma unroll
  for (int k = 0; k < 3; k++) {
    const uint32_t s = (uint32_t) ll + (uint32_t) k * 16u;
    const int4* xp = (const int4*) (q + (uint64_t) xri * cols + (uint64_t) s * LANE_Q8_VALUES);
    xa[k] = xp[0], xb[k] = xp[1];
    xd[k] = d[(uint64_t) xri * nblk + s];
  }
  const uint64_t at0 = ((uint32_t) ll / 4u) * 68u;
  const uint64_t at1 = (((uint32_t) ll + 16u) / 4u) * 68u;
  const uint64_t at2 = (((uint32_t) ll + 32u) / 4u) * 68u;
  const int sub = ll & 3;
  const int x0[kWords] = {xa[0].x, xa[0].y, xa[0].z, xa[0].w, xb[0].x, xb[0].y, xb[0].z, xb[0].w};
  const int x1[kWords] = {xa[1].x, xa[1].y, xa[1].z, xa[1].w, xb[1].x, xb[1].y, xb[1].z, xb[1].w};
  const int x2[kWords] = {xa[2].x, xa[2].y, xa[2].z, xa[2].w, xb[2].x, xb[2].y, xb[2].z, xb[2].w};
#pragma unroll
  for (int p = 0; p < 2; p++) {
    const uint32_t local_row = (uint32_t) ((p * 8 + wave) * 2) + (uint32_t) (lane >> 4);
    const uint32_t row = row0 + local_row;
    const uint64_t off = (uint64_t) (row < rows ? row : 0u) * rbytes;
    const uint8_t *rg = wg_m + off, *ru = wu_m + off;
    float ag = 0.0f, au = 0.0f;
    Codes c;
    {
      const RawQ4_128 g0 = load_raw_q4_128(rg + at0, sub);
      const RawQ4_128 g1 = load_raw_q4_128(rg + at1, sub);
      const RawQ4_128 g2 = load_raw_q4_128(rg + at2, sub);
      decode_raw_q4_128(g0, c);
      ag = fmaf(xd[0], block_sum<quant::kQ4_128>(c, x0), ag);
      decode_raw_q4_128(g1, c);
      ag = fmaf(xd[1], block_sum<quant::kQ4_128>(c, x1), ag);
      decode_raw_q4_128(g2, c);
      ag = fmaf(xd[2], block_sum<quant::kQ4_128>(c, x2), ag);
    }
    {
      const RawQ4_128 u0 = load_raw_q4_128(ru + at0, sub);
      const RawQ4_128 u1 = load_raw_q4_128(ru + at1, sub);
      const RawQ4_128 u2 = load_raw_q4_128(ru + at2, sub);
      decode_raw_q4_128(u0, c);
      au = fmaf(xd[0], block_sum<quant::kQ4_128>(c, x0), au);
      decode_raw_q4_128(u1, c);
      au = fmaf(xd[1], block_sum<quant::kQ4_128>(c, x1), au);
      decode_raw_q4_128(u2, c);
      au = fmaf(xd[2], block_sum<quant::kQ4_128>(c, x2), au);
    }
    for (int o = 8; o > 0; o >>= 1) ag += __shfl_xor(ag, o, kWave), au += __shfl_xor(au, o, kWave);
    if (ll == 0 && row < rows) lds_h[local_row] = activate(act_kind, ag, au, act, r0);
  }
  __syncthreads();
  if (wave == 0)
    round_wave(lds_h[lane], lane, hq + (uint64_t) r0 * rows + blockIdx.x * LANE_Q8_VALUES,
               hqd + (uint64_t) r0 * (rows / LANE_Q8_VALUES) + blockIdx.x);
}
#endif

}  // namespace q8

namespace {

template <quant::Type T, int NT, int L>
bool launch(const void* const* w, const int32_t* cnt, const int32_t* xrow, const int32_t* xin, uint32_t n,
            uint32_t rows, uint32_t cols, const int8_t* q, const float* d, float* y, uint32_t ys, int32_t lo,
            int32_t hi, hipStream_t s) {
#if !defined(__CUDACC__)
  if constexpr (T == quant::kQ4_128 && NT == 1 && L == 16) {
    if (cols == 1536u) {
      constexpr uint32_t per_block = 4u * 2u;
      q8::group_tok_q4_128_1536_kernel<<<dim3((rows + per_block - 1u) / per_block, n), q8::kWave * 4u, 0, s>>>(
          (const uint8_t* const*) w, cnt, xrow, xin, rows, q, d, y, ys, lo, hi);
      return hipGetLastError() == hipSuccess;
    }
  }
#endif
  const uint32_t per_block = q8::kWavesPerBlock * (q8::kWave / L);
  q8::group_tok_kernel<T, NT, L><<<dim3((rows + per_block - 1) / per_block, n), q8::kWave * q8::kWavesPerBlock, 0,
                                   s>>>((const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, lo, hi);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int NT>
bool by_lanes(const void* const* w, const int32_t* cnt, const int32_t* xrow, const int32_t* xin, uint32_t n,
              uint32_t rows, uint32_t cols, const int8_t* q, const float* d, float* y, uint32_t ys, int32_t lo,
              int32_t hi, hipStream_t s) {
  if (LANE_Q8_LANES(cols) == 32) return launch<T, NT, 32>(w, cnt, xrow, xin, n, rows, cols, q, d, y, ys, lo, hi, s);
  return launch<T, NT, 16>(w, cnt, xrow, xin, n, rows, cols, q, d, y, ys, lo, hi, s);
}

inline uint32_t bucket_nt(uint32_t c) {
  return c <= 2 ? c : (c <= 4 ? 4u : (c <= 8 ? 8u : (c <= 12 ? 12u : 16u)));
}

// Shared count-bucket range dispatcher for both group_tok and gate_up: emits (cap, nt, lo, hi) launches
// with NT in {1, 2, 4, 8, 12, 16} (0-ULP invariant via in_rows<NT> clamping)
template <typename Emit>
bool dispatch_ranges(uint32_t n, uint32_t max_cnt, bool exact, bool by_count, uint32_t max_entries, Emit&& emit) {
  if (!max_cnt || max_cnt > Q8_MAX_TOKENS) return false;
  if (exact && by_count) {
    const uint32_t cap = max_entries && max_entries < n ? max_entries : n;
    const auto lim = [&](uint32_t lo) {
      const uint32_t m = n / lo;
      return m < cap ? m : cap;
    };
    if (!emit(cap, 1u, 0, 1)) return false;
    if (max_cnt >= 2 && n >= 2 && !emit(lim(2), 2u, 1, 2)) return false;
    if (max_cnt >= 3 && n >= 3 && !emit(lim(3), 4u, 2, 4)) return false;
    if (max_cnt >= 5 && n >= 5 && !emit(lim(5), 8u, 4, 8)) return false;
    if (max_cnt >= 9 && n >= 9 && !emit(lim(9), 12u, 8, 12)) return false;
    if (max_cnt >= 13 && n >= 13 && !emit(lim(13), 16u, 12, 16)) return false;
    return true;
  }
  if (exact) {
    if (!emit(n, 1u, 0, 1)) return false;
    if (max_cnt >= 2) {
      const uint32_t nt = bucket_nt(max_cnt < 8 ? max_cnt : 8u);
      if (!emit(n, nt, 1, (int32_t) (max_cnt < 8 ? max_cnt : 8u))) return false;
    }
    if (max_cnt >= 9 && !emit(n, 12u, 8, 12)) return false;
    if (max_cnt >= 13 && !emit(n, 16u, 12, 16)) return false;
    return true;
  }
  return emit(n, bucket_nt(max_cnt), 0, q8::kSelAllHi);
}

template <quant::Type T>
bool by_tokens(const void* const* w, const int32_t* cnt, const int32_t* xrow, const int32_t* xin, uint32_t n,
               uint32_t max_cnt, uint32_t rows, uint32_t cols, const int8_t* q, const float* d, float* y, uint32_t ys,
               bool exact, bool by_count, uint32_t max_entries, hipStream_t s) {
  if (cols % quant::Block<T>::values) return false;
  if constexpr (q8::kFused16<T>) {
    if (exact && LANE_Q8_LANES(cols) == 16) {
      const uint32_t cap = by_count && max_entries && max_entries < n ? max_entries : n;
      if (max_cnt == 1) return launch<T, 1, 16>(w, cnt, xrow, xin, cap, rows, cols, q, d, y, ys, 0, 1, s);
      const uint32_t per_block = q8::kWavesPerBlock * 2u;
      const int32_t hi = (int32_t) max_cnt;
      constexpr int w8 = T == quant::kQ8_0 ? 16 : 12;
      constexpr int w16 = T == quant::kQ8_0 ? 12 : (T == quant::kIQ1_M ? 6 : 8);
      const auto gx = (rows + per_block - 1) / per_block;
      const auto lim = [&](uint32_t lo) {
        const uint32_t m = n / lo;
        return m < cap ? m : cap;
      };
      if (max_cnt <= 4) {
        q8::group_tok_multi_16_kernel<T, 4, 16><<<dim3(gx, cap), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
            (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 0, hi);
      } else if (by_count && w16 < 12) {
        q8::group_tok_multi_16_kernel<T, 4, 16><<<dim3(gx, cap), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
            (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 0, 4);
        if (hipGetLastError() != hipSuccess) return false;
        if (n >= 5) {
          q8::group_tok_multi_16_kernel<T, 8, w8><<<dim3(gx, lim(5)), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
              (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 4, hi < 8 ? hi : 8);
          if (hipGetLastError() != hipSuccess) return false;
        }
        if (max_cnt > 8 && n >= 9)
          q8::group_tok_multi_16_kernel<T, 16, w16><<<dim3(gx, lim(9)), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
              (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 8, hi);
      } else if (max_cnt <= 8) {
        q8::group_tok_multi_16_kernel<T, 8, w8><<<dim3(gx, cap), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
            (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 0, hi);
      } else {
        q8::group_tok_multi_16_kernel<T, 16, w16><<<dim3(gx, cap), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
            (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 0, hi);
      }
      return hipGetLastError() == hipSuccess;
    }
  }
  if constexpr (q8::kFused32<T>) {
    if (exact && LANE_Q8_LANES(cols) == 32) {
      const uint32_t cap = by_count && max_entries && max_entries < n ? max_entries : n;
      if (max_cnt == 1) return launch<T, 1, 32>(w, cnt, xrow, xin, cap, rows, cols, q, d, y, ys, 0, 1, s);
      const uint32_t per_block = q8::kWavesPerBlock;
      const int32_t hi = (int32_t) max_cnt;
      constexpr int w8 = T == quant::kQ8_0 ? 16 : 12;
      constexpr int w16 = T == quant::kQ8_0 ? 12 : (T == quant::kIQ1_M ? 6 : 8);
      const auto gx = (rows + per_block - 1) / per_block;
      const auto lim = [&](uint32_t lo) {
        const uint32_t m = n / lo;
        return m < cap ? m : cap;
      };
      if (max_cnt <= 4) {
        q8::group_tok_multi_32_kernel<T, 4, 16><<<dim3(gx, cap), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
            (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 0, hi);
      } else if (by_count && w16 < 12) {
        q8::group_tok_multi_32_kernel<T, 4, 16><<<dim3(gx, cap), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
            (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 0, 4);
        if (hipGetLastError() != hipSuccess) return false;
        if (n >= 5) {
          q8::group_tok_multi_32_kernel<T, 8, w8><<<dim3(gx, lim(5)), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
              (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 4, hi < 8 ? hi : 8);
          if (hipGetLastError() != hipSuccess) return false;
        }
        if (max_cnt > 8 && n >= 9)
          q8::group_tok_multi_32_kernel<T, 16, w16><<<dim3(gx, lim(9)), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
              (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 8, hi);
      } else if (max_cnt <= 8) {
        q8::group_tok_multi_32_kernel<T, 8, w8><<<dim3(gx, cap), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
            (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 0, hi);
      } else {
        q8::group_tok_multi_32_kernel<T, 16, w16><<<dim3(gx, cap), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
            (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 0, hi);
      }
      return hipGetLastError() == hipSuccess;
    }
  }
  return dispatch_ranges(n, max_cnt, exact, by_count, max_entries,
                         [&](uint32_t cap, uint32_t nt, int32_t lo, int32_t hi) {
                           switch (nt) {
#define TOK(k) \
  case k: return by_lanes<T, k>(w, cnt, xrow, xin, cap, rows, cols, q, d, y, ys, lo, hi, s);
                             TOK(1) TOK(2) TOK(4) TOK(8) TOK(12) TOK(16)
#undef TOK
                             default: return false;
                           }
                         });
}

template <quant::Type T, int NT, int L, int ACT = -1>
bool launch_gate_up(const q8::GateUp& g, int32_t lo, int32_t hi, hipStream_t s) {
  const uint32_t per_block = q8::kWavesPerBlock * (q8::kWave / L);
  q8::gate_up_kernel<T, NT, L, ACT><<<dim3((g.rows + per_block - 1) / per_block, g.n),
                                      q8::kWave * q8::kWavesPerBlock, 0, s>>>(
      (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
      g.act, g.args, g.h, g.hs, lo, hi);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int NT, int ACT = -1>
bool gate_up_lanes(const q8::GateUp& g, int32_t lo, int32_t hi, hipStream_t s) {
  return LANE_Q8_LANES(g.cols) == 32 ? launch_gate_up<T, NT, 32, ACT>(g, lo, hi, s)
                                     : launch_gate_up<T, NT, 16, ACT>(g, lo, hi, s);
}

template <quant::Type T, int ACT = -1>
bool launch_gate_up_fused_16(const q8::GateUp& g, uint32_t max_cnt, uint32_t cap, int32_t hi, bool split,
                             hipStream_t s) {
  const uint32_t gx = g.rows / LANE_Q8_VALUES;
  constexpr uint32_t threads = q8::kWave * q8::kFusedWaves;
  constexpr uint32_t threads4 = q8::kWave * q8::kMultiFusedWaves<4, T, ACT>;
  constexpr uint32_t threads8 = q8::kWave * q8::kMultiFusedWaves<8, T, ACT>;
  constexpr uint32_t threads16 = q8::kWave * q8::kMultiFusedWaves<16, T, ACT>;
  constexpr int w4 =
      (T == quant::kQ8_0 || T == quant::kQ4_128) ? 16 : (T == quant::kQ4_K ? 12 : (q8::kQuarters<T> ? 8 : 12));
  constexpr int w8 = q8::kQuarters<T> ? 8 : 12;
  constexpr int w16 = q8::kQuarters<T> ? 6 : 8;
  const auto lim = [&](uint32_t lo) {
    const uint32_t m = g.n / lo;
    return m < cap ? m : cap;
  };
  if (max_cnt == 1) {
#if !defined(__CUDACC__)
    if constexpr (T == quant::kQ4_128) {
      if (g.cols == 1536u) {
        q8::gate_up_fused_16_q4_128_1536_kernel<<<dim3(gx, cap), q8::kWave * 8u, 0, s>>>(
            (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.q, g.d, g.act,
            g.args, g.hq, g.hqd, 0, hi);
        return hipGetLastError() == hipSuccess;
      }
    }
#endif
    q8::gate_up_fused_16_kernel<T, ACT><<<dim3(gx, cap), threads, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.act, g.args, g.hq, g.hqd, 0, hi);
  } else if (split && (max_cnt > 4 || q8::kQuarters<T>)) {
    if constexpr (q8::kQuarters<T>) {
      q8::gate_up_fused_16_kernel<T, ACT><<<dim3(gx, cap), threads, 0, s>>>(
          (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
          g.act, g.args, g.hq, g.hqd, 0, 1);
      if (hipGetLastError() != hipSuccess) return false;
      if (g.n >= 2) {
        q8::gate_up_multi_16_kernel<T, 4, w4, 2, ACT><<<dim3(gx, lim(2)), threads4, 0, s>>>(
            (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
            g.act, g.args, g.hq, g.hqd, 1, hi < 4 ? hi : 4);
        if (hipGetLastError() != hipSuccess) return false;
      }
    } else {
      q8::gate_up_multi_16_kernel<T, 4, w4, 1, ACT><<<dim3(gx, cap), threads4, 0, s>>>(
          (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
          g.act, g.args, g.hq, g.hqd, 0, 4);
      if (hipGetLastError() != hipSuccess) return false;
    }
    if (max_cnt > 4 && g.n >= 5) {
      q8::gate_up_multi_16_kernel<T, 8, w8, 5, ACT><<<dim3(gx, lim(5)), threads8, 0, s>>>(
          (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
          g.act, g.args, g.hq, g.hqd, 4, hi < 8 ? hi : 8);
      if (hipGetLastError() != hipSuccess) return false;
    }
    if (max_cnt > 8 && g.n >= 9)
      q8::gate_up_multi_16_kernel<T, 16, w16, 9, ACT><<<dim3(gx, lim(9)), threads16, 0, s>>>(
          (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
          g.act, g.args, g.hq, g.hqd, 8, hi);
  } else if (max_cnt <= 4) {
    q8::gate_up_multi_16_kernel<T, 4, w4, 1, ACT><<<dim3(gx, cap), threads4, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.act, g.args, g.hq, g.hqd, 0, hi);
  } else if (max_cnt <= 8) {
    q8::gate_up_multi_16_kernel<T, 8, w8, 1, ACT><<<dim3(gx, cap), threads8, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.act, g.args, g.hq, g.hqd, 0, hi);
  } else {
    q8::gate_up_multi_16_kernel<T, 16, w16, 1, ACT><<<dim3(gx, cap), threads16, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.act, g.args, g.hq, g.hqd, 0, hi);
  }
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int ACT = -1>
bool launch_gate_up_fused_32(const q8::GateUp& g, uint32_t max_cnt, uint32_t cap, int32_t hi, bool split,
                             hipStream_t s) {
  const uint32_t gx = g.rows / LANE_Q8_VALUES;
  constexpr uint32_t threads = q8::kWave * q8::kFusedWaves;
  constexpr uint32_t threads4 = q8::kWave * q8::kMultiFusedWaves<4, T, ACT>;
  constexpr uint32_t threads8 = q8::kWave * q8::kMultiFusedWaves<8, T, ACT>;
  constexpr uint32_t threads16 = q8::kWave * q8::kMultiFusedWaves<16, T, ACT>;
  constexpr int w4 = T == quant::kQ8_0 ? 16 : (q8::kQuarters<T> ? 8 : 12);
  constexpr int w8 = q8::kQuarters<T> ? 6 : 12;
  constexpr int w16 = q8::kQuarters<T> ? 6 : 8;
  const auto lim = [&](uint32_t lo) {
    const uint32_t m = g.n / lo;
    return m < cap ? m : cap;
  };
  if (max_cnt == 1) {
    q8::gate_up_fused_32_kernel<T, ACT><<<dim3(gx, cap), threads, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.act, g.args, g.hq, g.hqd, 0, hi);
  } else if (max_cnt == 2) {
    q8::gate_up_multi2_32_kernel<T, ACT><<<dim3(gx, cap), threads, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.act, g.args, g.hq, g.hqd, 0, hi);
  } else if (split) {
    // Keep cm == 1 (and cm <= 2 for !kQuarters) on the 95-VGPR 16-wave kernels (the vast majority of decode/verify
    // experts on large-E MoE packs like DS4 E=252/384), dispatching heavier multi_32_kernel only onto narrow lim() grids.
    if constexpr (q8::kQuarters<T>) {
      q8::gate_up_fused_32_kernel<T, ACT><<<dim3(gx, cap), threads, 0, s>>>(
          (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
          g.act, g.args, g.hq, g.hqd, 0, 1);
      if (hipGetLastError() != hipSuccess) return false;
      if (g.n >= 2) {
        q8::gate_up_multi2_32_kernel<T, ACT><<<dim3(gx, lim(2)), threads, 0, s>>>(
            (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
            g.act, g.args, g.hq, g.hqd, 1, 2);
        if (hipGetLastError() != hipSuccess) return false;
      }
    } else {
      q8::gate_up_multi2_32_kernel<T, ACT><<<dim3(gx, cap), threads, 0, s>>>(
          (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
          g.act, g.args, g.hq, g.hqd, 0, 2);
      if (hipGetLastError() != hipSuccess) return false;
    }
    if (g.n >= 3) {
      q8::gate_up_multi_32_kernel<T, 4, w4, ACT><<<dim3(gx, lim(3)), threads4, 0, s>>>(
          (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
          g.act, g.args, g.hq, g.hqd, 2, hi < 4 ? hi : 4);
      if (hipGetLastError() != hipSuccess) return false;
    }
    if (max_cnt > 4 && g.n >= 5) {
      q8::gate_up_multi_32_kernel<T, 8, w8, ACT><<<dim3(gx, lim(5)), threads8, 0, s>>>(
          (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
          g.act, g.args, g.hq, g.hqd, 4, hi < 8 ? hi : 8);
      if (hipGetLastError() != hipSuccess) return false;
    }
    if (max_cnt > 8 && g.n >= 9)
      q8::gate_up_multi_32_kernel<T, 16, w16, ACT><<<dim3(gx, lim(9)), threads16, 0, s>>>(
          (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
          g.act, g.args, g.hq, g.hqd, 8, hi);
  } else if (max_cnt <= 4) {
    q8::gate_up_multi_32_kernel<T, 4, w4, ACT><<<dim3(gx, cap), threads4, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.act, g.args, g.hq, g.hqd, 0, hi);
  } else if (max_cnt <= 8) {
    q8::gate_up_multi_32_kernel<T, 8, w8, ACT><<<dim3(gx, cap), threads8, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.act, g.args, g.hq, g.hqd, 0, hi);
  } else {
    q8::gate_up_multi_32_kernel<T, 16, w16, ACT><<<dim3(gx, cap), threads16, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.act, g.args, g.hq, g.hqd, 0, hi);
  }
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int ACT = -1>
bool gate_up_tokens(const q8::GateUp& g, uint32_t max_cnt, bool exact, bool by_count, uint32_t max_entries,
                    hipStream_t s) {
  if (g.cols % quant::Block<T>::values) return false;
  if constexpr (q8::kFused16<T>) {
    if (g.hq && g.hqd && LANE_Q8_LANES(g.cols) == 16 && !(g.rows % LANE_Q8_VALUES) &&
        (g.act == q8::kActLane || g.act == q8::kActInk2)) {
      const uint32_t cap = exact && by_count && max_entries && max_entries < g.n ? max_entries : g.n;
      return launch_gate_up_fused_16<T, ACT>(g, max_cnt, cap, (int32_t) max_cnt, exact && by_count, s);
    }
  }
  if constexpr (q8::kFused32<T>) {
    if (g.hq && g.hqd && LANE_Q8_LANES(g.cols) == 32 && !(g.rows % LANE_Q8_VALUES) &&
        (g.act == q8::kActLane || g.act == q8::kActInk2)) {
      const uint32_t cap = exact && by_count && max_entries && max_entries < g.n ? max_entries : g.n;
      return launch_gate_up_fused_32<T, ACT>(g, max_cnt, cap, (int32_t) max_cnt, exact && by_count, s);
    }
  }
  if (!g.h) return false;
  return dispatch_ranges(g.n, max_cnt, exact, by_count, max_entries,
                         [&](uint32_t cap, uint32_t nt, int32_t lo, int32_t hi) {
                           q8::GateUp r = g;
                           r.n = cap;
                           switch (nt) {
#define TOK(k) \
  case k: return gate_up_lanes<T, k, ACT>(r, lo, hi, s);
                             TOK(1) TOK(2) TOK(4) TOK(8) TOK(12) TOK(16)
#undef TOK
                             default: return false;
                           }
                         });
}

}  // namespace

bool q8::group(uint32_t type, const void* const* w, const int32_t* cnt, const int32_t* xrow, const int32_t* xin,
               uint32_t n, uint32_t max_cnt, uint32_t rows, uint32_t cols, const int8_t* q, const float* d, float* y,
               uint32_t ys, bool exact, bool by_count, uint32_t max_entries, hipStream_t s) {
  if (!w || !cnt || !xrow || !q || !d || !y || !n || n > MV_MAX_GROUP || !rows || !max_cnt ||
      max_cnt > Q8_MAX_TOKENS || !cols || cols % LANE_Q8_VALUES)
    return false;
  switch (type) {
#define CASE(t)                                                                                                  \
  case quant::t:                                                                                                 \
    return by_tokens<quant::t>(w, cnt, xrow, xin, n, max_cnt, rows, cols, q, d, y, ys, exact, by_count,          \
                               max_entries, s);
    Q8_TYPES(CASE)
#undef CASE
    default: return false;
  }
}

bool q8::gate_up(uint32_t type, const GateUp& g, uint32_t max_cnt, bool exact, bool by_count, uint32_t max_entries,
                 hipStream_t s) {
  const int qact = g.act == kActInk2 ? Q8_ACT_INK2 : Q8_ACT_LANE;
  const bool fused_round = g.hq && g.hqd &&
                           (l16_round_fused(type, type, g.cols, g.rows, qact) ||
                            l32_round_fused(type, type, g.cols, g.rows, qact));
  if (!g.wg || !g.wu || !g.cnt || !g.xrow || !g.q || !g.d || !g.n || g.n > MV_MAX_GROUP || !g.rows || !max_cnt ||
      max_cnt > Q8_MAX_TOKENS || !g.cols || g.cols % LANE_Q8_VALUES || (!g.h && !fused_round) ||
      (g.h && g.hs < g.rows) ||
      (g.act == kActInk2 && (!g.args.sg || !g.args.su || !std::isfinite(g.args.gcap) || !(g.args.gcap > 0.0f) ||
                             !std::isfinite(g.args.ucap) || !(g.args.ucap > 0.0f))))
    return false;
#if defined(__CUDACC__)
  if (g.act == kActInk2) {
    switch (type) {
#define CASE(t) \
  case quant::t: return gate_up_tokens<quant::t, kActInk2>(g, max_cnt, exact, by_count, max_entries, s);
      Q8_TYPES(CASE)
#undef CASE
      default: return false;
    }
  }
  switch (type) {
#define CASE(t) \
  case quant::t: return gate_up_tokens<quant::t, kActLane>(g, max_cnt, exact, by_count, max_entries, s);
    Q8_TYPES(CASE)
#undef CASE
    default: return false;
  }
#else
  switch (type) {
#define CASE(t) \
  case quant::t: return gate_up_tokens<quant::t>(g, max_cnt, exact, by_count, max_entries, s);
    Q8_TYPES(CASE)
#undef CASE
    default: return false;
  }
#endif
}

bool q8::round_entries(const float* x, const int32_t* xrow, const int32_t* cnt, uint32_t n_ent, uint32_t max_cnt,
                       uint32_t cols, uint32_t xs, int8_t* q, float* d, hipStream_t s) {
  if (!x || !xrow || !cnt || !q || !d || !n_ent || n_ent > launches::kMaxGridY || !max_cnt || !cols ||
      cols % LANE_Q8_VALUES || xs < cols)
    return false;
  const uint64_t blocks = (uint64_t) max_cnt * (cols / LANE_Q8_VALUES);
  const uint64_t gx = (blocks + q8::kWavesPerBlock - 1) / q8::kWavesPerBlock;
  if (gx > 0xffffffffu) return false;
  q8::round_entries_kernel<<<dim3((uint32_t) gx, n_ent), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
      x, xrow, cnt, cols, xs, q, d);
  return hipGetLastError() == hipSuccess;
}

extern "C" bool q8_round(const float* x, uint32_t rows, uint32_t cols, uint32_t xs, int8_t* q, float* d,
                         void* stream) {
  if (!x || !q || !d || !rows || !cols || cols % LANE_Q8_VALUES || xs < cols) return false;
  const uint64_t blocks = (uint64_t) rows * (cols / LANE_Q8_VALUES);
  const uint64_t gx = (blocks + q8::kWavesPerBlock - 1) / q8::kWavesPerBlock;
  if (gx > 0xffffffffu) return false;
  q8::round_kernel<<<(unsigned) gx, q8::kWave * q8::kWavesPerBlock, 0, (hipStream_t) stream>>>(x, rows, cols, xs, q, d);
  return hipGetLastError() == hipSuccess;
}

// the table's QTYPE_Q8 rows (qtype.h) - test_qtype_gpu holds them to Q8_TYPES' kernels
#define Q8_ROW(name, id, values, bytes, paths) || (type == (id) && ((paths) & QTYPE_Q8))
extern "C" bool q8_takes(uint32_t type) { return false QTYPES(Q8_ROW); }
#undef Q8_ROW

extern "C" bool q8_enabled(void) {
  const char* v = getenv("OSMOS_Q8");
  return !v || atoi(v) != 0;
}

extern "C" bool q8_group_tok(uint32_t type, const void* const* w, const int32_t* cnt, const int32_t* xrow,
                             const int32_t* xin, uint32_t n, uint32_t max_cnt, uint32_t rows, uint32_t cols,
                             const int8_t* q, const float* d, float* y, uint32_t ys, void* stream) {
  return q8::group(type, w, cnt, xrow, xin, n, max_cnt, rows, cols, q, d, y, ys, false, false, 0,
                   (hipStream_t) stream);
}

extern "C" bool q8_gate_up(uint32_t type, const void* const* wg, const void* const* wu, const int32_t* cnt,
                           const int32_t* xrow, const int32_t* xin, const int32_t* win, uint32_t n, uint32_t max_cnt,
                           uint32_t rows, uint32_t cols, const int8_t* q, const float* d, const float* scale, float lim,
                           float* h, uint32_t hs, void* stream) {
  const q8::GateUp g = {wg, wu, cnt, xrow, xin, n, rows, cols, q, d, q8::kActLane,
                        {scale, win, lim, nullptr, nullptr, 0.0f, 0.0f}, h, hs, nullptr, nullptr};
  return q8::gate_up(type, g, max_cnt, false, false, 0, (hipStream_t) stream);
}
