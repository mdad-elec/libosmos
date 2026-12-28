// m5_head.hip's screen where the full head is mm.h's: the scores left are mm's own sums (its f16 rows against the x16,
// WMMA by WMMA in mm_split's order), so its bits. up to 16 ids x 16 rows a wave at once: what one WMMA holds
#include <cstdint>

extern "C" {
#include "osmos/gpu/m5_head.h"
}

#if !defined(__CUDACC__)
#include "launch.h"
#include "m5_head_rows.h"
#include "mm.h"

extern "C" {
#include "osmos/gpu/mm.h"
#include "osmos/gpu/quant.h"
#include "osmos/model/qtype.h"
}

namespace {

using launches::ok;
using launches::st;
using namespace m5_head;
using mm::f8;
using mm::kTile;
using quant::h8;

constexpr int kWaves = kThreads / kWave, kStep = 4;  // kStep: the WMMA steps whose loads are in flight together

// a score through the copy reads the F32 x, mm's its f16: 2^-11 |w| |x| apart, by blocks as well as whole. then both
// sums' rounding: mm's at most 24 slabs x 8 WMMAs x 2 + 8 adds on a path, truncated at worst, 4.7e-5 |w| |x|; mv's
// 6.1e-6 |w| |x|. each taken wider by a tenth and by half
constexpr float kHalfUp = 5.4e-4f, kSumUp = 8.0e-5f;
// x under f16's normal range is off by 2^-25 a value, not 2^-11 of itself: over kHalfUp, in a norm of x's
constexpr float kRowTiny = 4.0e-3f, kBlockTiny = 4.0e-4f;

struct Split {
  uint32_t slab, waves;
};

// mm::tile's sums of 16 rows x 16 tokens by one wave: lane l the row id (-1: none, zero) of A's row l % 16
template <quant::Type T>
__device__ inline __attribute__((always_inline)) f8 exact_tile(const uint8_t* w, int id, uint32_t cols,
                                                               const _Float16* xb, Split sp) {
  const int half = threadIdx.x % kWave / kTile;
  f8 sum = {};
  for (uint32_t p = 0; p < sp.waves; p++) {
    f8 acc = {};
    for (uint32_t k0 = p * sp.slab; k0 < cols; k0 += sp.waves * sp.slab)
      for (uint32_t g = 0; g < sp.slab / kTile; g += kStep) {
        h8 mine[kStep];
        osmos_fb b[kStep];
#pragma unroll
        for (int u = 0; u < kStep; u++) {
          mine[u] = h8{};
          int k;
          if (id >= 0) {
            const uint8_t* c = quant::at<T>(w, (uint32_t) id, cols, k0 / quant::kChunk + 2 * (g + u) + half, &k);
            mine[u] = quant::decode_h<T>(c, k);
          }
          b[u] = osmos_load_b(xb + (uint64_t) (k0 / kTile + g + u) * mm::kFrag);
        }
#pragma unroll
        for (int u = 0; u < kStep; u++) {
          const h8 theirs = mm::lane_other_half(mine[u]);
          mm::h16 a;
#pragma unroll
          for (int j = 0; j < quant::kChunk; j++)
            a[j] = half ? theirs[j] : mine[u][j], a[quant::kChunk + j] = half ? mine[u][j] : theirs[j];
          acc = osmos_mma(a, b[u], acc);
        }
      }
    if (p) sum += acc;
    else sum = acc;
  }
  return sum;
}

// m5_head.hip's bound_kernel, w as mm reads it (f16) and x's own f16 rounding in both bounds
template <quant::Type T>
__global__ __launch_bounds__(kThreads) void bound_mm_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ q,
                                                            uint32_t rows, uint32_t cols, Bounds out) {
  __shared__ float lds[kWaves][kMaxBlocks];
  const uint32_t row = blockIdx.x * kWaves + threadIdx.x / kWave, lane = threadIdx.x % kWave;
  if (row >= rows) return;
  const uint8_t* qb = quant::row_base<quant::kQ4_0>(q, row, cols);
  float* eb = lds[threadIdx.x / kWave];
  const uint32_t nb = cols / M5_HEAD_BLOCK;
  float ee = 0.0f, ww = 0.0f, most = 0.0f;
  for (uint32_t b = lane; b < nb; b += kWave) {  // a lane a block
    float e2 = 0.0f, w2 = 0.0f;
#pragma unroll
    for (uint32_t c = b * kBlockChunks; c < (b + 1) * kBlockChunks; c++) {
      int k;
      float u[quant::kChunk];
      const uint8_t* p = quant::at<T>(w, row, cols, c, &k);
      const h8 v = quant::decode_h<T>(p, k);
      p = quant::chunk_at<quant::kQ4_0>(qb, row, c, &k);
      quant::decode<quant::kQ4_0>(p, k, u);
#pragma unroll
      for (int j = 0; j < quant::kChunk; j++) {
        const float f = (float) v[j], e = f - u[j];
        e2 = fmaf(e, e, e2), w2 = fmaf(f, f, w2);
      }
    }
    ee += e2, ww += w2, eb[b] = kNormUp * norm_up(e2) + kHalfUp * norm_up(w2), most = fmaxf(most, eb[b]);
  }
  const float wn = norm_up(wave_sum(ww)), round = kSumUp * wn + kTiny;
  const float whole = kNormUp * norm_up(wave_sum(ee)) + kHalfUp * wn + round;
  most = wave_max(most) + round;
  const float unit = kNormUp * most / 255.0f;
  if (!lane) out.radius[row] = whole < kHuge ? make_float2(whole, kNormUp * unit) : make_float2(INFINITY, INFINITY);
  for (uint32_t b = lane; b < nb; b += kWave)
    out.block[(uint64_t) row * nb + b] = (uint8_t) fminf(ceilf((eb[b] + round) / unit), 255.0f);
}

// a wave a slice of the ids and 16 rows: each row's greatest bounded score's id, all scored at once (A's row r the id
// of row r: the tile's diagonal)
template <quant::Type T>
__global__ __launch_bounds__(kThreads) void seed_mm_kernel(const uint8_t* __restrict__ w, uint32_t V, uint32_t cols,
                                                           const _Float16* __restrict__ x16, uint32_t rows,
                                                           const float* __restrict__ y, float* __restrict__ peaks,
                                                           Split sp) {
  const uint32_t r0 = blockIdx.y * kTile, s = blockIdx.x * kWaves + threadIdx.x / kWave, lane = threadIdx.x % kWave;
  const uint32_t nr = rows - r0 < (uint32_t) kTile ? rows - r0 : (uint32_t) kTile, per = V / kSeeds;
  int mine = -1;
  for (uint32_t r = 0; r < nr; r++) {
    const float* row = y + (uint64_t) (r0 + r) * V;
    float bv = -INFINITY;
    uint32_t bi = s * per + lane;
    for (uint32_t i = s * per + lane; i < (s + 1) * per; i += kWave)
      if (row[i] > bv) bv = row[i], bi = i;
    const uint32_t mask = __ballot(bv == wave_max(bv));
    const int id = __shfl((int) bi, mask ? __ffs(mask) - 1 : 0, kWave);
    if (r == lane % kTile) mine = id;
  }
  const f8 v = exact_tile<T>(w, mine, cols, x16 + mm::x16_at(r0, 0, cols), sp);
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const uint32_t r = (uint32_t) osmos_acc_row(j);
    if (r == (uint32_t) osmos_acc_col(j) && r < nr) peaks[(uint64_t) (r0 + r) * kSeeds + s] = v[j];
  }
}

__global__ __launch_bounds__(kWave) void row_mm_kernel(const float* __restrict__ x, uint32_t cols,
                                                       const float* __restrict__ peaks, float margin,
                                                       Row* __restrict__ out) {
  const uint32_t r = blockIdx.x, lane = threadIdx.x;
  float xx = 0.0f, m = -INFINITY;
  for (uint32_t b = lane; b < cols / M5_HEAD_BLOCK; b += kWave) {
    const float* v = x + (uint64_t) r * cols + b * M5_HEAD_BLOCK;
    float x2 = 0.0f;
    for (uint32_t j = 0; j < M5_HEAD_BLOCK; j++) x2 = fmaf(v[j], v[j], x2);
    xx += x2, out[r].block[b] = kNormUp * norm_up(x2) + kBlockTiny;
  }
  for (uint32_t s = lane; s < kSeeds; s += kWave) m = fmaxf(m, peaks[(uint64_t) r * kSeeds + s]);
  xx = wave_sum(xx), m = wave_max(m);
  if (!lane) out[r].cut = nextafterf(m - margin, -INFINITY), out[r].norm = kNormUp * norm_up(xx) + kRowTiny;
}

// a lane an id, 16 rows at once: both bounds, then the ids any row keeps, 16 an exact_tile
template <quant::Type T>
__global__ __launch_bounds__(kThreads) void rescore_mm_kernel(const uint8_t* __restrict__ w, uint32_t V, uint32_t cols,
                                                              const _Float16* __restrict__ x16, uint32_t rows, Bounds b,
                                                              const Row* __restrict__ side, float* __restrict__ y,
                                                              Split sp) {
  __shared__ float s_blk[kTile][kMaxBlocks], s_cut[kTile], s_norm[kTile];
  __shared__ uint32_t s_rows[kWaves][kWave];
  __shared__ int s_id[kWaves][kTile];
  const uint32_t r0 = blockIdx.y * kTile, nb = cols / M5_HEAD_BLOCK, words = nb / 4u;
  const uint32_t nr = rows - r0 < (uint32_t) kTile ? rows - r0 : (uint32_t) kTile;
  for (uint32_t k = threadIdx.x; k < nr * nb; k += kThreads) s_blk[k / nb][k % nb] = side[r0 + k / nb].block[k % nb];
  if (threadIdx.x < nr) s_cut[threadIdx.x] = side[r0 + threadIdx.x].cut, s_norm[threadIdx.x] = side[r0 + threadIdx.x].norm;
  __syncthreads();
  const uint32_t i = blockIdx.x * kThreads + threadIdx.x, wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
  float* yb = y + (uint64_t) r0 * V;
  const float2 radius = b.radius[i];
  uint32_t in = 0u;
  for (uint32_t r = 0; r < nr; r++)
    if (!(fmaf(s_norm[r], radius.x, yb[(uint64_t) r * V + i]) < s_cut[r])) in |= 1u << r;
  if (in) {
    const uint32_t* code = (const uint32_t*) b.block + (uint64_t) i * words;
    uint32_t c[kMaxBlocks / 4];
    for (uint32_t k = 0; k < words; k++) c[k] = code[k];
    uint32_t left = 0u;
    for (uint32_t m = in; m; m &= m - 1u) {
      const uint32_t r = (uint32_t) __ffs(m) - 1u;
      float t = 0.0f;
      for (uint32_t k = 0; k < words; k++)
#pragma unroll
        for (int j = 0; j < 4; j++) t = fmaf((float) ((c[k] >> (8 * j)) & 0xFFu), s_blk[r][4 * k + j], t);
      if (!(fmaf(radius.y, t, yb[(uint64_t) r * V + i]) < s_cut[r])) left |= 1u << r;
    }
    in = left;
  }
  for (uint32_t r = 0; r < nr; r++)
    if (!(in >> r & 1u)) yb[(uint64_t) r * V + i] = -INFINITY;
  uint32_t any = __ballot(in != 0u);
  if (!any) return;
  s_rows[wave][lane] = in;
  const _Float16* xb = x16 + mm::x16_at(r0, 0, cols);
  while (any) {
    int mine = -1;
    for (uint32_t c = 0; c < (uint32_t) kTile; c++) {
      const int at = any ? __ffs(any) - 1 : -1;
      if (c == lane % kTile) mine = at;
      any &= any - 1u;  // (0 stays 0)
    }
    if (lane < (uint32_t) kTile) s_id[wave][lane] = mine;
    osmos_wave_barrier();
    const f8 v = exact_tile<T>(w, mine < 0 ? -1 : (int) (i - lane) + mine, cols, xb, sp);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int at = s_id[wave][osmos_acc_row(j)], t = osmos_acc_col(j);
      if (at >= 0 && (s_rows[wave][at] >> t & 1u)) yb[(uint64_t) t * V + (i - lane) + at] = v[j];
    }
    osmos_wave_barrier();
  }
}

template <quant::Type T>
bool run_bounds(const void* w, const void* q4, uint32_t V, uint32_t cols, void* bounds, void* stream) {
  bound_mm_kernel<T><<<V / kWaves, kThreads, 0, st(stream)>>>((const uint8_t*) w, (const uint8_t*) q4, V, cols,
                                                              bounds_of(bounds, V));
  return ok();
}

template <quant::Type T>
bool run_screen(const void* w, const void* bounds, uint32_t V, uint32_t cols, const float* x, const void* x16,
                uint32_t rows, float margin, float* y, void* scratch, Split sp, void* stream) {
  Row* side = (Row*) scratch;
  float* peaks = (float*) (side + rows);
  const uint8_t* wb = (const uint8_t*) w;
  const _Float16* xh = (const _Float16*) x16;
  const uint32_t tiles = (rows + kTile - 1u) / kTile;
  seed_mm_kernel<T><<<dim3(kSeeds / kWaves, tiles), kThreads, 0, st(stream)>>>(wb, V, cols, xh, rows, y, peaks, sp);
  if (!ok()) return false;
  row_mm_kernel<<<rows, kWave, 0, st(stream)>>>(x, cols, peaks, margin, side);
  if (!ok()) return false;
  rescore_mm_kernel<T><<<dim3(V / kThreads, tiles), kThreads, 0, st(stream)>>>(wb, V, cols, xh, rows,
                                                                              bounds_of(bounds, V), side, y, sp);
  return ok();
}

bool split_of(uint32_t type, uint32_t V, uint32_t cols, Split* sp) {
  return (type == QTYPE_Q8_0 || type == QUANT_BF16R) && m5_head_shape(QTYPE_Q8_0, V, cols) &&
         mm_split(type, cols, &sp->slab, &sp->waves) && sp->slab % (kTile * kStep) == 0;
}

}  // namespace

extern "C" bool m5_head_mm_shape(uint32_t type, uint32_t V, uint32_t cols) {
  Split sp;
  return split_of(type, V, cols, &sp);
}

extern "C" bool m5_head_mm_bounds(uint32_t type, const void* w, const void* q4, uint32_t V, uint32_t cols, void* bounds,
                                  void* stream) {
  if (!w || !q4 || !bounds || !m5_head_mm_shape(type, V, cols)) return false;
  return type == QTYPE_Q8_0 ? run_bounds<quant::kQ8_0>(w, q4, V, cols, bounds, stream)
                            : run_bounds<quant::kBF16R>(w, q4, V, cols, bounds, stream);
}

extern "C" bool m5_head_mm_screen(uint32_t type, const void* w, const void* bounds, uint32_t V, uint32_t cols,
                                  const float* x, const void* x16, uint32_t rows, float margin, float* y, void* scratch,
                                  void* stream) {
  Split sp;
  if (!w || !bounds || !x || !x16 || !launches::a16(x16) || !y || !scratch || !rows || rows > MM_MAX_TOKENS ||
      !(margin >= 0.0f) || !split_of(type, V, cols, &sp))
    return false;
  return type == QTYPE_Q8_0
             ? run_screen<quant::kQ8_0>(w, bounds, V, cols, x, x16, rows, margin, y, scratch, sp, stream)
             : run_screen<quant::kBF16R>(w, bounds, V, cols, x, x16, rows, margin, y, scratch, sp, stream);
}
#else
extern "C" bool m5_head_mm_shape(uint32_t, uint32_t, uint32_t) { return false; }
extern "C" bool m5_head_mm_bounds(uint32_t, const void*, const void*, uint32_t, uint32_t, void*, void*) { return false; }
extern "C" bool m5_head_mm_screen(uint32_t, const void*, const void*, uint32_t, uint32_t, const float*, const void*,
                                  uint32_t, float, float*, void*, void*) {
  return false;
}
#endif
