/* CUDA-only hybrid Tier-1 pinned-RAM Q4_128 AVX-512 VNNI expert pool for Hy4.1 decode/verify.
   Matches GPU q8::gate_up_fused_body_16<kQ4_128> + q8::group_tok_body<kQ4_128, NT, 16> 0-ULP bit-for-bit:
   - Q4_128 block: 68 bytes = float d + 4 sub-blocks x 16 bytes (low nibbles vals 0..15, high nibbles vals 16..31)
   - Sub-block sum: d * (float)(dot_unsigned - 8 * sum(x_q))  (exact combine<kQ4_128>)
   - 16-lane fmaf accumulation + exact 16-lane XOR reduction tree ((0+8)+(4+12)) + ...
   - Exact lane_swiglu + cpu_q8_round into L1-packed h_lo/h_hi/h_sum8/h_d with 1 spinning barrier. */
#define _GNU_SOURCE
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
static inline void cpu_pause(void) { _mm_pause(); }
#else
static inline void cpu_pause(void) { sched_yield(); }
#endif
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "cuda_hy4_cpu_q4_128.h"
#include "lane.h"
#include "osmos/cpu/q8.h"
#include "osmos/model/qtype.h"

#define Q4_128_VALS 128u
#define Q4_128_BYTES 68u
#define SPIN_IDLE_NS 2000000ull /* 2 ms spin between layers to avoid futex wakeup latency */

static uint64_t now_ns(void)
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

#if defined(__x86_64__) || defined(_M_X64)
static bool g_hy4_vnni_ok;
static void hy4_vnni_probe(void)
{
  __builtin_cpu_init();
  g_hy4_vnni_ok = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
                  __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
                  __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("fma");
}
#endif

bool hy4_cpu_q4_has_vnni(void)
{
#if defined(__x86_64__) || defined(_M_X64)
  static pthread_once_t once = PTHREAD_ONCE_INIT;
  pthread_once(&once, hy4_vnni_probe);
  return g_hy4_vnni_ok;
#else
  return false;
#endif
}

/* Exact 32-value Q8 rounding fallback (0-ULP identical to cpu_q8_round and GPU q8::round_wave) when cpu_q8_ready()
   is unavailable (e.g. Cascade Lake VNNI without VBMI, or scalar test fallback on non-AVX-512 CPUs). */
static inline void round_sub32_scalar(const float x[32], int8_t q[32], float *d_out)
{
  float amax = 0.0f;
  for (int i = 0; i < 32; i++)
  {
    if (isnan(x[i]))
    {
      memset(q, 0, 32);
      *d_out = NAN;
      return;
    }
    const float a = fabsf(x[i]);
    if (a > amax)
      amax = a;
  }
  const float inv = lane_q8_inv(amax);
  for (int i = 0; i < 32; i++)
    q[i] = (int8_t)lane_q8_round(x[i], inv);
  *d_out = lane_q8_scale(amax);
}

/* Pack 32 int8 values of sub-block s into 16-byte lo/hi halves and compute 8 * sum(q[0..31]). */
static inline void pack_sub32(const int8_t *q32, int8_t *lo16, int8_t *hi16, int32_t *sum8_out)
{
  memcpy(lo16, q32, 16);
  memcpy(hi16, q32 + 16, 16);
  int32_t s = 0;
  for (int i = 0; i < 32; i++)
    s += (int32_t)q32[i];
  *sum8_out = s << 3;
}

/* Pack full token vector xq[0..cols) into [n_q4][64] lo/hi buffers and [nblk] sum8 buffer. */
static void pack_vec(const int8_t *xq, uint32_t cols, int8_t *lo, int8_t *hi, int32_t *sum8)
{
  const uint32_t nblk = cols / 32u;
  for (uint32_t s = 0; s < nblk; s++)
  {
    const uint32_t blk = s >> 2, sub = s & 3u;
    pack_sub32(xq + (size_t)s * 32u, lo + (size_t)blk * 64u + (size_t)sub * 16u,
               hi + (size_t)blk * 64u + (size_t)sub * 16u, sum8 + s);
  }
}

/* Exact 16-lane GPU XOR reduction order:
   o=8: v[i] = a[i] + a[i+8] (i=0..7)
   o=4: u[i] = v[i] + v[i+4] (i=0..3)
   o=2: w[i] = u[i] + u[i+2] (i=0..1)
   o=1: res  = w[0] + w[1] */
static inline float reduce16_scalar(const float a[16])
{
  const float v0 = a[0] + a[8], v1 = a[1] + a[9], v2 = a[2] + a[10], v3 = a[3] + a[11];
  const float v4 = a[4] + a[12], v5 = a[5] + a[13], v6 = a[6] + a[14], v7 = a[7] + a[15];
  const float u0 = v0 + v4, u1 = v1 + v5, u2 = v2 + v6, u3 = v3 + v7;
  const float w0 = u0 + u2, w1 = u1 + u3;
  return w0 + w1;
}

static void q4_128_rows_scalar(const uint8_t *w, uint32_t cols, uint32_t r0, uint32_t r1, uint32_t nt,
                               const int8_t *const *x_lo, const int8_t *const *x_hi, const int32_t *const *x_sum8,
                               const float *const *x_d, float *const *y_out)
{
  const uint32_t n_q4 = cols / Q4_128_VALS;
  const uint64_t rbytes = (uint64_t)n_q4 * Q4_128_BYTES;
  for (uint32_t r = r0; r < r1; r++)
  {
    const uint8_t *rb = w + (uint64_t)r * rbytes;
    for (uint32_t t = 0; t < nt; t++)
    {
      float acc[16] = {0};
      const int8_t *lo_t = x_lo[t], *hi_t = x_hi[t];
      const int32_t *s8_t = x_sum8[t];
      const float *xd_t = x_d[t];
      for (uint32_t blk = 0; blk < n_q4; blk++)
      {
        const uint8_t *b = rb + (size_t)blk * Q4_128_BYTES;
        float d;
        memcpy(&d, b, 4);
        for (uint32_t sub = 0; sub < 4u; sub++)
        {
          const uint32_t s = (blk << 2) + sub;
          const uint8_t *qb = b + 4u + (size_t)sub * 16u;
          const int8_t *xl = lo_t + (size_t)blk * 64u + (size_t)sub * 16u;
          const int8_t *xh = hi_t + (size_t)blk * 64u + (size_t)sub * 16u;
          int32_t dot = 0;
          for (uint32_t i = 0; i < 16u; i++)
          {
            const uint8_t byte = qb[i];
            dot += (int32_t)(byte & 0x0Fu) * (int32_t)xl[i] + (int32_t)(byte >> 4) * (int32_t)xh[i];
          }
          const float bsum = d * (float)(dot - s8_t[s]);
          acc[s & 15u] = fmaf(xd_t[s], bsum, acc[s & 15u]);
        }
      }
      y_out[t][r - r0] = reduce16_scalar(acc);
    }
  }
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,fma"))) static inline float reduce16_avx512(__m512 acc)
{
  const __m256 v = _mm256_add_ps(_mm512_castps512_ps256(acc), _mm512_extractf32x8_ps(acc, 1));
  const __m128 u = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  const __m128 w = _mm_add_ps(u, _mm_movehl_ps(u, u));
  const __m128 s = _mm_add_ss(w, _mm_shuffle_ps(w, w, 1));
  return _mm_cvtss_f32(s);
}

/* Horizontally sum 4 blocks' 16x i32 partial sums (4 lanes per sub-block) into one 16x i32 vector ordered
   [b0s0,b0s1,b0s2,b0s3, b1s0..3, b2s0..3, b3s0..3]. */
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,fma"))) static inline __m512i
hsum4x4_epi32(__m512i p0, __m512i p1, __m512i p2, __m512i p3, __m512i perm_idx)
{
  const __m512i s0 = _mm512_add_epi32(_mm512_unpacklo_epi32(p0, p1), _mm512_unpackhi_epi32(p0, p1));
  const __m512i s1 = _mm512_add_epi32(_mm512_unpacklo_epi32(p2, p3), _mm512_unpackhi_epi32(p2, p3));
  const __m512i t0 = _mm512_add_epi32(_mm512_unpacklo_epi64(s0, s1), _mm512_unpackhi_epi64(s0, s1));
  return _mm512_permutexvar_epi32(perm_idx, t0);
}

/* Process 1..4 tokens simultaneously against weight rows [r0, r1) (reads each weight byte ONCE per 4 tokens). */
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,fma"))) static void
q4_128_rows_vnni_4(const uint8_t *w, uint32_t cols, uint32_t r0, uint32_t r1, uint32_t nt, const int8_t *const *x_lo,
                   const int8_t *const *x_hi, const int32_t *const *x_sum8, const float *const *x_d,
                   float *const *y_out)
{
  const uint32_t n_q4 = cols / Q4_128_VALS;
  const uint64_t rbytes = (uint64_t)n_q4 * Q4_128_BYTES;
  const __m512i mask0f = _mm512_set1_epi8(0x0F);
  const __m512i perm_idx = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
  const __m512i zero = _mm512_setzero_si512();

  /* Handle remainder stripes when n_q4 is not a multiple of 4 (e.g. cols=256/384/640) via scalar tail */
  const uint32_t n_stripes = n_q4 >> 2;
  const uint32_t tail_blk0 = n_stripes << 2;

  for (uint32_t r = r0; r < r1; r++)
  {
    const uint8_t *rb = w + (uint64_t)r * rbytes;
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps(), acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    for (uint32_t st = 0; st < n_stripes; st++)
    {
      const uint32_t b0 = st << 2;
      const uint8_t *p0 = rb + (size_t)(b0 + 0u) * Q4_128_BYTES;
      const uint8_t *p1 = rb + (size_t)(b0 + 1u) * Q4_128_BYTES;
      const uint8_t *p2 = rb + (size_t)(b0 + 2u) * Q4_128_BYTES;
      const uint8_t *p3 = rb + (size_t)(b0 + 3u) * Q4_128_BYTES;
      float d0, d1, d2, d3;
      memcpy(&d0, p0, 4), memcpy(&d1, p1, 4), memcpy(&d2, p2, 4), memcpy(&d3, p3, 4);
      const __m512 d_vec = _mm512_setr_ps(d0, d0, d0, d0, d1, d1, d1, d1, d2, d2, d2, d2, d3, d3, d3, d3);

      const __m512i raw0 = _mm512_loadu_si512((const void *)(p0 + 4));
      const __m512i raw1 = _mm512_loadu_si512((const void *)(p1 + 4));
      const __m512i raw2 = _mm512_loadu_si512((const void *)(p2 + 4));
      const __m512i raw3 = _mm512_loadu_si512((const void *)(p3 + 4));

      const __m512i lo0 = _mm512_and_si512(raw0, mask0f);
      const __m512i hi0 = _mm512_and_si512(_mm512_srli_epi16(raw0, 4), mask0f);
      const __m512i lo1 = _mm512_and_si512(raw1, mask0f);
      const __m512i hi1 = _mm512_and_si512(_mm512_srli_epi16(raw1, 4), mask0f);
      const __m512i lo2 = _mm512_and_si512(raw2, mask0f);
      const __m512i hi2 = _mm512_and_si512(_mm512_srli_epi16(raw2, 4), mask0f);
      const __m512i lo3 = _mm512_and_si512(raw3, mask0f);
      const __m512i hi3 = _mm512_and_si512(_mm512_srli_epi16(raw3, 4), mask0f);

      const size_t x_off = (size_t)b0 * 64u;
      const size_t s_off = (size_t)b0 * 4u;

#define DO_TOK(TI, ACC)                                                                                               \
  do                                                                                                                  \
  {                                                                                                                   \
    const int8_t *xl = x_lo[TI] + x_off, *xh = x_hi[TI] + x_off;                                                      \
    __m512i q0 = _mm512_dpbusd_epi32(zero, lo0, _mm512_loadu_si512((const void *)(xl + 0)));                          \
    q0 = _mm512_dpbusd_epi32(q0, hi0, _mm512_loadu_si512((const void *)(xh + 0)));                                    \
    __m512i q1 = _mm512_dpbusd_epi32(zero, lo1, _mm512_loadu_si512((const void *)(xl + 64)));                         \
    q1 = _mm512_dpbusd_epi32(q1, hi1, _mm512_loadu_si512((const void *)(xh + 64)));                                   \
    __m512i q2 = _mm512_dpbusd_epi32(zero, lo2, _mm512_loadu_si512((const void *)(xl + 128)));                        \
    q2 = _mm512_dpbusd_epi32(q2, hi2, _mm512_loadu_si512((const void *)(xh + 128)));                                  \
    __m512i q3 = _mm512_dpbusd_epi32(zero, lo3, _mm512_loadu_si512((const void *)(xl + 192)));                        \
    q3 = _mm512_dpbusd_epi32(q3, hi3, _mm512_loadu_si512((const void *)(xh + 192)));                                  \
    const __m512i dots = hsum4x4_epi32(q0, q1, q2, q3, perm_idx);                                                     \
    const __m512i s8 = _mm512_loadu_si512((const void *)(x_sum8[TI] + s_off));                                        \
    const __m512 bsum = _mm512_mul_ps(d_vec, _mm512_cvtepi32_ps(_mm512_sub_epi32(dots, s8)));                         \
    const __m512 xd = _mm512_loadu_ps(x_d[TI] + s_off);                                                               \
    ACC = _mm512_fmadd_ps(xd, bsum, ACC);                                                                             \
  } while (0)

      DO_TOK(0, acc0);
      if (nt >= 2u)
        DO_TOK(1, acc1);
      if (nt >= 3u)
        DO_TOK(2, acc2);
      if (nt >= 4u)
        DO_TOK(3, acc3);
#undef DO_TOK
    }

    if (tail_blk0 == n_q4)
    {
      y_out[0][r - r0] = reduce16_avx512(acc0);
      if (nt >= 2u)
        y_out[1][r - r0] = reduce16_avx512(acc1);
      if (nt >= 3u)
        y_out[2][r - r0] = reduce16_avx512(acc2);
      if (nt >= 4u)
        y_out[3][r - r0] = reduce16_avx512(acc3);
    }
    else
    {
      __m512 accs[4] = {acc0, acc1, acc2, acc3};
      for (uint32_t t = 0; t < nt; t++)
      {
        float a[16];
        _mm512_storeu_ps(a, accs[t]);
        for (uint32_t blk = tail_blk0; blk < n_q4; blk++)
        {
          const uint8_t *b = rb + (size_t)blk * Q4_128_BYTES;
          float d;
          memcpy(&d, b, 4);
          for (uint32_t sub = 0; sub < 4u; sub++)
          {
            const uint32_t s = (blk << 2) + sub;
            const uint8_t *qb = b + 4u + (size_t)sub * 16u;
            const int8_t *xl = x_lo[t] + (size_t)blk * 64u + (size_t)sub * 16u;
            const int8_t *xh = x_hi[t] + (size_t)blk * 64u + (size_t)sub * 16u;
            int32_t dot = 0;
            for (uint32_t i = 0; i < 16u; i++)
              dot += (int32_t)(qb[i] & 0x0Fu) * (int32_t)xl[i] + (int32_t)(qb[i] >> 4) * (int32_t)xh[i];
            a[s & 15u] = fmaf(x_d[t][s], d * (float)(dot - x_sum8[t][s]), a[s & 15u]);
          }
        }
        y_out[t][r - r0] = reduce16_scalar(a);
      }
    }
  }
}
#endif

struct Hy4CpuQ4Pool
{
  int n_threads;
  bool use_vnni, use_cpu_q8_round;
  pthread_t th[HY4_CPU_Q4_MAX_THREADS];
  uint32_t max_tok, max_rows, dim, ff;

  /* Packed input tokens [max_tok] */
  int8_t *x_lo, *x_hi;
  int32_t *x_sum8;

  /* Packed intermediate SwiGLU->Q8 activations [max_rows] */
  int8_t *h_lo, *h_hi;
  int32_t *h_sum8;
  float *h_d;

  /* Synchronization */
  pthread_mutex_t mu;
  pthread_cond_t wake, idle;
  Hy4CpuQ4Job job;
  uint64_t gen;
  bool busy, quit, all_ok, failed;
  int sleeping, waiters, left, arrived;
  unsigned phase;
};

static void barrier(Hy4CpuQ4Pool *p)
{
  const unsigned ph = __atomic_load_n(&p->phase, __ATOMIC_ACQUIRE);
  if (__atomic_add_fetch(&p->arrived, 1, __ATOMIC_ACQ_REL) == p->n_threads)
  {
    __atomic_store_n(&p->arrived, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&p->phase, ph + 1u, __ATOMIC_RELEASE);
    return;
  }
  while (__atomic_load_n(&p->phase, __ATOMIC_ACQUIRE) == ph)
    cpu_pause();
}

static inline void share(int id, int n, uint64_t total, uint64_t *a, uint64_t *b)
{
  *a = (uint64_t)((__uint128_t)total * (uint64_t)id / (uint64_t)n);
  *b = (uint64_t)((__uint128_t)total * (uint64_t)(id + 1) / (uint64_t)n);
}

static void run_gate_up_chunk(Hy4CpuQ4Pool *p, const Hy4CpuQ4Expert *e, uint32_t r0, uint32_t r1)
{
  const Hy4CpuQ4Job *j = &p->job;
  const uint32_t D = j->dim, FF = j->ff;
  const uint32_t nblk_d = D / 32u, nblk_f = FF / 32u;
  const uint32_t n_q4_d = D / Q4_128_VALS, n_q4_f = FF / Q4_128_VALS;
  const size_t x_stride = (size_t)n_q4_d * 64u;
  const size_t h_stride = (size_t)n_q4_f * 64u;

  /* Process 32 output rows at a time x up to 4 tokens so gate/up/swiglu stay 100% in L1 cache. */
  for (uint32_t t0 = 0; t0 < e->cnt; t0 += 4u)
  {
    const uint32_t nt = e->cnt - t0 < 4u ? e->cnt - t0 : 4u;
    const int8_t *xlo[4], *xhi[4];
    const int32_t *xs8[4];
    const float *xd[4];
    float sc[4];
    for (uint32_t ti = 0; ti < nt; ti++)
    {
      const uint32_t row = e->out0 + t0 + ti;
      const uint32_t tok = j->row_tok[row];
      xlo[ti] = p->x_lo + (size_t)tok * x_stride;
      xhi[ti] = p->x_hi + (size_t)tok * x_stride;
      xs8[ti] = p->x_sum8 + (size_t)tok * nblk_d;
      xd[ti] = j->xqd + (size_t)tok * nblk_d;
      sc[ti] = j->row_scale[row];
    }

    for (uint32_t rb = r0; rb < r1; rb += 32u)
    {
      float g_buf[4][32], u_buf[4][32];
      float *gp[4] = {g_buf[0], g_buf[1], g_buf[2], g_buf[3]};
      float *up[4] = {u_buf[0], u_buf[1], u_buf[2], u_buf[3]};
#if defined(__x86_64__) || defined(_M_X64)
      if (p->use_vnni)
      {
        q4_128_rows_vnni_4((const uint8_t *)e->gate, D, rb, rb + 32u, nt, xlo, xhi, xs8, xd, gp);
        q4_128_rows_vnni_4((const uint8_t *)e->up, D, rb, rb + 32u, nt, xlo, xhi, xs8, xd, up);
      }
      else
#endif
      {
        q4_128_rows_scalar((const uint8_t *)e->gate, D, rb, rb + 32u, nt, xlo, xhi, xs8, xd, gp);
        q4_128_rows_scalar((const uint8_t *)e->up, D, rb, rb + 32u, nt, xlo, xhi, xs8, xd, up);
      }
      const uint32_t s = rb >> 5, blk = s >> 2, sub = s & 3u;
      for (uint32_t ti = 0; ti < nt; ti++)
      {
        const uint32_t row = e->out0 + t0 + ti;
        float h32[32];
        for (uint32_t i = 0; i < 32u; i++)
          h32[i] = lane_swiglu(g_buf[ti][i], u_buf[ti][i], j->lim, sc[ti]);
        int8_t q32[32];
        float d32 = 0.0f;
        if (p->use_cpu_q8_round)
        {
          if (!cpu_q8_round(h32, 1u, 32u, 32u, q32, &d32))
          {
            __atomic_store_n(&p->failed, true, __ATOMIC_RELAXED);
            return;
          }
        }
        else
          round_sub32_scalar(h32, q32, &d32);
        p->h_d[(size_t)row * nblk_f + s] = d32;
        pack_sub32(q32, p->h_lo + (size_t)row * h_stride + (size_t)blk * 64u + (size_t)sub * 16u,
                   p->h_hi + (size_t)row * h_stride + (size_t)blk * 64u + (size_t)sub * 16u,
                   p->h_sum8 + (size_t)row * nblk_f + s);
      }
    }
  }
}

static void run_down_chunk(Hy4CpuQ4Pool *p, const Hy4CpuQ4Expert *e, uint32_t r0, uint32_t r1)
{
  const Hy4CpuQ4Job *j = &p->job;
  const uint32_t D = j->dim, FF = j->ff;
  const uint32_t nblk_f = FF / 32u, n_q4_f = FF / Q4_128_VALS;
  const size_t h_stride = (size_t)n_q4_f * 64u;

  for (uint32_t t0 = 0; t0 < e->cnt; t0 += 4u)
  {
    const uint32_t nt = e->cnt - t0 < 4u ? e->cnt - t0 : 4u;
    const int8_t *hlo[4], *hhi[4];
    const int32_t *hs8[4];
    const float *hd[4];
    float *yp[4];
    for (uint32_t ti = 0; ti < nt; ti++)
    {
      const uint32_t row = e->out0 + t0 + ti;
      hlo[ti] = p->h_lo + (size_t)row * h_stride;
      hhi[ti] = p->h_hi + (size_t)row * h_stride;
      hs8[ti] = p->h_sum8 + (size_t)row * nblk_f;
      hd[ti] = p->h_d + (size_t)row * nblk_f;
      yp[ti] = j->y_out + (size_t)row * D + r0;
    }
#if defined(__x86_64__) || defined(_M_X64)
    if (p->use_vnni)
      q4_128_rows_vnni_4((const uint8_t *)e->down, FF, r0, r1, nt, hlo, hhi, hs8, hd, yp);
    else
#endif
      q4_128_rows_scalar((const uint8_t *)e->down, FF, r0, r1, nt, hlo, hhi, hs8, hd, yp);
  }
}

static void run_worker(Hy4CpuQ4Pool *p, int id)
{
  const Hy4CpuQ4Job *j = &p->job;
  const uint32_t D = j->dim, FF = j->ff;
  const uint32_t nblk_f = FF / 32u;

  /* Phase 1: Gate + Up + SwiGLU + Q8_0 round + L1 pack (32-row chunks across all experts) */
  uint64_t a = 0, b = 0;
  share(id, p->n_threads, (uint64_t)j->n_experts * nblk_f, &a, &b);
  for (uint32_t k = (uint32_t)(a / nblk_f); k < j->n_experts && (uint64_t)k * nblk_f < b; k++)
  {
    const uint64_t lo = (uint64_t)k * nblk_f;
    const uint32_t r0 = (uint32_t)(a > lo ? a - lo : 0) * 32u;
    const uint32_t r1 = (uint32_t)(b < lo + nblk_f ? b - lo : nblk_f) * 32u;
    run_gate_up_chunk(p, &j->experts[k], r0, r1);
  }
  barrier(p);
  if (__atomic_load_n(&p->failed, __ATOMIC_RELAXED))
    return;

  /* Phase 2: Down projection into mapped pinned y_out */
  share(id, p->n_threads, (uint64_t)j->n_experts * D, &a, &b);
  for (uint32_t k = (uint32_t)(a / D); k < j->n_experts && (uint64_t)k * D < b; k++)
  {
    const uint64_t lo = (uint64_t)k * D;
    const uint32_t r0 = (uint32_t)(a > lo ? a - lo : 0);
    const uint32_t r1 = (uint32_t)(b < lo + D ? b - lo : D);
    run_down_chunk(p, &j->experts[k], r0, r1);
  }
}

typedef struct WorkerArg
{
  Hy4CpuQ4Pool *p;
  int id;
} WorkerArg;

static void *worker_main(void *arg)
{
  WorkerArg *wa = (WorkerArg *)arg;
  Hy4CpuQ4Pool *p = wa->p;
  const int id = wa->id;
  free(wa);

  uint64_t seen = 0;
  for (;;)
  {
    bool got = false;
    uint64_t spin_t0 = 0;
    for (uint32_t spin = 0;;)
    {
      if (__atomic_load_n(&p->gen, __ATOMIC_ACQUIRE) != seen)
      {
        got = true;
        break;
      }
      if (__atomic_load_n(&p->quit, __ATOMIC_ACQUIRE))
        return NULL;
      cpu_pause();
      if ((++spin & 2047u) == 0u)
      {
        const uint64_t now = now_ns();
        if (!spin_t0)
          spin_t0 = now;
        else if (now - spin_t0 >= SPIN_IDLE_NS)
          break;
      }
    }
    if (!got)
    {
      pthread_mutex_lock(&p->mu);
      __atomic_fetch_add(&p->sleeping, 1, __ATOMIC_SEQ_CST);
      while (__atomic_load_n(&p->gen, __ATOMIC_SEQ_CST) == seen && !__atomic_load_n(&p->quit, __ATOMIC_ACQUIRE))
        pthread_cond_wait(&p->wake, &p->mu);
      __atomic_fetch_sub(&p->sleeping, 1, __ATOMIC_RELAXED);
      const bool quit = __atomic_load_n(&p->quit, __ATOMIC_ACQUIRE);
      pthread_mutex_unlock(&p->mu);
      if (quit)
        return NULL;
    }
    seen = __atomic_load_n(&p->gen, __ATOMIC_ACQUIRE);
    run_worker(p, id);
    if (__atomic_sub_fetch(&p->left, 1, __ATOMIC_ACQ_REL) == 0)
    {
      const bool failed = __atomic_load_n(&p->failed, __ATOMIC_RELAXED);
      if (p->job.seq)
        __atomic_store_n(p->job.seq, p->job.seq_val | (failed ? 0x80000000u : 0u), __ATOMIC_RELEASE);
      p->all_ok = p->all_ok && !failed;
      __atomic_store_n(&p->busy, false, __ATOMIC_SEQ_CST);
      if (__atomic_load_n(&p->waiters, __ATOMIC_SEQ_CST) > 0)
      {
        pthread_mutex_lock(&p->mu);
        pthread_cond_broadcast(&p->idle);
        pthread_mutex_unlock(&p->mu);
      }
    }
  }
}

static int default_threads(void)
{
  const char *env = getenv("OSMOS_HY4_CPU_THREADS");
  if (env && env[0])
  {
    const long v = strtol(env, NULL, 10);
    if (v >= 1 && v <= HY4_CPU_Q4_MAX_THREADS)
      return (int)v;
  }
  long n = sysconf(_SC_NPROCESSORS_ONLN);
  if (n < 1)
    return 1;
  /* Prefer physical core count on high-core SMT CPUs (e.g. 24 physical on 48-thread Threadripper) for lowest barrier overhead */
  if (n >= 32)
    n /= 2;
  if (n > HY4_CPU_Q4_MAX_THREADS)
    n = HY4_CPU_Q4_MAX_THREADS;
  return (int)n;
}

Hy4CpuQ4Pool *hy4_cpu_q4_create(int threads, uint32_t max_tok, uint32_t max_rows, uint32_t dim, uint32_t ff)
{
  if (!max_tok || !max_rows || !dim || !ff || (dim % Q4_128_VALS) || (ff % Q4_128_VALS) ||
      LANE_Q8_LANES(dim) != 16 || LANE_Q8_LANES(ff) != 16)
    return NULL;
  if (threads <= 0)
    threads = default_threads();
  if (threads > HY4_CPU_Q4_MAX_THREADS)
    threads = HY4_CPU_Q4_MAX_THREADS;

  Hy4CpuQ4Pool *p = calloc(1, sizeof *p);
  if (!p)
    return NULL;
  p->n_threads = threads;
  p->use_vnni = hy4_cpu_q4_has_vnni();
  p->use_cpu_q8_round = cpu_q8_ready();
  p->max_tok = max_tok, p->max_rows = max_rows, p->dim = dim, p->ff = ff;
  p->all_ok = true;

  const size_t x_b = (size_t)max_tok * (dim / Q4_128_VALS) * 64u;
  const size_t xs_b = (size_t)max_tok * (dim / 32u) * sizeof(int32_t);
  const size_t h_b = (size_t)max_rows * (ff / Q4_128_VALS) * 64u;
  const size_t hs_b = (size_t)max_rows * (ff / 32u) * sizeof(int32_t);
  const size_t hd_b = (size_t)max_rows * (ff / 32u) * sizeof(float);

  if (posix_memalign((void **)&p->x_lo, 64, x_b) != 0 || posix_memalign((void **)&p->x_hi, 64, x_b) != 0 ||
      posix_memalign((void **)&p->x_sum8, 64, xs_b) != 0 || posix_memalign((void **)&p->h_lo, 64, h_b) != 0 ||
      posix_memalign((void **)&p->h_hi, 64, h_b) != 0 || posix_memalign((void **)&p->h_sum8, 64, hs_b) != 0 ||
      posix_memalign((void **)&p->h_d, 64, hd_b) != 0)
  {
    free(p->x_lo), free(p->x_hi), free(p->x_sum8), free(p->h_lo), free(p->h_hi), free(p->h_sum8), free(p->h_d);
    free(p);
    return NULL;
  }

  bool mu_ok = pthread_mutex_init(&p->mu, NULL) == 0;
  bool wake_ok = mu_ok && pthread_cond_init(&p->wake, NULL) == 0;
  bool idle_ok = wake_ok && pthread_cond_init(&p->idle, NULL) == 0;
  if (!idle_ok)
  {
    if (wake_ok)
      pthread_cond_destroy(&p->wake);
    if (mu_ok)
      pthread_mutex_destroy(&p->mu);
    free(p->x_lo), free(p->x_hi), free(p->x_sum8), free(p->h_lo), free(p->h_hi), free(p->h_sum8), free(p->h_d);
    free(p);
    return NULL;
  }

  for (int i = 0; i < threads; i++)
  {
    WorkerArg *wa = malloc(sizeof *wa);
    if (!wa)
    {
      p->n_threads = i;
      hy4_cpu_q4_destroy(p);
      return NULL;
    }
    wa->p = p, wa->id = i;
    if (pthread_create(&p->th[i], NULL, worker_main, wa) != 0)
    {
      free(wa);
      p->n_threads = i;
      hy4_cpu_q4_destroy(p);
      return NULL;
    }
  }
  return p;
}

void hy4_cpu_q4_destroy(Hy4CpuQ4Pool *p)
{
  if (!p)
    return;
  (void)hy4_cpu_q4_wait(p);
  pthread_mutex_lock(&p->mu);
  __atomic_store_n(&p->quit, true, __ATOMIC_RELEASE);
  pthread_cond_broadcast(&p->wake);
  pthread_mutex_unlock(&p->mu);
  for (int i = 0; i < p->n_threads; i++)
    (void)pthread_join(p->th[i], NULL);
  pthread_cond_destroy(&p->idle);
  pthread_cond_destroy(&p->wake);
  pthread_mutex_destroy(&p->mu);
  free(p->x_lo), free(p->x_hi), free(p->x_sum8);
  free(p->h_lo), free(p->h_hi), free(p->h_sum8), free(p->h_d);
  free(p);
}

bool hy4_cpu_q4_wait(Hy4CpuQ4Pool *p)
{
  if (!p)
    return true;
  if (!__atomic_load_n(&p->busy, __ATOMIC_ACQUIRE))
    return p->all_ok;
  for (uint32_t spin = 0; spin < 4096u; spin++)
  {
    if (!__atomic_load_n(&p->busy, __ATOMIC_ACQUIRE))
      return p->all_ok;
    cpu_pause();
  }
  pthread_mutex_lock(&p->mu);
  __atomic_fetch_add(&p->waiters, 1, __ATOMIC_SEQ_CST);
  while (__atomic_load_n(&p->busy, __ATOMIC_SEQ_CST))
    pthread_cond_wait(&p->idle, &p->mu);
  __atomic_fetch_sub(&p->waiters, 1, __ATOMIC_RELAXED);
  const bool ok = p->all_ok;
  pthread_mutex_unlock(&p->mu);
  return ok;
}

bool hy4_cpu_q4_submit(Hy4CpuQ4Pool *p, const Hy4CpuQ4Job *job)
{
  if (!p || !job || !job->n_experts || !job->total_rows || job->dim != p->dim || job->ff != p->ff ||
      job->n_tok == 0u || job->n_tok > p->max_tok || job->total_rows > p->max_rows || !job->xq || !job->xqd ||
      !job->experts || !job->row_tok || !job->row_scale || !job->y_out)
    return false;
  if (!hy4_cpu_q4_wait(p))
    return false;

  /* Pre-pack input tokens once in L1 (< 2 us even for n_tok=64) so workers enter gate_up immediately with zero barrier */
  const uint32_t nblk_d = p->dim / 32u, n_q4_d = p->dim / Q4_128_VALS;
  for (uint32_t t = 0; t < job->n_tok; t++)
    pack_vec(job->xq + (size_t)t * p->dim, p->dim, p->x_lo + (size_t)t * n_q4_d * 64u,
             p->x_hi + (size_t)t * n_q4_d * 64u, p->x_sum8 + (size_t)t * nblk_d);

  p->job = *job;
  __atomic_store_n(&p->failed, false, __ATOMIC_RELAXED);
  __atomic_store_n(&p->left, p->n_threads, __ATOMIC_RELAXED);
  __atomic_store_n(&p->busy, true, __ATOMIC_RELEASE);
  __atomic_add_fetch(&p->gen, 1u, __ATOMIC_SEQ_CST);
  if (__atomic_load_n(&p->sleeping, __ATOMIC_SEQ_CST) > 0)
  {
    pthread_mutex_lock(&p->mu);
    pthread_cond_broadcast(&p->wake);
    pthread_mutex_unlock(&p->mu);
  }
  return true;
}
