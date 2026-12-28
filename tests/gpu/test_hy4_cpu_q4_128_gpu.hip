// CUDA-only 0-ULP parity test for Hy4.1 hybrid CPU Q4_128 AVX-512 VNNI expert pool vs GPU q8_experts.
#include <hip/hip_runtime.h>
#if !defined(__CUDACC__)
int main() { return 77; }
#else

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" {
#include "cuda_hy4_cpu_q4_128.h"
#include "osmos/gpu/q8.h"
#include "osmos/gpu/route.h"
#include "osmos/model/qtype.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

static void fill_q4_128(std::vector<uint8_t>& buf, uint32_t rows, uint32_t cols, std::mt19937& rng, float scale_mag) {
  const uint32_t nb = cols / 128u;
  buf.resize((size_t) rows * nb * 68u);
  std::uniform_real_distribution<float> dist_d(-scale_mag, scale_mag);
  std::uniform_int_distribution<int> dist_b(0, 255);
  for (uint32_t r = 0; r < rows; r++) {
    for (uint32_t b = 0; b < nb; b++) {
      uint8_t* p = buf.data() + ((size_t) r * nb + b) * 68u;
      float d = dist_d(rng);
      if ((r + b) % 37u == 0u) d = 0.0f;
      std::memcpy(p, &d, 4);
      for (int i = 0; i < 64; i++) p[4 + i] = (uint8_t) dist_b(rng);
    }
  }
}

static void check_case(const char* name, uint32_t dim, uint32_t ff, uint32_t n_tok,
                       const std::vector<std::vector<uint32_t>>& exp_toks, float lim, float scale_mag, uint32_t seed) {
  std::mt19937 rng(seed);
  const uint32_t n_exp = (uint32_t) exp_toks.size();
  uint32_t total_rows = 0;
  for (const auto& v : exp_toks) total_rows += (uint32_t) v.size();

  // Random input activations x [n_tok, dim]
  std::vector<float> h_x((size_t) n_tok * dim);
  std::uniform_real_distribution<float> dist_x(-2.5f, 2.5f);
  for (float& v : h_x) v = dist_x(rng);

  // Random Q4_128 weights for each expert (gate, up, down)
  std::vector<std::vector<uint8_t>> hg(n_exp), hu(n_exp), hd(n_exp);
  std::vector<void*> dg(n_exp), du(n_exp), dd(n_exp);
  for (uint32_t e = 0; e < n_exp; e++) {
    fill_q4_128(hg[e], ff, dim, rng, scale_mag);
    fill_q4_128(hu[e], ff, dim, rng, scale_mag);
    fill_q4_128(hd[e], dim, ff, rng, scale_mag);
    CHECK(hipMalloc(&dg[e], hg[e].size()) == hipSuccess);
    CHECK(hipMalloc(&du[e], hu[e].size()) == hipSuccess);
    CHECK(hipMalloc(&dd[e], hd[e].size()) == hipSuccess);
    CHECK(hipMemcpy(dg[e], hg[e].data(), hg[e].size(), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(du[e], hu[e].data(), hu[e].size(), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dd[e], hd[e].data(), hd[e].size(), hipMemcpyHostToDevice) == hipSuccess);
  }

  // Round inputs on GPU with q8_round so CPU and GPU receive identical int8 inputs
  float *d_x = nullptr, *d_xqd = nullptr, *d_hqd = nullptr, *d_y = nullptr, *d_sc = nullptr;
  int8_t *d_xq = nullptr, *d_hq = nullptr;
  int32_t *d_cnt = nullptr, *d_xrow = nullptr, *d_xin = nullptr;
  const void **d_wg = nullptr, **d_wu = nullptr, **d_wd = nullptr;
  CHECK(hipMalloc(&d_x, h_x.size() * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&d_xq, (size_t) n_tok * dim) == hipSuccess);
  CHECK(hipMalloc(&d_xqd, (size_t) n_tok * (dim / 32u) * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&d_hq, (size_t) total_rows * ff) == hipSuccess);
  CHECK(hipMalloc(&d_hqd, (size_t) total_rows * (ff / 32u) * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&d_y, (size_t) total_rows * dim * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&d_sc, (size_t) total_rows * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&d_cnt, (size_t) n_exp * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_xrow, (size_t) n_exp * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_xin, (size_t) total_rows * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_wg, (size_t) n_exp * sizeof(void*)) == hipSuccess);
  CHECK(hipMalloc(&d_wu, (size_t) n_exp * sizeof(void*)) == hipSuccess);
  CHECK(hipMalloc(&d_wd, (size_t) n_exp * sizeof(void*)) == hipSuccess);
  CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(q8_round(d_x, n_tok, dim, dim, d_xq, d_xqd, nullptr));

  // Build exact entry tables for both GPU q8_experts and CPU Hy4CpuQ4Job
  std::vector<int32_t> h_cnt(n_exp), h_xrow(n_exp), h_xin(total_rows);
  std::vector<uint32_t> h_row_tok(total_rows);
  std::vector<float> h_sc(total_rows);
  std::vector<Hy4CpuQ4Expert> cpu_ex(n_exp);
  std::uniform_real_distribution<float> dist_sc(0.05f, 1.5f);
  uint32_t row = 0, max_cnt = 0;
  for (uint32_t e = 0; e < n_exp; e++) {
    const uint32_t c = (uint32_t) exp_toks[e].size();
    h_cnt[e] = (int32_t) c;
    h_xrow[e] = (int32_t) row;
    if (c > max_cnt) max_cnt = c;
    cpu_ex[e] = {hg[e].data(), hu[e].data(), hd[e].data(), row, c};
    for (uint32_t i = 0; i < c; i++) {
      h_xin[row] = (int32_t) exp_toks[e][i];
      h_row_tok[row] = exp_toks[e][i];
      h_sc[row] = dist_sc(rng);
      row++;
    }
  }
  CHECK(hipMemcpy(d_cnt, h_cnt.data(), (size_t) n_exp * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(d_xrow, h_xrow.data(), (size_t) n_exp * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(d_xin, h_xin.data(), (size_t) total_rows * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(d_sc, h_sc.data(), (size_t) total_rows * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(d_wg, dg.data(), (size_t) n_exp * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(d_wu, du.data(), (size_t) n_exp * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(d_wd, dd.data(), (size_t) n_exp * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);

  Q8Experts qe = {};
  qe.act = Q8_ACT_LANE;
  qe.gate_type = QTYPE_Q4_128;
  qe.up_type = QTYPE_Q4_128;
  qe.down_type = QTYPE_Q4_128;
  qe.wg = d_wg;
  qe.wu = d_wu;
  qe.wd = d_wd;
  qe.cnt = d_cnt;
  qe.xrow = d_xrow;
  qe.xin = d_xin;
  qe.n = n_exp;
  qe.max_cnt = max_cnt;
  qe.d = dim;
  qe.ff = ff;
  qe.x = nullptr;
  qe.x_rows = n_tok;
  qe.xq = d_xq;
  qe.xqd = d_xqd;
  qe.scale = d_sc;
  qe.lim = lim;
  qe.h = nullptr;
  qe.h_rows = total_rows;
  qe.hq = d_hq;
  qe.hqd = d_hqd;
  qe.y = d_y;
  CHECK(q8_experts(&qe, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);

  std::vector<int8_t> h_xq((size_t) n_tok * dim);
  std::vector<float> h_xqd((size_t) n_tok * (dim / 32u));
  std::vector<float> gpu_y((size_t) total_rows * dim);
  CHECK(hipMemcpy(h_xq.data(), d_xq, h_xq.size(), hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemcpy(h_xqd.data(), d_xqd, h_xqd.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemcpy(gpu_y.data(), d_y, gpu_y.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);

  // Run CPU Q4_128 pool
  Hy4CpuQ4Pool* pool = hy4_cpu_q4_create(0, n_tok, total_rows, dim, ff);
  CHECK(pool != nullptr);
  std::vector<float> cpu_y((size_t) total_rows * dim, -123.0f);
  volatile uint32_t seq = 0;
  Hy4CpuQ4Job job = {};
  job.dim = dim;
  job.ff = ff;
  job.lim = lim;
  job.n_tok = n_tok;
  job.xq = h_xq.data();
  job.xqd = h_xqd.data();
  job.experts = cpu_ex.data();
  job.n_experts = n_exp;
  job.total_rows = total_rows;
  job.row_tok = h_row_tok.data();
  job.row_scale = h_sc.data();
  job.y_out = cpu_y.data();
  job.seq = &seq;
  job.seq_val = 42u;
  CHECK(hy4_cpu_q4_submit(pool, &job));
  CHECK(hy4_cpu_q4_wait(pool));
  CHECK(seq == 42u);
  hy4_cpu_q4_destroy(pool);

  if (std::memcmp(gpu_y.data(), cpu_y.data(), gpu_y.size() * sizeof(float)) != 0) {
    size_t diffs = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < gpu_y.size(); i++) {
      uint32_t a, b;
      std::memcpy(&a, &gpu_y[i], 4);
      std::memcpy(&b, &cpu_y[i], 4);
      if (a != b) {
        if (diffs < 8)
          std::fprintf(stderr, "  [%s] idx=%zu (row=%zu col=%zu): gpu=%.9g (0x%08x) cpu=%.9g (0x%08x)\n", name, i,
                       i / dim, i % dim, gpu_y[i], a, cpu_y[i], b);
        float d = std::fabs(gpu_y[i] - cpu_y[i]);
        if (d > max_abs) max_abs = d;
        diffs++;
      }
    }
    std::fprintf(stderr, "FAIL %s: %zu diffs (max_abs=%.9g)\n", name, diffs, max_abs);
    std::exit(1);
  }
  std::printf("  %s: 0-ULP BIT-EXACT (%u rows x %u, vnni=%d)\n", name, total_rows, dim, (int) hy4_cpu_q4_has_vnni());

  for (uint32_t e = 0; e < n_exp; e++) {
    CHECK(hipFree(dg[e]) == hipSuccess);
    CHECK(hipFree(du[e]) == hipSuccess);
    CHECK(hipFree(dd[e]) == hipSuccess);
  }
  for (void* p : {(void*) d_x, (void*) d_xq, (void*) d_xqd, (void*) d_hq, (void*) d_hqd, (void*) d_y, (void*) d_sc,
                  (void*) d_cnt, (void*) d_xrow, (void*) d_xin, (void*) d_wg, (void*) d_wu, (void*) d_wd})
    CHECK(hipFree(p) == hipSuccess);
}

int main() {
  check_case("hy4_1536_s1", 1536u, 1536u, 1u, {{0}}, 7.0f, 0.08f, 101u);
  check_case("hy4_1536_multi_cnt", 1536u, 1536u, 12u,
             {{0}, {1, 2}, {0, 3, 4}, {2, 5, 6, 7}, {0, 1, 2, 3, 4}, {5, 6, 7, 8, 9, 10, 11},
              {0, 2, 4, 6, 8, 10, 1, 3}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}},
             7.0f, 0.08f, 202u);
  check_case("hy4_1536_clamp_inf", 1536u, 1536u, 5u, {{0, 1, 2, 3, 4}, {4, 2, 0}}, INFINITY, 0.15f, 303u);
  check_case("hy4_1536_clamp_tight", 1536u, 1536u, 4u, {{0, 1, 2, 3}}, 1.5f, 0.5f, 404u);
  check_case("tail_256_n2", 256u, 256u, 4u, {{0}, {1, 2, 3}}, 7.0f, 0.1f, 505u);
  check_case("tail_640_n5", 640u, 640u, 6u, {{0, 1, 2, 3, 4, 5}, {3, 1}}, 7.0f, 0.1f, 606u);
  std::printf("test_hy4_cpu_q4_128_gpu: OK\n");
  return 0;
}
#endif
