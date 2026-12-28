// m5_head_mm_screen (include/osmos/gpu/m5_head.h) against mm_tokens' full head: every score kept its bits, every score
// dropped under the greatest less the margin, for 1 .. 24 rows of Q8_0 and QUANT_BF16R. The inputs are built against
// the bounds: winners at their bound's edge (x along the copy's error), ties, values f16 rounds or loses
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/gpu/m5_head.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/quant.h"
#include "osmos/model/qtype.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::_Exit(1);                                                             \
    }                                                                            \
  } while (0)

constexpr uint32_t V = 16384, D = 2048, kRows = M5_HEAD_MAX_ROWS;
static uint32_t rng = 1225;
static float uniform() { return rng = rng * 1664525u + 1013904223u, (float) (rng >> 8) / (float) (1u << 23) - 1.0f; }

template <typename T> static T* gpu(size_t n) {
  T* p = nullptr;
  CHECK(hipMalloc(&p, n * sizeof(T)) == hipSuccess);
  return p;
}
template <typename T> static void up(void* d, const std::vector<T>& h) {
  CHECK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
}
template <typename T> static std::vector<T> down(const T* d, size_t n) {
  std::vector<T> h(n);
  CHECK(hipDeviceSynchronize() == hipSuccess && hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
  return h;
}

struct Head {
  uint32_t type;
  void *w, *q4, *bounds;
  std::vector<float> f, q;  // the head's values and its copy's
};

// its values codes of 2^-10, or random
static Head make(uint32_t type, const std::vector<int8_t>* codes = nullptr) {
  const bool bf = type == QUANT_BF16R;
  Head h = {type, gpu<uint8_t>((size_t) V * D * 2), gpu<uint8_t>((size_t) V * D / 32 * 18),
            gpu<uint8_t>(m5_head_bound_bytes(V, D)), {}, {}};
  std::vector<uint8_t> b(bf ? (size_t) V * D * 2 : (size_t) V * D / 32 * 34);
  if (bf)
    for (size_t i = 0; i < (size_t) V * D; i++) {
      const float v = codes ? 0x1p-10f * (*codes)[i] : 0.02f * uniform();
      std::memcpy(&b[i * 2], (const char*) &v + 2, 2);
    }
  else
    for (size_t i = 0; i < (size_t) V * D / 32; i++) {
      const _Float16 d = (_Float16) (codes ? 0x1p-10f : 0.02f / 127.0f * (1.0f + 0.5f * uniform()));
      std::memcpy(&b[i * 34], &d, 2);
      for (int j = 0; j < 32; j++) b[i * 34 + 2 + j] = (uint8_t) (codes ? (*codes)[i * 32 + j] : (int8_t) (127.0f * uniform()));
    }
  const size_t row = b.size() / V;
  if (!codes)
    for (uint32_t r : {V / 2, V - 1}) std::memcpy(&b[r * row], &b[17 * row], row);  // equals, slices apart
  up(h.w, b);
  float* t = gpu<float>((size_t) V * D);
  CHECK(quant_dequant(bf ? QTYPE_BF16 : type, h.w, (uint64_t) V * D, t, nullptr));
  h.f = down(t, (size_t) V * D);
  if (bf) {
    CHECK(quant_repack_bf16r(h.w, V, D, h.w, nullptr) && quant_dequant_bf16r(h.w, V, D, t, nullptr));
    CHECK(down(t, (size_t) V * D) == h.f);
  }
  CHECK(quant_pack_q4_0(t, (uint64_t) V * D, h.q4, nullptr) && quant_dequant(QTYPE_Q4_0, h.q4, (uint64_t) V * D, t, nullptr));
  h.q = down(t, (size_t) V * D);
  CHECK(m5_head_mm_shape(type, V, D) && m5_head_mm_bounds(type, h.w, h.q4, V, D, h.bounds, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess && hipFree(t) == hipSuccess);
  return h;
}

// x [kRows][D], n rows at once; the most ids a row kept at margin 0
static uint32_t check(const Head& h, const char* what, const std::vector<float>& x) {
  float *dx = gpu<float>(x.size()), *full = gpu<float>((size_t) kRows * V), *y = gpu<float>((size_t) kRows * V);
  void *x16 = gpu<uint8_t>(2 * MM_TILE * D * 2), *scr = gpu<uint8_t>(m5_head_scratch(kRows));
  int32_t* over = gpu<int32_t>(1);
  up(dx, x);
  CHECK(hipMemset(over, 0, 4) == hipSuccess);
  uint32_t most = 0;
  for (uint32_t n : {1u, 2u, 7u, 8u, 9u, 16u, 17u, 24u})
    for (float margin : {0.0f, 0.5f, M5_HEAD_MARGIN_MAX}) {
      CHECK(mm_tokens(h.type, h.w, V, full, V, nullptr, 0, nullptr, 0, D, dx, D, n, x16, over, false, nullptr));
      CHECK(mv_strided(QTYPE_Q4_0, h.q4, V, D, dx, D, n, y, V, nullptr));
      CHECK(m5_head_mm_screen(h.type, h.w, h.bounds, V, D, dx, x16, n, margin, y, scr, nullptr));
      const std::vector<float> f = down(full, (size_t) n * V), g = down(y, (size_t) n * V);
      for (uint32_t r = 0; r < n; r++) {
        const float *a = &f[(size_t) r * V], *b = &g[(size_t) r * V];
        float top = -INFINITY;
        uint32_t kept = 0;
        for (uint32_t i = 0; i < V; i++) top = fmaxf(top, a[i]);
        for (uint32_t i = 0; i < V; i++) {
          const bool same = !std::memcmp(a + i, b + i, 4) || (a[i] != a[i] && b[i] != b[i]);
          kept += b[i] != -INFINITY;
          if (same || (b[i] == -INFINITY && (double) a[i] < (double) top - margin)) continue;
          std::fprintf(stderr, "%s, %u at once, row %u, margin %g: id %u is %.9g, mm's %.9g, the top %.9g\n", what, n, r,
                       margin, i, b[i], a[i], top);
          std::_Exit(1);
        }
        if (margin == 0.0f && kept > most) most = kept;
      }
    }
  CHECK(down(over, 1)[0] == 0);
  for (void* p : {(void*) dx, (void*) full, (void*) y, x16, scr, (void*) over}) CHECK(hipFree(p) == hipSuccess);
  std::printf("  type %#x, %s: 1 .. %u rows, mm's bits; most ids kept %u of %u\n", h.type, what, kRows, most, V);
  return most;
}

static void run(uint32_t type) {
  const Head h = make(type);
  std::vector<float> x((size_t) kRows * D), z(x.size());
  const uint32_t like[] = {17, 1, V - 2, V / 4, 4097};
  for (size_t i = 0; i < x.size(); i++) x[i] = 60.0f * h.f[(size_t) like[i / D % 5] * D + i % D] + 0.02f * uniform();
  CHECK(check(h, "a winner and its ties", x) < V / 8);  // (a screen that keeps all would pass the rest)
  for (size_t i = 0; i < z.size(); i++) z[i] = x[i] * 0x1p-14f;
  check(h, "under f16's normal range", z);
  for (float& v : z) v = 3.0f * uniform();
  check(h, "no id ahead", z);
  // x along a row's error through the copy: its score is its rough score and the whole radius
  for (size_t i = 0; i < z.size(); i++) {
    const size_t at = (size_t) (5 + 683 * (i / D)) * D + i % D;
    z[i] = 4000.0f * (h.f[at] - h.q[at]);
  }
  check(h, "winners at the bound's edge", z);
  // x half an f16 step off along a row's signs: all of x's rounding on that row's side
  for (size_t i = 0; i < z.size(); i++) {
    const float w = h.f[(size_t) (9 + 683 * (i / D)) * D + i % D];
    z[i] = copysignf(1.0f + 0x1p-11f - (w > 0.0f ? 0x1p-23f : -0x1p-23f), w);
  }
  check(h, "x's own rounding", z);
  for (void* p : {h.w, h.q4, h.bounds}) CHECK(hipFree(p) == hipSuccess);
}

// a head its copy holds exactly, so x's rounding to f16 alone parts a rough score from mm's. two ids of one slice: mm's
// winner a, on the values that round up, and b, on those that round down - ahead of a by the rough score, so the
// slice's seed, its own score over a's rough one. only the bounds' allowance for the rounding keeps a
static void rounding(uint32_t type, bool tiny) {
  const uint32_t a = V / 3, b = a + 1;
  CHECK(a / (V / M5_HEAD_SEEDS) == b / (V / M5_HEAD_SEEDS));
  std::vector<int8_t> c((size_t) V * D);
  std::vector<float> x((size_t) kRows * D);
  const float up = tiny ? 1.51f * 0x1p-24f : 1.0f + 0x1p-11f + 0x1p-20f, dn = tiny ? 1.49f * 0x1p-24f : 1.0f + 0x1p-11f - 0x1p-20f;
  for (uint32_t j = 0; j < D; j++) {
    const uint32_t k = j % 32;  // a block: its -8 (the copy's scale) on x 0, one x of 1, 15 up and 15 down
    c[(size_t) a * D + j] = k == 0 ? -8 : k == 1 ? 0 : k % 2 ? 6 : 3;
    c[(size_t) b * D + j] = k == 0 ? -8 : k == 1 ? (!tiny && j == 1 ? 2 : 0) : tiny ? (k % 2 ? 4 : 6) : (k % 2 ? 3 : 6);
    for (uint32_t r = 0; r < kRows; r++) x[(size_t) r * D + j] = k == 0 ? 0.0f : k == 1 ? (tiny ? 0.0f : 1.0f) : k % 2 ? up : dn;
  }
  const Head h = make(type, &c);
  CHECK(h.f == h.q);
  check(h, tiny ? "a winner by x's rounding, under f16's normal range" : "a winner by x's rounding", x);
  for (void* p : {h.w, h.q4, h.bounds}) CHECK(hipFree(p) == hipSuccess);
}

int main() {
  std::printf("[test_m5_head_mm_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev || !m5_head_mm_shape(QTYPE_Q8_0, V, D)) {
    std::printf("[test_m5_head_mm_gpu] skipped: no GPU, or none with this screen\n");
    return 77;
  }
  uint32_t slab = 0, waves = 0;
  CHECK(mm_split(QTYPE_Q8_0, D, &slab, &waves) && slab * waves <= D && !mm_split(QUANT_BF16R, D + 16, &slab, &waves));
  CHECK(!m5_head_mm_shape(QTYPE_BF16, V, D) && !m5_head_mm_shape(QUANT_BF16R, V, D + 256));
  run(QTYPE_Q8_0);
  run(QUANT_BF16R);
  for (uint32_t type : {(uint32_t) QTYPE_Q8_0, (uint32_t) QUANT_BF16R})
    for (bool tiny : {false, true}) rounding(type, tiny);
  std::printf("[test_m5_head_mm_gpu] ok\n");
  return 0;
}
