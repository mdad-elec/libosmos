// GPU unit test for ops_argmax_masked and ops_sample_masked_batch:
// verifies 0-ULP bit-for-bit equivalence against unmasked ops_argmax / ops_sample_batch with explicit -INFINITY
// on masked tokens across small (<=4096) and large (151936) vocabularies, batch 1..16, top_k/top_p/min_p,
// sparse masks (top_k > n_allowed), all-zeros fail-closed (-1), and NaN/+inf handling.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" {
#include "osmos/gpu/ops.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::_Exit(1);                                                             \
    }                                                                            \
  } while (0)

static uint32_t rng = 39001;
static float uniform_f() {
  rng = rng * 1664525u + 1013904223u;
  return (float) (rng >> 8) / (float) (1u << 23) - 1.0f;
}

static void set_bit(std::vector<uint32_t>& m, uint32_t r, uint32_t mstride, uint32_t id) {
  m[(size_t) r * mstride + (id >> 5)] |= 1u << (id & 31u);
}

static bool has_bit(const std::vector<uint32_t>& m, uint32_t r, uint32_t mstride, uint32_t id) {
  return ((m[(size_t) r * mstride + (id >> 5)] >> (id & 31u)) & 1u) != 0u;
}

static void run_vocab(uint32_t n) {
  const uint32_t rows = 10;
  const uint32_t stride = n + 32u;
  const uint32_t mwords = (n + 31u) / 32u;
  const uint32_t mstride = mwords + 4u;

  std::vector<float> x((size_t) rows * stride, 0.0f);
  std::vector<uint32_t> mask((size_t) rows * mstride, 0u);
  for (uint32_t r = 0; r < rows; r++)
    for (uint32_t i = 0; i < n; i++) x[(size_t) r * stride + i] = uniform_f() * 12.0f;

  // Row 0: all-ones mask (must match unmasked bit-for-bit)
  for (uint32_t i = 0; i < n; i++) set_bit(mask, 0, mstride, i);
  // Row 1: exact 1 allowed token (not the unmasked argmax)
  set_bit(mask, 1, mstride, n / 3u);
  // Row 2: 5 allowed tokens (tests top_k=50 > n_allowed!)
  for (uint32_t k = 0; k < 5; k++) set_bit(mask, 2, mstride, (k * 97u + 13u) % n);
  // Row 3: even indices allowed, with a tie across slices
  for (uint32_t i = 0; i < n; i += 2) set_bit(mask, 3, mstride, i);
  x[(size_t) 3 * stride + 4] = 40.0f;
  x[(size_t) 3 * stride + ((n / 2u) & ~1u)] = 40.0f;
  // Row 4: random ~25% mask
  for (uint32_t i = 0; i < n; i++)
    if (uniform_f() > 0.5f) set_bit(mask, 4, mstride, i);
  set_bit(mask, 4, mstride, n - 1u);
  // Row 5: all-zeros mask -> must fail closed (-1)
  // Row 6: NaN on an ALLOWED token -> must fail closed (-1)
  for (uint32_t i = 0; i < n; i++) set_bit(mask, 6, mstride, i);
  x[(size_t) 6 * stride + n / 5u] = NAN;
  // Row 7: +inf on an ALLOWED token -> sample must return -1
  for (uint32_t i = 0; i < n; i++) set_bit(mask, 7, mstride, i);
  x[(size_t) 7 * stride + n / 7u] = INFINITY;
  // Row 8: NaN on a MASKED-OUT token -> ignored cleanly (matches explicit -inf overwrite)
  for (uint32_t i = 0; i < n; i++)
    if (i != 17u) set_bit(mask, 8, mstride, i);
  x[(size_t) 8 * stride + 17u] = NAN;
  // Row 9: only last token allowed
  set_bit(mask, 9, mstride, n - 1u);

  // Reference logits with masked-out entries explicitly overwritten to -INFINITY
  std::vector<float> xref = x;
  for (uint32_t r = 0; r < rows; r++)
    for (uint32_t i = 0; i < n; i++)
      if (!has_bit(mask, r, mstride, i)) xref[(size_t) r * stride + i] = -INFINITY;

  float *dx = nullptr, *dref = nullptr;
  uint32_t* dmask = nullptr;
  int32_t *dout = nullptr, *dout_ref = nullptr;
  void *arg_scr = nullptr, *samp_scr = nullptr;
  CHECK(hipMalloc(&dx, x.size() * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&dref, xref.size() * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&dmask, mask.size() * sizeof(uint32_t)) == hipSuccess);
  CHECK(hipMalloc(&dout, rows * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&dout_ref, rows * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&arg_scr, ops_argmax_scratch(rows)) == hipSuccess);
  CHECK(hipMalloc(&samp_scr, ops_sample_scratch(rows)) == hipSuccess);

  CHECK(hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(dref, xref.data(), xref.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(dmask, mask.data(), mask.size() * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess);

  // 1. ops_argmax_masked vs unmasked ops_argmax on explicit -inf reference
  CHECK(ops_argmax_masked(dx, n, rows, stride, dmask, mstride, dout, arg_scr, nullptr));
  CHECK(ops_argmax(dref, n, rows, stride, dout_ref, arg_scr, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<int32_t> got(rows), ref(rows);
  CHECK(hipMemcpy(got.data(), dout, rows * sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemcpy(ref.data(), dout_ref, rows * sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess);

  for (uint32_t r = 0; r < rows; r++) {
    if (r == 5) {
      CHECK(got[r] == -1);  // all-zeros mask fails closed
    } else if (r == 6) {
      CHECK(got[r] == -1);  // allowed NaN fails closed
    } else {
      if (got[r] != ref[r])
        std::fprintf(stderr, "argmax mismatch n=%u row=%u got=%d ref=%d\n", n, r, got[r], ref[r]);
      CHECK(got[r] == ref[r]);
      CHECK(got[r] >= 0 && has_bit(mask, r, mstride, (uint32_t) got[r]));
    }
  }
  CHECK(got[1] == (int32_t) (n / 3u));
  CHECK(got[3] == 4);
  CHECK(got[9] == (int32_t) (n - 1u));

  // Verify row 0 (all-ones mask) matches unmasked ops_argmax on raw dx
  int32_t unmasked0 = -2;
  CHECK(ops_argmax(dx, n, 1, stride, dout_ref, arg_scr, nullptr) && hipDeviceSynchronize() == hipSuccess);
  CHECK(hipMemcpy(&unmasked0, dout_ref, sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(got[0] == unmasked0);

  // 2. ops_sample_masked_batch across multiple (temp, top_p, top_k, min_p) configs
  struct Cfg {
    float temp, top_p, min_p;
    uint32_t top_k;
  };
  const Cfg cfgs[] = {
      {1.0f, 1.0f, 0.0f, 0u},
      {0.7f, 0.9f, 0.0f, 0u},
      {0.8f, 0.95f, 0.05f, 50u},
      {1.2f, 0.8f, 0.01f, 3u},
  };
  std::vector<float> u(rows);
  for (uint32_t r = 0; r < rows; r++) u[r] = ops_draw_uniform(0x123456789ABCDEF0ull, (uint64_t) r + 7u);

  for (const Cfg& c : cfgs) {
    CHECK(ops_sample_masked_batch(dx, n, rows, stride, c.temp, c.top_p, c.top_k, c.min_p, u.data(), dmask, mstride,
                                  dout, samp_scr, nullptr));
    CHECK(ops_sample_batch(dref, n, rows, stride, c.temp, c.top_p, c.top_k, c.min_p, u.data(), dout_ref, samp_scr,
                           nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(got.data(), dout, rows * sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(ref.data(), dout_ref, rows * sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess);

    for (uint32_t r = 0; r < rows; r++) {
      if (got[r] != ref[r]) {
        std::fprintf(stderr, "sample mismatch n=%u row=%u temp=%g top_p=%g top_k=%u min_p=%g got=%d ref=%d\n", n, r,
                     c.temp, c.top_p, c.top_k, c.min_p, got[r], ref[r]);
      }
      CHECK(got[r] == ref[r]);
      if (r == 5 || r == 6 || r == 7) {
        CHECK(got[r] == -1);
      } else {
        CHECK(got[r] >= 0 && has_bit(mask, r, mstride, (uint32_t) got[r]));
      }
    }

    // Verify single-row call == batched call 0-ULP bit-for-bit (S=1 == S=10)
    for (uint32_t r = 0; r < rows; r++) {
      int32_t one = -2;
      CHECK(ops_sample_masked_batch(dx + (size_t) r * stride, n, 1, stride, c.temp, c.top_p, c.top_k, c.min_p, &u[r],
                                    dmask + (size_t) r * mstride, mstride, dout, samp_scr, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      CHECK(hipMemcpy(&one, dout, sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(one == got[r]);
    }
  }

  // Verify invalid mask_stride fails cleanly
  CHECK(!ops_argmax_masked(dx, n, 1, stride, dmask, mwords - 1u, dout, arg_scr, nullptr));
  CHECK(!ops_sample_masked_batch(dx, n, 1, stride, 1.0f, 1.0f, 0u, 0.0f, u.data(), dmask, mwords - 1u, dout, samp_scr,
                                 nullptr));

  CHECK(hipFree(dx) == hipSuccess);
  CHECK(hipFree(dref) == hipSuccess);
  CHECK(hipFree(dmask) == hipSuccess);
  CHECK(hipFree(dout) == hipSuccess);
  CHECK(hipFree(dout_ref) == hipSuccess);
  CHECK(hipFree(arg_scr) == hipSuccess);
  CHECK(hipFree(samp_scr) == hipSuccess);
}

int main() {
  int dev_cnt = 0;
  if (hipGetDeviceCount(&dev_cnt) != hipSuccess || dev_cnt <= 0) return 77;
  run_vocab(513u);
  run_vocab(151936u);
  std::printf("test_sample_mask_gpu: OK\n");
  return 0;
}
