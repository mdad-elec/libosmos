// FQ4's packed layout against the wide one (which test_fq4_gpu holds to exact CPU maths): the same bits from every
// kernel over blocks at the edges of what a packed scale word holds, and the wide layout for any matrix it cannot hold.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" {
#include "osmos/gpu/fq4.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

namespace {

constexpr uint32_t kBlk = 144;
constexpr int kExpLo = -14, kExpSpan = 8;     // d's binades, from f16's smallest
constexpr int kRatioLo = -2, kRatioHi = 5;     // dm's over d's
std::mt19937 rng(20261227);

int uni(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); }
int expo(float v) { return std::ilogb(v); }

struct Scale {
  _Float16 d, dmin;
  int sc, m;
};

Scale scale_at(int e, int ratio) {
  for (;;) {
    Scale s = {(_Float16) std::ldexp(1.0f + (float) uni(0, 1023) / 1024.0f, e), 0, 1, uni(1, 63)};
    const int em = e + ratio - expo((float) s.m) - uni(0, 1);
    if (em < -24 || em > 15) continue;  // f16, its subnormals too
    s.dmin = (_Float16) std::ldexp(1.0f + (float) uni(0, 1023) / 1024.0f, em);
    if (expo((float) s.dmin * (float) s.m) == e + ratio) return s;
  }
}

void put_block(uint8_t* p, const Scale& s) {
  std::memcpy(p, &s.d, 2), std::memcpy(p + 2, &s.dmin, 2);
  for (int g = 0; g < 4; g++) {
    p[4 + g] = (uint8_t) (s.sc | (s.sc & 0x30) << 2), p[8 + g] = (uint8_t) (s.m | (s.m & 0x30) << 2);
    p[12 + g] = (uint8_t) ((s.sc & 15) | (s.m & 15) << 4);
  }
  for (uint32_t i = 16; i < kBlk; i++) p[i] = (uint8_t) uni(0, 255);
}

std::vector<uint8_t> random_q4k(uint32_t rows, uint32_t cols) {
  const uint32_t n = rows * (cols / FQ4_GROUP);
  std::vector<uint8_t> h((size_t) n * kBlk);
  for (uint32_t i = 0; i < n; i++)
    put_block(&h[(size_t) i * kBlk], scale_at(kExpLo + (int) (i % kExpSpan), uni(kRatioLo, kRatioHi)));
  put_block(&h[0], scale_at(kExpLo, kRatioHi));
  put_block(&h[(size_t) (n - 1) * kBlk], scale_at(kExpLo + kExpSpan - 1, kRatioLo));
  return h;
}

template <class T>
struct Dev {
  T* p = nullptr;
  size_t n;
  explicit Dev(size_t count) : n(count) { CHECK(hipMalloc(&p, n * sizeof(T)) == hipSuccess); }
  explicit Dev(const std::vector<T>& h) : Dev(h.size()) { put(h); }
  Dev(const Dev&) = delete;
  ~Dev() { (void) hipFree(p); }
  void put(const std::vector<T>& h) {
    CHECK(hipMemcpy(p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
  }
  std::vector<T> get() const {
    std::vector<T> h(n);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(h.data(), p, n * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
    return h;
  }
};

uint32_t base_of(const std::vector<uint8_t>& q4k, uint32_t rows, uint32_t cols) {
  Dev<uint8_t> src(q4k);
  Dev<Fq4Scan> scan(std::vector<Fq4Scan>{FQ4_SCAN_INIT});
  CHECK(fq4_scan_q4k(src.p, rows, cols, scan.p, nullptr));
  const Fq4Scan got = scan.get()[0];
  CHECK(got.uniform == 1);
  return fq4_pack_base(&got, cols);
}

#if !defined(__CUDACC__)
constexpr uint32_t kCanary = 0x5AA53CC3u;

template <class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

// a matrix in one layout, its bytes followed by a line the repack must leave alone
struct Mat {
  Dev<uint32_t> buf;
  Fq4Mat m;
  Mat(const std::vector<uint8_t>& q4k, uint32_t rows, uint32_t cols, uint32_t base)
      : buf(std::vector<uint32_t>(fq4_mat_bytes(base, rows, cols) / 4u + 32u, kCanary)), m{buf.p, base} {
    Dev<uint8_t> src(q4k);
    CHECK(fq4_repack_q4k(src.p, rows, cols, &m, nullptr));
    const std::vector<uint32_t> h = buf.get();
    CHECK(std::all_of(h.end() - 32, h.end(), [](uint32_t v) { return v == kCanary; }));
  }
};

struct Act {
  Dev<int8_t> q;
  Dev<float> sx, xsum, part;
  Fq4Act a;
  Act(uint32_t rows, uint32_t cols)
      : q((size_t) rows * cols), sx((size_t) rows * cols / 32u), xsum((size_t) rows * cols / 256u),
        part((size_t) rows * cols / 32u), a{q.p, sx.p, xsum.p, cols, rows, part.p} {}
  void fill(float canary) {
    q.put(std::vector<int8_t>(q.n, (int8_t) 0x5A));
    sx.put(std::vector<float>(sx.n, canary)), xsum.put(std::vector<float>(xsum.n, canary));
  }
};

// rows [n, cap) of the input hold what would show in any output they reached
void load_input(Act& in, const Dev<float>& dx, uint32_t n) {
  CHECK(fq4_quant_x(dx.p, in.a.cols, in.a.cap_rows, in.a.cols, &in.a, nullptr));
  std::vector<float> sx = in.sx.get(), xs = in.xsum.get();
  std::fill(sx.begin() + (size_t) n * (in.a.cols / 32u), sx.end(), NAN);
  std::fill(xs.begin() + (size_t) n * (in.a.cols / 256u), xs.end(), NAN);
  in.sx.put(sx), in.xsum.put(xs);
}

std::vector<float> normals(size_t n) {
  std::vector<float> x(n);
  std::normal_distribution<float> d;
  for (float& v : x) v = d(rng);
  return x;
}

const std::vector<uint32_t> kRows = {1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 512, 513, 641};

void test_mat_same_bits(uint32_t cols) {
  constexpr uint32_t R = 384, CAP = 656;
  std::printf("  mat and joint mat, %u columns\n", cols);
  const std::vector<uint8_t> h = random_q4k(R, cols);
  const uint32_t base = base_of(h, R, cols);
  CHECK(base == 127u + (uint32_t) kExpLo);
  CHECK(fq4_mat_bytes(base, R, cols) < fq4_mat_bytes(0u, R, cols));
  const Mat w(h, R, cols, 0u), p(h, R, cols, base);
  // three slices of 48, 208 and 128 rows, the middle one in the other layout than its neighbours
  const uint32_t at[] = {0, 48, 256}, len[] = {48, 208, 128};
  const auto slice = [&](const Mat& m, uint32_t row) {
    return Fq4Mat{(uint8_t*) m.m.w + fq4_mat_bytes(m.m.base, row, cols), m.m.base};
  };
  const Dev<float> x(normals((size_t) CAP * cols));
  for (uint32_t n : kRows) {
    Act in(CAP, cols);
    load_input(in, x, n);
    float canary;
    std::memcpy(&canary, &kCanary, 4);
    const std::vector<float> blank((size_t) CAP * R, canary);
    Dev<float> yw(blank), yp(blank), yj(blank), yk(blank);
    CHECK(fq4_mat(&w.m, R, cols, &in.a, n, yw.p, R, nullptr));
    CHECK(fq4_mat(&p.m, R, cols, &in.a, n, yp.p, R, nullptr));
    for (int odd = 0; odd < 2; odd++) {
      Fq4Mat s[3];
      Fq4Out o[3];
      Dev<float>& y = odd ? yk : yj;
      for (uint32_t i = 0; i < 3u; i++) {
        s[i] = slice((int) (i & 1u) == odd ? p : w, at[i]);
        o[i] = {&s[i], len[i], y.p + at[i], R};
      }
      CHECK(fq4_mat_multi(o, 3, cols, &in.a, n, nullptr));
    }
    const std::vector<float> ref = yw.get();
    for (size_t i = 0; i < (size_t) n * R; i++) CHECK(std::isfinite(ref[i]));
    CHECK(same(ref, yp.get()) && same(ref, yj.get()) && same(ref, yk.get()));
  }
}

void test_gate_up_same_bits(uint32_t cols) {
  constexpr uint32_t R = 768, CAP = 656;
  std::printf("  gate + up + SwiGLU, %u columns\n", cols);
  const std::vector<uint8_t> hg = random_q4k(R, cols);
  std::vector<uint8_t> hu(hg.size());
  for (size_t i = 0; i < hu.size() / kBlk; i++) put_block(&hu[i * kBlk], scale_at(-9 + (int) (i % 3), uni(-1, 4)));
  const uint32_t bg = base_of(hg, R, cols), bu = base_of(hu, R, cols);
  CHECK(bg && bu && bg != bu);
  const Mat gw(hg, R, cols, 0u), gp(hg, R, cols, bg), uw(hu, R, cols, 0u), up(hu, R, cols, bu);
  float canary;
  std::memcpy(&canary, &kCanary, 4);
  const Dev<float> x(normals((size_t) CAP * cols));
  for (uint32_t n : kRows) {
    Act in(CAP, cols), ow(CAP, R), op(CAP, R);
    load_input(in, x, n);
    ow.fill(canary);
    CHECK(fq4_gate_up_swiglu(&gw.m, &uw.m, R, cols, &in.a, n, &ow.a, nullptr));
    const auto q = ow.q.get();
    const auto sx = ow.sx.get(), xs = ow.xsum.get();
    for (float* part : {op.part.p, (float*) nullptr}) {
      op.fill(canary);
      op.a.part = part;
      CHECK(fq4_gate_up_swiglu(&gp.m, &up.m, R, cols, &in.a, n, &op.a, nullptr));
      CHECK(same(q, op.q.get()) && same(sx, op.sx.get()) && same(xs, op.xsum.get()));
    }
    CHECK(!fq4_gate_up_swiglu(&gp.m, &uw.m, R, cols, &in.a, n, &op.a, nullptr));
    CHECK(!fq4_gate_up_swiglu(&gw.m, &up.m, R, cols, &in.a, n, &op.a, nullptr));
    const Fq4Mat bad_up = {up.m.w, 255u};
    CHECK(!fq4_gate_up_swiglu(&gp.m, &bad_up, R, cols, &in.a, n, &op.a, nullptr));
  }
}

void test_what_does_not_fit_stays_wide() {
  std::printf("  matrices a scale word cannot hold\n");
  constexpr uint32_t R = 32, C = 512, AT = 37;
  std::vector<uint8_t> h((size_t) R * (C / 256u) * kBlk);
  for (size_t i = 0; i < h.size() / kBlk; i++) put_block(&h[i * kBlk], scale_at(-8, 1));
  CHECK(base_of(h, R, C) == 127u - 8u);
  const auto with = [&](Scale s) {
    std::vector<uint8_t> b = h;
    put_block(&b[(size_t) AT * kBlk], s);
    return base_of(b, R, C);
  };
  const Scale ok = scale_at(-8, 1);
  CHECK(with(scale_at(-1, 1)) == 127u - 8u);
  CHECK(with(scale_at(0, 1)) == 0u);    // a ninth binade
  CHECK(with(scale_at(-8, kRatioHi)) && with(scale_at(-8, kRatioLo)));
  CHECK(with(scale_at(-8, kRatioHi + 1)) == 0u && with(scale_at(-8, kRatioLo - 1)) == 0u);
  CHECK(with({(_Float16) 0x1.004p-8f, ok.dmin, 3, ok.m}) == 0u);  // d past f16's mantissa
  CHECK(with({(_Float16) 0.0f, ok.dmin, 1, ok.m}) == 0u && with({ok.d, (_Float16) 0.0f, 1, ok.m}) == 0u);
  CHECK(with({ok.d, ok.dmin, 1, 0}) == 0u);
  CHECK(with({-ok.d, ok.dmin, 1, ok.m}) == 0u && with({ok.d, -ok.dmin, 1, ok.m}) == 0u);
  CHECK(with({(_Float16) INFINITY, ok.dmin, 1, ok.m}) == 0u && with({ok.d, (_Float16) NAN, 1, ok.m}) == 0u);
  CHECK(base_of(h, R * 2, C / 2) == 0u);  // no second block to pair with
  Dev<uint8_t> src(h), dst(h.size());
  const Fq4Mat odd = {dst.p, 127u - 8u};
  CHECK(!fq4_repack_q4k(src.p, R * 2, C / 2, &odd, nullptr));
  const Fq4Scan unscanned = FQ4_SCAN_INIT;
  CHECK(fq4_pack_base(&unscanned, C) == 0u && fq4_pack_base(&unscanned, 0u) == 0u);
  const Fq4Mat high_base = {dst.p, 255u};
  CHECK(!fq4_repack_q4k(src.p, R, C, &high_base, nullptr));
  CHECK(fq4_mat_bytes(120u, R, C / 2) == 0u && fq4_mat_bytes(255u, R, C) == 0u &&
        fq4_mat_bytes(0u, R + 1u, C) == 0u && fq4_mat_bytes(0u, R, C + 1u) == 0u);
}
#endif

}  // namespace

int main() {
  std::printf("[test_fq4_packed_gpu] start\n");
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("no GPU, skipped\n");
    return 77;
  }
#if defined(__CUDACC__)
  const std::vector<uint8_t> h = random_q4k(32, 512);
  CHECK(base_of(h, 32, 512) == 0u);
  const Fq4Scan unscanned = FQ4_SCAN_INIT;
  CHECK(fq4_pack_base(&unscanned, 512u) == 0u);
  Dev<uint8_t> src(h), dst(fq4_mat_bytes(0u, 32, 512));
  const Fq4Mat packed_bad = {dst.p, 120u};
  CHECK(fq4_mat_bytes(120u, 32, 512) == 0u);
  CHECK(!fq4_repack_q4k(src.p, 32, 512, &packed_bad, nullptr));
  Dev<int8_t> aq(512);
  Dev<float> sx(16), xs(2), y(32);
  const Fq4Act act = {aq.p, sx.p, xs.p, 512u, 1u, nullptr};
  CHECK(!fq4_mat(&packed_bad, 32, 512, &act, 1, y.p, 32, nullptr));
  const Fq4Mat wide_ok = {dst.p, 0u};
  CHECK(!fq4_gate_up_swiglu(&packed_bad, &packed_bad, 512, 512, &act, 1, &act, nullptr));
  CHECK(!fq4_gate_up_swiglu(&wide_ok, &packed_bad, 512, 512, &act, 1, &act, nullptr));
#else
  test_what_does_not_fit_stays_wide();
  for (uint32_t cols : {512u, 1024u, 6656u}) test_mat_same_bits(cols);
  for (uint32_t cols : {512u, 1536u}) test_gate_up_same_bits(cols);
#endif
  std::printf("[test_fq4_packed_gpu] ok\n");
  return 0;
}
