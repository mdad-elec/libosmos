// Muse's one-token attention against the 16-token group's (attn_core_mg16.h), bit for bit: at the edges of its steps,
// bursts, pages and chunk tiers past 128K keys, over a wrapping ring, both gates, the x16 side and a batch of depths.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/mm.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/model/qtype.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

namespace {

constexpr uint32_t kHeads = 32, kKvHeads = 2, kDim = 128, kGroup = 16, kWindow = 2048, kStepTokens = 64;
constexpr size_t kRow = (size_t) kHeads * kDim;
constexpr float kGuard = -7.25f;

struct Buf {
  void* p = nullptr;
  size_t bytes;
  explicit Buf(size_t n) : bytes(n) { CHECK(hipMalloc(&p, n) == hipSuccess); }
  ~Buf() { CHECK(hipFree(p) == hipSuccess); }
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
  void put(const void* s) { CHECK(hipMemcpy(p, s, bytes, hipMemcpyHostToDevice) == hipSuccess); }
  template <typename T>
  std::vector<T> get() const {
    std::vector<T> v(bytes / sizeof(T));
    CHECK(hipMemcpy(v.data(), p, bytes, hipMemcpyDeviceToHost) == hipSuccess);
    return v;
  }
};

// rows whose scores climb with position, so a late key still rescales what came before it
std::vector<uint8_t> cache_rows(AttnRows fmt, uint32_t rows, uint32_t seed) {
  std::mt19937 g(seed);
  const size_t vals = (size_t) rows * kKvHeads * kDim;
  if (fmt == ATTN_ROWS_F16) {
    std::vector<uint8_t> b(vals * sizeof(_Float16));
    _Float16* v = (_Float16*) b.data();
    for (size_t i = 0; i < vals; i++) {
      const float climb = 0.5f + (float) (i / (kKvHeads * kDim)) / (float) rows;
      v[i] = (_Float16) (climb * ((float) (g() & 0xFFFFu) / 32768.0f - 1.0f));
    }
    return b;
  }
  std::vector<uint8_t> b(vals / QTYPE_Q4_1_VALUES * QTYPE_Q4_1_BYTES);
  for (size_t i = 0; i < b.size(); i += QTYPE_Q4_1_BYTES) {
    const float climb = 0.5f + (float) i / (float) b.size();
    const _Float16 dm[2] = {(_Float16) (climb * (0.10f + 0.0001f * (float) (g() % 97u))), (_Float16) (-0.75f * climb)};
    std::memcpy(&b[i], dm, sizeof dm);
    for (size_t j = sizeof dm; j < QTYPE_Q4_1_BYTES; j += 4) {
      const uint32_t r = g();
      std::memcpy(&b[i + j], &r, 4);
    }
  }
  return b;
}

struct Case {
  const char* name;
  AttnRows fmt;
  AttnGate gate;
  bool swa;
  std::vector<uint32_t> pos;
};

void run_case(const Case& c) {
  uint32_t top = 0;
  for (uint32_t p : c.pos) top = p > top ? p : top;
  const uint32_t pages = (top + kGroup + KV_PAGE_TOKENS) / KV_PAGE_TOKENS;
  const uint32_t ring = kWindow + kStepTokens, rows = c.swa ? ring : pages * KV_PAGE_TOKENS;
  AttnCoreDesc d{};
  d.heads = kHeads, d.kv_heads = kKvHeads, d.dk = d.dv = kDim, d.k_rows = d.v_rows = c.fmt;
  d.window = c.swa ? kWindow : 0u, d.slots = c.swa ? ring : 0u, d.page_size = c.swa ? 0u : KV_PAGE_TOKENS;
  d.scaling = 1.0f / std::sqrt((float) kDim), d.term = ATTN_TERM_NONE, d.sink = ATTN_SINK_NONE, d.gate = c.gate;
  d.block = ATTN_BLOCK_HEADS, d.unit = ATTN_UNIT_HEADS, d.max_tokens = kStepTokens, d.max_keys = pages * KV_PAGE_TOKENS;
  Buf scratch(attn_core_scratch(&d));
  char err[OSMOS_ERR] = "";
  AttnCore* core = attn_core_create(&d, scratch.p, scratch.bytes, err);
  if (!core) std::fprintf(stderr, "%s\n", err);
  CHECK(core);

  const std::vector<uint8_t> hk = cache_rows(c.fmt, rows, 11), hv = cache_rows(c.fmt, rows, 12);
  Buf k(hk.size()), v(hv.size()), table(pages * sizeof(int32_t));
  k.put(hk.data()), v.put(hv.data());
  std::vector<int32_t> ht(pages);
  for (uint32_t i = 0; i < pages; i++) ht[i] = (int32_t) (pages - 1u - i);
  table.put(ht.data());
  std::mt19937 g(13);
  std::vector<float> hq(kGroup * kRow), hg(kGroup * kRow);
  for (float& x : hq) x = 2.0f * ((float) (g() & 0xFFFFu) / 32768.0f - 1.0f);
  for (float& x : hg) x = 3.0f * ((float) (g() & 0xFFFFu) / 32768.0f - 1.0f);
  Buf q(hq.size() * 4), gate(hg.size() * 4);
  q.put(hq.data()), gate.put(hg.data());
  const size_t gstep = c.gate == ATTN_GATE_HEAD ? kHeads : kRow;

  const uint32_t n = (uint32_t) c.pos.size();
  const std::vector<float> guard((size_t) (n + 1) * kRow, kGuard);
  const std::vector<uint8_t> zeros((size_t) ((n + kGroup - 1u) / kGroup * kGroup) * kRow * sizeof(_Float16), 0);
  Buf want(guard.size() * 4), one(guard.size() * 4), many(guard.size() * 4), group(kGroup * kRow * 4);
  Buf xwant(zeros.size()), xone(zeros.size()), flag(sizeof(int32_t));
  want.put(guard.data()), one.put(guard.data()), many.put(guard.data()), xwant.put(zeros.data()), xone.put(zeros.data());
  const int32_t clear = 0;
  flag.put(&clear);

  std::vector<AttnStep> batch(n);
  for (uint32_t i = 0; i < n; i++) {
    const uint32_t at = c.pos[i] % kGroup;  // the token's place in its reference group
    AttnStep s{};
    s.q = (const float*) q.p, s.n_tok = kGroup, s.pos0 = c.pos[i] - at;
    s.keys.k = k.p, s.keys.v = v.p, s.keys.n_keys = c.pos[i] - at + kGroup;
    s.keys.block_table = c.swa ? nullptr : (const int32_t*) table.p;
    s.gate = (const float*) gate.p, s.out = (float*) group.p;
    CHECK(attn_core_run(core, &s, nullptr));
    CHECK(hipMemcpy((float*) want.p + i * kRow, (float*) group.p + at * kRow, kRow * 4, hipMemcpyDeviceToDevice) == hipSuccess);

    s.q += at * kRow, s.gate += at * gstep, s.n_tok = 1, s.pos0 = c.pos[i], s.keys.n_keys = c.pos[i] + 1u;
    batch[i] = s, batch[i].out = (float*) many.p + i * kRow;
    s.out = (float*) one.p + i * kRow, s.x16 = xone.p, s.x16_row0 = i, s.overflow = (int32_t*) flag.p;
    CHECK(attn_core_run(core, &s, nullptr));
  }
  CHECK(attn_core_run_many(core, batch.data(), n, nullptr));
  CHECK(mm_x16((const float*) want.p, kRow, n, kRow, xwant.p, (int32_t*) flag.p, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);

  const std::vector<float> w = want.get<float>(), o = one.get<float>(), m = many.get<float>();
  for (uint32_t i = 0; i < n; i++) {
    if (std::memcmp(&w[i * kRow], &o[i * kRow], kRow * 4)) std::fprintf(stderr, "%s: one token at %u differs\n", c.name, c.pos[i]);
    if (std::memcmp(&w[i * kRow], &m[i * kRow], kRow * 4)) std::fprintf(stderr, "%s: batched at %u differs\n", c.name, c.pos[i]);
  }
  CHECK(!std::memcmp(w.data(), o.data(), w.size() * 4) && !std::memcmp(w.data(), m.data(), w.size() * 4));
  CHECK(xwant.get<uint8_t>() == xone.get<uint8_t>() && flag.get<int32_t>()[0] == 0);
  attn_core_destroy(core);
  std::printf("  %s: %u positions exact\n", c.name, n);
}

// windowed attention on an unringed linear cache (slots == 0) against a ring wider than every position
void test_linear_swa() {
  const std::vector<uint32_t> pos = {0, 15, 127, 2047, 2048, 2111, 2176};
  const uint32_t rows = 2240u, ring = 4096u;
  AttnCoreDesc d_lin{}, d_ring{};
  d_lin.heads = kHeads, d_lin.kv_heads = kKvHeads, d_lin.dk = d_lin.dv = kDim;
  d_lin.k_rows = d_lin.v_rows = ATTN_ROWS_F16, d_lin.window = kWindow, d_lin.slots = 0u, d_lin.page_size = 0u;
  d_lin.scaling = 1.0f / std::sqrt((float) kDim), d_lin.term = ATTN_TERM_NONE, d_lin.sink = ATTN_SINK_NONE;
  d_lin.gate = ATTN_GATE_VALUE, d_lin.block = ATTN_BLOCK_HEADS, d_lin.unit = ATTN_UNIT_HEADS;
  d_lin.max_tokens = kStepTokens, d_lin.max_keys = ring;
  d_ring = d_lin, d_ring.slots = ring;
  Buf scr_lin(attn_core_scratch(&d_lin)), scr_ring(attn_core_scratch(&d_ring));
  char err[OSMOS_ERR] = "";
  AttnCore* lin = attn_core_create(&d_lin, scr_lin.p, scr_lin.bytes, err);
  AttnCore* ref = attn_core_create(&d_ring, scr_ring.p, scr_ring.bytes, err);
  CHECK(lin && ref);

  const std::vector<uint8_t> hk = cache_rows(ATTN_ROWS_F16, rows, 21), hv = cache_rows(ATTN_ROWS_F16, rows, 22);
  Buf k(hk.size()), v(hv.size());
  k.put(hk.data()), v.put(hv.data());
  std::mt19937 g(23);
  std::vector<float> hq(kGroup * kRow), hg(kGroup * kRow);
  for (float& x : hq) x = 2.0f * ((float) (g() & 0xFFFFu) / 32768.0f - 1.0f);
  for (float& x : hg) x = 3.0f * ((float) (g() & 0xFFFFu) / 32768.0f - 1.0f);
  Buf q(hq.size() * 4), gate(hg.size() * 4), out_lin(kRow * 4), out_grp(kGroup * kRow * 4);
  q.put(hq.data()), gate.put(hg.data());

  for (uint32_t p : pos) {
    const uint32_t at = p % kGroup;
    AttnStep sr{};
    sr.q = (const float*) q.p, sr.n_tok = kGroup, sr.pos0 = p - at;
    sr.keys.k = k.p, sr.keys.v = v.p, sr.keys.n_keys = p - at + kGroup;
    sr.gate = (const float*) gate.p, sr.out = (float*) out_grp.p;
    CHECK(attn_core_run(ref, &sr, nullptr));
    AttnStep sl{};
    sl.q = (const float*) q.p + at * kRow, sl.n_tok = 1, sl.pos0 = p;
    sl.keys.k = k.p, sl.keys.v = v.p, sl.keys.n_keys = p + 1u;
    sl.gate = (const float*) gate.p + at * kRow, sl.out = (float*) out_lin.p;
    CHECK(attn_core_run(lin, &sl, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    const std::vector<float> got = out_lin.get<float>(), grp = out_grp.get<float>();
    CHECK(!std::memcmp(got.data(), &grp[at * kRow], kRow * 4));
  }
  attn_core_destroy(ref), attn_core_destroy(lin);
  std::printf("  window F16, linear (slots=0): %zu positions exact\n", pos.size());
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || !devices) return std::printf("no GPU, skipped\n"), 77;
  const std::vector<uint32_t> near = {0, 1, 15, 16, 17, 31, 47, 63, 64, 79, 126, 127, 128, 129, 191, 255, 256, 700};
  std::vector<uint32_t> deep = near, mid = near, ring = near;
  for (uint32_t p : {4095u, 4096u, 4111u, 4159u, 4160u, 5119u, 5120u, 9000u, 32767u, 32768u, 32831u, 33300u, 36863u, 36864u})
    mid.push_back(p), deep.push_back(p);
  for (uint32_t p : {65535u, 131071u, 131072u, 131135u, 139263u, 139270u}) deep.push_back(p);
  for (uint32_t p : {2046u, 2047u, 2048u, 2049u, 2063u, 2064u, 2111u, 2112u, 2113u, 2175u, 2176u, 4223u, 4224u, 40961u}) ring.push_back(p);
  run_case({"global Q4_1", ATTN_ROWS_Q4_1, ATTN_GATE_VALUE, false, deep});
  run_case({"global Q4_1, head gate", ATTN_ROWS_Q4_1, ATTN_GATE_HEAD, false, near});
  run_case({"global F16", ATTN_ROWS_F16, ATTN_GATE_VALUE, false, mid});
  run_case({"window F16", ATTN_ROWS_F16, ATTN_GATE_VALUE, true, ring});
  run_case({"window F16, head gate", ATTN_ROWS_F16, ATTN_GATE_HEAD, true, near});
  run_case({"window Q4_1", ATTN_ROWS_Q4_1, ATTN_GATE_VALUE, true, ring});
  test_linear_swa();
  std::printf("test_mg_attn_one_gpu ok\n");
  return 0;
}
