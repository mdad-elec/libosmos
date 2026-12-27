// the lane's bits are not its residency's: forward_lane over 20 layers at two budgets - the tight one streaming far
// more of each step's experts, read while the ready ones run (hip_ds4_lane.c: those in GPU memory first, the reading
// ones after) - an 8-token prompt, then 24 tokens a step at a time; every step's stream out the same bits at both.
// a token's rows summed in any order but ascending expert id fails it. and the lane's CPU half at the tight budget
// (forward_lane's cpu_threads: the experts not in GPU memory computed on the CPU) - the same bits again, the CPU's
// picks counted. and a decode's bits are not its round's size: 64 sequences each a verify's 6 tokens, a token a step
// alone - then in rounds of 63 to 384 rows, across the count (n_experts / n_used rows) where a step once took a
// prompt's math, the CPU half's among them: every row's stream out the same bits. the test model's (test_model.h: UD-IQ1_M, or OSMOS_TEST_UD's) and ~/osmos-oracle/ids32.txt;
// skipped (77) without them
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <utility>
#include <vector>

extern "C" {
#include "osmos/err.h"
#include "osmos/model/gguf.h"
#include "osmos/model/weights.h"
#include "osmos/ds4/drafter.h"
#include "osmos/ds4/forward.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/run/engine.h"
}
#include "test_model.h"

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::_Exit(1);                                                             \
    }                                                                            \
  } while (0)

constexpr int kLayers = 20, kPrompt = 8, kIds = 32, kCtx = 256;
constexpr uint64_t kLoose = 30ull << 30, kTight = 12ull << 30;  // the tight one: most experts streamed
constexpr int kCpuThreads = 6;

static uint64_t run(Weights* w, const std::vector<int32_t>& ids, uint64_t budget, int cpu, uint64_t* streamed,
                    uint64_t* on_cpu) {
  char ferr[OSMOS_ERR] = "";
  osmos_clear(ferr);
  ForwardOptions o = {kLayers, kCtx, budget, nullptr, FORWARD_MAX_TOKENS};
  o.lane = true, o.cpu_threads = cpu; /* (the lane's CPU half made with the forward) */
  Forward* f = forward_create_with(w, &o, ferr);
  if (!f) std::fprintf(stderr, "  %s\n", ferr);
  CHECK(f);
  osmos_clear(ferr);
  Seq* s = seq_create(f, ferr);
  CHECK(s);
  std::vector<Seq*> ss(kPrompt, s);
  osmos_clear(ferr);
  CHECK(forward_batch(f, ss.data(), ids.data(), kPrompt, ferr));
  std::vector<float> st((size_t) w->geo.hc * w->geo.n_embd);
  uint64_t h = 1469598103934665603ull;
  for (int p = kPrompt; p < kIds; p++) {
    osmos_clear(ferr);
    const bool ok = forward_step(f, s, ids[p], ferr);
    if (!ok) std::fprintf(stderr, "  step %d: %s\n", p, ferr);
    CHECK(ok);
    CHECK(hipMemcpy(st.data(), forward_stream(f), st.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    for (size_t b = 0; b < st.size() * 4; b++) h = (h ^ ((const uint8_t*) st.data())[b]) * 1099511628211ull;
  }
  uint64_t guessed = 0;
  forward_guesses(f, streamed, &guessed, nullptr);
  *on_cpu = forward_cpu_picks(f);
  seq_destroy(s);
  forward_destroy(f);
  return h;
}

constexpr int kLanes = OSMOS_MAX_LANES, kVerify = DRAFTER_BLOCK + 1;

static Forward* wide_forward(Weights* w, uint64_t budget, int cpu) {
  char ferr[OSMOS_ERR] = "";
  ForwardOptions o = {kLayers, kCtx, budget, nullptr, 512};
  o.lane = true, o.cpu_threads = cpu, o.kv_tokens = (kLanes + 1) * KV_PAGE_TOKENS;
  Forward* f = forward_create_with(w, &o, ferr);
  if (!f) std::fprintf(stderr, "  %s\n", ferr);
  CHECK(f);
  return f;
}

// lanes sequences read their own prompts (a prompt's read), then take kVerify tokens each: `each` rows of every one a
// step (0: a token a step, alone). rows: [lane * kVerify + token] each row's stream out, hashed. extra: rows of one more
// sequence in the round
static void verify(Forward* f, size_t width, const std::vector<int32_t>& ids, int lanes, int each, int extra,
                   std::vector<uint64_t>* rows) {
  char err[OSMOS_ERR] = "";
  std::vector<Seq*> s(lanes + (extra ? 1 : 0));
  auto id = [&](int k, int p) { return ids[(size_t) (k * 7 + p * (1 + k % 5)) % ids.size()]; };
  for (size_t k = 0; k < s.size(); k++) {
    CHECK((s[k] = seq_create(f, err)));
    std::vector<Seq*> ss(kPrompt, s[k]);
    std::vector<int32_t> t;
    for (int p = 0; p < kPrompt; p++) t.push_back(id((int) k, p));
    forward_reading(f, true);
    const bool ok = forward_batch(f, ss.data(), t.data(), kPrompt, err);
    if (!ok) std::fprintf(stderr, "  sequence %zu's prompt: %s\n", k, err);
    CHECK(ok);
    forward_reading(f, false);
  }
  rows->assign((size_t) (lanes * kVerify + extra), 0);
  std::vector<uint32_t> l;
  auto step = [&](const std::vector<std::pair<int, int>>& at) {
    std::vector<Seq*> ss;
    std::vector<int32_t> t;
    for (auto& a : at) ss.push_back(s[a.first]), t.push_back(id(a.first, kPrompt + a.second));
    const bool ok = forward_batch(f, ss.data(), t.data(), (uint32_t) at.size(), err);
    if (!ok) std::fprintf(stderr, "  %zu rows: %s\n", at.size(), err);
    CHECK(ok);
    l.resize(at.size() * width);
    CHECK(hipMemcpy(l.data(), forward_stream(f), l.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    for (size_t i = 0; i < at.size(); i++) {
      uint64_t h = 1469598103934665603ull;
      for (size_t v = 0; v < width; v++) h = (h ^ l[i * width + v]) * 1099511628211ull;
      (*rows)[(size_t) (at[i].first * kVerify + at[i].second)] = h;
    }
  };
  std::vector<std::pair<int, int>> all;
  for (int k = 0; k < (int) s.size(); k++)
    for (int p = 0; p < (k < lanes ? kVerify : extra); p++)
      if (each)
        all.push_back({k, p});
      else
        step({{k, p}});
  if (each) step(all);
  for (auto* q : s) seq_destroy(q);
}

static void wide_rounds(Weights* w, const std::vector<int32_t>& ids) {
  const size_t width = (size_t) w->geo.hc * w->geo.n_embd;  // (a build of some of the layers has no logits)
  std::vector<uint64_t> ref, got;
  auto round = [&](Forward* f, int n, const char* what) {
    verify(f, width, ids, n / kVerify, 1, n % kVerify, &got);
    size_t bad = 0;
    for (size_t i = 0; i < got.size(); i++) bad += got[i] != ref[i];
    std::printf("  a round of %3d rows%s: %zu of them not the bits of a token a step\n", n, what, bad);
    CHECK((int) got.size() == n && bad == 0);
  };
  Forward* f = wide_forward(w, kLoose, 0);
  verify(f, width, ids, kLanes, 0, 0, &ref);
  std::set<uint64_t> apart(ref.begin(), ref.end());
  std::printf("  %zu rows alone, %zu different\n", ref.size(), apart.size());
  CHECK(apart.size() > ref.size() / 2);  // (the rows' own, not one row's or none)
  const int edge = (w->geo.n_experts + w->geo.n_used - 1) / w->geo.n_used;  // a step's picks a layer's experts
  for (int n : {edge - 1, edge, edge + 2, 96, kLanes * kVerify}) round(f, n, "");
  forward_destroy(f);
  f = wide_forward(w, kTight, kCpuThreads);
  for (int n : {edge, 96}) round(f, n, ", most experts streamed, the CPU half on");
  CHECK(forward_cpu_picks(f) > 0);
  forward_destroy(f);
}

int main() {
  std::printf("[test_lane_gpu] start\n");
  const std::string home = std::getenv("HOME") ? std::getenv("HOME") : "";
  FILE* idf = std::fopen((home + "/osmos-oracle/ids32.txt").c_str(), "r");
  char path[512];
  const TestModel which = test_model(path, sizeof path);
  int ndev = 0;
  if (!idf || which == TestModel::kNone || hipGetDeviceCount(&ndev) || !ndev) {
    std::printf("[test_lane_gpu] skipped: no test model, ids or GPU\n");
    return 77;
  }
  std::vector<int32_t> ids(kIds);
  for (auto& v : ids) CHECK(std::fscanf(idf, "%d,", &v) == 1);
  std::fclose(idf);
  Gguf *g = nullptr, *eg = nullptr;
  Weights* w = test_weights(path, which, &g, &eg);
  CHECK(w);
  uint64_t loose_n = 0, tight_n = 0, cpu_n = 0, none = 0, cpu_picks = 0;
  const uint64_t loose = run(w, ids, kLoose, 0, &loose_n, &none), tight = run(w, ids, kTight, 0, &tight_n, &none);
  const uint64_t cpu = run(w, ids, kTight, kCpuThreads, &cpu_n, &cpu_picks);
  std::printf("  %d layers, %d steps: streamed picks %llu (%llu GiB) and %llu (%llu GiB); the streams' fingerprint "
              "%016llx and %016llx\n", kLayers, kIds - kPrompt, (unsigned long long) loose_n,
              (unsigned long long) (kLoose >> 30), (unsigned long long) tight_n, (unsigned long long) (kTight >> 30),
              (unsigned long long) loose, (unsigned long long) tight);
  CHECK(tight_n > loose_n && tight_n > 0);  // the tight budget's misses the many
  CHECK(loose == tight);
  std::printf("  the CPU half (%d threads) at %llu GiB: %llu of %llu streamed picks on the CPU; fingerprint %016llx\n",
              kCpuThreads, (unsigned long long) (kTight >> 30), (unsigned long long) cpu_picks,
              (unsigned long long) cpu_n, (unsigned long long) cpu);
  CHECK(none == 0 && cpu_picks > 0 && cpu == tight);
  wide_rounds(w, ids);
  weights_destroy(w);
  gguf_destroy(eg);
  gguf_destroy(g);
  std::printf("[test_lane_gpu] ok\n");
  return 0;
}
