/* Qwen4's target head by need (osmos/gpu/m5_head.h): a step leaves its kept rows unscored in f->head.xn, and the first
   reader says how much of a row decides its pick - screened through a Q4_0 copy, or exact mv_strided on the full head */
#include <math.h>

#include "osmos/err.h"
#include "osmos/gpu/calib_tap.h"
#include "osmos/gpu/m5_head.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/upload.h"
#include "osmos/run/gpu.h"
#include "q4x_impl.h"

#define HEAD_NONE (-2.0f)
#define HEAD_ROUGH (-1.0f)

static uint32_t q4x_raw_out_type(const Q4xForward *f)
{
  const GgufTensor *t = f->w->output;
  const uint32_t dqt = f->dq_m || f->dq_ov ? q4x_dq_type(f, t) : q4x_dq_target(f, t);
  return dqt ? dqt : t->type;
}

bool q4x_head_wants_raw_output(const Q4xForward *f)
{
  if (!f || !f->is_primary || !f->w || !f->w->output)
    return false;
  if (f->w4_m && q4x_is_w4a4(f, f->w->output))
    return false;
  const uint32_t D = (uint32_t)f->w->geo.n_embd, V = (uint32_t)f->w->geo.n_vocab;
  const uint32_t ty = q4x_raw_out_type(f);
  if (!m5_head_shape(ty, V, D))
    return false;
#ifdef __HIP_PLATFORM_AMD__
  return !ledger_is_discrete(f->ledger) && (ty == QTYPE_BF16 || ty == QTYPE_Q8_0);
#else
  /* On discrete CUDA GPUs, Q4_0 screening wins heavily on BF16 heads (970 MiB -> 223 us vs 605 us); Q8_0 heads keep
     mm's multi-token verify advantage without +300 MiB VRAM overhead. */
  return ty == QTYPE_BF16;
#endif
}

bool q4x_head_make(Q4xForward *f, uint64_t budget, char *err)
{
  if (!f || !f->is_primary || !f->whole || !q4x_head_wants_raw_output(f))
    return true;
  const GgufTensor *t = f->w->output;
  const uint32_t D = (uint32_t)f->w->geo.n_embd, V = (uint32_t)f->w->geo.n_vocab;
  const uint32_t ty = q4x_type(f, t);
  const void *w_dev = q4x_dev(f, t);
  if (!w_dev || !m5_head_shape(ty, V, D))
    return true;

  const uint64_t q4 = (uint64_t)V * (D / QTYPE_Q4_0_VALUES) * QTYPE_Q4_0_BYTES;
  const uint64_t bounds = m5_head_bound_bytes(V, D);
  const uint64_t scratch = m5_head_scratch(M5_HEAD_MAX_ROWS);
  const uint64_t xn_bytes = (uint64_t)M5_HEAD_MAX_ROWS * D * sizeof(float);
  const uint64_t built = f->fixed_bytes + f->pinned_bytes;
  const bool shared = f->mtp_head && f->mtp_head_type == QTYPE_Q4_0 && f->mtp_head_rows == V;
  const uint64_t w_row = gpu_tensor_bytes_dq(t, q4x_dq_type(f, t)) / (uint64_t)V;
  Q4xHead *h = &f->head;
  const GpuArenaSlice slices[] = {
      {&h->bounds, bounds},
      {&h->scratch, scratch},
      {(void **)&h->xn, xn_bytes},
  };
  const uint64_t slab_b = gpu_arena_align(gpu_arena_bytes(0, slices, sizeof slices / sizeof *slices));
  const uint64_t tmp_b = shared ? 0u : 4096ull * D * sizeof(float); /* gpu_q4_rows temporary F32 dequant chunk */
  const uint64_t need = (shared ? 0u : q4) + (tmp_b > slab_b ? tmp_b : slab_b);
  if (budget > 0u && built + need > budget)
    return true; /* experts first: full head needs no extra copy */
#ifndef __HIP_PLATFORM_AMD__
  if (f->ledger && ledger_is_discrete(f->ledger))
  {
    const uint32_t nl = f->lanes ? f->lanes : 1u;
    const uint64_t vres = (uint64_t)nl * q4x_seq_vram_bytes(f) + (256ull << 20);
    if (ledger_vram_left(f->ledger) < need + vres)
      return true; /* keep discrete VRAM headroom for sequences & drafters */
  }
#endif

  void *q4_own = NULL, *slab = NULL;
  void *q4_use = shared ? f->mtp_head : NULL;
  if (!shared)
  {
    if (!gpu_q4_rows(f->ledger, ty, w_dev, w_row, V, D, &q4_own))
      return osmos_clear(err), true; /* tight memory: fall back to full head */
    q4_use = q4_own;
  }
  if (ledger_malloc(f->ledger, &slab, slab_b) != hipSuccess)
  {
    if (q4_own)
      (void)ledger_free(f->ledger, q4_own);
    return osmos_clear(err), true; /* tight memory: fall back to full head */
  }
  gpu_arena_carve(slab, 0, slices, sizeof slices / sizeof *slices);
  if (!m5_head_bounds(ty, w_dev, q4_use, V, D, h->bounds, f->s0) || !gpu_stream_drain(f->s0))
  {
    (void)ledger_free(f->ledger, slab);
    if (q4_own)
      (void)ledger_free(f->ledger, q4_own);
    *h = (Q4xHead){0};
    return osmos_fail(err, "q4x: GPU call failed building head bounds");
  }
  h->q4 = q4_use, h->slab = slab;
  if (q4_own && !gpu_bufs_adopt(&f->bufs, f->ledger, &h->q4, q4))
  {
    (void)ledger_free(f->ledger, q4_own);
    (void)ledger_free(f->ledger, slab);
    *h = (Q4xHead){0};
    return osmos_fail(err, "out of memory (the head's Q4_0 copy)");
  }
  if (!gpu_bufs_adopt(&f->bufs, f->ledger, &h->slab, slab_b))
  {
    (void)ledger_free(f->ledger, slab);
    h->slab = NULL, h->bounds = NULL, h->scratch = NULL, h->xn = NULL;
    if (shared)
      h->q4 = NULL;
    return osmos_fail(err, "out of memory (the head's bounds)");
  }
  return true;
}

bool q4x_head_can_defer(const Q4xForward *f, uint32_t kept, bool compact, uint32_t row0, uint32_t ns, uint32_t sp0_t)
{
  const Q4xHead *h = &f->head;
#ifdef __HIP_PLATFORM_AMD__
  const uint32_t cap = q4x_type(f, f->w->output) == QTYPE_BF16 ? M5_HEAD_MAX_ROWS : 12u;
#else
  const uint32_t cap = q4x_type(f, f->w->output) == QTYPE_BF16 ? 8u : 4u;
#endif
  if (!h->q4 || !kept || kept > cap || f->probe || f->tap || g_osmos_calib_tap)
    return false;
  if (!compact && (row0 != 0u || ns != 1u || sp0_t != 0u))
    return false;
  return true;
}

void q4x_head_arm(Q4xForward *f, uint32_t kept)
{
  Q4xHead *h = &f->head;
  h->rows = kept;
  for (uint32_t i = 0; i < kept; i++)
    h->have[i] = HEAD_NONE;
}

bool q4x_head_need(void *ctx, uint32_t slot, uint32_t n, float margin)
{
  Q4xForward *f = ctx;
  Q4xHead *h = &f->head;
  if (!h->rows)
    return true; /* scored in step */
  if (!n || slot >= f->logit_rows || n > f->logit_rows - slot)
    return false;
  if (f->logit_rows < f->max_tokens)
  {
    if (slot >= h->rows || n > h->rows - slot)
      return false;
  }
  else
  {
    /* Non-compact table: slots [0, h->rows) are deferred; slots [h->rows, logit_rows) were already scored in place */
    if (slot >= h->rows)
      return true;
    if (n > h->rows - slot)
      n = h->rows - slot;
  }
  if (!(margin >= 0.0f && margin <= M5_HEAD_MARGIN_MAX))
    margin = INFINITY;
  bool have = true, rough = true;
  for (uint32_t i = slot; i < slot + n; i++)
    have = have && h->have[i] >= margin, rough = rough && h->have[i] <= HEAD_ROUGH;
  if (have)
    return true;
  const uint32_t D = (uint32_t)f->w->geo.n_embd, V = (uint32_t)f->w->geo.n_vocab;
  const uint32_t ty = q4x_type(f, f->w->output);
  const void *w_dev = q4x_dev(f, f->w->output);
  const float *x = h->xn;
  bool ok = x != NULL;
  const bool full = isinf(margin) || !rough;
  if (h->have[slot] == HEAD_NONE)
  {
    ok = ok && (full ? mv_strided(ty, w_dev, V, D, x, D, h->rows, f->b.logits, V, f->s0)
                     : mv_strided(QTYPE_Q4_0, h->q4, V, D, x, D, h->rows, f->b.logits, V, f->s0));
    for (uint32_t i = 0; i < h->rows; i++)
      h->have[i] = full ? INFINITY : HEAD_ROUGH;
  }
  else if (full)
    ok = ok && mv_strided(ty, w_dev, V, D, x + (uint64_t)slot * D, D, n, f->b.logits + (uint64_t)slot * V, V, f->s0);
  if (!full)
    ok = ok && m5_head_screen(ty, w_dev, h->bounds, V, D, x + (uint64_t)slot * D, n, margin,
                              f->b.logits + (uint64_t)slot * V, h->scratch, NULL, NULL, f->s0);
  for (uint32_t i = slot; i < slot + n; i++)
    h->have[i] = full ? INFINITY : margin;
  for (uint32_t i = 0; !ok && i < h->rows; i++)
    h->have[i] = HEAD_NONE;
  return ok;
}
