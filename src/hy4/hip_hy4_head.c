/* Hy4's target head by need (osmos/gpu/m5_head.h): a decode step leaves its kept rows unscored in f->xn, and the first
   reader says how much of a row decides its pick - screened through a Q4_0 copy, or the full Q8_0/BF16 head as ever */
#include <math.h>

#include "hy4_draft_impl.h"
#include "hy4_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/calib_tap.h"
#include "osmos/gpu/m5_head.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/upload.h"

#define HEAD_NONE (-2.0f)
#define HEAD_ROUGH (-1.0f)

static uint32_t hy4_out_type(const Hy4Forward *f) { return f->head8 ? QTYPE_Q8_0 : hy4_type(f, f->w->output); }
static const void *hy4_out_dev(const Hy4Forward *f) { return f->head8 ? f->head8 : hy4_dev(f, f->w->output); }

bool hy4_head_make(Hy4Forward *f, uint64_t budget, char *err)
{
  const GgufTensor *t = f->w->output;
  if (!t || f->n_stages != 1u || !f->whole || !f->is_unified)
    return true;
  const uint32_t D = (uint32_t)f->w->geo.n_embd, V = (uint32_t)f->w->geo.n_vocab;
  const uint32_t ty = hy4_out_type(f);
  const void *w_dev = hy4_out_dev(f);
  if (!w_dev || (!f->head8 && hy4_is_w4(f, t)) || !m5_head_shape(ty, V, D))
    return true;

  const uint64_t q4 = (uint64_t)V * (D / QTYPE_Q4_0_VALUES) * QTYPE_Q4_0_BYTES;
  const uint64_t bounds = m5_head_bound_bytes(V, D);
  const uint64_t scratch = m5_head_scratch(M5_HEAD_MAX_ROWS);
  const uint64_t built = f->fixed_bytes + f->pinned_bytes;
  const bool shared = f->dfly && f->dfly->head4 != NULL;
  const uint64_t w_row = f->head8 ? (uint64_t)(D / QTYPE_Q8_0_VALUES) * QTYPE_Q8_0_BYTES
                                  : gpu_tensor_bytes_dq(t, hy4_dq_type(f, t)) / V;
  Hy4Head *h = &f->head;
  const GpuArenaSlice slices[] = {
      {&h->bounds, bounds},
      {&h->scratch, scratch},
  };
  const uint64_t slab_b = gpu_arena_align(gpu_arena_bytes(0, slices, sizeof slices / sizeof *slices));
  const uint64_t tmp_b = shared ? 0u : 4096ull * D * F; /* gpu_q4_rows temporary F32 dequant chunk */
  const uint64_t need = (shared ? 0u : q4) + (tmp_b > slab_b ? tmp_b : slab_b);
  if (budget > 0u && built + need > budget)
    return true; /* experts first: full head needs no extra copy */

  void *q4_own = NULL, *slab = NULL;
  void *q4_use = shared ? f->dfly->head4 : NULL;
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
  if (!m5_head_bounds(ty, w_dev, q4_use, V, D, h->bounds, f->st) || !gpu_stream_drain(f->st))
  {
    (void)ledger_free(f->ledger, slab);
    if (q4_own)
      (void)ledger_free(f->ledger, q4_own);
    *h = (Hy4Head){0};
    return osmos_fail(err, "hy4: GPU call failed building head bounds");
  }
  h->q4 = q4_use, h->slab = slab;
  if (q4_own && !gpu_bufs_adopt(&f->bufs, f->ledger, &h->q4, q4))
  {
    (void)ledger_free(f->ledger, q4_own);
    (void)ledger_free(f->ledger, slab);
    *h = (Hy4Head){0};
    return osmos_fail(err, "out of memory (the head's Q4_0 copy)");
  }
  if (!gpu_bufs_adopt(&f->bufs, f->ledger, &h->slab, slab_b))
  {
    (void)ledger_free(f->ledger, slab);
    h->slab = NULL, h->bounds = NULL, h->scratch = NULL;
    if (shared)
      h->q4 = NULL;
    return osmos_fail(err, "out of memory (the head's bounds)");
  }
  return true;
}

bool hy4_head_defer(Hy4Forward *f, uint32_t kept, bool read)
{
  Hy4Head *h = &f->head;
  const uint32_t cap = hy4_out_type(f) == QTYPE_BF16 ? M5_HEAD_MAX_ROWS : 12u;
  if (!h->q4 || read || !kept || kept > cap || f->probe || f->tap || g_osmos_calib_tap || f->pf.on > 1)
    return false;
  h->rows = kept;
  for (uint32_t i = 0; i < kept; i++)
    h->have[i] = HEAD_NONE;
  return true;
}

bool hy4_head_need(void *ctx, uint32_t slot, uint32_t n, float margin)
{
  Hy4Forward *f = ctx;
  Hy4Head *h = &f->head;
  if (!h->rows)
    return true; /* scored in step */
  if (!n || slot >= h->rows || n > h->rows - slot)
    return false;
  if (!(margin >= 0.0f && margin <= M5_HEAD_MARGIN_MAX))
    margin = INFINITY;
  bool have = true, rough = true;
  for (uint32_t i = slot; i < slot + n; i++)
    have = have && h->have[i] >= margin, rough = rough && h->have[i] <= HEAD_ROUGH;
  if (have)
    return true;
  const uint32_t D = (uint32_t)f->w->geo.n_embd, V = (uint32_t)f->w->geo.n_vocab;
  const uint32_t ty = hy4_out_type(f);
  const void *w_dev = hy4_out_dev(f);
  const float *x = f->xn; /* contiguous [0 .. h->rows - 1] normalized hidden rows from step */
  bool ok = x != NULL;
  const bool full = isinf(margin) || !rough;
  if (h->have[slot] == HEAD_NONE)
  {
    ok = ok && (full ? hy4_mat_raw(f, ty, w_dev, V, D, x, h->rows, f->logits, false)
                     : mv_strided(QTYPE_Q4_0, h->q4, V, D, x, D, h->rows, f->logits, V, f->st));
    for (uint32_t i = 0; i < h->rows; i++)
      h->have[i] = full ? INFINITY : HEAD_ROUGH;
  }
  else if (full)
    ok = ok && hy4_mat_raw(f, ty, w_dev, V, D, x + (uint64_t)slot * D, n, f->logits + (uint64_t)slot * V, false);
  if (!full)
    ok = ok && m5_head_screen(ty, w_dev, h->bounds, V, D, x + (uint64_t)slot * D, n, margin,
                              f->logits + (uint64_t)slot * V, h->scratch, NULL, NULL, f->st);
  for (uint32_t i = slot; i < slot + n; i++)
    h->have[i] = full ? INFINITY : margin;
  for (uint32_t i = 0; !ok && i < h->rows; i++)
    h->have[i] = HEAD_NONE;
  return ok;
}
