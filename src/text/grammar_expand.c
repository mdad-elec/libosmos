/* CFG stack-set expansion with TCO and byte/token stepping (grammar_impl.h) */
#include "grammar_impl.h"

#include <stdlib.h>
#include <string.h>

/* ---- StackSet helpers ---- */

void gram_ss_free(GramStackSet *ss)
{
  if (!ss)
    return;
  free(ss->frames);
  memset(ss, 0, sizeof *ss);
}

static bool ss_reserve(GramStackSet *ss, uint32_t need)
{
  if (need <= ss->cap_frames)
    return true;
  uint32_t nc = ss->cap_frames ? ss->cap_frames : 64u;
  while (nc < need)
    nc *= 2u;
  GramFrame *nf = realloc(ss->frames, nc * sizeof *nf);
  if (!nf)
    return false;
  ss->frames = nf;
  ss->cap_frames = nc;
  return true;
}

void gram_ss_clear(GramStackSet *ss)
{
  ss->n_stacks = 0;
  ss->can_stop = false;
  ss->overflowed = false;
  ss->hash = 0;
  ss->off[0] = 0;
}

bool gram_ss_copy(GramStackSet *dst, const GramStackSet *src)
{
  const uint32_t nf = src->off[src->n_stacks];
  if (nf && !ss_reserve(dst, nf))
    return false;
  dst->n_stacks = src->n_stacks;
  dst->can_stop = src->can_stop;
  dst->overflowed = src->overflowed;
  dst->hash = src->hash;
  memcpy(dst->off, src->off, (size_t)(src->n_stacks + 1u) * sizeof *dst->off);
  if (nf)
    memcpy(dst->frames, src->frames, nf * sizeof *dst->frames);
  return true;
}

bool gram_ss_equal(const GramStackSet *a, const GramStackSet *b)
{
  if (a->hash != b->hash || a->can_stop != b->can_stop || a->overflowed != b->overflowed || a->n_stacks != b->n_stacks)
    return false;
  const uint32_t nf = a->off[a->n_stacks];
  if (nf != b->off[b->n_stacks])
    return false;
  if (a->n_stacks && memcmp(a->off, b->off, (size_t)(a->n_stacks + 1u) * sizeof *a->off) != 0)
    return false;
  if (nf && memcmp(a->frames, b->frames, nf * sizeof *a->frames) != 0)
    return false;
  return true;
}

static int frame_cmp(const GramFrame *a, const GramFrame *b)
{
  if (a->rule != b->rule)
    return a->rule < b->rule ? -1 : 1;
  if (a->alt != b->alt)
    return a->alt < b->alt ? -1 : 1;
  if (a->elem != b->elem)
    return a->elem < b->elem ? -1 : 1;
  if (a->sub != b->sub)
    return a->sub < b->sub ? -1 : 1;
  if (a->count != b->count)
    return a->count < b->count ? -1 : 1;
  return 0;
}

static int stack_cmp_slice(const GramFrame *a, uint32_t na, const GramFrame *b, uint32_t nb)
{
  if (na != nb)
    return na < nb ? -1 : 1;
  for (uint32_t i = 0; i < na; i++)
  {
    const int c = frame_cmp(&a[i], &b[i]);
    if (c)
      return c;
  }
  return 0;
}

/* Insert stack into ss in canonical sorted order (deduplicated). Returns false on OOM. */
static bool ss_add_unique(GramStackSet *ss, const GramFrame *frames, uint32_t depth)
{
  if (depth == 0)
  {
    ss->can_stop = true;
    return true;
  }
  /* Binary search for exact insertion position in canonical sorted order */
  uint32_t lo = 0, hi = ss->n_stacks;
  while (lo < hi)
  {
    const uint32_t mid = lo + (hi - lo) / 2u;
    const uint32_t m_off = ss->off[mid];
    const uint32_t m_len = ss->off[mid + 1u] - m_off;
    const int c = stack_cmp_slice(ss->frames + m_off, m_len, frames, depth);
    if (c == 0)
      return true; /* duplicate */
    if (c < 0)
      lo = mid + 1u;
    else
      hi = mid;
  }
  if (ss->n_stacks >= GRAM_MAX_STACKS)
  {
    ss->overflowed = true;
    return true;
  }
  const uint32_t total = ss->off[ss->n_stacks];
  if (!ss_reserve(ss, total + depth))
    return false;
  const uint32_t ins_off = ss->off[lo];
  if (ins_off < total)
    memmove(ss->frames + ins_off + depth, ss->frames + ins_off, (total - ins_off) * sizeof *ss->frames);
  memcpy(ss->frames + ins_off, frames, depth * sizeof *ss->frames);
  for (uint32_t i = ss->n_stacks; i >= lo + 1u; i--)
    ss->off[i + 1u] = ss->off[i] + depth;
  ss->off[lo + 1u] = ins_off + depth;
  ss->n_stacks++;
  return true;
}

void gram_ss_rehash(GramStackSet *ss)
{
  uint64_t h = gram_fnv1a_init();
  const uint8_t flags = (uint8_t)((ss->can_stop ? 1u : 0u) | (ss->overflowed ? 2u : 0u));
  h = gram_fnv1a_update(h, &flags, 1);
  h = gram_fnv1a_update(h, &ss->n_stacks, sizeof ss->n_stacks);
  h = gram_fnv1a_update(h, ss->off, (size_t)(ss->n_stacks + 1u) * sizeof *ss->off);
  const uint32_t nf = ss->off[ss->n_stacks];
  if (nf)
    h = gram_fnv1a_update(h, ss->frames, nf * sizeof *ss->frames);
  ss->hash = h;
}

/* ---- CFG Left-Corner Expansion with Tail-Call Optimization ---- */

typedef struct WorkStack
{
  uint16_t depth;
  GramFrame f[GRAM_MAX_DEPTH];
} WorkStack;

static void ws_copy(WorkStack *dst, const WorkStack *src)
{
  dst->depth = src->depth;
  if (src->depth)
    memcpy(dst->f, src->f, (size_t)src->depth * sizeof *src->f);
}

/* Advance top of stack past completed frames; returns false if stack is empty (accepting) */
static bool advance_done_frames(const GrammarIr *ir, WorkStack *ws)
{
  while (ws->depth > 0)
  {
    GramFrame *top = &ws->f[ws->depth - 1u];
    const GramAlt *al = &ir->alts[top->alt];
    if (top->elem < al->n_elems)
      return true;
    ws->depth--;
    if (ws->depth > 0)
    {
      ws->f[ws->depth - 1u].elem++;
      ws->f[ws->depth - 1u].sub = 0;
      ws->f[ws->depth - 1u].count = 0;
    }
  }
  return false;
}

/* a run (star or span) at `top` can take a character, or the rest of one */
static bool takes_more(const GrammarIr *ir, GramElem e, GramFrame top)
{
  return e.kind != GRAM_SPAN || (top.sub >> 8) != 0 || ir->spans[e.a].max == GRAM_SPAN_UNBOUNDED ||
         top.count < ir->spans[e.a].max;
}

/* it can end here: between characters, and a span with its min taken */
static bool may_exit(const GrammarIr *ir, GramElem e, GramFrame top)
{
  if (e.kind == GRAM_UTF8_STAR)
    return top.sub == 0;
  return (top.sub >> 8) == 0 && (e.kind != GRAM_SPAN || top.count >= ir->spans[e.a].min);
}

/* Expand a worklist of stacks into canonical terminal-ready stacks in `out` */
static bool expand_into(const GrammarIr *ir, const WorkStack *seeds, uint32_t n_seeds, GramStackSet *out)
{
  enum
  {
    WORK_INIT = 4u,
    WORK_MAX = 4096u,
    MAX_STEPS = 16384u,
  };
  WorkStack local_work[WORK_INIT];
  WorkStack *work = local_work;
  uint32_t cap = WORK_INIT, sp = 0;
  bool heap_work = false;
  bool ok = true;

  for (uint32_t i = 0; i < n_seeds; i++)
  {
    if (sp == cap)
    {
      if (cap >= WORK_MAX)
      {
        out->overflowed = true;
        break;
      }
      const uint32_t nc = cap * 2u > WORK_MAX ? WORK_MAX : cap * 2u;
      WorkStack *nw = heap_work ? realloc(work, nc * sizeof *nw) : malloc(nc * sizeof *nw);
      if (!nw)
      {
        ok = false;
        break;
      }
      if (!heap_work)
        memcpy(nw, work, sp * sizeof *nw);
      work = nw;
      cap = nc;
      heap_work = true;
    }
    ws_copy(&work[sp++], &seeds[i]);
  }

  uint32_t steps = 0;
  while (ok && sp > 0 && !out->overflowed)
  {
    if (++steps > MAX_STEPS)
    {
      out->overflowed = true;
      break;
    }
    WorkStack cur;
    ws_copy(&cur, &work[--sp]);
    if (!advance_done_frames(ir, &cur))
    {
      out->can_stop = true;
      continue;
    }
    const GramFrame top = cur.f[cur.depth - 1u];
    const GramAlt *al = &ir->alts[top.alt];
    const GramElem e = ir->elems[al->elem_off + top.elem];

    if (e.kind == GRAM_RULE)
    {
      const GramRule *ru = &ir->rules[e.a];
      const bool tail = (top.elem + 1u == al->n_elems);
      const uint16_t next_depth = tail ? cur.depth : (uint16_t)(cur.depth + 1u);
      if (next_depth > GRAM_MAX_DEPTH)
      {
        out->overflowed = true;
        break;
      }
      for (uint32_t ai = 0; ai < ru->n_alts; ai++)
      {
        if (sp == cap)
        {
          if (cap >= WORK_MAX)
          {
            out->overflowed = true;
            break;
          }
          const uint32_t nc = cap * 2u > WORK_MAX ? WORK_MAX : cap * 2u;
          WorkStack *nw = heap_work ? realloc(work, nc * sizeof *nw) : malloc(nc * sizeof *nw);
          if (!nw)
          {
            ok = false;
            break;
          }
          if (!heap_work)
            memcpy(nw, work, sp * sizeof *nw);
          work = nw;
          cap = nc;
          heap_work = true;
        }
        WorkStack *child = &work[sp++];
        ws_copy(child, &cur);
        child->depth = next_depth;
        child->f[next_depth - 1u] = (GramFrame){(uint16_t)e.a, (uint16_t)(ru->alt_off + ai), 0, 0, 0};
      }
      continue;
    }

    if (e.kind == GRAM_UTF8_STAR || e.kind == GRAM_FORBID_STAR || e.kind == GRAM_SPAN)
    {
      /* Terminal-ready stay-in-loop branch */
      if (takes_more(ir, e, top) && !ss_add_unique(out, cur.f, cur.depth))
      {
        ok = false;
        break;
      }
      if (may_exit(ir, e, top))
      {
        if (sp == cap)
        {
          if (cap < WORK_MAX)
          {
            const uint32_t nc = cap * 2u > WORK_MAX ? WORK_MAX : cap * 2u;
            WorkStack *nw = heap_work ? realloc(work, nc * sizeof *nw) : malloc(nc * sizeof *nw);
            if (!nw)
            {
              ok = false;
              break;
            }
            if (!heap_work)
              memcpy(nw, work, sp * sizeof *nw);
            work = nw;
            cap = nc;
            heap_work = true;
          }
          else
          {
            out->overflowed = true;
            continue;
          }
        }
        WorkStack *exit_s = &work[sp++];
        ws_copy(exit_s, &cur);
        exit_s->f[exit_s->depth - 1u].elem++;
        exit_s->f[exit_s->depth - 1u].sub = 0;
        exit_s->f[exit_s->depth - 1u].count = 0;
      }
      continue;
    }

    /* All remaining kinds are terminal-ready: LIT, BYTE_CLASS, TOK, UTF8_CHAR, UNTIL_TOK */
    if (!ss_add_unique(out, cur.f, cur.depth))
    {
      ok = false;
      break;
    }
  }

  if (heap_work)
    free(work);
  if (ok)
    gram_ss_rehash(out);
  return ok;
}

bool gram_ss_init_root(const GrammarIr *ir, GramStackSet *out)
{
  gram_ss_clear(out);
  if (ir->mode != GRAM_MODE_CFG)
    return gram_ss_rehash(out), true;
  const GramRule *ru = &ir->rules[ir->root_rule];
  WorkStack *sp = malloc(ru->n_alts * sizeof *sp);
  if (!sp)
    return false;
  for (uint32_t i = 0; i < ru->n_alts; i++)
  {
    sp[i].depth = 1;
    sp[i].f[0] = (GramFrame){(uint16_t)ir->root_rule, (uint16_t)(ru->alt_off + i), 0, 0, 0};
  }
  const bool ok = expand_into(ir, sp, ru->n_alts, out);
  free(sp);
  return ok;
}

static bool span_step(const GrammarIr *ir, const GramSpan *sp, GramFrame *f, uint8_t byte)
{
  const int ns = gram_text_next(&ir->classes[sp->cls], (uint8_t)(f->sub >> 8), byte);
  if (ns < 0)
    return false;
  uint8_t k = 0;
  if (sp->forbid >= 0)
  {
    const GramForbid *fb = &ir->forbids[sp->forbid];
    k = gram_kmp_step(ir->bytes + fb->off, fb->len, fb->fail, (uint8_t)(f->sub & 0xFFu), byte);
    if (k >= fb->len)
      return false;
  }
  f->sub = (uint16_t)((uint16_t)ns << 8 | k);
  /* past its min an unbounded span's count tells nothing more: held there, its states stay few */
  if (ns == 0 && (sp->max != GRAM_SPAN_UNBOUNDED || f->count < sp->min))
    f->count++;
  return true;
}

bool gram_ss_step_byte(const GrammarIr *ir, const GramStackSet *in, uint8_t byte, GramStackSet *out)
{
  gram_ss_clear(out);
  if (in->n_stacks == 0)
    return gram_ss_rehash(out), true;

  WorkStack local_seeds[4];
  WorkStack *seeds = in->n_stacks <= 4u ? local_seeds : malloc(in->n_stacks * sizeof *seeds);
  if (!seeds)
    return false;
  uint32_t n_seeds = 0;
  const GramByteClass utf8_all = gram_text_any();

  for (uint32_t s = 0; s < in->n_stacks; s++)
  {
    const uint32_t off = in->off[s];
    const uint32_t depth = in->off[s + 1u] - off;
    const GramFrame *sf = in->frames + off;
    const GramFrame top = sf[depth - 1u];
    const GramAlt *al = &ir->alts[top.alt];
    const GramElem e = ir->elems[al->elem_off + top.elem];

    bool matched = false;
    GramFrame next_top = top;

    switch (e.kind)
    {
    case GRAM_LIT:
      if (top.sub < e.b && ir->bytes[e.a + top.sub] == byte)
      {
        matched = true;
        if ((uint32_t)top.sub + 1u == e.b)
          next_top.elem++, next_top.sub = 0;
        else
          next_top.sub++;
      }
      break;
    case GRAM_BYTE_CLASS:
      if (gram_class_has(&ir->classes[e.a], byte))
      {
        matched = true;
        next_top.elem++;
        next_top.sub = 0;
      }
      break;
    case GRAM_UTF8_CHAR:
    {
      const int nu = gram_text_next(&ir->classes[e.a], (uint8_t)top.sub, byte);
      if (nu >= 0)
      {
        matched = true;
        if (nu == 0)
          next_top.elem++, next_top.sub = 0;
        else
          next_top.sub = (uint16_t)nu;
      }
      break;
    }
    case GRAM_UTF8_STAR:
    {
      const int nu = gram_text_next(&ir->classes[e.a], (uint8_t)top.sub, byte);
      if (nu >= 0)
      {
        matched = true;
        next_top.sub = (uint16_t)nu; /* stays on GRAM_UTF8_STAR; expand() adds eps-exit when nu == 0 */
      }
      break;
    }
    case GRAM_FORBID_STAR:
    {
      const uint8_t u0 = (uint8_t)(top.sub >> 8);
      const uint8_t k0 = (uint8_t)(top.sub & 0xFFu);
      const int nu = gram_text_next(&utf8_all, u0, byte);
      if (nu >= 0)
      {
        const GramForbid *fb = &ir->forbids[e.a];
        const uint8_t nk = gram_kmp_step(ir->bytes + fb->off, fb->len, fb->fail, k0, byte);
        if (nk < fb->len)
        {
          matched = true;
          next_top.sub = (uint16_t)(((uint16_t)nu << 8) | nk);
        }
      }
      break;
    }
    case GRAM_SPAN:
      matched = span_step(ir, &ir->spans[e.a], &next_top, byte);
      break;
    case GRAM_TOK:
    case GRAM_UNTIL_TOK:
    default:
      break;
    }

    if (matched)
    {
      WorkStack *dst = &seeds[n_seeds++];
      dst->depth = (uint16_t)depth;
      memcpy(dst->f, sf, depth * sizeof *sf);
      dst->f[depth - 1u] = next_top;
    }
  }

  bool ok = true;
  if (n_seeds > 0)
    ok = expand_into(ir, seeds, n_seeds, out);
  else
    gram_ss_rehash(out);
  if (seeds != local_seeds)
    free(seeds);
  return ok;
}

bool gram_ss_step_tok(const GrammarIr *ir, const GramStackSet *in, int32_t tok_id, GramStackSet *out)
{
  gram_ss_clear(out);
  if (in->n_stacks == 0)
    return gram_ss_rehash(out), true;

  WorkStack local_seeds[4];
  WorkStack *seeds = in->n_stacks <= 4u ? local_seeds : malloc(in->n_stacks * sizeof *seeds);
  if (!seeds)
    return false;
  uint32_t n_seeds = 0;
  const bool is_stop = gram_ir_is_stop(ir, tok_id);
  const bool is_ban = gram_ir_is_ban_tok(ir, tok_id);

  for (uint32_t s = 0; s < in->n_stacks; s++)
  {
    const uint32_t off = in->off[s];
    const uint32_t depth = in->off[s + 1u] - off;
    const GramFrame *sf = in->frames + off;
    const GramFrame top = sf[depth - 1u];
    const GramAlt *al = &ir->alts[top.alt];
    const GramElem e = ir->elems[al->elem_off + top.elem];

    if (e.kind == GRAM_TOK && (int32_t)e.a == tok_id)
    {
      WorkStack *dst = &seeds[n_seeds++];
      dst->depth = (uint16_t)depth;
      memcpy(dst->f, sf, depth * sizeof *sf);
      dst->f[depth - 1u].elem++;
      dst->f[depth - 1u].sub = 0;
    }
    else if (e.kind == GRAM_UNTIL_TOK && ((int32_t)e.a == tok_id || (!is_stop && !is_ban)))
    {
      WorkStack *dst = &seeds[n_seeds++];
      dst->depth = (uint16_t)depth;
      memcpy(dst->f, sf, depth * sizeof *sf);
      if ((int32_t)e.a == tok_id)
        dst->f[depth - 1u].elem++, dst->f[depth - 1u].sub = 0;
    }
  }

  bool ok = true;
  if (n_seeds > 0)
    ok = expand_into(ir, seeds, n_seeds, out);
  else
    gram_ss_rehash(out);
  if (seeds != local_seeds)
    free(seeds);
  return ok;
}

bool gram_ss_merge(GramStackSet *dst, const GramStackSet *src)
{
  if (src->can_stop)
    dst->can_stop = true;
  if (src->overflowed)
    dst->overflowed = true;
  for (uint32_t s = 0; s < src->n_stacks; s++)
  {
    const uint32_t off = src->off[s];
    const uint32_t depth = src->off[s + 1u] - off;
    if (!ss_add_unique(dst, src->frames + off, depth))
      return false;
  }
  gram_ss_rehash(dst);
  return true;
}

/* Classify whether a GRAM_UTF8_STAR class covers one of the VocabTrie precomputed fast-accept bitsets */
static uint8_t classify_utf8_star(const GramByteClass *c)
{
  if (!gram_class_has(c, 128u))
    return 0;
  /* Check bs_all_utf8: all 0x00..0x7F set */
  if (c->bits[0] == ~UINT64_C(0) && c->bits[1] == ~UINT64_C(0))
    return 1;
  /* Check bs_no_lt: all 0x00..0x7F except '<' (0x3C) set */
  const uint64_t no_lt_lo = ~UINT64_C(0) & ~(UINT64_C(1) << 0x3Cu);
  if ((c->bits[0] & no_lt_lo) == no_lt_lo && c->bits[1] == ~UINT64_C(0))
    return 2;
  /* Check bs_json_str: all 0x20..0x7F except '"' (0x22) and '\\' (0x5C) set */
  const uint64_t json_lo = (~UINT64_C(0) << 0x20u) & ~(UINT64_C(1) << 0x22u);
  const uint64_t json_hi = ~UINT64_C(0) & ~(UINT64_C(1) << (0x5Cu - 64u));
  if ((c->bits[0] & json_lo) == json_lo && (c->bits[1] & json_hi) == json_hi)
    return 3;
  return 0;
}

static bool fast_bytes_overlap(uint8_t fk, const GramByteClass *other)
{
  uint64_t lo = ~UINT64_C(0), hi = ~UINT64_C(0);
  if (fk == 2)
    lo &= ~(UINT64_C(1) << 0x3Cu);
  else if (fk == 3)
  {
    lo &= (~UINT64_C(0) << 0x20u) & ~(UINT64_C(1) << 0x22u);
    hi &= ~(UINT64_C(1) << (0x5Cu - 64u));
  }
  const uint64_t utf8_hi = ((UINT64_C(1) << (0xF4u - 192u + 1u)) - 1u) & ~((UINT64_C(1) << (0xC2u - 192u)) - 1u);
  return ((other->bits[0] & lo) | (other->bits[1] & hi) | (other->bits[3] & utf8_hi)) != 0;
}

void gram_ss_first_bytes(const GrammarIr *ir, const GramStackSet *ss, GramByteClass *out_bytes,
                         bool *out_has_until_tok, uint8_t *out_fast_kind)
{
  gram_class_clear(out_bytes);
  if (out_has_until_tok)
    *out_has_until_tok = false;
  uint8_t fast = 0; /* lower nonzero = stronger (1=all_utf8, 2=no_lt, 3=json_str) */
  int32_t fast_idx = -1;
  uint32_t n_fast_stacks = 0;
  const GramByteClass utf8_all = gram_text_any();

  for (uint32_t s = 0; s < ss->n_stacks; s++)
  {
    const uint32_t off = ss->off[s];
    const uint32_t depth = ss->off[s + 1u] - off;
    const GramFrame top = ss->frames[off + depth - 1u];
    const GramAlt *al = &ir->alts[top.alt];
    const GramElem e = ir->elems[al->elem_off + top.elem];

    switch (e.kind)
    {
    case GRAM_LIT:
      if (top.sub < e.b)
        gram_class_set(out_bytes, ir->bytes[e.a + top.sub]);
      break;
    case GRAM_BYTE_CLASS:
      for (int k = 0; k < 4; k++)
        out_bytes->bits[k] |= ir->classes[e.a].bits[k];
      break;
    case GRAM_UTF8_CHAR:
      gram_text_bytes(&ir->classes[e.a], (uint8_t)top.sub, out_bytes);
      break;
    case GRAM_UTF8_STAR:
      gram_text_bytes(&ir->classes[e.a], (uint8_t)top.sub, out_bytes);
      if (top.sub == 0)
      {
        const uint8_t fk = classify_utf8_star(&ir->classes[e.a]);
        if (fk != 0)
        {
          n_fast_stacks++;
          if (fast == 0 || fk < fast)
            fast = fk, fast_idx = (int32_t)s;
        }
      }
      break;
    case GRAM_FORBID_STAR:
    {
      const uint8_t u0 = (uint8_t)(top.sub >> 8);
      const uint8_t k0 = (uint8_t)(top.sub & 0xFFu);
      gram_text_bytes(&utf8_all, u0, out_bytes);
      if (u0 == 0 && k0 == 0)
      {
        const GramForbid *fb = &ir->forbids[e.a];
        if (ir->bytes[fb->off] == '<')
        {
          n_fast_stacks++;
          if (fast == 0 || 2 < fast)
            fast = 2, fast_idx = (int32_t)s; /* bs_no_lt */
        }
      }
      break;
    }
    case GRAM_SPAN:
      gram_text_bytes(&ir->classes[ir->spans[e.a].cls], (uint8_t)(top.sub >> 8), out_bytes);
      break;
    case GRAM_UNTIL_TOK:
      if (out_has_until_tok)
        *out_has_until_tok = true;
      break;
    case GRAM_TOK:
    default:
      break;
    }
  }
  /* A fast-accept bitset is exact only if no sibling stack can step on any fast-accepted byte. */
  if (out_fast_kind && fast != 0 && ss->n_stacks > 1u)
  {
    if (n_fast_stacks > 1u)
      fast = 0;
    else
    {
      GramByteClass other;
      gram_class_clear(&other);
      for (uint32_t s = 0; s < ss->n_stacks; s++)
      {
        if ((int32_t)s == fast_idx)
          continue;
        const uint32_t off = ss->off[s];
        const uint32_t depth = ss->off[s + 1u] - off;
        const GramFrame top = ss->frames[off + depth - 1u];
        const GramAlt *al = &ir->alts[top.alt];
        const GramElem e = ir->elems[al->elem_off + top.elem];
        if (e.kind == GRAM_LIT && top.sub < e.b)
          gram_class_set(&other, ir->bytes[e.a + top.sub]);
        else if (e.kind == GRAM_BYTE_CLASS)
          for (int k = 0; k < 4; k++)
            other.bits[k] |= ir->classes[e.a].bits[k];
        else if (e.kind == GRAM_UTF8_CHAR || e.kind == GRAM_UTF8_STAR)
          gram_text_bytes(&ir->classes[e.a], (uint8_t)top.sub, &other);
        else if (e.kind == GRAM_FORBID_STAR)
          gram_text_bytes(&utf8_all, (uint8_t)(top.sub >> 8), &other);
        else if (e.kind == GRAM_SPAN)
          gram_text_bytes(&ir->classes[ir->spans[e.a].cls], (uint8_t)(top.sub >> 8), &other);
        else if (e.kind == GRAM_TOK || e.kind == GRAM_UNTIL_TOK)
        {
          fast = 0;
          break;
        }
      }
      if (fast && fast_bytes_overlap(fast, &other))
        fast = 0;
    }
  }
  if (out_fast_kind)
    *out_fast_kind = fast;
}

bool gram_ss_has_direct_toks(const GrammarIr *ir, const GramStackSet *ss, int32_t vocab, uint32_t *allow_mask)
{
  bool any = false;
  for (uint32_t s = 0; s < ss->n_stacks; s++)
  {
    const uint32_t off = ss->off[s];
    const uint32_t depth = ss->off[s + 1u] - off;
    const GramFrame top = ss->frames[off + depth - 1u];
    const GramAlt *al = &ir->alts[top.alt];
    const GramElem e = ir->elems[al->elem_off + top.elem];
    if (e.kind == GRAM_TOK)
    {
      const int32_t tid = (int32_t)e.a;
      if (tid >= 0 && tid < vocab)
      {
        allow_mask[(uint32_t)tid >> 5] |= UINT32_C(1) << ((uint32_t)tid & 31u);
        any = true;
      }
    }
  }
  return any;
}

/* a character no TF_* flags: a plain token is made of these */
static bool plain_first(const GramByteClass *bytes)
{
  GramByteClass c = *bytes;
  c.bits[0] &= ~UINT64_C(0) << 0x20u;
  gram_class_clr(&c, '"'), gram_class_clr(&c, '\\'), gram_class_clr(&c, '<');
  return c.bits[0] || c.bits[1] || c.bits[2] || c.bits[3];
}

static bool span_takes_plain(const GrammarIr *ir, const GramSpan *sp, GramFrame top)
{
  if (top.sub != 0)
    return false;
  if (sp->forbid >= 0)
  {
    GramByteClass first;
    gram_class_clear(&first), gram_class_set(&first, ir->bytes[ir->forbids[sp->forbid].off]);
    if (plain_first(&first))
      return false;
  }
  GramByteClass plain, *c = &ir->classes[sp->cls];
  gram_class_clear(&plain), gram_class_set_range(&plain, 0x20u, 0x7Fu), gram_class_set(&plain, GRAM_CLASS_NON_ASCII);
  gram_class_clr(&plain, '"'), gram_class_clr(&plain, '\\'), gram_class_clr(&plain, '<');
  for (int k = 0; k < 4; k++)
    if (plain.bits[k] & ~c->bits[k])
      return false;
  return true;
}

bool gram_ss_plain_room(const GrammarIr *ir, const GramStackSet *ss, uint32_t *room)
{
  uint32_t most = 0, n_spans = 0;
  GramStackSet one = {0}, after = {0};
  bool ok = !ss->overflowed;
  for (uint32_t s = 0; ok && s < ss->n_stacks; s++)
  {
    const GramFrame *f = ss->frames + ss->off[s];
    const uint32_t depth = ss->off[s + 1u] - ss->off[s];
    const GramFrame top = f[depth - 1u];
    const GramElem e = ir->elems[ir->alts[top.alt].elem_off + top.elem];
    if (e.kind == GRAM_SPAN && span_takes_plain(ir, &ir->spans[e.a], top))
    {
      const GramSpan *sp = &ir->spans[e.a];
      const uint32_t left = sp->max == GRAM_SPAN_UNBOUNDED ? UINT32_MAX : sp->max - top.count;
      most = left > most ? left : most;
      n_spans++;
    }
    else if (e.kind == GRAM_TOK || e.kind == GRAM_UNTIL_TOK)
      ok = false;
    else
    {
      GramByteClass first;
      bool until = false;
      gram_ss_clear(&one);
      ok = ss_add_unique(&one, f, depth);
      gram_ss_first_bytes(ir, &one, &first, &until, NULL);
      ok = ok && !until && !plain_first(&first);
    }
  }
  if (ok && n_spans > 0)
  {
    WorkStack single_ws;
    WorkStack *ws = n_spans == 1u ? &single_ws : malloc(n_spans * sizeof *ws);
    if (!ws)
      ok = false;
    else
    {
      uint32_t wi = 0;
      for (uint32_t s = 0; s < ss->n_stacks; s++)
      {
        const GramFrame *f = ss->frames + ss->off[s];
        const uint32_t depth = ss->off[s + 1u] - ss->off[s];
        const GramFrame top = f[depth - 1u];
        const GramElem e = ir->elems[ir->alts[top.alt].elem_off + top.elem];
        if (e.kind != GRAM_SPAN || !span_takes_plain(ir, &ir->spans[e.a], top))
          continue;
        ws[wi].depth = (uint16_t)depth;
        memcpy(ws[wi].f, f, depth * sizeof *f);
        ws[wi].f[depth - 1u].elem++, ws[wi].f[depth - 1u].count = 0;
        wi++;
      }
      gram_ss_clear(&after);
      ok = expand_into(ir, ws, wi, &after) && !after.overflowed && (after.n_stacks > 0 || after.can_stop) &&
           n_spans + after.n_stacks <= GRAM_MAX_STACKS;
      if (ok)
      {
        GramByteClass first;
        bool until = false;
        gram_ss_first_bytes(ir, &after, &first, &until, NULL);
        ok = !until && !plain_first(&first);
      }
      if (ws != &single_ws)
        free(ws);
    }
  }
  gram_ss_free(&one), gram_ss_free(&after);
  *room = most;
  return ok && most > 0;
}
