/* GrammarIr builder, left-recursion validator, and KMP setup (grammar.h) */
#include "grammar_impl.h"

#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static _Atomic uint64_t g_next_ir_uid = 1;

/* ---- Compact RFC 6234 SHA-256 (zero external deps, deterministic IR digest) ---- */

typedef struct Sha256
{
  uint32_t h[8];
  uint64_t bits;
  uint8_t buf[64];
  size_t len;
} Sha256;

static uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static void sha256_block(Sha256 *s, const uint8_t b[64])
{
  static const uint32_t K[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
  uint32_t w[64];
  for (int i = 0; i < 16; i++)
    w[i] = ((uint32_t)b[i * 4] << 24) | ((uint32_t)b[i * 4 + 1] << 16) | ((uint32_t)b[i * 4 + 2] << 8) | b[i * 4 + 3];
  for (int i = 16; i < 64; i++)
  {
    const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
    const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = s->h[0], c0 = s->h[1], c = s->h[2], d = s->h[3], e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
  for (int i = 0; i < 64; i++)
  {
    const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
    const uint32_t ch = (e & f) ^ ((~e) & g);
    const uint32_t t1 = h + S1 + ch + K[i] + w[i];
    const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
    const uint32_t maj = (a & c0) ^ (a & c) ^ (c0 & c);
    const uint32_t t2 = S0 + maj;
    h = g, g = f, f = e, e = d + t1, d = c, c = c0, c0 = a, a = t1 + t2;
  }
  s->h[0] += a, s->h[1] += c0, s->h[2] += c, s->h[3] += d;
  s->h[4] += e, s->h[5] += f, s->h[6] += g, s->h[7] += h;
}

static void sha256_init(Sha256 *s)
{
  *s = (Sha256){.h = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu,
                      0x5be0cd19u}};
}

static void sha256_update(Sha256 *s, const void *data, size_t len)
{
  const uint8_t *p = (const uint8_t *)data;
  s->bits += (uint64_t)len * 8u;
  while (len > 0)
  {
    const size_t take = 64u - s->len < len ? 64u - s->len : len;
    memcpy(s->buf + s->len, p, take);
    s->len += take, p += take, len -= take;
    if (s->len == 64u)
      sha256_block(s, s->buf), s->len = 0;
  }
}

static void sha256_u32(Sha256 *s, uint32_t v)
{
  const uint8_t b[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
  sha256_update(s, b, 4);
}

static void sha256_u64(Sha256 *s, uint64_t v)
{
  sha256_u32(s, (uint32_t)v);
  sha256_u32(s, (uint32_t)(v >> 32));
}

static void sha256_final(Sha256 *s, uint8_t out[32])
{
  s->buf[s->len++] = 0x80u;
  if (s->len > 56u)
  {
    memset(s->buf + s->len, 0, 64u - s->len);
    sha256_block(s, s->buf);
    s->len = 0;
  }
  memset(s->buf + s->len, 0, 56u - s->len);
  for (int i = 0; i < 8; i++)
    s->buf[56 + i] = (uint8_t)(s->bits >> (56 - i * 8));
  sha256_block(s, s->buf);
  for (int i = 0; i < 8; i++)
  {
    out[i * 4] = (uint8_t)(s->h[i] >> 24);
    out[i * 4 + 1] = (uint8_t)(s->h[i] >> 16);
    out[i * 4 + 2] = (uint8_t)(s->h[i] >> 8);
    out[i * 4 + 3] = (uint8_t)s->h[i];
  }
}

/* ---- FNV-1a & KMP helpers ---- */

uint64_t gram_fnv1a_init(void) { return UINT64_C(14695981039346656037); }

uint64_t gram_fnv1a_update(uint64_t h, const void *data, size_t len)
{
  const uint8_t *p = (const uint8_t *)data;
  for (size_t i = 0; i < len; i++)
    h = (h ^ (uint64_t)p[i]) * UINT64_C(1099511628211);
  return h;
}

void gram_kmp_build(const uint8_t *pat, uint32_t len, uint8_t *fail)
{
  if (!len)
    return;
  fail[0] = 0;
  uint8_t k = 0;
  for (uint32_t i = 1; i < len; i++)
  {
    while (k > 0 && pat[i] != pat[k])
      k = fail[k - 1];
    if (pat[i] == pat[k])
      k++;
    fail[i] = k;
  }
}

uint8_t gram_kmp_step(const uint8_t *pat, uint32_t len, const uint8_t *fail, uint8_t state, uint8_t byte)
{
  uint8_t k = state;
  while (k > 0 && (k >= len || pat[k] != byte))
    k = fail[k - 1];
  if (k < len && pat[k] == byte)
    k++;
  return k;
}

bool gram_ir_is_stop(const GrammarIr *ir, int32_t tok_id)
{
  for (uint32_t i = 0; i < ir->n_stops; i++)
    if (ir->stop_tokens[i] == tok_id)
      return true;
  return false;
}

bool gram_ir_is_ban_tok(const GrammarIr *ir, int32_t tok_id)
{
  for (uint32_t i = 0; i < ir->n_bans; i++)
    if (ir->ban_tokens[i] == tok_id)
      return true;
  return false;
}

void gram_ir_finalize_runtime(GrammarIr *ir)
{
  for (uint32_t i = 0; i < ir->n_forbids; i++)
  {
    memset(ir->forbids[i].fail, 0, sizeof ir->forbids[i].fail);
    if (ir->forbids[i].len > 0 && ir->forbids[i].len <= GRAM_MAX_FORBID_LEN &&
        ir->forbids[i].off <= ir->n_bytes && ir->forbids[i].len <= ir->n_bytes - ir->forbids[i].off)
      gram_kmp_build(ir->bytes + ir->forbids[i].off, ir->forbids[i].len, ir->forbids[i].fail);
  }
  Sha256 sh;
  sha256_init(&sh);
  const uint8_t hdr[4] = {ir->mode, ir->trig_kind, ir->trig_ban_stops ? 1 : 0, 0};
  sha256_update(&sh, hdr, sizeof hdr);
  sha256_u32(&sh, ir->root_rule);
  sha256_u32(&sh, ir->n_trig);
  for (uint32_t i = 0; i < ir->n_trig; i++)
    sha256_u32(&sh, (uint32_t)ir->trig_toks[i]);
  sha256_u32(&sh, ir->n_stops);
  for (uint32_t i = 0; i < ir->n_stops; i++)
    sha256_u32(&sh, (uint32_t)ir->stop_tokens[i]);
  sha256_u32(&sh, ir->n_bans);
  for (uint32_t i = 0; i < ir->n_bans; i++)
    sha256_u32(&sh, (uint32_t)ir->ban_tokens[i]);
  sha256_u32(&sh, ir->n_rules);
  for (uint32_t i = 0; i < ir->n_rules; i++)
    sha256_u32(&sh, ir->rules[i].alt_off), sha256_u32(&sh, ir->rules[i].n_alts);
  sha256_u32(&sh, ir->n_alts);
  for (uint32_t i = 0; i < ir->n_alts; i++)
    sha256_u32(&sh, ir->alts[i].elem_off), sha256_u32(&sh, ir->alts[i].n_elems);
  sha256_u32(&sh, ir->n_elems);
  for (uint32_t i = 0; i < ir->n_elems; i++)
    sha256_u32(&sh, ir->elems[i].kind), sha256_u32(&sh, ir->elems[i].a), sha256_u32(&sh, ir->elems[i].b);
  sha256_u32(&sh, ir->n_bytes);
  if (ir->n_bytes)
    sha256_update(&sh, ir->bytes, ir->n_bytes);
  sha256_u32(&sh, ir->n_classes);
  for (uint32_t i = 0; i < ir->n_classes; i++)
    for (int k = 0; k < 4; k++)
      sha256_u64(&sh, ir->classes[i].bits[k]);
  sha256_u32(&sh, ir->n_forbids);
  for (uint32_t i = 0; i < ir->n_forbids; i++)
    sha256_u32(&sh, ir->forbids[i].off), sha256_u32(&sh, ir->forbids[i].len);
  sha256_u32(&sh, ir->n_spans);
  for (uint32_t i = 0; i < ir->n_spans; i++)
  {
    sha256_u32(&sh, ir->spans[i].cls);
    sha256_u32(&sh, (uint32_t)ir->spans[i].forbid);
    sha256_u32(&sh, ir->spans[i].min);
    sha256_u32(&sh, ir->spans[i].max);
  }
  sha256_final(&sh, ir->digest);
  uint64_t h = 0;
  for (int i = 0; i < 8; i++)
    h |= (uint64_t)ir->digest[i] << (i * 8);
  ir->hash = h;
  ir->uid = atomic_fetch_add_explicit(&g_next_ir_uid, 1, memory_order_relaxed);
}

uint64_t grammar_ir_hash(const GrammarIr *ir) { return ir ? ir->hash : 0; }

void grammar_ir_destroy(GrammarIr *ir)
{
  if (!ir)
    return;
  free(ir->rules);
  free(ir->alts);
  free(ir->elems);
  free(ir->bytes);
  free(ir->classes);
  free(ir->forbids);
  free(ir->spans);
  free(ir);
}

/* ---- Validator (bounds + left-corner cycle check) ---- */

static bool valid_tok_id(int32_t id, int32_t vocab) { return id >= 0 && (vocab <= 0 || id < vocab); }

static bool elem_nullable(const GrammarIr *ir, GramElem e, const uint8_t *nullable)
{
  return e.kind == GRAM_UTF8_STAR || e.kind == GRAM_FORBID_STAR || (e.kind == GRAM_SPAN && ir->spans[e.a].min == 0) ||
         (e.kind == GRAM_RULE && nullable[e.a]);
}

/* saturating just past the cap: a cap's worth of alternatives nested would overflow */
static uint32_t add_open(uint32_t a, uint32_t b) { return a + b > GRAM_MAX_STACKS ? GRAM_MAX_STACKS + 1u : a + b; }

/* the parser stacks alt opens from its element `from` on */
static uint32_t alt_open(const GrammarIr *ir, const GramAlt *al, uint32_t from, const uint8_t *nullable,
                         const uint32_t *open)
{
  uint32_t n = 0;
  for (uint32_t i = from; i < al->n_elems; i++)
  {
    const GramElem e = ir->elems[al->elem_off + i];
    n = add_open(n, e.kind == GRAM_RULE ? open[e.a] : 1u);
    if (!elem_nullable(ir, e, nullable))
      break;
  }
  return n;
}

bool grammar_ir_validate(const GrammarIr *ir, int32_t vocab, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!ir)
    return osmos_fail(err, "grammar: null IR"), false;
  if (ir->mode != GRAM_MODE_CFG && ir->mode != GRAM_MODE_BAN)
    return osmos_fail(err, "grammar: unknown mode %u", ir->mode), false;
  if (ir->trig_kind != GRAM_TRIG_IMMEDIATE && ir->trig_kind != GRAM_TRIG_AFTER_SEQ)
    return osmos_fail(err, "grammar: unknown trigger kind %u", ir->trig_kind), false;
  if (ir->n_trig > GRAM_MAX_TRIG_SEQS || ir->n_stops > GRAM_MAX_STOPS || ir->n_bans > GRAM_MAX_BANS ||
      ir->n_rules > GRAM_MAX_RULES || ir->n_alts > GRAM_MAX_ALTS || ir->n_elems > GRAM_MAX_ELEMS ||
      ir->n_bytes > GRAM_MAX_BYTES || ir->n_classes > GRAM_MAX_CLASSES || ir->n_forbids > GRAM_MAX_FORBIDS ||
      ir->n_spans > GRAM_MAX_SPANS)
    return osmos_fail(err, "grammar: IR exceeds safety limits"), false;

  if (ir->trig_kind == GRAM_TRIG_AFTER_SEQ && ir->n_trig == 0)
    return osmos_fail(err, "grammar: trigger sequence is empty"), false;
  for (uint32_t i = 0; i < ir->n_trig; i++)
    if (!valid_tok_id(ir->trig_toks[i], vocab))
      return osmos_fail(err, "grammar: trigger token %d out of range", ir->trig_toks[i]), false;
  for (uint32_t i = 0; i < ir->n_stops; i++)
    if (!valid_tok_id(ir->stop_tokens[i], vocab))
      return osmos_fail(err, "grammar: stop token %d out of range", ir->stop_tokens[i]), false;
  for (uint32_t i = 0; i < ir->n_bans; i++)
    if (!valid_tok_id(ir->ban_tokens[i], vocab))
      return osmos_fail(err, "grammar: ban token %d out of range", ir->ban_tokens[i]), false;

  for (uint32_t i = 0; i < ir->n_forbids; i++)
  {
    const uint32_t off = ir->forbids[i].off, len = ir->forbids[i].len;
    if (len == 0 || len > GRAM_MAX_FORBID_LEN || off > ir->n_bytes || len > ir->n_bytes - off)
      return osmos_fail(err, "grammar: invalid forbid string %u", i), false;
  }

  for (uint32_t i = 0; i < ir->n_spans; i++)
  {
    const GramSpan *s = &ir->spans[i];
    if (s->cls >= ir->n_classes || s->forbid < -1 || (s->forbid >= 0 && (uint32_t)s->forbid >= ir->n_forbids) ||
        s->max == 0 || s->max > GRAM_SPAN_UNBOUNDED || s->min > s->max || s->min >= GRAM_SPAN_UNBOUNDED)
      return osmos_fail(err, "grammar: invalid span %u", i), false;
  }

  if (ir->mode == GRAM_MODE_BAN)
  {
    if (ir->n_rules || ir->n_alts || ir->n_elems)
      return osmos_fail(err, "grammar: BAN mode IR must not contain CFG rules"), false;
    return true;
  }

  if (ir->n_rules == 0 || ir->root_rule >= ir->n_rules)
    return osmos_fail(err, "grammar: invalid root rule %u (n_rules=%u)", ir->root_rule, ir->n_rules), false;

  uint32_t alt_cursor = 0;
  for (uint32_t r = 0; r < ir->n_rules; r++)
  {
    const GramRule *ru = &ir->rules[r];
    if (ru->n_alts == 0 || ru->alt_off != alt_cursor || ru->n_alts > ir->n_alts - alt_cursor)
      return osmos_fail(err, "grammar: invalid rule %u alternatives", r), false;
    alt_cursor += ru->n_alts;
  }
  if (alt_cursor != ir->n_alts)
    return osmos_fail(err, "grammar: unreferenced alternatives in IR"), false;
  uint32_t elem_cursor = 0;
  for (uint32_t a = 0; a < ir->n_alts; a++)
  {
    const GramAlt *al = &ir->alts[a];
    if (al->elem_off != elem_cursor || al->n_elems > ir->n_elems - elem_cursor || al->n_elems > 65535u)
      return osmos_fail(err, "grammar: invalid alt %u elements", a), false;
    elem_cursor += al->n_elems;
  }
  if (elem_cursor != ir->n_elems)
    return osmos_fail(err, "grammar: unreferenced elements in IR"), false;
  for (uint32_t i = 0; i < ir->n_elems; i++)
  {
    const GramElem e = ir->elems[i];
    if (e.kind != GRAM_LIT && e.b != 0)
      return osmos_fail(err, "grammar: non-zero reserved field on elem %u", i), false;
    switch (e.kind)
    {
    case GRAM_LIT:
      if (e.b == 0 || e.a > ir->n_bytes || e.b > ir->n_bytes - e.a)
        return osmos_fail(err, "grammar: invalid literal at elem %u", i), false;
      break;
    case GRAM_BYTE_CLASS:
    case GRAM_UTF8_STAR:
    case GRAM_UTF8_CHAR:
      if (e.a >= ir->n_classes)
        return osmos_fail(err, "grammar: class index %u out of range", e.a), false;
      if (e.kind != GRAM_BYTE_CLASS && gram_class_has(&ir->classes[e.a], GRAM_CLASS_JSON_ESC))
        return osmos_fail(err, "grammar: JSON escape class bit is valid on spans only"), false;
      break;
    case GRAM_RULE:
      if (e.a >= ir->n_rules)
        return osmos_fail(err, "grammar: rule index %u out of range", e.a), false;
      break;
    case GRAM_TOK:
    case GRAM_UNTIL_TOK:
      if (!valid_tok_id((int32_t)e.a, vocab))
        return osmos_fail(err, "grammar: token id %u out of range", e.a), false;
      if (e.kind == GRAM_UNTIL_TOK && gram_ir_is_stop(ir, (int32_t)e.a))
        return osmos_fail(err, "grammar: GRAM_UNTIL_TOK target %u cannot be a stop token", e.a), false;
      break;
    case GRAM_FORBID_STAR:
      if (e.a >= ir->n_forbids)
        return osmos_fail(err, "grammar: forbid index %u out of range", e.a), false;
      break;
    case GRAM_SPAN:
      if (e.a >= ir->n_spans)
        return osmos_fail(err, "grammar: span index %u out of range", e.a), false;
      break;
    default:
      return osmos_fail(err, "grammar: unknown element kind %u", e.kind), false;
    }
  }

  /* 1. Compute nullable[0..n_rules-1] in O(R + A + E) time via reverse-dependency worklist */
  uint8_t *nullable = calloc(ir->n_rules, 1);
  uint8_t *color = calloc(ir->n_rules, 1);
  typedef struct DfsItem
  {
    uint32_t rule;
    uint32_t alt_i;
    uint32_t elem_i;
  } DfsItem;
  DfsItem *stk = malloc(ir->n_rules * sizeof *stk);
  uint32_t *open = calloc(ir->n_rules, sizeof *open);
  uint32_t *alt_owner = malloc((ir->n_alts ? ir->n_alts : 1u) * sizeof *alt_owner);
  uint32_t *alt_rem = calloc(ir->n_alts ? ir->n_alts : 1u, sizeof *alt_rem);
  uint32_t *deg = calloc(ir->n_rules + 1u, sizeof *deg);
  uint32_t *queue = malloc(ir->n_rules * sizeof *queue);
  if (!nullable || !color || !stk || !open || !alt_owner || !alt_rem || !deg || !queue)
  {
    free(nullable), free(color), free(stk), free(open), free(alt_owner), free(alt_rem), free(deg), free(queue);
    return osmos_fail(err, "grammar: out of memory"), false;
  }

  uint32_t total_deps = 0, qh = 0, qt = 0;
  for (uint32_t r = 0; r < ir->n_rules; r++)
  {
    const GramRule *ru = &ir->rules[r];
    for (uint32_t ai = 0; ai < ru->n_alts; ai++)
    {
      const uint32_t a_id = ru->alt_off + ai;
      alt_owner[a_id] = r;
      const GramAlt *al = &ir->alts[a_id];
      bool blocked = false;
      uint32_t rem = 0;
      for (uint32_t ei = 0; ei < al->n_elems; ei++)
      {
        const GramElem e = ir->elems[al->elem_off + ei];
        if (e.kind == GRAM_RULE)
          rem++;
        else if (!elem_nullable(ir, e, nullable))
        {
          blocked = true;
          break;
        }
      }
      if (blocked)
        alt_rem[a_id] = UINT32_MAX;
      else
      {
        alt_rem[a_id] = rem;
        for (uint32_t ei = 0; ei < al->n_elems; ei++)
        {
          const GramElem e = ir->elems[al->elem_off + ei];
          if (e.kind == GRAM_RULE)
            deg[e.a + 1u]++, total_deps++;
        }
        if (rem == 0 && !nullable[r])
          nullable[r] = 1, queue[qt++] = r;
      }
    }
  }
  uint32_t *rev_alts = malloc((total_deps ? total_deps : 1u) * sizeof *rev_alts);
  uint32_t *cur_off = calloc(ir->n_rules, sizeof *cur_off);
  if (!rev_alts || !cur_off)
  {
    free(nullable), free(color), free(stk), free(open), free(alt_owner), free(alt_rem), free(deg), free(queue),
        free(rev_alts), free(cur_off);
    return osmos_fail(err, "grammar: out of memory"), false;
  }
  for (uint32_t r = 0; r < ir->n_rules; r++)
    deg[r + 1u] += deg[r];
  memcpy(cur_off, deg, ir->n_rules * sizeof *cur_off);
  for (uint32_t r = 0; r < ir->n_rules; r++)
  {
    const GramRule *ru = &ir->rules[r];
    for (uint32_t ai = 0; ai < ru->n_alts; ai++)
    {
      const uint32_t a_id = ru->alt_off + ai;
      if (alt_rem[a_id] == UINT32_MAX)
        continue;
      const GramAlt *al = &ir->alts[a_id];
      for (uint32_t ei = 0; ei < al->n_elems; ei++)
      {
        const GramElem e = ir->elems[al->elem_off + ei];
        if (e.kind == GRAM_RULE)
          rev_alts[cur_off[e.a]++] = a_id;
      }
    }
  }
  while (qh < qt)
  {
    const uint32_t r = queue[qh++];
    for (uint32_t p = deg[r]; p < deg[r + 1u]; p++)
    {
      const uint32_t a_id = rev_alts[p];
      if (alt_rem[a_id] > 0 && alt_rem[a_id] != UINT32_MAX && --alt_rem[a_id] == 0)
      {
        const uint32_t own = alt_owner[a_id];
        if (!nullable[own])
          nullable[own] = 1, queue[qt++] = own;
      }
    }
  }
  free(alt_owner), free(alt_rem), free(deg), free(queue), free(rev_alts), free(cur_off);

  /* 2. Iterative 3-color DFS over left-corner edges (detects direct & indirect left recursion and epsilon cycles) */
  bool cycle = false;
  for (uint32_t start = 0; start < ir->n_rules && !cycle; start++)
  {
    if (color[start] != 0)
      continue;
    uint32_t sp = 0;
    color[start] = 1;
    stk[sp++] = (DfsItem){start, 0, 0};
    while (sp > 0 && !cycle)
    {
      DfsItem *top = &stk[sp - 1];
      const GramRule *ru = &ir->rules[top->rule];
      bool pushed = false;
      while (top->alt_i < ru->n_alts)
      {
        const GramAlt *al = &ir->alts[ru->alt_off + top->alt_i];
        if (top->elem_i >= al->n_elems)
        {
          top->alt_i++;
          top->elem_i = 0;
          continue;
        }
        const GramElem e = ir->elems[al->elem_off + top->elem_i];
        top->elem_i++;
        if (e.kind == GRAM_RULE)
        {
          const uint32_t dst = e.a;
          const bool dst_null = nullable[dst] != 0;
          if (!dst_null)
          {
            /* after handling dst, no further elements in this alt are left-corner reachable */
            top->alt_i++;
            top->elem_i = 0;
          }
          if (color[dst] == 1)
          {
            cycle = true;
            break;
          }
          if (color[dst] == 0)
          {
            color[dst] = 1;
            stk[sp++] = (DfsItem){dst, 0, 0};
            pushed = true;
            break;
          }
        }
        else if (!elem_nullable(ir, e, nullable))
        {
          /* non-nullable terminal ends left-corner reachability in this alt */
          top->alt_i++;
          top->elem_i = 0;
        }
      }
      if (!pushed && !cycle)
      {
        color[top->rule] = 2;
        for (uint32_t ai = 0; ai < ru->n_alts; ai++)
          open[top->rule] = add_open(open[top->rule], alt_open(ir, &ir->alts[ru->alt_off + ai], 0, nullable, open));
        sp--;
      }
    }
  }

  bool wide = !cycle && open[ir->root_rule] > GRAM_MAX_STACKS;
  for (uint32_t a = 0; a < ir->n_alts && !cycle && !wide; a++)
    for (uint32_t i = 0; i < ir->alts[a].n_elems && !wide; i++)
      wide = alt_open(ir, &ir->alts[a], i, nullable, open) > GRAM_MAX_STACKS;

  free(nullable), free(color), free(stk), free(open);
  if (cycle)
    return osmos_fail(err, "grammar: left-recursive or epsilon cycle in rules"), false;
  if (wide)
    return osmos_fail(err, "grammar: more than %u choices open at one point (optional properties, alternatives or tools)",
                      GRAM_MAX_STACKS),
           false;
  return true;
}

/* ---- GrammarBuilder ---- */

typedef struct BuildAlt
{
  GramElem *elems;
  uint32_t n_elems, cap_elems;
} BuildAlt;

typedef struct BuildRule
{
  BuildAlt *alts;
  uint32_t n_alts, cap_alts;
} BuildRule;

typedef struct BuildText
{
  uint32_t off, len;
} BuildText;

/* texts written before, by hash: a grammar repeats its tags and keys at every use */
#define BUILD_SEEN 1024u /* a power of two; a clash only stores a text again */

struct GrammarBuilder
{
  uint8_t mode;
  uint8_t trig_kind;
  bool trig_ban_stops;
  int32_t root_rule;

  uint32_t n_trig;
  int32_t trig_toks[GRAM_MAX_TRIG_SEQS];

  uint32_t n_stops;
  int32_t stop_tokens[GRAM_MAX_STOPS];

  uint32_t n_bans;
  int32_t ban_tokens[GRAM_MAX_BANS];

  BuildRule *rules;
  uint32_t n_rules, cap_rules;
  uint32_t total_alts, total_elems;

  uint8_t *bytes;
  uint32_t n_bytes, cap_bytes;
  BuildText seen[BUILD_SEEN];

  GramByteClass *classes;
  uint32_t n_classes, cap_classes;

  BuildText *forbids;
  uint32_t n_forbids, cap_forbids;

  GramSpan *spans;
  uint32_t n_spans, cap_spans;

  int32_t slots[GRAM_BUILD_SLOTS];

  bool failed;
  char err[OSMOS_ERR];
};

void gram_build_fail(GrammarBuilder *b, const char *fmt, ...)
{
  if (!b || b->failed)
    return;
  b->failed = true;
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(b->err, OSMOS_ERR, fmt, ap);
  va_end(ap);
}

/* p with room for one more after n, or NULL: b failed, p as it was */
static void *grown(GrammarBuilder *b, void *p, uint32_t n, uint32_t *cap, size_t size, uint32_t max, const char *what)
{
  if (!b || b->failed)
    return NULL;
  if (n >= max)
    return gram_build_fail(b, "grammar: too large: more than %u %s", max, what), NULL;
  if (n < *cap)
    return p;
  const uint32_t nc = *cap ? *cap * 2u : 4u;
  void *q = realloc(p, nc * size);
  if (!q)
    return gram_build_fail(b, "grammar: out of memory"), NULL;
  *cap = nc;
  return q;
}

GrammarBuilder *gram_build_create(void)
{
  GrammarBuilder *b = calloc(1, sizeof *b);
  if (b)
  {
    b->mode = GRAM_MODE_CFG;
    b->trig_kind = GRAM_TRIG_IMMEDIATE;
    b->root_rule = -1;
    for (int i = 0; i < GRAM_BUILD_SLOTS; i++)
      b->slots[i] = -1;
  }
  return b;
}

void gram_build_destroy(GrammarBuilder *b)
{
  if (!b)
    return;
  for (uint32_t r = 0; r < b->n_rules; r++)
  {
    for (uint32_t a = 0; a < b->rules[r].n_alts; a++)
      free(b->rules[r].alts[a].elems);
    free(b->rules[r].alts);
  }
  free(b->rules);
  free(b->bytes);
  free(b->classes);
  free(b->forbids);
  free(b->spans);
  free(b);
}

bool gram_build_ok(const GrammarBuilder *b) { return b && !b->failed; }
const char *gram_build_why(const GrammarBuilder *b) { return b ? b->err : "grammar: null builder"; }
int32_t *gram_build_slots(GrammarBuilder *b) { return b ? b->slots : NULL; }

bool gram_build_writes(const GrammarBuilder *b, int32_t first_rule, uint8_t byte)
{
  if (!b || b->failed || first_rule < 0)
    return false;
  for (uint32_t r = (uint32_t)first_rule; r < b->n_rules; r++)
    for (uint32_t a = 0; a < b->rules[r].n_alts; a++)
      for (uint32_t i = 0; i < b->rules[r].alts[a].n_elems; i++)
      {
        const GramElem e = b->rules[r].alts[a].elems[i];
        if (e.kind == GRAM_LIT && e.a <= b->n_bytes && e.b <= b->n_bytes - e.a &&
            memchr(b->bytes + e.a, byte, e.b) != NULL)
          return true;
        if (e.kind == GRAM_BYTE_CLASS && e.a < b->n_classes && gram_class_has(&b->classes[e.a], byte))
          return true;
        if ((e.kind == GRAM_UTF8_STAR || e.kind == GRAM_UTF8_CHAR) && e.a < b->n_classes &&
            gram_class_has(&b->classes[e.a], byte < 0x80u ? byte : GRAM_CLASS_NON_ASCII))
          return true;
        if (e.kind == GRAM_SPAN && e.a < b->n_spans)
        {
          const GramSpan *sp = &b->spans[e.a];
          if (sp->cls < b->n_classes &&
              (gram_class_has(&b->classes[sp->cls], byte < 0x80u ? byte : GRAM_CLASS_NON_ASCII) ||
               (gram_class_has(&b->classes[sp->cls], GRAM_CLASS_JSON_ESC) &&
                (byte == '\\' || byte == '"' || byte == '/' || byte == 'b' || byte == 'f' || byte == 'n' ||
                 byte == 'r' || byte == 't' || byte == 'u' || (byte >= '0' && byte <= '9') ||
                 (byte >= 'a' && byte <= 'f') || (byte >= 'A' && byte <= 'F')))))
            return true;
        }
        if (e.kind == GRAM_FORBID_STAR && e.a < b->n_forbids)
        {
          const BuildText *fb = &b->forbids[e.a];
          if (!(fb->len == 1u && b->bytes[fb->off] == byte))
            return true;
        }
      }
  return false;
}

int32_t gram_build_rule(GrammarBuilder *b)
{
  BuildRule *v = grown(b, b->rules, b->n_rules, &b->cap_rules, sizeof *v, GRAM_MAX_RULES, "rules");
  if (!v)
    return -1;
  b->rules = v;
  v[b->n_rules] = (BuildRule){0};
  return (int32_t)b->n_rules++;
}

bool gram_build_set_mode(GrammarBuilder *b, GramMode mode, int32_t root_rule)
{
  if (!b || b->failed)
    return false;
  if (mode != GRAM_MODE_CFG && mode != GRAM_MODE_BAN)
    return gram_build_fail(b, "grammar: invalid mode"), false;
  b->mode = (uint8_t)mode;
  b->root_rule = root_rule;
  return true;
}

bool gram_build_set_trigger(GrammarBuilder *b, GramTrigKind kind, const int32_t *toks, uint32_t n_toks,
                            bool ban_stops)
{
  if (!b || b->failed)
    return false;
  if (kind != GRAM_TRIG_IMMEDIATE && kind != GRAM_TRIG_AFTER_SEQ)
    return gram_build_fail(b, "grammar: invalid trigger kind"), false;
  if (n_toks > GRAM_MAX_TRIG_SEQS || (n_toks > 0 && !toks) || (kind == GRAM_TRIG_AFTER_SEQ && n_toks == 0))
    return gram_build_fail(b, "grammar: invalid trigger sequence"), false;
  for (uint32_t i = 0; i < n_toks; i++)
    if (toks[i] < 0)
      return gram_build_fail(b, "grammar: negative trigger token"), false;
  b->trig_kind = (uint8_t)kind;
  b->n_trig = n_toks;
  b->trig_ban_stops = ban_stops;
  for (uint32_t i = 0; i < n_toks; i++)
    b->trig_toks[i] = toks[i];
  return true;
}

static bool add_token(GrammarBuilder *b, int32_t *toks, uint32_t *n, uint32_t max, int32_t id, const char *what)
{
  if (!b || b->failed)
    return false;
  if (id < 0)
    gram_build_fail(b, "grammar: negative %s token", what);
  for (uint32_t i = 0; i < *n; i++)
    if (toks[i] == id)
      return !b->failed;
  if (*n >= max)
    gram_build_fail(b, "grammar: too large: more than %u %s tokens", max, what);
  if (b->failed)
    return false;
  toks[(*n)++] = id;
  return true;
}

bool gram_build_add_stop(GrammarBuilder *b, int32_t tok_id)
{
  return b && add_token(b, b->stop_tokens, &b->n_stops, GRAM_MAX_STOPS, tok_id, "stop");
}

bool gram_build_add_ban(GrammarBuilder *b, int32_t tok_id)
{
  return b && add_token(b, b->ban_tokens, &b->n_bans, GRAM_MAX_BANS, tok_id, "ban");
}

int32_t gram_build_add_class(GrammarBuilder *b, const GramByteClass *cls)
{
  if (!b || b->failed)
    return -1;
  if (!cls)
    return gram_build_fail(b, "grammar: null byte class"), -1;
  for (uint32_t i = 0; i < b->n_classes; i++)
    if (memcmp(&b->classes[i], cls, sizeof *cls) == 0)
      return (int32_t)i;
  GramByteClass *v = grown(b, b->classes, b->n_classes, &b->cap_classes, sizeof *v, GRAM_MAX_CLASSES, "classes");
  if (!v)
    return -1;
  b->classes = v;
  v[b->n_classes] = *cls;
  return (int32_t)b->n_classes++;
}

static bool append_bytes(GrammarBuilder *b, const char *s, size_t len, uint32_t *out_off)
{
  BuildText *seen = &b->seen[s ? gram_fnv1a_update(gram_fnv1a_init(), s, len) & (BUILD_SEEN - 1u) : 0];
  if (s && len && seen->len == len && !memcmp(b->bytes + seen->off, s, len))
    return *out_off = seen->off, true;
  if (len == 0 || !s || len > GRAM_MAX_BYTES || b->n_bytes > GRAM_MAX_BYTES - (uint32_t)len)
    return gram_build_fail(b, "grammar: too large: more than %u bytes of text", GRAM_MAX_BYTES), false;
  const uint32_t need = b->n_bytes + (uint32_t)len;
  if (need > b->cap_bytes)
  {
    uint32_t nc = b->cap_bytes ? b->cap_bytes : 256u;
    while (nc < need)
      nc = nc > GRAM_MAX_BYTES / 2u ? GRAM_MAX_BYTES : nc * 2u;
    uint8_t *p = realloc(b->bytes, nc);
    if (!p)
      return gram_build_fail(b, "grammar: out of memory"), false;
    b->bytes = p;
    b->cap_bytes = nc;
  }
  *out_off = b->n_bytes;
  memcpy(b->bytes + b->n_bytes, s, len);
  b->n_bytes = need;
  *seen = (BuildText){*out_off, (uint32_t)len};
  return true;
}

int32_t gram_build_add_forbid(GrammarBuilder *b, const char *s, size_t len)
{
  if (!b || b->failed)
    return -1;
  if (!s || len == 0 || len > GRAM_MAX_FORBID_LEN)
    return gram_build_fail(b, "grammar: invalid forbid string length"), -1;
  for (uint32_t i = 0; i < b->n_forbids; i++)
    if (b->forbids[i].len == len && memcmp(b->bytes + b->forbids[i].off, s, len) == 0)
      return (int32_t)i;
  BuildText *v = grown(b, b->forbids, b->n_forbids, &b->cap_forbids, sizeof *v, GRAM_MAX_FORBIDS, "forbidden texts");
  if (!v)
    return -1;
  b->forbids = v;
  const GramElem e = gram_build_lit(b, s, len);
  v[b->n_forbids] = (BuildText){e.a, e.b};
  return b->failed ? -1 : (int32_t)b->n_forbids++;
}

int32_t gram_build_add_span(GrammarBuilder *b, const GramSpan *span)
{
  if (!b || b->failed)
    return -1;
  if (!span)
    return gram_build_fail(b, "grammar: null span"), -1;
  for (uint32_t i = 0; i < b->n_spans; i++)
    if (memcmp(&b->spans[i], span, sizeof *span) == 0)
      return (int32_t)i;
  GramSpan *v = grown(b, b->spans, b->n_spans, &b->cap_spans, sizeof *v, GRAM_MAX_SPANS, "spans");
  if (!v)
    return -1;
  b->spans = v;
  v[b->n_spans] = *span;
  return (int32_t)b->n_spans++;
}

GramElem gram_build_lit(GrammarBuilder *b, const char *s, size_t len)
{
  uint32_t off = 0;
  if (!b || b->failed || !append_bytes(b, s, len, &off))
    return (GramElem){GRAM_LIT, 0, 0};
  return (GramElem){GRAM_LIT, off, (uint32_t)len};
}

bool gram_build_alt(GrammarBuilder *b, int32_t rule_id)
{
  if (!gram_build_ok(b))
    return false;
  if (rule_id < 0 || (uint32_t)rule_id >= b->n_rules)
    return gram_build_fail(b, "grammar: invalid rule id"), false;
  BuildRule *ru = &b->rules[rule_id];
  if (b->total_alts >= GRAM_MAX_ALTS)
    return gram_build_fail(b, "grammar: too large: more than %u alternatives", GRAM_MAX_ALTS), false;
  BuildAlt *v = grown(b, ru->alts, ru->n_alts, &ru->cap_alts, sizeof *v, GRAM_MAX_ALTS, "alternatives");
  if (!v)
    return false;
  ru->alts = v;
  v[ru->n_alts++] = (BuildAlt){0};
  b->total_alts++;
  return true;
}

bool gram_build_put(GrammarBuilder *b, int32_t rule_id, GramElem e)
{
  if (!gram_build_ok(b))
    return false;
  if (rule_id < 0 || (uint32_t)rule_id >= b->n_rules || !b->rules[rule_id].n_alts)
    return gram_build_fail(b, "grammar: no alternative to add to"), false;
  BuildAlt *al = &b->rules[rule_id].alts[b->rules[rule_id].n_alts - 1u];
  if (b->total_elems >= GRAM_MAX_ELEMS)
    return gram_build_fail(b, "grammar: too large: more than %u elements", GRAM_MAX_ELEMS), false;
  GramElem *v = grown(b, al->elems, al->n_elems, &al->cap_elems, sizeof *v, GRAM_MAX_ELEMS, "elements");
  if (!v)
    return false;
  al->elems = v;
  v[al->n_elems++] = e;
  b->total_elems++;
  return true;
}

bool gram_build_add_alt(GrammarBuilder *b, int32_t rule_id, const GramElem *elems, uint32_t n_elems)
{
  bool ok = gram_build_alt(b, rule_id);
  for (uint32_t i = 0; ok && i < n_elems; i++)
    ok = gram_build_put(b, rule_id, elems[i]);
  return ok;
}

GrammarIr *gram_build_finish(GrammarBuilder *b, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!b)
    return osmos_fail(err, "grammar: null builder"), NULL;
  if (b->failed)
    return osmos_fail(err, "%s", b->err[0] ? b->err : "grammar: build failed"), NULL;
  if (b->mode == GRAM_MODE_CFG && b->root_rule < 0)
    return osmos_fail(err, "grammar: root rule not set"), NULL;
  GrammarIr *ir = calloc(1, sizeof *ir);
  if (!ir)
    return osmos_fail(err, "grammar: out of memory"), NULL;

  ir->mode = b->mode;
  ir->trig_kind = b->trig_kind;
  ir->trig_ban_stops = b->trig_ban_stops;
  ir->root_rule = b->root_rule >= 0 ? (uint32_t)b->root_rule : 0u;
  ir->n_trig = b->n_trig;
  memcpy(ir->trig_toks, b->trig_toks, sizeof ir->trig_toks);
  ir->n_stops = b->n_stops;
  memcpy(ir->stop_tokens, b->stop_tokens, sizeof ir->stop_tokens);
  ir->n_bans = b->n_bans;
  memcpy(ir->ban_tokens, b->ban_tokens, sizeof ir->ban_tokens);

  ir->n_rules = b->n_rules;
  ir->n_alts = b->total_alts;
  ir->n_elems = b->total_elems;
  ir->n_bytes = b->n_bytes;
  ir->n_classes = b->n_classes;
  ir->n_forbids = b->n_forbids;
  ir->n_spans = b->n_spans;

  bool ok = true;
  if (ir->n_rules && !(ir->rules = calloc(ir->n_rules, sizeof *ir->rules)))
    ok = false;
  if (ok && ir->n_alts && !(ir->alts = calloc(ir->n_alts, sizeof *ir->alts)))
    ok = false;
  if (ok && ir->n_elems && !(ir->elems = calloc(ir->n_elems, sizeof *ir->elems)))
    ok = false;
  if (ok && ir->n_bytes && !(ir->bytes = malloc(ir->n_bytes)))
    ok = false;
  if (ok && ir->n_classes && !(ir->classes = malloc(ir->n_classes * sizeof *ir->classes)))
    ok = false;
  if (ok && ir->n_forbids && !(ir->forbids = calloc(ir->n_forbids, sizeof *ir->forbids)))
    ok = false;
  if (ok && ir->n_spans && !(ir->spans = malloc(ir->n_spans * sizeof *ir->spans)))
    ok = false;
  if (!ok)
  {
    grammar_ir_destroy(ir);
    return osmos_fail(err, "grammar: out of memory"), NULL;
  }

  uint32_t alt_pos = 0, elem_pos = 0;
  for (uint32_t r = 0; r < b->n_rules; r++)
  {
    ir->rules[r] = (GramRule){alt_pos, b->rules[r].n_alts};
    for (uint32_t a = 0; a < b->rules[r].n_alts; a++)
    {
      const BuildAlt *ba = &b->rules[r].alts[a];
      ir->alts[alt_pos++] = (GramAlt){elem_pos, ba->n_elems};
      if (ba->n_elems)
      {
        memcpy(ir->elems + elem_pos, ba->elems, ba->n_elems * sizeof *ir->elems);
        elem_pos += ba->n_elems;
      }
    }
  }
  if (ir->n_bytes)
    memcpy(ir->bytes, b->bytes, ir->n_bytes);
  if (ir->n_classes)
    memcpy(ir->classes, b->classes, ir->n_classes * sizeof *ir->classes);
  for (uint32_t i = 0; i < ir->n_forbids; i++)
    ir->forbids[i].off = b->forbids[i].off, ir->forbids[i].len = b->forbids[i].len;

  if (ir->n_spans)
    memcpy(ir->spans, b->spans, ir->n_spans * sizeof *ir->spans);

  gram_ir_finalize_runtime(ir);
  if (!grammar_ir_validate(ir, 0, err))
  {
    grammar_ir_destroy(ir);
    return NULL;
  }
  return ir;
}
