/* GrammarIr builder, left-recursion validator, and KMP setup (grammar.h) */
#include "grammar_impl.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
  uint64_t h = gram_fnv1a_init();
  const uint8_t hdr[4] = {ir->mode, ir->trig_kind, ir->trig_ban_stops ? 1 : 0, 0};
  h = gram_fnv1a_update(h, hdr, sizeof hdr);
  h = gram_fnv1a_update(h, &ir->root_rule, sizeof ir->root_rule);
  h = gram_fnv1a_update(h, &ir->n_trig, sizeof ir->n_trig);
  if (ir->n_trig)
    h = gram_fnv1a_update(h, ir->trig_toks, ir->n_trig * sizeof *ir->trig_toks);
  h = gram_fnv1a_update(h, &ir->n_stops, sizeof ir->n_stops);
  if (ir->n_stops)
    h = gram_fnv1a_update(h, ir->stop_tokens, ir->n_stops * sizeof *ir->stop_tokens);
  h = gram_fnv1a_update(h, &ir->n_bans, sizeof ir->n_bans);
  if (ir->n_bans)
    h = gram_fnv1a_update(h, ir->ban_tokens, ir->n_bans * sizeof *ir->ban_tokens);
  h = gram_fnv1a_update(h, &ir->n_rules, sizeof ir->n_rules);
  if (ir->n_rules)
    h = gram_fnv1a_update(h, ir->rules, ir->n_rules * sizeof *ir->rules);
  h = gram_fnv1a_update(h, &ir->n_alts, sizeof ir->n_alts);
  if (ir->n_alts)
    h = gram_fnv1a_update(h, ir->alts, ir->n_alts * sizeof *ir->alts);
  h = gram_fnv1a_update(h, &ir->n_elems, sizeof ir->n_elems);
  for (uint32_t i = 0; i < ir->n_elems; i++)
  {
    const uint32_t e[3] = {ir->elems[i].kind, ir->elems[i].a, ir->elems[i].b};
    h = gram_fnv1a_update(h, e, sizeof e);
  }
  h = gram_fnv1a_update(h, &ir->n_bytes, sizeof ir->n_bytes);
  if (ir->n_bytes)
    h = gram_fnv1a_update(h, ir->bytes, ir->n_bytes);
  h = gram_fnv1a_update(h, &ir->n_classes, sizeof ir->n_classes);
  if (ir->n_classes)
    h = gram_fnv1a_update(h, ir->classes, ir->n_classes * sizeof *ir->classes);
  h = gram_fnv1a_update(h, &ir->n_forbids, sizeof ir->n_forbids);
  for (uint32_t i = 0; i < ir->n_forbids; i++)
  {
    const uint32_t f[2] = {ir->forbids[i].off, ir->forbids[i].len};
    h = gram_fnv1a_update(h, f, sizeof f);
  }
  h = gram_fnv1a_update(h, &ir->n_spans, sizeof ir->n_spans);
  if (ir->n_spans)
    h = gram_fnv1a_update(h, ir->spans, ir->n_spans * sizeof *ir->spans);
  ir->hash = h;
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
    return true;

  if (ir->n_rules == 0 || ir->root_rule >= ir->n_rules)
    return osmos_fail(err, "grammar: invalid root rule %u (n_rules=%u)", ir->root_rule, ir->n_rules), false;

  for (uint32_t r = 0; r < ir->n_rules; r++)
  {
    const GramRule *ru = &ir->rules[r];
    if (ru->n_alts == 0 || ru->alt_off > ir->n_alts || ru->n_alts > ir->n_alts - ru->alt_off)
      return osmos_fail(err, "grammar: invalid rule %u alternatives", r), false;
  }
  for (uint32_t a = 0; a < ir->n_alts; a++)
  {
    const GramAlt *al = &ir->alts[a];
    if (al->elem_off > ir->n_elems || al->n_elems > ir->n_elems - al->elem_off || al->n_elems > 65535u)
      return osmos_fail(err, "grammar: invalid alt %u elements", a), false;
  }
  for (uint32_t i = 0; i < ir->n_elems; i++)
  {
    const GramElem e = ir->elems[i];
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

  /* 1. Compute nullable[0..n_rules-1] fixed point */
  uint8_t *nullable = calloc(ir->n_rules, 1);
  uint8_t *color = calloc(ir->n_rules, 1);
  typedef struct DfsItem
  {
    uint32_t rule;
    uint32_t alt_i;
    uint32_t elem_i;
  } DfsItem;
  DfsItem *stk = malloc(ir->n_rules * sizeof *stk);
  uint32_t *open = calloc(ir->n_rules, sizeof *open); /* the parser stacks a rule's start opens */
  if (!nullable || !color || !stk || !open)
  {
    free(nullable), free(color), free(stk), free(open);
    return osmos_fail(err, "grammar: out of memory"), false;
  }

  bool changed = true;
  while (changed)
  {
    changed = false;
    for (uint32_t r = 0; r < ir->n_rules; r++)
    {
      if (nullable[r])
        continue;
      const GramRule *ru = &ir->rules[r];
      for (uint32_t ai = 0; ai < ru->n_alts; ai++)
      {
        const GramAlt *al = &ir->alts[ru->alt_off + ai];
        bool alt_null = true;
        for (uint32_t ei = 0; ei < al->n_elems; ei++)
        {
          const GramElem e = ir->elems[al->elem_off + ei];
          const bool en = elem_nullable(ir, e, nullable);
          if (!en)
          {
            alt_null = false;
            break;
          }
        }
        if (alt_null)
        {
          nullable[r] = 1;
          changed = true;
          break;
        }
      }
    }
  }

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
  if (n_toks > GRAM_MAX_TRIG_SEQS || (kind == GRAM_TRIG_AFTER_SEQ && (n_toks == 0 || !toks)))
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
  {
    snprintf(err, OSMOS_ERR, "%s", b->err[0] ? b->err : "grammar: build failed");
    return NULL;
  }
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
