/* a key that is none of the declared ones: what additionalProperties allows (schema_impl.h). each key has one spelling
   here - no \u and no \/ escape where JSON spells it - so refusing the declared spellings refuses the declared keys */
#include "grammar_impl.h"
#include "schema_impl.h"

#include <stdlib.h>
#include <string.h>

enum
{
  KEY_STATES = 9, /* gram_text_next's, up to just after a backslash */
  KEY_ESC = 8,
};

typedef struct KeyCtx
{
  SchemaCtx *ctx;
  GramByteClass cls;
  int32_t rest[KEY_STATES]; /* [0]: any characters; [s]: the rest of the character begun, then any */
} KeyCtx;

static int key_next(const KeyCtx *k, int state, unsigned b)
{
  if (state == KEY_ESC && (b == 'u' || b == '/'))
    return -1;
  return gram_text_next(&k->cls, (uint8_t)state, (uint8_t)b);
}

static int32_t rest_rule(KeyCtx *k, int state);

/* rule takes one byte from state, none of `except`, then the rest */
static void add_other_bytes(KeyCtx *k, int32_t rule, int state, const GramByteClass *except)
{
  for (int to = 0; to < KEY_STATES; to++)
  {
    GramByteClass c;
    gram_class_clear(&c);
    bool any = false;
    for (unsigned b = 0; b < 256u; b++)
      if (key_next(k, state, b) == to && !gram_class_has(except, b))
        gram_class_set(&c, b), any = true;
    if (any)
      GRAM_ALT(k->ctx->b, rule, gram_elem_class(gram_build_add_class(k->ctx->b, &c)), gram_elem_rule(rest_rule(k, to)));
  }
}

static int32_t rest_rule(KeyCtx *k, int state)
{
  GrammarBuilder *b = k->ctx->b;
  if (k->rest[state] >= 0 || !gram_build_ok(b))
    return k->rest[state];
  const int32_t r = k->rest[state] = gram_build_rule(b);
  GramByteClass none, plain = k->cls;
  gram_class_clear(&none);
  if (state)
    return add_other_bytes(k, r, state, &none), r;
  gram_class_clr(&plain, GRAM_CLASS_JSON_ESC);
  if (k->ctx->str_forbid_len > 0)
  {
    const GramSpan sp = {.cls = (uint32_t)gram_build_add_class(b, &plain),
                         .forbid = gram_build_add_forbid(b, k->ctx->str_forbid, k->ctx->str_forbid_len),
                         .min = 0,
                         .max = GRAM_SPAN_UNBOUNDED};
    GRAM_ALT(b, r, gram_elem_span(gram_build_add_span(b, &sp)));
  }
  else
    GRAM_ALT(b, r, gram_elem_utf8_star(gram_build_add_class(b, &plain)));
  if (gram_class_has(&k->cls, GRAM_CLASS_JSON_ESC))
  {
    const int32_t esc = gram_build_rule(b);
    gram_build_put(b, r, gram_elem_rule(esc));
    gram_build_alt(b, esc);
    GRAM_ALT(b, esc, gram_build_text(b, "\\"), gram_elem_rule(rest_rule(k, KEY_ESC)));
  }
  return r;
}

typedef struct ExceptJob
{
  int32_t rule;
  size_t lo, hi, at;
  int state;
} ExceptJob;

/* iterative key-exclusion trie compiler (O(1) C stack regardless of key length) */
static int32_t except_rule_iter(KeyCtx *k, const SchemaKey *keys, size_t n)
{
  GrammarBuilder *b = k->ctx->b;
  const int32_t root = gram_build_rule(b);
  size_t cap = 64u, sp = 0;
  ExceptJob *stk = malloc(cap * sizeof *stk);
  if (!stk)
    return schema_fail(k->ctx, "schema: out of memory"), -1;
  stk[sp++] = (ExceptJob){root, 0, n, 0, 0};

  while (sp > 0 && gram_build_ok(b))
  {
    const ExceptJob job = stk[--sp];
    size_t i = job.lo;
    while (i < job.hi && keys[i].len == job.at)
      i++;
    if (!job.state && i == job.lo)
      gram_build_alt(b, job.rule);
    GramByteClass taken;
    gram_class_clear(&taken);
    while (i < job.hi && gram_build_ok(b))
    {
      const unsigned c = (uint8_t)keys[i].s[job.at];
      size_t end = i;
      while (end < job.hi && (uint8_t)keys[end].s[job.at] == c)
        end++;
      gram_class_set(&taken, c);
      const int to = key_next(k, job.state, c);
      if (to >= 0)
      {
        const int32_t child = gram_build_rule(b);
        GRAM_ALT(b, job.rule, gram_build_lit(b, keys[i].s + job.at, 1), gram_elem_rule(child));
        if (sp == cap)
        {
          const size_t nc = cap * 2u;
          ExceptJob *ns = realloc(stk, nc * sizeof *ns);
          if (!ns)
          {
            schema_fail(k->ctx, "schema: out of memory");
            break;
          }
          stk = ns, cap = nc;
        }
        stk[sp++] = (ExceptJob){child, i, end, job.at + 1u, to};
      }
      i = end;
    }
    add_other_bytes(k, job.rule, job.state, &taken);
  }
  free(stk);
  return root;
}

static int cmp_key(const void *a, const void *b)
{
  const SchemaKey *x = a, *y = b;
  const size_t n = x->len < y->len ? x->len : y->len;
  const int c = n ? memcmp(x->s, y->s, n) : 0;
  return c ? c : (x->len > y->len) - (x->len < y->len);
}

int32_t schema_key_except(SchemaCtx *ctx, SchemaKey *keys, size_t n, const GramByteClass *cls)
{
  KeyCtx k = {.ctx = ctx, .cls = *cls};
  if (ctx->str_forbid_len > 0)
  {
    /* Exclude str_forbid[0] from additional keys so trie prefixes / add_other_bytes cannot split str_forbid across
       rest_rule's KMP state reset */
    const unsigned fb0 = (uint8_t)ctx->str_forbid[0];
    gram_class_clr(&k.cls, fb0 < 0x80u ? fb0 : GRAM_CLASS_NON_ASCII);
  }
  for (int i = 0; i < KEY_STATES; i++)
    k.rest[i] = -1;
  if (n)
    qsort(keys, n, sizeof *keys, cmp_key);
  return except_rule_iter(&k, keys, n);
}
