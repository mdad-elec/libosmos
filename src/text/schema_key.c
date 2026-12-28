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
static bool add_other_bytes(KeyCtx *k, int32_t rule, int state, const GramByteClass *except)
{
  for (int to = 0; to < KEY_STATES; to++)
  {
    GramByteClass c;
    gram_class_clear(&c);
    bool any = false;
    for (unsigned b = 0; b < 256u; b++)
      if (key_next(k, state, b) == to && !gram_class_has(except, b))
        gram_class_set(&c, b), any = true;
    if (!any)
      continue;
    const int32_t ci = gram_build_add_class(k->ctx->b, &c), r = rest_rule(k, to);
    const GramElem e[2] = {gram_elem_class(ci), gram_elem_rule(r)};
    if (ci < 0 || r < 0 || !gram_build_add_alt(k->ctx->b, rule, e, 2))
      return false;
  }
  return true;
}

static int32_t rest_rule(KeyCtx *k, int state)
{
  if (k->rest[state] >= 0)
    return k->rest[state];
  GrammarBuilder *b = k->ctx->b;
  const int32_t r = gram_build_rule(b);
  if (r < 0)
    return -1;
  k->rest[state] = r;
  GramByteClass none;
  gram_class_clear(&none);
  if (state)
    return add_other_bytes(k, r, state, &none) ? r : -1;
  GramByteClass plain = k->cls;
  gram_class_clr(&plain, GRAM_CLASS_JSON_ESC);
  const int32_t ci = gram_build_add_class(b, &plain);
  if (ci < 0)
    return -1;
  GramElem run[2] = {gram_elem_utf8_star(ci)};
  if (!gram_class_has(&k->cls, GRAM_CLASS_JSON_ESC))
    return gram_build_add_alt(b, r, run, 1) ? r : -1;
  const int32_t esc = gram_build_rule(b), after = rest_rule(k, KEY_ESC);
  const GramElem e[2] = {gram_build_lit(b, "\\", 1), gram_elem_rule(after)};
  run[1] = gram_elem_rule(esc);
  return esc >= 0 && after >= 0 && gram_build_add_alt(b, esc, NULL, 0) && gram_build_add_alt(b, esc, e, 2) &&
                 gram_build_add_alt(b, r, run, 2)
             ? r
             : -1;
}

/* the keys that begin with keys[0..n)'s shared first `at` bytes and are none of them */
static int32_t except_rule(KeyCtx *k, const SchemaKey *keys, size_t n, size_t at, int state)
{
  GrammarBuilder *b = k->ctx->b;
  const int32_t r = gram_build_rule(b);
  if (r < 0)
    return -1;
  size_t i = 0;
  while (i < n && keys[i].len == at)
    i++;
  if (!state && !i && !gram_build_add_alt(b, r, NULL, 0))
    return -1;
  GramByteClass taken;
  gram_class_clear(&taken);
  while (i < n)
  {
    const unsigned c = (uint8_t)keys[i].s[at];
    size_t end = i;
    while (end < n && (uint8_t)keys[end].s[at] == c)
      end++;
    gram_class_set(&taken, c);
    const int to = key_next(k, state, c);
    if (to >= 0) /* else no key spelt so can be written here */
    {
      const int32_t sub = except_rule(k, keys + i, end - i, at + 1u, to);
      const GramElem e[2] = {gram_build_lit(b, keys[i].s + at, 1), gram_elem_rule(sub)};
      if (sub < 0 || !gram_build_add_alt(b, r, e, 2))
        return -1;
    }
    i = end;
  }
  return add_other_bytes(k, r, state, &taken) ? r : -1;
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
  for (int i = 0; i < KEY_STATES; i++)
    k.rest[i] = -1;
  if (n)
    qsort(keys, n, sizeof *keys, cmp_key);
  return except_rule(&k, keys, n, 0, 0);
}
