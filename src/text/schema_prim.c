/* JSON's own grammar, and a const's (schema_impl.h) */
#include "schema_impl.h"

#include <stdlib.h>

/* a capital is another rule here, U a run of a string's characters, <..> a byte of the set; the rest is itself.
   a rule is made at its first use */
static const char *const RULES[SCHEMA_PRIMS][7] = {
    [PRIM_VALUE - 'A'] = {"O", "A", "S", "N", "T", "Z"},
    [PRIM_OBJECT - 'A'] = {"{W}", "{WMXW}"},
    ['M' - 'A'] = {"SW:WV"},
    ['X' - 'A'] = {"", "W,WMX"},
    [PRIM_ARRAY - 'A'] = {"[W]", "[WVYW]"},
    ['Y' - 'A'] = {"", "W,WVY"},
    [PRIM_STRING - 'A'] = {"\"B"},
    ['B' - 'A'] = {"UR"},
    ['R' - 'A'] = {"\"", "\\EB"},
    [PRIM_CHARS - 'A'] = {"UQ"},
    ['Q' - 'A'] = {"", "\\EC"},
    ['E' - 'A'] = {"<\"\\/bfnrt>", "uKKKK"},
    ['K' - 'A'] = {"<0-9a-fA-F>"},
    [PRIM_NUMBER - 'A'] = {"JFG", "-JFG"},
    ['J' - 'A'] = {"0", "<1-9>D"},
    [PRIM_FRACTION - 'A'] = {"", ".<0-9>D"},
    ['G' - 'A'] = {"", "<eE>H<0-9>D"},
    ['H' - 'A'] = {"", "<+->"},
    [PRIM_INTEGER - 'A'] = {"0", "<1-9>D", "-<1-9>D"},
    [PRIM_DIGITS - 'A'] = {"", "<0-9>D"},
    [PRIM_ZEROS - 'A'] = {"", "0L"},
    [PRIM_NOT_ZERO - 'A'] = {"L<1-9>D"},
    [PRIM_BOOLEAN - 'A'] = {"true", "false"},
    [PRIM_NULL - 'A'] = {"null"},
};

GramByteClass schema_jstr_class(void)
{
  GramByteClass c = gram_text_any();
  c.bits[0] &= ~UINT64_C(0) << 0x20u;
  gram_class_clr(&c, '"');
  gram_class_clr(&c, '\\');
  gram_class_set(&c, GRAM_CLASS_JSON_ESC);
  return c;
}

/* the set at s, up to its '>' */
static GramElem byte_set(SchemaCtx *ctx, const char **s)
{
  GramByteClass c;
  gram_class_clear(&c);
  const char *p = *s;
  for (; *p != '>'; p++)
  {
    const bool range = p[1] == '-' && p[2] != '>';
    gram_class_set_range(&c, (uint8_t)*p, (uint8_t)p[range ? 2 : 0]);
    p += range ? 2 : 0;
  }
  *s = p;
  return gram_elem_class(gram_build_add_class(ctx->b, &c));
}

int32_t schema_prim(SchemaCtx *ctx, SchemaPrim prim)
{
  int32_t *slot = &gram_build_slots(ctx->b)[prim - 'A'];
  if (*slot >= 0 || !gram_build_ok(ctx->b))
    return *slot;
  if (prim == PRIM_WS)
    return *slot = gram_build_ws(ctx->b);
  const int32_t r = *slot = gram_build_rule(ctx->b); /* before its parts: a value holds values */
  for (const char *const *alt = RULES[prim - 'A']; *alt; alt++)
  {
    gram_build_alt(ctx->b, r);
    for (const char *s = *alt; *s; s++)
    {
      GramByteClass c = schema_jstr_class();
      gram_class_clr(&c, GRAM_CLASS_JSON_ESC);
      GramElem e;
      if (*s == '<')
        s++, e = byte_set(ctx, &s);
      else if (*s == 'U')
        e = gram_elem_utf8_star(gram_build_add_class(ctx->b, &c));
      else
        e = *s >= 'A' && *s <= 'Z' ? gram_elem_rule(schema_prim(ctx, (SchemaPrim)*s)) : gram_build_lit(ctx->b, s, 1);
      gram_build_put(ctx->b, r, e);
    }
  }
  return r;
}

static void put_text(SchemaCtx *ctx, int32_t rule, JsonBuf *text)
{
  if (text->oom || !text->p)
    schema_fail(ctx, "schema: out of memory");
  else
    gram_build_put(ctx->b, rule, gram_build_lit(ctx->b, text->p, text->n));
  free(text->p);
}

void schema_put_const(SchemaCtx *ctx, int32_t rule, const Json *v)
{
  GrammarBuilder *b = ctx->b;
  JsonBuf text = {0};
  if (v->type != JSON_ARRAY && v->type != JSON_OBJECT)
  {
    json_dump(&text, v);
    put_text(ctx, rule, &text);
    return;
  }
  const bool object = v->type == JSON_OBJECT;
  const GramElem ws = gram_elem_rule(schema_prim(ctx, PRIM_WS));
  gram_build_put(b, rule, gram_build_text(b, object ? "{" : "[")), gram_build_put(b, rule, ws);
  for (size_t i = 0; i < v->n && gram_build_ok(b); i++)
  {
    if (i)
      gram_build_put(b, rule, gram_build_text(b, ",")), gram_build_put(b, rule, ws);
    if (object)
    {
      text = (JsonBuf){0};
      json_dump_string(&text, v->key[i], v->klen[i]);
      put_text(ctx, rule, &text), gram_build_put(b, rule, ws);
      gram_build_put(b, rule, gram_build_text(b, ":")), gram_build_put(b, rule, ws);
    }
    schema_put_const(ctx, rule, v->item[i]);
    gram_build_put(b, rule, ws);
  }
  gram_build_put(b, rule, gram_build_text(b, object ? "}" : "]"));
}
