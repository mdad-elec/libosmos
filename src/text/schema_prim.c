/* JSON's own grammar, and a const's (schema_impl.h) */
#include "schema_impl.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    ['E' - 'A'] = {"<\"\\/bfnrt>", "u<0-9a-cA-Ce-fE-F>KKK", "u<dD><0-7>KK",
                   "u<dD><89abAB>KK\\u<dD><c-fC-F>KK"},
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

bool schema_has_str_restrict(const SchemaCtx *ctx) { return ctx && (ctx->str_forbid_len > 0 || ctx->str_no_amp); }

GramByteClass schema_jstr_class_for(const SchemaCtx *ctx)
{
  GramByteClass c = schema_jstr_class();
  if (ctx && ctx->str_no_amp)
    gram_class_clr(&c, '&');
  return c;
}

bool schema_text_has_sub(const char *s, size_t n, const char *sub, size_t sub_n)
{
  for (size_t i = 0; sub_n && i + sub_n <= n; i++)
    if (!memcmp(s + i, sub, sub_n))
      return true;
  return false;
}

bool schema_json_dump_restricted(const SchemaCtx *ctx, JsonBuf *out, const char *s, size_t len)
{
  json_dump_string(out, s, len);
  if (out->oom || !out->p || !schema_has_str_restrict(ctx))
    return !out->oom && out->p != NULL;
  const bool bad_forbid = ctx->str_forbid_len && schema_text_has_sub(out->p, out->n, ctx->str_forbid, ctx->str_forbid_len);
  const bool bad_amp = ctx->str_no_amp && memchr(out->p, '&', out->n) != NULL;
  if (!bad_forbid && !bad_amp)
    return true;
  /* Re-emit escaping forbidden first byte and '&' as \u00XX inside the string interior so the JSON value is identical
     while never matching XML/CDATA/entity */
  JsonBuf esc = {0};
  for (size_t i = 0; i < out->n; i++)
  {
    const char ch = out->p[i];
    const bool inside = i > 0 && i + 1u < out->n;
    if (inside && ch == '&' && ctx->str_no_amp)
      json_puts(&esc, "\\u0026");
    else if (inside && bad_forbid && ctx->str_forbid_len && ch == ctx->str_forbid[0] && (unsigned char)ch < 0x80u &&
             ch != '"' && ch != '\\')
    {
      char u[8];
      snprintf(u, sizeof u, "\\u%04x", (unsigned)(unsigned char)ch);
      json_puts(&esc, u);
    }
    else
      json_put(&esc, &ch, 1);
  }
  free(out->p);
  *out = esc;
  return !out->oom && out->p != NULL;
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
  const bool restr = schema_has_str_restrict(ctx);
  int32_t *slot = restr ? &ctx->local_slots[prim - 'A'] : &gram_build_slots(ctx->b)[prim - 'A'];
  if (*slot >= 0 || !gram_build_ok(ctx->b))
    return *slot;
  if (prim == PRIM_WS)
    return *slot = gram_build_ws(ctx->b);
  if (restr && prim == PRIM_CHARS)
  {
    const int32_t r = *slot = gram_build_rule(ctx->b);
    const GramByteClass chars = schema_jstr_class_for(ctx);
    const GramSpan sp = {.cls = (uint32_t)gram_build_add_class(ctx->b, &chars),
                         .forbid = ctx->str_forbid_len
                                       ? gram_build_add_forbid(ctx->b, ctx->str_forbid, ctx->str_forbid_len)
                                       : -1,
                         .min = 0,
                         .max = GRAM_SPAN_UNBOUNDED};
    GRAM_ALT(ctx->b, r, gram_elem_span(gram_build_add_span(ctx->b, &sp)));
    return r;
  }
  if (restr && prim == PRIM_STRING)
  {
    const int32_t r = *slot = gram_build_rule(ctx->b);
    GRAM_ALT(ctx->b, r, gram_build_text(ctx->b, "\""), gram_elem_rule(schema_prim(ctx, PRIM_CHARS)),
             gram_build_text(ctx->b, "\""));
    return r;
  }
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
  if (v->type == JSON_STRING)
  {
    (void)schema_json_dump_restricted(ctx, &text, v->s, v->len);
    put_text(ctx, rule, &text);
    return;
  }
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
      (void)schema_json_dump_restricted(ctx, &text, v->key[i], v->klen[i]);
      put_text(ctx, rule, &text), gram_build_put(b, rule, ws);
      gram_build_put(b, rule, gram_build_text(b, ":")), gram_build_put(b, rule, ws);
    }
    schema_put_const(ctx, rule, v->item[i]);
    gram_build_put(b, rule, ws);
  }
  gram_build_put(b, rule, gram_build_text(b, object ? "}" : "]"));
}
