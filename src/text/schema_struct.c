/* JSON Schema string, object (canonical order), and array/tuple CFG compilers (schema_impl.h) */
#include "schema_impl.h"

#include <stdlib.h>
#include <string.h>

/* ---- String Schema Compiler ---- */

bool schema_string_limits(SchemaCtx *ctx, const Json *schema, SchemaStringLimits *out)
{
  const Json *j_min = json_get(schema, "minLength"), *j_max = json_get(schema, "maxLength");
  *out = (SchemaStringLimits){.max = GRAM_SPAN_UNBOUNDED,
                              .pattern = json_get(schema, "pattern"), .format = json_get(schema, "format")};
  if ((j_min && !schema_parse_nonneg_int(ctx, j_min, "minLength", SCHEMA_MAX_LENGTH, &out->min)) ||
      (j_max && !schema_parse_nonneg_int(ctx, j_max, "maxLength", SCHEMA_MAX_LENGTH, &out->max)))
    return false;
  if (out->min > out->max)
    return schema_fail(ctx, "schema: minLength (%u) > maxLength (%u)", out->min, out->max), false;
  if (out->pattern && out->format)
    return schema_fail(ctx, "schema: combining 'pattern' and 'format' is not supported"), false;
  if ((out->pattern || out->format) && (out->min || j_max))
    return schema_fail(ctx, "schema: combining 'pattern'/'format' with 'minLength'/'maxLength' is not supported"), false;
  if (out->pattern && (out->pattern->type != JSON_STRING || memchr(out->pattern->s, '\0', out->pattern->len)))
    return schema_fail(ctx, "schema: 'pattern' must be a string"), false;
  if (out->format && (out->format->type != JSON_STRING || memchr(out->format->s, '\0', out->format->len)))
    return schema_fail(ctx, "schema: 'format' must be a string"), false;
  return true;
}

static bool rule_may_write_all(const GrammarBuilder *b, int32_t first, const char *s, size_t n)
{
  if (!n)
    return false;
  for (size_t i = 0; i < n; i++)
    if (!gram_build_writes(b, first, (uint8_t)s[i]))
      return false;
  return true;
}

int32_t schema_compile_string(SchemaCtx *ctx, const Json *schema)
{
  GrammarBuilder *b = ctx->b;
  SchemaStringLimits lim;
  if (!schema_string_limits(ctx, schema, &lim))
    return -1;
  if (!lim.pattern && !lim.format && !lim.min && lim.max == GRAM_SPAN_UNBOUNDED)
    return schema_prim(ctx, PRIM_STRING);
  const int32_t r = gram_build_rule(b);
  gram_build_alt(b, r);
  gram_build_put(b, r, gram_build_text(b, "\""));
  if (lim.pattern || lim.format)
  {
    const int32_t first = gram_build_rule(b);
    GRAM_ALT(b, first, gram_elem_rule(schema_compile_limited(ctx, &lim, false)));
    if (gram_build_ok(b) && schema_has_str_restrict(ctx))
    {
      if ((ctx->str_no_amp && gram_build_writes(b, first, '&')) ||
          rule_may_write_all(b, first, ctx->str_forbid, ctx->str_forbid_len))
        return schema_fail(ctx, "schema: pattern could emit text forbidden by its parameter framing"), -1;
    }
    gram_build_put(b, r, gram_elem_rule(first));
  }
  else if (lim.max)
  {
    const GramByteClass chars = schema_jstr_class_for(ctx);
    const GramSpan sp = {.cls = (uint32_t)gram_build_add_class(b, &chars),
                         .forbid = ctx->str_forbid_len ? gram_build_add_forbid(b, ctx->str_forbid, ctx->str_forbid_len)
                                                       : -1,
                         .min = lim.min,
                         .max = lim.max};
    gram_build_put(b, r, gram_elem_span(gram_build_add_span(b, &sp)));
  }
  gram_build_put(b, r, gram_build_text(b, "\""));
  return r;
}

/* ---- Array Schema Compiler (items, prefixItems, minItems, maxItems) ---- */

/* an array's items: the first ones by place (prefixItems, or items as a list), the rest by one schema */
typedef struct Items
{
  const Json *places; /* NULL: none by place */
  const Json *rest;   /* NULL: any value */
  bool more;          /* items past the places are allowed */
  uint32_t n, min, max; /* the places; GRAM_SPAN_UNBOUNDED: no max */
} Items;

static bool read_items(SchemaCtx *ctx, const Json *schema, Items *out)
{
  const Json *items = json_get(schema, "items"), *prefix = json_get(schema, "prefixItems");
  const Json *min = json_get(schema, "minItems"), *max = json_get(schema, "maxItems");
  *out = (Items){.max = GRAM_SPAN_UNBOUNDED, .more = true, .places = prefix};
  if ((min && !schema_parse_nonneg_int(ctx, min, "minItems", SCHEMA_MAX_REPEAT, &out->min)) ||
      (max && !schema_parse_nonneg_int(ctx, max, "maxItems", SCHEMA_MAX_REPEAT, &out->max)))
    return false;
  if (prefix && prefix->type != JSON_ARRAY)
    return schema_fail(ctx, "schema: 'prefixItems' must be an array"), false;
  if (!prefix && items && items->type == JSON_ARRAY)
    out->places = items;
  else if (items && items->type == JSON_OBJECT)
    out->rest = items;
  else if (items && items->type != JSON_TRUE && items->type != JSON_FALSE)
    return schema_fail(ctx, "schema: 'items' must be a schema or boolean"), false;
  out->n = out->places ? (uint32_t)out->places->n : 0;
  out->more = !items || items->type != JSON_FALSE;
  if (!out->more && out->n < out->max)
    out->max = out->n;
  if (out->min > out->max)
    return schema_fail(ctx, "schema: minItems (%u) > effective maxItems (%u)", out->min, out->max), false;
  if (out->n > SCHEMA_MAX_REPEAT)
    return schema_fail(ctx, "schema: array tuple/bounds exceed limit %u", SCHEMA_MAX_REPEAT), false;
  return true;
}

static int32_t item_rule(SchemaCtx *ctx, const Items *it, uint32_t i)
{
  if (i < it->n)
    return schema_compile_node(ctx, it->places->item[i]);
  return it->rest ? schema_compile_node(ctx, it->rest) : schema_prim(ctx, PRIM_VALUE);
}

/* rule ::= "," the i-th item, then rest */
static void add_item(SchemaCtx *ctx, const Items *it, int32_t rule, uint32_t i, int32_t rest)
{
  const GramElem ws = gram_elem_rule(schema_prim(ctx, PRIM_WS));
  GRAM_ALT(ctx->b, rule, ws, gram_build_text(ctx->b, ","), ws, gram_elem_rule(item_rule(ctx, it, i)), gram_elem_rule(rest));
}

int32_t schema_compile_array(SchemaCtx *ctx, const Json *schema)
{
  GrammarBuilder *b = ctx->b;
  Items it;
  if (!read_items(ctx, schema, &it))
    return -1;
  const bool open = it.max == GRAM_SPAN_UNBOUNDED;
  if (!it.places && !it.rest && !it.min && open)
    return schema_prim(ctx, PRIM_ARRAY);
  /* from the end: what may follow the last item written on its own, then each before it, the first with no comma */
  const uint32_t own = !open ? it.max : it.n > it.min ? it.n : it.min ? it.min : 1u;
  int32_t rest = gram_build_rule(b);
  gram_build_alt(b, rest);
  if (open)
    add_item(ctx, &it, rest, own, rest);
  for (uint32_t i = own; i-- > 1u && gram_build_ok(b);)
  {
    const int32_t r = gram_build_rule(b);
    if (i >= it.min)
      gram_build_alt(b, r);
    add_item(ctx, &it, r, i, rest);
    rest = r;
  }
  const GramElem ws = gram_elem_rule(schema_prim(ctx, PRIM_WS));
  const int32_t items = gram_build_rule(b), r = gram_build_rule(b);
  if (!it.min)
    gram_build_alt(b, items);
  if (own)
    GRAM_ALT(b, items, gram_elem_rule(item_rule(ctx, &it, 0)), gram_elem_rule(rest));
  GRAM_ALT(b, r, gram_build_text(b, "["), ws, gram_elem_rule(items), ws, gram_build_text(b, "]"));
  return r;
}
