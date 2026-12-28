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
  if (out->pattern && out->pattern->type != JSON_STRING)
    return schema_fail(ctx, "schema: 'pattern' must be a string"), false;
  if (out->format && out->format->type != JSON_STRING)
    return schema_fail(ctx, "schema: 'format' must be a string"), false;
  return true;
}

int32_t schema_compile_string(SchemaCtx *ctx, const Json *schema)
{
  SchemaStringLimits lim;
  if (!schema_string_limits(ctx, schema, &lim))
    return -1;
  GramElem body[1];
  uint32_t n = 1;
  if (lim.pattern || lim.format)
  {
    const int32_t in = lim.pattern ? schema_compile_pattern(ctx, lim.pattern->s, lim.pattern->len, false)
                                   : schema_compile_format(ctx, lim.format->s, false);
    if (in < 0)
      return -1;
    body[0] = gram_elem_rule(in);
  }
  else if (lim.max == 0)
    n = 0;
  else if (!lim.min && lim.max == GRAM_SPAN_UNBOUNDED)
    return schema_r_string(ctx);
  else
  {
    const GramByteClass chars = schema_jstr_class();
    const int32_t ci = gram_build_add_class(ctx->b, &chars);
    const GramSpan sp = {.cls = (uint32_t)ci, .forbid = -1, .min = lim.min, .max = lim.max};
    const int32_t si = ci < 0 ? -1 : gram_build_add_span(ctx->b, &sp);
    if (si < 0)
      return -1;
    body[0] = gram_elem_span(si);
  }
  const int32_t r = gram_build_rule(ctx->b);
  GramElem e[3] = {gram_build_lit(ctx->b, "\"", 1)};
  if (n)
    e[1] = body[0];
  e[1u + n] = gram_build_lit(ctx->b, "\"", 1);
  return r >= 0 && gram_build_add_alt(ctx->b, r, e, 2u + n) ? r : -1;
}

/* ---- Array Schema Compiler (items, prefixItems, minItems, maxItems) ---- */

int32_t schema_compile_array(SchemaCtx *ctx, const Json *schema)
{
  const Json *j_items = json_get(schema, "items");
  const Json *j_prefix = json_get(schema, "prefixItems");
  const Json *j_min = json_get(schema, "minItems");
  const Json *j_max = json_get(schema, "maxItems");

  uint32_t min_items = 0, max_items = 0;
  bool has_max = false;
  if (j_min && !schema_parse_nonneg_int(ctx, j_min, "minItems", SCHEMA_MAX_REPEAT, &min_items))
    return -1;
  if (j_max)
  {
    if (!schema_parse_nonneg_int(ctx, j_max, "maxItems", SCHEMA_MAX_REPEAT, &max_items))
      return -1;
    has_max = true;
  }

  /* Support Draft 2020-12 prefixItems AND legacy Draft-07 tuple items: [...] */
  const Json *tuple_arr = NULL;
  const Json *rest_schema = NULL;
  bool allow_rest = true;

  if (j_prefix)
  {
    if (j_prefix->type != JSON_ARRAY)
      return schema_fail(ctx, "schema: 'prefixItems' must be an array"), -1;
    tuple_arr = j_prefix;
    if (j_items)
    {
      if (j_items->type == JSON_FALSE)
        allow_rest = false;
      else if (j_items->type == JSON_TRUE)
        allow_rest = true;
      else if (j_items->type == JSON_OBJECT)
        rest_schema = j_items;
      else
        return schema_fail(ctx, "schema: 'items' must be a schema or boolean"), -1;
    }
  }
  else if (j_items)
  {
    if (j_items->type == JSON_ARRAY)
      tuple_arr = j_items;
    else if (j_items->type == JSON_FALSE)
      allow_rest = false;
    else if (j_items->type == JSON_TRUE)
      allow_rest = true;
    else if (j_items->type == JSON_OBJECT)
      rest_schema = j_items;
    else
      return schema_fail(ctx, "schema: 'items' must be a schema, boolean, or array"), -1;
  }

  const uint32_t n_prefix = tuple_arr ? (uint32_t)tuple_arr->n : 0u;
  if (!allow_rest)
  {
    if (!has_max || n_prefix < max_items)
      max_items = n_prefix, has_max = true;
  }
  if (has_max && min_items > max_items)
    return schema_fail(ctx, "schema: minItems (%u) > effective maxItems (%u)", min_items, max_items), -1;

  /* Fast path: unconstrained array */
  if (!tuple_arr && !rest_schema && allow_rest && min_items == 0 && !has_max)
    return schema_r_array(ctx);

  const int32_t ws = schema_r_ws(ctx);
  if (ws < 0)
    return -1;

  int32_t r_rest = -1;
  if (allow_rest && (!has_max || max_items > n_prefix))
  {
    r_rest = rest_schema ? schema_compile_node(ctx, rest_schema, -1) : schema_r_value(ctx);
    if (r_rest < 0)
      return -1;
  }

  /* Number of explicit positional slots to build before any unbounded tail */
  uint32_t n_slots = min_items;
  if (n_prefix > n_slots)
    n_slots = n_prefix;
  if (has_max && max_items > n_slots)
    n_slots = max_items;
  if (has_max && max_items < n_slots)
    n_slots = max_items;
  if (n_slots > SCHEMA_MAX_REPEAT)
    return schema_fail(ctx, "schema: array tuple/bounds exceed limit %u", SCHEMA_MAX_REPEAT), -1;

  int32_t *slot_rules = n_slots ? calloc(n_slots, sizeof *slot_rules) : NULL;
  if (n_slots && !slot_rules)
    return schema_fail(ctx, "schema: out of memory"), -1;
  for (uint32_t i = 0; i < n_slots; i++)
  {
    slot_rules[i] = (i < n_prefix) ? schema_compile_node(ctx, tuple_arr->item[i], -1) : r_rest;
    if (slot_rules[i] < 0)
      return free(slot_rules), -1;
  }

  /* Build chain tail[i] for i = n_slots down to 0:
   *   tail[i] matches remaining items from position i onward (comma BEFORE item i iff i > 0!) */
  int32_t *tail = calloc((size_t)n_slots + 1u, sizeof *tail);
  if (!tail)
    return free(slot_rules), schema_fail(ctx, "schema: out of memory"), -1;
  for (uint32_t i = 0; i <= n_slots; i++)
  {
    tail[i] = gram_build_rule(ctx->b);
    if (tail[i] < 0)
      return free(tail), free(slot_rules), -1;
  }

  /* Position n_slots: either empty (if has_max or !allow_rest) or unbounded repetition of r_rest */
  if (!gram_build_add_alt(ctx->b, tail[n_slots], NULL, 0))
    return free(tail), free(slot_rules), -1;
  if (!has_max && allow_rest)
  {
    if (n_slots == 0)
    {
      /* No items yet: first item has no comma, subsequent items use r_more with comma */
      const int32_t r_more = gram_build_rule(ctx->b);
      if (r_more < 0)
        return free(tail), free(slot_rules), -1;
      const GramElem m_loop[5] = {gram_elem_rule(ws), gram_build_lit(ctx->b, ",", 1), gram_elem_rule(ws),
                                  gram_elem_rule(r_rest), gram_elem_rule(r_more)};
      const GramElem first[2] = {gram_elem_rule(r_rest), gram_elem_rule(r_more)};
      if (!gram_build_add_alt(ctx->b, r_more, NULL, 0) || !gram_build_add_alt(ctx->b, r_more, m_loop, 5) ||
          !gram_build_add_alt(ctx->b, tail[0], first, 2))
        return free(tail), free(slot_rules), -1;
    }
    else
    {
      const GramElem loop[5] = {gram_elem_rule(ws), gram_build_lit(ctx->b, ",", 1), gram_elem_rule(ws),
                                gram_elem_rule(r_rest), gram_elem_rule(tail[n_slots])};
      if (!gram_build_add_alt(ctx->b, tail[n_slots], loop, 5))
        return free(tail), free(slot_rules), -1;
    }
  }

  for (uint32_t i = n_slots; i > 0; i--)
  {
    const uint32_t idx = i - 1u;
    if (idx >= min_items)
    {
      if (!gram_build_add_alt(ctx->b, tail[idx], NULL, 0))
        return free(tail), free(slot_rules), -1;
    }
    if (idx == 0)
    {
      const GramElem e[2] = {gram_elem_rule(slot_rules[0]), gram_elem_rule(tail[1])};
      if (!gram_build_add_alt(ctx->b, tail[0], e, 2))
        return free(tail), free(slot_rules), -1;
    }
    else
    {
      const GramElem e[5] = {gram_elem_rule(ws), gram_build_lit(ctx->b, ",", 1), gram_elem_rule(ws),
                             gram_elem_rule(slot_rules[idx]), gram_elem_rule(tail[idx + 1u])};
      if (!gram_build_add_alt(ctx->b, tail[idx], e, 5))
        return free(tail), free(slot_rules), -1;
    }
  }

  const int32_t r = gram_build_rule(ctx->b);
  if (r < 0)
    return free(tail), free(slot_rules), -1;
  const GramElem arr_e[5] = {gram_build_lit(ctx->b, "[", 1), gram_elem_rule(ws), gram_elem_rule(tail[0]),
                             gram_elem_rule(ws), gram_build_lit(ctx->b, "]", 1)};
  const bool ok = gram_build_add_alt(ctx->b, r, arr_e, 5);
  free(tail), free(slot_rules);
  return ok ? r : -1;
}
