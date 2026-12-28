/* JSON Schema string, object (canonical order), and array/tuple CFG compilers (schema_impl.h) */
#include "schema_impl.h"

#include <stdlib.h>
#include <string.h>

/* ---- String Schema Compiler ---- */

int32_t schema_compile_string(SchemaCtx *ctx, const Json *schema)
{
  const Json *j_min = json_get(schema, "minLength");
  const Json *j_max = json_get(schema, "maxLength");
  const Json *j_pat = json_get(schema, "pattern");
  const Json *j_fmt = json_get(schema, "format");

  uint32_t min_len = 0, max_len = 0;
  bool has_min = false, has_max = false;
  if (j_min)
  {
    if (!schema_parse_nonneg_int(ctx, j_min, "minLength", SCHEMA_MAX_REPEAT, &min_len))
      return -1;
    has_min = (min_len > 0);
  }
  if (j_max)
  {
    if (!schema_parse_nonneg_int(ctx, j_max, "maxLength", SCHEMA_MAX_REPEAT, &max_len))
      return -1;
    has_max = true;
  }
  if (has_min && has_max && min_len > max_len)
    return schema_fail(ctx, "schema: minLength (%u) > maxLength (%u)", min_len, max_len), -1;

  if (j_pat && j_fmt)
    return schema_fail(ctx, "schema: combining 'pattern' and 'format' is not supported"), -1;
  if ((j_pat || j_fmt) && (has_min || has_max))
    return schema_fail(ctx, "schema: combining 'pattern'/'format' with 'minLength'/'maxLength' is not supported"), -1;

  if (j_fmt)
  {
    if (j_fmt->type != JSON_STRING)
      return schema_fail(ctx, "schema: 'format' must be a string"), -1;
    const int32_t r_inner = schema_compile_format(ctx, j_fmt->s, false);
    if (r_inner < 0)
      return -1;
    const int32_t r = gram_build_rule(ctx->b);
    if (r < 0)
      return -1;
    const GramElem e[3] = {gram_build_lit(ctx->b, "\"", 1), gram_elem_rule(r_inner), gram_build_lit(ctx->b, "\"", 1)};
    return gram_build_add_alt(ctx->b, r, e, 3) ? r : -1;
  }

  if (j_pat)
  {
    if (j_pat->type != JSON_STRING)
      return schema_fail(ctx, "schema: 'pattern' must be a string"), -1;
    const int32_t r_inner = schema_compile_pattern(ctx, j_pat->s, j_pat->len, false);
    if (r_inner < 0)
      return -1;
    const int32_t r = gram_build_rule(ctx->b);
    if (r < 0)
      return -1;
    const GramElem e[3] = {gram_build_lit(ctx->b, "\"", 1), gram_elem_rule(r_inner), gram_build_lit(ctx->b, "\"", 1)};
    return gram_build_add_alt(ctx->b, r, e, 3) ? r : -1;
  }

  if (!has_min && !has_max)
    return schema_r_string(ctx);

  const int32_t rc = schema_r_str_char(ctx);
  if (rc < 0)
    return -1;

  const int32_t r = gram_build_rule(ctx->b);
  if (r < 0)
    return -1;

  if (!has_max)
  {
    /* minLength > 0, no maxLength: '"' + min_len * r_str_char + r_str_body (fast-accept tail + closing '"') */
    const int32_t rb = schema_r_str_body(ctx);
    if (rb < 0)
      return -1;
    GramElem *seq = malloc(((size_t)min_len + 2u) * sizeof *seq);
    if (!seq)
      return schema_fail(ctx, "schema: out of memory"), -1;
    seq[0] = gram_build_lit(ctx->b, "\"", 1);
    for (uint32_t i = 0; i < min_len; i++)
      seq[1u + i] = gram_elem_rule(rc);
    seq[1u + min_len] = gram_elem_rule(rb);
    const bool ok = gram_build_add_alt(ctx->b, r, seq, min_len + 2u);
    free(seq);
    return ok ? r : -1;
  }

  /* Bounded [min_len, max_len]: right-nested optional chain for (max_len - min_len) */
  const uint32_t opt_n = max_len - min_len;
  int32_t r_opt = -1;
  for (uint32_t k = 0; k < opt_n; k++)
  {
    const int32_t rk = gram_build_rule(ctx->b);
    if (rk < 0)
      return -1;
    if (!gram_build_add_alt(ctx->b, rk, NULL, 0))
      return -1;
    if (r_opt < 0)
    {
      const GramElem e = gram_elem_rule(rc);
      if (!gram_build_add_alt(ctx->b, rk, &e, 1))
        return -1;
    }
    else
    {
      const GramElem e[2] = {gram_elem_rule(rc), gram_elem_rule(r_opt)};
      if (!gram_build_add_alt(ctx->b, rk, e, 2))
        return -1;
    }
    r_opt = rk;
  }

  const uint32_t total = min_len + (r_opt >= 0 ? 1u : 0u) + 2u;
  GramElem *seq = malloc(total * sizeof *seq);
  if (!seq)
    return schema_fail(ctx, "schema: out of memory"), -1;
  uint32_t n = 0;
  seq[n++] = gram_build_lit(ctx->b, "\"", 1);
  for (uint32_t i = 0; i < min_len; i++)
    seq[n++] = gram_elem_rule(rc);
  if (r_opt >= 0)
    seq[n++] = gram_elem_rule(r_opt);
  seq[n++] = gram_build_lit(ctx->b, "\"", 1);
  const bool ok = gram_build_add_alt(ctx->b, r, seq, n);
  free(seq);
  return ok ? r : -1;
}

/* ---- Object Schema Compiler (Canonical Declared Property Order, O(N) States) ---- */

typedef struct PropEntry
{
  const char *key;
  size_t klen;
  const Json *sub_schema; /* NULL => unconstrained json_value */
  bool req;
} PropEntry;

int32_t schema_compile_object(SchemaCtx *ctx, const Json *schema)
{
  const Json *j_props = json_get(schema, "properties");
  const Json *j_req = json_get(schema, "required");
  const Json *j_add = json_get(schema, "additionalProperties");

  if (j_props && j_props->type != JSON_OBJECT)
    return schema_fail(ctx, "schema: 'properties' must be an object"), -1;
  if (j_req && j_req->type != JSON_ARRAY)
    return schema_fail(ctx, "schema: 'required' must be an array"), -1;

  /* Determine additionalProperties semantics */
  bool allow_add = true;
  int32_t r_add_val = -1;
  const Json *add_schema = NULL;
  if (j_add)
  {
    if (j_add->type == JSON_FALSE)
      allow_add = false;
    else if (j_add->type == JSON_TRUE)
      allow_add = true;
    else if (j_add->type == JSON_OBJECT)
      allow_add = true, add_schema = j_add;
    else
      return schema_fail(ctx, "schema: 'additionalProperties' must be a boolean or schema object"), -1;
  }

  /* Fast path: completely unconstrained object */
  if ((!j_props || j_props->n == 0) && (!j_req || j_req->n == 0) && allow_add && !add_schema)
    return schema_r_object(ctx);

  /* Build canonical property list: properties[] in declared order, plus any required keys not in properties[] */
  const size_t max_props = (j_props ? j_props->n : 0) + (j_req ? j_req->n : 0);
  PropEntry *props = max_props ? calloc(max_props, sizeof *props) : NULL;
  if (max_props && !props)
    return schema_fail(ctx, "schema: out of memory"), -1;
  size_t np = 0;

  if (j_props)
  {
    for (size_t i = 0; i < j_props->n; i++)
      props[np++] = (PropEntry){j_props->key[i], j_props->klen[i], j_props->item[i], false};
  }
  if (j_req)
  {
    for (size_t i = 0; i < j_req->n; i++)
    {
      if (j_req->item[i]->type != JSON_STRING)
        return free(props), schema_fail(ctx, "schema: 'required' elements must be strings"), -1;
      const char *rk = j_req->item[i]->s;
      const size_t rkl = j_req->item[i]->len;
      bool found = false;
      for (size_t p = 0; p < np; p++)
      {
        if (props[p].klen == rkl && memcmp(props[p].key, rk, rkl) == 0)
        {
          props[p].req = true;
          found = true;
          break;
        }
      }
      if (!found)
      {
        if (!allow_add)
          return free(props),
                 schema_fail(ctx, "schema: required property '%s' is forbidden by additionalProperties: false", rk), -1;
        props[np++] = (PropEntry){rk, rkl, add_schema, true};
      }
    }
  }

  const int32_t ws = schema_r_ws(ctx);
  if (ws < 0)
    return free(props), -1;

  int32_t r_extra_kv = -1;
  if (allow_add)
  {
    const int32_t r_str = schema_r_string(ctx);
    r_add_val = add_schema ? schema_compile_node(ctx, add_schema, -1) : schema_r_value(ctx);
    r_extra_kv = gram_build_rule(ctx->b);
    if (r_str < 0 || r_add_val < 0 || r_extra_kv < 0)
      return free(props), -1;
    const GramElem ekv[5] = {gram_elem_rule(r_str), gram_elem_rule(ws), gram_build_lit(ctx->b, ":", 1),
                             gram_elem_rule(ws), gram_elem_rule(r_add_val)};
    if (!gram_build_add_alt(ctx->b, r_extra_kv, ekv, 5))
      return free(props), -1;
  }

  /* Compile each declared property's kv rule */
  int32_t *kv_rules = np ? calloc(np, sizeof *kv_rules) : NULL;
  if (np && !kv_rules)
    return free(props), schema_fail(ctx, "schema: out of memory"), -1;

  for (size_t i = 0; i < np; i++)
  {
    const int32_t r_val = props[i].sub_schema ? schema_compile_node(ctx, props[i].sub_schema, -1) : schema_r_value(ctx);
    if (r_val < 0)
      return free(kv_rules), free(props), -1;
    const int32_t r_kv = gram_build_rule(ctx->b);
    if (r_kv < 0)
      return free(kv_rules), free(props), -1;

    JsonBuf kb = {0};
    json_dump_string(&kb, props[i].key, props[i].klen);
    if (kb.oom || !kb.p)
      return free(kb.p), free(kv_rules), free(props), schema_fail(ctx, "schema: out of memory"), -1;
    const GramElem kv[5] = {gram_build_lit(ctx->b, kb.p, kb.n), gram_elem_rule(ws), gram_build_lit(ctx->b, ":", 1),
                            gram_elem_rule(ws), gram_elem_rule(r_val)};
    free(kb.p);
    if (!gram_build_add_alt(ctx->b, r_kv, kv, 5))
      return free(kv_rules), free(props), -1;
    kv_rules[i] = r_kv;
  }

  /* 2-state O(N) suffix chain: s0[i] (no comma yet), s1[i] (comma required before next prop) */
  int32_t *s0 = calloc(np + 1u, sizeof *s0);
  int32_t *s1 = calloc(np + 1u, sizeof *s1);
  if (!s0 || !s1)
    return free(s0), free(s1), free(kv_rules), free(props), schema_fail(ctx, "schema: out of memory"), -1;

  for (size_t i = 0; i <= np; i++)
  {
    s0[i] = gram_build_rule(ctx->b);
    s1[i] = gram_build_rule(ctx->b);
    if (s0[i] < 0 || s1[i] < 0)
      return free(s0), free(s1), free(kv_rules), free(props), -1;
  }

  /* Tail i == np (additionalProperties) */
  if (!gram_build_add_alt(ctx->b, s0[np], NULL, 0) || !gram_build_add_alt(ctx->b, s1[np], NULL, 0))
    return free(s0), free(s1), free(kv_rules), free(props), -1;
  if (allow_add)
  {
    const GramElem e0[2] = {gram_elem_rule(r_extra_kv), gram_elem_rule(s1[np])};
    const GramElem e1[5] = {gram_elem_rule(ws), gram_build_lit(ctx->b, ",", 1), gram_elem_rule(ws),
                            gram_elem_rule(r_extra_kv), gram_elem_rule(s1[np])};
    if (!gram_build_add_alt(ctx->b, s0[np], e0, 2) || !gram_build_add_alt(ctx->b, s1[np], e1, 5))
      return free(s0), free(s1), free(kv_rules), free(props), -1;
  }

  /* Steps i = 0 .. np - 1 */
  for (size_t i = 0; i < np; i++)
  {
    const GramElem take0[2] = {gram_elem_rule(kv_rules[i]), gram_elem_rule(s1[i + 1u])};
    const GramElem take1[5] = {gram_elem_rule(ws), gram_build_lit(ctx->b, ",", 1), gram_elem_rule(ws),
                               gram_elem_rule(kv_rules[i]), gram_elem_rule(s1[i + 1u])};
    if (!gram_build_add_alt(ctx->b, s0[i], take0, 2) || !gram_build_add_alt(ctx->b, s1[i], take1, 5))
      return free(s0), free(s1), free(kv_rules), free(props), -1;
    if (!props[i].req)
    {
      const GramElem skip0 = gram_elem_rule(s0[i + 1u]);
      const GramElem skip1 = gram_elem_rule(s1[i + 1u]);
      if (!gram_build_add_alt(ctx->b, s0[i], &skip0, 1) || !gram_build_add_alt(ctx->b, s1[i], &skip1, 1))
        return free(s0), free(s1), free(kv_rules), free(props), -1;
    }
  }

  const int32_t r = gram_build_rule(ctx->b);
  if (r < 0)
    return free(s0), free(s1), free(kv_rules), free(props), -1;
  const GramElem obj_e[5] = {gram_build_lit(ctx->b, "{", 1), gram_elem_rule(ws), gram_elem_rule(s0[0]),
                             gram_elem_rule(ws), gram_build_lit(ctx->b, "}", 1)};
  const bool ok = gram_build_add_alt(ctx->b, r, obj_e, 5);
  free(s0), free(s1), free(kv_rules), free(props);
  return ok ? r : -1;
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
