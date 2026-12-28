/* Main fail-closed JSON Schema -> CFG node driver & public entry points (schema_grammar.h) */
#include "schema_impl.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void schema_fail(SchemaCtx *ctx, const char *fmt, ...)
{
  if (!ctx || ctx->failed)
    return;
  ctx->failed = true;
  if (!ctx->err)
    return;
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(ctx->err, OSMOS_ERR, fmt, ap);
  va_end(ap);
}

static void ctx_init(SchemaCtx *ctx, GrammarBuilder *b, const Json *root, char err[OSMOS_ERR])
{
  memset(ctx, 0, sizeof *ctx);
  ctx->b = b;
  ctx->root = root;
  ctx->err = err;
  ctx->r_ws = ctx->r_value = ctx->r_object = ctx->r_array = ctx->r_string = -1;
  ctx->r_str_body = ctx->r_str_any = ctx->r_str_char = ctx->r_esc = -1;
  ctx->r_number = ctx->r_integer = ctx->r_boolean = ctx->r_null = -1;
  ctx->r_digit = ctx->r_digit19 = ctx->r_digits = ctx->r_digits1 = -1;
  ctx->r_zero_star = ctx->r_zero_plus = ctx->r_frac_pos = -1;
  ctx->c_jstr_unesc = ctx->c_utf8_all = -1;
}

/* ---- Main Recursive Node Compiler ---- */

static bool has_validation_siblings(const Json *obj, const char *skip_kw)
{
  for (size_t i = 0; i < obj->n; i++)
  {
    const char *k = obj->key[i];
    if (schema_is_meta_keyword(k) || !strcmp(k, "$defs") || !strcmp(k, "definitions") || (skip_kw && !strcmp(k, skip_kw)))
      continue;
    return true;
  }
  return false;
}

static int32_t compile_node_body(SchemaCtx *ctx, const Json *schema, int32_t dst_rule)
{
  if (ctx->failed)
    return -1;
  if (++ctx->depth > SCHEMA_MAX_DEPTH)
    return schema_fail(ctx, "schema: nesting depth exceeds %u", SCHEMA_MAX_DEPTH), -1;

  int32_t result = -1;

  if (!schema_validate_keywords(ctx, schema))
    goto done;

  /* Boolean schemas */
  if (schema->type == JSON_TRUE)
  {
    const int32_t rv = schema_r_value(ctx);
    if (rv < 0)
      goto done;
    if (dst_rule >= 0)
    {
      const GramElem e = gram_elem_rule(rv);
      result = gram_build_add_alt(ctx->b, dst_rule, &e, 1) ? dst_rule : -1;
    }
    else
      result = rv;
    goto done;
  }
  if (schema->type == JSON_FALSE)
  {
    schema_fail(ctx, "schema: false schema accepts no JSON values");
    goto done;
  }

  /* 1. $ref handling (with memoization for recursive schemas!) */
  const Json *j_ref = json_get(schema, "$ref");
  if (j_ref)
  {
    if (j_ref->type != JSON_STRING)
    {
      schema_fail(ctx, "schema: '$ref' must be a string");
      goto done;
    }
    if (!has_validation_siblings(schema, "$ref"))
    {
      const Json *target = schema_resolve_ref(ctx, j_ref->s);
      if (!target)
        goto done;
      const int32_t r_target = schema_compile_node(ctx, target, -1);
      if (r_target < 0)
        goto done;
      if (dst_rule >= 0)
      {
        const GramElem e = gram_elem_rule(r_target);
        result = gram_build_add_alt(ctx->b, dst_rule, &e, 1) ? dst_rule : -1;
      }
      else
        result = r_target;
      goto done;
    }
    /* $ref with sibling validation keywords: merge and compile */
    Json *merged = schema_resolve_and_flatten(ctx, schema, 0);
    if (!merged)
      goto done;
    result = compile_node_body(ctx, merged, dst_rule);
    json_free(merged);
    goto done;
  }

  /* 2. allOf handling */
  if (json_get(schema, "allOf"))
  {
    Json *merged = schema_resolve_and_flatten(ctx, schema, 0);
    if (!merged)
      goto done;
    result = compile_node_body(ctx, merged, dst_rule);
    json_free(merged);
    goto done;
  }

  /* 3. anyOf / oneOf handling */
  const Json *j_any = json_get(schema, "anyOf");
  const Json *j_one = json_get(schema, "oneOf");
  if (j_any && j_one)
  {
    schema_fail(ctx, "schema: combining both 'anyOf' and 'oneOf' in one schema is not supported");
    goto done;
  }
  const Json *j_union = j_any ? j_any : j_one;
  const char *u_kw = j_any ? "anyOf" : "oneOf";
  if (j_union)
  {
    if (j_union->type != JSON_ARRAY || j_union->n == 0)
    {
      schema_fail(ctx, "schema: '%s' must be a non-empty array", u_kw);
      goto done;
    }
    const bool has_sib = has_validation_siblings(schema, u_kw);
    Json *sib_base = NULL;
    if (has_sib)
    {
      sib_base = calloc(1, sizeof *sib_base);
      if (!sib_base)
      {
        schema_fail(ctx, "schema: out of memory");
        goto done;
      }
      sib_base->type = JSON_OBJECT;
      for (size_t i = 0; i < schema->n; i++)
      {
        if (!strcmp(schema->key[i], u_kw) || schema_is_meta_keyword(schema->key[i]) ||
            !strcmp(schema->key[i], "$defs") || !strcmp(schema->key[i], "definitions"))
          continue;
        if (!schema_json_obj_set(sib_base, schema->key[i], schema_json_clone(schema->item[i])))
        {
          json_free(sib_base);
          schema_fail(ctx, "schema: out of memory");
          goto done;
        }
      }
    }
    const int32_t r = dst_rule >= 0 ? dst_rule : gram_build_rule(ctx->b);
    if (r < 0)
    {
      json_free(sib_base);
      goto done;
    }
    for (size_t i = 0; i < j_union->n; i++)
    {
      int32_t sub = -1;
      if (sib_base)
      {
        Json *m = schema_merge_two(ctx, sib_base, j_union->item[i], 0);
        if (!m)
        {
          json_free(sib_base);
          goto done;
        }
        sub = compile_node_body(ctx, m, -1);
        json_free(m);
      }
      else
        sub = schema_compile_node(ctx, j_union->item[i], -1);
      if (sub < 0)
      {
        json_free(sib_base);
        goto done;
      }
      const GramElem e = gram_elem_rule(sub);
      if (!gram_build_add_alt(ctx->b, r, &e, 1))
      {
        json_free(sib_base);
        goto done;
      }
    }
    json_free(sib_base);
    result = r;
    goto done;
  }

  /* 4. Optional type filter */
  uint32_t type_mask = 0;
  const Json *j_type = json_get(schema, "type");
  if (j_type)
  {
    if (!schema_parse_type_mask(ctx, j_type, &type_mask))
      goto done;
  }

  /* 5. const / enum */
  const Json *j_const = json_get(schema, "const");
  const Json *j_enum = json_get(schema, "enum");
  if (j_const)
  {
    if (j_type && !schema_json_matches_type_mask(j_const, type_mask))
    {
      schema_fail(ctx, "schema: 'const' value does not match 'type'");
      goto done;
    }
    if (j_enum)
    {
      if (j_enum->type != JSON_ARRAY)
      {
        schema_fail(ctx, "schema: 'enum' must be an array");
        goto done;
      }
      bool in_enum = false;
      for (size_t i = 0; i < j_enum->n; i++)
        if (schema_json_equal(j_const, j_enum->item[i]))
          in_enum = true;
      if (!in_enum)
      {
        schema_fail(ctx, "schema: 'const' value is not in 'enum'");
        goto done;
      }
    }
    const int32_t rc = schema_compile_json_const(ctx, j_const);
    if (rc < 0)
      goto done;
    if (dst_rule >= 0)
    {
      const GramElem e = gram_elem_rule(rc);
      result = gram_build_add_alt(ctx->b, dst_rule, &e, 1) ? dst_rule : -1;
    }
    else
      result = rc;
    goto done;
  }
  if (j_enum)
  {
    if (j_enum->type != JSON_ARRAY || j_enum->n == 0)
    {
      schema_fail(ctx, "schema: 'enum' must be a non-empty array");
      goto done;
    }
    const int32_t r = dst_rule >= 0 ? dst_rule : gram_build_rule(ctx->b);
    if (r < 0)
      goto done;
    uint32_t added = 0;
    for (size_t i = 0; i < j_enum->n; i++)
    {
      if (j_type && !schema_json_matches_type_mask(j_enum->item[i], type_mask))
        continue;
      const int32_t rc = schema_compile_json_const(ctx, j_enum->item[i]);
      if (rc < 0)
        goto done;
      const GramElem e = gram_elem_rule(rc);
      if (!gram_build_add_alt(ctx->b, r, &e, 1))
        goto done;
      added++;
    }
    if (added == 0)
    {
      schema_fail(ctx, "schema: no 'enum' value matches 'type'");
      goto done;
    }
    result = r;
    goto done;
  }

  /* 6. Infer type when 'type' is omitted */
  if (!j_type)
  {
    const bool has_obj = json_get(schema, "properties") || json_get(schema, "required") ||
                         json_get(schema, "additionalProperties");
    const bool has_arr = json_get(schema, "items") || json_get(schema, "prefixItems") || json_get(schema, "minItems") ||
                         json_get(schema, "maxItems");
    const bool has_str = json_get(schema, "minLength") || json_get(schema, "maxLength") ||
                         json_get(schema, "pattern") || json_get(schema, "format");
    const bool has_num = json_get(schema, "minimum") || json_get(schema, "maximum") ||
                         json_get(schema, "exclusiveMinimum") || json_get(schema, "exclusiveMaximum");
    const int families = (has_obj ? 1 : 0) + (has_arr ? 1 : 0) + (has_str ? 1 : 0) + (has_num ? 1 : 0);
    if (families == 0)
      type_mask = TY_ALL;
    else if (families == 1)
      type_mask = has_obj ? TY_OBJECT : has_arr ? TY_ARRAY : has_str ? TY_STRING : TY_NUMBER;
    else
      type_mask = TY_ALL;
  }

  /* If all types are allowed with no type-specific constraints -> schema_r_value */
  if (type_mask == TY_ALL && !has_validation_siblings(schema, NULL))
  {
    const int32_t rv = schema_r_value(ctx);
    if (rv < 0)
      goto done;
    if (dst_rule >= 0)
    {
      const GramElem e = gram_elem_rule(rv);
      result = gram_build_add_alt(ctx->b, dst_rule, &e, 1) ? dst_rule : -1;
    }
    else
      result = rv;
    goto done;
  }

  /* Single type fast path (no extra wrapper rule when dst_rule < 0) */
  if ((type_mask & (type_mask - 1u)) == 0)
  {
    int32_t sub = -1;
    if (type_mask == TY_OBJECT)
      sub = schema_compile_object(ctx, schema);
    else if (type_mask == TY_ARRAY)
      sub = schema_compile_array(ctx, schema);
    else if (type_mask == TY_STRING)
      sub = schema_compile_string(ctx, schema);
    else if (type_mask == TY_NUMBER)
      sub = schema_compile_number(ctx, schema);
    else if (type_mask == TY_INTEGER)
      sub = schema_compile_integer(ctx, schema);
    else if (type_mask == TY_BOOLEAN)
      sub = schema_r_boolean(ctx);
    else if (type_mask == TY_NULL)
      sub = schema_r_null(ctx);
    if (sub < 0)
      goto done;
    if (dst_rule >= 0)
    {
      const GramElem e = gram_elem_rule(sub);
      result = gram_build_add_alt(ctx->b, dst_rule, &e, 1) ? dst_rule : -1;
    }
    else
      result = sub;
    goto done;
  }

  /* Multiple types (e.g. ["string", "null"] or mixed) */
  {
    const int32_t r = dst_rule >= 0 ? dst_rule : gram_build_rule(ctx->b);
    if (r < 0)
      goto done;
    /* Note: if both TY_NUMBER and TY_INTEGER are set, TY_NUMBER already subsumes integer */
    const uint32_t eff = (type_mask & TY_NUMBER) ? (type_mask & ~TY_INTEGER) : type_mask;
    const uint32_t order[7] = {TY_OBJECT, TY_ARRAY, TY_STRING, TY_NUMBER, TY_INTEGER, TY_BOOLEAN, TY_NULL};
    for (int i = 0; i < 7; i++)
    {
      if (!(eff & order[i]))
        continue;
      int32_t sub = -1;
      if (order[i] == TY_OBJECT)
        sub = schema_compile_object(ctx, schema);
      else if (order[i] == TY_ARRAY)
        sub = schema_compile_array(ctx, schema);
      else if (order[i] == TY_STRING)
        sub = schema_compile_string(ctx, schema);
      else if (order[i] == TY_NUMBER)
        sub = schema_compile_number(ctx, schema);
      else if (order[i] == TY_INTEGER)
        sub = schema_compile_integer(ctx, schema);
      else if (order[i] == TY_BOOLEAN)
        sub = schema_r_boolean(ctx);
      else if (order[i] == TY_NULL)
        sub = schema_r_null(ctx);
      if (sub < 0)
        goto done;
      const GramElem e = gram_elem_rule(sub);
      if (!gram_build_add_alt(ctx->b, r, &e, 1))
        goto done;
    }
    result = r;
  }

done:
  ctx->depth--;
  return result;
}

int32_t schema_compile_node(SchemaCtx *ctx, const Json *schema, int32_t target_rule)
{
  if (ctx->failed)
    return -1;
  /* Memoize schema object nodes (supports cyclic recursive $ref cleanly!) */
  if (schema && schema->type == JSON_OBJECT && target_rule < 0)
  {
    for (uint32_t i = 0; i < ctx->n_memo; i++)
      if (ctx->memo[i].node == schema)
        return ctx->memo[i].rule;
    if (ctx->n_memo < SCHEMA_MAX_MEMO)
    {
      const int32_t r = gram_build_rule(ctx->b);
      if (r < 0)
        return schema_fail(ctx, "schema: grammar rule limit exceeded"), -1;
      ctx->memo[ctx->n_memo++] = (SchemaMemo){schema, r};
      return compile_node_body(ctx, schema, r);
    }
  }
  return compile_node_body(ctx, schema, target_rule);
}

/* ---- Public Entry Points ---- */

int32_t schema_compile_sub_into(GrammarBuilder *b, const Json *root, const Json *schema, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!b || !schema)
    return osmos_fail(err, "schema: null builder or schema"), -1;
  SchemaCtx ctx;
  ctx_init(&ctx, b, root ? root : schema, err);
  const int32_t r = schema_compile_node(&ctx, schema, -1);
  if (r < 0 && !err[0])
    osmos_fail(err, "schema: failed to compile JSON Schema");
  return r;
}

int32_t schema_compile_into(GrammarBuilder *b, const Json *schema, char err[OSMOS_ERR])
{
  return schema_compile_sub_into(b, schema, schema, err);
}

int32_t schema_compile_json_object_into(GrammarBuilder *b, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!b)
    return osmos_fail(err, "schema: null builder"), -1;
  SchemaCtx ctx;
  ctx_init(&ctx, b, NULL, err);
  const int32_t r = schema_r_object(&ctx);
  if (r < 0 && !err[0])
    osmos_fail(err, "schema: failed to compile json_object grammar");
  return r;
}

int32_t schema_compile_json_value_into(GrammarBuilder *b, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!b)
    return osmos_fail(err, "schema: null builder"), -1;
  SchemaCtx ctx;
  ctx_init(&ctx, b, NULL, err);
  const int32_t r = schema_r_value(&ctx);
  if (r < 0 && !err[0])
    osmos_fail(err, "schema: failed to compile json_value grammar");
  return r;
}

static bool contains_bytes(const char *hay, size_t hlen, const char *ndl, size_t nlen)
{
  if (!nlen || nlen > hlen)
    return false;
  for (size_t i = 0; i + nlen <= hlen; i++)
    if (memcmp(hay + i, ndl, nlen) == 0)
      return true;
  return false;
}

int32_t schema_compile_raw_string_sub_into(GrammarBuilder *b, const Json *root, const Json *schema,
                                           const char *forbid_close, size_t forbid_len, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!b || !schema)
    return osmos_fail(err, "schema: null builder or schema"), -1;
  SchemaCtx ctx;
  ctx_init(&ctx, b, root ? root : schema, err);

  Json *flat = schema_resolve_and_flatten(&ctx, schema, 0);
  if (!flat)
    return -1;
  if (flat->type != JSON_OBJECT)
  {
    json_free(flat);
    return osmos_fail(err, "schema: raw string schema must be an object"), -1;
  }

  int32_t result = -1;
  const Json *j_const = json_get(flat, "const");
  const Json *j_enum = json_get(flat, "enum");
  const Json *j_pat = json_get(flat, "pattern");
  const Json *j_fmt = json_get(flat, "format");
  const Json *j_min = json_get(flat, "minLength");
  const Json *j_max = json_get(flat, "maxLength");

  if (j_const)
  {
    if (j_const->type != JSON_STRING)
    {
      schema_fail(&ctx, "schema: raw string 'const' must be a string");
      goto done;
    }
    if (forbid_close && forbid_len && contains_bytes(j_const->s, j_const->len, forbid_close, forbid_len))
    {
      schema_fail(&ctx, "schema: const string contains XML closing delimiter");
      goto done;
    }
    const int32_t r = gram_build_rule(b);
    if (r < 0)
      goto done;
    if (j_const->len == 0)
      result = gram_build_add_alt(b, r, NULL, 0) ? r : -1;
    else
    {
      const GramElem e = gram_build_lit(b, j_const->s, j_const->len);
      result = gram_build_add_alt(b, r, &e, 1) ? r : -1;
    }
    goto done;
  }

  if (j_enum)
  {
    if (j_enum->type != JSON_ARRAY || j_enum->n == 0)
    {
      schema_fail(&ctx, "schema: 'enum' must be a non-empty array");
      goto done;
    }
    const int32_t r = gram_build_rule(b);
    if (r < 0)
      goto done;
    uint32_t added = 0;
    for (size_t i = 0; i < j_enum->n; i++)
    {
      if (j_enum->item[i]->type != JSON_STRING)
        continue;
      const char *sv = j_enum->item[i]->s;
      const size_t sl = j_enum->item[i]->len;
      if (forbid_close && forbid_len && contains_bytes(sv, sl, forbid_close, forbid_len))
        continue;
      if (sl == 0)
      {
        if (!gram_build_add_alt(b, r, NULL, 0))
          goto done;
      }
      else
      {
        const GramElem e = gram_build_lit(b, sv, sl);
        if (!gram_build_add_alt(b, r, &e, 1))
          goto done;
      }
      added++;
    }
    if (added == 0)
    {
      schema_fail(&ctx, "schema: no valid string enum value for raw XML parameter");
      goto done;
    }
    result = r;
    goto done;
  }

  uint32_t min_len = 0, max_len = 0;
  bool has_min = false, has_max = false;
  if (j_min)
  {
    if (!schema_parse_nonneg_int(&ctx, j_min, "minLength", SCHEMA_MAX_REPEAT, &min_len))
      goto done;
    has_min = (min_len > 0);
  }
  if (j_max)
  {
    if (!schema_parse_nonneg_int(&ctx, j_max, "maxLength", SCHEMA_MAX_REPEAT, &max_len))
      goto done;
    has_max = true;
  }
  if (has_min && has_max && min_len > max_len)
  {
    schema_fail(&ctx, "schema: minLength (%u) > maxLength (%u)", min_len, max_len);
    goto done;
  }
  if (j_pat && j_fmt)
  {
    schema_fail(&ctx, "schema: combining 'pattern' and 'format' is not supported");
    goto done;
  }
  if ((j_pat || j_fmt) && (has_min || has_max))
  {
    schema_fail(&ctx, "schema: combining 'pattern'/'format' with 'minLength'/'maxLength' is not supported");
    goto done;
  }

  if (j_fmt)
  {
    if (j_fmt->type != JSON_STRING)
    {
      schema_fail(&ctx, "schema: 'format' must be a string");
      goto done;
    }
    result = schema_compile_format(&ctx, j_fmt->s, true);
    goto done;
  }
  if (j_pat)
  {
    if (j_pat->type != JSON_STRING)
    {
      schema_fail(&ctx, "schema: 'pattern' must be a string");
      goto done;
    }
    result = schema_compile_pattern(&ctx, j_pat->s, j_pat->len, true);
    goto done;
  }

  if (!has_min && !has_max)
  {
    const int32_t r = gram_build_rule(b);
    if (r < 0)
      goto done;
    if (forbid_close && forbid_len)
    {
      const int32_t fb = gram_build_add_forbid(b, forbid_close, forbid_len);
      if (fb < 0)
        goto done;
      const GramElem e = gram_elem_forbid_star(fb);
      result = gram_build_add_alt(b, r, &e, 1) ? r : -1;
    }
    else
    {
      const int32_t ca = schema_c_utf8_all(&ctx);
      if (ca < 0)
        goto done;
      const GramElem e = gram_elem_utf8_star(ca);
      result = gram_build_add_alt(b, r, &e, 1) ? r : -1;
    }
    goto done;
  }

  /* Bounded raw UTF-8 string length */
  {
    const int32_t ca = schema_c_utf8_all(&ctx);
    const int32_t r_ch = gram_build_rule(b);
    if (ca < 0 || r_ch < 0)
      goto done;
    const GramElem ech = gram_elem_utf8_char(ca);
    if (!gram_build_add_alt(b, r_ch, &ech, 1))
      goto done;

    const int32_t r = gram_build_rule(b);
    if (r < 0)
      goto done;
    if (!has_max)
    {
      GramElem *seq = malloc(((size_t)min_len + 1u) * sizeof *seq);
      if (!seq)
      {
        schema_fail(&ctx, "schema: out of memory");
        goto done;
      }
      for (uint32_t i = 0; i < min_len; i++)
        seq[i] = gram_elem_rule(r_ch);
      if (forbid_close && forbid_len)
      {
        const int32_t fb = gram_build_add_forbid(b, forbid_close, forbid_len);
        if (fb < 0)
        {
          free(seq);
          goto done;
        }
        seq[min_len] = gram_elem_forbid_star(fb);
      }
      else
        seq[min_len] = gram_elem_utf8_star(ca);
      result = gram_build_add_alt(b, r, seq, min_len + 1u) ? r : -1;
      free(seq);
    }
    else
    {
      const uint32_t opt_n = max_len - min_len;
      int32_t r_opt = -1;
      for (uint32_t k = 0; k < opt_n; k++)
      {
        const int32_t rk = gram_build_rule(b);
        if (rk < 0 || !gram_build_add_alt(b, rk, NULL, 0))
          goto done;
        if (r_opt < 0)
        {
          const GramElem e = gram_elem_rule(r_ch);
          if (!gram_build_add_alt(b, rk, &e, 1))
            goto done;
        }
        else
        {
          const GramElem e[2] = {gram_elem_rule(r_ch), gram_elem_rule(r_opt)};
          if (!gram_build_add_alt(b, rk, e, 2))
            goto done;
        }
        r_opt = rk;
      }
      const uint32_t total = min_len + (r_opt >= 0 ? 1u : 0u);
      if (total == 0)
        result = gram_build_add_alt(b, r, NULL, 0) ? r : -1;
      else
      {
        GramElem *seq = malloc(total * sizeof *seq);
        if (!seq)
        {
          schema_fail(&ctx, "schema: out of memory");
          goto done;
        }
        uint32_t n = 0;
        for (uint32_t i = 0; i < min_len; i++)
          seq[n++] = gram_elem_rule(r_ch);
        if (r_opt >= 0)
          seq[n++] = gram_elem_rule(r_opt);
        result = gram_build_add_alt(b, r, seq, n) ? r : -1;
        free(seq);
      }
    }
  }

done:
  json_free(flat);
  if (result < 0 && !err[0])
    osmos_fail(err, "schema: failed to compile raw string schema");
  return result;
}

int32_t schema_compile_raw_string_into(GrammarBuilder *b, const Json *schema, const char *forbid_close,
                                       size_t forbid_len, char err[OSMOS_ERR])
{
  return schema_compile_raw_string_sub_into(b, schema, schema, forbid_close, forbid_len, err);
}

GrammarIr *schema_compile_ir(const Json *schema, bool json_object_only, const int32_t *stops, uint32_t n_stops,
                             char err[OSMOS_ERR])
{
  osmos_clear(err);
  GrammarBuilder *b = gram_build_create();
  if (!b)
    return osmos_fail(err, "schema: out of memory"), NULL;

  SchemaCtx ctx;
  ctx_init(&ctx, b, schema, err);
  const int32_t ws = schema_r_ws(&ctx);
  const int32_t body = json_object_only ? schema_r_object(&ctx) : schema_compile_node(&ctx, schema, -1);
  if (ws < 0 || body < 0)
  {
    gram_build_destroy(b);
    if (!err[0])
      osmos_fail(err, "schema: failed to compile schema");
    return NULL;
  }

  const int32_t root = gram_build_rule(b);
  const GramElem e[3] = {gram_elem_rule(ws), gram_elem_rule(body), gram_elem_rule(ws)};
  if (root < 0 || !gram_build_add_alt(b, root, e, 3) || !gram_build_set_mode(b, GRAM_MODE_CFG, root))
  {
    gram_build_destroy(b);
    return osmos_fail(err, "schema: grammar build failed"), NULL;
  }
  for (uint32_t i = 0; i < n_stops; i++)
    if (!gram_build_add_stop(b, stops[i]))
    {
      gram_build_destroy(b);
      return osmos_fail(err, "schema: failed to add stop token"), NULL;
    }

  GrammarIr *ir = gram_build_finish(b, err);
  gram_build_destroy(b);
  return ir;
}
