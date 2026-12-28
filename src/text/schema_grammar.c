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

void schema_ctx_init(SchemaCtx *ctx, GrammarBuilder *b, const Json *root, char err[OSMOS_ERR])
{
  memset(ctx, 0, sizeof *ctx);
  ctx->b = b;
  ctx->root = root;
  ctx->err = err;
  ctx->p = (SchemaPrims *)gram_build_slots(b);
}

void schema_ctx_free(SchemaCtx *ctx)
{
  for (size_t i = 0; i < ctx->n_kept; i++)
    json_free(ctx->kept[i]);
  free(ctx->kept);
}

int32_t schema_ctx_end(SchemaCtx *ctx, int32_t rule)
{
  /* a cap reached is the reason, whatever failed after it */
  if (rule < 0 && !gram_build_ok(ctx->b))
    osmos_fail(ctx->err, "schema: too large: %s", gram_build_why(ctx->b));
  else if (rule < 0 && !ctx->err[0])
    osmos_fail(ctx->err, "schema: failed to compile JSON Schema");
  schema_ctx_free(ctx);
  return rule;
}

Json *schema_keep(SchemaCtx *ctx, Json *j)
{
  Json **k = j ? realloc(ctx->kept, (ctx->n_kept + 1u) * sizeof *k) : NULL;
  if (!k)
    return json_free(j), schema_fail(ctx, "schema: out of memory"), NULL;
  ctx->kept = k;
  return ctx->kept[ctx->n_kept++] = j;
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

Json *schema_without(SchemaCtx *ctx, const Json *obj, const char *kw)
{
  Json *out = calloc(1, sizeof *out);
  if (!out)
    return schema_fail(ctx, "schema: out of memory"), NULL;
  out->type = JSON_OBJECT;
  for (size_t i = 0; i < obj->n; i++)
  {
    const char *k = obj->key[i];
    if (!strcmp(k, kw) || schema_is_meta_keyword(k) || !strcmp(k, "$defs") || !strcmp(k, "definitions"))
      continue;
    if (!schema_json_obj_set(out, k, schema_json_clone(obj->item[i])))
      return json_free(out), schema_fail(ctx, "schema: out of memory"), NULL;
  }
  return out;
}

static bool has_any(const Json *schema, const char *const *kw)
{
  for (; *kw; kw++)
    if (json_get(schema, *kw))
      return true;
  return false;
}

bool schema_type_mask(SchemaCtx *ctx, const Json *schema, uint32_t *mask)
{
  const Json *type = json_get(schema, "type");
  if (type)
    return schema_parse_type_mask(ctx, type, mask);
  /* no type named: the one its keywords are for, or any */
  static const struct
  {
    uint32_t type;
    const char *kw[5];
  } FOR[] = {
      {TY_OBJECT, {"properties", "required", "additionalProperties"}},
      {TY_ARRAY, {"items", "prefixItems", "minItems", "maxItems"}},
      {TY_STRING, {"minLength", "maxLength", "pattern", "format"}},
      {TY_NUMBER, {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"}},
  };
  uint32_t named = 0;
  for (size_t i = 0; i < sizeof FOR / sizeof FOR[0]; i++)
    if (has_any(schema, FOR[i].kw))
      named |= FOR[i].type;
  *mask = named && !(named & (named - 1u)) ? named : TY_ALL;
  return true;
}

/* an enum's values: the scalars factored, an array or object by its own rule */
static bool add_enum(SchemaCtx *ctx, int32_t r, const Json *en, const uint32_t *mask)
{
  GramLitAlt *alts = calloc(en->n, sizeof *alts);
  if (!alts)
    return schema_fail(ctx, "schema: out of memory"), false;
  size_t n = 0;
  bool ok = true, any = false;
  for (size_t i = 0; ok && i < en->n; i++)
  {
    const Json *v = en->item[i];
    if (mask && !schema_json_matches_type_mask(v, *mask))
      continue;
    any = true;
    if (v->type == JSON_ARRAY || v->type == JSON_OBJECT)
    {
      const int32_t rc = schema_compile_json_const(ctx, v);
      const GramElem e = gram_elem_rule(rc);
      ok = rc >= 0 && gram_build_add_alt(ctx->b, r, &e, 1);
      continue;
    }
    JsonBuf b = {0};
    json_dump(&b, v);
    if (b.oom || !b.p)
      free(b.p), schema_fail(ctx, "schema: out of memory"), ok = false;
    else
      alts[n++] = (GramLitAlt){.s = b.p, .len = b.n};
  }
  if (ok && !any)
    schema_fail(ctx, "schema: no 'enum' value matches 'type'"), ok = false;
  ok = ok && gram_build_add_lit_alts(ctx->b, r, alts, n);
  for (size_t i = 0; i < n; i++)
    free((char *)alts[i].s);
  free(alts);
  return ok;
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
    const Json *merged = schema_keep(ctx, schema_resolve_and_flatten(ctx, schema, 0));
    if (merged)
      result = compile_node_body(ctx, merged, dst_rule);
    goto done;
  }

  /* 2. allOf handling */
  if (json_get(schema, "allOf"))
  {
    const Json *merged = schema_keep(ctx, schema_resolve_and_flatten(ctx, schema, 0));
    if (merged)
      result = compile_node_body(ctx, merged, dst_rule);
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
    const Json *base = NULL;
    if (has_validation_siblings(schema, u_kw) && !(base = schema_keep(ctx, schema_without(ctx, schema, u_kw))))
      goto done;
    const int32_t r = dst_rule >= 0 ? dst_rule : gram_build_rule(ctx->b);
    if (r < 0)
      goto done;
    for (size_t i = 0; i < j_union->n; i++)
    {
      const Json *alt = base ? schema_keep(ctx, schema_merge_two(ctx, base, j_union->item[i], 0)) : j_union->item[i];
      const int32_t sub = alt ? schema_compile_node(ctx, alt, -1) : -1;
      const GramElem e = gram_elem_rule(sub);
      if (sub < 0 || !gram_build_add_alt(ctx->b, r, &e, 1))
        goto done;
    }
    result = r;
    goto done;
  }

  /* 4. The types allowed */
  uint32_t type_mask = 0;
  const Json *j_type = json_get(schema, "type");
  if (!schema_type_mask(ctx, schema, &type_mask))
    goto done;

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
    if (!add_enum(ctx, r, j_enum, j_type ? &type_mask : NULL))
      goto done;
    result = r;
    goto done;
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
  schema_ctx_init(&ctx, b, root ? root : schema, err);
  return schema_ctx_end(&ctx, schema_compile_node(&ctx, schema, -1));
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
  schema_ctx_init(&ctx, b, NULL, err);
  return schema_ctx_end(&ctx, schema_r_object(&ctx));
}

GrammarIr *schema_compile_ir(const Json *schema, bool json_object_only, const int32_t *stops, uint32_t n_stops,
                             char err[OSMOS_ERR])
{
  osmos_clear(err);
  GrammarBuilder *b = gram_build_create();
  if (!b)
    return osmos_fail(err, "schema: out of memory"), NULL;

  SchemaCtx ctx;
  schema_ctx_init(&ctx, b, schema, err);
  const int32_t ws = schema_r_ws(&ctx);
  const int32_t body =
      schema_ctx_end(&ctx, json_object_only ? schema_r_object(&ctx) : schema_compile_node(&ctx, schema, -1));
  if (ws < 0 || body < 0)
    return gram_build_destroy(b), NULL;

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
