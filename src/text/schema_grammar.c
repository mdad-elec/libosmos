/* Main fail-closed JSON Schema -> CFG node driver & public entry points (schema_grammar.h) */
#include "schema_impl.h"

#include <stdlib.h>
#include <string.h>

void schema_ctx_init(SchemaCtx *ctx, GrammarBuilder *b, const Json *root)
{
  memset(ctx, 0, sizeof *ctx);
  ctx->b = b;
  ctx->root = root;
  for (int i = 0; i < SCHEMA_PRIMS; i++)
    ctx->local_slots[i] = -1;
}

int32_t schema_ctx_end(SchemaCtx *ctx, int32_t rule, char err[OSMOS_ERR])
{
  for (size_t i = 0; i < ctx->n_kept; i++)
    json_free(ctx->kept[i]);
  free(ctx->kept);
  if (gram_build_ok(ctx->b))
    return rule;
  return osmos_fail(err, "%s", gram_build_why(ctx->b)), -1;
}

Json *schema_keep(SchemaCtx *ctx, Json *j)
{
  if (!j)
    return NULL;
  if (ctx->n_kept == ctx->cap_kept)
  {
    const size_t nc = ctx->cap_kept ? ctx->cap_kept * 2u : 16u;
    Json **k = realloc(ctx->kept, nc * sizeof *k);
    if (!k)
      return json_free(j), schema_fail(ctx, "schema: out of memory"), NULL;
    ctx->kept = k, ctx->cap_kept = nc;
  }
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

/* an enum's values, matching mask and sibling constraints: scalars factored, arrays/objects written out */
static void add_enum(SchemaCtx *ctx, int32_t r, const Json *schema, const Json *en, uint32_t mask)
{
  if (en->type != JSON_ARRAY || !en->n)
  {
    schema_fail(ctx, "schema: 'enum' must be a non-empty array");
    return;
  }
  JsonBuf *text = calloc(en->n, sizeof *text);
  GramLitAlt *alts = calloc(en->n, sizeof *alts);
  size_t n = 0;
  bool any = false, oom = !text || !alts;
  for (size_t i = 0; !oom && gram_build_ok(ctx->b) && i < en->n; i++)
  {
    const Json *v = en->item[i];
    if (!schema_json_matches_type_mask(v, mask) || !schema_val_matches_siblings(ctx, schema, v))
      continue;
    any = true;
    if (v->type == JSON_ARRAY || v->type == JSON_OBJECT)
    {
      gram_build_alt(ctx->b, r);
      schema_put_const(ctx, r, v);
      continue;
    }
    if (v->type == JSON_STRING)
      (void)schema_json_dump_restricted(ctx, &text[n], v->s, v->len);
    else
      json_dump(&text[n], v);
    oom = text[n].oom || !text[n].p;
    alts[n] = (GramLitAlt){.s = text[n].p, .len = text[n].n}, n++;
  }
  if (oom)
    schema_fail(ctx, "schema: out of memory");
  else if (!any && gram_build_ok(ctx->b))
    schema_fail(ctx, "schema: no 'enum' value satisfies schema constraints");
  else if (gram_build_ok(ctx->b))
    gram_build_add_lit_alts(ctx->b, r, alts, n);
  for (size_t i = 0; i < n; i++)
    free(text[i].p);
  free(text), free(alts);
}

static void add_const(SchemaCtx *ctx, int32_t r, const Json *schema, const Json *v, const Json *en, uint32_t mask)
{
  bool in_enum = !en;
  for (size_t i = 0; en && en->type == JSON_ARRAY && i < en->n; i++)
    in_enum |= schema_json_equal(v, en->item[i]);
  if (!in_enum)
    schema_fail(ctx, "schema: 'const' value is not in 'enum'");
  if (!schema_json_matches_type_mask(v, mask))
    schema_fail(ctx, "schema: 'const' value does not match 'type'");
  if (gram_build_ok(ctx->b) && !schema_val_matches_siblings(ctx, schema, v))
    schema_fail(ctx, "schema: 'const' value violates sibling schema constraints");
  gram_build_alt(ctx->b, r);
  schema_put_const(ctx, r, v);
}

static int32_t type_rule(SchemaCtx *ctx, const Json *schema, uint32_t type)
{
  switch (type)
  {
  case TY_OBJECT:
    return schema_compile_object(ctx, schema);
  case TY_ARRAY:
    return schema_compile_array(ctx, schema);
  case TY_STRING:
    return schema_compile_string(ctx, schema);
  case TY_NUMBER:
    return schema_compile_number(ctx, schema, false);
  case TY_INTEGER:
    return schema_compile_number(ctx, schema, true);
  case TY_BOOLEAN:
    return schema_prim(ctx, PRIM_BOOLEAN);
  default:
    return schema_prim(ctx, PRIM_NULL);
  }
}

/* schema's values, as r's alternatives */
static void add_node(SchemaCtx *ctx, const Json *schema, int32_t r)
{
  GrammarBuilder *b = ctx->b;
  if (!schema_validate_keywords(ctx, schema))
    return;
  if (schema->type == JSON_FALSE)
  {
    schema_fail(ctx, "schema: false schema accepts no JSON values");
    return;
  }
  const Json *ref = json_get(schema, "$ref"), *any = json_get(schema, "anyOf"), *one = json_get(schema, "oneOf");
  if (ref && ref->type == JSON_STRING && !memchr(ref->s, '\0', ref->len) && !has_validation_siblings(schema, "$ref"))
  {
    const Json *target = schema_resolve_ref(ctx, ref->s);
    if (target)
      GRAM_ALT(b, r, gram_elem_rule(schema_compile_node(ctx, target)));
    return;
  }
  if (ref || json_get(schema, "allOf"))
  {
    const Json *merged = schema_keep(ctx, schema_resolve_and_flatten(ctx, schema, 0));
    if (merged)
      add_node(ctx, merged, r);
    return;
  }
  const Json *cv = json_get(schema, "const"), *en = json_get(schema, "enum");
  if ((any || one) && !cv && !en)
  {
    const Json *alts = any ? any : one;
    const char *kw = any ? "anyOf" : "oneOf";
    if (any && one)
      schema_fail(ctx, "schema: combining both 'anyOf' and 'oneOf' in one schema is not supported");
    if (alts->type != JSON_ARRAY || !alts->n)
    {
      schema_fail(ctx, "schema: '%s' must be a non-empty array", kw);
      return;
    }
    const Json *base = has_validation_siblings(schema, kw) ? schema_keep(ctx, schema_without(ctx, schema, kw)) : NULL;
    const Json **eff = calloc(alts->n, sizeof *eff);
    if (!eff)
    {
      schema_fail(ctx, "schema: out of memory");
      return;
    }
    for (size_t i = 0; gram_build_ok(b) && i < alts->n; i++)
      eff[i] = base ? schema_keep(ctx, schema_merge_two(ctx, base, alts->item[i], 0)) : alts->item[i];
    if (gram_build_ok(b) && one)
      (void)schema_check_oneof_disjoint(ctx, eff, alts->n);
    for (size_t i = 0; gram_build_ok(b) && i < alts->n; i++)
      if (eff[i])
        GRAM_ALT(b, r, gram_elem_rule(schema_compile_node(ctx, eff[i])));
    free(eff);
    return;
  }

  uint32_t mask = TY_ALL;
  if (!schema_type_mask(ctx, schema, &mask))
    return;
  const uint32_t said = json_get(schema, "type") ? mask : TY_ALL;
  if (cv)
    add_const(ctx, r, schema, cv, en, said);
  else if (en)
    add_enum(ctx, r, schema, en, said);
  else if (mask == TY_ALL && !has_validation_siblings(schema, NULL))
    GRAM_ALT(b, r, gram_elem_rule(schema_prim(ctx, PRIM_VALUE)));
  else
    for (uint32_t t = 1u; t < TY_ALL && gram_build_ok(b); t <<= 1)
      if ((mask & t) && !(t == TY_INTEGER && (mask & TY_NUMBER))) /* a number may be an integer */
        GRAM_ALT(b, r, gram_elem_rule(type_rule(ctx, schema, t)));
}

int32_t schema_compile_node(SchemaCtx *ctx, const Json *schema)
{
  if (ctx->depth == SCHEMA_MAX_DEPTH)
    schema_fail(ctx, "schema: nesting depth exceeds %u", SCHEMA_MAX_DEPTH);
  if (!gram_build_ok(ctx->b))
    return -1;
  /* a schema's rule is known before it is compiled: a $ref may lead back to it */
  for (uint32_t i = 0; i < ctx->n_memo; i++)
    if (ctx->memo[i].node == schema)
      return ctx->memo[i].rule;
  const int32_t r = gram_build_rule(ctx->b);
  if (ctx->n_memo < SCHEMA_MAX_MEMO)
    ctx->memo[ctx->n_memo++] = (SchemaMemo){schema, r};
  ctx->depth++;
  add_node(ctx, schema, r);
  ctx->depth--;
  return r;
}

/* ---- Public Entry Points ---- */

int32_t schema_compile_sub_into(GrammarBuilder *b, const Json *root, const Json *schema, char err[OSMOS_ERR])
{
  SchemaCtx ctx;
  schema_ctx_init(&ctx, b, root);
  return schema_ctx_end(&ctx, schema_compile_node(&ctx, schema), err);
}

int32_t schema_compile_into(GrammarBuilder *b, const Json *schema, char err[OSMOS_ERR])
{
  return schema_compile_sub_into(b, schema, schema, err);
}

int32_t schema_compile_json_object_into(GrammarBuilder *b, char err[OSMOS_ERR])
{
  SchemaCtx ctx;
  schema_ctx_init(&ctx, b, NULL);
  return schema_ctx_end(&ctx, schema_prim(&ctx, PRIM_OBJECT), err);
}

GrammarIr *schema_compile_ir(const Json *schema, bool json_object_only, const int32_t *stops, uint32_t n_stops,
                             char err[OSMOS_ERR])
{
  osmos_clear(err);
  GrammarBuilder *b = gram_build_create();
  if (!b)
    return osmos_fail(err, "schema: out of memory"), NULL;
  const int32_t root = gram_build_rule(b), ws = gram_build_ws(b);
  const int32_t body = json_object_only ? schema_compile_json_object_into(b, err) : schema_compile_into(b, schema, err);
  GRAM_ALT(b, root, gram_elem_rule(ws), gram_elem_rule(body), gram_elem_rule(ws));
  gram_build_set_mode(b, GRAM_MODE_CFG, root);
  for (uint32_t i = 0; i < n_stops; i++)
    gram_build_add_stop(b, stops[i]);
  GrammarIr *ir = gram_build_finish(b, err);
  gram_build_destroy(b);
  return ir;
}
