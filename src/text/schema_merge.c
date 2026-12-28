/* Fail-closed JSON Schema keyword allowlist, RFC 6901 $ref resolver, type masks, and allOf merger (schema_impl.h) */
#include "schema_impl.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---- Keyword Allowlist & Validation (Fail-Closed) ---- */

bool schema_is_meta_keyword(const char *k)
{
  static const char *const META[] = {"title",   "description", "default",    "examples", "$schema",
                                     "$id",     "$comment",    "deprecated", "readOnly", "writeOnly"};
  for (size_t i = 0; i < sizeof META / sizeof META[0]; i++)
    if (!strcmp(k, META[i]))
      return true;
  return false;
}

static bool is_supported_keyword(const char *k)
{
  static const char *const SUP[] = {
      "$defs",     "definitions", "$ref",       "type",       "enum",        "const",          "anyOf",
      "oneOf",     "allOf",       "properties", "required",   "additionalProperties",          "items",
      "prefixItems", "minItems",  "maxItems",   "minLength",  "maxLength",   "pattern",        "format",
      "minimum",   "maximum",     "exclusiveMinimum",         "exclusiveMaximum",
  };
  for (size_t i = 0; i < sizeof SUP / sizeof SUP[0]; i++)
    if (!strcmp(k, SUP[i]))
      return true;
  return false;
}

bool schema_validate_keywords(SchemaCtx *ctx, const Json *schema)
{
  if (!schema)
    return schema_fail(ctx, "schema: null schema"), false;
  if (schema->type == JSON_TRUE || schema->type == JSON_FALSE)
    return true;
  if (schema->type != JSON_OBJECT)
    return schema_fail(ctx, "schema: schema must be a JSON object or boolean"), false;
  for (size_t i = 0; i < schema->n; i++)
  {
    const char *k = schema->key[i];
    if (!schema_is_meta_keyword(k) && !is_supported_keyword(k))
      return schema_fail(ctx, "schema: unsupported JSON Schema keyword '%s'", k), false;
  }
  return true;
}

/* ---- Local JSON Pointer $ref Resolution (RFC 6901) ---- */

const Json *schema_resolve_ref(SchemaCtx *ctx, const char *ref)
{
  if (!ref || ref[0] != '#')
    return schema_fail(ctx, "schema: external $ref '%s' is not supported", ref ? ref : ""), NULL;
  if (ref[1] == '\0')
    return ctx->root;
  if (ref[1] != '/')
    return schema_fail(ctx, "schema: invalid JSON Pointer $ref '%s'", ref), NULL;

  const Json *cur = ctx->root;
  const char *p = ref + 2;
  while (cur)
  {
    const char *slash = strchr(p, '/');
    const size_t raw_len = slash ? (size_t)(slash - p) : strlen(p);
    char seg[256];
    size_t slen = 0;
    for (size_t i = 0; i < raw_len; i++)
    {
      if (slen + 1u >= sizeof seg)
        return schema_fail(ctx, "schema: $ref segment too long"), NULL;
      if (p[i] == '~' && i + 1u < raw_len)
      {
        if (p[i + 1u] == '1')
          seg[slen++] = '/', i++;
        else if (p[i + 1u] == '0')
          seg[slen++] = '~', i++;
        else
          return schema_fail(ctx, "schema: invalid escape in $ref '%s'", ref), NULL;
      }
      else
        seg[slen++] = p[i];
    }
    seg[slen] = '\0';

    if (cur->type == JSON_OBJECT)
      cur = json_get(cur, seg);
    else if (cur->type == JSON_ARRAY)
    {
      char *ep = NULL;
      unsigned long idx = strtoul(seg, &ep, 10);
      if (!seg[0] || !ep || *ep != '\0' || idx >= cur->n)
        cur = NULL;
      else
        cur = cur->item[idx];
    }
    else
      cur = NULL;

    if (!slash)
      break;
    p = slash + 1;
  }

  if (!cur)
    return schema_fail(ctx, "schema: unresolved $ref '%s'", ref), NULL;
  return cur;
}

/* ---- Type Bitmask Helpers ---- */

static const struct
{
  uint32_t bit;
  const char *name;
} TYPES[] = {
    {TY_OBJECT, "object"},   {TY_ARRAY, "array"},     {TY_STRING, "string"}, {TY_NUMBER, "number"},
    {TY_INTEGER, "integer"}, {TY_BOOLEAN, "boolean"}, {TY_NULL, "null"},
};
#define N_TYPES (sizeof TYPES / sizeof TYPES[0])

bool schema_parse_type_mask(SchemaCtx *ctx, const Json *j_type, uint32_t *out)
{
  Json *const *names = j_type->type == JSON_ARRAY ? j_type->item : (Json *const *)&j_type;
  const size_t n = j_type->type == JSON_ARRAY ? j_type->n : 1u;
  *out = 0;
  for (size_t i = 0; i < n && names[i]->type == JSON_STRING; i++)
  {
    size_t t = 0;
    while (t < N_TYPES && strcmp(names[i]->s, TYPES[t].name))
      t++;
    if (t == N_TYPES)
      return schema_fail(ctx, "schema: unknown type '%s'", names[i]->s), false;
    *out |= TYPES[t].bit;
    if (i + 1u == n)
      return true;
  }
  return schema_fail(ctx, "schema: 'type' must be a string or non-empty array of strings"), false;
}

bool schema_json_matches_type_mask(const Json *v, uint32_t mask)
{
  switch (v->type)
  {
  case JSON_OBJECT:
    return (mask & TY_OBJECT) != 0;
  case JSON_ARRAY:
    return (mask & TY_ARRAY) != 0;
  case JSON_STRING:
    return (mask & TY_STRING) != 0;
  case JSON_INT:
    return (mask & (TY_INTEGER | TY_NUMBER)) != 0;
  case JSON_FLOAT:
    if (mask & TY_NUMBER)
      return true;
    return (mask & TY_INTEGER) != 0 && isfinite(v->f) && floor(v->f) == v->f;
  case JSON_TRUE:
  case JSON_FALSE:
    return (mask & TY_BOOLEAN) != 0;
  case JSON_NULL:
    return (mask & TY_NULL) != 0;
  }
  return false;
}

/* Deep JSON equality (RFC 8259 value equality for enum/const intersection) */
bool schema_json_equal(const Json *a, const Json *b)
{
  if (!a || !b)
    return a == b;
  if ((a->type == JSON_INT || a->type == JSON_FLOAT) && (b->type == JSON_INT || b->type == JSON_FLOAT))
  {
    const double da = a->type == JSON_INT ? strtod(a->s, NULL) : a->f;
    const double db = b->type == JSON_INT ? strtod(b->s, NULL) : b->f;
    if (a->type == JSON_INT && b->type == JSON_INT)
      return strcmp(a->s, b->s) == 0;
    return da == db;
  }
  if (a->type != b->type)
    return false;
  switch (a->type)
  {
  case JSON_NULL:
  case JSON_FALSE:
  case JSON_TRUE:
    return true;
  case JSON_STRING:
    return a->len == b->len && memcmp(a->s, b->s, a->len) == 0;
  case JSON_ARRAY:
    if (a->n != b->n)
      return false;
    for (size_t i = 0; i < a->n; i++)
      if (!schema_json_equal(a->item[i], b->item[i]))
        return false;
    return true;
  case JSON_OBJECT:
    if (a->n != b->n)
      return false;
    for (size_t i = 0; i < a->n; i++)
    {
      const Json *bv = json_get(b, a->key[i]);
      if (!bv || !schema_json_equal(a->item[i], bv))
        return false;
    }
    return true;
  default:
    return false;
  }
}

/* ---- Exact Non-Negative Integer Keyword Helper ---- */

bool schema_parse_nonneg_int(SchemaCtx *ctx, const Json *j, const char *kw, uint32_t max_val, uint32_t *out)
{
  int64_t v = -1;
  if (j->type == JSON_INT)
  {
    char *ep = NULL;
    long long ll = strtoll(j->s, &ep, 10);
    if (!ep || *ep != '\0' || ll < 0)
      return schema_fail(ctx, "schema: '%s' must be a non-negative integer", kw), false;
    if ((unsigned long long)ll > max_val)
      return schema_fail(ctx, "schema: '%s' exceeds limit %u", kw, max_val), false;
    v = (int64_t)ll;
  }
  else if (j->type == JSON_FLOAT && isfinite(j->f) && j->f >= 0.0 && floor(j->f) == j->f)
  {
    if (j->f > (double)max_val)
      return schema_fail(ctx, "schema: '%s' exceeds limit %u", kw, max_val), false;
    v = (int64_t)j->f;
  }
  else
    return schema_fail(ctx, "schema: '%s' must be a non-negative integer", kw), false;
  *out = (uint32_t)v;
  return true;
}

/* ---- Deep Json Clone + allOf / Sibling Merger ---- */

Json *schema_json_clone(const Json *j)
{
  if (!j)
    return NULL;
  Json *c = calloc(1, sizeof *c);
  if (!c)
    return NULL;
  c->type = j->type;
  c->f = j->f;
  c->len = j->len;
  if (j->s)
  {
    c->s = malloc(j->len + 1u);
    if (!c->s)
      return json_free(c), NULL;
    memcpy(c->s, j->s, j->len + 1u);
  }
  if (j->n > 0)
  {
    const bool object = j->type == JSON_OBJECT;
    c->item = calloc(j->n, sizeof *c->item);
    c->key = object ? calloc(j->n, sizeof *c->key) : NULL;
    c->klen = object ? calloc(j->n, sizeof *c->klen) : NULL;
    if (!c->item || (object && (!c->key || !c->klen)))
      return json_free(c), NULL;
    c->n = j->n;
    for (size_t i = 0; i < j->n; i++)
    {
      if (j->type == JSON_OBJECT)
      {
        c->klen[i] = j->klen[i];
        c->key[i] = malloc(j->klen[i] + 1u);
        if (!c->key[i])
          return json_free(c), NULL;
        memcpy(c->key[i], j->key[i], j->klen[i] + 1u);
      }
      c->item[i] = schema_json_clone(j->item[i]);
      if (!c->item[i])
        return json_free(c), NULL;
    }
  }
  return c;
}

bool schema_json_obj_set(Json *obj, const char *key, Json *val)
{
  if (!obj || !val)
    return json_free(val), false;
  const size_t kl = strlen(key);
  for (size_t i = 0; i < obj->n; i++)
  {
    if (obj->klen[i] == kl && memcmp(obj->key[i], key, kl) == 0)
    {
      json_free(obj->item[i]);
      obj->item[i] = val;
      return true;
    }
  }
  const size_t n = obj->n + 1u;
  char **nk = realloc(obj->key, n * sizeof *nk);
  size_t *nl = realloc(obj->klen, n * sizeof *nl);
  Json **ni = realloc(obj->item, n * sizeof *ni);
  if (!nk || !nl || !ni)
  {
    if (nk)
      obj->key = nk;
    if (nl)
      obj->klen = nl;
    if (ni)
      obj->item = ni;
    return json_free(val), false;
  }
  obj->key = nk, obj->klen = nl, obj->item = ni;
  char *kc = malloc(kl + 1u);
  if (!kc)
    return json_free(val), false;
  memcpy(kc, key, kl + 1u);
  obj->key[obj->n] = kc;
  obj->klen[obj->n] = kl;
  obj->item[obj->n] = val;
  obj->n = n;
  return true;
}

static bool json_arr_push(Json *arr, Json *val)
{
  if (!arr || !val)
    return json_free(val), false;
  Json **ni = realloc(arr->item, (arr->n + 1u) * sizeof *ni);
  if (!ni)
    return json_free(val), false;
  arr->item = ni;
  arr->item[arr->n++] = val;
  return true;
}

static Json *json_new(JsonType type)
{
  Json *j = calloc(1, sizeof *j);
  if (j)
    j->type = type;
  return j;
}

Json *schema_json_type_of_mask(uint32_t mask)
{
  Json *arr = json_new(JSON_ARRAY);
  for (size_t i = 0; arr && i < N_TYPES; i++)
  {
    if (!(mask & TYPES[i].bit))
      continue;
    const Json name = {.type = JSON_STRING, .s = (char *)TYPES[i].name, .len = strlen(TYPES[i].name)};
    if (!json_arr_push(arr, schema_json_clone(&name)))
      return json_free(arr), NULL;
  }
  return arr;
}

static double json_num_approx(const Json *j) { return j->type == JSON_INT ? strtod(j->s, NULL) : j->f; }

/* base merged with other, base freed */
static Json *merge_into(SchemaCtx *ctx, Json *base, const Json *other, uint32_t depth)
{
  Json *merged = base && other ? schema_merge_two(ctx, base, other, depth) : NULL;
  json_free(base);
  return merged;
}

Json *schema_resolve_and_flatten(SchemaCtx *ctx, const Json *s, uint32_t depth)
{
  if (depth > SCHEMA_MAX_DEPTH)
    return schema_fail(ctx, "schema: nesting depth limit exceeded"), NULL;
  if (!schema_validate_keywords(ctx, s))
    return NULL;
  Json *base = s->type == JSON_OBJECT ? json_new(JSON_OBJECT) : schema_json_clone(s);
  const Json *ref = json_get(s, "$ref"), *all = json_get(s, "allOf");
  bool ok = base != NULL;
  for (size_t i = 0; ok && i < s->n; i++)
  {
    const char *k = s->key[i];
    if (!schema_is_meta_keyword(k) && strcmp(k, "$defs") && strcmp(k, "definitions") && s->item[i] != ref &&
        s->item[i] != all)
      ok = schema_json_obj_set(base, k, schema_json_clone(s->item[i]));
  }
  if (!ok)
    return json_free(base), schema_fail(ctx, "schema: out of memory"), NULL;
  if (ref && ref->type != JSON_STRING)
    return json_free(base), schema_fail(ctx, "schema: '$ref' must be a string"), NULL;
  if (all && (all->type != JSON_ARRAY || !all->n))
    return json_free(base), schema_fail(ctx, "schema: 'allOf' must be a non-empty array"), NULL;
  if (ref)
    base = merge_into(ctx, base, schema_resolve_ref(ctx, ref->s), depth + 1u);
  for (size_t i = 0; all && base && i < all->n; i++)
    base = merge_into(ctx, base, all->item[i], depth + 1u);
  return base;
}

static Json *merge_properties(SchemaCtx *ctx, const Json *a, const Json *b, uint32_t depth)
{
  Json *out = schema_json_clone(a);
  for (size_t i = 0; out && i < b->n; i++)
  {
    const Json *old = json_get(out, b->key[i]);
    Json *sub = old ? schema_merge_two(ctx, old, b->item[i], depth) : schema_json_clone(b->item[i]);
    if (!schema_json_obj_set(out, b->key[i], sub))
      return json_free(out), NULL;
  }
  return out;
}

/* a's values that are b's too (both), or a's and then b's others */
static Json *merge_values(const Json *a, const Json *b, bool both)
{
  Json *out = both ? json_new(JSON_ARRAY) : schema_json_clone(a);
  const Json *from = both ? a : b, *in = both ? b : a;
  for (size_t i = 0; out && i < from->n; i++)
  {
    bool found = false;
    for (size_t k = 0; k < in->n && !found; k++)
      found = schema_json_equal(from->item[i], in->item[k]);
    if (found == both && !json_arr_push(out, schema_json_clone(from->item[i])))
      return json_free(out), NULL;
  }
  return out;
}

static bool is_one_of(const char *k, const char *const *names)
{
  while (*names && strcmp(k, *names))
    names++;
  return *names != NULL;
}

/* keyword k of both schemas, as one value (NULL: ctx failed, or no memory) */
static Json *merge_keyword(SchemaCtx *ctx, const char *k, const Json *a, const Json *b, uint32_t depth)
{
  static const char *const LOWER[] = {"minimum", "exclusiveMinimum", "minLength", "minItems", NULL};
  static const char *const UPPER[] = {"maximum", "exclusiveMaximum", "maxLength", "maxItems", NULL};
  if (!strcmp(k, "type"))
  {
    uint32_t ma = 0, mb = 0;
    if (!schema_parse_type_mask(ctx, a, &ma) || !schema_parse_type_mask(ctx, b, &mb))
      return NULL;
    /* an integer is a number */
    const uint32_t both = (ma | (ma & TY_NUMBER ? TY_INTEGER : 0)) & (mb | (mb & TY_NUMBER ? TY_INTEGER : 0));
    if (!both)
      return schema_fail(ctx, "schema: contradictory 'type' constraints in allOf"), NULL;
    return schema_json_type_of_mask(both);
  }
  if (!strcmp(k, "properties"))
  {
    if (a->type != JSON_OBJECT || b->type != JSON_OBJECT)
      return schema_fail(ctx, "schema: 'properties' must be an object"), NULL;
    return merge_properties(ctx, a, b, depth);
  }
  if (!strcmp(k, "required") || !strcmp(k, "enum"))
  {
    const bool both = *k == 'e';
    if (a->type != JSON_ARRAY || b->type != JSON_ARRAY)
      return schema_fail(ctx, "schema: '%s' must be an array", k), NULL;
    Json *out = merge_values(a, b, both);
    if (out && both && !out->n)
      return json_free(out), schema_fail(ctx, "schema: empty 'enum' intersection in allOf"), NULL;
    return out;
  }
  if (!strcmp(k, "additionalProperties") || !strcmp(k, "items"))
    return schema_merge_two(ctx, a, b, depth);
  const bool lower = is_one_of(k, LOWER);
  if (lower || is_one_of(k, UPPER))
  {
    if ((a->type != JSON_INT && a->type != JSON_FLOAT) || (b->type != JSON_INT && b->type != JSON_FLOAT))
      return schema_fail(ctx, "schema: '%s' must be a number", k), NULL;
    const double na = json_num_approx(a), nb = json_num_approx(b);
    return schema_json_clone((lower ? nb > na : nb < na) ? b : a);
  }
  if ((strcmp(k, "const") && strcmp(k, "pattern") && strcmp(k, "format")) || !schema_json_equal(a, b))
    return schema_fail(ctx, "schema: different '%s' constraints in allOf are not supported", k), NULL;
  return schema_json_clone(a);
}

Json *schema_merge_two(SchemaCtx *ctx, const Json *a_raw, const Json *b_raw, uint32_t depth)
{
  Json *a = schema_resolve_and_flatten(ctx, a_raw, depth + 1u);
  Json *b = a ? schema_resolve_and_flatten(ctx, b_raw, depth + 1u) : NULL;
  if (!b)
    return json_free(a), NULL;
  if (a->type == JSON_FALSE || b->type == JSON_TRUE)
    return json_free(b), a;
  if (b->type == JSON_FALSE || a->type == JSON_TRUE)
    return json_free(a), b;
  bool ok = true;
  for (size_t i = 0; ok && i < b->n; i++)
  {
    const Json *old = json_get(a, b->key[i]);
    ok = schema_json_obj_set(a, b->key[i], old ? merge_keyword(ctx, b->key[i], old, b->item[i], depth + 1u)
                                               : schema_json_clone(b->item[i]));
  }
  json_free(b);
  if (ok)
    return a;
  schema_fail(ctx, "schema: out of memory"); /* where nothing said why before */
  return json_free(a), NULL;
}
