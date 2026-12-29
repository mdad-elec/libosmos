/* Fail-closed JSON Schema keyword allowlist, RFC 6901 $ref resolver, type masks, and allOf merger (schema_impl.h) */
#include "schema_impl.h"
#include "utf8.h"

#include <ctype.h>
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

static bool has_nul(const char *s, size_t len) { return s && memchr(s, '\0', len) != NULL; }

static const Json *json_get_len(const Json *obj, const char *key, size_t klen)
{
  if (!obj || obj->type != JSON_OBJECT)
    return NULL;
  for (size_t i = 0; i < obj->n; i++)
    if (obj->klen[i] == klen && (klen == 0 || memcmp(obj->key[i], key, klen) == 0))
      return obj->item[i];
  return NULL;
}

static bool json_obj_del(Json *obj, const char *key, size_t klen)
{
  if (!obj || obj->type != JSON_OBJECT)
    return false;
  for (size_t i = 0; i < obj->n; i++)
  {
    if (obj->klen[i] == klen && (klen == 0 || memcmp(obj->key[i], key, klen) == 0))
    {
      free(obj->key[i]);
      json_free(obj->item[i]);
      for (size_t j = i + 1u; j < obj->n; j++)
        obj->key[j - 1u] = obj->key[j], obj->klen[j - 1u] = obj->klen[j], obj->item[j - 1u] = obj->item[j];
      obj->n--;
      return true;
    }
  }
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
    if (has_nul(k, schema->klen[i]))
      return schema_fail(ctx, "schema: keyword contains embedded NUL byte"), false;
    if (!schema_is_meta_keyword(k) && !is_supported_keyword(k))
      return schema_fail(ctx, "schema: unsupported JSON Schema keyword '%s'", k), false;
  }
  return true;
}

/* ---- Local JSON Pointer $ref Resolution (RFC 6901 + URI fragment %XX decoding) ---- */

static int ref_hex(char c)
{
  if (c >= '0' && c <= '9')
    return c - '0';
  if (c >= 'a' && c <= 'f')
    return c - 'a' + 10;
  if (c >= 'A' && c <= 'F')
    return c - 'A' + 10;
  return -1;
}

static bool parse_rfc6901_index(const char *seg, size_t slen, size_t *out)
{
  if (slen == 0)
    return false;
  if (seg[0] == '0')
    return slen == 1u ? (*out = 0, true) : false;
  size_t v = 0;
  for (size_t i = 0; i < slen; i++)
  {
    if (seg[i] < '0' || seg[i] > '9')
      return false;
    const size_t d = (size_t)(seg[i] - '0');
    if (v > (SIZE_MAX - d) / 10u)
      return false;
    v = v * 10u + d;
  }
  *out = v;
  return true;
}

const Json *schema_resolve_ref(SchemaCtx *ctx, const char *ref)
{
  if (!ref || ref[0] != '#')
    return schema_fail(ctx, "schema: external $ref '%s' is not supported", ref ? ref : ""), NULL;
  if (ref[1] == '\0')
    return ctx->root;

  /* Step 1 (RFC 6901 §6): percent-decode the full URI fragment before splitting on '/' */
  char dec[1024];
  size_t dlen = 0;
  for (const char *q = ref + 1; *q; q++)
  {
    if (dlen + 1u >= sizeof dec)
      return schema_fail(ctx, "schema: $ref pointer too long"), NULL;
    if (*q == '%')
    {
      const int h0 = q[1] ? ref_hex(q[1]) : -1;
      const int h1 = h0 >= 0 && q[2] ? ref_hex(q[2]) : -1;
      if (h0 < 0 || h1 < 0)
        return schema_fail(ctx, "schema: invalid percent-escape in $ref '%s'", ref), NULL;
      const unsigned char byte = (unsigned char)((h0 << 4) | h1);
      if (byte == 0)
        return schema_fail(ctx, "schema: embedded NUL in $ref"), NULL;
      dec[dlen++] = (char)byte;
      q += 2u;
    }
    else
      dec[dlen++] = *q;
  }
  dec[dlen] = '\0';
  if (dec[0] != '/')
    return schema_fail(ctx, "schema: invalid JSON Pointer $ref '%s'", ref), NULL;

  /* Step 2: split decoded JSON Pointer on '/' and unescape ~1 / ~0 per segment */
  const Json *cur = ctx->root;
  const char *p = dec + 1;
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
      if (p[i] == '~')
      {
        if (i + 1u >= raw_len)
          return schema_fail(ctx, "schema: trailing '~' in $ref '%s'", ref), NULL;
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
      cur = json_get_len(cur, seg, slen);
    else if (cur->type == JSON_ARRAY)
    {
      size_t idx = 0;
      if (!parse_rfc6901_index(seg, slen, &idx) || idx >= cur->n)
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
    if (has_nul(names[i]->s, names[i]->len))
      return schema_fail(ctx, "schema: 'type' contains embedded NUL"), false;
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
    return schema_num_equal(a, b);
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
      const Json *bv = json_get_len(b, a->key[i], a->klen[i]);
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

bool schema_json_obj_set_len(Json *obj, const char *key, size_t kl, Json *val)
{
  if (!obj || !val)
    return json_free(val), false;
  for (size_t i = 0; i < obj->n; i++)
  {
    if (obj->klen[i] == kl && (kl == 0 || memcmp(obj->key[i], key, kl) == 0))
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
  if (kl)
    memcpy(kc, key, kl);
  kc[kl] = '\0';
  obj->key[obj->n] = kc;
  obj->klen[obj->n] = kl;
  obj->item[obj->n] = val;
  obj->n = n;
  return true;
}

bool schema_json_obj_set(Json *obj, const char *key, Json *val)
{
  return schema_json_obj_set_len(obj, key, strlen(key), val);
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

/* base merged with other, base freed */
static Json *merge_into(SchemaCtx *ctx, Json *base, const Json *other, uint32_t depth)
{
  Json *merged = base && other ? schema_merge_two(ctx, base, other, depth) : NULL;
  json_free(base);
  return merged;
}

/* Resolve & flatten a stable $ref target from ctx->root, memoized per SchemaCtx to defeat DAG blowup */
static const Json *flatten_ref_target(SchemaCtx *ctx, const Json *target, uint32_t depth)
{
  if (!target)
    return NULL;
  for (uint32_t i = 0; i < ctx->n_flat_memo; i++)
    if (ctx->flat_memo[i].node == target)
      return ctx->flat_memo[i].flat;
  Json *flat = schema_resolve_and_flatten(ctx, target, depth);
  if (!flat)
    return NULL;
  const Json *kept = schema_keep(ctx, flat);
  if (kept && ctx->n_flat_memo < SCHEMA_MAX_MEMO)
    ctx->flat_memo[ctx->n_flat_memo++] = (SchemaFlatMemo){target, kept};
  return kept;
}

Json *schema_resolve_and_flatten(SchemaCtx *ctx, const Json *s, uint32_t depth)
{
  if (++ctx->flatten_ops > SCHEMA_MAX_FLATTEN_OPS)
    return schema_fail(ctx, "schema: schema composition exceeds complexity limit"), NULL;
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
  if (ref && (ref->type != JSON_STRING || has_nul(ref->s, ref->len)))
    return json_free(base), schema_fail(ctx, "schema: '$ref' must be a string"), NULL;
  if (all && (all->type != JSON_ARRAY || !all->n))
    return json_free(base), schema_fail(ctx, "schema: 'allOf' must be a non-empty array"), NULL;
  if (ref)
  {
    const Json *target = schema_resolve_ref(ctx, ref->s);
    const Json *flat_target = target ? flatten_ref_target(ctx, target, depth + 1u) : NULL;
    base = merge_into(ctx, base, flat_target, depth + 1u);
  }
  for (size_t i = 0; all && base && i < all->n; i++)
    base = merge_into(ctx, base, all->item[i], depth + 1u);
  return base;
}

static Json *merge_properties(SchemaCtx *ctx, const Json *a, const Json *b, uint32_t depth)
{
  Json *out = schema_json_clone(a);
  for (size_t i = 0; out && i < b->n; i++)
  {
    const Json *old = json_get_len(out, b->key[i], b->klen[i]);
    Json *sub = old ? schema_merge_two(ctx, old, b->item[i], depth) : schema_json_clone(b->item[i]);
    if (!schema_json_obj_set_len(out, b->key[i], b->klen[i], sub))
      return json_free(out), NULL;
  }
  return out;
}

/* a's values that are b's too (both), or a's and then b's others */
static Json *merge_values(SchemaCtx *ctx, const Json *a, const Json *b, bool both)
{
  const size_t na = a->n, nb = b->n;
  if (na > 0 && nb > SCHEMA_MAX_VAL_CMPS / na)
    return schema_fail(ctx, "schema: allOf array merge exceeds complexity limit"), NULL;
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

/* keyword k of both schemas, as one value (NULL: ctx failed, or no memory) */
static Json *merge_keyword(SchemaCtx *ctx, const char *k, const Json *a, const Json *b, uint32_t depth)
{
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
    Json *out = merge_values(ctx, a, b, both);
    if (out && both && !out->n)
      return json_free(out), schema_fail(ctx, "schema: empty 'enum' intersection in allOf"), NULL;
    return out;
  }
  if (!strcmp(k, "additionalProperties") || !strcmp(k, "items"))
    return schema_merge_two(ctx, a, b, depth);
  const bool is_len = !strcmp(k, "minLength") || !strcmp(k, "maxLength");
  const bool is_items = !strcmp(k, "minItems") || !strcmp(k, "maxItems");
  if (is_len || is_items)
  {
    const uint32_t cap = is_len ? SCHEMA_MAX_LENGTH : SCHEMA_MAX_REPEAT;
    uint32_t na = 0, nb = 0;
    if (!schema_parse_nonneg_int(ctx, a, k, cap, &na) || !schema_parse_nonneg_int(ctx, b, k, cap, &nb))
      return NULL;
    const bool lower = k[1] == 'i';
    return schema_json_clone((lower ? nb > na : nb < na) ? b : a);
  }
  const bool lower = !strcmp(k, "minimum") || !strcmp(k, "exclusiveMinimum");
  if (lower || !strcmp(k, "maximum") || !strcmp(k, "exclusiveMaximum"))
  {
    int cmp = 0;
    if (!schema_cmp_num(ctx, k, a, b, &cmp))
      return NULL;
    return schema_json_clone((lower ? cmp < 0 : cmp > 0) ? b : a);
  }
  if ((strcmp(k, "const") && strcmp(k, "pattern") && strcmp(k, "format")) || !schema_json_equal(a, b))
    return schema_fail(ctx, "schema: different '%s' constraints in allOf are not supported", k), NULL;
  return schema_json_clone(a);
}

/* Enforce JSON Schema per-branch scoping for additionalProperties before merging peer into owner */
static bool scope_branch_obj(SchemaCtx *ctx, const Json *owner, Json *peer, uint32_t depth)
{
  const Json *ap = json_get(owner, "additionalProperties");
  if (!ap || ap->type == JSON_TRUE)
    return true;
  if (ap->type != JSON_FALSE && ap->type != JSON_OBJECT)
    return schema_fail(ctx, "schema: 'additionalProperties' must be a boolean or schema object"), false;
  const Json *oprops = json_get(owner, "properties");
  if (oprops && oprops->type != JSON_OBJECT)
    return schema_fail(ctx, "schema: 'properties' must be an object"), false;
  Json *pprops = (Json *)json_get(peer, "properties");
  if (pprops && pprops->type != JSON_OBJECT)
    return schema_fail(ctx, "schema: 'properties' must be an object"), false;
  const Json *preq = json_get(peer, "required");
  if (preq && preq->type != JSON_ARRAY)
    return schema_fail(ctx, "schema: 'required' must be an array"), false;

  if (ap->type == JSON_FALSE)
  {
    for (size_t i = 0; preq && i < preq->n; i++)
    {
      const Json *k = preq->item[i];
      if (k->type != JSON_STRING)
        return schema_fail(ctx, "schema: 'required' elements must be strings"), false;
      if (!oprops || !json_get_len(oprops, k->s, k->len))
        return schema_fail(ctx, "schema: required property '%s' is forbidden by additionalProperties: false", k->s),
               false;
    }
    for (size_t i = 0; pprops && i < pprops->n;)
    {
      if (!oprops || !json_get_len(oprops, pprops->key[i], pprops->klen[i]))
        json_obj_del(pprops, pprops->key[i], pprops->klen[i]);
      else
        i++;
    }
  }
  else
  {
    for (size_t i = 0; pprops && i < pprops->n; i++)
    {
      if (oprops && json_get_len(oprops, pprops->key[i], pprops->klen[i]))
        continue;
      Json *merged = schema_merge_two(ctx, pprops->item[i], ap, depth + 1u);
      if (!merged)
        return false;
      json_free(pprops->item[i]);
      pprops->item[i] = merged;
    }
  }
  return true;
}

/* Enforce JSON Schema per-branch scoping when owner has unprefixed items and peer has prefixItems / tuple items */
static bool scope_branch_arr(SchemaCtx *ctx, const Json *owner, Json *peer, uint32_t depth)
{
  const Json *it = json_get(owner, "items");
  if (!it || it->type == JSON_ARRAY || it->type == JSON_TRUE || json_get(owner, "prefixItems"))
    return true;
  if (it->type != JSON_FALSE && it->type != JSON_OBJECT)
    return schema_fail(ctx, "schema: 'items' must be a schema or boolean"), false;
  Json *pf = (Json *)json_get(peer, "prefixItems");
  const char *pf_key = "prefixItems";
  if (!pf)
  {
    Json *pit = (Json *)json_get(peer, "items");
    if (pit && pit->type == JSON_ARRAY)
      pf = pit, pf_key = "items";
  }
  if (!pf)
    return true;
  if (pf->type != JSON_ARRAY)
    return schema_fail(ctx, "schema: 'prefixItems' must be an array"), false;
  if (it->type == JSON_FALSE)
  {
    /* No elements at any index may exist; drop tuple schemas and let owner's items:false enforce maxItems == 0 */
    json_obj_del(peer, pf_key, strlen(pf_key));
    return true;
  }
  for (size_t i = 0; i < pf->n; i++)
  {
    Json *merged = schema_merge_two(ctx, pf->item[i], it, depth + 1u);
    if (!merged)
      return false;
    json_free(pf->item[i]);
    pf->item[i] = merged;
  }
  if (!strcmp(pf_key, "items"))
  {
    /* Normalize Draft-7 tuple 'items' to 'prefixItems' so owner's schema 'items' merges cleanly for indices >= pf->n */
    Json *pf_copy = schema_json_clone(pf);
    if (!pf_copy || !schema_json_obj_set(peer, "prefixItems", pf_copy))
      return schema_fail(ctx, "schema: out of memory"), false;
    json_obj_del(peer, "items", 5);
  }
  return true;
}

Json *schema_merge_two(SchemaCtx *ctx, const Json *a_raw, const Json *b_raw, uint32_t depth)
{
  if (++ctx->flatten_ops > SCHEMA_MAX_FLATTEN_OPS)
    return schema_fail(ctx, "schema: schema composition exceeds complexity limit"), NULL;
  Json *a = schema_resolve_and_flatten(ctx, a_raw, depth + 1u);
  Json *b = a ? schema_resolve_and_flatten(ctx, b_raw, depth + 1u) : NULL;
  if (!b)
    return json_free(a), NULL;
  if (a->type == JSON_FALSE || b->type == JSON_TRUE)
    return json_free(b), a;
  if (b->type == JSON_FALSE || a->type == JSON_TRUE)
    return json_free(a), b;
  if (!scope_branch_obj(ctx, a, b, depth) || !scope_branch_obj(ctx, b, a, depth) ||
      !scope_branch_arr(ctx, a, b, depth) || !scope_branch_arr(ctx, b, a, depth))
    return json_free(a), json_free(b), NULL;
  bool ok = true;
  for (size_t i = 0; ok && i < b->n; i++)
  {
    const Json *old = json_get_len(a, b->key[i], b->klen[i]);
    ok = schema_json_obj_set_len(a, b->key[i], b->klen[i],
                                 old ? merge_keyword(ctx, b->key[i], old, b->item[i], depth + 1u)
                                     : schema_json_clone(b->item[i]));
  }
  json_free(b);
  if (ok)
    return a;
  schema_fail(ctx, "schema: out of memory"); /* where nothing said why before */
  return json_free(a), NULL;
}

/* ---- Provable Pairwise Disjointness for oneOf ---- */

static uint32_t value_type_bit(const Json *v)
{
  switch (v->type)
  {
  case JSON_OBJECT:
    return TY_OBJECT;
  case JSON_ARRAY:
    return TY_ARRAY;
  case JSON_STRING:
    return TY_STRING;
  case JSON_INT:
    return TY_INTEGER;
  case JSON_FLOAT:
    return isfinite(v->f) && floor(v->f) == v->f ? TY_INTEGER : TY_NUMBER;
  case JSON_TRUE:
  case JSON_FALSE:
    return TY_BOOLEAN;
  case JSON_NULL:
    return TY_NULL;
  }
  return 0;
}

static bool effective_mask(SchemaCtx *ctx, const Json *s, uint32_t *out)
{
  if (s->type == JSON_FALSE)
    return *out = 0, true;
  if (s->type == JSON_TRUE)
    return *out = TY_ALL, true;
  const Json *cv = json_get(s, "const"), *en = json_get(s, "enum");
  uint32_t m = TY_ALL;
  if (cv || en)
  {
    /* const/enum without explicit 'type' permits any type (matching schema_grammar.c:add_node) */
    const Json *jt = json_get(s, "type");
    if (jt && !schema_parse_type_mask(ctx, jt, &m))
      return false;
  }
  else if (!schema_type_mask(ctx, s, &m))
    return false;
  if (m & TY_NUMBER)
    m |= TY_INTEGER;
  if (cv)
    m &= value_type_bit(cv);
  else if (en && en->type == JSON_ARRAY)
  {
    uint32_t em = 0;
    for (size_t i = 0; i < en->n; i++)
      em |= value_type_bit(en->item[i]);
    m &= em;
  }
  *out = m;
  return true;
}

static bool has_required_key(const Json *s, const char *k, size_t klen)
{
  const Json *req = json_get(s, "required");
  if (!req || req->type != JSON_ARRAY)
    return false;
  for (size_t i = 0; i < req->n; i++)
    if (req->item[i]->type == JSON_STRING && req->item[i]->len == klen &&
        (klen == 0 || memcmp(req->item[i]->s, k, klen) == 0))
      return true;
  return false;
}

static bool schemas_disjoint(SchemaCtx *ctx, const Json *a_raw, const Json *b_raw, uint32_t depth)
{
  if (depth > 8u)
    return false;
  const Json *a = a_raw, *b = b_raw;
  if (a->type == JSON_OBJECT && (json_get(a, "$ref") || json_get(a, "allOf")))
    a = schema_keep(ctx, schema_resolve_and_flatten(ctx, a, 0));
  if (b->type == JSON_OBJECT && (json_get(b, "$ref") || json_get(b, "allOf")))
    b = schema_keep(ctx, schema_resolve_and_flatten(ctx, b, 0));
  if (!a || !b)
    return false;
  if (a->type == JSON_FALSE || b->type == JSON_FALSE)
    return true;
  if (a->type == JSON_TRUE || b->type == JSON_TRUE)
    return false;

  /* Unwrap nested anyOf / oneOf WITH outer siblings merged into each sub-branch (matches add_node semantics) */
  const char *akw = json_get(a, "anyOf") ? "anyOf" : json_get(a, "oneOf") ? "oneOf" : NULL;
  const Json *aa = akw ? json_get(a, akw) : NULL;
  if (aa && aa->type == JSON_ARRAY && aa->n > 0)
  {
    const Json *base = schema_keep(ctx, schema_without(ctx, a, akw));
    if (!base)
      return false;
    for (size_t i = 0; i < aa->n; i++)
    {
      const Json *sub = base->n ? schema_keep(ctx, schema_merge_two(ctx, base, aa->item[i], 0)) : aa->item[i];
      if (!sub || !schemas_disjoint(ctx, sub, b, depth + 1u))
        return false;
    }
    return true;
  }
  const char *bkw = json_get(b, "anyOf") ? "anyOf" : json_get(b, "oneOf") ? "oneOf" : NULL;
  const Json *ba = bkw ? json_get(b, bkw) : NULL;
  if (ba && ba->type == JSON_ARRAY && ba->n > 0)
  {
    const Json *base = schema_keep(ctx, schema_without(ctx, b, bkw));
    if (!base)
      return false;
    for (size_t i = 0; i < ba->n; i++)
    {
      const Json *sub = base->n ? schema_keep(ctx, schema_merge_two(ctx, base, ba->item[i], 0)) : ba->item[i];
      if (!sub || !schemas_disjoint(ctx, a, sub, depth + 1u))
        return false;
    }
    return true;
  }

  /* 1. Disjoint effective type masks (accounting for integer subset of number) */
  uint32_t ma = 0, mb = 0;
  if (!effective_mask(ctx, a, &ma) || !effective_mask(ctx, b, &mb))
    return false;
  const uint32_t ea = ma | ((ma & TY_NUMBER) ? TY_INTEGER : 0u);
  const uint32_t eb = mb | ((mb & TY_NUMBER) ? TY_INTEGER : 0u);
  if ((ea & eb) == 0)
    return true;

  /* 2. Disjoint finite const/enum sets */
  const Json *ca = json_get(a, "const"), *ena = json_get(a, "enum");
  const Json *cb = json_get(b, "const"), *enb = json_get(b, "enum");
  const bool fin_a = ca != NULL || (ena && ena->type == JSON_ARRAY);
  const bool fin_b = cb != NULL || (enb && enb->type == JSON_ARRAY);
  if (fin_a && fin_b)
  {
    const Json *const *va = ca ? &ca : (const Json *const *)ena->item;
    const size_t na = ca ? 1u : ena->n;
    const Json *const *vb = cb ? &cb : (const Json *const *)enb->item;
    const size_t nb = cb ? 1u : enb->n;
    if (na * nb <= 4096u)
    {
      bool overlap = false;
      for (size_t i = 0; !overlap && i < na; i++)
        for (size_t j = 0; !overlap && j < nb; j++)
          overlap = schema_json_equal(va[i], vb[j]);
      if (!overlap)
        return true;
    }
  }

  /* 3. Disjoint numeric intervals (only when both are purely numeric) */
  if (((ma | mb) & ~(uint32_t)(TY_NUMBER | TY_INTEGER)) == 0 && schema_num_ranges_disjoint(ctx, a, b))
    return true;

  /* 4. Disjoint string length intervals */
  if (((ma | mb) & ~(uint32_t)TY_STRING) == 0)
  {
    uint32_t min_a = 0, max_a = GRAM_SPAN_UNBOUNDED, min_b = 0, max_b = GRAM_SPAN_UNBOUNDED;
    const Json *j;
    bool ok_l = true;
    if ((j = json_get(a, "minLength")))
      ok_l &= schema_parse_nonneg_int(ctx, j, "minLength", SCHEMA_MAX_LENGTH, &min_a);
    if (ok_l && (j = json_get(a, "maxLength")))
      ok_l &= schema_parse_nonneg_int(ctx, j, "maxLength", SCHEMA_MAX_LENGTH, &max_a);
    if (ok_l && (j = json_get(b, "minLength")))
      ok_l &= schema_parse_nonneg_int(ctx, j, "minLength", SCHEMA_MAX_LENGTH, &min_b);
    if (ok_l && (j = json_get(b, "maxLength")))
      ok_l &= schema_parse_nonneg_int(ctx, j, "maxLength", SCHEMA_MAX_LENGTH, &max_b);
    if (ok_l && (max_a < min_b || max_b < min_a))
      return true;
  }

  /* 5. Disjoint array length intervals */
  if (((ma | mb) & ~(uint32_t)TY_ARRAY) == 0)
  {
    uint32_t min_a = 0, max_a = GRAM_SPAN_UNBOUNDED, min_b = 0, max_b = GRAM_SPAN_UNBOUNDED;
    const Json *j;
    bool ok_a = true;
    if ((j = json_get(a, "minItems")))
      ok_a &= schema_parse_nonneg_int(ctx, j, "minItems", SCHEMA_MAX_REPEAT, &min_a);
    if (ok_a && (j = json_get(a, "maxItems")))
      ok_a &= schema_parse_nonneg_int(ctx, j, "maxItems", SCHEMA_MAX_REPEAT, &max_a);
    if (ok_a && (j = json_get(b, "minItems")))
      ok_a &= schema_parse_nonneg_int(ctx, j, "minItems", SCHEMA_MAX_REPEAT, &min_b);
    if (ok_a && (j = json_get(b, "maxItems")))
      ok_a &= schema_parse_nonneg_int(ctx, j, "maxItems", SCHEMA_MAX_REPEAT, &max_b);
    if (ok_a && (max_a < min_b || max_b < min_a))
      return true;
  }

  /* 6. Disjoint objects (shared required discriminator property OR required vs additionalProperties: false) */
  if (((ma | mb) & ~(uint32_t)TY_OBJECT) == 0)
  {
    const Json *pa = json_get(a, "properties"), *pb = json_get(b, "properties");
    const Json *ra = json_get(a, "required"), *rb = json_get(b, "required");
    const Json *apa = json_get(a, "additionalProperties"), *apb = json_get(b, "additionalProperties");
    if (pa && pa->type == JSON_OBJECT && pb && pb->type == JSON_OBJECT)
    {
      for (size_t i = 0; i < pa->n; i++)
      {
        if (!has_required_key(a, pa->key[i], pa->klen[i]) || !has_required_key(b, pa->key[i], pa->klen[i]))
          continue;
        const Json *bp = json_get_len(pb, pa->key[i], pa->klen[i]);
        if (bp && schemas_disjoint(ctx, pa->item[i], bp, depth + 1u))
          return true;
      }
    }
    if (apa && apa->type == JSON_FALSE && rb && rb->type == JSON_ARRAY)
      for (size_t i = 0; i < rb->n; i++)
        if (rb->item[i]->type == JSON_STRING && (!pa || pa->type != JSON_OBJECT || !json_get_len(pa, rb->item[i]->s, rb->item[i]->len)))
          return true;
    if (apb && apb->type == JSON_FALSE && ra && ra->type == JSON_ARRAY)
      for (size_t i = 0; i < ra->n; i++)
        if (ra->item[i]->type == JSON_STRING && (!pb || pb->type != JSON_OBJECT || !json_get_len(pb, ra->item[i]->s, ra->item[i]->len)))
          return true;
  }

  return false;
}

bool schema_check_oneof_disjoint(SchemaCtx *ctx, const Json *const *branches, size_t n)
{
  if (n <= 1u)
    return true;
  if (n > 128u)
    return schema_fail(ctx, "schema: 'oneOf' with more than 128 branches cannot be verified disjoint (use 'anyOf')"),
           false;
  for (size_t i = 0; i < n; i++)
    for (size_t j = i + 1u; j < n; j++)
      if (!schemas_disjoint(ctx, branches[i], branches[j], 0))
        return schema_fail(ctx, "schema: overlapping 'oneOf' branches cannot be enforced (use 'anyOf' or make branches disjoint)"),
               false;
  return true;
}

/* ---- Exact Sibling Constraint Validation for const / enum Candidates ---- */

static bool string_matches_limited(SchemaCtx *ctx, const SchemaStringLimits *lim, const Json *v)
{
  char err[OSMOS_ERR] = "";
  GrammarBuilder *tb = gram_build_create();
  if (!tb)
    return schema_fail(ctx, "schema: out of memory"), false;
  SchemaCtx sub;
  schema_ctx_init(&sub, tb, ctx->root);
  const int32_t root = schema_compile_limited(&sub, lim, true);
  if (schema_ctx_end(&sub, root, err) < 0)
  {
    gram_build_destroy(tb);
    schema_fail(ctx, "%s", err);
    return false;
  }
  gram_build_set_mode(tb, GRAM_MODE_CFG, root);
  GrammarIr *ir = gram_build_finish(tb, err);
  gram_build_destroy(tb);
  if (!ir)
    return schema_fail(ctx, "%s", err), false;
  GrammarState *st = grammar_state_create(ir, err);
  if (!st)
    return grammar_ir_destroy(ir), schema_fail(ctx, "%s", err), false;
  const bool ok = grammar_state_accept_bytes(st, v->s, v->len) && grammar_state_can_stop(st);
  grammar_state_destroy(st), grammar_ir_destroy(ir);
  return ok;
}

static bool val_matches_rec(SchemaCtx *ctx, const Json *s_raw, const Json *v, bool skip_ce, uint32_t depth)
{
  if (depth > SCHEMA_MAX_DEPTH)
    return schema_fail(ctx, "schema: nesting depth exceeds %u", SCHEMA_MAX_DEPTH), false;
  if (!schema_validate_keywords(ctx, s_raw))
    return false;
  if (s_raw->type == JSON_FALSE)
    return false;
  if (s_raw->type == JSON_TRUE)
    return true;
  const Json *s = s_raw;
  if (json_get(s, "$ref") || json_get(s, "allOf"))
  {
    s = schema_keep(ctx, schema_resolve_and_flatten(ctx, s, 0));
    if (!s)
      return false;
    if (s->type == JSON_FALSE)
      return false;
    if (s->type == JSON_TRUE)
      return true;
  }

  /* Validate type if explicitly given */
  const Json *jt = json_get(s, "type");
  if (jt)
  {
    uint32_t mask = 0;
    if (!schema_parse_type_mask(ctx, jt, &mask))
      return false;
    if (!schema_json_matches_type_mask(v, mask))
      return false;
  }

  if (!skip_ce)
  {
    const Json *cv = json_get(s, "const");
    if (cv && !schema_json_equal(cv, v))
      return false;
    const Json *en = json_get(s, "enum");
    if (en)
    {
      if (en->type != JSON_ARRAY || !en->n)
        return schema_fail(ctx, "schema: 'enum' must be a non-empty array"), false;
      bool found = false;
      for (size_t i = 0; i < en->n && !found; i++)
        found = schema_json_equal(en->item[i], v);
      if (!found)
        return false;
    }
  }

  const Json *any = json_get(s, "anyOf"), *one = json_get(s, "oneOf");
  if (any)
  {
    if (any->type != JSON_ARRAY || !any->n)
      return schema_fail(ctx, "schema: 'anyOf' must be a non-empty array"), false;
    bool hit = false;
    for (size_t i = 0; i < any->n && gram_build_ok(ctx->b); i++)
      hit |= val_matches_rec(ctx, any->item[i], v, false, depth + 1u);
    if (!hit)
      return false;
  }
  if (one)
  {
    if (one->type != JSON_ARRAY || !one->n)
      return schema_fail(ctx, "schema: 'oneOf' must be a non-empty array"), false;
    size_t hits = 0;
    for (size_t i = 0; i < one->n && gram_build_ok(ctx->b); i++)
      hits += val_matches_rec(ctx, one->item[i], v, false, depth + 1u) ? 1u : 0u;
    if (hits != 1u)
      return false;
  }

  /* Numeric keywords apply only to numbers */
  if (v->type == JSON_INT || v->type == JSON_FLOAT)
  {
    static const struct
    {
      const char *kw;
      int side;
      bool excl;
    } NB[] = {{"minimum", 1, false}, {"exclusiveMinimum", 1, true}, {"maximum", -1, false}, {"exclusiveMaximum", -1, true}};
    for (size_t i = 0; i < 4; i++)
    {
      const Json *b = json_get(s, NB[i].kw);
      if (!b)
        continue;
      int c = 0;
      if (!schema_cmp_num(ctx, NB[i].kw, v, b, &c))
        return false;
      if (NB[i].side > 0 ? (NB[i].excl ? c <= 0 : c < 0) : (NB[i].excl ? c >= 0 : c > 0))
        return false;
    }
  }

  /* String keywords apply only to strings */
  if (v->type == JSON_STRING)
  {
    SchemaStringLimits lim;
    if (!schema_string_limits(ctx, s, &lim))
      return false;
    if (lim.min > 0 || lim.max != GRAM_SPAN_UNBOUNDED)
    {
      uint32_t cp_cnt = 0;
      for (size_t i = 0; i < v->len;)
      {
        const size_t nb = utf8_decode((const unsigned char *)v->s + i, v->len - i, NULL);
        if (!nb)
          return false;
        i += nb, cp_cnt++;
      }
      if (cp_cnt < lim.min || cp_cnt > lim.max)
        return false;
    }
    if ((lim.pattern || lim.format) && !string_matches_limited(ctx, &lim, v))
      return false;
  }

  /* Array keywords apply only to arrays */
  if (v->type == JSON_ARRAY)
  {
    const Json *jmin = json_get(s, "minItems"), *jmax = json_get(s, "maxItems");
    uint32_t mn = 0, mx = GRAM_SPAN_UNBOUNDED;
    if ((jmin && !schema_parse_nonneg_int(ctx, jmin, "minItems", SCHEMA_MAX_REPEAT, &mn)) ||
        (jmax && !schema_parse_nonneg_int(ctx, jmax, "maxItems", SCHEMA_MAX_REPEAT, &mx)))
      return false;
    if (v->n < mn || v->n > mx)
      return false;
    const Json *pf = json_get(s, "prefixItems"), *it = json_get(s, "items");
    if (pf && pf->type != JSON_ARRAY)
      return schema_fail(ctx, "schema: 'prefixItems' must be an array"), false;
    if (it && it->type != JSON_OBJECT && it->type != JSON_TRUE && it->type != JSON_FALSE &&
        !(!pf && it->type == JSON_ARRAY))
      return schema_fail(ctx, "schema: 'items' must be a schema or boolean"), false;
    const Json *places = pf ? pf : (it && it->type == JSON_ARRAY ? it : NULL);
    const Json *rest = (!pf && it && it->type == JSON_ARRAY) ? NULL : it;
    for (size_t i = 0; i < v->n; i++)
    {
      const Json *sub = (places && i < places->n) ? places->item[i] : rest;
      if (sub && !val_matches_rec(ctx, sub, v->item[i], false, depth + 1u))
        return false;
    }
  }

  /* Object keywords apply only to objects */
  if (v->type == JSON_OBJECT)
  {
    const Json *props = json_get(s, "properties"), *req = json_get(s, "required"),
               *ap = json_get(s, "additionalProperties");
    if (props && props->type != JSON_OBJECT)
      return schema_fail(ctx, "schema: 'properties' must be an object"), false;
    if (req && req->type != JSON_ARRAY)
      return schema_fail(ctx, "schema: 'required' must be an array"), false;
    if (ap && ap->type != JSON_FALSE && ap->type != JSON_TRUE && ap->type != JSON_OBJECT)
      return schema_fail(ctx, "schema: 'additionalProperties' must be a boolean or schema object"), false;
    for (size_t i = 0; req && i < req->n; i++)
    {
      if (req->item[i]->type != JSON_STRING)
        return schema_fail(ctx, "schema: 'required' elements must be strings"), false;
      if (!json_get_len(v, req->item[i]->s, req->item[i]->len))
        return false;
    }
    for (size_t i = 0; i < v->n; i++)
    {
      const Json *ps = props ? json_get_len(props, v->key[i], v->klen[i]) : NULL;
      if (ps)
      {
        if (!val_matches_rec(ctx, ps, v->item[i], false, depth + 1u))
          return false;
      }
      else if (ap)
      {
        if (ap->type == JSON_FALSE)
          return false;
        if (ap->type == JSON_OBJECT && !val_matches_rec(ctx, ap, v->item[i], false, depth + 1u))
          return false;
      }
    }
  }
  return gram_build_ok(ctx->b);
}

bool schema_val_matches_siblings(SchemaCtx *ctx, const Json *schema, const Json *v)
{
  return val_matches_rec(ctx, schema, v, true, 0);
}
