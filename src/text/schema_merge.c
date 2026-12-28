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

static uint32_t parse_type_name(const char *s)
{
  if (!strcmp(s, "object"))
    return TY_OBJECT;
  if (!strcmp(s, "array"))
    return TY_ARRAY;
  if (!strcmp(s, "string"))
    return TY_STRING;
  if (!strcmp(s, "number"))
    return TY_NUMBER;
  if (!strcmp(s, "integer"))
    return TY_INTEGER;
  if (!strcmp(s, "boolean"))
    return TY_BOOLEAN;
  if (!strcmp(s, "null"))
    return TY_NULL;
  return 0;
}

bool schema_parse_type_mask(SchemaCtx *ctx, const Json *j_type, uint32_t *out)
{
  if (j_type->type == JSON_STRING)
  {
    const uint32_t m = parse_type_name(j_type->s);
    if (!m)
      return schema_fail(ctx, "schema: unknown type '%s'", j_type->s), false;
    *out = m;
    return true;
  }
  if (j_type->type == JSON_ARRAY && j_type->n > 0)
  {
    uint32_t m = 0;
    for (size_t i = 0; i < j_type->n; i++)
    {
      if (j_type->item[i]->type != JSON_STRING)
        return schema_fail(ctx, "schema: type array elements must be strings"), false;
      const uint32_t b = parse_type_name(j_type->item[i]->s);
      if (!b)
        return schema_fail(ctx, "schema: unknown type '%s'", j_type->item[i]->s), false;
      m |= b;
    }
    *out = m;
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
    c->n = j->n;
    c->item = calloc(j->n, sizeof *c->item);
    if (!c->item)
      return json_free(c), NULL;
    if (j->type == JSON_OBJECT)
    {
      c->key = calloc(j->n, sizeof *c->key);
      c->klen = calloc(j->n, sizeof *c->klen);
      if (!c->key || !c->klen)
        return json_free(c), NULL;
    }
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

static Json *json_make_str(const char *s)
{
  Json *j = calloc(1, sizeof *j);
  if (!j)
    return NULL;
  j->type = JSON_STRING;
  j->len = strlen(s);
  j->s = malloc(j->len + 1u);
  if (!j->s)
    return free(j), NULL;
  memcpy(j->s, s, j->len + 1u);
  return j;
}

static Json *json_make_type_from_mask(uint32_t mask)
{
  static const struct
  {
    uint32_t bit;
    const char *name;
  } T[] = {
      {TY_OBJECT, "object"},   {TY_ARRAY, "array"},     {TY_STRING, "string"}, {TY_NUMBER, "number"},
      {TY_INTEGER, "integer"}, {TY_BOOLEAN, "boolean"}, {TY_NULL, "null"},
  };
  Json *arr = calloc(1, sizeof *arr);
  if (!arr)
    return NULL;
  arr->type = JSON_ARRAY;
  for (size_t i = 0; i < sizeof T / sizeof T[0]; i++)
  {
    if (mask & T[i].bit)
    {
      if (!json_arr_push(arr, json_make_str(T[i].name)))
        return json_free(arr), NULL;
    }
  }
  if (arr->n == 1)
  {
    Json *only = arr->item[0];
    arr->item[0] = NULL;
    arr->n = 0;
    json_free(arr);
    return only;
  }
  return arr;
}

static double json_num_approx(const Json *j) { return j->type == JSON_INT ? strtod(j->s, NULL) : j->f; }

Json *schema_resolve_and_flatten(SchemaCtx *ctx, const Json *s, uint32_t depth)
{
  if (depth > SCHEMA_MAX_DEPTH)
    return schema_fail(ctx, "schema: nesting depth limit exceeded"), NULL;
  if (!schema_validate_keywords(ctx, s))
    return NULL;
  if (s->type == JSON_TRUE || s->type == JSON_FALSE)
    return schema_json_clone(s);

  /* Copy non-ref, non-allOf keys into base */
  Json *base = calloc(1, sizeof *base);
  if (!base)
    return schema_fail(ctx, "schema: out of memory"), NULL;
  base->type = JSON_OBJECT;

  const Json *j_ref = NULL;
  const Json *j_all = NULL;
  for (size_t i = 0; i < s->n; i++)
  {
    const char *k = s->key[i];
    if (schema_is_meta_keyword(k) || !strcmp(k, "$defs") || !strcmp(k, "definitions"))
      continue;
    if (!strcmp(k, "$ref"))
    {
      j_ref = s->item[i];
      continue;
    }
    if (!strcmp(k, "allOf"))
    {
      j_all = s->item[i];
      continue;
    }
    if (!schema_json_obj_set(base, k, schema_json_clone(s->item[i])))
      return json_free(base), schema_fail(ctx, "schema: out of memory"), NULL;
  }

  if (j_ref)
  {
    if (j_ref->type != JSON_STRING)
      return json_free(base), schema_fail(ctx, "schema: '$ref' must be a string"), NULL;
    const Json *target = schema_resolve_ref(ctx, j_ref->s);
    if (!target)
      return json_free(base), NULL;
    Json *merged = schema_merge_two(ctx, base, target, depth + 1u);
    json_free(base);
    if (!merged)
      return NULL;
    base = merged;
  }

  if (j_all)
  {
    if (j_all->type != JSON_ARRAY || j_all->n == 0)
      return json_free(base), schema_fail(ctx, "schema: 'allOf' must be a non-empty array"), NULL;
    for (size_t i = 0; i < j_all->n; i++)
    {
      Json *merged = schema_merge_two(ctx, base, j_all->item[i], depth + 1u);
      json_free(base);
      if (!merged)
        return NULL;
      base = merged;
    }
  }
  return base;
}

Json *schema_merge_two(SchemaCtx *ctx, const Json *a_raw, const Json *b_raw, uint32_t depth)
{
  if (depth > SCHEMA_MAX_DEPTH)
    return schema_fail(ctx, "schema: nesting depth limit exceeded"), NULL;
  Json *a = schema_resolve_and_flatten(ctx, a_raw, depth + 1u);
  if (!a)
    return NULL;
  Json *b = schema_resolve_and_flatten(ctx, b_raw, depth + 1u);
  if (!b)
    return json_free(a), NULL;

  if (a->type == JSON_FALSE || b->type == JSON_FALSE)
  {
    json_free(a), json_free(b);
    Json *f = calloc(1, sizeof *f);
    if (!f)
      return schema_fail(ctx, "schema: out of memory"), NULL;
    f->type = JSON_FALSE;
    return f;
  }
  if (a->type == JSON_TRUE)
    return json_free(a), b;
  if (b->type == JSON_TRUE)
    return json_free(b), a;

  Json *out = schema_json_clone(a);
  if (!out)
    return json_free(a), json_free(b), schema_fail(ctx, "schema: out of memory"), NULL;

  for (size_t i = 0; i < b->n; i++)
  {
    const char *k = b->key[i];
    const Json *bv = b->item[i];
    const Json *av = json_get(out, k);
    if (!av)
    {
      if (!schema_json_obj_set(out, k, schema_json_clone(bv)))
        goto oom;
      continue;
    }

    if (!strcmp(k, "type"))
    {
      uint32_t ma = 0, mb = 0;
      if (!schema_parse_type_mask(ctx, av, &ma) || !schema_parse_type_mask(ctx, bv, &mb))
        goto fail;
      /* Note: integer is a subset of number in JSON Schema! */
      uint32_t inter = ma & mb;
      if ((ma & TY_NUMBER) && (mb & TY_INTEGER))
        inter |= TY_INTEGER;
      if ((mb & TY_NUMBER) && (ma & TY_INTEGER))
        inter |= TY_INTEGER;
      if (!inter)
      {
        schema_fail(ctx, "schema: contradictory 'type' constraints in allOf");
        goto fail;
      }
      if (!schema_json_obj_set(out, "type", json_make_type_from_mask(inter)))
        goto oom;
    }
    else if (!strcmp(k, "properties"))
    {
      if (av->type != JSON_OBJECT || bv->type != JSON_OBJECT)
      {
        schema_fail(ctx, "schema: 'properties' must be an object");
        goto fail;
      }
      Json *mp = schema_json_clone(av);
      if (!mp)
        goto oom;
      for (size_t p = 0; p < bv->n; p++)
      {
        const Json *existing = json_get(mp, bv->key[p]);
        Json *sub = existing ? schema_merge_two(ctx, existing, bv->item[p], depth + 1u) : schema_json_clone(bv->item[p]);
        if (!sub)
        {
          json_free(mp);
          goto fail;
        }
        if (!schema_json_obj_set(mp, bv->key[p], sub))
        {
          json_free(mp);
          goto oom;
        }
      }
      if (!schema_json_obj_set(out, "properties", mp))
        goto oom;
    }
    else if (!strcmp(k, "required"))
    {
      if (av->type != JSON_ARRAY || bv->type != JSON_ARRAY)
      {
        schema_fail(ctx, "schema: 'required' must be an array");
        goto fail;
      }
      Json *mr = schema_json_clone(av);
      if (!mr)
        goto oom;
      for (size_t r = 0; r < bv->n; r++)
      {
        if (bv->item[r]->type != JSON_STRING)
        {
          json_free(mr);
          schema_fail(ctx, "schema: 'required' items must be strings");
          goto fail;
        }
        bool dup = false;
        for (size_t q = 0; q < mr->n; q++)
          if (mr->item[q]->type == JSON_STRING && !strcmp(mr->item[q]->s, bv->item[r]->s))
            dup = true;
        if (!dup && !json_arr_push(mr, schema_json_clone(bv->item[r])))
        {
          json_free(mr);
          goto oom;
        }
      }
      if (!schema_json_obj_set(out, "required", mr))
        goto oom;
    }
    else if (!strcmp(k, "additionalProperties") || !strcmp(k, "items"))
    {
      Json *sub = schema_merge_two(ctx, av, bv, depth + 1u);
      if (!sub)
        goto fail;
      if (!schema_json_obj_set(out, k, sub))
        goto oom;
    }
    else if (!strcmp(k, "minimum") || !strcmp(k, "exclusiveMinimum") || !strcmp(k, "minLength") ||
             !strcmp(k, "minItems"))
    {
      if ((av->type != JSON_INT && av->type != JSON_FLOAT) || (bv->type != JSON_INT && bv->type != JSON_FLOAT))
      {
        schema_fail(ctx, "schema: '%s' must be a number", k);
        goto fail;
      }
      if (json_num_approx(bv) > json_num_approx(av))
        if (!schema_json_obj_set(out, k, schema_json_clone(bv)))
          goto oom;
    }
    else if (!strcmp(k, "maximum") || !strcmp(k, "exclusiveMaximum") || !strcmp(k, "maxLength") ||
             !strcmp(k, "maxItems"))
    {
      if ((av->type != JSON_INT && av->type != JSON_FLOAT) || (bv->type != JSON_INT && bv->type != JSON_FLOAT))
      {
        schema_fail(ctx, "schema: '%s' must be a number", k);
        goto fail;
      }
      if (json_num_approx(bv) < json_num_approx(av))
        if (!schema_json_obj_set(out, k, schema_json_clone(bv)))
          goto oom;
    }
    else if (!strcmp(k, "const"))
    {
      if (!schema_json_equal(av, bv))
      {
        schema_fail(ctx, "schema: contradictory 'const' values in allOf");
        goto fail;
      }
    }
    else if (!strcmp(k, "enum"))
    {
      if (av->type != JSON_ARRAY || bv->type != JSON_ARRAY)
      {
        schema_fail(ctx, "schema: 'enum' must be an array");
        goto fail;
      }
      Json *inter = calloc(1, sizeof *inter);
      if (!inter)
        goto oom;
      inter->type = JSON_ARRAY;
      for (size_t x = 0; x < av->n; x++)
        for (size_t y = 0; y < bv->n; y++)
          if (schema_json_equal(av->item[x], bv->item[y]))
          {
            if (!json_arr_push(inter, schema_json_clone(av->item[x])))
            {
              json_free(inter);
              goto oom;
            }
            break;
          }
      if (inter->n == 0)
      {
        json_free(inter);
        schema_fail(ctx, "schema: empty 'enum' intersection in allOf");
        goto fail;
      }
      if (!schema_json_obj_set(out, "enum", inter))
        goto oom;
    }
    else if (!strcmp(k, "pattern") || !strcmp(k, "format"))
    {
      if (av->type != JSON_STRING || bv->type != JSON_STRING || strcmp(av->s, bv->s) != 0)
      {
        schema_fail(ctx, "schema: combining multiple '%s' constraints via allOf is not supported", k);
        goto fail;
      }
    }
    else
    {
      schema_fail(ctx, "schema: combining multiple '%s' constraints via allOf is not supported", k);
      goto fail;
    }
  }

  json_free(a), json_free(b);
  return out;
oom:
  schema_fail(ctx, "schema: out of memory");
fail:
  json_free(a), json_free(b), json_free(out);
  return NULL;
}
