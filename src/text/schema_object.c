/* object schemas: the declared properties in their order, then what additionalProperties allows (schema_impl.h) */
#include "schema_impl.h"

#include <stdlib.h>
#include <string.h>

typedef struct Prop
{
  const char *key;
  size_t klen;
  const Json *schema; /* NULL: any value */
  bool req;
  char *spelt; /* the key as JSON writes it, quoted */
  size_t n_spelt;
} Prop;

typedef struct Object
{
  SchemaCtx *ctx;
  Prop *props;
  size_t n;
  bool add; /* other keys are allowed, of add_schema's values (NULL: any) */
  const Json *add_schema;
} Object;

static void object_free(Object *o)
{
  for (size_t i = 0; i < o->n; i++)
    free(o->props[i].spelt);
  free(o->props);
}

static bool add_prop(Object *o, const char *key, size_t klen, const Json *schema, bool req)
{
  JsonBuf b = {0};
  json_dump_string(&b, key, klen);
  if (b.oom || !b.p)
    return free(b.p), schema_fail(o->ctx, "schema: out of memory"), false;
  o->props[o->n++] = (Prop){key, klen, schema, req, b.p, b.n};
  return true;
}

/* properties in their order, then the required keys not among them */
static bool read_props(Object *o, const Json *schema)
{
  SchemaCtx *ctx = o->ctx;
  const Json *props = json_get(schema, "properties"), *req = json_get(schema, "required"),
             *add = json_get(schema, "additionalProperties");
  if (props && props->type != JSON_OBJECT)
    return schema_fail(ctx, "schema: 'properties' must be an object"), false;
  if (req && req->type != JSON_ARRAY)
    return schema_fail(ctx, "schema: 'required' must be an array"), false;
  if (add && add->type != JSON_FALSE && add->type != JSON_TRUE && add->type != JSON_OBJECT)
    return schema_fail(ctx, "schema: 'additionalProperties' must be a boolean or schema object"), false;
  o->add = !add || add->type != JSON_FALSE;
  o->add_schema = add && add->type == JSON_OBJECT ? add : NULL;
  const size_t np = props ? props->n : 0, cap = np + (req ? req->n : 0);
  o->props = calloc(cap ? cap : 1u, sizeof *o->props);
  if (!o->props)
    return schema_fail(ctx, "schema: out of memory"), false;
  for (size_t i = 0; i < np; i++)
    if (!add_prop(o, props->key[i], props->klen[i], props->item[i], false))
      return false;
  for (size_t i = 0; req && i < req->n; i++)
  {
    const Json *k = req->item[i];
    if (k->type != JSON_STRING)
      return schema_fail(ctx, "schema: 'required' elements must be strings"), false;
    size_t p = 0;
    while (p < o->n && !(o->props[p].klen == k->len && !memcmp(o->props[p].key, k->s, k->len)))
      p++;
    if (p < o->n)
      o->props[p].req = true;
    else if (!o->add)
      return schema_fail(ctx, "schema: required property '%s' is forbidden by additionalProperties: false", k->s), false;
    else if (!add_prop(o, k->s, k->len, o->add_schema, true))
      return false;
  }
  return true;
}

/* rule ::= key ws ":" ws value rest */
static bool add_member(SchemaCtx *ctx, int32_t rule, const GramElem *key, uint32_t n_key, int32_t value, int32_t rest)
{
  const int32_t ws = schema_r_ws(ctx);
  GramElem e[8];
  uint32_t n = 0;
  for (; n < n_key; n++)
    e[n] = key[n];
  e[n++] = gram_elem_rule(ws), e[n++] = gram_build_lit(ctx->b, ":", 1), e[n++] = gram_elem_rule(ws);
  e[n++] = gram_elem_rule(value), e[n++] = gram_elem_rule(rest);
  return ws >= 0 && value >= 0 && rest >= 0 && gram_build_add_alt(ctx->b, rule, e, n);
}

/* any member of another key than props' */
static bool add_other(Object *o, int32_t rule, int32_t rest)
{
  SchemaCtx *ctx = o->ctx;
  SchemaKey *keys = calloc(o->n ? o->n : 1u, sizeof *keys);
  if (!keys)
    return schema_fail(ctx, "schema: out of memory"), false;
  for (size_t i = 0; i < o->n; i++)
    keys[i] = (SchemaKey){o->props[i].spelt + 1, o->props[i].n_spelt - 2u};
  const GramByteClass chars = schema_jstr_class();
  const int32_t name = o->n ? schema_key_except(ctx, keys, o->n, &chars) : schema_r_str_any(ctx);
  free(keys);
  const int32_t value = o->add_schema ? schema_compile_node(ctx, o->add_schema, -1) : schema_r_value(ctx);
  const GramElem q = gram_build_lit(ctx->b, "\"", 1), key[3] = {q, gram_elem_rule(name), q};
  return name >= 0 && add_member(ctx, rule, key, 3, value, rest);
}

/* after[i]: what may follow a member when props i on are left - a comma before the next, so one stack holds it however
   many may come; next[i]: that next member */
static int32_t members(Object *o, int32_t *after, int32_t *next)
{
  SchemaCtx *ctx = o->ctx;
  const int32_t ws = schema_r_ws(ctx);
  bool may_end = true;
  for (size_t i = o->n + 1u; i-- > 0;)
  {
    const bool last = i == o->n;
    const Prop *p = last ? NULL : &o->props[i];
    may_end = may_end && !(p && p->req);
    after[i] = gram_build_rule(ctx->b);
    next[i] = last && !o->add ? -1 : gram_build_rule(ctx->b);
    if (after[i] < 0 || ws < 0 || (may_end && !gram_build_add_alt(ctx->b, after[i], NULL, 0)))
      return -1;
    if (last && !o->add)
      continue;
    const GramElem more[4] = {gram_elem_rule(ws), gram_build_lit(ctx->b, ",", 1), gram_elem_rule(ws),
                              gram_elem_rule(next[i])};
    if (next[i] < 0 || !gram_build_add_alt(ctx->b, after[i], more, 4))
      return -1;
    if (last)
    {
      if (!add_other(o, next[i], after[i]))
        return -1;
      continue;
    }
    const GramElem key = gram_build_lit(ctx->b, p->spelt, p->n_spelt);
    const int32_t value = p->schema ? schema_compile_node(ctx, p->schema, -1) : schema_r_value(ctx);
    if (!add_member(ctx, next[i], &key, 1, value, after[i + 1u]))
      return -1;
    const GramElem skip = gram_elem_rule(next[i + 1u]);
    if (!p->req && next[i + 1u] >= 0 && !gram_build_add_alt(ctx->b, next[i], &skip, 1))
      return -1;
  }
  const int32_t r = gram_build_rule(ctx->b);
  const GramElem open = gram_build_lit(ctx->b, "{", 1), close = gram_build_lit(ctx->b, "}", 1);
  const GramElem none[3] = {open, gram_elem_rule(ws), close};
  const GramElem some[5] = {open, gram_elem_rule(ws), gram_elem_rule(next[0]), gram_elem_rule(ws), close};
  if (r < 0 || (may_end && !gram_build_add_alt(ctx->b, r, none, 3)) ||
      (next[0] >= 0 && !gram_build_add_alt(ctx->b, r, some, 5)))
    return -1;
  return r;
}

int32_t schema_compile_object(SchemaCtx *ctx, const Json *schema)
{
  Object o = {.ctx = ctx};
  if (!read_props(&o, schema))
    return object_free(&o), -1;
  if (!o.n && o.add && !o.add_schema)
    return object_free(&o), schema_r_object(ctx);
  int32_t *rules = calloc(2u * (o.n + 1u), sizeof *rules);
  if (!rules)
    schema_fail(ctx, "schema: out of memory");
  const int32_t r = rules ? members(&o, rules, rules + o.n + 1u) : -1;
  free(rules), object_free(&o);
  return r;
}
