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

static bool add_prop(Object *o, const char *key, size_t klen, const Json *schema, bool req)
{
  JsonBuf b = {0};
  if (!schema_json_dump_restricted(o->ctx, &b, key, klen))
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

/* rule's last alternative, begun with a key: ws ":" ws value rest */
static void put_value(SchemaCtx *ctx, int32_t rule, const Json *schema, int32_t rest)
{
  const GramElem ws = gram_elem_rule(schema_prim(ctx, PRIM_WS));
  gram_build_put(ctx->b, rule, ws), gram_build_put(ctx->b, rule, gram_build_text(ctx->b, ":"));
  gram_build_put(ctx->b, rule, ws);
  gram_build_put(ctx->b, rule, gram_elem_rule(schema ? schema_compile_node(ctx, schema) : schema_prim(ctx, PRIM_VALUE)));
  gram_build_put(ctx->b, rule, gram_elem_rule(rest));
}

/* any member of another key than props' */
static void add_other(Object *o, int32_t rule, int32_t rest)
{
  SchemaCtx *ctx = o->ctx;
  SchemaKey *keys = calloc(o->n ? o->n : 1u, sizeof *keys);
  if (!keys)
  {
    schema_fail(ctx, "schema: out of memory");
    return;
  }
  for (size_t i = 0; i < o->n; i++)
    keys[i] = (SchemaKey){o->props[i].spelt + 1, o->props[i].n_spelt - 2u};
  const GramByteClass chars = schema_jstr_class_for(ctx);
  const int32_t name = o->n ? schema_key_except(ctx, keys, o->n, &chars) : schema_prim(ctx, PRIM_CHARS);
  free(keys);
  const GramElem quote = gram_build_text(ctx->b, "\"");
  GRAM_ALT(ctx->b, rule, quote, gram_elem_rule(name), quote);
  put_value(ctx, rule, o->add_schema, rest);
}

/* from the last property back: `next`, that member or a later one, and `after`, what may follow a member - a comma before
   the next, so one stack holds it however many may come */
static int32_t members(Object *o)
{
  SchemaCtx *ctx = o->ctx;
  GrammarBuilder *b = ctx->b;
  const GramElem ws = gram_elem_rule(schema_prim(ctx, PRIM_WS)), comma = gram_build_text(b, ",");
  bool may_end = true;
  int32_t after = gram_build_rule(b), next = -1;
  gram_build_alt(b, after);
  if (o->add)
  {
    next = gram_build_rule(b);
    GRAM_ALT(b, after, ws, comma, ws, gram_elem_rule(next));
    add_other(o, next, after);
  }
  for (size_t i = o->n; i-- > 0 && gram_build_ok(b);)
  {
    const Prop *p = &o->props[i];
    const int32_t later = next, rest = after;
    next = gram_build_rule(b);
    GRAM_ALT(b, next, gram_build_lit(b, p->spelt, p->n_spelt));
    put_value(ctx, next, p->schema, rest);
    if (!p->req && later >= 0)
      GRAM_ALT(b, next, gram_elem_rule(later));
    may_end = may_end && !p->req;
    if (!i)
      break;
    after = gram_build_rule(b);
    if (may_end)
      gram_build_alt(b, after);
    GRAM_ALT(b, after, ws, comma, ws, gram_elem_rule(next));
  }
  const int32_t r = gram_build_rule(b);
  const GramElem open = gram_build_text(b, "{"), close = gram_build_text(b, "}");
  if (may_end)
    GRAM_ALT(b, r, open, ws, close);
  if (next >= 0)
    GRAM_ALT(b, r, open, ws, gram_elem_rule(next), ws, close);
  return r;
}

int32_t schema_compile_object(SchemaCtx *ctx, const Json *schema)
{
  Object o = {.ctx = ctx};
  int32_t r = -1;
  if (read_props(&o, schema))
    r = !o.n && o.add && !o.add_schema ? schema_prim(ctx, PRIM_OBJECT) : members(&o);
  for (size_t i = 0; i < o.n; i++)
    free(o.props[i].spelt);
  free(o.props);
  return r;
}
