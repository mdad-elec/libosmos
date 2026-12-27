#include <stdlib.h>
#include <string.h>

#include "chat_args.h"
#include "chat_common.h"

/* a function's parameter's schema, or NULL (no such tool or parameter); optionally returns root parameters for $ref */
const Json *chat_arg_schema_in(const Json *tools, const char *fn, size_t fn_n, const char *param, size_t param_n,
                               const Json **params_out)
{
  const Json *params = NULL, *props = NULL;
  for (size_t i = 0; tools && tools->type == JSON_ARRAY && i < tools->n; i++)
  {
    const Json *t = tools->item[i];
    if (is_jstr(json_get(t, "type"), "namespace"))
      continue;
    const Json *f = chat_fn_of(t);
    const Json *name = json_get(f, "name");
    if (name && name->type == JSON_STRING && name->len == fn_n && !memcmp(name->s, fn, fn_n))
      params = json_get(f, "parameters"), props = json_get(params, "properties");
  }
  if (params_out)
    *params_out = params;
  for (size_t i = 0; props && props->type == JSON_OBJECT && i < props->n; i++)
    if (props->klen[i] == param_n && !memcmp(props->key[i], param, param_n))
      return props->item[i];
  return NULL;
}

const Json *chat_arg_schema(const Json *tools, const char *fn, size_t fn_n, const char *param, size_t param_n)
{
  return chat_arg_schema_in(tools, fn, fn_n, param, param_n, NULL);
}

static const char *kind_of(const Json *v)
{
  switch (v->type)
  {
  case JSON_TRUE:
  case JSON_FALSE:
    return "boolean";
  case JSON_NULL:
    return "null";
  case JSON_INT:
    return "integer";
  case JSON_FLOAT:
    return "number";
  case JSON_OBJECT:
    return "object";
  case JSON_ARRAY:
    return "array";
  default:
    return "string";
  }
}

/* resolve a local JSON Pointer $ref ("#/$defs/Foo", "#/definitions/Foo") against root; unescapes ~1 -> /, ~0 -> ~ */
static const Json *resolve_ref(const Json *root, const Json *ref)
{
  if (!root || root->type != JSON_OBJECT || !ref || ref->type != JSON_STRING || ref->len < 2 || ref->s[0] != '#' ||
      ref->s[1] != '/')
    return NULL;
  const Json *cur = root;
  size_t i = 2;
  while (cur && cur->type == JSON_OBJECT)
  {
    const char *sl = memchr(ref->s + i, '/', ref->len - i);
    const size_t end = sl ? (size_t)(sl - ref->s) : ref->len;
    const size_t slen = end - i;
    char stk[256];
    char *seg = slen < sizeof stk ? stk : malloc(slen + 1);
    if (!seg)
      return NULL;
    size_t w = 0;
    bool ok = true;
    for (size_t k = i; k < end; k++)
    {
      if (ref->s[k] == '~')
      {
        if (k + 1 >= end || (ref->s[k + 1] != '0' && ref->s[k + 1] != '1'))
        {
          ok = false;
          break;
        }
        seg[w++] = ref->s[++k] == '1' ? '/' : '~';
      }
      else
        seg[w++] = ref->s[k];
    }
    const Json *next = NULL;
    if (ok)
      for (size_t m = 0; m < cur->n; m++)
        if (cur->klen[m] == w && (!w || !memcmp(cur->key[m], seg, w)))
        {
          next = cur->item[m];
          break;
        }
    if (seg != stk)
      free(seg);
    if (!ok || !next)
      return NULL;
    cur = next;
    if (!sl)
      return cur->type == JSON_OBJECT ? cur : NULL;
    i = end + 1;
  }
  return NULL;
}

/* kind among a "type" (one, or a list); *named whether it names any */
static bool listed(const Json *types, const char *kind, bool *named)
{
  if (types && types->type == JSON_STRING)
    return *named = true, is_jstr(types, kind);
  for (size_t i = 0; types && types->type == JSON_ARRAY && i < types->n; i++)
    if (types->item[i]->type == JSON_STRING && (*named = true) && is_jstr(types->item[i], kind))
      return true;
  return false;
}

/* the schemas one look-up visits, at most: alternatives that refer back to themselves are width^depth of them */
#define SCHEMA_VISITS 4096

static bool allows_in(const Json *schema, const Json *root, const char *kind, int depth, int *visits, bool *named)
{
  if (!schema || schema->type != JSON_OBJECT || depth > 8 || *visits <= 0)
    return false;
  --*visits;
  const Json *ref = json_get(schema, "$ref");
  if (ref)
  {
    const Json *target = resolve_ref(root, ref);
    if (target && allows_in(target, root, kind, depth + 1, visits, named))
      return true;
  }
  if (listed(json_get(schema, "type"), kind, named))
    return true;
  static const char *const kComb[] = {"anyOf", "oneOf", "allOf"};
  for (int a = 0; a < 3; a++)
  {
    const Json *alts = json_get(schema, kComb[a]);
    for (size_t i = 0; alts && alts->type == JSON_ARRAY && i < alts->n; i++)
      if (allows_in(alts->item[i], root, kind, depth + 1, visits, named))
        return true;
  }
  const Json *en = json_get(schema, "enum");
  if (en && en->type == JSON_ARRAY && en->n)
  {
    *named = true;
    for (size_t i = 0; i < en->n; i++)
      if (!strcmp(kind_of(en->item[i]), kind))
        return true;
  }
  const Json *cv = json_get(schema, "const");
  if (cv)
  {
    *named = true;
    if (!strcmp(kind_of(cv), kind))
      return true;
  }
  if (json_get(schema, "properties") || json_get(schema, "additionalProperties") || json_get(schema, "patternProperties"))
  {
    *named = true;
    if (!strcmp(kind, "object"))
      return true;
  }
  if (json_get(schema, "items") || json_get(schema, "prefixItems"))
  {
    *named = true;
    if (!strcmp(kind, "array"))
      return true;
  }
  return false;
}

/* the schema allows kind: its "type", anyOf/oneOf/allOf, local $ref, enum/const, or properties/items. a schema that
   names no type - or none - a string's alone, as vLLM's qwen3coder parser takes it */
static bool allows(const Json *schema, const Json *root, const char *kind)
{
  bool named = false;
  int visits = SCHEMA_VISITS;
  if (allows_in(schema, root, kind, 0, &visits, &named))
    return true;
  return !named && !strcmp(kind, "string");
}

static bool is_ascii_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

/* a parameter's value into args: its JSON where that is no string and of a type allowed, else its text */
void chat_arg_value_in(JsonBuf *args, const char *raw, size_t n, const Json *schema, const Json *root)
{
  char jerr[OSMOS_ERR] = "";
  Json *v = json_parse_within(raw, n, CHAT_ARGS_BUDGET, NULL, jerr);
  if (v)
  {
    const char *kind = kind_of(v);
    const bool typed = strcmp(kind, "string") &&
                       (allows(schema, root, kind) || (!strcmp(kind, "integer") && allows(schema, root, "number")));
    if (typed)
      json_dump(args, v);
    else
      json_dump_string(args, raw, n);
    json_free(v);
    return;
  }
  if (schema)
  {
    const char *p = raw;
    size_t pn = n;
    while (pn && is_ascii_ws(*p))
      p++, pn--;
    while (pn && is_ascii_ws(p[pn - 1]))
      pn--;
    if (((pn == 4 && !memcmp(p, "True", 4)) || (pn == 5 && !memcmp(p, "False", 5))) &&
        allows(schema, root, "boolean") && !allows(schema, root, "string"))
    {
      json_puts(args, pn == 4 ? "true" : "false");
      return;
    }
    if (pn == 4 && !memcmp(p, "None", 4) && allows(schema, root, "null") && !allows(schema, root, "string"))
    {
      json_puts(args, "null");
      return;
    }
  }
  json_dump_string(args, raw, n);
}

void chat_arg_value(JsonBuf *args, const char *raw, size_t n, const Json *schema)
{
  chat_arg_value_in(args, raw, n, schema, NULL);
}
