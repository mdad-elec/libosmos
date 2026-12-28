/* a tool call's parameters where the dialect writes them as tags: a strict tool's declared ones in their order, any
   other tool's as they come (dialect_grammar_impl.h) */
#include "dialect_grammar_impl.h"

#include "osmos/text/schema_grammar.h"

#include <stdlib.h>
#include <string.h>

typedef struct Param
{
  const char *key;
  size_t klen;
  const Json *schema; /* NULL: any value */
  bool req;
} Param;

typedef struct Params
{
  BuildCtx *bc;
  const DgParamFmt *fmt;
  const Json *root;
  Param *v;
  size_t n;
} Params;

/* a parameter's name: printable ASCII that ends no tag, none of the declared ones */
static int32_t other_name(Params *ps)
{
  GramByteClass c;
  gram_class_clear(&c);
  gram_class_set_range(&c, 0x21u, 0x7Eu);
  for (const char *p = "<>\"="; *p; p++)
    gram_class_clr(&c, (unsigned char)*p);
  SchemaKey *keys = calloc(ps->n + 1u, sizeof *keys);
  if (!keys)
    return osmos_fail(ps->bc->err, "grammar: out of memory"), -1;
  keys[0] = (SchemaKey){"", 0}; /* nor is it empty */
  for (size_t i = 0; i < ps->n; i++)
    keys[i + 1u] = (SchemaKey){ps->v[i].key, ps->v[i].klen};
  const int32_t r = schema_compile_key_except_into(ps->bc->b, keys, ps->n + 1u, &c, ps->bc->err);
  free(keys);
  return r;
}

static bool add_value(BuildCtx *bc, const DgParamFmt *fmt, int32_t rule, const char *before, int32_t value)
{
  if (value < 0)
    return true;
  DgSeq s = {0};
  dg_text(bc, &s, before);
  dg_rule(&s, value);
  dg_tag(bc, &s, fmt->close);
  return dg_add(bc, rule, &s);
}

/* the parameter named key (NULL: any the others are not), of schema's values */
static int32_t one_param(Params *ps, const Param *p)
{
  BuildCtx *bc = ps->bc;
  const DgParamFmt *fmt = ps->fmt;
  const bool closes = dg_tag_has_special(bc, fmt->close);
  const char *shut = fmt->close + strspn(fmt->close, "\n"); /* a value may end in the newline before it */
  const SchemaTextFmt text = {.forbid = closes ? NULL : shut, .forbid_len = closes ? 0 : strlen(shut),
                              .cdata = fmt->cdata, .json_apart = fmt->typed};
  SchemaParamRules v;
  if (!schema_compile_param_into(bc->b, ps->root, p ? p->schema : NULL, &text, &v, bc->err))
    return -1;
  const int32_t value = gram_build_rule(bc->b);
  if (!add_value(bc, fmt, value, fmt->typed ? "true\">" : "", v.text) ||
      !add_value(bc, fmt, value, fmt->typed ? "false\">" : "", v.json))
    return -1;
  DgSeq s = {0};
  dg_tag(bc, &s, fmt->open);
  if (p && p->key)
    dg_elem(&s, gram_build_lit(bc->b, p->key, p->klen));
  else
    dg_rule(&s, other_name(ps));
  dg_tag(bc, &s, fmt->named);
  dg_rule(&s, value);
  return dg_rule_of(bc, &s);
}

/* rule ::= param ws rest */
static bool add_step(Params *ps, int32_t rule, int32_t param, int32_t rest)
{
  DgSeq s = {0};
  dg_rule(&s, param);
  if (ps->fmt->ws_between)
    dg_rule(&s, dg_ws(ps->bc));
  dg_rule(&s, rest);
  return dg_add(ps->bc, rule, &s);
}

/* the declared parameters in order, then others where add allows them (of its schema) */
static int32_t param_chain(Params *ps, bool other, const Json *other_schema)
{
  BuildCtx *bc = ps->bc;
  bool may_end = true;
  int32_t rest = gram_build_rule(bc->b);
  if (!dg_add(bc, rest, &(DgSeq){0}))
    return -1;
  if (other)
  {
    const Param any = {.schema = other_schema};
    if (!add_step(ps, rest, one_param(ps, &any), rest))
      return -1;
  }
  for (size_t i = ps->n; i-- > 0;)
  {
    const int32_t r = gram_build_rule(bc->b);
    DgSeq skip = {0};
    dg_rule(&skip, rest);
    if (!add_step(ps, r, one_param(ps, &ps->v[i]), rest) || (!ps->v[i].req && !dg_add(bc, r, &skip)))
      return -1;
    may_end = may_end && !ps->v[i].req;
    rest = r;
  }
  DgSeq s = {0};
  if (ps->fmt->ws_between)
    dg_rule(&s, dg_ws(bc));
  dg_rule(&s, rest);
  const int32_t r = dg_rule_of(bc, &s);
  /* DeepSeek's template joins the parameters by newlines and ends them with one: none leaves an empty line */
  DgSeq blank = {0};
  dg_text(bc, &blank, "\n");
  return r >= 0 && ps->fmt->typed && may_end && !dg_add(bc, r, &blank) ? -1 : r;
}

/* a declared name the dialect reads back as it was written */
static bool name_fits(const DgParamFmt *fmt, const char *s, size_t n)
{
  if (!n || s[0] == ' ' || s[n - 1] == ' ')
    return false;
  for (size_t i = 0; i < n; i++)
    if ((unsigned char)s[i] < 0x20 || (fmt->no_name && strchr(fmt->no_name, s[i])))
      return false;
  return true;
}

static bool read_params(Params *ps, const Json *flat, const char *tool)
{
  static const char *const KNOWN[] = {"type", "properties", "required", "additionalProperties"};
  char *err = ps->bc->err;
  if (flat->type != JSON_OBJECT)
    return osmos_fail(err, "schema: tool '%s' parameters must be an object schema", tool);
  for (size_t i = 0; i < flat->n; i++)
  {
    bool known = false;
    for (size_t k = 0; k < sizeof KNOWN / sizeof KNOWN[0]; k++)
      known |= !strcmp(flat->key[i], KNOWN[k]);
    if (!known)
      return osmos_fail(err, "schema: tool '%s' parameters: '%s' is not supported beside its properties", tool,
                        flat->key[i]);
  }
  const Json *type = json_get(flat, "type"), *props = json_get(flat, "properties"), *req = json_get(flat, "required"),
             *add = json_get(flat, "additionalProperties");
  bool object = !type || (type->type == JSON_STRING && !strcmp(type->s, "object"));
  for (size_t i = 0; type && type->type == JSON_ARRAY && i < type->n; i++)
    object |= type->item[i]->type == JSON_STRING && !strcmp(type->item[i]->s, "object");
  if (!object)
    return osmos_fail(err, "schema: tool '%s' parameters must be of type object", tool);
  if (props && props->type != JSON_OBJECT)
    return osmos_fail(err, "schema: tool '%s' parameters.properties must be an object", tool);
  if (req && req->type != JSON_ARRAY)
    return osmos_fail(err, "schema: tool '%s' parameters.required must be an array", tool);
  if (add && add->type != JSON_FALSE && add->type != JSON_TRUE && add->type != JSON_OBJECT)
    return osmos_fail(err, "schema: tool '%s' additionalProperties must be boolean or schema", tool);
  const size_t np = props ? props->n : 0;
  ps->v = calloc(np + (req ? req->n : 0) + 1u, sizeof *ps->v);
  if (!ps->v)
    return osmos_fail(err, "grammar: out of memory");
  for (size_t i = 0; i < np; i++)
    ps->v[ps->n++] = (Param){props->key[i], props->klen[i], props->item[i], false};
  for (size_t i = 0; req && i < req->n; i++)
  {
    const Json *k = req->item[i];
    if (k->type != JSON_STRING)
      return osmos_fail(err, "schema: tool '%s' required must contain strings", tool);
    size_t p = 0;
    while (p < ps->n && !(ps->v[p].klen == k->len && !memcmp(ps->v[p].key, k->s, k->len)))
      p++;
    if (p == ps->n && add && add->type == JSON_FALSE)
      return osmos_fail(err, "schema: tool '%s' required param '%s' forbidden by additionalProperties: false", tool, k->s);
    if (p == ps->n)
      ps->v[ps->n++] = (Param){k->s, k->len, add && add->type == JSON_OBJECT ? add : NULL, true};
    ps->v[p].req = true;
  }
  for (size_t i = 0; i < ps->n; i++)
    if (!name_fits(ps->fmt, ps->v[i].key, ps->v[i].klen))
      return osmos_fail(err, "schema: tool '%s' parameter name '%s' cannot be written in this model's tool calls", tool,
                        ps->v[i].key);
  return true;
}

int32_t dg_params(BuildCtx *bc, const DgParamFmt *fmt, const ToolSpec *tool)
{
  Params ps = {.bc = bc, .fmt = fmt};
  if (!tool->strict || !tool->params || tool->params->type != JSON_OBJECT)
  {
    if (bc->r_any_params < 0)
      bc->r_any_params = param_chain(&ps, true, NULL);
    return bc->r_any_params;
  }
  ps.root = tool->params;
  Json *flat = schema_flatten(tool->params, tool->params, bc->err);
  const Json *add = flat && flat->type == JSON_OBJECT ? json_get(flat, "additionalProperties") : NULL;
  const int32_t r = flat && read_params(&ps, flat, tool->name)
                        ? param_chain(&ps, !add || add->type != JSON_FALSE, add && add->type == JSON_OBJECT ? add : NULL)
                        : -1;
  free(ps.v), json_free(flat);
  return r;
}
