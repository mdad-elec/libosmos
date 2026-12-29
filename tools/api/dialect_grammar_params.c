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
  for (const char *p = ps->fmt->no_name; p && *p; p++)
    gram_class_clr(&c, (unsigned char)*p);
  SchemaKey *keys = calloc(ps->n + 1u, sizeof *keys);
  if (!keys)
    return gram_build_fail(ps->bc->b, "grammar: out of memory"), -1;
  keys[0] = (SchemaKey){"", 0}; /* nor is it empty */
  for (size_t i = 0; i < ps->n; i++)
    keys[i + 1u] = (SchemaKey){ps->v[i].key, ps->v[i].klen};
  const int32_t r = schema_compile_key_except_into(ps->bc->b, keys, ps->n + 1u, &c, ps->bc->err);
  free(keys);
  return r;
}

static void add_value(BuildCtx *bc, const DgParamFmt *fmt, int32_t rule, const char *before, int32_t value)
{
  if (value < 0)
    return;
  gram_build_alt(bc->b, rule);
  dg_text(bc, rule, fmt->typed ? before : ""), dg_rule(bc, rule, value), dg_tag(bc, rule, fmt->close);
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
  schema_compile_param_into(bc->b, ps->root, p->schema, &text, &v, bc->err);
  const int32_t value = gram_build_rule(bc->b), r = dg_open(bc);
  add_value(bc, fmt, value, "true\">", v.text);
  add_value(bc, fmt, value, "false\">", v.json);
  dg_tag(bc, r, fmt->open);
  if (p->key)
    gram_build_put(bc->b, r, gram_build_lit(bc->b, p->key, p->klen));
  else
    dg_rule(bc, r, other_name(ps));
  dg_tag(bc, r, fmt->named), dg_rule(bc, r, value);
  return r;
}

/* rule ::= param ws rest */
static void add_step(Params *ps, int32_t rule, const Param *p, int32_t rest)
{
  const int32_t param = one_param(ps, p);
  gram_build_alt(ps->bc->b, rule);
  dg_rule(ps->bc, rule, param);
  if (ps->fmt->ws_between)
    dg_rule(ps->bc, rule, ps->bc->r_ws);
  dg_rule(ps->bc, rule, rest);
}

/* the declared parameters in order, then others where add allows them (of its schema) */
static int32_t param_chain(Params *ps, bool other, const Json *other_schema)
{
  BuildCtx *bc = ps->bc;
  bool may_end = true;
  int32_t rest = dg_open(bc);
  if (other)
    add_step(ps, rest, &(Param){.schema = other_schema}, rest);
  for (size_t i = ps->n; i-- > 0 && gram_build_ok(bc->b);)
  {
    const int32_t r = gram_build_rule(bc->b);
    add_step(ps, r, &ps->v[i], rest);
    if (!ps->v[i].req)
      GRAM_ALT(bc->b, r, gram_elem_rule(rest));
    may_end = may_end && !ps->v[i].req;
    rest = r;
  }
  const int32_t r = dg_open(bc);
  if (ps->fmt->ws_between)
    dg_rule(bc, r, bc->r_ws);
  dg_rule(bc, r, rest);
  /* DeepSeek's template joins the parameters by newlines and ends them with one: none leaves an empty line */
  if (ps->fmt->typed && may_end)
    GRAM_ALT(bc->b, r, gram_build_text(bc->b, "\n"));
  return r;
}

/* a declared name the dialect reads back as it was written */
static bool name_fits(const DgParamFmt *fmt, const char *s, size_t n)
{
  if (!n || s[0] == ' ' || s[n - 1] == ' ')
    return false;
  for (size_t i = 0; i < n; i++)
    if ((unsigned char)s[i] < 0x20 || (unsigned char)s[i] == 0x7F || (fmt->no_name && strchr(fmt->no_name, s[i])))
      return false;
  return true;
}

static bool read_params(Params *ps, const Json *flat, const char *tool)
{
  static const char *const KNOWN[] = {"type", "properties", "required", "additionalProperties"};
  GrammarBuilder *b = ps->bc->b;
  if (flat->type != JSON_OBJECT)
    return gram_build_fail(b, "schema: tool '%s' parameters must be an object schema", tool), false;
  for (size_t i = 0; i < flat->n; i++)
  {
    bool known = false;
    for (size_t k = 0; k < sizeof KNOWN / sizeof KNOWN[0]; k++)
      known |= !strcmp(flat->key[i], KNOWN[k]);
    if (!known)
      return gram_build_fail(b, "schema: tool '%s' parameters: '%s' is not supported beside its properties", tool,
                        flat->key[i]), false;
  }
  const Json *type = json_get(flat, "type"), *props = json_get(flat, "properties"), *req = json_get(flat, "required"),
             *add = json_get(flat, "additionalProperties");
  bool object = !type || (type->type == JSON_STRING && !strcmp(type->s, "object"));
  for (size_t i = 0; type && type->type == JSON_ARRAY && i < type->n; i++)
    object |= type->item[i]->type == JSON_STRING && !strcmp(type->item[i]->s, "object");
  if (!object)
    return gram_build_fail(b, "schema: tool '%s' parameters must be of type object", tool), false;
  if (props && props->type != JSON_OBJECT)
    return gram_build_fail(b, "schema: tool '%s' parameters.properties must be an object", tool), false;
  if (req && req->type != JSON_ARRAY)
    return gram_build_fail(b, "schema: tool '%s' parameters.required must be an array", tool), false;
  if (add && add->type != JSON_FALSE && add->type != JSON_TRUE && add->type != JSON_OBJECT)
    return gram_build_fail(b, "schema: tool '%s' additionalProperties must be boolean or schema", tool), false;
  const size_t np = props ? props->n : 0;
  ps->v = calloc(np + (req ? req->n : 0) + 1u, sizeof *ps->v);
  if (!ps->v)
    return gram_build_fail(b, "grammar: out of memory"), false;
  for (size_t i = 0; i < np; i++)
    ps->v[ps->n++] = (Param){props->key[i], props->klen[i], props->item[i], false};
  for (size_t i = 0; req && i < req->n; i++)
  {
    const Json *k = req->item[i];
    if (k->type != JSON_STRING)
      return gram_build_fail(b, "schema: tool '%s' required must contain strings", tool), false;
    size_t p = 0;
    while (p < ps->n && !(ps->v[p].klen == k->len && !memcmp(ps->v[p].key, k->s, k->len)))
      p++;
    if (p == ps->n && add && add->type == JSON_FALSE)
      return gram_build_fail(b, "schema: tool '%s' required param '%s' forbidden by additionalProperties: false", tool,
                             k->s),
             false;
    if (p == ps->n)
      ps->v[ps->n++] = (Param){k->s, k->len, add && add->type == JSON_OBJECT ? add : NULL, true};
    ps->v[p].req = true;
  }
  for (size_t i = 0; i < ps->n; i++)
    if (!name_fits(ps->fmt, ps->v[i].key, ps->v[i].klen))
      return gram_build_fail(b, "schema: tool '%s' parameter name '%s' cannot be written in this model's tool calls", tool,
                        ps->v[i].key), false;
  return true;
}

int32_t dg_params(BuildCtx *bc, const DgParamFmt *fmt, const ToolSpec *tool)
{
  Params ps = {.bc = bc, .fmt = fmt};
  if (!tool->strict || !tool->params || tool->params->type == JSON_NULL || tool->params->type == JSON_TRUE)
  {
    if (bc->r_any_params < 0)
      bc->r_any_params = param_chain(&ps, true, NULL);
    return bc->r_any_params;
  }
  ps.root = tool->params;
  Json *flat = schema_flatten(bc->b, tool->params, tool->params, bc->err);
  const Json *add = flat && flat->type == JSON_OBJECT ? json_get(flat, "additionalProperties") : NULL;
  const int32_t r = flat && read_params(&ps, flat, tool->name)
                        ? param_chain(&ps, !add || add->type != JSON_FALSE, add && add->type == JSON_OBJECT ? add : NULL)
                        : -1;
  free(ps.v), json_free(flat);
  return r;
}
