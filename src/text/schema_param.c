/* a tool parameter in a dialect that writes strings as bare text: what its schema takes as text, and what as JSON
   (schema_grammar.h) */
#include "grammar_impl.h"
#include "schema_impl.h"

#include <stdlib.h>
#include <string.h>

#define CDATA_OPEN  "<![CDATA["
#define CDATA_CLOSE "]]>"

typedef struct ParamCtx
{
  SchemaCtx *s;
  const SchemaTextFmt *fmt;
  int32_t text, json; /* the rules the alternatives go to, -1 before the first */
} ParamCtx;

static bool holds(const char *s, size_t n, const char *part, size_t pn)
{
  for (size_t i = 0; pn && i + pn <= n; i++)
    if (!memcmp(s + i, part, pn))
      return true;
  return false;
}

static bool add_to(ParamCtx *p, int32_t *rule, const GramElem *e, uint32_t n)
{
  if (*rule < 0)
    *rule = gram_build_rule(p->s->b);
  return *rule >= 0 && gram_build_add_alt(p->s->b, *rule, e, n);
}

/* e, and e in a CDATA section */
static bool add_in_cdata(ParamCtx *p, int32_t *rule, GramElem e)
{
  GrammarBuilder *b = p->s->b;
  const GramElem seq[3] = {gram_build_lit(b, CDATA_OPEN, strlen(CDATA_OPEN)), e,
                           gram_build_lit(b, CDATA_CLOSE, strlen(CDATA_CLOSE))};
  return add_to(p, rule, seq, 3);
}

static GramByteClass class_without(const char *chars)
{
  GramByteClass c = gram_text_any();
  for (; *chars; chars++)
    gram_class_clr(&c, (uint8_t)*chars);
  return c;
}

static bool text_span(ParamCtx *p, const GramByteClass *cls, const char *forbid, size_t forbid_len, uint32_t min,
                      uint32_t max, GramElem *out)
{
  GrammarBuilder *b = p->s->b;
  GramSpan sp = {.forbid = -1, .min = min, .max = max};
  const int32_t ci = gram_build_add_class(b, cls);
  if (forbid_len)
    sp.forbid = gram_build_add_forbid(b, forbid, forbid_len);
  if (ci < 0 || (forbid_len && sp.forbid < 0))
    return false;
  sp.cls = (uint32_t)ci;
  const int32_t si = gram_build_add_span(b, &sp);
  *out = gram_elem_span(si);
  return si >= 0;
}

static bool add_run(ParamCtx *p, uint32_t min, uint32_t max)
{
  const SchemaTextFmt *f = p->fmt;
  if (max == 0)
    return add_to(p, &p->text, NULL, 0);
  const GramByteClass any = gram_text_any();
  GramElem run;
  if (!f->cdata)
    return text_span(p, &any, f->forbid, f->forbid_len, min, max, &run) && add_to(p, &p->text, &run, 1);

  GramElem in;
  if (!text_span(p, &any, CDATA_CLOSE, strlen(CDATA_CLOSE), min, max, &in) || !add_in_cdata(p, &p->text, in))
    return false;
  if (min || max != GRAM_SPAN_UNBOUNDED)
  {
    /* bare, an entity would be read as fewer characters than it is written with */
    const GramByteClass bare = class_without("<&");
    return text_span(p, &bare, NULL, 0, min, max, &run) && add_to(p, &p->text, &run, 1);
  }
  /* bare: anything that does not begin as a CDATA section would */
  const GramByteClass begin = class_without("< \t\r\n");
  GramByteClass ws;
  gram_class_clear(&ws);
  gram_class_set(&ws, ' '), gram_class_set(&ws, '\t'), gram_class_set(&ws, '\r'), gram_class_set(&ws, '\n');
  const int32_t c_ws = gram_build_add_class(p->s->b, &ws), c_begin = gram_build_add_class(p->s->b, &begin);
  if (c_ws < 0 || c_begin < 0 || !text_span(p, &any, f->forbid, f->forbid_len, 0, max, &run))
    return false;
  const GramElem seq[3] = {gram_elem_utf8_star(c_ws), gram_elem_utf8_char(c_begin), run};
  return add_to(p, &p->text, seq, 1) && add_to(p, &p->text, seq, 3);
}

/* the strings of values, each as the template writes it */
static bool add_values(ParamCtx *p, const Json *const *values, size_t n)
{
  const SchemaTextFmt *f = p->fmt;
  GramLitAlt *alts = calloc(n ? n : 1u, sizeof *alts);
  char **own = calloc(n ? n : 1u, sizeof *own);
  size_t k = 0;
  bool ok = alts && own;
  if (!ok)
    schema_fail(p->s, "schema: out of memory");
  for (size_t i = 0; ok && i < n; i++)
  {
    const Json *v = values[i];
    if (v->type != JSON_STRING)
      continue;
    const bool wrap = f->cdata && (memchr(v->s, '<', v->len) || memchr(v->s, '&', v->len) || memchr(v->s, '\n', v->len));
    if (wrap ? holds(v->s, v->len, CDATA_CLOSE, strlen(CDATA_CLOSE)) : holds(v->s, v->len, f->forbid, f->forbid_len))
    {
      schema_fail(p->s, "schema: a string value holds the text that would close its parameter: %.64s", v->s);
      ok = false;
      break;
    }
    alts[k] = (GramLitAlt){.s = v->s, .len = v->len};
    if (wrap)
    {
      const size_t on = strlen(CDATA_OPEN), cn = strlen(CDATA_CLOSE);
      own[k] = malloc(on + v->len + cn);
      if (!own[k])
      {
        schema_fail(p->s, "schema: out of memory");
        ok = false;
        break;
      }
      memcpy(own[k], CDATA_OPEN, on), memcpy(own[k] + on, v->s, v->len), memcpy(own[k] + on + v->len, CDATA_CLOSE, cn);
      alts[k] = (GramLitAlt){.s = own[k], .len = on + v->len + cn};
    }
    k++;
  }
  if (ok && k)
  {
    const int32_t set = gram_build_rule(p->s->b);
    const GramElem e = gram_elem_rule(set);
    ok = set >= 0 && gram_build_add_lit_alts(p->s->b, set, alts, k) && add_to(p, &p->text, &e, 1);
  }
  for (size_t i = 0; own && i < n; i++)
    free(own[i]);
  free(own), free(alts);
  return ok;
}

static bool add_text(ParamCtx *p, const Json *schema)
{
  const Json *cv = json_get(schema, "const"), *en = json_get(schema, "enum");
  if (cv)
    return add_values(p, &cv, 1);
  if (en)
    return add_values(p, (const Json *const *)en->item, en->n);
  SchemaStringLimits lim;
  if (!schema_string_limits(p->s, schema, &lim))
    return false;
  if (!lim.pattern && !lim.format)
    return add_run(p, lim.min, lim.max);
  /* its first rule, made before the pattern's: what follows it is the pattern's alone */
  const int32_t first = gram_build_rule(p->s->b);
  const int32_t in = lim.pattern ? schema_compile_pattern(p->s, lim.pattern->s, lim.pattern->len, true)
                                 : schema_compile_format(p->s, lim.format->s, true);
  const GramElem e = gram_elem_rule(in), whole = gram_elem_rule(first);
  if (first < 0 || in < 0 || !gram_build_add_alt(p->s->b, first, &e, 1))
    return false;
  if (!p->fmt->cdata)
    return add_to(p, &p->text, &whole, 1);
  /* bare only where nothing in it could be read as an entity or a tag */
  const bool bare = !gram_build_writes(p->s->b, first, '&') && !gram_build_writes(p->s->b, first, '<');
  return add_in_cdata(p, &p->text, whole) && (!bare || add_to(p, &p->text, &whole, 1));
}

static bool add_json(ParamCtx *p, int32_t rule)
{
  const GramElem e = gram_elem_rule(rule);
  return rule >= 0 && add_to(p, &p->json, &e, 1) && (!p->fmt->cdata || add_in_cdata(p, &p->json, e));
}

/* whether const / enum leaves a value of the types in mask */
static bool has_value_of(const Json *schema, uint32_t mask)
{
  const Json *cv = json_get(schema, "const"), *en = json_get(schema, "enum");
  if (cv)
    return schema_json_matches_type_mask(cv, mask);
  if (!en)
    return true;
  for (size_t i = 0; i < en->n; i++)
    if (schema_json_matches_type_mask(en->item[i], mask))
      return true;
  return false;
}

static bool add_param(ParamCtx *p, const Json *schema, uint32_t depth)
{
  SchemaCtx *s = p->s;
  if (depth > SCHEMA_MAX_DEPTH)
    return schema_fail(s, "schema: nesting depth exceeds %u", SCHEMA_MAX_DEPTH), false;
  const Json *flat = schema_keep(s, schema_resolve_and_flatten(s, schema, 0));
  if (!flat)
    return false;
  if (flat->type == JSON_FALSE)
    return schema_fail(s, "schema: false schema accepts no JSON values"), false;
  if (flat->type == JSON_TRUE || !flat->n) /* any value: its JSON is text too, but where the two are told apart */
    return add_run(p, 0, GRAM_SPAN_UNBOUNDED) && (!p->fmt->json_apart || add_json(p, schema_r_value(s)));

  const Json *any = json_get(flat, "anyOf"), *one = json_get(flat, "oneOf"), *alts = any ? any : one;
  if (any && one)
    return schema_fail(s, "schema: combining both 'anyOf' and 'oneOf' in one schema is not supported"), false;
  if (alts)
  {
    if (alts->type != JSON_ARRAY || !alts->n)
      return schema_fail(s, "schema: '%s' must be a non-empty array", any ? "anyOf" : "oneOf"), false;
    const Json *base = schema_keep(s, schema_without(s, flat, any ? "anyOf" : "oneOf"));
    if (!base)
      return false;
    for (size_t i = 0; i < alts->n; i++)
    {
      const Json *m = schema_keep(s, schema_merge_two(s, base, alts->item[i], 0));
      if (!m || !add_param(p, m, depth + 1u))
        return false;
    }
    return true;
  }

  const Json *en = json_get(flat, "enum");
  if (en && (en->type != JSON_ARRAY || !en->n))
    return schema_fail(s, "schema: 'enum' must be a non-empty array"), false;
  uint32_t mask = 0;
  if (!schema_type_mask(s, flat, &mask))
    return false;
  const uint32_t other = mask & ~(uint32_t)TY_STRING;
  const bool text = (mask & TY_STRING) && has_value_of(flat, TY_STRING), json = other && has_value_of(flat, other);
  if (!text && !json)
    return schema_fail(s, "schema: no 'enum' or 'const' value matches 'type'"), false;
  if (text && !add_text(p, flat))
    return false;
  if (!json)
    return true;
  Json *typed = schema_keep(s, schema_json_clone(flat));
  if (!typed || !schema_json_obj_set(typed, "type", schema_json_type_of_mask(other)))
    return schema_fail(s, "schema: out of memory"), false;
  return add_json(p, schema_compile_node(s, typed, -1));
}

bool schema_compile_param_into(GrammarBuilder *b, const Json *root, const Json *schema, const SchemaTextFmt *fmt,
                               SchemaParamRules *out, char err[OSMOS_ERR])
{
  osmos_clear(err);
  const Json anything = {.type = JSON_TRUE};
  SchemaCtx ctx;
  schema_ctx_init(&ctx, b, root ? root : &anything, err);
  ParamCtx p = {.s = &ctx, .fmt = fmt, .text = -1, .json = -1};
  const bool ok = add_param(&p, schema ? schema : &anything, 0);
  *out = (SchemaParamRules){.text = p.text, .json = p.json};
  return schema_ctx_end(&ctx, ok ? 0 : -1) == 0;
}

Json *schema_flatten(const Json *root, const Json *schema, char err[OSMOS_ERR])
{
  osmos_clear(err);
  SchemaCtx ctx = {.root = root, .err = err};
  return schema_resolve_and_flatten(&ctx, schema, 0);
}

int32_t schema_compile_key_except_into(GrammarBuilder *b, SchemaKey *keys, size_t n, const GramByteClass *cls,
                                       char err[OSMOS_ERR])
{
  osmos_clear(err);
  SchemaCtx ctx;
  schema_ctx_init(&ctx, b, NULL, err);
  return schema_ctx_end(&ctx, schema_key_except(&ctx, keys, n, cls));
}
