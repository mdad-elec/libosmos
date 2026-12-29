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

/* a new alternative of *rule, made where it is the first; e in a CDATA section, or alone */
static void add_to(ParamCtx *p, int32_t *rule, bool cdata, GramElem e)
{
  GrammarBuilder *b = p->s->b;
  if (*rule < 0)
    *rule = gram_build_rule(b);
  if (cdata)
    GRAM_ALT(b, *rule, gram_build_text(b, CDATA_OPEN), e, gram_build_text(b, CDATA_CLOSE));
  else
    GRAM_ALT(b, *rule, e);
}

static GramByteClass class_without(const char *chars)
{
  GramByteClass c = gram_text_any();
  for (; *chars; chars++)
    gram_class_clr(&c, (uint8_t)*chars);
  return c;
}

static GramElem text_span(ParamCtx *p, const GramByteClass *cls, const char *forbid, size_t n, uint32_t min, uint32_t max)
{
  GrammarBuilder *b = p->s->b;
  const GramSpan sp = {.cls = (uint32_t)gram_build_add_class(b, cls),
                       .forbid = n ? gram_build_add_forbid(b, forbid, n) : -1, .min = min, .max = max};
  return gram_elem_span(gram_build_add_span(b, &sp));
}

static void add_run(ParamCtx *p, uint32_t min, uint32_t max)
{
  const SchemaTextFmt *f = p->fmt;
  GrammarBuilder *b = p->s->b;
  const GramByteClass any = gram_text_any();
  if (max == 0)
  {
    if (p->text < 0)
      p->text = gram_build_rule(b);
    gram_build_alt(b, p->text);
    return;
  }
  if (!f->cdata)
  {
    add_to(p, &p->text, false, text_span(p, &any, f->forbid, f->forbid_len, min, max));
    return;
  }
  add_to(p, &p->text, true, text_span(p, &any, CDATA_CLOSE, strlen(CDATA_CLOSE), min, max));
  if (min || max != GRAM_SPAN_UNBOUNDED)
  {
    /* bare, an entity would be read as fewer characters than it is written with */
    const GramByteClass bare = class_without("<&");
    add_to(p, &p->text, false, text_span(p, &bare, f->forbid, f->forbid_len, min, max));
    return;
  }
  /* bare: anything that does not begin as a CDATA section would */
  GramByteClass begin = class_without("< \t\r\n");
  if (f->forbid_len == 1u)
    gram_class_clr(&begin, (uint8_t)f->forbid[0]);
  GramByteClass ws;
  gram_class_clear(&ws);
  gram_class_set(&ws, ' '), gram_class_set(&ws, '\t'), gram_class_set(&ws, '\r'), gram_class_set(&ws, '\n');
  const GramElem lead = gram_elem_utf8_star(gram_build_add_class(b, &ws));
  add_to(p, &p->text, false, lead);
  GRAM_ALT(b, p->text, lead, gram_elem_utf8_char(gram_build_add_class(b, &begin)),
           text_span(p, &any, f->forbid, f->forbid_len, 0, max));
}

/* the strings of values that satisfy schema's sibling constraints, each as the template writes it */
static void add_values(ParamCtx *p, const Json *schema, const Json *const *values, size_t n)
{
  const SchemaTextFmt *f = p->fmt;
  GramLitAlt *alts = calloc(n ? n : 1u, sizeof *alts);
  JsonBuf *text = calloc(n ? n : 1u, sizeof *text);
  size_t k = 0;
  bool oom = !alts || !text;
  for (size_t i = 0; !oom && gram_build_ok(p->s->b) && i < n; i++)
  {
    const Json *v = values[i];
    if (v->type != JSON_STRING || !schema_val_matches_siblings(p->s, schema, v))
      continue;
    const bool wrap = f->cdata && (memchr(v->s, '<', v->len) || memchr(v->s, '&', v->len) || memchr(v->s, '\n', v->len));
    if (wrap ? holds(v->s, v->len, CDATA_CLOSE, strlen(CDATA_CLOSE)) : holds(v->s, v->len, f->forbid, f->forbid_len))
      schema_fail(p->s, "schema: a string value holds the text that would close its parameter: %.64s", v->s);
    if (wrap)
      json_puts(&text[k], CDATA_OPEN);
    json_put(&text[k], v->s, v->len);
    if (wrap)
      json_puts(&text[k], CDATA_CLOSE);
    oom = text[k].oom;
    alts[k] = (GramLitAlt){.s = text[k].p, .len = text[k].n}, k++;
  }
  if (oom)
    schema_fail(p->s, "schema: out of memory");
  else if (k && gram_build_ok(p->s->b))
  {
    const int32_t set = gram_build_rule(p->s->b);
    gram_build_add_lit_alts(p->s->b, set, alts, k);
    add_to(p, &p->text, false, gram_elem_rule(set));
  }
  for (size_t i = 0; i < k; i++)
    free(text[i].p);
  free(text), free(alts);
}

static bool may_write_all(const GrammarBuilder *b, int32_t first, const char *s, size_t n)
{
  if (!n)
    return false;
  for (size_t i = 0; i < n; i++)
    if (!gram_build_writes(b, first, (uint8_t)s[i]))
      return false;
  return true;
}

static void add_text(ParamCtx *p, const Json *schema)
{
  GrammarBuilder *b = p->s->b;
  const Json *cv = json_get(schema, "const"), *en = json_get(schema, "enum");
  SchemaStringLimits lim;
  if (cv)
    add_values(p, schema, &cv, 1);
  else if (en)
    add_values(p, schema, (const Json *const *)en->item, en->n);
  else if (!schema_string_limits(p->s, schema, &lim))
    return;
  else if (!lim.pattern && !lim.format)
    add_run(p, lim.min, lim.max);
  else
  {
    /* its first rule, made before the pattern's: what follows it is the pattern's alone */
    const int32_t first = gram_build_rule(b);
    GRAM_ALT(b, first, gram_elem_rule(schema_compile_limited(p->s, &lim, true)));
    if (!gram_build_ok(b))
      return;
    /* bare only where nothing in it could be read as an entity, a tag, or the parameter's close; CDATA only where it
       cannot write ]]> */
    const bool bare = (!p->fmt->cdata || (!gram_build_writes(b, first, '&') && !gram_build_writes(b, first, '<'))) &&
                      !may_write_all(b, first, p->fmt->forbid, p->fmt->forbid_len);
    const bool cdata = p->fmt->cdata && !may_write_all(b, first, CDATA_CLOSE, strlen(CDATA_CLOSE));
    if (cdata)
      add_to(p, &p->text, true, gram_elem_rule(first));
    if (bare)
      add_to(p, &p->text, false, gram_elem_rule(first));
    if (!cdata && !bare)
      schema_fail(p->s, "schema: pattern could emit the text that closes its parameter");
  }
}

static int32_t compile_json_restricted(ParamCtx *p, const Json *schema, const char *forbid, size_t forbid_len,
                                       bool no_amp)
{
  SchemaCtx sub;
  schema_ctx_init(&sub, p->s->b, p->s->root);
  sub.str_forbid = forbid;
  sub.str_forbid_len = forbid_len;
  sub.str_no_amp = no_amp;
  const int32_t r = schema_compile_node(&sub, schema);
  for (size_t i = 0; i < sub.n_kept; i++)
    json_free(sub.kept[i]);
  free(sub.kept);
  return r;
}

static void add_json_schema(ParamCtx *p, const Json *schema)
{
  const SchemaTextFmt *f = p->fmt;
  if (!f->cdata)
  {
    const int32_t r = f->forbid_len ? compile_json_restricted(p, schema, f->forbid, f->forbid_len, false)
                                    : schema_compile_node(p->s, schema);
    add_to(p, &p->json, false, gram_elem_rule(r));
    return;
  }
  /* On CDATA dialects (MC5), bare forbids '&' + f->forbid while CDATA forbids ']]>'. Probe on a scratch builder so a
     schema valid in only one framing (e.g. format:"uri" in CDATA or pattern:"^a]]>b$" bare) doesn't poison p->s->b */
  bool bare_ok = false, cdata_ok = false;
  char bare_err[OSMOS_ERR] = "", cdata_err[OSMOS_ERR] = "";
  for (int mode = 0; mode < 2; mode++)
  {
    GrammarBuilder *probe = gram_build_create();
    if (!probe)
    {
      schema_fail(p->s, "schema: out of memory");
      return;
    }
    SchemaCtx sub;
    schema_ctx_init(&sub, probe, p->s->root);
    sub.str_forbid = mode ? CDATA_CLOSE : f->forbid;
    sub.str_forbid_len = mode ? strlen(CDATA_CLOSE) : f->forbid_len;
    sub.str_no_amp = (mode == 0);
    (void)schema_compile_node(&sub, schema);
    const bool ok = schema_ctx_end(&sub, 0, mode ? cdata_err : bare_err) == 0;
    gram_build_destroy(probe);
    if (mode == 0)
      bare_ok = ok;
    else
      cdata_ok = ok;
  }
  if (!bare_ok && !cdata_ok)
  {
    schema_fail(p->s, "%s", cdata_err[0] ? cdata_err : bare_err);
    return;
  }
  if (bare_ok)
    add_to(p, &p->json, false, gram_elem_rule(compile_json_restricted(p, schema, f->forbid, f->forbid_len, true)));
  if (cdata_ok)
    add_to(p, &p->json, true, gram_elem_rule(compile_json_restricted(p, schema, CDATA_CLOSE, strlen(CDATA_CLOSE), false)));
}

/* whether const / enum leaves a value of the types in mask that also satisfies sibling constraints */
static bool has_value_of(SchemaCtx *s, const Json *schema, uint32_t mask)
{
  const Json *cv = json_get(schema, "const"), *en = json_get(schema, "enum");
  if (cv)
    return schema_json_matches_type_mask(cv, mask) && schema_val_matches_siblings(s, schema, cv);
  if (!en)
    return true;
  for (size_t i = 0; i < en->n && gram_build_ok(s->b); i++)
    if (schema_json_matches_type_mask(en->item[i], mask) && schema_val_matches_siblings(s, schema, en->item[i]))
      return true;
  return false;
}

static void add_param(ParamCtx *p, const Json *schema, uint32_t depth)
{
  SchemaCtx *s = p->s;
  if (depth > SCHEMA_MAX_DEPTH)
    schema_fail(s, "schema: nesting depth exceeds %u", SCHEMA_MAX_DEPTH);
  const Json *flat = gram_build_ok(s->b) ? schema_keep(s, schema_resolve_and_flatten(s, schema, 0)) : NULL;
  if (!flat)
    return;
  if (flat->type == JSON_FALSE)
  {
    schema_fail(s, "schema: false schema accepts no JSON values");
    return;
  }
  if (flat->type == JSON_TRUE || !flat->n) /* any value: its JSON is text too, but where the two are told apart */
  {
    add_run(p, 0, GRAM_SPAN_UNBOUNDED);
    if (p->fmt->json_apart)
    {
      const Json anything = {.type = JSON_TRUE};
      add_json_schema(p, &anything);
    }
    return;
  }

  const Json *any = json_get(flat, "anyOf"), *one = json_get(flat, "oneOf"), *alts = any ? any : one;
  const char *kw = any ? "anyOf" : "oneOf";
  const Json *cv = json_get(flat, "const"), *en = json_get(flat, "enum");
  if (any && one)
    schema_fail(s, "schema: combining both 'anyOf' and 'oneOf' in one schema is not supported");
  if (alts && (alts->type != JSON_ARRAY || !alts->n))
  {
    schema_fail(s, "schema: '%s' must be a non-empty array", kw);
    return;
  }
  if (en && (en->type != JSON_ARRAY || !en->n))
    schema_fail(s, "schema: 'enum' must be a non-empty array");
  if (alts && !cv && !en)
  {
    const Json *base = schema_keep(s, schema_without(s, flat, kw));
    const Json **eff = calloc(alts->n, sizeof *eff);
    if (!eff)
    {
      schema_fail(s, "schema: out of memory");
      return;
    }
    for (size_t i = 0; gram_build_ok(s->b) && i < alts->n; i++)
      eff[i] = schema_keep(s, schema_merge_two(s, base, alts->item[i], 0));
    if (gram_build_ok(s->b) && one)
      (void)schema_check_oneof_disjoint(s, eff, alts->n);
    for (size_t i = 0; gram_build_ok(s->b) && i < alts->n; i++)
      if (eff[i])
        add_param(p, eff[i], depth + 1u);
    free(eff);
    return;
  }

  uint32_t mask = 0;
  if (!gram_build_ok(s->b) || !schema_type_mask(s, flat, &mask))
    return;
  if (cv && en)
  {
    bool in_enum = false;
    for (size_t i = 0; i < en->n; i++)
      in_enum |= schema_json_equal(cv, en->item[i]);
    if (!in_enum)
    {
      schema_fail(s, "schema: 'const' value is not in 'enum'");
      return;
    }
  }
  const uint32_t eff = (cv || en) && !json_get(flat, "type") ? TY_ALL : mask;
  const uint32_t other = eff & ~(uint32_t)TY_STRING;
  const bool text = (eff & TY_STRING) && has_value_of(s, flat, TY_STRING);
  const bool json = other && has_value_of(s, flat, other);
  if (!gram_build_ok(s->b))
    return;
  if (!text && !json)
  {
    schema_fail(s, "schema: no 'enum' or 'const' value satisfies schema constraints");
    return;
  }
  if (text)
    add_text(p, flat);
  if (!json)
    return;
  Json *typed = schema_keep(s, schema_json_clone(flat));
  if (typed && schema_json_obj_set(typed, "type", schema_json_type_of_mask(other)))
    add_json_schema(p, typed);
  else
    schema_fail(s, "schema: out of memory");
}

bool schema_compile_param_into(GrammarBuilder *b, const Json *root, const Json *schema, const SchemaTextFmt *fmt,
                               SchemaParamRules *out, char err[OSMOS_ERR])
{
  const Json anything = {.type = JSON_TRUE};
  SchemaCtx ctx;
  schema_ctx_init(&ctx, b, root ? root : &anything);
  ParamCtx p = {.s = &ctx, .fmt = fmt, .text = -1, .json = -1};
  add_param(&p, schema ? schema : &anything, 0);
  *out = (SchemaParamRules){.text = p.text, .json = p.json};
  return schema_ctx_end(&ctx, 0, err) == 0;
}

Json *schema_flatten(GrammarBuilder *b, const Json *root, const Json *schema, char err[OSMOS_ERR])
{
  SchemaCtx ctx;
  schema_ctx_init(&ctx, b, root);
  Json *flat = gram_build_ok(b) ? schema_resolve_and_flatten(&ctx, schema, 0) : NULL;
  if (schema_ctx_end(&ctx, 0, err) < 0)
    return json_free(flat), NULL;
  return flat;
}

int32_t schema_compile_key_except_into(GrammarBuilder *b, SchemaKey *keys, size_t n, const GramByteClass *cls,
                                       char err[OSMOS_ERR])
{
  SchemaCtx ctx;
  schema_ctx_init(&ctx, b, NULL);
  return schema_ctx_end(&ctx, schema_key_except(&ctx, keys, n, cls), err);
}
