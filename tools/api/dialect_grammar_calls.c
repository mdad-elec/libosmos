/* Per-family tool-call & XML/JSON parameter grammar builders (dialect_grammar_impl.h) */
#include "dialect_grammar_impl.h"

#include "chat_impl.h"
#include "osmos/text/chat_hy4.h"
#include "osmos/text/chat_ink2.h"
#include "osmos/text/chat_m5.h"
#include "osmos/text/chat_mc5.h"
#include "osmos/text/chat_muse.h"
#include "osmos/text/chat_qwen.h"
#include "osmos/text/schema_grammar.h"

#include <stdlib.h>
#include <string.h>

/* Classify whether a JSON Schema property allows ONLY strings, ONLY non-strings, or BOTH */
typedef enum ParamValKind
{
  PV_STRING_ONLY = 0,
  PV_JSON_ONLY = 1,
  PV_MIXED = 2,
} ParamValKind;

static ParamValKind classify_param_schema(const Json *root, const Json *prop)
{
  if (!prop || prop->type != JSON_OBJECT)
    return PV_MIXED;
  /* Follow simple local $ref once if needed */
  const Json *ref = json_get(prop, "$ref");
  if (ref && ref->type == JSON_STRING && root && root->type == JSON_OBJECT && ref->len > 2 && ref->s[0] == '#' &&
      ref->s[1] == '/')
  {
    const Json *cur = root;
    const char *p = ref->s + 2;
    while (cur && cur->type == JSON_OBJECT)
    {
      const char *sl = strchr(p, '/');
      char seg[128];
      const size_t slen = sl ? (size_t)(sl - p) : strlen(p);
      if (slen >= sizeof seg)
        break;
      memcpy(seg, p, slen), seg[slen] = '\0';
      cur = json_get(cur, seg);
      if (!sl)
        break;
      p = sl + 1;
    }
    if (cur && cur->type == JSON_OBJECT)
      prop = cur;
  }

  const Json *ty = json_get(prop, "type");
  if (ty && ty->type == JSON_STRING)
    return !strcmp(ty->s, "string") ? PV_STRING_ONLY : PV_JSON_ONLY;
  if (ty && ty->type == JSON_ARRAY && ty->n > 0)
  {
    bool has_str = false, has_other = false;
    for (size_t i = 0; i < ty->n; i++)
      if (ty->item[i]->type == JSON_STRING)
      {
        if (!strcmp(ty->item[i]->s, "string"))
          has_str = true;
        else
          has_other = true;
      }
    if (has_str && !has_other)
      return PV_STRING_ONLY;
    if (!has_str && has_other)
      return PV_JSON_ONLY;
    return PV_MIXED;
  }
  const Json *cv = json_get(prop, "const");
  if (cv)
    return cv->type == JSON_STRING ? PV_STRING_ONLY : PV_JSON_ONLY;
  const Json *en = json_get(prop, "enum");
  if (en && en->type == JSON_ARRAY && en->n > 0)
  {
    bool has_str = false, has_other = false;
    for (size_t i = 0; i < en->n; i++)
    {
      if (en->item[i]->type == JSON_STRING)
        has_str = true;
      else
        has_other = true;
    }
    if (has_str && !has_other)
      return PV_STRING_ONLY;
    if (!has_str && has_other)
      return PV_JSON_ONLY;
    return PV_MIXED;
  }
  if (json_get(prop, "properties") || json_get(prop, "items") || json_get(prop, "prefixItems") ||
      json_get(prop, "minimum") || json_get(prop, "maximum") || json_get(prop, "exclusiveMinimum") ||
      json_get(prop, "exclusiveMaximum"))
    return PV_JSON_ONLY;
  if (json_get(prop, "minLength") || json_get(prop, "maxLength") || json_get(prop, "pattern") ||
      json_get(prop, "format"))
    return PV_STRING_ONLY;
  return PV_MIXED;
}

/* ---- XML-Arg Dialect Parameter Compilers ---- */

typedef struct XmlParamFmt
{
  const char *open_prefix; /* e.g. "<parameter=", "<param name=\"", "<atem:parameter name=\"" (NULL for Hy4/DS4) */
  const char *open_suffix; /* e.g. ">\n", "\">", "\">" */
  const char *close_tag;   /* e.g. "\n</parameter>", "</param>", "</atem:parameter>" */
  const char *forbid_str;  /* closing delimiter forbidden in raw string bodies (NULL if special tok) */
  bool is_hy4;
  bool is_ds4;
  bool ws_between; /* allow optional ws between params */
} XmlParamFmt;

static int32_t compile_xml_one_param(BuildCtx *bc, const XmlParamFmt *fmt, const char *key_lit, const Json *root,
                                     const Json *prop_schema, bool strict_val)
{
  const int32_t r = gram_build_rule(bc->b);
  if (r < 0)
    return -1;
  const int32_t ws = dg_ws(bc);
  const int32_t r_pname = key_lit ? -1 : dg_param_name(bc);
  if (ws < 0 || (!key_lit && r_pname < 0))
    return -1;

  if (fmt->is_ds4)
  {
    /* <｜DSML｜ parameter name="KEY" string="true|false">VAL</｜DSML｜ parameter>\n */
    const ParamValKind pvk = strict_val ? classify_param_schema(root, prop_schema) : PV_MIXED;
    /* string="true" branch (raw string) */
    if (pvk == PV_STRING_ONLY || pvk == PV_MIXED)
    {
      int32_t r_val = -1;
      if (strict_val && pvk == PV_STRING_ONLY)
        r_val = schema_compile_raw_string_sub_into(bc->b, root, prop_schema, fmt->forbid_str,
                                                   fmt->forbid_str ? strlen(fmt->forbid_str) : 0, bc->err);
      else
        r_val = dg_free_until_tag(bc, fmt->forbid_str);
      if (r_val < 0)
        return -1;
      GramElem seq[16];
      uint32_t n = 0;
      if (!dg_emit_dsml_tag(bc, seq, &n, "<", " parameter name=\""))
        return -1;
      seq[n++] = key_lit ? gram_build_lit(bc->b, key_lit, strlen(key_lit)) : gram_elem_rule(r_pname);
      seq[n++] = gram_build_lit(bc->b, "\" string=\"true\">", 16);
      seq[n++] = gram_elem_rule(r_val);
      if (!dg_emit_dsml_tag(bc, seq, &n, "</", " parameter>\n"))
        return -1;
      if (!gram_build_add_alt(bc->b, r, seq, n))
        return -1;
    }
    /* string="false" branch (valid JSON) */
    if (pvk == PV_JSON_ONLY || pvk == PV_MIXED)
    {
      const int32_t r_val = strict_val ? schema_compile_sub_into(bc->b, root, prop_schema, bc->err)
                                       : schema_compile_json_value_into(bc->b, bc->err);
      if (r_val < 0)
        return -1;
      GramElem seq[16];
      uint32_t n = 0;
      if (!dg_emit_dsml_tag(bc, seq, &n, "<", " parameter name=\""))
        return -1;
      seq[n++] = key_lit ? gram_build_lit(bc->b, key_lit, strlen(key_lit)) : gram_elem_rule(r_pname);
      seq[n++] = gram_build_lit(bc->b, "\" string=\"false\">", 17);
      seq[n++] = gram_elem_rule(r_val);
      if (!dg_emit_dsml_tag(bc, seq, &n, "</", " parameter>\n"))
        return -1;
      if (!gram_build_add_alt(bc->b, r, seq, n))
        return -1;
    }
    return r;
  }

  /* Hy4, Qwen/LFM3, MiniCPM5, Muse ATEM */
  int32_t r_val = -1;
  if (!strict_val)
    r_val = dg_free_until_tag(bc, fmt->forbid_str);
  else
  {
    const ParamValKind pvk = classify_param_schema(root, prop_schema);
    if (pvk == PV_STRING_ONLY)
      r_val = schema_compile_raw_string_sub_into(bc->b, root, prop_schema, fmt->forbid_str,
                                                 fmt->forbid_str ? strlen(fmt->forbid_str) : 0, bc->err);
    else if (pvk == PV_JSON_ONLY)
      r_val = schema_compile_sub_into(bc->b, root, prop_schema, bc->err);
    else
    {
      /* Mixed union (e.g. ["string", "null"] or untyped): accept valid schema JSON OR raw string */
      const int32_t r_json = schema_compile_sub_into(bc->b, root, prop_schema, bc->err);
      const int32_t r_raw = dg_free_until_tag(bc, fmt->forbid_str);
      if (r_json < 0 || r_raw < 0)
        return -1;
      r_val = gram_build_rule(bc->b);
      if (r_val < 0)
        return -1;
      const GramElem ej = gram_elem_rule(r_json), er = gram_elem_rule(r_raw);
      if (!gram_build_add_alt(bc->b, r_val, &ej, 1) || !gram_build_add_alt(bc->b, r_val, &er, 1))
        return -1;
    }
  }
  if (r_val < 0)
    return -1;

  GramElem seq[12];
  uint32_t n = 0;
  if (fmt->is_hy4)
  {
    const HchatTokens *ht = bc->d->hy4;
    seq[n++] = dg_emit_tag(bc, ht->key);
    seq[n++] = key_lit ? gram_build_lit(bc->b, key_lit, strlen(key_lit)) : gram_elem_rule(r_pname);
    seq[n++] = dg_emit_tag(bc, ht->key_end);
    seq[n++] = gram_elem_rule(ws);
    seq[n++] = dg_emit_tag(bc, ht->value);
    seq[n++] = gram_elem_rule(r_val);
    seq[n++] = dg_emit_tag(bc, ht->value_end);
  }
  else
  {
    seq[n++] = gram_build_lit(bc->b, fmt->open_prefix, strlen(fmt->open_prefix));
    seq[n++] = key_lit ? gram_build_lit(bc->b, key_lit, strlen(key_lit)) : gram_elem_rule(r_pname);
    seq[n++] = gram_build_lit(bc->b, fmt->open_suffix, strlen(fmt->open_suffix));
    seq[n++] = gram_elem_rule(r_val);
    seq[n++] = gram_build_lit(bc->b, fmt->close_tag, strlen(fmt->close_tag));
  }
  return gram_build_add_alt(bc->b, r, seq, n) ? r : -1;
}

/* Compile all parameters of one XML-arg tool call (strict: canonical declared properties; non-strict: 0+ params) */
static int32_t compile_xml_params(BuildCtx *bc, const XmlParamFmt *fmt, const ToolSpec *tool)
{
  const int32_t ws = dg_ws(bc);
  if (ws < 0)
    return -1;

  if (!tool->strict || !tool->params || tool->params->type != JSON_OBJECT)
  {
    const int32_t one = compile_xml_one_param(bc, fmt, NULL, NULL, NULL, false);
    const int32_t r = gram_build_rule(bc->b);
    if (one < 0 || r < 0)
      return -1;
    if (!gram_build_add_alt(bc->b, r, NULL, 0))
      return -1;
    if (fmt->ws_between)
    {
      const GramElem loop[3] = {gram_elem_rule(ws), gram_elem_rule(one), gram_elem_rule(r)};
      return gram_build_add_alt(bc->b, r, loop, 3) ? r : -1;
    }
    const GramElem loop[2] = {gram_elem_rule(one), gram_elem_rule(r)};
    return gram_build_add_alt(bc->b, r, loop, 2) ? r : -1;
  }

  /* Strict mode: validate & compile declared properties in canonical order */
  const Json *params = tool->params;
  const Json *props = json_get(params, "properties");
  const Json *req = json_get(params, "required");
  const Json *add = json_get(params, "additionalProperties");
  if (props && props->type != JSON_OBJECT)
    return osmos_fail(bc->err, "schema: tool '%s' parameters.properties must be an object", tool->name), -1;
  if (req && req->type != JSON_ARRAY)
    return osmos_fail(bc->err, "schema: tool '%s' parameters.required must be an array", tool->name), -1;
  bool allow_add = true;
  const Json *add_schema = NULL;
  if (add)
  {
    if (add->type == JSON_FALSE)
      allow_add = false;
    else if (add->type == JSON_OBJECT)
      add_schema = add;
    else if (add->type != JSON_TRUE)
      return osmos_fail(bc->err, "schema: tool '%s' additionalProperties must be boolean or schema", tool->name), -1;
  }

  typedef struct PItem
  {
    const char *key;
    const Json *sc;
    bool req;
  } PItem;
  const size_t max_p = (props ? props->n : 0) + (req ? req->n : 0);
  PItem *items = max_p ? calloc(max_p, sizeof *items) : NULL;
  if (max_p && !items)
    return osmos_fail(bc->err, "grammar: out of memory"), -1;
  size_t np = 0;
  if (props)
    for (size_t i = 0; i < props->n; i++)
      items[np++] = (PItem){props->key[i], props->item[i], false};
  if (req)
  {
    for (size_t i = 0; i < req->n; i++)
    {
      if (req->item[i]->type != JSON_STRING)
        return free(items), osmos_fail(bc->err, "schema: tool '%s' required must contain strings", tool->name), -1;
      bool found = false;
      for (size_t k = 0; k < np; k++)
        if (!strcmp(items[k].key, req->item[i]->s))
          items[k].req = true, found = true;
      if (!found)
      {
        if (!allow_add)
          return free(items),
                 osmos_fail(bc->err, "schema: tool '%s' required param '%s' forbidden by additionalProperties: false",
                            tool->name, req->item[i]->s),
                 -1;
        items[np++] = (PItem){req->item[i]->s, add_schema, true};
      }
    }
  }

  int32_t *p_rules = np ? calloc(np, sizeof *p_rules) : NULL;
  int32_t *chain = calloc(np + 1u, sizeof *chain);
  if ((np && !p_rules) || !chain)
    return free(p_rules), free(chain), free(items), osmos_fail(bc->err, "grammar: out of memory"), -1;

  for (size_t i = 0; i < np; i++)
  {
    p_rules[i] = compile_xml_one_param(bc, fmt, items[i].key, params, items[i].sc, items[i].sc != NULL);
    if (p_rules[i] < 0)
      return free(p_rules), free(chain), free(items), -1;
  }
  for (size_t i = 0; i <= np; i++)
  {
    chain[i] = gram_build_rule(bc->b);
    if (chain[i] < 0)
      return free(p_rules), free(chain), free(items), -1;
  }

  /* Tail chain[np]: additionalProperties */
  if (!gram_build_add_alt(bc->b, chain[np], NULL, 0))
    return free(p_rules), free(chain), free(items), -1;
  if (allow_add)
  {
    const int32_t extra = compile_xml_one_param(bc, fmt, NULL, params, add_schema, add_schema != NULL);
    if (extra < 0)
      return free(p_rules), free(chain), free(items), -1;
    if (fmt->ws_between)
    {
      const GramElem e[3] = {gram_elem_rule(ws), gram_elem_rule(extra), gram_elem_rule(chain[np])};
      if (!gram_build_add_alt(bc->b, chain[np], e, 3))
        return free(p_rules), free(chain), free(items), -1;
    }
    else
    {
      const GramElem e[2] = {gram_elem_rule(extra), gram_elem_rule(chain[np])};
      if (!gram_build_add_alt(bc->b, chain[np], e, 2))
        return free(p_rules), free(chain), free(items), -1;
    }
  }

  for (size_t i = 0; i < np; i++)
  {
    if (fmt->ws_between)
    {
      const GramElem take[3] = {gram_elem_rule(ws), gram_elem_rule(p_rules[i]), gram_elem_rule(chain[i + 1u])};
      if (!gram_build_add_alt(bc->b, chain[i], take, 3))
        return free(p_rules), free(chain), free(items), -1;
    }
    else
    {
      const GramElem take[2] = {gram_elem_rule(p_rules[i]), gram_elem_rule(chain[i + 1u])};
      if (!gram_build_add_alt(bc->b, chain[i], take, 2))
        return free(p_rules), free(chain), free(items), -1;
    }
    if (!items[i].req)
    {
      const GramElem skip = gram_elem_rule(chain[i + 1u]);
      if (!gram_build_add_alt(bc->b, chain[i], &skip, 1))
        return free(p_rules), free(chain), free(items), -1;
    }
  }

  const int32_t r0 = chain[0];
  free(p_rules), free(chain), free(items);
  return r0;
}

/* ---- Per-Family Tool Calls Grammar Builders ---- */

static int32_t compile_json_args_obj(BuildCtx *bc, const ToolSpec *tool)
{
  if (tool->strict && tool->params)
    return schema_compile_into(bc->b, tool->params, bc->err);
  return schema_compile_json_object_into(bc->b, bc->err);
}

/* Build rule matching 1+ (or exact 1 if !parallel) tool calls for the selected tools */
int32_t dg_compile_calls_block(BuildCtx *bc, const ToolList *tl, const int32_t *sel, size_t n_sel, bool parallel)
{
  const int32_t ws = dg_ws(bc);
  if (ws < 0)
    return -1;

  switch (bc->fam)
  {
  case FAM_HY4:
  {
    const HchatTokens *ht = bc->d->hy4;
    if (!ht)
      return osmos_fail(bc->err, "grammar: hy4 dialect missing template tokens"), -1;
    const XmlParamFmt fmt = {
        .forbid_str = dg_tag_is_special_tok(bc->tok, ht->value_end, NULL) ? NULL : ht->value_end,
        .is_hy4 = true,
        .ws_between = true,
    };
    const int32_t r_one = gram_build_rule(bc->b);
    if (r_one < 0)
      return -1;
    for (size_t i = 0; i < n_sel; i++)
    {
      const ToolSpec *t = &tl->items[sel[i]];
      const int32_t rp = compile_xml_params(bc, &fmt, t);
      if (rp < 0)
        return -1;
      const GramElem seq[5] = {dg_emit_tag(bc, ht->call), gram_build_lit(bc->b, t->name, strlen(t->name)),
                               gram_elem_rule(rp), gram_elem_rule(ws), dg_emit_tag(bc, ht->call_end)};
      if (!gram_build_add_alt(bc->b, r_one, seq, 5))
        return -1;
    }
    const int32_t r_list = gram_build_rule(bc->b);
    if (r_list < 0)
      return -1;
    if (!parallel)
    {
      const GramElem e = gram_elem_rule(r_one);
      if (!gram_build_add_alt(bc->b, r_list, &e, 1))
        return -1;
    }
    else
    {
      const int32_t r_more = gram_build_rule(bc->b);
      if (r_more < 0)
        return -1;
      const GramElem m[3] = {gram_elem_rule(ws), gram_elem_rule(r_one), gram_elem_rule(r_more)};
      const GramElem l[2] = {gram_elem_rule(r_one), gram_elem_rule(r_more)};
      if (!gram_build_add_alt(bc->b, r_more, NULL, 0) || !gram_build_add_alt(bc->b, r_more, m, 3) ||
          !gram_build_add_alt(bc->b, r_list, l, 2))
        return -1;
    }
    const int32_t r_blk = gram_build_rule(bc->b);
    if (r_blk < 0)
      return -1;
    const GramElem blk[6] = {dg_emit_tag(bc, ht->calls), gram_elem_rule(ws), gram_elem_rule(r_list), gram_elem_rule(ws),
                             dg_emit_tag(bc, ht->calls_end), gram_elem_rule(ws)};
    return gram_build_add_alt(bc->b, r_blk, blk, 6) ? r_blk : -1;
  }

  case FAM_QWEN:
  {
    const XmlParamFmt fmt = {
        .open_prefix = "<parameter=",
        .open_suffix = ">\n",
        .close_tag = "\n</parameter>",
        .forbid_str = "</parameter>",
        .ws_between = true,
    };
    const int32_t r_fn = gram_build_rule(bc->b);
    if (r_fn < 0)
      return -1;
    for (size_t i = 0; i < n_sel; i++)
    {
      const ToolSpec *t = &tl->items[sel[i]];
      const int32_t rp = compile_xml_params(bc, &fmt, t);
      if (rp < 0)
        return -1;
      const GramElem seq[6] = {gram_build_lit(bc->b, "<function=", 10), gram_build_lit(bc->b, t->name, strlen(t->name)),
                               gram_build_lit(bc->b, ">", 1), gram_elem_rule(rp), gram_elem_rule(ws),
                               gram_build_lit(bc->b, "</function>", 11)};
      if (!gram_build_add_alt(bc->b, r_fn, seq, 6))
        return -1;
    }
    const int32_t r_tc = gram_build_rule(bc->b);
    if (r_tc < 0)
      return -1;
    if (!parallel)
    {
      const GramElem seq[6] = {dg_emit_tag(bc, QCHAT_CALL_OPEN), gram_elem_rule(ws), gram_elem_rule(r_fn),
                               gram_elem_rule(ws), dg_emit_tag(bc, "</tool_call>"), gram_elem_rule(ws)};
      return gram_build_add_alt(bc->b, r_tc, seq, 6) ? r_tc : -1;
    }
    const int32_t r_fn_more = gram_build_rule(bc->b);
    const int32_t r_one_tc = gram_build_rule(bc->b);
    const int32_t r_tc_more = gram_build_rule(bc->b);
    if (r_fn_more < 0 || r_one_tc < 0 || r_tc_more < 0)
      return -1;
    const GramElem fm[3] = {gram_elem_rule(ws), gram_elem_rule(r_fn), gram_elem_rule(r_fn_more)};
    const GramElem otc[6] = {dg_emit_tag(bc, QCHAT_CALL_OPEN), gram_elem_rule(ws), gram_elem_rule(r_fn),
                             gram_elem_rule(r_fn_more), gram_elem_rule(ws), dg_emit_tag(bc, "</tool_call>")};
    const GramElem tm[3] = {gram_elem_rule(ws), gram_elem_rule(r_one_tc), gram_elem_rule(r_tc_more)};
    const GramElem top[3] = {gram_elem_rule(r_one_tc), gram_elem_rule(r_tc_more), gram_elem_rule(ws)};
    if (!gram_build_add_alt(bc->b, r_fn_more, NULL, 0) || !gram_build_add_alt(bc->b, r_fn_more, fm, 3) ||
        !gram_build_add_alt(bc->b, r_one_tc, otc, 6) || !gram_build_add_alt(bc->b, r_tc_more, NULL, 0) ||
        !gram_build_add_alt(bc->b, r_tc_more, tm, 3) || !gram_build_add_alt(bc->b, r_tc, top, 3))
      return -1;
    return r_tc;
  }

  case FAM_DS4:
  {
    const XmlParamFmt fmt = {
        .forbid_str = "</" CHAT_DSML " parameter>",
        .is_ds4 = true,
        .ws_between = false,
    };
    const int32_t r_inv = gram_build_rule(bc->b);
    if (r_inv < 0)
      return -1;
    for (size_t i = 0; i < n_sel; i++)
    {
      const ToolSpec *t = &tl->items[sel[i]];
      const int32_t rp = compile_xml_params(bc, &fmt, t);
      if (rp < 0)
        return -1;
      GramElem seq[12];
      uint32_t n = 0;
      if (!dg_emit_dsml_tag(bc, seq, &n, "<", " invoke name=\""))
        return -1;
      seq[n++] = gram_build_lit(bc->b, t->name, strlen(t->name));
      seq[n++] = gram_build_lit(bc->b, "\">\n", 3);
      seq[n++] = gram_elem_rule(rp);
      if (!dg_emit_dsml_tag(bc, seq, &n, "</", " invoke>\n"))
        return -1;
      if (!gram_build_add_alt(bc->b, r_inv, seq, n))
        return -1;
    }
    const int32_t r_list = gram_build_rule(bc->b);
    if (r_list < 0)
      return -1;
    if (!parallel)
    {
      const GramElem e = gram_elem_rule(r_inv);
      if (!gram_build_add_alt(bc->b, r_list, &e, 1))
        return -1;
    }
    else
    {
      const int32_t r_more = gram_build_rule(bc->b);
      if (r_more < 0)
        return -1;
      const GramElem m[2] = {gram_elem_rule(r_inv), gram_elem_rule(r_more)};
      if (!gram_build_add_alt(bc->b, r_more, NULL, 0) || !gram_build_add_alt(bc->b, r_more, m, 2) ||
          !gram_build_add_alt(bc->b, r_list, m, 2))
        return -1;
    }
    const int32_t r_blk = gram_build_rule(bc->b);
    if (r_blk < 0)
      return -1;
    GramElem blk[12];
    uint32_t n = 0;
    if (!dg_emit_dsml_tag(bc, blk, &n, "\n\n<", " calls>\n"))
      return -1;
    blk[n++] = gram_elem_rule(r_list);
    if (!dg_emit_dsml_tag(bc, blk, &n, "</", " calls>"))
      return -1;
    blk[n++] = gram_elem_rule(ws);
    return gram_build_add_alt(bc->b, r_blk, blk, n) ? r_blk : -1;
  }

  case FAM_MC5:
  {
    const XmlParamFmt fmt = {
        .open_prefix = "<param name=\"",
        .open_suffix = "\">",
        .close_tag = "</param>",
        .forbid_str = "</param>",
        .ws_between = true,
    };
    const int32_t r_one = gram_build_rule(bc->b);
    if (r_one < 0)
      return -1;
    for (size_t i = 0; i < n_sel; i++)
    {
      const ToolSpec *t = &tl->items[sel[i]];
      const int32_t rp = compile_xml_params(bc, &fmt, t);
      if (rp < 0)
        return -1;
      const GramElem seq[6] = {gram_build_lit(bc->b, MCHAT_CALL_OPEN, strlen(MCHAT_CALL_OPEN)),
                               gram_build_lit(bc->b, t->name, strlen(t->name)), gram_build_lit(bc->b, "\">", 2),
                               gram_elem_rule(rp), gram_elem_rule(ws), gram_build_lit(bc->b, "</function>", 11)};
      if (!gram_build_add_alt(bc->b, r_one, seq, 6))
        return -1;
    }
    const int32_t r_blk = gram_build_rule(bc->b);
    if (r_blk < 0)
      return -1;
    if (!parallel)
    {
      const GramElem e[2] = {gram_elem_rule(r_one), gram_elem_rule(ws)};
      return gram_build_add_alt(bc->b, r_blk, e, 2) ? r_blk : -1;
    }
    const int32_t r_more = gram_build_rule(bc->b);
    if (r_more < 0)
      return -1;
    const GramElem m[3] = {gram_elem_rule(ws), gram_elem_rule(r_one), gram_elem_rule(r_more)};
    const GramElem top[3] = {gram_elem_rule(r_one), gram_elem_rule(r_more), gram_elem_rule(ws)};
    if (!gram_build_add_alt(bc->b, r_more, NULL, 0) || !gram_build_add_alt(bc->b, r_more, m, 3) ||
        !gram_build_add_alt(bc->b, r_blk, top, 3))
      return -1;
    return r_blk;
  }

  case FAM_M5:
  {
    const int32_t r_one = gram_build_rule(bc->b);
    if (r_one < 0)
      return -1;
    for (size_t i = 0; i < n_sel; i++)
    {
      const ToolSpec *t = &tl->items[sel[i]];
      const int32_t ra = compile_json_args_obj(bc, t);
      if (ra < 0)
        return -1;
      const GramElem seq[5] = {dg_emit_tag(bc, M5CHAT_CALLS), gram_build_lit(bc->b, t->name, strlen(t->name)),
                               dg_emit_tag(bc, M5CHAT_ARGS), gram_elem_rule(ws), gram_elem_rule(ra)};
      if (!gram_build_add_alt(bc->b, r_one, seq, 5))
        return -1;
    }
    const int32_t r_blk = gram_build_rule(bc->b);
    if (r_blk < 0)
      return -1;
    if (!parallel)
    {
      const GramElem e[2] = {gram_elem_rule(r_one), gram_elem_rule(ws)};
      return gram_build_add_alt(bc->b, r_blk, e, 2) ? r_blk : -1;
    }
    const int32_t r_more = gram_build_rule(bc->b);
    if (r_more < 0)
      return -1;
    const GramElem m[3] = {gram_elem_rule(ws), gram_elem_rule(r_one), gram_elem_rule(r_more)};
    const GramElem top[3] = {gram_elem_rule(r_one), gram_elem_rule(r_more), gram_elem_rule(ws)};
    if (!gram_build_add_alt(bc->b, r_more, NULL, 0) || !gram_build_add_alt(bc->b, r_more, m, 3) ||
        !gram_build_add_alt(bc->b, r_blk, top, 3))
      return -1;
    return r_blk;
  }

  case FAM_INK2:
  {
    const int32_t r_one = gram_build_rule(bc->b);
    if (r_one < 0)
      return -1;
    for (size_t i = 0; i < n_sel; i++)
    {
      const ToolSpec *t = &tl->items[sel[i]];
      const int32_t ra = compile_json_args_obj(bc, t);
      if (ra < 0)
        return -1;
      JsonBuf jname = {0};
      json_dump_string(&jname, t->name, strlen(t->name));
      if (jname.oom || !jname.p)
        return free(jname.p), osmos_fail(bc->err, "grammar: out of memory"), -1;
      const GramElem seq[18] = {
          dg_emit_tag(bc, ICHAT_MODEL),
          gram_build_lit(bc->b, t->name, strlen(t->name)),
          dg_emit_tag(bc, ICHAT_CALL),
          gram_build_lit(bc->b, "{", 1),
          gram_elem_rule(ws),
          gram_build_lit(bc->b, "\"name\"", 6),
          gram_elem_rule(ws),
          gram_build_lit(bc->b, ":", 1),
          gram_elem_rule(ws),
          gram_build_lit(bc->b, jname.p, jname.n),
          gram_elem_rule(ws),
          gram_build_lit(bc->b, ",", 1),
          gram_elem_rule(ws),
          gram_build_lit(bc->b, "\"args\"", 6),
          gram_elem_rule(ws),
          gram_build_lit(bc->b, ":", 1),
          gram_elem_rule(ws),
          gram_elem_rule(ra),
      };
      free(jname.p);
      /* Wrap closing } and <|end_message|> in a tiny helper rule */
      const int32_t r_body = gram_build_rule(bc->b);
      if (r_body < 0 || !gram_build_add_alt(bc->b, r_body, seq, 18))
        return -1;
      const GramElem whole[4] = {gram_elem_rule(r_body), gram_elem_rule(ws), gram_build_lit(bc->b, "}", 1),
                                 dg_emit_tag(bc, ICHAT_END)};
      if (!gram_build_add_alt(bc->b, r_one, whole, 4))
        return -1;
    }
    const int32_t r_blk = gram_build_rule(bc->b);
    if (r_blk < 0)
      return -1;
    if (!parallel)
    {
      const GramElem e[2] = {gram_elem_rule(r_one), gram_elem_rule(ws)};
      return gram_build_add_alt(bc->b, r_blk, e, 2) ? r_blk : -1;
    }
    const int32_t r_more = gram_build_rule(bc->b);
    if (r_more < 0)
      return -1;
    const GramElem m[3] = {gram_elem_rule(ws), gram_elem_rule(r_one), gram_elem_rule(r_more)};
    const GramElem top[3] = {gram_elem_rule(r_one), gram_elem_rule(r_more), gram_elem_rule(ws)};
    if (!gram_build_add_alt(bc->b, r_more, NULL, 0) || !gram_build_add_alt(bc->b, r_more, m, 3) ||
        !gram_build_add_alt(bc->b, r_blk, top, 3))
      return -1;
    return r_blk;
  }

  case FAM_MUSE:
  {
    /* Returns rule matching AFTER " to=" (recipient + <|message|> + ATEM calls [+ additional <|eom|><|start|>assistant
     * to=... blocks if parallel]) */
    const XmlParamFmt fmt = {
        .open_prefix = MUSECHAT_PARAM_OPEN,
        .open_suffix = "\">",
        .close_tag = MUSECHAT_PARAM_CLOSE,
        .forbid_str = MUSECHAT_PARAM_CLOSE,
        .ws_between = true,
    };
    const int32_t r_any_inv = gram_build_rule(bc->b);
    const int32_t r_one_blk = gram_build_rule(bc->b);
    if (r_any_inv < 0 || r_one_blk < 0)
      return -1;

    for (size_t i = 0; i < n_sel; i++)
    {
      const ToolSpec *t = &tl->items[sel[i]];
      const int32_t rp = compile_xml_params(bc, &fmt, t);
      const int32_t r_inv_i = gram_build_rule(bc->b);
      if (rp < 0 || r_inv_i < 0)
        return -1;
      const GramElem inv_seq[6] = {
          gram_build_lit(bc->b, MUSECHAT_INVOKE_OPEN, strlen(MUSECHAT_INVOKE_OPEN)),
          gram_build_lit(bc->b, t->name, strlen(t->name)),
          gram_build_lit(bc->b, "\">", 2),
          gram_elem_rule(rp),
          gram_elem_rule(ws),
          gram_build_lit(bc->b, MUSECHAT_INVOKE_CLOSE, strlen(MUSECHAT_INVOKE_CLOSE)),
      };
      if (!gram_build_add_alt(bc->b, r_inv_i, inv_seq, 6))
        return -1;
      const GramElem e_any = gram_elem_rule(r_inv_i);
      if (!gram_build_add_alt(bc->b, r_any_inv, &e_any, 1))
        return -1;

      /* Specific recipient block: NAME <|message|> <atem:function_calls> inv_i (+ more inv_i if parallel)
       * </atem:function_calls> */
      const int32_t r_inv_list = gram_build_rule(bc->b);
      if (r_inv_list < 0)
        return -1;
      if (!parallel)
      {
        const GramElem e1 = gram_elem_rule(r_inv_i);
        if (!gram_build_add_alt(bc->b, r_inv_list, &e1, 1))
          return -1;
      }
      else
      {
        const int32_t r_im = gram_build_rule(bc->b);
        if (r_im < 0)
          return -1;
        const GramElem m[3] = {gram_elem_rule(ws), gram_elem_rule(r_inv_i), gram_elem_rule(r_im)};
        const GramElem l[2] = {gram_elem_rule(r_inv_i), gram_elem_rule(r_im)};
        if (!gram_build_add_alt(bc->b, r_im, NULL, 0) || !gram_build_add_alt(bc->b, r_im, m, 3) ||
            !gram_build_add_alt(bc->b, r_inv_list, l, 2))
          return -1;
      }
      const GramElem blk[8] = {
          gram_build_lit(bc->b, t->name, strlen(t->name)),
          dg_emit_tag(bc, MUSECHAT_MSG),
          gram_elem_rule(ws),
          gram_build_lit(bc->b, MUSECHAT_CALLS_OPEN, strlen(MUSECHAT_CALLS_OPEN)),
          gram_elem_rule(ws),
          gram_elem_rule(r_inv_list),
          gram_elem_rule(ws),
          gram_build_lit(bc->b, MUSECHAT_CALLS_CLOSE, strlen(MUSECHAT_CALLS_CLOSE)),
      };
      if (!gram_build_add_alt(bc->b, r_one_blk, blk, 8))
        return -1;
    }

    /* Also allow generic "tool" recipient (ATEM spec) */
    {
      const int32_t r_gen_list = gram_build_rule(bc->b);
      if (r_gen_list < 0)
        return -1;
      if (!parallel)
      {
        const GramElem e1 = gram_elem_rule(r_any_inv);
        if (!gram_build_add_alt(bc->b, r_gen_list, &e1, 1))
          return -1;
      }
      else
      {
        const int32_t r_gm = gram_build_rule(bc->b);
        if (r_gm < 0)
          return -1;
        const GramElem m[3] = {gram_elem_rule(ws), gram_elem_rule(r_any_inv), gram_elem_rule(r_gm)};
        const GramElem l[2] = {gram_elem_rule(r_any_inv), gram_elem_rule(r_gm)};
        if (!gram_build_add_alt(bc->b, r_gm, NULL, 0) || !gram_build_add_alt(bc->b, r_gm, m, 3) ||
            !gram_build_add_alt(bc->b, r_gen_list, l, 2))
          return -1;
      }
      const GramElem gblk[8] = {
          gram_build_lit(bc->b, "tool", 4),
          dg_emit_tag(bc, MUSECHAT_MSG),
          gram_elem_rule(ws),
          gram_build_lit(bc->b, MUSECHAT_CALLS_OPEN, strlen(MUSECHAT_CALLS_OPEN)),
          gram_elem_rule(ws),
          gram_elem_rule(r_gen_list),
          gram_elem_rule(ws),
          gram_build_lit(bc->b, MUSECHAT_CALLS_CLOSE, strlen(MUSECHAT_CALLS_CLOSE)),
      };
      if (!gram_build_add_alt(bc->b, r_one_blk, gblk, 8))
        return -1;
    }

    if (!parallel)
      return r_one_blk;

    /* Parallel Muse calls may span multiple <|eom|><|start|>assistant to=... blocks */
    const int32_t r_multi = gram_build_rule(bc->b);
    const int32_t r_more = gram_build_rule(bc->b);
    if (r_multi < 0 || r_more < 0)
      return -1;
    const GramElem next_blk[5] = {dg_emit_tag(bc, MUSECHAT_EOM), dg_emit_tag(bc, MUSECHAT_START),
                                  gram_build_lit(bc->b, "assistant to=", 13), gram_elem_rule(r_one_blk),
                                  gram_elem_rule(r_more)};
    const GramElem top[2] = {gram_elem_rule(r_one_blk), gram_elem_rule(r_more)};
    if (!gram_build_add_alt(bc->b, r_more, NULL, 0) || !gram_build_add_alt(bc->b, r_more, next_blk, 5) ||
        !gram_build_add_alt(bc->b, r_multi, top, 2))
      return -1;
    return r_multi;
  }
  }
  return -1;
}
