/* each family's tool calls, as its template writes them (dialect_grammar_impl.h) */
#include "dialect_grammar_impl.h"

#include "chat_impl.h"
#include "osmos/text/chat_hy4.h"
#include "osmos/text/chat_ink2.h"
#include "osmos/text/chat_m5.h"
#include "osmos/text/chat_mc5.h"
#include "osmos/text/chat_muse.h"
#include "osmos/text/chat_qwen.h"
#include "osmos/text/schema_grammar.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct Calls
{
  BuildCtx *bc;
  const ToolList *tl;
  const int32_t *sel;
  size_t n_sel;
  bool parallel;
} Calls;

/* what follows a tool's name in a call */
typedef int32_t (*AfterName)(BuildCtx *bc, const ToolSpec *t, const void *arg);

/* a selected tool's name, then what follows it; also, when not NULL, another name with a rule after it. the names share
   their prefixes: one stack a distinct next byte, not one a tool */
static int32_t names(const Calls *c, AfterName after, const void *arg, const char *also, int32_t after_also)
{
  BuildCtx *bc = c->bc;
  const size_t n = c->n_sel + (also ? 1u : 0u);
  GramLitAlt *alts = calloc(n, sizeof *alts);
  GramElem *tail = calloc(n, sizeof *tail);
  const int32_t r = gram_build_rule(bc->b);
  if (!alts || !tail)
    gram_build_fail(bc->b, "grammar: out of memory");
  for (size_t i = 0; gram_build_ok(bc->b) && i < n; i++)
  {
    const ToolSpec *t = i < c->n_sel ? &c->tl->items[c->sel[i]] : NULL;
    const char *name = t ? t->name : also;
    tail[i] = gram_elem_rule(t ? after(bc, t, arg) : after_also);
    alts[i] = (GramLitAlt){.s = name, .len = strlen(name), .tail = &tail[i], .n_tail = 1};
  }
  if (gram_build_ok(bc->b))
    gram_build_add_lit_alts(bc->b, r, alts, n);
  free(alts), free(tail);
  return r;
}

/* one, or where calls may be parallel one or more of it, sep (a rule, or -1) between them */
static int32_t list(const Calls *c, int32_t one, int32_t sep)
{
  if (!c->parallel)
    return one;
  BuildCtx *bc = c->bc;
  const int32_t more = dg_open(bc), r = dg_open(bc);
  gram_build_alt(bc->b, more);
  if (sep >= 0)
    dg_rule(bc, more, sep);
  dg_rule(bc, more, one), dg_rule(bc, more, more);
  dg_rule(bc, r, one), dg_rule(bc, r, more);
  return r;
}

/* open mid close, a rule */
static int32_t wrap(BuildCtx *bc, const char *open, int32_t mid, const char *close)
{
  const int32_t r = dg_open(bc);
  dg_tag(bc, r, open), dg_rule(bc, r, mid), dg_tag(bc, r, close);
  return r;
}

/* a family that writes its arguments as tags: what stands between the name, the parameters and the call's end */
typedef struct TagCall
{
  const char *named, *close;
  DgParamFmt param;
} TagCall;

static int32_t tag_call(BuildCtx *bc, const ToolSpec *t, const void *arg)
{
  const TagCall *c = arg;
  return wrap(bc, c->named, dg_params(bc, &c->param, t), c->close);
}

/* a tool's arguments as one JSON object */
static int32_t json_args(BuildCtx *bc, const ToolSpec *t)
{
  if (!t->strict || !t->params || t->params->type == JSON_NULL)
    return schema_compile_json_object_into(bc->b, bc->err);
  /* arguments are an object, whether or not the schema says so */
  char object[] = "object", k_type[] = "type", k_all[] = "allOf";
  size_t n_type = 4, n_all = 5;
  char *type_key = k_type, *all_key = k_all;
  Json name = {.type = JSON_STRING, .s = object, .len = 6}, *type_val = &name;
  Json is_object = {.type = JSON_OBJECT, .key = &type_key, .klen = &n_type, .item = &type_val, .n = 1};
  Json *both[2] = {(Json *)t->params, &is_object};
  Json all = {.type = JSON_ARRAY, .item = both, .n = 2}, *all_val = &all;
  const Json schema = {.type = JSON_OBJECT, .key = &all_key, .klen = &n_all, .item = &all_val, .n = 1};
  const Json *type = t->params->type == JSON_OBJECT ? json_get(t->params, "type") : NULL;
  const bool says = type && type->type == JSON_STRING && !strcmp(type->s, object);
  return schema_compile_sub_into(bc->b, t->params, says ? t->params : &schema, bc->err);
}

/* <tool_calls><tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>..</tool_call>..</tool_calls> */
static int32_t hy4_calls(const Calls *c)
{
  BuildCtx *bc = c->bc;
  const HchatTokens *ht = bc->d->hy4;
  if (!ht)
    return gram_build_fail(bc->b, "grammar: hy4 dialect missing template tokens"), -1;
  char named[256];
  if ((size_t)snprintf(named, sizeof named, "%s%s", ht->key_end, ht->value) >= sizeof named)
    return gram_build_fail(bc->b, "grammar: hy4 template tokens too long"), -1;
  const TagCall call = {
      "", ht->call_end, {.open = ht->key, .named = named, .no_name = "<", .close = ht->value_end, .ws_between = true}};
  const int32_t ws = bc->r_ws, one = wrap(bc, ht->call, names(c, tag_call, &call, NULL, -1), "");
  const int32_t s = dg_open(bc);
  dg_tag(bc, s, ht->calls), dg_rule(bc, s, ws), dg_rule(bc, s, list(c, one, ws)), dg_rule(bc, s, ws);
  dg_tag(bc, s, ht->calls_end), dg_rule(bc, s, ws);
  return s;
}

/* <tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n..</function>\n</tool_call>.. */
static int32_t qwen_calls(const Calls *c)
{
  static const TagCall call = {
      ">", "</function>", {.open = "<parameter=", .named = ">\n", .no_name = "<>", .close = "\n</parameter>", .ws_between = true}};
  BuildCtx *bc = c->bc;
  const int32_t ws = bc->r_ws, fn = wrap(bc, "<function=", names(c, tag_call, &call, NULL, -1), "");
  const int32_t tc = dg_open(bc), s = dg_open(bc);
  dg_tag(bc, tc, QCHAT_CALL_OPEN), dg_rule(bc, tc, ws), dg_rule(bc, tc, list(c, fn, ws)), dg_rule(bc, tc, ws);
  dg_tag(bc, tc, "</tool_call>");
  dg_rule(bc, s, list(c, tc, ws)), dg_rule(bc, s, ws);
  return s;
}

/* \n\n<|DSML| calls>\n<|DSML| invoke name="NAME">\n<|DSML| parameter name="K" string="true">V</|DSML| parameter>\n..
   </|DSML| invoke>\n..</|DSML| calls> */
static int32_t ds4_calls(const Calls *c)
{
  static const TagCall call = {"\">\n",
                               "</" CHAT_DSML " invoke>\n",
                               {.open = "<" CHAT_DSML " parameter name=\"",
                                .named = "\" string=\"",
                                .no_name = "\"<>",
                                .close = "</" CHAT_DSML " parameter>\n",
                                .typed = true}};
  BuildCtx *bc = c->bc;
  const int32_t one = wrap(bc, "<" CHAT_DSML " invoke name=\"", names(c, tag_call, &call, NULL, -1), "");
  const int32_t s = dg_open(bc);
  dg_tag(bc, s, "\n\n<" CHAT_DSML " calls>\n"), dg_rule(bc, s, list(c, one, -1));
  dg_tag(bc, s, "</" CHAT_DSML " calls>"), dg_rule(bc, s, bc->r_ws);
  return s;
}

/* <function name="NAME"><param name="K">V</param>..</function>.. */
static int32_t mc5_calls(const Calls *c)
{
  static const TagCall call = {
      "\">",
      "</function>",
      {.open = "<param name=\"", .named = "\">", .no_name = "\"<>", .close = "</param>", .ws_between = true, .cdata = true}};
  BuildCtx *bc = c->bc;
  const int32_t ws = bc->r_ws, one = wrap(bc, MCHAT_CALL_OPEN, names(c, tag_call, &call, NULL, -1), "");
  const int32_t s = dg_open(bc);
  dg_rule(bc, s, list(c, one, ws)), dg_rule(bc, s, ws);
  return s;
}

/* [TOOL_CALLS]NAME[ARGS]{..}.. */
static int32_t m5_args(BuildCtx *bc, const ToolSpec *t, const void *arg)
{
  (void)arg;
  const int32_t s = dg_open(bc);
  dg_tag(bc, s, M5CHAT_ARGS), dg_rule(bc, s, bc->r_ws), dg_rule(bc, s, json_args(bc, t));
  return s;
}

static int32_t m5_calls(const Calls *c)
{
  BuildCtx *bc = c->bc;
  const int32_t ws = bc->r_ws, one = wrap(bc, M5CHAT_CALLS, names(c, m5_args, NULL, NULL, -1), "");
  const int32_t s = dg_open(bc);
  dg_rule(bc, s, list(c, one, ws)), dg_rule(bc, s, ws);
  return s;
}

/* <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{..}}<|end_message|>.. */
static int32_t ink2_args(BuildCtx *bc, const ToolSpec *t, const void *arg)
{
  (void)arg;
  JsonBuf name = {0};
  json_dump_string(&name, t->name, strlen(t->name)), json_put(&name, "", 1);
  if (name.oom)
    return free(name.p), gram_build_fail(bc->b, "grammar: out of memory"), -1;
  const int32_t ws = bc->r_ws;
  const int32_t s = dg_open(bc);
  dg_tag(bc, s, ICHAT_CALL);
  const char *const parts[] = {"{", "\"name\"", ":", name.p, ",", "\"args\"", ":"};
  for (size_t i = 0; i < sizeof parts / sizeof parts[0]; i++)
    dg_text(bc, s, parts[i]), dg_rule(bc, s, ws);
  dg_rule(bc, s, json_args(bc, t)), dg_rule(bc, s, ws), dg_text(bc, s, "}"), dg_tag(bc, s, ICHAT_END);
  free(name.p);
  return s;
}

static int32_t ink2_calls(const Calls *c)
{
  BuildCtx *bc = c->bc;
  const int32_t ws = bc->r_ws, one = wrap(bc, ICHAT_MODEL, names(c, ink2_args, NULL, NULL, -1), "");
  const int32_t s = dg_open(bc);
  dg_rule(bc, s, list(c, one, ws)), dg_rule(bc, s, ws);
  return s;
}

static const TagCall MUSE_CALL = {
    "\">",
    MUSECHAT_INVOKE_CLOSE,
    {.open = MUSECHAT_PARAM_OPEN, .named = "\">", .no_name = "\"<>&", .close = MUSECHAT_PARAM_CLOSE, .ws_between = true}};

/* <|message|><atem:function_calls>\nINVOKE\n..</atem:function_calls> */
static int32_t muse_block(const Calls *c, int32_t invoke)
{
  BuildCtx *bc = c->bc;
  const int32_t ws = bc->r_ws;
  const int32_t s = dg_open(bc);
  dg_tag(bc, s, MUSECHAT_MSG), dg_rule(bc, s, ws), dg_tag(bc, s, MUSECHAT_CALLS_OPEN), dg_rule(bc, s, ws);
  dg_rule(bc, s, list(c, invoke, ws)), dg_rule(bc, s, ws), dg_tag(bc, s, MUSECHAT_CALLS_CLOSE);
  return s;
}

/* a call may name its tool after either recipient: what follows the name is built once, by tool */
typedef struct MuseCalls
{
  const Calls *c;
  int32_t *rest;
} MuseCalls;

static int32_t muse_rest(BuildCtx *bc, const ToolSpec *t, const void *arg)
{
  const MuseCalls *m = arg;
  int32_t *r = &m->rest[t - m->c->tl->items];
  return *r >= 0 ? *r : (*r = tag_call(bc, t, &MUSE_CALL));
}

/* a tool as the recipient: the calls to it name it again */
static int32_t muse_to(BuildCtx *bc, const ToolSpec *t, const void *arg)
{
  const MuseCalls *m = arg;
  const int32_t s = dg_open(bc);
  dg_tag(bc, s, MUSECHAT_INVOKE_OPEN), dg_text(bc, s, t->name), dg_rule(bc, s, muse_rest(bc, t, arg));
  return muse_block(m->c, s);
}

/* after " to=": NAME or "tool", its calls, then (parallel) further blocks */
static int32_t muse_calls(const Calls *c)
{
  BuildCtx *bc = c->bc;
  const MuseCalls m = {c, malloc(c->tl->n * sizeof *m.rest)};
  if (!m.rest)
    return gram_build_fail(bc->b, "grammar: out of memory"), -1;
  for (size_t i = 0; i < c->tl->n; i++)
    m.rest[i] = -1;
  const int32_t any = wrap(bc, MUSECHAT_INVOKE_OPEN, names(c, muse_rest, &m, NULL, -1), "");
  const int32_t one = names(c, muse_to, &m, "tool", muse_block(c, any));
  free(m.rest);
  const int32_t next = dg_open(bc);
  dg_tag(bc, next, MUSECHAT_EOM MUSECHAT_START "assistant to=");
  const int32_t opt_eom = dg_open(bc);
  gram_build_alt(bc->b, opt_eom), dg_tag(bc, opt_eom, MUSECHAT_EOM);
  const int32_t r = dg_open(bc);
  dg_rule(bc, r, list(c, one, next)), dg_rule(bc, r, opt_eom);
  return r;
}

int32_t dg_compile_calls_block(BuildCtx *bc, const ToolList *tl, const int32_t *sel, size_t n_sel, bool parallel)
{
  const Calls c = {bc, tl, sel, n_sel, parallel};
  switch (bc->fam)
  {
  case FAM_HY4:
    return hy4_calls(&c);
  case FAM_QWEN:
    return qwen_calls(&c);
  case FAM_DS4:
    return ds4_calls(&c);
  case FAM_MC5:
    return mc5_calls(&c);
  case FAM_M5:
    return m5_calls(&c);
  case FAM_INK2:
    return ink2_calls(&c);
  case FAM_MUSE:
    return muse_calls(&c);
  }
  return -1;
}
