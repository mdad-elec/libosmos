/* the dialect grammars over tokenizers with each family's special tokens: the call its own template writes is accepted
   token by token and parsed back, a forged spelling of a tag is not a call, and strict parameters hold */
#include "dialect.h"
#include "dialect_grammar.h"
#include "osmos/text/json.h"
#include "synth_tokenizer.h"

#define N_OF(a) ((int)(sizeof(a) / sizeof *(a)))
#define HY(t) t ":opensource>"
#define DS "｜DSML｜"

typedef struct Family
{
  const char *name, *arch, *pre;
  const char *spec[14];
  bool opened;       /* the prompt ends inside the thinking block */
  const char *head;  /* a completion's start: the thinking */
  const char *open;  /* the call named f up to its first argument */
  const char *arg;   /* one argument x, %s its value as text */
  const char *close; /* the call's end */
  const char *text;  /* text the template writes before a call (NULL: head then "Let me look.") */
} Family;

static const Family FAMS[] = {
    {"hy4", "hy_v4_flash", NULL,
     {HY("<think"), HY("</think"), HY("<tool_calls"), HY("</tool_calls"), HY("<tool_call"), HY("</tool_call"),
      HY("<arg_key"), HY("</arg_key"), HY("<arg_value"), HY("</arg_value"), HY("<|hy_eos|")},
     true, "p" HY("</think"), HY("<tool_calls") HY("<tool_call") "f",
     HY("<arg_key") "x" HY("</arg_key") HY("<arg_value") "%s" HY("</arg_value"), HY("</tool_call") HY("</tool_calls"),
     NULL},
    {"qwen4", "qwen4exp", "qwen4", {"<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>"}, true,
     "p</think>\n\n", "<tool_call>\n<function=f>\n", "<parameter=x>\n%s\n</parameter>\n", "</function>\n</tool_call>",
     NULL},
    {"lfm3", "lfm3", NULL,
     {"<think>", "</think>", "<tool_call>", "</tool_call>", "<function=", "</function>", "<parameter=", "</parameter>",
      "<|im_end|>"},
     true, "p</think>\n\n", "<tool_call>\n<function=f>\n", "<parameter=x>\n%s\n</parameter>\n",
     "</function>\n</tool_call>", NULL},
    {"mc5", "minicpm5_moe", NULL,
     {"<think>", "</think>", "<function", "</function>", "<param", "</param>", "<|im_end|>", "</s>"}, true,
     "p</think>\n\n", "<function name=\"f\">", "<param name=\"x\">%s</param>", "</function>", NULL},
    {"ds4", "deepseek41", NULL, {"<think>", "</think>", DS, "<｜end▁of▁sentence｜>"}, true, "p</think>",
     "\n\n<" DS " calls>\n<" DS " invoke name=\"f\">\n", "<" DS " parameter name=\"x\" string=\"%k\">%s</" DS " parameter>\n",
     "</" DS " invoke>\n</" DS " calls>", NULL},
    {"muse", "muse-glimmer", NULL, {"<|eom|>", "<|eot|>", "<|start|>", "<|message|>", "<|end_of_text|>"}, false,
     " to=self<|message|>p<|eom|><|start|>assistant", " to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n",
     "<atem:parameter name=\"x\">%s</atem:parameter>\n", "</atem:invoke>\n</atem:function_calls>",
     " to=commentary<|message|>Let me look.<|eom|><|start|>assistant"},
    {"inkling2", "inkling2", NULL,
     {"<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>", "<|end_message|>",
      "<|content_model_end_sampling|>"},
     false, "<|message_model|><|content_thinking|>p<|end_message|>",
     "<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{", "\"x\":%j", "}}<|end_message|>",
     "<|message_model|><|content_text|>Let me look.<|end_message|>"},
    {"mistral5", "mistral5", NULL, {"[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>"}, false,
     "[THINK]p[/THINK]", "[TOOL_CALLS]f[ARGS]{", "\"x\": %j", "}", NULL},
};

static const Dialect *family_dialect(const Family *f, DialectStore *st)
{
  if (strcmp(f->name, "hy4"))
    return dialect_of(f->arch, f->pre, NULL);
  return dialect_resolve(f->arch, NULL,
                         "{%- set HYTK = ':opensource' -%}"
                         "{%- if reasoning_effort not in ['no_think', 'high', 'max'] -%}{%- endif -%}",
                         st);
}

static Tokenizer *family_tokenizer(const Family *f, const Dialect *d)
{
  static const char *const extra[] = {"hello", "city", "null", "true", "</", "param", "function", "\n\n", "123"};
  const char *spec[17];
  int n = 0;
  for (; n < 14 && f->spec[n]; n++)
    spec[n] = f->spec[n];
  bool has_eos = false;
  for (int i = 0; i < n; i++)
    has_eos |= !strcmp(spec[i], d->eos);
  if (!has_eos)
    spec[n++] = d->eos;
  return synth_tokenizer(extra, N_OF(extra), spec, n);
}

typedef struct Out
{
  char p[4096];
  size_t n;
} Out;

static void put_s(Out *o, const char *s)
{
  const size_t n = strlen(s);
  assert(o->n + n < sizeof o->p);
  memcpy(o->p + o->n, s, n + 1), o->n += n;
}

/* val is a string's text (is_str) or any other value's JSON */
static void put_arg(Out *o, const Family *f, const char *val, bool is_str)
{
  for (const char *p = f->arg; *p; p++)
  {
    if (*p != '%')
    {
      put_s(o, (char[2]){*p, 0});
      continue;
    }
    p++;
    if (*p == 'k')
      put_s(o, is_str ? "true" : "false");
    else if (*p == 'j' && is_str)
    {
      JsonBuf b = {0};
      json_dump_string(&b, val, strlen(val));
      put_s(o, b.p), free(b.p);
    }
    else
      put_s(o, val);
  }
}

typedef struct Verdict
{
  bool accepted; /* every token allowed and the grammar can end there */
  size_t calls;  /* the calls the parser reads (0 when not accepted) */
  char args[256];
} Verdict;

/* every token of s allowed, by the mask and by accept, and the grammar can end there */
static bool walk(const Tokenizer *tok, const GrammarIr *ir, const char *s, bool forged)
{
  char err[OSMOS_ERR] = "";
  VocabTrie *vt = vocab_trie_create(tok, err);
  GrammarState *st = grammar_state_create(ir, err);
  assert(vt && st);
  int32_t ids[4096];
  const int64_t n = tokenizer_encode(tok, s, strlen(s), !forged, ids, N_OF(ids));
  assert(n >= 0 && n < N_OF(ids));
  const int32_t V = tokenizer_vocab(tok);
  uint32_t *mask = malloc((size_t)(V + 31) / 32 * 4);
  bool ok = true;
  for (int64_t i = 0; i < n && ok; i++)
  {
    uint32_t n_ok = 0;
    assert(grammar_state_mask(st, vt, V, mask, NULL, &n_ok, NULL));
    const bool in_mask = mask[ids[i] >> 5] >> (ids[i] & 31) & 1;
    ok = grammar_state_accept(st, vt, ids[i]);
    assert(in_mask == ok);
  }
  ok = ok && grammar_state_can_stop(st);
  free(mask), grammar_state_destroy(st), vocab_trie_destroy(vt);
  return ok;
}

static bool takes(const Tokenizer *tok, const GrammarIr *ir, const char *s) { return walk(tok, ir, s, false); }

static Verdict run(const Dialect *d, const Tokenizer *tok, const GrammarIr *ir, const Json *tools, const char *s,
                   bool forged)
{
  char err[OSMOS_ERR] = "";
  Verdict v = {.accepted = walk(tok, ir, s, forged)};
  if (!v.accepted)
    return v;
  JsonBuf full = {0}, out = {0};
  json_puts(&full, s), json_puts(&full, d->eos);
  Request r = {.tools = (Json *)tools, .mode = CHAT_THINKING};
  if (!d->parse(d, &r, full.p, full.p, full.n, &out, err))
    fprintf(stderr, "[%s] parse: %s\n%s\n", d->arch, err, full.p), assert(0);
  Json *m = json_parse(out.p, out.n, err);
  const Json *tc = m ? json_get(m, "tool_calls") : NULL;
  v.calls = tc && tc->type == JSON_ARRAY ? tc->n : 0;
  if (v.calls)
    snprintf(v.args, sizeof v.args, "%s", json_str(json_get(tc->item[0], "function"), "arguments"));
  json_free(m), free(full.p), free(out.p);
  return v;
}

static Json *tools_of(const char *params)
{
  char s[2048], err[OSMOS_ERR] = "";
  snprintf(s, sizeof s,
           "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"strict\":true,\"parameters\":%s}},"
           "{\"type\":\"function\",\"function\":{\"name\":\"g\",\"parameters\":{\"type\":\"object\"}}}]",
           params);
  Json *j = json_parse(s, strlen(s), err);
  if (!j)
    fprintf(stderr, "%s: %s\n", err, s);
  assert(j);
  return j;
}

static GrammarIr *grammar_in(const Family *f, const Dialect *d, const Tokenizer *tok, const Json *tools,
                             ToolChoiceKind tc, bool opened)
{
  char err[OSMOS_ERR] = "";
  const DialectConstraint c = {.tool_choice = tc, .tools = tools, .prompt_opened_think = opened, .forbid_thinking = f->opened && !opened};
  GrammarIr *ir = dialect_grammar_build(d, tok, &c, err);
  if (!ir)
    fprintf(stderr, "[%s] build: %s\n", f->name, err);
  assert(ir);
  return ir;
}

static GrammarIr *grammar_of(const Family *f, const Dialect *d, const Tokenizer *tok, const Json *tools,
                             ToolChoiceKind tc)
{
  return grammar_in(f, d, tok, tools, tc, f->opened);
}

static int failures, n_refused;
static void expect(const Family *f, const char *what, bool ok, const char *s)
{
  if (!ok)
    failures++, fprintf(stderr, "FAIL [%s] %s: %s\n", f->name, what, s);
}

#define STR_X "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"string\"}},\"required\":[\"x\"],\"additionalProperties\":false}"

static void native_calls(const Family *f, const Dialect *d, const Tokenizer *tok)
{
  Json *tools = tools_of(STR_X);
  const ToolChoiceKind kinds[] = {TC_AUTO, TC_REQUIRED};
  Out one = {0}, said = {0}, bare = {0};
  put_s(&one, f->head), put_s(&one, f->open), put_arg(&one, f, "hello", true), put_s(&one, f->close);
  put_s(&said, f->head), put_s(&said, f->text ? f->text : "Let me look.");
  put_s(&said, f->open), put_arg(&said, f, "hello", true), put_s(&said, f->close);
  put_s(&bare, f->open), put_arg(&bare, f, "hello", true), put_s(&bare, f->close);
  for (int k = 0; k < N_OF(kinds); k++)
  {
    GrammarIr *ir = grammar_of(f, d, tok, tools, kinds[k]);
    const Verdict v = run(d, tok, ir, tools, one.p, false);
    expect(f, k ? "required: the template's call" : "auto: the template's call", v.accepted && v.calls == 1, one.p);
    if (kinds[k] == TC_AUTO)
    {
      const Verdict t = run(d, tok, ir, tools, said.p, false);
      expect(f, "auto: text, then a call", t.accepted && t.calls == 1, said.p);
    }
    grammar_ir_destroy(ir);
  }
  GrammarIr *none = grammar_of(f, d, tok, tools, TC_NONE);
  expect(f, "none: a call", !run(d, tok, none, tools, one.p, false).accepted, one.p);
  grammar_ir_destroy(none);
  /* the opener refused, a model may write another token the parse refuses: none of those either */
  for (int opened = 0; f->opened && opened < 2; opened++)
  {
    none = grammar_in(f, d, tok, tools, TC_NONE, opened);
    Out text = {0};
    put_s(&text, opened ? f->head : ""), put_s(&text, "Hello.");
    expect(f, "none: text", takes(tok, none, text.p), text.p);
    for (size_t i = 0; d->refused[i]; i++)
    {
      const int32_t id = tokenizer_find(tok, d->refused[i]);
      if (id < 0 || !tokenizer_special(tok, id) || !strcmp(d->refused[i], d->eos) || (d->eos2 && !strcmp(d->refused[i], d->eos2)))
        continue;
      Out bad = {0};
      put_s(&bad, text.p), put_s(&bad, d->refused[i]);
      expect(f, "none: a refused token", !takes(tok, none, bad.p), bad.p);
      n_refused++;
    }
    grammar_ir_destroy(none);
  }
  json_free(tools);
}

/* one strict parameter x: values the schema allows and does not (a string's text, or JSON) */
static const struct
{
  const char *x, *defs;
  const char *val;
  bool is_str, ok;
} STRICT[] = {
    {"{\"anyOf\":[{\"type\":\"integer\"},{\"type\":\"null\"}]}", NULL, "hello", true, false},
    {"{\"anyOf\":[{\"type\":\"integer\"},{\"type\":\"null\"}]}", NULL, "5", false, true},
    {"{\"anyOf\":[{\"type\":\"integer\"},{\"type\":\"null\"}]}", NULL, "null", false, true},
    {"{\"type\":[\"string\",\"null\"],\"enum\":[\"a\",\"b\",null]}", NULL, "zzz", true, false},
    {"{\"type\":[\"string\",\"null\"],\"enum\":[\"a\",\"b\",null]}", NULL, "b", true, true},
    {"{\"type\":[\"string\",\"null\"],\"enum\":[\"a\",\"b\",null]}", NULL, "null", false, true},
    {"{\"type\":[\"string\",\"null\"]}", NULL, "any text", true, true},
    {"{\"type\":[\"string\",\"null\"],\"maxLength\":3}", NULL, "abcd", true, false},
    {"{\"type\":[\"string\",\"null\"],\"maxLength\":3}", NULL, "abc", true, true},
    {"{\"anyOf\":[{\"type\":\"string\",\"enum\":[\"a\"]},{\"type\":\"null\"}]}", NULL, "zzz", true, false},
    {"{\"oneOf\":[{\"const\":\"a\"},{\"const\":\"b\"}]}", NULL, "c", true, false},
    {"{\"oneOf\":[{\"const\":\"a\"},{\"const\":\"b\"}]}", NULL, "b", true, true},
    {"{\"anyOf\":[{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"required\":[\"a\"],"
     "\"additionalProperties\":false},{\"type\":\"null\"}]}", NULL, "{\"a\": \"q\"}", false, false},
    {"{\"anyOf\":[{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"required\":[\"a\"],"
     "\"additionalProperties\":false},{\"type\":\"null\"}]}", NULL, "{\"a\": 1}", false, true},
    {"{\"$ref\":\"#/$defs/M\"}", "\"M\":{\"$ref\":\"#/$defs/N\"},\"N\":{\"type\":\"integer\"}", "hello", true, false},
    {"{\"$ref\":\"#/$defs/a~1b\"}", "\"a/b\":{\"type\":\"integer\"}", "hello", true, false},
    {"{\"allOf\":[{\"$ref\":\"#/$defs/N\"}]}", "\"N\":{\"type\":\"integer\"}", "hello", true, false},
    {"{\"$ref\":\"#/$defs/N\"}", "\"N\":{\"anyOf\":[{\"type\":\"string\",\"maxLength\":2},{\"type\":\"boolean\"}]}",
     "abc", true, false},
    {"{\"$ref\":\"#/$defs/N\"}", "\"N\":{\"anyOf\":[{\"type\":\"string\",\"maxLength\":2},{\"type\":\"boolean\"}]}",
     "true", false, true},
    {"{}", NULL, "any text", true, true},
    {"{}", NULL, "[1, 2]", false, true},
};

static void strict_params(const Family *f, const Dialect *d, const Tokenizer *tok)
{
  for (int i = 0; i < N_OF(STRICT); i++)
  {
    char params[1024];
    snprintf(params, sizeof params,
             "{\"type\":\"object\",\"properties\":{\"x\":%s},\"required\":[\"x\"],\"additionalProperties\":false,"
             "\"$defs\":{%s}}",
             STRICT[i].x, STRICT[i].defs ? STRICT[i].defs : "");
    Json *tools = tools_of(params);
    GrammarIr *ir = grammar_of(f, d, tok, tools, TC_REQUIRED);
    Out s = {0};
    put_s(&s, f->head), put_s(&s, f->open), put_arg(&s, f, STRICT[i].val, STRICT[i].is_str), put_s(&s, f->close);
    const Verdict v = run(d, tok, ir, tools, s.p, false);
    char what[1400];
    snprintf(what, sizeof what, "strict %s %s %s", STRICT[i].x, STRICT[i].ok ? "takes" : "refuses", STRICT[i].val);
    expect(f, what, v.accepted == STRICT[i].ok && (!v.accepted || v.calls == 1), s.p);
    grammar_ir_destroy(ir), json_free(tools);
  }
}

/* what stands around a call: its required parameters, its white space, and no thinking where it is off */
static void call_edges(const Family *f, const Dialect *d, const Tokenizer *tok)
{
  Json *tools = tools_of("{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"string\",\"pattern\":\"^[&a]+$\"}},"
                         "\"required\":[\"x\"]}");
  GrammarIr *ir = grammar_of(f, d, tok, tools, TC_REQUIRED);
  Out none = {0}, amp = {0}, early = {0};
  put_s(&none, f->head), put_s(&none, f->open), put_s(&none, f->close);
  expect(f, "a call without its required parameter", !takes(tok, ir, none.p), none.p);
  put_s(&amp, f->head), put_s(&amp, f->open), put_arg(&amp, f, "a&", true), put_s(&amp, f->close);
  /* MiniCPM5 reads entities in bare text: an & stands in CDATA only */
  expect(f, "a value with &", takes(tok, ir, amp.p) == (strcmp(f->name, "mc5") != 0), amp.p);
  put_s(&early, f->head), put_s(&early, "\n "), put_s(&early, f->open), put_arg(&early, f, "a", true), put_s(&early, f->close);
  if (!strcmp(f->name, "ds4"))
    expect(f, "white space before the calls' own", !takes(tok, ir, early.p), early.p);
  grammar_ir_destroy(ir), json_free(tools);

  tools = tools_of("{\"type\":\"object\",\"properties\":{}}");
  ir = grammar_of(f, d, tok, tools, TC_REQUIRED);
  Out blank = {0};
  put_s(&blank, f->head), put_s(&blank, f->open), put_s(&blank, "\n"), put_s(&blank, f->close);
  if (!strcmp(f->name, "ds4"))
    expect(f, "a call without parameters, as its template writes it", run(d, tok, ir, tools, blank.p, false).calls == 1, blank.p);
  grammar_ir_destroy(ir);

  char err[OSMOS_ERR] = "";
  const DialectConstraint plain = {.tool_choice = TC_REQUIRED, .tools = tools, .forbid_thinking = true};
  ir = dialect_grammar_build(d, tok, &plain, err);
  assert(ir);
  if (!strcmp(f->name, "mistral5") || !strcmp(f->name, "inkling2"))
    expect(f, "thinking, where it is off", !takes(tok, ir, f->head) && !walk(tok, ir, none.p, false), none.p);
  grammar_ir_destroy(ir), json_free(tools);

  /* Inkling2 tool_choice=none rejects <|message_model|>f immediately (no prefix trap) while taking text */
  if (!strcmp(f->name, "inkling2"))
  {
    tools = tools_of(STR_X);
    ir = grammar_of(f, d, tok, tools, TC_NONE);
    VocabTrie *vt = vocab_trie_create(tok, err);
    GrammarState *st = grammar_state_create(ir, err);
    assert(vt && st);
    int32_t ids[64];
    const char *trap = "<|message_model|>f";
    const int64_t n = tokenizer_encode(tok, trap, strlen(trap), true, ids, N_OF(ids));
    assert(n == 2);
    expect(f, "none: <|message_model|> allowed", grammar_state_accept(st, vt, ids[0]), trap);
    expect(f, "none: tool name rejected right after <|message_model|>", !grammar_state_allows_token(st, vt, ids[1]), trap);
    grammar_state_destroy(st), vocab_trie_destroy(vt);
    Out ok_txt = {0};
    put_s(&ok_txt, f->head), put_s(&ok_txt, f->text);
    expect(f, "none: thinking + text block", takes(tok, ir, ok_txt.p), ok_txt.p);
    grammar_ir_destroy(ir), json_free(tools);
  }

  /* strict parameter name containing '<' refused on all XML/tag families; parameters: false refused on all families;
     parameters: null accepted on all families */
  const bool is_json_args = !strcmp(f->name, "mistral5") || !strcmp(f->name, "inkling2");
  if (!is_json_args)
  {
    tools = tools_of("{\"type\":\"object\",\"properties\":{\"a<b\":{\"type\":\"string\"}},\"required\":[\"a<b\"]}");
    const DialectConstraint dc = {.tool_choice = TC_REQUIRED, .tools = tools, .prompt_opened_think = f->opened};
    ir = dialect_grammar_build(d, tok, &dc, err);
    expect(f, "param name with '<' refused", ir == NULL, err);
    grammar_ir_destroy(ir), json_free(tools);
  }
  tools = tools_of("false");
  {
    const DialectConstraint dc = {.tool_choice = TC_REQUIRED, .tools = tools, .prompt_opened_think = f->opened};
    ir = dialect_grammar_build(d, tok, &dc, err);
    expect(f, "strict parameters: false refused", ir == NULL, err);
    grammar_ir_destroy(ir), json_free(tools);
  }
  tools = tools_of("null");
  {
    const DialectConstraint dc = {.tool_choice = TC_REQUIRED, .tools = tools, .prompt_opened_think = f->opened};
    ir = dialect_grammar_build(d, tok, &dc, err);
    expect(f, "strict parameters: null accepted", ir != NULL, err);
    grammar_ir_destroy(ir), json_free(tools);
  }
  /* format: uri succeeds across all 8 families (including CDATA + XML) */
  tools = tools_of("{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"string\",\"format\":\"uri\"}},\"required\":[\"x\"]}");
  ir = grammar_of(f, d, tok, tools, TC_REQUIRED);
  Out uri_call = {0};
  put_s(&uri_call, f->head), put_s(&uri_call, f->open);
  if (!strcmp(f->name, "mc5"))
    put_s(&uri_call, "<param name=\"x\"><![CDATA[https://example.com/?a=1&b=2]]></param>");
  else
    put_arg(&uri_call, f, "https://example.com/?a=1&b=2", true);
  put_s(&uri_call, f->close);
  expect(f, "format: uri accepted and parsed", run(d, tok, ir, tools, uri_call.p, false).calls == 1, uri_call.p);
  grammar_ir_destroy(ir), json_free(tools);

  /* Muse: other_name excludes '&' AND namespace member outer strict: true is honored */
  if (!strcmp(f->name, "muse"))
  {
    tools = tools_of("{\"type\":\"object\",\"properties\":{},\"additionalProperties\":true}");
    ir = grammar_of(f, d, tok, tools, TC_REQUIRED);
    Out bad_amp = {0};
    put_s(&bad_amp, f->head), put_s(&bad_amp, f->open);
    put_s(&bad_amp, "<atem:parameter name=\"a&apos;b\">ok</atem:parameter>\n"), put_s(&bad_amp, f->close);
    expect(f, "muse other_name rejects '&'", !takes(tok, ir, bad_amp.p), bad_amp.p);
    grammar_ir_destroy(ir), json_free(tools);

    const char *ns_json =
        "[{\"type\":\"namespace\",\"name\":\"ns\",\"tools\":[{\"type\":\"function\",\"strict\":true,"
        "\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"integer\"}},"
        "\"required\":[\"x\"],\"additionalProperties\":false}}}]}]";
    tools = json_parse(ns_json, strlen(ns_json), err);
    assert(tools);
    const DialectConstraint ns_dc = {.tool_choice = TC_AUTO, .tools = tools};
    expect(f, "muse namespace outer strict active", dialect_constraint_active(&ns_dc), ns_json);
    ir = dialect_grammar_build(d, tok, &ns_dc, err);
    assert(ir);
    const char *bad_ns =
        " to=ns.f<|message|><atem:function_calls>\n<atem:invoke name=\"ns.f\">\n"
        "<atem:parameter name=\"x\">notanint</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    const char *ok_ns =
        " to=ns.f<|message|><atem:function_calls>\n<atem:invoke name=\"ns.f\">\n"
        "<atem:parameter name=\"x\">42</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    expect(f, "muse namespace outer strict rejects non-int", !takes(tok, ir, bad_ns), bad_ns);
    expect(f, "muse namespace outer strict accepts int", takes(tok, ir, ok_ns), ok_ns);
    /* trailing <|eom|> before <|eot|> accepted on tool calls and to=user */
    const char *ok_eom =
        " to=ns.f<|message|><atem:function_calls>\n<atem:invoke name=\"ns.f\">\n"
        "<atem:parameter name=\"x\">42</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>";
    expect(f, "muse trailing <|eom|> on call accepted", takes(tok, ir, ok_eom), ok_eom);
    const char *ok_user_eom = " to=self<|message|>p<|eom|><|start|>assistant to=user<|message|>hello<|eom|>";
    expect(f, "muse trailing <|eom|> on to=user accepted", takes(tok, ir, ok_user_eom), ok_user_eom);
    grammar_ir_destroy(ir), json_free(tools);

    /* Muse reserved tool names ("self", "user", "commentary", "tool") fail closed */
    static const char *const RES[] = {"self", "user", "commentary", "tool"};
    for (int ri = 0; ri < N_OF(RES); ri++)
    {
      char tj[256];
      snprintf(tj, sizeof tj, "[{\"type\":\"function\",\"function\":{\"name\":\"%s\",\"parameters\":{\"type\":\"object\"}}}]",
               RES[ri]);
      tools = json_parse(tj, strlen(tj), err);
      assert(tools);
      const DialectConstraint rdc = {.tool_choice = TC_REQUIRED, .tools = tools};
      ir = dialect_grammar_build(d, tok, &rdc, err);
      expect(f, "muse reserved tool name refused", ir == NULL, RES[ri]);
      grammar_ir_destroy(ir), json_free(tools);
    }
  }

  /* Refused special tokens banned during thinking (both !triggered and GRAM_UNTIL_TOK), across all families */
  {
    tools = tools_of(STR_X);
    ir = grammar_of(f, d, tok, tools, TC_REQUIRED);
    for (size_t i = 0; d->refused && d->refused[i]; i++)
    {
      const char *rt = d->refused[i];
      const int32_t id = tokenizer_find(tok, rt);
      if (id < 0 || !tokenizer_special(tok, id) || !strcmp(rt, d->eos) || (d->eos2 && !strcmp(rt, d->eos2)) ||
          (d->think_end && !strcmp(rt, d->think_end)))
        continue;
      Out bad_th = {0};
      if (f->opened)
        put_s(&bad_th, "p"), put_s(&bad_th, rt);
      else if (!strcmp(f->name, "mistral5"))
        put_s(&bad_th, "[THINK]p"), put_s(&bad_th, rt);
      else if (!strcmp(f->name, "inkling2"))
        put_s(&bad_th, "<|message_model|><|content_thinking|>p"), put_s(&bad_th, rt);
      else if (!strcmp(f->name, "muse"))
        put_s(&bad_th, " to=self<|message|>p"), put_s(&bad_th, rt);
      else
        continue;
      /* Stepping all tokens of bad_th must fail at rt */
      VocabTrie *vt = vocab_trie_create(tok, err);
      GrammarState *st = grammar_state_create(ir, err);
      assert(vt && st);
      int32_t ids[64];
      const int64_t nn = tokenizer_encode(tok, bad_th.p, strlen(bad_th.p), true, ids, N_OF(ids));
      assert(nn >= 2);
      bool all_ok = true;
      for (int64_t k = 0; k < nn && all_ok; k++)
        all_ok = grammar_state_accept(st, vt, ids[k]);
      expect(f, "refused special token banned in thinking", !all_ok, bad_th.p);
      grammar_state_destroy(st), vocab_trie_destroy(vt);
      break; /* test first present refused token per family */
    }
    grammar_ir_destroy(ir), json_free(tools);
  }

  /* Mistral 5 tool_choice: none must ban refused tokens ([ARGS]) and forbid_thinking must ban [THINK] */
  if (!strcmp(f->name, "mistral5"))
  {
    tools = tools_of(STR_X);
    ir = grammar_of(f, d, tok, tools, TC_NONE);
    expect(f, "m5 none bans [ARGS]", !takes(tok, ir, "hello[ARGS]{}"), "hello[ARGS]{}");
    expect(f, "m5 none allows thinking+text", takes(tok, ir, "[THINK]p[/THINK]hello"), "[THINK]p[/THINK]hello");
    grammar_ir_destroy(ir);
    const DialectConstraint m5_plain = {.tool_choice = TC_NONE, .tools = tools, .forbid_thinking = true};
    ir = dialect_grammar_build(d, tok, &m5_plain, err);
    assert(ir);
    expect(f, "m5 none+forbid_thinking bans [THINK]", !takes(tok, ir, "[THINK]p[/THINK]hello"), "[THINK]p[/THINK]hello");
    expect(f, "m5 none+forbid_thinking allows plain", takes(tok, ir, "hello"), "hello");
    grammar_ir_destroy(ir), json_free(tools);
  }

  /* Invalid tool name with '<' refused on ALL families (including Mistral 5); DS4 '::' rules; outer strict with inner null */
  {
    const char *bad_t_s = "[{\"type\":\"function\",\"function\":{\"name\":\"bad<name\",\"parameters\":{\"type\":\"object\"}}}]";
    Json *bad_t = json_parse(bad_t_s, strlen(bad_t_s), err);
    assert(bad_t);
    const DialectConstraint dc_t = {.tool_choice = TC_REQUIRED, .tools = bad_t, .prompt_opened_think = f->opened};
    ir = dialect_grammar_build(d, tok, &dc_t, err);
    expect(f, "tool name with '<' refused", ir == NULL, err);
    grammar_ir_destroy(ir), json_free(bad_t);

    if (!strcmp(f->name, "ds4"))
    {
      static const char *const BAD_DS[] = {"::f", "f::", "a::b::c"};
      for (int bi = 0; bi < N_OF(BAD_DS); bi++)
      {
        char tj[256];
        snprintf(tj, sizeof tj, "[{\"type\":\"function\",\"function\":{\"name\":\"%s\",\"parameters\":{\"type\":\"object\"}}}]",
                 BAD_DS[bi]);
        Json *bt = json_parse(tj, strlen(tj), err);
        assert(bt);
        const DialectConstraint dcb = {.tool_choice = TC_REQUIRED, .tools = bt, .prompt_opened_think = f->opened};
        ir = dialect_grammar_build(d, tok, &dcb, err);
        expect(f, "ds4 invalid '::' tool name refused", ir == NULL, BAD_DS[bi]);
        grammar_ir_destroy(ir), json_free(bt);
      }
    }

    const char *null_inner_s =
        "[{\"type\":\"function\",\"strict\":true,\"function\":{\"name\":\"f\",\"strict\":null,"
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"integer\"}},"
        "\"required\":[\"x\"],\"additionalProperties\":false}}}]";
    Json *ni = json_parse(null_inner_s, strlen(null_inner_s), err);
    assert(ni);
    const DialectConstraint dc_ni = {.tool_choice = TC_AUTO, .tools = ni, .prompt_opened_think = f->opened};
    expect(f, "outer strict:true honored when function.strict is null", dialect_constraint_active(&dc_ni), null_inner_s);
    ir = dialect_grammar_build(d, tok, &dc_ni, err);
    assert(ir);
    Out bad_ni = {0};
    put_s(&bad_ni, f->head), put_s(&bad_ni, f->open), put_arg(&bad_ni, f, "notanint", true), put_s(&bad_ni, f->close);
    expect(f, "outer strict with inner null rejects non-int", !takes(tok, ir, bad_ni.p), bad_ni.p);
    grammar_ir_destroy(ir), json_free(ni);

    tools = tools_of(STR_X);
    const char *bad_rf_s = "{\"not\":{\"type\":\"string\"}}";
    Json *bad_rf = json_parse(bad_rf_s, strlen(bad_rf_s), err);
    assert(bad_rf);
    const DialectConstraint dc_rf = {.tool_choice = TC_REQUIRED, .tools = tools, .rf_kind = RF_JSON_SCHEMA,
                                     .rf_schema = bad_rf, .prompt_opened_think = f->opened};
    ir = dialect_grammar_build(d, tok, &dc_rf, err);
    expect(f, "invalid rf_schema refused even under TC_REQUIRED", ir == NULL && strstr(err, "not"), err);
    grammar_ir_destroy(ir), json_free(bad_rf), json_free(tools);
  }
}

int main(void)
{
  for (int i = 0; i < N_OF(FAMS); i++)
  {
    DialectStore st;
    const Dialect *d = family_dialect(&FAMS[i], &st);
    assert(d);
    Tokenizer *tok = family_tokenizer(&FAMS[i], d);
    native_calls(&FAMS[i], d, tok);
    strict_params(&FAMS[i], d, tok);
    call_edges(&FAMS[i], d, tok);
    tokenizer_destroy(tok);
  }
  assert(n_refused);
  printf("test_dialect_tokens: %d failures\n", failures);
  return failures != 0;
}
