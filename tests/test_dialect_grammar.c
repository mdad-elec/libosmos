/* End-to-end round-trip verification of dialect_grammar across ALL 9 model families + real d->parse() parsers! */
#include "dialect.h"
#include "dialect_grammar.h"
#include "osmos/text/chat_hy4.h"
#include "osmos/text/chat_ink2.h"
#include "osmos/text/chat_lfm3.h"
#include "osmos/text/chat_m5.h"
#include "osmos/text/chat_mc5.h"
#include "osmos/text/chat_muse.h"
#include "osmos/text/chat_qwen.h"
#include "osmos/text/json.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool gram_matches(const GrammarIr *ir, const char *s)
{
  char err[OSMOS_ERR] = "";
  GrammarState *st = grammar_state_create(ir, err);
  assert(st && !err[0]);
  const bool ok = grammar_state_accept_bytes(st, s, strlen(s)) && grammar_state_can_stop(st);
  grammar_state_destroy(st);
  return ok;
}

static void assert_accept_and_parse(const Dialect *d, const Json *tools, bool thinking, const GrammarIr *ir,
                                    const char *body_without_eos, size_t expect_calls, const char *expect_content_sub)
{
  if (!gram_matches(ir, body_without_eos))
  {
    fprintf(stderr, "[%s] GRAMMAR REJECTED valid sample:\n%s\n", d->arch, body_without_eos);
    assert(0);
  }
  /* Append dialect EOS and parse with REAL d->parse()! */
  JsonBuf full = {0};
  json_puts(&full, body_without_eos);
  json_puts(&full, d->eos);
  assert(!full.oom);

  Request r = {0};
  r.tools = (Json *)tools;
  r.mode = thinking ? CHAT_THINKING : CHAT_PLAIN;

  JsonBuf parsed = {0};
  char err[OSMOS_ERR] = "";
  if (!d->parse(d, &r, full.p, full.p, full.n, &parsed, err))
  {
    fprintf(stderr, "[%s] d->parse FAILED (%s) on:\n%s\n", d->arch, err, full.p);
    assert(0);
  }
  Json *msg = json_parse(parsed.p, parsed.n, err);
  assert(msg && !err[0]);
  const Json *tc = json_get(msg, "tool_calls");
  const size_t got_calls = (tc && tc->type == JSON_ARRAY) ? tc->n : 0;
  if (got_calls != expect_calls)
  {
    fprintf(stderr, "[%s] expected %zu tool_calls, got %zu (parsed=%s)\n", d->arch, expect_calls, got_calls, parsed.p);
    assert(got_calls == expect_calls);
  }
  if (expect_content_sub)
  {
    const char *c = json_str(msg, "content");
    if (!c || !strstr(c, expect_content_sub))
    {
      fprintf(stderr, "[%s] expected content containing '%s', got '%s'\n", d->arch, expect_content_sub, c ? c : "NULL");
      assert(0);
    }
  }
  json_free(msg);
  free(parsed.p);
  free(full.p);
}

static void assert_reject(const Dialect *d, const GrammarIr *ir, const char *s)
{
  if (gram_matches(ir, s))
  {
    fprintf(stderr, "[%s] GRAMMAR ACCEPTED invalid sample:\n%s\n", d->arch, s);
    assert(0);
  }
}

static const char *const TOOLS_JSON =
    "["
    "  {"
    "    \"type\": \"function\","
    "    \"function\": {"
    "      \"name\": \"get_weather\","
    "      \"strict\": true,"
    "      \"parameters\": {"
    "        \"type\": \"object\","
    "        \"properties\": {"
    "          \"city\": { \"type\": \"string\", \"minLength\": 1 },"
    "          \"unit\": { \"type\": \"string\", \"enum\": [\"C\", \"F\"] },"
    "          \"days\": { \"type\": \"integer\", \"minimum\": 1, \"maximum\": 7 }"
    "        },"
    "        \"required\": [\"city\", \"days\"],"
    "        \"additionalProperties\": false"
    "      }"
    "    }"
    "  },"
    "  {"
    "    \"type\": \"function\","
    "    \"function\": {"
    "      \"name\": \"ping\","
    "      \"parameters\": { \"type\": \"object\", \"properties\": {} }"
    "    }"
    "  }"
    "]";

static const char *const SCHEMA_JSON =
    "{"
    "  \"type\": \"object\","
    "  \"properties\": {"
    "    \"ok\": { \"type\": \"boolean\" },"
    "    \"score\": { \"type\": \"number\", \"minimum\": 0, \"maximum\": 1 }"
    "  },"
    "  \"required\": [\"ok\", \"score\"],"
    "  \"additionalProperties\": false"
    "}";

static const Dialect *make_hy4_dialect(DialectStore *st)
{
  /* Minimal template snippet carrying HYTK=":opensource" and efforts check */
  const char *tmpl =
      "{%- set HYTK = ':opensource' -%}"
      "{%- if reasoning_effort not in ['no_think', 'high', 'max'] -%}{%- endif -%}";
  const Dialect *d = dialect_resolve("hy_v4_flash", NULL, tmpl, st);
  assert(d && d->hy4);
  return d;
}

static void test_family(const Dialect *d, const Json *tools, const Json *schema, bool prompt_think,
                        const char *think_prefix, const char *good_weather_call, const char *good_two_calls,
                        const char *bad_wrong_tool_call, const char *bad_strict_args_call, const char *good_json_answer,
                        const char *good_prose_answer, const char *bad_prose_when_json)
{
  char err[OSMOS_ERR] = "";

  /* 1. tool_choice: "none" (no response_format) -> accepts prose, rejects tool calls! */
  {
    DialectConstraint c = {.tool_choice = TC_NONE, .tools = tools, .prompt_opened_think = prompt_think};
    GrammarIr *ir = dialect_grammar_build(d, NULL, &c, err);
    assert(ir && !err[0]);
    assert_accept_and_parse(d, tools, prompt_think, ir, good_prose_answer, 0, "hello");
    assert_reject(d, ir, good_weather_call);
    grammar_ir_destroy(ir);
  }

  /* 2. tool_choice: "required" + disable_parallel_tools: true -> exact 1 call, strict params enforced! */
  {
    DialectConstraint c = {.tool_choice = TC_REQUIRED,
                           .disable_parallel_tools = true,
                           .tools = tools,
                           .prompt_opened_think = prompt_think};
    GrammarIr *ir = dialect_grammar_build(d, NULL, &c, err);
    assert(ir && !err[0]);
    assert_accept_and_parse(d, tools, prompt_think, ir, good_weather_call, 1, NULL);
    assert_reject(d, ir, good_two_calls);      /* parallel_tool_calls: false! */
    assert_reject(d, ir, bad_strict_args_call); /* violates strict schema (days=99 > 7)! */
    assert_reject(d, ir, good_prose_answer);   /* tool call required! */
    grammar_ir_destroy(ir);
  }

  /* 3. tool_choice: named "get_weather" (parallel allowed) -> accepts 1 or 2 get_weather calls, rejects ping! */
  {
    DialectConstraint c = {
        .tool_choice = TC_NAMED, .tool_name = "get_weather", .tools = tools, .prompt_opened_think = prompt_think};
    GrammarIr *ir = dialect_grammar_build(d, NULL, &c, err);
    assert(ir && !err[0]);
    assert_accept_and_parse(d, tools, prompt_think, ir, good_weather_call, 1, NULL);
    assert_accept_and_parse(d, tools, prompt_think, ir, good_two_calls, 2, NULL);
    assert_reject(d, ir, bad_wrong_tool_call); /* ping != get_weather */
    grammar_ir_destroy(ir);
  }

  /* 4. response_format: json_schema alone -> accepts schema JSON, rejects non-JSON prose & tool calls! */
  {
    DialectConstraint c = {.tool_choice = TC_AUTO,
                           .rf_kind = RF_JSON_SCHEMA,
                           .rf_schema = schema,
                           .prompt_opened_think = prompt_think};
    GrammarIr *ir = dialect_grammar_build(d, NULL, &c, err);
    assert(ir && !err[0]);
    assert_accept_and_parse(d, NULL, prompt_think, ir, good_json_answer, 0, "\"score\"");
    assert_reject(d, ir, bad_prose_when_json);
    assert_reject(d, ir, good_weather_call);
    grammar_ir_destroy(ir);
  }

  /* 5. Combined tool_choice: "auto" + tools + response_format: json_schema -> union (tool call | schema JSON)! */
  {
    DialectConstraint c = {.tool_choice = TC_AUTO,
                           .tools = tools,
                           .rf_kind = RF_JSON_SCHEMA,
                           .rf_schema = schema,
                           .prompt_opened_think = prompt_think};
    GrammarIr *ir = dialect_grammar_build(d, NULL, &c, err);
    assert(ir && !err[0]);
    assert_accept_and_parse(d, tools, prompt_think, ir, good_weather_call, 1, NULL);
    assert_accept_and_parse(d, tools, prompt_think, ir, good_json_answer, 0, "\"ok\"");
    assert_reject(d, ir, bad_prose_when_json);
    grammar_ir_destroy(ir);
  }

  (void)think_prefix;
  printf("  [%s] OK\n", d->arch);
}

int main(void)
{
  char err[OSMOS_ERR] = "";
  Json *tools = json_parse(TOOLS_JSON, strlen(TOOLS_JSON), err);
  Json *schema = json_parse(SCHEMA_JSON, strlen(SCHEMA_JSON), err);
  assert(tools && schema && !err[0]);

  /* 1. Hy4.1-Flash (thinking ON) */
  DialectStore hy4_store;
  const Dialect *d_hy4 = make_hy4_dialect(&hy4_store);
  test_family(
      d_hy4, tools, schema, true, "thinking</think:opensource>",
      "plan</think:opensource><tool_calls:opensource><tool_call:opensource>get_weather"
      "<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>NYC</arg_value:opensource>"
      "<arg_key:opensource>unit</arg_key:opensource><arg_value:opensource>C</arg_value:opensource>"
      "<arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3</arg_value:opensource>"
      "</tool_call:opensource></tool_calls:opensource>",
      "plan</think:opensource><tool_calls:opensource>"
      "<tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>NYC</arg_value:opensource>"
      "<arg_key:opensource>days</arg_key:opensource><arg_value:opensource>2</arg_value:opensource></tool_call:opensource>"
      "<tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>LA</arg_value:opensource>"
      "<arg_key:opensource>days</arg_key:opensource><arg_value:opensource>5</arg_value:opensource></tool_call:opensource>"
      "</tool_calls:opensource>",
      "plan</think:opensource><tool_calls:opensource><tool_call:opensource>ping</tool_call:opensource></tool_calls:opensource>",
      "plan</think:opensource><tool_calls:opensource><tool_call:opensource>get_weather"
      "<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>NYC</arg_value:opensource>"
      "<arg_key:opensource>days</arg_key:opensource><arg_value:opensource>99</arg_value:opensource>"
      "</tool_call:opensource></tool_calls:opensource>",
      "plan</think:opensource>{\"ok\": true, \"score\": 0.85}",
      "plan</think:opensource>hello world",
      "plan</think:opensource>not json");

  /* 2. Qwen3.8 & Qwen4 (qwen4exp) */
  const Dialect *d_qwen = dialect_of("qwen4exp", "qwen35", NULL);
  const Dialect *d_qwen4 = dialect_of("qwen4exp", "qwen4", NULL);
  const Dialect *d_lfm3 = dialect_of("lfm3", NULL, NULL);
  const Dialect *qwen_like[3] = {d_qwen, d_qwen4, d_lfm3};
  for (int i = 0; i < 3; i++)
  {
    assert(qwen_like[i]);
    test_family(
        qwen_like[i], tools, schema, true, "plan</think>\n",
        "plan</think>\n<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nNYC\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n"
        "</function>\n</tool_call>",
        "plan</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nNYC\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nLA\n</parameter>\n<parameter=days>\n4\n</parameter>\n</function>\n</tool_call>",
        "plan</think>\n<tool_call>\n<function=ping>\n</function>\n</tool_call>",
        "plan</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nNYC\n</parameter>\n<parameter=days>\n99\n</parameter>\n</function>\n</tool_call>",
        "plan</think>\n{\"ok\": true, \"score\": 0.5}",
        "plan</think>\nhello world",
        "plan</think>\nnot json");
  }

  /* 3. DeepSeek-V4.1 (DSML) */
  const Dialect *d_ds4 = dialect_of("deepseek41", NULL, NULL);
  assert(d_ds4);
  test_family(
      d_ds4, tools, schema, true, "plan</think>",
      "plan</think>\n\n<｜DSML｜ calls>\n"
      "<｜DSML｜ invoke name=\"get_weather\">\n"
      "<｜DSML｜ parameter name=\"city\" string=\"true\">NYC</｜DSML｜ parameter>\n"
      "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n"
      "</｜DSML｜ invoke>\n</｜DSML｜ calls>",
      "plan</think>\n\n<｜DSML｜ calls>\n"
      "<｜DSML｜ invoke name=\"get_weather\">\n"
      "<｜DSML｜ parameter name=\"city\" string=\"true\">NYC</｜DSML｜ parameter>\n"
      "<｜DSML｜ parameter name=\"days\" string=\"false\">2</｜DSML｜ parameter>\n"
      "</｜DSML｜ invoke>\n"
      "<｜DSML｜ invoke name=\"get_weather\">\n"
      "<｜DSML｜ parameter name=\"city\" string=\"true\">LA</｜DSML｜ parameter>\n"
      "<｜DSML｜ parameter name=\"days\" string=\"false\">5</｜DSML｜ parameter>\n"
      "</｜DSML｜ invoke>\n</｜DSML｜ calls>",
      "plan</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"ping\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
      "plan</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
      "<｜DSML｜ parameter name=\"city\" string=\"true\">NYC</｜DSML｜ parameter>\n"
      "<｜DSML｜ parameter name=\"days\" string=\"false\">99</｜DSML｜ parameter>\n"
      "</｜DSML｜ invoke>\n</｜DSML｜ calls>",
      "plan</think>{\"ok\": false, \"score\": 1.0}",
      "plan</think>hello world",
      "plan</think>not json");

  /* 4. MiniCPM5 */
  const Dialect *d_mc5 = dialect_of("minicpm5_moe", NULL, NULL);
  assert(d_mc5);
  test_family(
      d_mc5, tools, schema, true, "plan</think>\n\n",
      "plan</think>\n\n<function name=\"get_weather\"><param name=\"city\">NYC</param><param name=\"days\">3</param></function>",
      "plan</think>\n\n<function name=\"get_weather\"><param name=\"city\">NYC</param><param name=\"days\">2</param></function>\n"
      "<function name=\"get_weather\"><param name=\"city\">LA</param><param name=\"days\">4</param></function>",
      "plan</think>\n\n<function name=\"ping\"></function>",
      "plan</think>\n\n<function name=\"get_weather\"><param name=\"city\">NYC</param><param name=\"days\">99</param></function>",
      "plan</think>\n\n{\"ok\": true, \"score\": 0.25}",
      "plan</think>\n\nhello world",
      "plan</think>\n\nnot json");

  /* 5. Mistral 5 (JSON-arg + completion-opened [THINK]...[/THINK]) */
  const Dialect *d_m5 = dialect_of("mistral5", NULL, NULL);
  assert(d_m5);
  test_family(
      d_m5, tools, schema, false, "[THINK]plan[/THINK]",
      "[THINK]plan[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\":\"NYC\",\"days\":3}",
      "[THINK]plan[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\":\"NYC\",\"days\":2}[TOOL_CALLS]get_weather[ARGS]{\"city\":\"LA\",\"days\":4}",
      "[THINK]plan[/THINK][TOOL_CALLS]ping[ARGS]{}",
      "[THINK]plan[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\":\"NYC\",\"days\":99}",
      "[THINK]plan[/THINK]{\"ok\": true, \"score\": 0.75}",
      "[THINK]plan[/THINK]hello world",
      "[THINK]plan[/THINK]not json");

  /* 6. Inkling-2 & Inkling-2-loop */
  const Dialect *d_ink2 = dialect_of("inkling2", NULL, NULL);
  const Dialect *d_ink2l = dialect_of("inkling2_loop", NULL, NULL);
  const Dialect *inks[2] = {d_ink2, d_ink2l};
  for (int i = 0; i < 2; i++)
  {
    assert(inks[i]);
    test_family(
        inks[i], tools, schema, false, "",
        "<|message_model|><|content_thinking|>plan<|end_message|>"
        "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"NYC\",\"days\":3}}<|end_message|>",
        "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"NYC\",\"days\":2}}<|end_message|>"
        "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"LA\",\"days\":4}}<|end_message|>",
        "<|message_model|>ping<|content_invoke_tool_json|>{\"name\":\"ping\",\"args\":{}}<|end_message|>",
        "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"NYC\",\"days\":99}}<|end_message|>",
        "<|message_model|><|content_thinking|>plan<|end_message|><|message_model|><|content_text|>{\"ok\": true, \"score\": 0.5}<|end_message|>",
        "<|message_model|><|content_thinking|>plan<|end_message|><|message_model|><|content_text|>hello world<|end_message|>",
        "<|message_model|><|content_text|>not json<|end_message|>");
  }

  /* 7. Muse-Glimmer (ATEM Harmony) */
  const Dialect *d_muse = dialect_of("muse-glimmer", NULL, NULL);
  assert(d_muse);
  test_family(
      d_muse, tools, schema, false, "",
      " to=self<|message|>plan<|eom|><|start|>assistant to=get_weather<|message|>"
      "<atem:function_calls><atem:invoke name=\"get_weather\">"
      "<atem:parameter name=\"city\">NYC</atem:parameter>"
      "<atem:parameter name=\"days\">3</atem:parameter>"
      "</atem:invoke></atem:function_calls>",
      " to=self<|message|>plan<|eom|><|start|>assistant to=tool<|message|>"
      "<atem:function_calls>"
      "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">NYC</atem:parameter><atem:parameter name=\"days\">2</atem:parameter></atem:invoke>"
      "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">LA</atem:parameter><atem:parameter name=\"days\">4</atem:parameter></atem:invoke>"
      "</atem:function_calls>",
      " to=ping<|message|><atem:function_calls><atem:invoke name=\"ping\"></atem:invoke></atem:function_calls>",
      " to=get_weather<|message|><atem:function_calls><atem:invoke name=\"get_weather\">"
      "<atem:parameter name=\"city\">NYC</atem:parameter><atem:parameter name=\"days\">99</atem:parameter>"
      "</atem:invoke></atem:function_calls>",
      " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>{\"ok\": true, \"score\": 0.9}",
      " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>hello world",
      " to=user<|message|>not json");

  /* Verify error paths: unknown named tool, required with no tools */
  {
    DialectConstraint bad1 = {.tool_choice = TC_REQUIRED, .tools = NULL};
    assert(dialect_grammar_build(d_hy4, NULL, &bad1, err) == NULL && strstr(err, "required"));
    DialectConstraint bad2 = {.tool_choice = TC_NAMED, .tool_name = "no_such_tool", .tools = tools};
    assert(dialect_grammar_build(d_hy4, NULL, &bad2, err) == NULL && strstr(err, "no_such_tool"));
    DialectConstraint noop = {.tool_choice = TC_AUTO, .rf_kind = RF_NONE, .tools = NULL};
    assert(!dialect_constraint_active(&noop));
    err[0] = '\0';
    assert(dialect_grammar_build(d_hy4, NULL, &noop, err) == NULL && !err[0]);
  }

  json_free(tools);
  json_free(schema);
  printf("test_dialect_grammar: ALL 9 FAMILIES OK\n");
  return 0;
}
