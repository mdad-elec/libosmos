/* Comprehensive positive/negative unit tests for JSON Schema -> CFG compiler */
#include "osmos/text/json.h"
#include "osmos/text/schema_grammar.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static GrammarIr *compile_str(const char *schema_json, char err[OSMOS_ERR])
{
  Json *j = json_parse(schema_json, strlen(schema_json), err);
  assert(j && !err[0]);
  const int32_t stops[] = {256};
  GrammarIr *ir = schema_compile_ir(j, false, stops, 1, err);
  json_free(j);
  return ir;
}

static bool matches(const GrammarIr *ir, const char *text)
{
  char err[OSMOS_ERR] = "";
  GrammarState *st = grammar_state_create(ir, err);
  assert(st && !err[0]);
  const bool ok = grammar_state_accept_bytes(st, text, strlen(text)) && grammar_state_can_stop(st);
  grammar_state_destroy(st);
  return ok;
}

static void assert_accept(const GrammarIr *ir, const char *text)
{
  if (!matches(ir, text))
  {
    fprintf(stderr, "EXPECTED ACCEPT, GOT REJECT: %s\n", text);
    assert(0);
  }
}

static void assert_reject(const GrammarIr *ir, const char *text)
{
  if (matches(ir, text))
  {
    fprintf(stderr, "EXPECTED REJECT, GOT ACCEPT: %s\n", text);
    assert(0);
  }
}

static void test_object_and_additional_properties(void)
{
  char err[OSMOS_ERR] = "";
  /* 1. additionalProperties: false, canonical order, optional middle field */
  GrammarIr *ir = compile_str(
      "{"
      "  \"$schema\": \"https://json-schema.org/draft/2020-12/schema\","
      "  \"title\": \"User\","
      "  \"description\": \"Metadata ignored\","
      "  \"type\": \"object\","
      "  \"properties\": {"
      "    \"name\": { \"type\": \"string\", \"description\": \"full name\" },"
      "    \"age\": { \"type\": \"integer\", \"minimum\": 0, \"maximum\": 150 },"
      "    \"active\": { \"type\": \"boolean\", \"default\": true }"
      "  },"
      "  \"required\": [\"name\", \"active\"],"
      "  \"additionalProperties\": false"
      "}",
      err);
  assert(ir && !err[0]);

  assert_accept(ir, "{\"name\":\"Alice\",\"age\":30,\"active\":true}");
  assert_accept(ir, "{\n  \"name\": \"Bob\",\n  \"active\": false\n}");
  assert_accept(ir, "{\"name\":\"C\",\"age\":0,\"active\":true}");
  assert_accept(ir, "{\"name\":\"D\",\"age\":150,\"active\":false}");
  assert_reject(ir, "{\"name\":\"Alice\"}");                                    /* missing required active */
  assert_reject(ir, "{\"active\":true,\"name\":\"Alice\"}");                    /* out of canonical order */
  assert_reject(ir, "{\"name\":\"Alice\",\"age\":151,\"active\":true}");        /* age > 150 */
  assert_reject(ir, "{\"name\":\"Alice\",\"age\":-1,\"active\":true}");         /* age < 0 */
  assert_reject(ir, "{\"name\":\"Alice\",\"active\":true,\"extra\":1}");        /* additionalProperties: false */
  grammar_ir_destroy(ir);

  /* 2. additionalProperties omitted (allowed) + schema additionalProperties */
  ir = compile_str(
      "{"
      "  \"type\": \"object\","
      "  \"properties\": { \"id\": { \"type\": \"integer\" } },"
      "  \"required\": [\"id\"],"
      "  \"additionalProperties\": { \"type\": \"string\" }"
      "}",
      err);
  assert(ir && !err[0]);
  assert_accept(ir, "{\"id\": 1}");
  assert_accept(ir, "{\"id\": 1, \"foo\": \"bar\", \"baz\": \"qux\"}");
  assert_reject(ir, "{\"id\": 1, \"foo\": 42}"); /* extra value must be string! */
  grammar_ir_destroy(ir);
}

static void test_integer_ranges(void)
{
  char err[OSMOS_ERR] = "";
  /* Negative to positive [-12, 205] */
  GrammarIr *ir = compile_str("{\"type\": \"integer\", \"minimum\": -12, \"maximum\": 205}", err);
  assert(ir && !err[0]);
  const int good[] = {-12, -11, -10, -9, -1, 0, 1, 9, 10, 99, 100, 199, 200, 204, 205};
  const int bad[] = {-100, -13, 206, 210, 300, 1000};
  char buf[32];
  for (size_t i = 0; i < sizeof good / sizeof good[0]; i++)
    snprintf(buf, sizeof buf, "%d", good[i]), assert_accept(ir, buf);
  for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++)
    snprintf(buf, sizeof buf, "%d", bad[i]), assert_reject(ir, buf);
  assert_reject(ir, "05");
  assert_reject(ir, "-0");
  assert_reject(ir, "1.0");
  grammar_ir_destroy(ir);

  /* Exclusive bounds + float bounds on integer: (1.5, 4.2) -> [2, 4] */
  ir = compile_str("{\"type\": \"integer\", \"exclusiveMinimum\": 1.5, \"exclusiveMaximum\": 4.2}", err);
  assert(ir && !err[0]);
  assert_reject(ir, "1");
  assert_accept(ir, "2");
  assert_accept(ir, "3");
  assert_accept(ir, "4");
  assert_reject(ir, "5");
  grammar_ir_destroy(ir);

  /* Lower-bound only: minimum 50 */
  ir = compile_str("{\"type\": \"integer\", \"minimum\": 50}", err);
  assert(ir && !err[0]);
  assert_reject(ir, "49");
  assert_reject(ir, "0");
  assert_reject(ir, "-50");
  assert_accept(ir, "50");
  assert_accept(ir, "99");
  assert_accept(ir, "100");
  assert_accept(ir, "999999");
  grammar_ir_destroy(ir);
}

static void test_decimal_number_ranges(void)
{
  char err[OSMOS_ERR] = "";
  /* 1. Confidence score [0, 1] */
  GrammarIr *ir = compile_str("{\"type\": \"number\", \"minimum\": 0, \"maximum\": 1}", err);
  assert(ir && !err[0]);
  assert_accept(ir, "0");
  assert_accept(ir, "0.0");
  assert_accept(ir, "0.0001");
  assert_accept(ir, "0.5");
  assert_accept(ir, "0.999999");
  assert_accept(ir, "1");
  assert_accept(ir, "1.0");
  assert_accept(ir, "1.000");
  assert_reject(ir, "-0.001");
  assert_reject(ir, "-1");
  assert_reject(ir, "1.0001");
  assert_reject(ir, "1.5");
  assert_reject(ir, "2");
  grammar_ir_destroy(ir);

  /* 2. Open interval (0, 1) */
  ir = compile_str("{\"type\": \"number\", \"exclusiveMinimum\": 0, \"exclusiveMaximum\": 1}", err);
  assert(ir && !err[0]);
  assert_reject(ir, "0");
  assert_reject(ir, "0.0");
  assert_reject(ir, "0.000");
  assert_accept(ir, "0.0001");
  assert_accept(ir, "0.5");
  assert_accept(ir, "0.999");
  assert_reject(ir, "1");
  assert_reject(ir, "1.0");
  grammar_ir_destroy(ir);

  /* 3. Negative to positive decimal [-1.5, 2.25] */
  ir = compile_str("{\"type\": \"number\", \"minimum\": -1.5, \"maximum\": 2.25}", err);
  assert(ir && !err[0]);
  assert_accept(ir, "-1.5");
  assert_accept(ir, "-1.50");
  assert_accept(ir, "-1.499");
  assert_accept(ir, "-1");
  assert_accept(ir, "-0.001");
  assert_accept(ir, "0");
  assert_accept(ir, "0.0");
  assert_accept(ir, "1.999");
  assert_accept(ir, "2");
  assert_accept(ir, "2.2");
  assert_accept(ir, "2.249");
  assert_accept(ir, "2.25");
  assert_accept(ir, "2.250");
  assert_reject(ir, "-1.501");
  assert_reject(ir, "-2");
  assert_reject(ir, "2.251");
  assert_reject(ir, "2.3");
  assert_reject(ir, "3");
  grammar_ir_destroy(ir);

  /* 4. Same integer part fractional interval [0.2, 0.25] */
  ir = compile_str("{\"type\": \"number\", \"minimum\": 0.2, \"maximum\": 0.25}", err);
  assert(ir && !err[0]);
  assert_reject(ir, "0");
  assert_reject(ir, "0.199");
  assert_accept(ir, "0.2");
  assert_accept(ir, "0.20");
  assert_accept(ir, "0.205");
  assert_accept(ir, "0.2499");
  assert_accept(ir, "0.25");
  assert_accept(ir, "0.250");
  assert_reject(ir, "0.2501");
  assert_reject(ir, "0.3");
  grammar_ir_destroy(ir);

  /* 5. Purely negative fractional interval [-0.5, -0.1) */
  ir = compile_str("{\"type\": \"number\", \"minimum\": -0.5, \"exclusiveMaximum\": -0.1}", err);
  assert(ir && !err[0]);
  assert_accept(ir, "-0.5");
  assert_accept(ir, "-0.25");
  assert_accept(ir, "-0.1001");
  assert_reject(ir, "-0.1");
  assert_reject(ir, "-0.09");
  assert_reject(ir, "0");
  assert_reject(ir, "-0.51");
  grammar_ir_destroy(ir);
}

static void test_strings_regex_formats_arrays(void)
{
  char err[OSMOS_ERR] = "";
  /* 1. minLength / maxLength */
  GrammarIr *ir = compile_str("{\"type\": \"string\", \"minLength\": 2, \"maxLength\": 4}", err);
  assert(ir && !err[0]);
  assert_reject(ir, "\"\"");
  assert_reject(ir, "\"a\"");
  assert_accept(ir, "\"ab\"");
  assert_accept(ir, "\"a\\nb\""); /* 3 codepoints */
  assert_accept(ir, "\"abcd\"");
  assert_accept(ir, "\"\xE2\x82\xAC\xF0\x9F\x98\x80\""); /* 2 multi-byte codepoints: €😀 */
  assert_reject(ir, "\"abcde\"");
  grammar_ir_destroy(ir);

  /* 2. Regex pattern (anchored, unanchored, nullable-inside-star `(a?)*`) */
  ir = compile_str("{\"type\": \"string\", \"pattern\": \"^[A-Z]{2}-[0-9]{3,4}$\"}", err);
  assert(ir && !err[0]);
  assert_accept(ir, "\"US-123\"");
  assert_accept(ir, "\"GB-9876\"");
  assert_reject(ir, "\"us-123\"");
  assert_reject(ir, "\"US-12\"");
  assert_reject(ir, "\"US-12345\"");
  assert_reject(ir, "\"xUS-123\"");
  grammar_ir_destroy(ir);

  ir = compile_str("{\"type\": \"string\", \"pattern\": \"(a?)*b+\"}", err);
  assert(ir && !err[0]);
  assert_accept(ir, "\"b\"");
  assert_accept(ir, "\"aaabbb\"");
  assert_accept(ir, "\"xxbxx\""); /* unanchored */
  assert_reject(ir, "\"aaa\"");
  grammar_ir_destroy(ir);

  /* 3. Standard formats */
  ir = compile_str("{\"type\": \"string\", \"format\": \"uuid\"}", err);
  assert(ir && !err[0]);
  assert_accept(ir, "\"550e8400-e29b-41d4-a716-446655440000\"");
  assert_reject(ir, "\"not-a-uuid\"");
  grammar_ir_destroy(ir);

  ir = compile_str("{\"type\": \"string\", \"format\": \"date\"}", err);
  assert(ir && !err[0]);
  assert_accept(ir, "\"2026-12-28\"");
  assert_reject(ir, "\"2026-13-01\"");
  grammar_ir_destroy(ir);

  ir = compile_str("{\"type\": \"string\", \"format\": \"ipv4\"}", err);
  assert(ir && !err[0]);
  assert_accept(ir, "\"192.168.1.255\"");
  assert_reject(ir, "\"256.0.0.1\"");
  grammar_ir_destroy(ir);

  /* 4. Arrays: prefixItems + items + minItems + maxItems */
  ir = compile_str(
      "{"
      "  \"type\": \"array\","
      "  \"prefixItems\": [{\"type\": \"string\"}, {\"type\": \"integer\"}],"
      "  \"items\": {\"type\": \"boolean\"},"
      "  \"minItems\": 1,"
      "  \"maxItems\": 3"
      "}",
      err);
  assert(ir && !err[0]);
  assert_reject(ir, "[]");
  assert_accept(ir, "[\"hi\"]");
  assert_accept(ir, "[\"hi\", 42]");
  assert_accept(ir, "[\"hi\", 42, true]");
  assert_reject(ir, "[\"hi\", \"wrong\"]");
  assert_reject(ir, "[\"hi\", 42, true, false]");
  grammar_ir_destroy(ir);
}

static void test_refs_recursive_and_combinators(void)
{
  char err[OSMOS_ERR] = "";
  /* 1. Recursive linked list via $defs + $ref + type array ["object", "null"] / anyOf */
  GrammarIr *ir = compile_str(
      "{"
      "  \"$defs\": {"
      "    \"Node\": {"
      "      \"type\": \"object\","
      "      \"properties\": {"
      "        \"val\": { \"type\": \"integer\" },"
      "        \"next\": { \"anyOf\": [{ \"$ref\": \"#/$defs/Node\" }, { \"type\": \"null\" }] }"
      "      },"
      "      \"required\": [\"val\", \"next\"],"
      "      \"additionalProperties\": false"
      "    }"
      "  },"
      "  \"$ref\": \"#/$defs/Node\""
      "}",
      err);
  assert(ir && !err[0]);
  assert_accept(ir, "{\"val\": 1, \"next\": null}");
  assert_accept(ir, "{\"val\": 1, \"next\": {\"val\": 2, \"next\": {\"val\": 3, \"next\": null}}}");
  assert_reject(ir, "{\"val\": 1, \"next\": \"bad\"}");
  grammar_ir_destroy(ir);

  /* 2. allOf inheritance merge (per-branch additionalProperties: false scoping per JSON Schema spec) */
  ir = compile_str(
      "{"
      "  \"$defs\": {"
      "    \"Base\": {"
      "      \"type\": \"object\","
      "      \"properties\": { \"id\": { \"type\": \"integer\", \"minimum\": 1 } },"
      "      \"required\": [\"id\"]"
      "    }"
      "  },"
      "  \"allOf\": ["
      "    { \"$ref\": \"#/$defs/Base\" },"
      "    {"
      "      \"properties\": { \"id\": true, \"tag\": { \"enum\": [\"a\", \"b\"] } },"
      "      \"required\": [\"tag\"],"
      "      \"additionalProperties\": false"
      "    }"
      "  ]"
      "}",
      err);
  assert(ir && !err[0]);
  assert_accept(ir, "{\"id\": 7, \"tag\": \"a\"}");
  assert_reject(ir, "{\"id\": 0, \"tag\": \"a\"}");
  assert_reject(ir, "{\"id\": 7, \"tag\": \"c\"}");
  assert_reject(ir, "{\"id\": 7, \"tag\": \"a\", \"x\": 1}");
  grammar_ir_destroy(ir);

  /* 2b. allOf where branch B sets additionalProperties: false without listing branch A's required key fails closed */
  ir = compile_str(
      "{"
      "  \"allOf\": ["
      "    { \"type\": \"object\", \"properties\": { \"id\": { \"type\": \"integer\" } }, \"required\": [\"id\"] },"
      "    { \"properties\": { \"tag\": { \"type\": \"string\" } }, \"additionalProperties\": false }"
      "  ]"
      "}",
      err);
  assert(!ir && strstr(err, "additionalProperties"));

  /* 3. Type array ["string", "null"] with const/enum */
  ir = compile_str("{\"type\": [\"string\", \"null\"], \"minLength\": 2}", err);
  assert(ir && !err[0]);
  assert_accept(ir, "null");
  assert_accept(ir, "\"ok\"");
  assert_reject(ir, "\"x\"");
  assert_reject(ir, "42");
  grammar_ir_destroy(ir);
}

static void test_raw_string_mode_and_fail_closed(void)
{
  char err[OSMOS_ERR] = "";
  /* 1. Raw XML string parameter with format & forbid_close */
  const char *raw_s = "{\"type\": \"string\", \"enum\": [\"celsius\", \"fahrenheit\"]}";
  Json *s = json_parse(raw_s, strlen(raw_s), err);
  assert(s);
  GrammarBuilder *b = gram_build_create();
  SchemaParamRules pr;
  const SchemaTextFmt fmt = {.forbid = "</parameter>", .forbid_len = 12};
  assert(schema_compile_param_into(b, s, s, &fmt, &pr, err) && !err[0]);
  assert(pr.text >= 0 && pr.json < 0);
  assert(gram_build_set_mode(b, GRAM_MODE_CFG, pr.text));
  GrammarIr *ir = gram_build_finish(b, err);
  gram_build_destroy(b);
  json_free(s);
  assert(ir);
  assert_accept(ir, "celsius");
  assert_accept(ir, "fahrenheit");
  assert_reject(ir, "\"celsius\""); /* unquoted raw string! */
  assert_reject(ir, "kelvin");
  grammar_ir_destroy(ir);

  /* 2. Fail-closed checks: MUST name exact unsupported keyword / feature */
  const char *const bad_schemas[][2] = {
      {"{\"not\": {\"type\": \"string\"}}", "not"},
      {"{\"if\": {\"type\": \"string\"}, \"then\": {\"minLength\": 1}}", "if"},
      {"{\"type\": \"object\", \"patternProperties\": {\"^x\": {\"type\": \"string\"}}}", "patternProperties"},
      {"{\"type\": \"array\", \"uniqueItems\": true}", "uniqueItems"},
      {"{\"type\": \"object\", \"dependentRequired\": {\"a\": [\"b\"]}}", "dependentRequired"},
      {"{\"$ref\": \"https://example.com/schema.json\"}", "$ref"},
      {"{\"type\": \"string\", \"pattern\": \"(?=abc)a\"}", "lookaround"},
      {"{\"type\": \"string\", \"pattern\": \"(a)\\\\1\"}", "backreference"},
      {"{\"type\": \"string\", \"pattern\": \"\\\\bword\\\\b\"}", "word boundary"},
      {"{\"type\": \"integer\", \"minimum\": 10, \"maximum\": 5}", "empty"},
      {"{\"type\": \"number\", \"exclusiveMinimum\": 1.0, \"maximum\": 1.0}", "empty"},
      {"{\"type\": \"string\", \"minLength\": 5, \"maxLength\": 2}", "minLength"},
      {"{\"type\": \"string\", \"format\": \"unknown-fmt\"}", "unknown-fmt"},
      {"false", "false"},
  };
  for (size_t i = 0; i < sizeof bad_schemas / sizeof bad_schemas[0]; i++)
  {
    err[0] = '\0';
    GrammarIr *bad = compile_str(bad_schemas[i][0], err);
    if (bad != NULL)
    {
      fprintf(stderr, "EXPECTED FAIL CLOSED FOR: %s\n", bad_schemas[i][0]);
      assert(bad == NULL);
    }
    if (!strstr(err, bad_schemas[i][1]))
    {
      fprintf(stderr, "EXPECTED '%s' IN ERROR, GOT: %s\n", bad_schemas[i][1], err);
      assert(strstr(err, bad_schemas[i][1]) != NULL);
    }
  }
}

int main(void)
{
  test_object_and_additional_properties();
  test_integer_ranges();
  test_decimal_number_ranges();
  test_strings_regex_formats_arrays();
  test_refs_recursive_and_combinators();
  test_raw_string_mode_and_fail_closed();
  printf("test_schema_grammar: OK\n");
  return 0;
}
