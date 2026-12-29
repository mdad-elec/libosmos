/* schemas at their edges: a declared key's value cannot come in as another key, merged schemas keep their own rules,
   lengths are counted in characters, a cap reached refuses the schema, and every mask is the brute-force one */
#include "osmos/text/json.h"
#include "osmos/text/schema_grammar.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N_OF(a) (sizeof(a) / sizeof *(a))

static uint32_t rnd(void)
{
  static uint32_t s = 2463534242u;
  s ^= s << 13, s ^= s >> 17, s ^= s << 5;
  return s;
}

static GrammarIr *compile(const char *schema, char err[OSMOS_ERR])
{
  Json *j = json_parse(schema, strlen(schema), err);
  if (!j)
    fprintf(stderr, "%s: %.200s\n", err, schema);
  assert(j);
  const int32_t stop = 256;
  GrammarIr *ir = schema_compile_ir(j, false, &stop, 1, err);
  json_free(j);
  return ir;
}

static bool takes(const GrammarIr *ir, const char *s)
{
  char err[OSMOS_ERR] = "";
  GrammarState *st = grammar_state_create(ir, err);
  assert(st);
  const bool ok = grammar_state_accept_bytes(st, s, strlen(s)) && grammar_state_can_stop(st);
  grammar_state_destroy(st);
  return ok;
}

static void check(const char *schema, const char *s, bool want)
{
  char err[OSMOS_ERR] = "";
  GrammarIr *ir = compile(schema, err);
  if (!ir)
    fprintf(stderr, "%s: %s\n", schema, err);
  assert(ir);
  if (takes(ir, s) != want)
    fprintf(stderr, "%s should %s %s\n", schema, want ? "take" : "refuse", s), assert(0);
  grammar_ir_destroy(ir);
}

static void test_other_keys(void)
{
  static const char *const s = "{\"type\":\"object\",\"properties\":{\"age\":{\"type\":\"integer\"},\"a\\\"b\":"
                               "{\"type\":\"integer\"},\"c/d\":{\"type\":\"integer\"},\"\xC3\xA9\":{\"type\":\"integer\"}},\"additionalProperties\":%s}";
  static const struct
  {
    const char *add, *v;
    bool ok;
  } T[] = {
      {"true", "{\"age\": 3, \"x\": \"y\"}", true},
      {"true", "{\"age\": \"old\"}", false},
      {"true", "{\"x\": 1, \"age\": \"old\"}", false},
      {"true", "{\"\\u0061ge\": \"old\"}", false},
      {"true", "{\"c\\/d\": \"old\"}", false},
      {"true", "{\"c/e\": \"new\"}", true},
      {"true", "{\"a\\\"b\": \"old\"}", false},
      {"true", "{\"\xC3\xA9\": \"old\"}", false},
      {"true", "{\"ag\": \"old\", \"ages\": [1], \"\": 0, \"a\\\"\": 1, \"\xC3\xA8\": \"x\", \"a\\nb\": 2}", true},
      {"{\"type\":\"boolean\"}", "{\"z\": true}", true},
      {"{\"type\":\"boolean\"}", "{\"age\": true}", false},
      {"false", "{\"z\": true}", false},
  };
  for (size_t i = 0; i < N_OF(T); i++)
  {
    char b[512];
    snprintf(b, sizeof b, s, T[i].add);
    check(b, T[i].v, T[i].ok);
  }
}

/* the merged schemas were freed as they were compiled: a later one at the same address took an earlier one's rule (which
   depends on the allocator: many sizes, the heap left in holes) */
static void test_merged_schemas(void)
{
  static const char *const T[][4] = {
      {"\"type\":\"string\"", "\"type\":\"integer\"", "\"type\":\"boolean\"", "\"type\":\"null\""},
      {"\"type\":\"string\",\"minLength\":1,\"maxLength\":3", "\"type\":\"integer\",\"minimum\":1,\"maximum\":9",
       "\"type\":\"boolean\",\"enum\":[true]", "\"type\":\"null\""},
  };
  static const char *const V[] = {"\"s\"", "7", "true", "null"};
  void *hole[512] = {0};
  for (size_t k = 0; k < 40; k++)
    for (int n = 2; n <= 16; n++)
    {
      for (int i = 0; i < 128; i++)
      {
        const uint32_t at = rnd() % 512u;
        free(hole[at]), hole[at] = malloc(16u + rnd() % 200u);
      }
      char s[8192], err[OSMOS_ERR] = "";
      size_t at = (size_t)snprintf(s, sizeof s, "{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{");
      for (int i = 0; i < n; i++)
        at += (size_t)snprintf(s + at, sizeof s - at, "%s\"k%d\":{\"allOf\":[{\"type\":\"object\",\"required\":[\"v\"]},"
                               "{\"additionalProperties\":false,\"properties\":{\"v\":{%s}}}]}",
                               i ? "," : "", i, T[k % N_OF(T)][i % 4]);
      snprintf(s + at, sizeof s - at, "}}");
      GrammarIr *ir = compile(s, err);
      assert(ir);
      for (int i = 0; i < n; i++)
        for (int v = 0; v < 4; v++)
        {
          char b[64];
          snprintf(b, sizeof b, "{\"k%d\": {\"v\": %s}}", i, V[v]);
          assert(takes(ir, b) == (v == i % 4));
        }
      grammar_ir_destroy(ir);
    }
  for (size_t i = 0; i < N_OF(hole); i++)
    free(hole[i]);
}

static void test_lengths(void)
{
  static const char *const s = "{\"type\":\"string\",\"minLength\":2,\"maxLength\":4}";
  check(s, "\"a\"", false), check(s, "\"ab\"", true), check(s, "\"abcd\"", true), check(s, "\"abcde\"", false);
  check(s, "\"\xC3\xA9\"", false), check(s, "\"\xF0\x9F\x98\x80\xE6\x97\xA5\xC3\xA9z\"", true);
  check(s, "\"\\n\\u00e9\\\\\\\"\"", true), check(s, "\"\\n\\u00e9\\\\\\\"x\"", false), check(s, "\"\\u00e\"", false);
  check(s, "\"\\x\"", false), check(s, "\"a\nb\"", false);
  check("{\"type\":\"string\",\"maxLength\":0}", "\"\"", true);
  check("{\"type\":\"string\",\"maxLength\":0}", "\"a\"", false);
  check("{\"type\":\"string\",\"minLength\":3}", "\"ab\"", false);
  check("{\"type\":\"string\",\"minLength\":3}", "\"abcdefgh\"", true);

  char *b = malloc(5003), err[OSMOS_ERR] = "";
  GrammarIr *ir = compile("{\"type\":\"string\",\"maxLength\":5000}", err);
  assert(b && ir);
  memset(b, 'a', 5003), b[0] = '"', b[5001] = '"', b[5002] = 0;
  assert(takes(ir, b));
  b[5001] = 'a', b[5002] = 0;
  assert(!takes(ir, b));
  grammar_ir_destroy(ir), free(b);
  assert(!compile("{\"type\":\"string\",\"maxLength\":70000}", err) && strstr(err, "maxLength"));
}

/* n of what fmt writes, joined by commas, between head and tail */
static char *many(const char *head, const char *fmt, int n, const char *tail)
{
  const size_t cap = 64 + strlen(head) + strlen(tail) + (size_t)n * (strlen(fmt) + 16);
  char *s = malloc(cap);
  assert(s);
  size_t at = (size_t)snprintf(s, cap, "%s", head);
  for (int i = 0; i < n; i++)
  {
    if (i)
      s[at++] = ',';
    at += (size_t)snprintf(s + at, cap - at, fmt, i);
  }
  snprintf(s + at, cap - at, "%s", tail);
  return s;
}

static void test_caps(void)
{
  char err[OSMOS_ERR] = "";
  char *s = many("{\"enum\":[", "\"value_%d\"", 1000, "]}");
  check(s, "\"value_0\"", true), check(s, "\"value_999\"", true), check(s, "\"value_1000\"", false);
  free(s);

  const char *const open = "{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{";
  s = many(open, "\"p%d\":{\"type\":\"integer\"}", 200, "}}");
  check(s, "{}", true), check(s, "{\"p199\": 1}", true), check(s, "{\"p0\": 1, \"p199\": 1}", true);
  free(s);
  /* more optional ones than the parser holds open: the schema is refused, not some of its answers */
  s = many(open, "\"p%d\":{\"type\":\"integer\"}", 300, "}}");
  assert(!compile(s, err) && strstr(err, "choices open"));
  free(s);
  /* as many, all required, open one at a time */
  char *req = many("],\"required\":[", "\"p%d\"", 300, "]}");
  s = many(open, "\"p%d\":{\"type\":\"integer\"}", 300, "}");
  char *both = malloc(strlen(s) + strlen(req) + 1);
  assert(both);
  sprintf(both, "%s,%s", s, req + 2);
  GrammarIr *ir = compile(both, err);
  assert(ir);
  char *v = many("{", "\"p%d\": 1", 300, "}");
  assert(takes(ir, v) && !takes(ir, "{\"p0\": 1}"));
  grammar_ir_destroy(ir), free(v), free(both), free(s), free(req);

  GrammarBuilder *b = gram_build_create();
  assert(b);
  for (uint32_t i = 0; i < GRAM_MAX_RULES; i++)
    gram_build_rule(b);
  assert(gram_build_ok(b));
  gram_build_rule(b);
  assert(!gram_build_ok(b) && strstr(gram_build_why(b), "too large"));
  gram_build_destroy(b);
}

/* a vocabulary of every byte and of longer pieces, some ending inside a character or an escape */
static VocabTrie *vocab(void)
{
  static const char *const LONG[] = {
      "hello", " world", "the", "    ", "a\xC3\xA9", "\xC3\xA9\xC3\xA9\xC3\xA9", "\xE6\x97", "\xA5", "\\n", "\\u", "00e9",
      "\\u00", "\",", "\"}", "\", \"", "{\"", "\": \"", "x\"", "ab\\", "\\\"", "https://", "a.b", "@x.com", "12", "3.5",
      "e10", "true", "null", "<", "</p", "abcdefghijkl", "\"\"", "a\n", "\xFF", "-", "1234567"};
  static char b[256];
  const char *p[258 + N_OF(LONG)];
  uint16_t len[258 + N_OF(LONG)];
  uint8_t special[258 + N_OF(LONG)] = {0};
  int n = 0;
  for (; n < 256; n++)
    b[n] = (char)n, p[n] = &b[n], len[n] = 1;
  p[n] = "<eos>", len[n] = 5, special[n++] = 1;
  p[n] = "<x>", len[n] = 3, special[n++] = 1;
  for (size_t i = 0; i < N_OF(LONG); i++)
    p[n] = LONG[i], len[n++] = (uint16_t)strlen(LONG[i]);
  char err[OSMOS_ERR] = "";
  VocabTrie *vt = vocab_trie_create_raw(n, p, len, special, err);
  assert(vt);
  return vt;
}

/* a walk of random allowed tokens (whitespace seldom), each `every`th mask against each token tried alone */
static void walk(const char *schema, const VocabTrie *vt, int steps, int every)
{
  char err[OSMOS_ERR] = "";
  GrammarIr *ir = compile(schema, err);
  if (!ir)
    fprintf(stderr, "%s: %s\n", schema, err);
  assert(ir);
  GrammarState *st = grammar_state_create(ir, err);
  GramMaskCache *cache = gram_mask_cache_create(vocab_trie_vocab(vt), 64);
  const int32_t V = vocab_trie_vocab(vt);
  uint32_t *mask = calloc((size_t)(V + 31) / 32, 4);
  assert(st && cache && mask);
  for (int i = 0; i < steps; i++)
  {
    uint32_t n = 0;
    assert(grammar_state_mask(st, vt, V, mask, NULL, &n, cache) && n);
    for (int32_t t = 0; i % every == 0 && t < V; t++)
      if ((mask[t >> 5] >> (t & 31) & 1) != grammar_state_allows_token(st, vt, t))
        fprintf(stderr, "%s: step %d, token %d: the mask is wrong\n", schema, i, t), assert(0);
    int32_t t = -1;
    for (int k = 0; k < 5000 && t < 0; k++)
    {
      const int32_t c = (int32_t)(rnd() % (uint32_t)V);
      if ((mask[c >> 5] >> (c & 31) & 1) && (!strchr(" \t\r\n", c < 256 ? c : 'x') || rnd() % 40 == 0) && c != 256)
        t = c;
    }
    if (t < 0) /* only the end is left */
    {
      grammar_state_reset(st);
      continue;
    }
    assert(grammar_state_accept(st, vt, t));
  }
  free(mask), gram_mask_cache_destroy(cache), grammar_state_destroy(st), grammar_ir_destroy(ir);
}

static void test_masks(void)
{
  static const char *const S[] = {
      "{\"type\":\"string\",\"maxLength\":9}",
      "{\"type\":\"string\",\"minLength\":7}",
      "{\"type\":\"string\",\"minLength\":3,\"maxLength\":12}",
      "{\"anyOf\":[{\"type\":\"string\",\"maxLength\":5},{\"type\":\"string\",\"minLength\":8,\"maxLength\":20}]}",
      "{\"anyOf\":[{\"type\":\"string\",\"maxLength\":6},{\"type\":\"string\",\"pattern\":\"^[a-z]+$\"}]}",
      "{\"type\":\"string\",\"format\":\"uri\"}",
      "{\"type\":\"string\",\"format\":\"email\"}",
      "{\"type\":\"string\",\"pattern\":\"^(ab|a|b)*c{2,5}\"}",
      "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\",\"maxLength\":8},\"hello\":{\"type\":\"integer\"}}}",
      "{\"enum\":[\"hello\",\"hello world\",\"the\",12,null,[1,\"a\"]]}",
      "{\"type\":\"array\",\"items\":{\"type\":\"string\",\"maxLength\":4},\"maxItems\":6}",
      "{}",
  };
  VocabTrie *vt = vocab();
  for (size_t i = 0; i < N_OF(S); i++)
    walk(S[i], vt, 400, 1);
  /* more places in a string than the byte-stepped states kept */
  walk("{\"type\":\"string\",\"minLength\":60000,\"maxLength\":65000}", vt, 9000, 61);
  vocab_trie_destroy(vt);
}

/* nothing but whitespace or the end left, a model can write whitespace to its token limit */
static void test_whitespace(void)
{
  char b[2048];
  static const char *const s = "{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"maxItems\":1}";
  snprintf(b, sizeof b, "[\n%40s1\n%40s]", "", "");
  check(s, b, true);
  snprintf(b, sizeof b, "[1%1000s]", "");
  check(s, b, false);
}

/* a schema's own edges, each just inside and just outside */
static void test_edges(void)
{
  static const struct
  {
    const char *schema, *in[4], *out[4];
  } T[] = {
      {"{\"type\":\"object\"}", {"{}", "{\"a\":{}}"}, {"{,}", "[]"}},
      {"{\"type\":\"integer\"}", {"0", "-10"}, {"-0", "-01", "1.0"}},
      {"{\"type\":\"number\"}", {"1e5", "-0.5E+07", "2e-1"}, {"1e", "1e+", ".5", "1."}},
      {"{\"type\":\"string\"}", {"\"\\n\\u00E9x\\\"y\""}, {"\"\\x\"", "\"\\u00g0\""}},
      {"{\"type\":\"integer\",\"maximum\":2000}", {"10", "2000", "-99999"}, {"00", "2001", "03"}},
      {"{\"type\":\"integer\",\"minimum\":5,\"maximum\":2000}", {"5", "10", "999"}, {"4", "05", "012", "0012"}},
      {"{\"type\":\"integer\",\"minimum\":1.5e1,\"maximum\":2e3}", {"15", "2000"}, {"14", "2001"}},
      {"{\"type\":\"number\",\"minimum\":2,\"exclusiveMinimum\":2}", {"2.01", "3"}, {"2", "2.0"}},
      {"{\"type\":\"number\",\"minimum\":-1.25,\"exclusiveMaximum\":0.5}", {"-1.25", "0.49", "0"}, {"-1.251", "0.5", "0.50"}},
      {"{\"type\":\"number\",\"minimum\":1e-7,\"maximum\":2}",
       {"0.0000001", "1", "2"}, {"0.00000001", "0", "2.1"}},
      {"{\"type\":\"string\",\"pattern\":\"^a\"}", {"\"a\\nb\"", "\"ab\""}, {"\"b\"", "\"a\\x\""}},
      {"{\"type\":\"array\",\"minItems\":2}", {"[1,2]", "[1,2,3]"}, {"[]", "[1]", "[1,2,]"}},
      {"{\"type\":\"array\",\"minItems\":1,\"maxItems\":2}", {"[1]", "[1,2]"}, {"[]", "[1,2,3]"}},
      {"{\"type\":\"array\",\"prefixItems\":[{\"type\":\"null\"}],\"items\":false}", {"[]", "[null]"}, {"[1]", "[null,1]"}},
      {"{\"allOf\":[{\"minimum\":3},{\"minimum\":5,\"maximum\":9},{\"maximum\":7}]}", {"5", "7"}, {"4", "8"}},
      {"{\"allOf\":[{\"enum\":[1,2,3]},{\"enum\":[4,3,2]}]}", {"2", "3"}, {"1", "4"}},
      {"{\"allOf\":[{\"type\":\"number\"},{\"type\":[\"integer\",\"null\"]}]}", {"1"}, {"1.5", "null"}},
      {"{\"allOf\":[{\"required\":[\"a\"]},{\"required\":[\"a\",\"b\"]}],\"type\":\"object\"}",
       {"{\"a\":1,\"b\":2}"}, {"{\"a\":1}", "{\"b\":1}"}},
      {"{\"type\":\"string\",\"pattern\":\"^a\\\\$\"}", {"\"a$\"", "\"a$b\""}, {"\"a\"", "\"a\\\\\""}},
      {"{\"type\":\"string\",\"pattern\":\"^(a?b?)+$\"}", {"\"\"", "\"ab\"", "\"abba\""}, {"\"c\""}},
      {"{\"type\":\"string\",\"pattern\":\"^(a?b?c?){2}$\"}", {"\"\"", "\"abcabc\"", "\"ca\""}, {"\"cba\""}},
      /* leading ']' inside character class before '|' */
      {"{\"type\":\"string\",\"pattern\":\"^[]|a]$\"}", {"\"]\"", "\"|\"", "\"a\""}, {"\"b\"", "\"\"\""}},
      {"{\"type\":\"string\",\"pattern\":\"^[^]|a]$\"}", {"\"b\"", "\"z\""}, {"\"]\"", "\"|\"", "\"a\""}},
      /* 16-17 digit float bounds (exact IEEE-754 shortest round-trip, not %.15g truncated) */
      {"{\"type\":\"number\",\"minimum\":1000000000000001.0,\"maximum\":1000000000000002.0}",
       {"1000000000000001", "1000000000000002"}, {"1000000000000000", "1000000000000003"}},
      {"{\"type\":\"number\",\"minimum\":1.0000000000000002,\"maximum\":1.0000000000000004}",
       {"1.0000000000000002", "1.0000000000000003", "1.0000000000000004"}, {"1.0", "1.0000000000000001", "1.0000000000000005"}},
      /* allOf exact decimal merge above 2^53 (double loses 1 ULP here) */
      {"{\"allOf\":[{\"type\":\"integer\",\"minimum\":9007199254740992},{\"minimum\":9007199254740993}]}",
       {"9007199254740993", "9007199254740994"}, {"9007199254740992", "9007199254740991"}},
  };
  for (size_t i = 0; i < N_OF(T); i++)
    for (int k = 0; k < 4; k++)
    {
      if (T[i].in[k])
        check(T[i].schema, T[i].in[k], true);
      if (T[i].out[k])
        check(T[i].schema, T[i].out[k], false);
    }

  /* allOf rejects invalid minLength/minItems even when the other branch is tighter */
  char err[OSMOS_ERR] = "";
  assert(!compile("{\"allOf\":[{\"type\":\"string\",\"minLength\":-5},{\"minLength\":2}]}", err) && strstr(err, "minLength"));
  assert(!compile("{\"allOf\":[{\"type\":\"array\",\"minItems\":1.5},{\"minItems\":2}]}", err) && strstr(err, "minItems"));
  assert(!compile("{\"allOf\":[{\"type\":\"string\",\"maxLength\":70000},{\"maxLength\":10}]}", err) && strstr(err, "maxLength"));
}

static Json *parse_j(const char *src)
{
  char err[OSMOS_ERR] = "";
  Json *j = json_parse(src, strlen(src), err);
  if (!j)
    fprintf(stderr, "parse_j: %s: %s\n", err, src);
  assert(j);
  return j;
}

static void test_param_edges(void)
{
  char err[OSMOS_ERR] = "";
  const SchemaTextFmt xml = {.forbid = "</parameter>", .forbid_len = 12};
  const SchemaTextFmt cdata = {.forbid = "</param>", .forbid_len = 8, .cdata = true};

  /* 1. const + enum contradiction refused */
  Json *s = parse_j("{\"const\":\"a\",\"enum\":[\"b\",\"c\"]}");
  GrammarBuilder *b = gram_build_create();
  SchemaParamRules out;
  assert(!schema_compile_param_into(b, s, s, &xml, &out, err) && strstr(err, "const"));
  gram_build_destroy(b), json_free(s);

  /* 2. omitted type with numeric/object keyword + enum/const preserves all matching enum/const values */
  s = parse_j("{\"minimum\":0,\"enum\":[\"none\",1]}");
  b = gram_build_create();
  assert(schema_compile_param_into(b, s, s, &xml, &out, err));
  assert(out.text >= 0 && out.json >= 0);
  gram_build_destroy(b), json_free(s);

  s = parse_j("{\"properties\":{\"a\":{\"type\":\"integer\"}},\"const\":null}");
  b = gram_build_create();
  assert(schema_compile_param_into(b, s, s, &xml, &out, err));
  assert(out.text < 0 && out.json >= 0);
  gram_build_destroy(b), json_free(s);

  /* 3. pattern that could emit XML closing tag or CDATA close fails closed, safe patterns and uri format pass */
  static const char *const BAD_XML[] = {
      "{\"type\":\"string\",\"pattern\":\"^a</parameter>b$\"}",
      "{\"type\":\"string\",\"pattern\":\"^.*$\"}",
      "{\"type\":\"string\",\"pattern\":\"foo\"}",
  };
  for (size_t i = 0; i < N_OF(BAD_XML); i++)
  {
    s = parse_j(BAD_XML[i]);
    b = gram_build_create();
    err[0] = '\0';
    const bool ok = schema_compile_param_into(b, s, s, &xml, &out, err);
    if (ok || !strstr(err, "close"))
      fprintf(stderr, "BAD_XML[%zu] %s: ok=%d err='%s'\n", i, BAD_XML[i], ok, err), assert(0);
    gram_build_destroy(b), json_free(s);
  }
  /* CDATA: ^a]]>b$ cannot be CDATA (writes ]]>), allowed bare (!writes & or <); ^a&]]>b$ refused */
  s = parse_j("{\"type\":\"string\",\"pattern\":\"^a]]>b$\"}");
  b = gram_build_create();
  err[0] = '\0';
  assert(schema_compile_param_into(b, s, s, &cdata, &out, err) && out.text >= 0);
  assert(gram_build_set_mode(b, GRAM_MODE_CFG, out.text));
  GrammarIr *ir = gram_build_finish(b, err);
  assert(ir);
  assert(takes(ir, "a]]>b") && !takes(ir, "<![CDATA[a]]>b]]>"));
  grammar_ir_destroy(ir), gram_build_destroy(b), json_free(s);

  s = parse_j("{\"type\":\"string\",\"pattern\":\"^a&]]>b$\"}");
  b = gram_build_create();
  err[0] = '\0';
  assert(!schema_compile_param_into(b, s, s, &cdata, &out, err) && strstr(err, "close"));
  gram_build_destroy(b), json_free(s);

  /* format: uri passes on both XML and CDATA (cannot write '<' or '>') */
  s = parse_j("{\"type\":\"string\",\"format\":\"uri\"}");
  for (int k = 0; k < 2; k++)
  {
    b = gram_build_create();
    err[0] = '\0';
    assert(schema_compile_param_into(b, s, s, k ? &cdata : &xml, &out, err) && out.text >= 0);
    gram_build_destroy(b);
  }
  json_free(s);

  /* 4. schema_flatten returns NULL when builder is already failed */
  s = parse_j("{\"type\":\"object\"}");
  b = gram_build_create();
  err[0] = '\0';
  gram_build_fail(b, "pre-failed");
  assert(schema_flatten(b, s, s, err) == NULL && strstr(err, "pre-failed"));
  gram_build_destroy(b), json_free(s);

  /* 5. XML/CDATA add_json must forbid closing tags & bare '&' inside JSON strings */
  s = parse_j("{\"type\":\"object\",\"properties\":{\"code\":{\"type\":\"string\"}},\"required\":[\"code\"]}");
  b = gram_build_create();
  assert(schema_compile_param_into(b, s, s, &xml, &out, err) && out.json >= 0);
  assert(gram_build_set_mode(b, GRAM_MODE_CFG, out.json));
  ir = gram_build_finish(b, err);
  assert(ir);
  assert(takes(ir, "{\"code\":\"ok\"}"));
  assert(!takes(ir, "{\"code\":\"</parameter>\"}"));
  grammar_ir_destroy(ir), gram_build_destroy(b);

  b = gram_build_create();
  assert(schema_compile_param_into(b, s, s, &cdata, &out, err) && out.json >= 0);
  assert(gram_build_set_mode(b, GRAM_MODE_CFG, out.json));
  ir = gram_build_finish(b, err);
  assert(ir);
  assert(takes(ir, "{\"code\":\"ok\"}"));
  assert(takes(ir, "<![CDATA[{\"code\":\"a&b\"}]]>"));
  assert(!takes(ir, "{\"code\":\"a&b\"}"));          /* bare XML unescapes '&' */
  assert(!takes(ir, "{\"code\":\"</param>\"}"));      /* bare closing tag */
  assert(!takes(ir, "<![CDATA[{\"code\":\"]]>\" }]]>")); /* CDATA closing sequence */
  grammar_ir_destroy(ir), gram_build_destroy(b), json_free(s);
}

static void test_audit_hardening(void)
{
  char err[OSMOS_ERR] = "";

  /* 1. $ref + allOf DAG explosion fails closed quickly instead of exponential blowup */
  {
    char dag[4096];
    size_t at = (size_t)snprintf(dag, sizeof dag, "{\"$defs\":{\"d0\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"integer\"}}}");
    for (int i = 1; i <= 15; i++)
      at += (size_t)snprintf(dag + at, sizeof dag - at,
                             ",\"d%d\":{\"allOf\":[{\"$ref\":\"#/$defs/d%d\"},{\"$ref\":\"#/$defs/d%d\"},"
                             "{\"$ref\":\"#/$defs/d%d\"},{\"$ref\":\"#/$defs/d%d\"}]}",
                             i, i - 1, i - 1, i - 1, i - 1);
    snprintf(dag + at, sizeof dag - at, "},\"$ref\":\"#/$defs/d15\"}");
    GrammarIr *ir = compile(dag, err);
    /* Either completes cleanly via memoization OR fails closed within budget (never hangs) */
    if (ir)
      assert(takes(ir, "{\"x\":1}") && !takes(ir, "{\"x\":\"bad\"}")), grammar_ir_destroy(ir);
    else
      assert(err[0]);
  }

  /* 2. oneOf overlapping branches fail closed; disjoint branches succeed */
  assert(!compile("{\"oneOf\":[{\"type\":\"integer\",\"minimum\":0},{\"type\":\"integer\",\"maximum\":10}]}", err) &&
         strstr(err, "oneOf"));
  assert(!compile("{\"oneOf\":[{\"type\":\"integer\"},{\"type\":\"number\"}]}", err) && strstr(err, "oneOf"));
  check("{\"oneOf\":[{\"type\":\"integer\",\"maximum\":0},{\"type\":\"integer\",\"minimum\":1}]}", "0", true);
  check("{\"oneOf\":[{\"type\":\"integer\",\"maximum\":0},{\"type\":\"integer\",\"minimum\":1}]}", "1", true);
  check("{\"oneOf\":[{\"type\":\"object\",\"properties\":{\"k\":{\"const\":\"a\"}},\"required\":[\"k\"]},"
        "{\"type\":\"object\",\"properties\":{\"k\":{\"const\":\"b\"}},\"required\":[\"k\"]}]}",
        "{\"k\":\"a\"}", true);
  check("{\"oneOf\":[{\"type\":\"object\",\"properties\":{\"k\":{\"const\":\"a\"}},\"required\":[\"k\"]},"
        "{\"type\":\"object\",\"properties\":{\"k\":{\"const\":\"b\"}},\"required\":[\"k\"]}]}",
        "{\"k\":\"c\"}", false);

  /* 3. const / enum respect sibling validation keywords without breaking omitted-type semantics */
  check("{\"enum\":[-5,1,2],\"minimum\":0}", "1", true);
  check("{\"enum\":[-5,1,2],\"minimum\":0}", "-5", false);
  check("{\"enum\":[\"none\",-5,1],\"minimum\":0}", "\"none\"", true);
  check("{\"enum\":[\"none\",-5,1],\"minimum\":0}", "1", true);
  check("{\"enum\":[\"none\",-5,1],\"minimum\":0}", "-5", false);
  check("{\"enum\":[\"a\",\"abc\"],\"minLength\":2}", "\"abc\"", true);
  check("{\"enum\":[\"a\",\"abc\"],\"minLength\":2}", "\"a\"", false);
  assert(!compile("{\"const\":-1,\"minimum\":0}", err) && err[0]);
  assert(!compile("{\"enum\":[-5,-1],\"minimum\":0}", err) && err[0]);

  /* 4. Embedded NUL in schema keyword/type/format fails closed */
  assert(!compile("{\"type\\u0000bad\":\"string\"}", err) && err[0]);
  assert(!compile("{\"type\":\"string\\u0000\"}", err) && err[0]);
  assert(!compile("{\"type\":\"string\",\"format\":\"date\\u0000\"}", err) && err[0]);

  /* 5. UTF-16 surrogate pairs count as 1 codepoint; lone surrogates rejected */
  check("{\"type\":\"string\",\"minLength\":1,\"maxLength\":1}", "\"\\uD83D\\uDE00\"", true);
  check("{\"type\":\"string\",\"minLength\":2,\"maxLength\":2}", "\"\\uD83D\\uDE00\"", false);
  check("{\"type\":\"string\",\"minLength\":1,\"maxLength\":4}", "\"\\uD83D\"", false);
  check("{\"type\":\"string\",\"minLength\":1,\"maxLength\":4}", "\"\\uDC00\"", false);
  check("{\"type\":\"string\",\"minLength\":1,\"maxLength\":4}", "\"\\uD83D\\u0041\"", false);
  check("{\"type\":\"string\"}", "\"\\uD83D\\uDE00\"", true);
  check("{\"type\":\"string\"}", "\"\\uD83D\"", false);
  check("{\"type\":\"string\"}", "\"\\uDC00\"", false);

  /* 6. allOf per-branch scoping (additionalProperties + items/prefixItems) */
  check("{\"allOf\":[{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}}},"
        "{\"properties\":{\"b\":{\"type\":\"integer\"}},\"additionalProperties\":false}]}",
        "{\"b\":2}", true);
  check("{\"allOf\":[{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}}},"
        "{\"properties\":{\"b\":{\"type\":\"integer\"}},\"additionalProperties\":false}]}",
        "{\"a\":1,\"b\":2}", false);
  check("{\"allOf\":[{\"type\":\"array\",\"items\":{\"type\":\"integer\"}},"
        "{\"prefixItems\":[{\"minimum\":5}]}]}",
        "[6]", true);
  check("{\"allOf\":[{\"type\":\"array\",\"items\":{\"type\":\"integer\"}},"
        "{\"prefixItems\":[{\"minimum\":5}]}]}",
        "[5.5]", false);

  /* 7. INT64_MIN/MAX bounds + float > 2^53 rejected for integer */
  check("{\"type\":\"integer\",\"minimum\":-9223372036854775808,\"maximum\":9223372036854775807}",
        "9223372036854775807", true);
  check("{\"type\":\"integer\",\"minimum\":-9223372036854775808,\"maximum\":9223372036854775807}",
        "-9223372036854775808", true);
  assert(!compile("{\"type\":\"integer\",\"minimum\":1e16}", err) && err[0]);

  /* 8. Regex parser rejects unknown escapes & stacked quantifiers; formats tightened; RFC 6901 $ref strict */
  assert(!compile("{\"type\":\"string\",\"pattern\":\"\\\\Afoo\\\\Z\"}", err) && err[0]);
  assert(!compile("{\"type\":\"string\",\"pattern\":\"^a**$\"}", err) && err[0]);
  assert(!compile("{\"type\":\"string\",\"pattern\":\"^a?+$\"}", err) && err[0]);
  assert(!compile("{\"type\":\"string\",\"pattern\":\"^a{2}{3}$\"}", err) && err[0]);
  check("{\"type\":\"string\",\"format\":\"date\"}", "\"2025-02-28\"", true);
  check("{\"type\":\"string\",\"format\":\"date\"}", "\"2025-02-30\"", false);
  check("{\"type\":\"string\",\"format\":\"date\"}", "\"2025-04-31\"", false);
  check("{\"type\":\"string\",\"format\":\"email\"}", "\"a.b@ex.com\"", true);
  check("{\"type\":\"string\",\"format\":\"email\"}", "\".a@ex.com\"", false);
  check("{\"type\":\"string\",\"format\":\"email\"}", "\"a..b@ex.com\"", false);
  check("{\"type\":\"string\",\"format\":\"email\"}", "\"a@-ex.com\"", false);
  assert(!compile("{\"$defs\":{\"x~\":{\"type\":\"integer\"}},\"$ref\":\"#/$defs/x~\"}", err) && err[0]);
  assert(!compile("{\"anyOf\":[{\"type\":\"integer\"}],\"$ref\":\"#/anyOf/01\"}", err) && err[0]);
  check("{\"$defs\":{\"a b\":{\"type\":\"integer\"}},\"$ref\":\"#/$defs/a%20b\"}", "42", true);

  /* 9. oneOf effective_mask (number + int const, omitted type + enum) and nested anyOf soundness + discriminated union */
  assert(!compile("{\"oneOf\":[{\"type\":\"number\",\"const\":1},{\"type\":\"number\"}]}", err) && strstr(err, "oneOf"));
  assert(!compile("{\"oneOf\":[{\"minimum\":0,\"enum\":[\"none\",1]},{\"type\":\"string\"}]}", err) && strstr(err, "oneOf"));
  assert(!compile("{\"oneOf\":[{\"minLength\":1,\"anyOf\":[{\"minimum\":5},{\"maximum\":-5}]},{\"type\":\"string\"}]}", err) &&
         strstr(err, "oneOf"));
  check("{\"oneOf\":[{\"type\":\"object\",\"properties\":{\"kind\":{\"const\":\"a\"},\"v\":{\"anyOf\":[{\"type\":\"integer\"},"
        "{\"type\":\"string\"}]}},\"required\":[\"kind\",\"v\"]},{\"type\":\"object\",\"properties\":{\"kind\":{\"const\":\"b\"}},"
        "\"required\":[\"kind\"]}]}",
        "{\"kind\":\"a\",\"v\":\"hi\"}", true);
  check("{\"oneOf\":[{\"type\":\"object\",\"properties\":{\"kind\":{\"const\":\"a\"},\"v\":{\"anyOf\":[{\"type\":\"integer\"},"
        "{\"type\":\"string\"}]}},\"required\":[\"kind\",\"v\"]},{\"type\":\"object\",\"properties\":{\"kind\":{\"const\":\"b\"}},"
        "\"required\":[\"kind\"]}]}",
        "{\"kind\":\"c\"}", false);

  /* 10. str_forbid across additionalProperties keys AND cached PRIM_CHARS + unanchored pattern */
  {
    const SchemaTextFmt xml = {.forbid = "</parameter>", .forbid_len = 12};
    const SchemaTextFmt cdata = {.forbid = "</param>", .forbid_len = 8, .cdata = true};
    const char *obj_s = "{\"type\":\"object\",\"properties\":{\"code\":{\"type\":\"string\"}},\"additionalProperties\":true}";
    Json *s = json_parse(obj_s, strlen(obj_s), err);
    assert(s);
    GrammarBuilder *b = gram_build_create();
    SchemaParamRules out = {0};
    assert(schema_compile_param_into(b, s, s, &xml, &out, err) && out.json >= 0);
    assert(gram_build_set_mode(b, GRAM_MODE_CFG, out.json));
    GrammarIr *ir = gram_build_finish(b, err);
    assert(ir);
    assert(takes(ir, "{\"code\":\"ok\",\"extra\":1}"));
    assert(!takes(ir, "{\"code\":\"ok\",\"</parameter>\":1}"));
    grammar_ir_destroy(ir), gram_build_destroy(b);

    b = gram_build_create();
    assert(schema_compile_param_into(b, s, s, &cdata, &out, err) && out.json >= 0);
    assert(gram_build_set_mode(b, GRAM_MODE_CFG, out.json));
    ir = gram_build_finish(b, err);
    assert(ir);
    assert(takes(ir, "<![CDATA[{\"code\":\"ok\",\"extra\":1}]]>"));
    assert(!takes(ir, "<![CDATA[{\"code\":\"ok\",\"]]>\":1}]]>"));
    grammar_ir_destroy(ir), gram_build_destroy(b), json_free(s);

    /* Cached PRIM_CHARS from "x" must NOT hide unanchored "pattern":"foo" in "y" from XML close-tag refusal */
    const char *pat_s =
        "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"string\"},\"y\":{\"type\":\"string\",\"pattern\":\"foo\"}},"
        "\"required\":[\"x\",\"y\"]}";
    s = json_parse(pat_s, strlen(pat_s), err);
    assert(s);
    b = gram_build_create();
    err[0] = '\0';
    assert(!schema_compile_param_into(b, s, s, &xml, &out, err) && strstr(err, "forbidden"));
    gram_build_destroy(b), json_free(s);
  }

  /* 11. MC5 CDATA add_json_schema framing probe succeeds when only one framing (CDATA or bare) compiles */
  {
    const SchemaTextFmt cdata = {.forbid = "</param>", .forbid_len = 8, .cdata = true};
    const char *uri_s = "{\"type\":\"object\",\"properties\":{\"url\":{\"type\":\"string\",\"format\":\"uri\"}},\"required\":[\"url\"]}";
    Json *s = json_parse(uri_s, strlen(uri_s), err);
    assert(s);
    GrammarBuilder *b = gram_build_create();
    SchemaParamRules out = {0};
    assert(schema_compile_param_into(b, s, s, &cdata, &out, err) && out.json >= 0);
    assert(gram_build_set_mode(b, GRAM_MODE_CFG, out.json));
    GrammarIr *ir = gram_build_finish(b, err);
    assert(ir);
    assert(takes(ir, "<![CDATA[{\"url\":\"https://example.com/?a=1&b=2\"}]]>"));
    assert(!takes(ir, "{\"url\":\"https://example.com/?a=1&b=2\"}"));
    grammar_ir_destroy(ir), gram_build_destroy(b), json_free(s);

    const char *cd_s = "{\"type\":\"object\",\"properties\":{\"s\":{\"type\":\"string\",\"pattern\":\"^a]]>b$\"}},\"required\":[\"s\"]}";
    s = json_parse(cd_s, strlen(cd_s), err);
    assert(s);
    b = gram_build_create();
    assert(schema_compile_param_into(b, s, s, &cdata, &out, err) && out.json >= 0);
    assert(gram_build_set_mode(b, GRAM_MODE_CFG, out.json));
    ir = gram_build_finish(b, err);
    assert(ir);
    assert(takes(ir, "{\"s\":\"a]]>b\"}"));
    assert(!takes(ir, "<![CDATA[{\"s\":\"a]]>b\"}]]>"));
    grammar_ir_destroy(ir), gram_build_destroy(b), json_free(s);
  }

  /* 12. allOf embedded NUL key does not overwrite sibling; Draft-7 tuple items + schema items; const/enum + oneOf/anyOf */
  check("{\"allOf\":[{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}}},"
        "{\"properties\":{\"a\\u0000b\":{\"type\":\"string\"}}}]}",
        "{\"a\":1}", true);
  check("{\"allOf\":[{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}}},"
        "{\"properties\":{\"a\\u0000b\":{\"type\":\"string\"}}}]}",
        "{\"a\":\"str\"}", false);
  check("{\"allOf\":[{\"type\":\"array\",\"items\":[{\"type\":\"integer\"},{\"type\":\"string\"}]},"
        "{\"items\":{\"minimum\":5}}]}",
        "[6,\"hi\"]", true);
  check("{\"allOf\":[{\"type\":\"array\",\"items\":[{\"type\":\"integer\"},{\"type\":\"string\"}]},"
        "{\"items\":{\"minimum\":5}}]}",
        "[3,\"hi\"]", false);
  check("{\"const\":\"a\",\"oneOf\":[{\"type\":\"string\"},{\"type\":\"integer\"}]}", "\"a\"", true);
  check("{\"const\":\"a\",\"oneOf\":[{\"type\":\"string\"},{\"type\":\"integer\"}]}", "\"b\"", false);
  check("{\"enum\":[\"a\",1,true],\"anyOf\":[{\"type\":\"string\"},{\"type\":\"integer\"}]}", "\"a\"", true);
  check("{\"enum\":[\"a\",1,true],\"anyOf\":[{\"type\":\"string\"},{\"type\":\"integer\"}]}", "1", true);
  check("{\"enum\":[\"a\",1,true],\"anyOf\":[{\"type\":\"string\"},{\"type\":\"integer\"}]}", "true", false);

  /* 13. RFC 6901 %2F percent-decoding before splitting; exact >2^53 integer vs float bounds & equality */
  check("{\"$defs\":{\"x\":{\"type\":\"integer\"}},\"$ref\":\"#/$defs%2Fx\"}", "42", true);
  assert(!compile("{\"$defs\":{\"a/b\":{\"type\":\"integer\"}},\"$ref\":\"#/$defs/a%2Fb\"}", err) && err[0]);
  assert(!compile("{\"type\":\"integer\",\"minimum\":9007199254740993.0}", err) && err[0]);
  assert(!compile("{\"const\":9007199254740993,\"enum\":[9007199254740992.0]}", err) && err[0]);
  check("{\"const\":9007199254740992,\"enum\":[9007199254740992.0]}", "9007199254740992", true);
}

int main(void)
{
  test_edges();
  test_param_edges();
  test_audit_hardening();
  test_whitespace();
  test_other_keys();
  test_merged_schemas();
  test_lengths();
  test_caps();
  test_masks();
  printf("test_schema_limits: OK\n");
  return 0;
}
