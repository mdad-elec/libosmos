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

int main(void)
{
  test_whitespace();
  test_other_keys();
  test_merged_schemas();
  test_lengths();
  test_caps();
  test_masks();
  printf("test_schema_limits: OK\n");
  return 0;
}
