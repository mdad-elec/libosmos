/* Unit tests for byte-level CFG grammar engine, IR binary/base64 codec, left-recursion validator, and VocabTrie */
#include "osmos/text/grammar.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool mask_has(const uint32_t *mask, int32_t id)
{
  return ((mask[(uint32_t)id >> 5] >> ((uint32_t)id & 31u)) & 1u) != 0;
}

/* Brute-force oracle: verify grammar_state_mask matches grammar_state_allows_token for EVERY single vocab token! */
static void assert_mask_matches_oracle(const GrammarState *st, const VocabTrie *vt, int32_t mask_vocab,
                                       GramMaskCache *cache)
{
  const uint32_t words = ((uint32_t)mask_vocab + 31u) / 32u;
  uint32_t *mask = calloc(words, sizeof *mask);
  assert(mask);
  uint32_t n_allowed = 0;
  bool uncon = false;
  assert(grammar_state_mask(st, vt, mask_vocab, mask, &uncon, &n_allowed, cache));

  uint32_t expected = 0;
  const int32_t tv = vocab_trie_vocab(vt);
  for (int32_t id = 0; id < mask_vocab; id++)
  {
    const bool m = mask_has(mask, id);
    const bool o = id < tv ? grammar_state_allows_token(st, vt, id) : false;
    if (m != o)
    {
      fprintf(stderr, "MISMATCH token %d: mask=%d oracle=%d\n", id, m, o);
      assert(m == o);
    }
    if (m)
      expected++;
  }
  assert(n_allowed == expected);
  free(mask);
}

/* Build a rich synthetic BPE vocab containing all 256 single bytes + multi-byte UTF-8 splits + JSON/XML chunks +
   duplicate-byte tokens + special tokens */
enum
{
  TOK_EOS = 256,
  TOK_THINK_OPEN = 257,
  TOK_THINK_CLOSE = 258,
  TOK_TOOL_OPEN = 259,
  TOK_TOOL_CLOSE = 260,
  TOK_UNUSED = 261,
  TOK_MULTI_BASE = 262,
};

static const char *const MULTI_PIECES[] = {
    "{\"a\":",       /* 262 */
    "\"hello\"",     /* 263 */
    "hello",         /* 264 */
    "hello\"",       /* 265 */
    "\"hello\"}",    /* 266 */
    "hello\"bad",    /* 267 */
    "\xE2\x82",      /* 268: first 2 bytes of '€' (U+20AC) */
    "\xAC",          /* 269: last byte of '€' */
    "\xE2\x82\xAC",  /* 270: complete '€' */
    "\xE2\x82\xAC\"",/* 271: '€' + closing quote */
    "\xED\xA0\x80",  /* 272: invalid UTF-8 surrogate U+D800 */
    "\xC0\xAF",      /* 273: invalid overlong UTF-8 */
    "\xF0\x9F\x98",  /* 274: first 3 bytes of 😀 (U+1F600) */
    "\x80",          /* 275: last byte of 😀 */
    "\xF0\x9F\x98\x80", /* 276: complete 😀 */
    "</par",         /* 277 */
    "ameter>",       /* 278 */
    "ameter>extra",  /* 279 */
    "</parameter>",  /* 280 */
    "foo</par",      /* 281 */
    "ty>",           /* 282 */
    "foo<",          /* 283 */
    "<function=",    /* 284 */
    "<fun",          /* 285 */
    "ction=",        /* 286 */
    "hello",         /* 287: duplicate byte piece! */
    "\"\\",          /* 288 */
    "\\n\"",         /* 289 */
    "123",           /* 290 */
    ", ",            /* 291 */
};

static VocabTrie *make_test_vocab(void)
{
  const int32_t n_multi = (int32_t)(sizeof MULTI_PIECES / sizeof MULTI_PIECES[0]);
  const int32_t V = TOK_MULTI_BASE + n_multi;
  char single[256][1];
  const char **pieces = calloc((size_t)V, sizeof *pieces);
  uint16_t *lens = calloc((size_t)V, sizeof *lens);
  uint8_t *is_spec = calloc((size_t)V, 1);
  assert(pieces && lens && is_spec);

  for (int i = 0; i < 256; i++)
  {
    single[i][0] = (char)(uint8_t)i;
    pieces[i] = single[i];
    lens[i] = 1;
    is_spec[i] = 0;
  }
  is_spec[TOK_EOS] = 1;
  is_spec[TOK_THINK_OPEN] = 1;
  is_spec[TOK_THINK_CLOSE] = 1;
  is_spec[TOK_TOOL_OPEN] = 1;
  is_spec[TOK_TOOL_CLOSE] = 1;
  is_spec[TOK_UNUSED] = 1;

  for (int i = 0; i < n_multi; i++)
  {
    pieces[TOK_MULTI_BASE + i] = MULTI_PIECES[i];
    lens[TOK_MULTI_BASE + i] = (uint16_t)strlen(MULTI_PIECES[i]);
    is_spec[TOK_MULTI_BASE + i] = 0;
  }

  char err[OSMOS_ERR] = "";
  VocabTrie *vt = vocab_trie_create_raw(V, pieces, lens, is_spec, err);
  assert(vt && !err[0]);
  free(pieces), free(lens), free(is_spec);
  return vt;
}

static void test_json_string_and_utf8_splits(const VocabTrie *vt)
{
  /* Grammar: {"a":"<json-string-with-escapes>"} */
  GrammarBuilder *b = gram_build_create();
  assert(b);
  const int32_t r_root = gram_build_rule(b);
  const int32_t r_body = gram_build_rule(b);
  const int32_t r_tail = gram_build_rule(b);
  const int32_t r_esc = gram_build_rule(b);

  GramByteClass jstr;
  gram_class_clear(&jstr);
  gram_class_set_range(&jstr, 0x20, 0x7F);
  gram_class_clr(&jstr, '"');
  gram_class_clr(&jstr, '\\');
  gram_class_set(&jstr, 128); /* non-ASCII UTF-8 */
  const int32_t c_jstr = gram_build_add_class(b, &jstr);

  GramElem root_e[] = {gram_build_lit(b, "{\"a\":\"", 6), gram_elem_rule(r_body), gram_build_lit(b, "}", 1)};
  assert(gram_build_add_alt(b, r_root, root_e, 3));

  GramElem body_e[] = {gram_elem_utf8_star(c_jstr), gram_elem_rule(r_tail)};
  assert(gram_build_add_alt(b, r_body, body_e, 2));

  GramElem tail_q[] = {gram_build_lit(b, "\"", 1)};
  GramElem tail_bs[] = {gram_build_lit(b, "\\", 1), gram_elem_rule(r_esc), gram_elem_rule(r_body)};
  assert(gram_build_add_alt(b, r_tail, tail_q, 1));
  assert(gram_build_add_alt(b, r_tail, tail_bs, 3));

  GramElem esc_n[] = {gram_build_lit(b, "n", 1)};
  GramElem esc_q[] = {gram_build_lit(b, "\"", 1)};
  assert(gram_build_add_alt(b, r_esc, esc_n, 1));
  assert(gram_build_add_alt(b, r_esc, esc_q, 1));

  assert(gram_build_set_mode(b, GRAM_MODE_CFG, r_root));
  assert(gram_build_add_stop(b, TOK_EOS));

  char err[OSMOS_ERR] = "";
  GrammarIr *ir = gram_build_finish(b, err);
  gram_build_destroy(b);
  assert(ir && !err[0]);

  /* Round-trip binary + base64 serialization */
  size_t b64_len = 0;
  char *b64 = grammar_ir_encode_b64(ir, &b64_len, err);
  assert(b64 && b64_len > 0 && !err[0]);
  GrammarIr *ir2 = grammar_ir_decode_b64(b64, b64_len, vocab_trie_vocab(vt), err);
  assert(ir2 && !err[0]);
  assert(grammar_ir_hash(ir) == grammar_ir_hash(ir2));
  free(b64);

  GramMaskCache *cache = gram_mask_cache_create(vocab_trie_vocab(vt) + 17, 8);
  assert(cache);
  GrammarState *st = grammar_state_create(ir2, err);
  assert(st && !err[0]);

  /* Step 0: expect {"a":" - check oracle with padded mask_vocab > trie_vocab! */
  assert(!grammar_state_can_stop(st));
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt) + 17, cache);
  assert(grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 0)); /* {"a": */
  assert(!grammar_state_allows_token(st, vt, TOK_EOS));
  assert(grammar_state_accept(st, vt, TOK_MULTI_BASE + 0)); /* {"a": */
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt) + 17, cache);

  /* Opening quote */
  assert(grammar_state_accept(st, vt, (int32_t)'"'));
  /* Now inside JSON string body: test fast-accept bitset vs oracle! */
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt) + 17, cache);
  /* Cache hit verification */
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt) + 17, cache);

  assert(grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 2));  /* hello */
  assert(grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 25)); /* duplicate hello */
  assert(grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 3));  /* hello" */
  assert(!grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 5)); /* hello"bad -> invalid after " */
  assert(grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 6));  /* \xE2\x82 partial '€' */
  assert(!grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 7)); /* lone \xAC invalid start */
  assert(grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 8));  /* complete '€' */
  assert(grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 9));  /* '€'" */
  assert(!grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 10)); /* surrogate U+D800 rejected */
  assert(!grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 11)); /* overlong rejected */
  assert(grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 12));  /* 3-byte prefix of 😀 */
  assert(grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 14));  /* complete 😀 */
  assert(!grammar_state_allows_token(st, vt, 0x0A));               /* raw newline rejected in JSON string */
  assert(grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 27)); /* \n" escape + close! */

  /* Clone state for rollback invariance test */
  GrammarState *snap = grammar_state_clone(st);
  assert(snap);

  /* Split '€' across two tokens: \xE2\x82 then \xAC */
  assert(grammar_state_accept(st, vt, TOK_MULTI_BASE + 6)); /* \xE2\x82 */
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt) + 17, cache);
  assert(!grammar_state_allows_token(st, vt, (int32_t)'"')); /* cannot close mid-UTF-8 char! */
  assert(!grammar_state_allows_token(st, vt, (int32_t)'a'));
  assert(grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 7)); /* \xAC completes '€' */
  assert(grammar_state_accept(st, vt, TOK_MULTI_BASE + 7));
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt) + 17, cache);

  /* Split 😀 across 3+1 tokens */
  assert(grammar_state_accept(st, vt, TOK_MULTI_BASE + 12)); /* \xF0\x9F\x98 */
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt) + 17, cache);
  assert(!grammar_state_allows_token(st, vt, (int32_t)'"'));
  assert(grammar_state_accept(st, vt, TOK_MULTI_BASE + 13)); /* \x80 */
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt) + 17, cache);

  /* Escape + close + '}' */
  assert(grammar_state_accept(st, vt, TOK_MULTI_BASE + 27)); /* \n" */
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt) + 17, cache);
  assert(!grammar_state_can_stop(st));
  assert(grammar_state_accept(st, vt, (int32_t)'}'));
  assert(grammar_state_can_stop(st));
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt) + 17, cache);
  assert(grammar_state_allows_token(st, vt, TOK_EOS));
  assert(!grammar_state_allows_token(st, vt, (int32_t)' '));
  assert(grammar_state_accept(st, vt, TOK_EOS));

  /* Rollback to snap and verify multi-token close "\"hello\"}" works identically */
  assert(grammar_state_copy(st, snap));
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt) + 17, cache);
  assert(grammar_state_accept(st, vt, TOK_MULTI_BASE + 3)); /* hello" */
  assert(grammar_state_accept(st, vt, (int32_t)'}'));
  assert(grammar_state_can_stop(st));

  grammar_state_destroy(snap);
  grammar_state_destroy(st);
  gram_mask_cache_destroy(cache);
  grammar_ir_destroy(ir2);
  grammar_ir_destroy(ir);
}

static void test_forbid_star_xml_body(const VocabTrie *vt)
{
  /* Grammar: <tool_open> <parameter=x>\n FORBID_STAR("</parameter>") </parameter> <tool_close> */
  GrammarBuilder *b = gram_build_create();
  const int32_t r_root = gram_build_rule(b);
  const int32_t fb = gram_build_add_forbid(b, "</parameter>", 12);
  assert(fb >= 0);

  GramElem e[] = {
      gram_elem_tok(TOK_TOOL_OPEN),
      gram_build_lit(b, "<parameter=x>\n", 14),
      gram_elem_forbid_star(fb),
      gram_build_lit(b, "</parameter>", 12),
      gram_elem_tok(TOK_TOOL_CLOSE),
  };
  assert(gram_build_add_alt(b, r_root, e, 5));
  assert(gram_build_set_mode(b, GRAM_MODE_CFG, r_root));
  assert(gram_build_add_stop(b, TOK_EOS));

  char err[OSMOS_ERR] = "";
  GrammarIr *ir = gram_build_finish(b, err);
  gram_build_destroy(b);
  assert(ir && !err[0]);

  GramMaskCache *cache = gram_mask_cache_create(vocab_trie_vocab(vt), 8);
  GrammarState *st = grammar_state_create(ir, err);
  assert(st);

  /* Must start with special TOK_TOOL_OPEN */
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt), cache);
  assert(grammar_state_allows_token(st, vt, TOK_TOOL_OPEN));
  assert(!grammar_state_allows_token(st, vt, (int32_t)'<'));
  assert(grammar_state_accept(st, vt, TOK_TOOL_OPEN));

  assert(grammar_state_accept_bytes(st, "<parameter=x>\n", 14));
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt), cache);

  /* False-alarm prefix "foo</par" + "ty>" must be accepted inside body! */
  assert(grammar_state_accept(st, vt, TOK_MULTI_BASE + 19)); /* foo</par */
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt), cache);
  assert(grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 16)); /* ameter> closes tag! */
  assert(!grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 17)); /* ameter>extra invalid after close! */
  assert(grammar_state_accept(st, vt, TOK_MULTI_BASE + 20)); /* ty> stays in body */
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt), cache);

  /* String ending with literal '<' right before "</parameter>" (i.e. "foo<</parameter>") */
  assert(grammar_state_accept(st, vt, TOK_MULTI_BASE + 21)); /* foo< */
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt), cache);
  assert(grammar_state_accept(st, vt, TOK_MULTI_BASE + 15)); /* </par */
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt), cache);
  assert(grammar_state_accept(st, vt, TOK_MULTI_BASE + 16)); /* ameter> */
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt), cache);

  /* Now ONLY TOK_TOOL_CLOSE is allowed! */
  assert(grammar_state_allows_token(st, vt, TOK_TOOL_CLOSE));
  assert(!grammar_state_allows_token(st, vt, TOK_EOS));
  assert(grammar_state_accept(st, vt, TOK_TOOL_CLOSE));
  assert(grammar_state_can_stop(st));
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt), cache);

  grammar_state_destroy(st);
  gram_mask_cache_destroy(cache);
  grammar_ir_destroy(ir);
}

static void test_trigger_and_until_tok_and_ban_mode(const VocabTrie *vt)
{
  /* 1. Trigger after TOK_THINK_CLOSE with ban_stops=true -> CFG literal "ok" */
  GrammarBuilder *b = gram_build_create();
  const int32_t r = gram_build_rule(b);
  GramElem ok_e[] = {gram_build_lit(b, "ok", 2)};
  assert(gram_build_add_alt(b, r, ok_e, 1));
  assert(gram_build_set_mode(b, GRAM_MODE_CFG, r));
  const int32_t trig[] = {TOK_THINK_CLOSE};
  assert(gram_build_set_trigger(b, GRAM_TRIG_AFTER_SEQ, trig, 1, true));
  assert(gram_build_add_stop(b, TOK_EOS));

  char err[OSMOS_ERR] = "";
  GrammarIr *ir = gram_build_finish(b, err);
  gram_build_destroy(b);
  assert(ir);

  GrammarState *st = grammar_state_create(ir, err);
  assert(st && !grammar_state_triggered(st));
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt), NULL);
  assert(!grammar_state_allows_token(st, vt, TOK_EOS)); /* banned during think */
  assert(grammar_state_accept(st, vt, TOK_MULTI_BASE + 2)); /* free thinking token "hello" */
  assert(!grammar_state_triggered(st));
  assert(grammar_state_accept(st, vt, TOK_THINK_CLOSE));
  assert(grammar_state_triggered(st));
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt), NULL);
  assert(grammar_state_allows_token(st, vt, (int32_t)'o'));
  assert(!grammar_state_allows_token(st, vt, (int32_t)'x'));
  assert(grammar_state_accept(st, vt, (int32_t)'o'));
  assert(grammar_state_accept(st, vt, (int32_t)'k'));
  assert(grammar_state_can_stop(st));
  grammar_state_destroy(st);
  grammar_ir_destroy(ir);

  /* 2. Completion-opened thinking via GRAM_UNTIL_TOK: (THINK_OPEN UNTIL(THINK_CLOSE))? "ok" */
  b = gram_build_create();
  const int32_t r2 = gram_build_rule(b);
  GramElem a1[] = {gram_elem_tok(TOK_THINK_OPEN), gram_elem_until_tok(TOK_THINK_CLOSE), gram_build_lit(b, "ok", 2)};
  GramElem a2[] = {gram_build_lit(b, "ok", 2)};
  assert(gram_build_add_alt(b, r2, a1, 3));
  assert(gram_build_add_alt(b, r2, a2, 1));
  assert(gram_build_set_mode(b, GRAM_MODE_CFG, r2));
  assert(gram_build_add_stop(b, TOK_EOS));
  ir = gram_build_finish(b, err);
  gram_build_destroy(b);
  assert(ir);

  st = grammar_state_create(ir, err);
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt), NULL);
  assert(grammar_state_allows_token(st, vt, TOK_THINK_OPEN));
  assert(grammar_state_allows_token(st, vt, (int32_t)'o'));
  assert(!grammar_state_allows_token(st, vt, TOK_EOS));
  assert(grammar_state_accept(st, vt, TOK_THINK_OPEN));
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt), NULL);
  assert(!grammar_state_allows_token(st, vt, TOK_EOS));
  assert(grammar_state_accept(st, vt, TOK_MULTI_BASE + 2)); /* anything inside think */
  assert(grammar_state_accept(st, vt, TOK_THINK_CLOSE));
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt), NULL);
  assert(grammar_state_accept(st, vt, (int32_t)'o'));
  assert(grammar_state_accept(st, vt, (int32_t)'k'));
  assert(grammar_state_can_stop(st));
  grammar_state_destroy(st);
  grammar_ir_destroy(ir);

  /* 3. GRAM_MODE_BAN (tool_choice: "none"): ban TOK_TOOL_OPEN + forbid "<function=" across split tokens! */
  b = gram_build_create();
  assert(gram_build_set_mode(b, GRAM_MODE_BAN, 0));
  assert(gram_build_add_ban(b, TOK_TOOL_OPEN));
  assert(gram_build_add_forbid(b, "<function=", 10) >= 0);
  assert(gram_build_set_trigger(b, GRAM_TRIG_AFTER_SEQ, trig, 1, false));
  ir = gram_build_finish(b, err);
  gram_build_destroy(b);
  assert(ir);

  GramMaskCache *cache = gram_mask_cache_create(vocab_trie_vocab(vt), 8);
  st = grammar_state_create(ir, err);
  /* Before trigger: completely unconstrained */
  bool uncon = false;
  uint32_t mask_buf[64] = {0};
  assert(grammar_state_mask(st, vt, vocab_trie_vocab(vt), mask_buf, &uncon, NULL, cache));
  assert(uncon);
  assert(grammar_state_accept(st, vt, TOK_THINK_CLOSE));

  /* After trigger: TOK_TOOL_OPEN and "<function=" blocked, "<fun" allowed, then "ction=" blocked! */
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt), cache);
  assert(!grammar_state_allows_token(st, vt, TOK_TOOL_OPEN));
  assert(!grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 22)); /* <function= */
  assert(grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 23));  /* <fun */
  assert(grammar_state_allows_token(st, vt, TOK_EOS));
  assert(grammar_state_accept(st, vt, TOK_MULTI_BASE + 23)); /* <fun */
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt), cache);
  assert(!grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 24)); /* ction= completes <function=! */
  assert(grammar_state_accept(st, vt, (int32_t)' '));               /* resets KMP */
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt), cache);
  assert(grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 24)); /* ction= now fine */

  grammar_state_destroy(st);
  gram_mask_cache_destroy(cache);
  grammar_ir_destroy(ir);
}

/* root ::= lead run, lead ::= "" | "a" | "aa", run ::= a{2,3}: after "aa" one alternative of run stands at three counts,
   each a parse of its own */
static void test_span_counts(void)
{
  GrammarBuilder *b = gram_build_create();
  const int32_t root = gram_build_rule(b), lead = gram_build_rule(b), run = gram_build_rule(b);
  GramByteClass a;
  gram_class_clear(&a), gram_class_set(&a, 'a');
  const GramSpan sp = {.cls = (uint32_t)gram_build_add_class(b, &a), .forbid = -1, .min = 2, .max = 3};
  const GramElem one = gram_build_lit(b, "a", 1), two = gram_build_lit(b, "aa", 2);
  const GramElem span = gram_elem_span(gram_build_add_span(b, &sp)), both[2] = {gram_elem_rule(lead), gram_elem_rule(run)};
  assert(gram_build_add_alt(b, root, both, 2) && gram_build_add_alt(b, lead, NULL, 0));
  assert(gram_build_add_alt(b, lead, &one, 1) && gram_build_add_alt(b, lead, &two, 1));
  assert(gram_build_add_alt(b, run, &span, 1) && gram_build_set_mode(b, GRAM_MODE_CFG, root));
  char err[OSMOS_ERR] = "";
  GrammarIr *ir = gram_build_finish(b, err);
  gram_build_destroy(b);
  assert(ir);
  /* and over the wire */
  size_t n = 0;
  char *wire = grammar_ir_encode_b64(ir, &n, err);
  GrammarIr *back = wire ? grammar_ir_decode_b64(wire, n, 0, err) : NULL;
  assert(back && grammar_ir_hash(back) == grammar_ir_hash(ir));
  for (size_t k = 0; k <= 6; k++)
  {
    GrammarState *st = grammar_state_create(back, err);
    const bool ok = grammar_state_accept_bytes(st, "aaaaaa", k) && grammar_state_can_stop(st);
    assert(ok == (k >= 2 && k <= 5));
    grammar_state_destroy(st);
  }
  free(wire), grammar_ir_destroy(back), grammar_ir_destroy(ir);
}

static void test_tco_long_list_and_validation(const VocabTrie *vt)
{
  /* 1. Right-recursive list of 500 items (exceeds GRAM_MAX_DEPTH=128 without TCO!) */
  GrammarBuilder *b = gram_build_create();
  const int32_t r_root = gram_build_rule(b);
  const int32_t r_tail = gram_build_rule(b);
  GramElem root_e[] = {gram_build_lit(b, "[", 1), gram_build_lit(b, "1", 1), gram_elem_rule(r_tail),
                       gram_build_lit(b, "]", 1)};
  GramElem tail_more[] = {gram_build_lit(b, ",", 1), gram_build_lit(b, "1", 1), gram_elem_rule(r_tail)};
  assert(gram_build_add_alt(b, r_root, root_e, 4));
  assert(gram_build_add_alt(b, r_tail, NULL, 0));
  assert(gram_build_add_alt(b, r_tail, tail_more, 3));
  assert(gram_build_set_mode(b, GRAM_MODE_CFG, r_root));
  assert(gram_build_add_stop(b, TOK_EOS));

  char err[OSMOS_ERR] = "";
  GrammarIr *ir = gram_build_finish(b, err);
  gram_build_destroy(b);
  assert(ir && !err[0]);

  GrammarState *st = grammar_state_create(ir, err);
  assert(grammar_state_accept_bytes(st, "[1", 2));
  for (int i = 0; i < 500; i++)
    assert(grammar_state_accept_bytes(st, ",1", 2));
  assert(grammar_state_accept_bytes(st, "]", 1));
  assert(grammar_state_can_stop(st));
  grammar_state_destroy(st);
  grammar_ir_destroy(ir);

  /* 2. Direct & indirect left recursion MUST be rejected by validator! */
  b = gram_build_create();
  const int32_t ra = gram_build_rule(b);
  const int32_t rb = gram_build_rule(b);
  const int32_t rc = gram_build_rule(b);
  /* rc is nullable */
  assert(gram_build_add_alt(b, rc, NULL, 0));
  /* ra ::= rc rb; rb ::= ra | "x" -> indirect left recursion through nullable rc! */
  GramElem a_e[] = {gram_elem_rule(rc), gram_elem_rule(rb)};
  GramElem b_e1[] = {gram_elem_rule(ra)};
  GramElem b_e2[] = {gram_build_lit(b, "x", 1)};
  assert(gram_build_add_alt(b, ra, a_e, 2));
  assert(gram_build_add_alt(b, rb, b_e1, 1));
  assert(gram_build_add_alt(b, rb, b_e2, 1));
  assert(gram_build_set_mode(b, GRAM_MODE_CFG, ra));
  assert(gram_build_finish(b, err) == NULL);
  assert(strstr(err, "cycle") != NULL);
  gram_build_destroy(b);

  /* 3. Malformed binary & base64 decode refusal */
  assert(grammar_ir_decode((const uint8_t *)"BAD!", 4, vocab_trie_vocab(vt), err) == NULL);
  assert(grammar_ir_decode_b64("not!valid", 9, vocab_trie_vocab(vt), err) == NULL);
  assert(grammar_ir_decode_b64("AAAA====", 8, vocab_trie_vocab(vt), err) == NULL);
  assert(grammar_ir_decode_b64("AB==", 4, vocab_trie_vocab(vt), err) == NULL); /* non-zero padding bits */
}

int main(void)
{
  VocabTrie *vt = make_test_vocab();
  test_json_string_and_utf8_splits(vt);
  test_forbid_star_xml_body(vt);
  test_trigger_and_until_tok_and_ban_mode(vt);
  test_span_counts();
  test_tco_long_list_and_validation(vt);
  vocab_trie_destroy(vt);
  printf("test_grammar: OK\n");
  return 0;
}
