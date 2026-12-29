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
  /* Before trigger: ban_tokens (TOK_TOOL_OPEN) already blocked during thinking, forbid_strs inactive, EOS allowed */
  bool uncon = false;
  uint32_t mask_buf[64] = {0};
  assert(grammar_state_mask(st, vt, vocab_trie_vocab(vt), mask_buf, &uncon, NULL, cache));
  assert(!uncon);
  assert(!grammar_state_allows_token(st, vt, TOK_TOOL_OPEN));
  assert(grammar_state_allows_token(st, vt, TOK_MULTI_BASE + 22)); /* <function= allowed during thinking */
  assert(grammar_state_allows_token(st, vt, TOK_EOS));
  assert_mask_matches_oracle(st, vt, vocab_trie_vocab(vt), cache);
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

static void test_hardening_edges(void)
{
  char err[OSMOS_ERR] = "";

  /* 1. vocab_trie_create_raw refuses oversized normal piece (> TOKENIZER_PIECE_MAX) without stack OOB */
  char *big = malloc(TOKENIZER_PIECE_MAX + 32u);
  assert(big);
  memset(big, 'a', TOKENIZER_PIECE_MAX + 31u);
  big[TOKENIZER_PIECE_MAX + 31u] = '\0';
  const char *pieces[2] = {"a", big};
  const uint16_t lens[2] = {1u, (uint16_t)(TOKENIZER_PIECE_MAX + 1u)};
  const uint8_t spec[2] = {0, 0};
  assert(vocab_trie_create_raw(2, pieces, lens, spec, err) == NULL);
  assert(strstr(err, "exceeds") != NULL);
  free(big);

  /* 2. grammar_ir_validate rejects > GRAM_MAX_STACKS open choices at root */
  GrammarBuilder *b = gram_build_create();
  assert(b);
  const int32_t root = gram_build_rule(b);
  for (uint32_t i = 0; i < GRAM_MAX_STACKS + 1u; i++)
  {
    char lit[16];
    snprintf(lit, sizeof lit, "c%u", i);
    GRAM_ALT(b, root, gram_build_text(b, lit));
  }
  assert(gram_build_set_mode(b, GRAM_MODE_CFG, root));
  assert(gram_build_finish(b, err) == NULL);
  assert(strstr(err, "choices open") != NULL);
  gram_build_destroy(b);

  /* 3. grammar_ir_validate rejects GRAM_CLASS_JSON_ESC on GRAM_UTF8_STAR and GRAM_UTF8_CHAR */
  for (int k = 0; k < 2; k++)
  {
    b = gram_build_create();
    assert(b);
    const int32_t r = gram_build_rule(b);
    GramByteClass c = gram_text_any();
    gram_class_set(&c, GRAM_CLASS_JSON_ESC);
    const int32_t cid = gram_build_add_class(b, &c);
    GRAM_ALT(b, r, k ? gram_elem_utf8_char(cid) : gram_elem_utf8_star(cid));
    assert(gram_build_set_mode(b, GRAM_MODE_CFG, r));
    assert(gram_build_finish(b, err) == NULL);
    assert(strstr(err, "spans only") != NULL);
    gram_build_destroy(b);
  }

  /* 4. gram_build_finish rejects CFG mode with unset root_rule */
  b = gram_build_create();
  assert(b);
  (void)gram_build_rule(b);
  assert(gram_build_finish(b, err) == NULL);
  assert(strstr(err, "root rule") != NULL);
  gram_build_destroy(b);

  /* 5. GramDfa / runtime stack overflow: exact 256 stacks ("ax") vs 257 overflowed stacks ("bx") whose first 256
     stacks are bit-for-bit identical (static open <= 17 everywhere, overflows at runtime on "bx") */
  b = gram_build_create();
  assert(b);
  const int32_t r0 = gram_build_rule(b);
  const int32_t r16_tail = gram_build_rule(b);
  const int32_t r16_mid = gram_build_rule(b);
  const int32_t r17_mid = gram_build_rule(b);
  const int32_t extra_leaf = gram_build_rule(b);
  GRAM_ALT(b, extra_leaf, gram_build_text(b, "y"));
  for (uint32_t i = 0; i < 16u; i++)
  {
    const int32_t leaf = gram_build_rule(b);
    GRAM_ALT(b, leaf, gram_build_text(b, "y"));
    GRAM_ALT(b, r16_tail, gram_elem_rule(leaf));
  }
  for (uint32_t i = 0; i < 16u; i++)
  {
    const int32_t w = gram_build_rule(b);
    GRAM_ALT(b, w, gram_build_text(b, "x"), gram_elem_rule(r16_tail), gram_build_text(b, "z"));
    GRAM_ALT(b, r16_mid, gram_elem_rule(w));
    GRAM_ALT(b, r17_mid, gram_elem_rule(w));
  }
  /* 17th branch on r17_mid adds 1 more stack after "x" -> 16*16 + 1 = 257 stacks (overflowed!) */
  const int32_t w17 = gram_build_rule(b);
  GRAM_ALT(b, w17, gram_build_text(b, "x"), gram_elem_rule(extra_leaf), gram_build_text(b, "z"));
  GRAM_ALT(b, r17_mid, gram_elem_rule(w17));
  GRAM_ALT(b, r0, gram_build_text(b, "a"), gram_elem_rule(r16_mid));
  GRAM_ALT(b, r0, gram_build_text(b, "b"), gram_elem_rule(r17_mid));
  assert(gram_build_set_mode(b, GRAM_MODE_CFG, r0));
  assert(gram_build_add_stop(b, 0));
  GrammarIr *ir = gram_build_finish(b, err);
  gram_build_destroy(b);
  assert(ir);

  const char *vp[] = {"<eos>", "a", "b", "x", "y", "z", "ax", "bx"};
  const uint16_t vl[] = {5, 1, 1, 1, 1, 1, 2, 2};
  const uint8_t vs[] = {1, 0, 0, 0, 0, 0, 0, 0};
  VocabTrie *vt = vocab_trie_create_raw(8, vp, vl, vs, err);
  assert(vt);
  GrammarState *st = grammar_state_create(ir, err);
  assert(st);
  /* "a" -> "x" produces 256 exact stacks (not overflowed): must allow "y" -> "z" and stop */
  assert(grammar_state_accept(st, vt, 1));
  assert(grammar_state_allows_token(st, vt, 3));
  assert(grammar_state_accept(st, vt, 3));
  assert(grammar_state_allows_token(st, vt, 4));
  assert(grammar_state_accept(st, vt, 4));
  assert(grammar_state_accept(st, vt, 5));
  assert(grammar_state_can_stop(st));
  /* "b" -> "x" produces 257 stacks (overflowed, same first 256): BOTH accept/allows_token and DFA mask fail closed */
  assert(grammar_state_reset(st));
  assert(grammar_state_accept(st, vt, 2));
  assert(!grammar_state_allows_token(st, vt, 3));
  assert(!grammar_state_accept_bytes(st, "x", 1));
  assert(grammar_state_reset(st));
  assert(grammar_state_accept(st, vt, 2));
  uint32_t mask[1] = {0}, n_ok = 0;
  /* mask steps into 'x' -> hits GRAM_DFA_OVERFLOW (never collides with cached 256-stack DFA state!) */
  assert(!grammar_state_mask(st, vt, 8, mask, NULL, &n_ok, NULL));
  grammar_state_destroy(st), vocab_trie_destroy(vt), grammar_ir_destroy(ir);

  /* 6. Real non-tail GRAM_MAX_DEPTH overflow fails closed (never silently drops stacks and deadlocks) */
  b = gram_build_create();
  assert(b);
  const int32_t leaf_r = gram_build_rule(b);
  GRAM_ALT(b, leaf_r, gram_build_text(b, "a"));
  int32_t cur = leaf_r;
  /* Non-tail wrappers W ::= "(" cur ")" actually push GRAM_MAX_DEPTH + 1 frames */
  for (uint32_t d = 0; d < GRAM_MAX_DEPTH; d++)
  {
    const int32_t w = gram_build_rule(b);
    GRAM_ALT(b, w, gram_build_text(b, "("), gram_elem_rule(cur), gram_build_text(b, ")"));
    cur = w;
  }
  assert(gram_build_set_mode(b, GRAM_MODE_CFG, cur));
  assert(gram_build_add_stop(b, 0));
  ir = gram_build_finish(b, err);
  gram_build_destroy(b);
  assert(ir);
  const char *dp[] = {"<eos>", "(", ")", "a"};
  const uint16_t dl[] = {5, 1, 1, 1};
  const uint8_t ds[] = {1, 0, 0, 0};
  vt = vocab_trie_create_raw(4, dp, dl, ds, err);
  assert(vt);
  st = grammar_state_create(ir, err);
  assert(st);
  /* Consume GRAM_MAX_DEPTH - 1 '(' tokens (depth reaches GRAM_MAX_DEPTH); next '(' tries depth GRAM_MAX_DEPTH+1 -> fail closed */
  for (uint32_t d = 0; d + 1u < GRAM_MAX_DEPTH; d++)
    assert(grammar_state_accept(st, vt, 1));
  assert(!grammar_state_allows_token(st, vt, 1));
  assert(!grammar_state_accept(st, vt, 1));
  {
    uint32_t m_ovf[1] = {0}, n_ovf = 0;
    assert(!grammar_state_mask(st, vt, 4, m_ovf, NULL, &n_ovf, NULL));
  }
  grammar_state_destroy(st), vocab_trie_destroy(vt), grammar_ir_destroy(ir);

  /* 7. GramMaskCache must never poison across distinct VocabTries of the same vocab size */
  {
    b = gram_build_create();
    const int32_t r = gram_build_rule(b);
    GRAM_ALT(b, r, gram_build_text(b, "a"));
    assert(gram_build_set_mode(b, GRAM_MODE_CFG, r) && gram_build_add_stop(b, 0));
    ir = gram_build_finish(b, err);
    gram_build_destroy(b);
    assert(ir);
    const char *p1[] = {"<eos>", "a", "b"}, *p2[] = {"<eos>", "b", "a"};
    const uint16_t l1[] = {5, 1, 1};
    const uint8_t s1[] = {1, 0, 0};
    VocabTrie *vt1 = vocab_trie_create_raw(3, p1, l1, s1, err);
    VocabTrie *vt2 = vocab_trie_create_raw(3, p2, l1, s1, err);
    GramMaskCache *cache = gram_mask_cache_create(3, 8);
    st = grammar_state_create(ir, err);
    assert(vt1 && vt2 && cache && st);
    uint32_t m1[1] = {0}, m2[1] = {0}, n1 = 0, n2 = 0;
    assert(grammar_state_mask(st, vt1, 3, m1, NULL, &n1, cache) && n1 == 1 && (m1[0] == (1u << 1)));
    assert(grammar_state_mask(st, vt2, 3, m2, NULL, &n2, cache) && n2 == 1 && (m2[0] == (1u << 2)));
    grammar_state_destroy(st), gram_mask_cache_destroy(cache), vocab_trie_destroy(vt1), vocab_trie_destroy(vt2),
        grammar_ir_destroy(ir);
  }

  /* 8. fast_kind UTF8_STAR alongside a sibling that overflows GRAM_MAX_STACKS must fail closed (mask == allows_token) */
  {
    b = gram_build_create();
    const int32_t root = gram_build_rule(b), fan = gram_build_rule(b);
    const GramByteClass all = gram_text_any();
    const int32_t cls_all = gram_build_add_class(b, &all);
    for (uint32_t i = 0; i < GRAM_MAX_STACKS; i++)
    {
      const int32_t leaf = gram_build_rule(b);
      GRAM_ALT(b, leaf, gram_build_text(b, "z"));
      GRAM_ALT(b, fan, gram_elem_rule(leaf));
    }
    GRAM_ALT(b, root, gram_elem_utf8_star(cls_all), gram_build_text(b, "!"));
    GRAM_ALT(b, root, gram_build_text(b, "a"), gram_elem_rule(fan));
    assert(gram_build_set_mode(b, GRAM_MODE_CFG, root) && gram_build_add_stop(b, 0));
    ir = gram_build_finish(b, err);
    gram_build_destroy(b);
    assert(ir);
    const char *fp[] = {"<eos>", "a", "b", "!"};
    const uint16_t fl[] = {5, 1, 1, 1};
    const uint8_t fs[] = {1, 0, 0, 0};
    vt = vocab_trie_create_raw(4, fp, fl, fs, err);
    st = grammar_state_create(ir, err);
    assert(vt && st);
    /* Stepping 'a' produces 1 (utf8_star) + 256 (fan) = 257 stacks -> overflow! Both allows_token & mask must fail closed */
    assert(!grammar_state_allows_token(st, vt, 1));
    assert(!grammar_state_accept(st, vt, 1));
    uint32_t fm[1] = {0}, fn = 0;
    assert(!grammar_state_mask(st, vt, 4, fm, NULL, &fn, NULL));
    grammar_state_destroy(st), vocab_trie_destroy(vt), grammar_ir_destroy(ir);
  }

  /* 9. ban_tokens[] enforced during !triggered AND GRAM_UNTIL_TOK (while allowing trigger & until_tok target) */
  {
    const char *bp[] = {"<eos>", "</think>", "<bad>", "ok", "x"};
    const uint16_t bl[] = {5, 8, 5, 2, 1};
    const uint8_t bs[] = {1, 1, 1, 0, 0};
    vt = vocab_trie_create_raw(5, bp, bl, bs, err);
    assert(vt);
    /* 9a: !triggered bans <bad> (2), allows </think> (1) even if 1 is also in ban_tokens */
    b = gram_build_create();
    const int32_t r = gram_build_rule(b);
    GRAM_ALT(b, r, gram_build_text(b, "ok"));
    const int32_t trig[1] = {1};
    assert(gram_build_set_mode(b, GRAM_MODE_CFG, r));
    assert(gram_build_add_stop(b, 0) && gram_build_add_ban(b, 2) && gram_build_add_ban(b, 1));
    assert(gram_build_set_trigger(b, GRAM_TRIG_AFTER_SEQ, trig, 1, true));
    ir = gram_build_finish(b, err);
    gram_build_destroy(b);
    assert(ir);
    st = grammar_state_create(ir, err);
    assert(st);
    assert_mask_matches_oracle(st, vt, 5, NULL);
    assert(!grammar_state_allows_token(st, vt, 2));
    assert(!grammar_state_accept(st, vt, 2));
    assert(grammar_state_allows_token(st, vt, 1));
    assert(grammar_state_accept(st, vt, 1));
    assert(grammar_state_triggered(st));
    assert_mask_matches_oracle(st, vt, 5, NULL);
    grammar_state_destroy(st), grammar_ir_destroy(ir);

    /* 9b: GRAM_UNTIL_TOK(1) bans <bad> (2), still allows 1 to terminate until_tok */
    b = gram_build_create();
    const int32_t r2 = gram_build_rule(b);
    GRAM_ALT(b, r2, gram_elem_until_tok(1), gram_build_text(b, "ok"));
    assert(gram_build_set_mode(b, GRAM_MODE_CFG, r2));
    assert(gram_build_add_stop(b, 0) && gram_build_add_ban(b, 2) && gram_build_add_ban(b, 1));
    ir = gram_build_finish(b, err);
    gram_build_destroy(b);
    assert(ir);
    st = grammar_state_create(ir, err);
    assert(st);
    assert_mask_matches_oracle(st, vt, 5, NULL);
    assert(!grammar_state_allows_token(st, vt, 2));
    assert(!grammar_state_accept(st, vt, 2));
    assert(grammar_state_allows_token(st, vt, 1));
    assert(grammar_state_accept(st, vt, 1));
    assert(grammar_state_accept(st, vt, 3) && grammar_state_can_stop(st));
    grammar_state_destroy(st), grammar_ir_destroy(ir), vocab_trie_destroy(vt);
  }

  /* 10. GRAM_MODE_BAN must NOT reset ban_kmp on empty/special control tokens (prevents split-forbid smuggling) */
  {
    const char *kp[] = {"<eos>", "<ctrl>", "<tool_", "call>"};
    const uint16_t kl[] = {5, 0, 6, 5};
    const uint8_t ks[] = {1, 1, 0, 0};
    vt = vocab_trie_create_raw(4, kp, kl, ks, err);
    assert(vt);
    b = gram_build_create();
    assert(gram_build_set_mode(b, GRAM_MODE_BAN, 0));
    assert(gram_build_add_stop(b, 0));
    assert(gram_build_add_forbid(b, "<tool_call>", 11) >= 0);
    ir = gram_build_finish(b, err);
    gram_build_destroy(b);
    assert(ir);
    st = grammar_state_create(ir, err);
    assert(st);
    assert(grammar_state_accept(st, vt, 2)); /* "<tool_" */
    assert(grammar_state_accept(st, vt, 1)); /* zero-length control token */
    assert(!grammar_state_allows_token(st, vt, 3)); /* "call>" MUST still be blocked */
    assert(!grammar_state_accept(st, vt, 3));
    assert_mask_matches_oracle(st, vt, 4, NULL);
    grammar_state_destroy(st), grammar_ir_destroy(ir), vocab_trie_destroy(vt);
  }

  /* 11. Self-copy, NULL err in gram_build_finish, and validator checks */
  {
    b = gram_build_create();
    gram_build_fail(b, "forced failure");
    assert(gram_build_finish(b, NULL) == NULL); /* NULL err must not crash */
    gram_build_destroy(b);

    /* GRAM_UNTIL_TOK targeting a stop_token must be rejected */
    b = gram_build_create();
    const int32_t r = gram_build_rule(b);
    GRAM_ALT(b, r, gram_elem_until_tok(0));
    assert(gram_build_set_mode(b, GRAM_MODE_CFG, r) && gram_build_add_stop(b, 0));
    assert(gram_build_finish(b, err) == NULL && err[0]);
    gram_build_destroy(b);

    /* Self-copy preserves state cleanly */
    b = gram_build_create();
    const int32_t r2 = gram_build_rule(b);
    GRAM_ALT(b, r2, gram_build_text(b, "ab"));
    assert(gram_build_set_mode(b, GRAM_MODE_CFG, r2) && gram_build_add_stop(b, 0));
    ir = gram_build_finish(b, err);
    gram_build_destroy(b);
    assert(ir);
    st = grammar_state_create(ir, err);
    assert(st && grammar_state_accept_bytes(st, "a", 1));
    assert(grammar_state_copy(st, st));
    assert(grammar_state_accept_bytes(st, "b", 1) && grammar_state_can_stop(st));
    grammar_state_destroy(st), grammar_ir_destroy(ir);
  }

  /* 12. Wire IR decode refuses overlapping rules[].alt_off and alts[].elem_off */
  {
    b = gram_build_create();
    const int32_t r0 = gram_build_rule(b), r1 = gram_build_rule(b);
    GRAM_ALT(b, r0, gram_build_text(b, "a"));
    GRAM_ALT(b, r1, gram_build_text(b, "b"));
    assert(gram_build_set_mode(b, GRAM_MODE_CFG, r0) && gram_build_add_stop(b, 0));
    ir = gram_build_finish(b, err);
    gram_build_destroy(b);
    assert(ir);
    size_t raw_len = 0;
    uint8_t *raw = grammar_ir_encode(ir, &raw_len, err);
    grammar_ir_destroy(ir);
    assert(raw && raw_len > 88);
    /* Header(52) + stops(4) = 56: rules[0](56..63), rules[1](64..71), alts[0](72..79), alts[1](80..87) */
    assert(raw[64] == 1 && raw[68] == 1 && raw[80] == 1 && raw[84] == 1);
    raw[64] = 0; /* overlap rules[1].alt_off with rules[0] */
    assert(grammar_ir_decode(raw, raw_len, 16, err) == NULL && err[0]);
    raw[64] = 1;
    raw[80] = 0; /* overlap alts[1].elem_off with alts[0] */
    assert(grammar_ir_decode(raw, raw_len, 16, err) == NULL && err[0]);
    raw[80] = 1;
    ir = grammar_ir_decode(raw, raw_len, 16, err);
    assert(ir != NULL);
    grammar_ir_destroy(ir), free(raw);
  }

  /* 13. GRAM_TOK + byte sibling merge overflow AND GRAM_UNTIL_TOK + byte sibling merge overflow fail closed */
  {
    const char *mp[] = {"<eos>", "a", "<end>", "z"};
    const uint16_t ml[] = {5, 1, 5, 1};
    const uint8_t ms[] = {1, 0, 1, 0};
    vt = vocab_trie_create_raw(4, mp, ml, ms, err);
    assert(vt);

    /* 13a: GRAM_TOK(1) alongside byte "a" -> 256-way fan overflows GRAM_MAX_STACKS on token 1 ("a") */
    b = gram_build_create();
    const int32_t root = gram_build_rule(b), fan = gram_build_rule(b);
    for (uint32_t i = 0; i < GRAM_MAX_STACKS; i++)
    {
      const int32_t leaf = gram_build_rule(b);
      GRAM_ALT(b, leaf, gram_build_text(b, "z"));
      GRAM_ALT(b, fan, gram_elem_rule(leaf));
    }
    GRAM_ALT(b, root, gram_elem_tok(1), gram_build_text(b, "z"));
    GRAM_ALT(b, root, gram_build_text(b, "a"), gram_elem_rule(fan));
    assert(gram_build_set_mode(b, GRAM_MODE_CFG, root) && gram_build_add_stop(b, 0));
    ir = gram_build_finish(b, err);
    gram_build_destroy(b);
    assert(ir);
    st = grammar_state_create(ir, err);
    assert(st);
    assert(!grammar_state_allows_token(st, vt, 1));
    assert(!grammar_state_accept(st, vt, 1));
    uint32_t om[1] = {0}, on = 0;
    assert(!grammar_state_mask(st, vt, 4, om, NULL, &on, NULL));
    grammar_state_destroy(st), grammar_ir_destroy(ir);

    /* 13b: GRAM_UNTIL_TOK(2) alongside byte "a" -> 256-way fan overflows GRAM_MAX_STACKS on token 1 ("a") */
    b = gram_build_create();
    const int32_t root2 = gram_build_rule(b), fan2 = gram_build_rule(b);
    for (uint32_t i = 0; i < GRAM_MAX_STACKS; i++)
    {
      const int32_t leaf = gram_build_rule(b);
      GRAM_ALT(b, leaf, gram_build_text(b, "z"));
      GRAM_ALT(b, fan2, gram_elem_rule(leaf));
    }
    GRAM_ALT(b, root2, gram_elem_until_tok(2), gram_build_text(b, "z"));
    GRAM_ALT(b, root2, gram_build_text(b, "a"), gram_elem_rule(fan2));
    assert(gram_build_set_mode(b, GRAM_MODE_CFG, root2) && gram_build_add_stop(b, 0));
    ir = gram_build_finish(b, err);
    gram_build_destroy(b);
    assert(ir);
    st = grammar_state_create(ir, err);
    assert(st);
    assert(!grammar_state_allows_token(st, vt, 1));
    assert(!grammar_state_accept(st, vt, 1));
    assert(!grammar_state_mask(st, vt, 4, om, NULL, &on, NULL));
    grammar_state_destroy(st), grammar_ir_destroy(ir), vocab_trie_destroy(vt);
  }

  /* 14. GRAM_UNTIL_TOK + can_stop + stop_token also in ban_tokens[] keeps stop_token allowed (mask == oracle) */
  {
    const char *up[] = {"<eos>", "<end>", "<bad>", "ok"};
    const uint16_t ul[] = {5, 5, 5, 2};
    const uint8_t us[] = {1, 1, 1, 0};
    vt = vocab_trie_create_raw(4, up, ul, us, err);
    assert(vt);
    b = gram_build_create();
    const int32_t r = gram_build_rule(b);
    GRAM_ALT(b, r, gram_elem_until_tok(1), gram_build_text(b, "ok"));
    assert(gram_build_add_alt(b, r, NULL, 0));
    assert(gram_build_set_mode(b, GRAM_MODE_CFG, r));
    assert(gram_build_add_stop(b, 0) && gram_build_add_ban(b, 0) && gram_build_add_ban(b, 2));
    ir = gram_build_finish(b, err);
    gram_build_destroy(b);
    assert(ir);
    st = grammar_state_create(ir, err);
    assert(st);
    assert(grammar_state_can_stop(st) && grammar_state_allows_token(st, vt, 0) && !grammar_state_allows_token(st, vt, 2));
    assert_mask_matches_oracle(st, vt, 4, NULL);
    grammar_state_destroy(st), grammar_ir_destroy(ir), vocab_trie_destroy(vt);
  }

  /* 15. Two simultaneous GRAM_SPAN exits whose combined stack expansion overflows GRAM_MAX_STACKS fail closed */
  {
    const char *sp[] = {"<eos>", "a", "z"};
    const uint16_t sl[] = {5, 1, 1};
    const uint8_t ss[] = {1, 0, 0};
    vt = vocab_trie_create_raw(3, sp, sl, ss, err);
    assert(vt);
    b = gram_build_create();
    const int32_t root = gram_build_rule(b), f1 = gram_build_rule(b), f2 = gram_build_rule(b);
    const GramByteClass all = gram_text_any();
    const int32_t cls_all = gram_build_add_class(b, &all);
    for (uint32_t i = 0; i < 150; i++)
    {
      const int32_t l1 = gram_build_rule(b), l2 = gram_build_rule(b);
      GRAM_ALT(b, l1, gram_build_text(b, "z"));
      GRAM_ALT(b, l2, gram_build_text(b, "z"));
      GRAM_ALT(b, f1, gram_elem_rule(l1));
      GRAM_ALT(b, f2, gram_elem_rule(l2));
    }
    const GramSpan sp_def = {.cls = (uint32_t)cls_all, .forbid = -1, .min = 1, .max = 1};
    const GramElem sp1 = gram_elem_span(gram_build_add_span(b, &sp_def));
    const GramElem sp2 = gram_elem_span(gram_build_add_span(b, &sp_def));
    GRAM_ALT(b, root, sp1, gram_elem_rule(f1));
    GRAM_ALT(b, root, sp2, gram_elem_rule(f2));
    assert(gram_build_set_mode(b, GRAM_MODE_CFG, root) && gram_build_add_stop(b, 0));
    ir = gram_build_finish(b, err);
    gram_build_destroy(b);
    assert(ir);
    st = grammar_state_create(ir, err);
    assert(st);
    assert(!grammar_state_allows_token(st, vt, 1));
    uint32_t sm[1] = {0}, sn = 0;
    assert(!grammar_state_mask(st, vt, 3, sm, NULL, &sn, NULL));
    grammar_state_destroy(st), grammar_ir_destroy(ir), vocab_trie_destroy(vt);
  }

  /* 16. GRAM_TRIG_AFTER_SEQ rejects root depth > GRAM_MAX_DEPTH upfront at grammar_state_create */
  {
    b = gram_build_create();
    int32_t prev = gram_build_rule(b);
    GRAM_ALT(b, prev, gram_build_text(b, "a"));
    for (uint32_t d = 0; d < GRAM_MAX_DEPTH + 2u; d++)
    {
      const int32_t cur = gram_build_rule(b);
      GRAM_ALT(b, cur, gram_elem_rule(prev), gram_build_text(b, "x"));
      prev = cur;
    }
    const int32_t trig[1] = {1};
    assert(gram_build_set_mode(b, GRAM_MODE_CFG, prev) && gram_build_add_stop(b, 0));
    assert(gram_build_set_trigger(b, GRAM_TRIG_AFTER_SEQ, trig, 1, true));
    ir = gram_build_finish(b, err);
    gram_build_destroy(b);
    assert(ir);
    assert(grammar_state_create(ir, err) == NULL && err[0]);
    grammar_ir_destroy(ir);
  }
}

int main(void)
{
  VocabTrie *vt = make_test_vocab();
  test_json_string_and_utf8_splits(vt);
  test_forbid_star_xml_body(vt);
  test_trigger_and_until_tok_and_ban_mode(vt);
  test_span_counts();
  test_tco_long_list_and_validation(vt);
  test_hardening_edges();
  vocab_trie_destroy(vt);
  printf("test_grammar: OK\n");
  return 0;
}
