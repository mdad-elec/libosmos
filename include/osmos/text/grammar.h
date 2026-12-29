#ifndef OSMOS_TEXT_GRAMMAR_H
#define OSMOS_TEXT_GRAMMAR_H
/*
 * Pure-C byte-level CFG grammar engine, deterministic binary/base64 IR, and compressed VocabTrie
 * for 0-ULP deterministic constrained decoding across all tokenizers and dialects.
 */
#include "osmos/err.h"
#include "osmos/text/tokenizer.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Hard DoS bounds enforced on both compile/build and wire IR decode */
#define GRAM_MAX_RULES      8192u
#define GRAM_MAX_ALTS       16384u
#define GRAM_MAX_ELEMS      65536u
#define GRAM_MAX_BYTES      65536u
#define GRAM_MAX_CLASSES    1024u
#define GRAM_MAX_FORBIDS    32u
#define GRAM_MAX_SPANS      1024u
#define GRAM_MAX_FORBID_LEN 128u
#define GRAM_MAX_STOPS      16u
#define GRAM_MAX_BANS       64u
#define GRAM_MAX_TRIG_SEQS  4u
#define GRAM_MAX_IR_BYTES   (768u << 10)
#define GRAM_MAX_STACKS     256u
#define GRAM_MAX_DEPTH      128u
#define GRAM_SPAN_UNBOUNDED 0xFFFFu /* a span's max: none (counts are uint16_t) */

typedef enum GramMode
{
  GRAM_MODE_CFG = 0, /* exact byte-level CFG starting at root_rule; stop_tokens allowed iff accepting */
  GRAM_MODE_BAN = 1, /* free generation banning ban_tokens[] and forbid_strs[] (tool_choice: "none") */
} GramMode;

typedef enum GramTrigKind
{
  GRAM_TRIG_IMMEDIATE = 0, /* constraint active immediately from token 0 */
  GRAM_TRIG_AFTER_SEQ = 1, /* wait until exact token sequence trig_toks[0..n_trig) is accepted */
} GramTrigKind;

typedef enum GramElemKind
{
  GRAM_LIT = 0,         /* exact byte sequence byte_pool[a .. a+b), b >= 1 */
  GRAM_BYTE_CLASS = 1,  /* single byte b matching classes[a] (bits 0..255) */
  GRAM_RULE = 2,        /* nonterminal reference rules[a] */
  GRAM_TOK = 3,         /* exact token ID (int32_t)a */
  GRAM_UTF8_STAR = 4,   /* (valid UTF-8 codepoint allowed by classes[a])* : bits 0..127 = ASCII, bit 128 = non-ASCII */
  GRAM_UTF8_CHAR = 5,   /* single valid UTF-8 codepoint allowed by classes[a] (bits 0..127 = ASCII, bit 128 = non-ASCII) */
  GRAM_FORBID_STAR = 6, /* (valid UTF-8 bytes never completing forbids[a])* */
  GRAM_UNTIL_TOK = 7,   /* any non-stop token != (int32_t)a, terminating when (int32_t)a is consumed */
  GRAM_SPAN = 8,        /* spans[a]: a counted run of characters */
} GramElemKind;

/* 256-bit byte/class bitmap: bit k is (bits[k >> 6] >> (k & 63)) & 1. a character class: bits 0..127 the ASCII
   characters, then these two */
#define GRAM_CLASS_NON_ASCII 128u
#define GRAM_CLASS_JSON_ESC  129u /* spans only: a JSON escape (\n, \u00e9) is one character */
typedef struct GramByteClass
{
  uint64_t bits[4];
} GramByteClass;

static inline void gram_class_clear(GramByteClass *c)
{
  c->bits[0] = c->bits[1] = c->bits[2] = c->bits[3] = 0;
}

static inline void gram_class_set(GramByteClass *c, unsigned byte)
{
  if (byte < 256u)
    c->bits[byte >> 6] |= UINT64_C(1) << (byte & 63u);
}

static inline void gram_class_clr(GramByteClass *c, unsigned byte)
{
  if (byte < 256u)
    c->bits[byte >> 6] &= ~(UINT64_C(1) << (byte & 63u));
}

static inline void gram_class_set_range(GramByteClass *c, unsigned lo, unsigned hi)
{
  for (unsigned b = lo; b <= hi && b < 256u; b++)
    gram_class_set(c, b);
}

static inline bool gram_class_has(const GramByteClass *c, unsigned byte)
{
  return byte < 256u && ((c->bits[byte >> 6] >> (byte & 63u)) & 1u) != 0;
}

GramByteClass gram_text_any(void); /* any character, as UTF-8 */

typedef struct GramElem
{
  uint8_t kind; /* GramElemKind */
  uint32_t a;   /* off / class_idx / rule_id / tok_id / forbid_idx */
  uint32_t b;   /* len for GRAM_LIT, else 0 */
} GramElem;

/* min..max characters of classes[cls], never completing forbids[forbid] (-1: none) */
typedef struct GramSpan
{
  uint32_t cls;
  int32_t forbid;
  uint32_t min, max;
} GramSpan;

typedef struct GrammarIr GrammarIr;
typedef struct GrammarBuilder GrammarBuilder;
typedef struct VocabTrie VocabTrie;
typedef struct GrammarState GrammarState;
typedef struct GramMaskCache GramMaskCache;

/* ---- IR Builder ---- */

/* the first failure is the builder's: every later call does nothing, and gram_build_finish says why. so an id need not be
   checked where it is made, only gram_build_ok before a recursion that ends on one */

GrammarBuilder *gram_build_create(void);
void gram_build_destroy(GrammarBuilder *b);

int32_t gram_build_rule(GrammarBuilder *b);
bool gram_build_set_mode(GrammarBuilder *b, GramMode mode, int32_t root_rule);
bool gram_build_set_trigger(GrammarBuilder *b, GramTrigKind kind, const int32_t *toks, uint32_t n_toks,
                            bool ban_stops);
bool gram_build_add_stop(GrammarBuilder *b, int32_t tok_id);
bool gram_build_add_ban(GrammarBuilder *b, int32_t tok_id);
int32_t gram_build_add_class(GrammarBuilder *b, const GramByteClass *cls);
int32_t gram_build_add_forbid(GrammarBuilder *b, const char *s, size_t len);
int32_t gram_build_add_span(GrammarBuilder *b, const GramSpan *span);

/* Append literal bytes to builder pool and return a GRAM_LIT element (b->failed set on OOM/cap) */
GramElem gram_build_lit(GrammarBuilder *b, const char *s, size_t len);
static inline GramElem gram_build_text(GrammarBuilder *b, const char *s) { return gram_build_lit(b, s, strlen(s)); }
static inline GramElem gram_elem_class(int32_t class_idx) { return (GramElem){GRAM_BYTE_CLASS, (uint32_t)class_idx, 0}; }
static inline GramElem gram_elem_rule(int32_t rule_id) { return (GramElem){GRAM_RULE, (uint32_t)rule_id, 0}; }
static inline GramElem gram_elem_tok(int32_t tok_id) { return (GramElem){GRAM_TOK, (uint32_t)tok_id, 0}; }
static inline GramElem gram_elem_utf8_star(int32_t class_idx)
{
  return (GramElem){GRAM_UTF8_STAR, (uint32_t)class_idx, 0};
}
static inline GramElem gram_elem_utf8_char(int32_t class_idx)
{
  return (GramElem){GRAM_UTF8_CHAR, (uint32_t)class_idx, 0};
}
static inline GramElem gram_elem_forbid_star(int32_t forbid_idx)
{
  return (GramElem){GRAM_FORBID_STAR, (uint32_t)forbid_idx, 0};
}
static inline GramElem gram_elem_until_tok(int32_t tok_id) { return (GramElem){GRAM_UNTIL_TOK, (uint32_t)tok_id, 0}; }

/* a rule of JSON whitespace, up to GRAM_WS_MAX of it: more is a model writing to its token limit */
#define GRAM_WS_MAX 64u
int32_t gram_build_ws(GrammarBuilder *b);
static inline GramElem gram_elem_span(int32_t span_idx) { return (GramElem){GRAM_SPAN, (uint32_t)span_idx, 0}; }

/* a new alternative of rule_id, empty, and an element added to its last one */
bool gram_build_alt(GrammarBuilder *b, int32_t rule_id);
bool gram_build_put(GrammarBuilder *b, int32_t rule_id, GramElem e);
bool gram_build_add_alt(GrammarBuilder *b, int32_t rule_id, const GramElem *elems, uint32_t n_elems);
/* rule_id ::= the elements written out */
#define GRAM_ALT(b, rule_id, ...)                                                                                      \
  gram_build_add_alt(b, rule_id, (const GramElem[]){__VA_ARGS__}, sizeof((const GramElem[]){__VA_ARGS__}) / sizeof(GramElem))
/* alternatives of a rule: the text s[0..len), then tail. shared prefixes are factored, so a set of n texts opens one
   parser stack a distinct next byte, not n */
typedef struct GramLitAlt
{
  const char *s;
  size_t len;
  const GramElem *tail;
  uint32_t n_tail;
} GramLitAlt;
bool gram_build_add_lit_alts(GrammarBuilder *b, int32_t rule_id, const GramLitAlt *alts, size_t n);

void gram_build_fail(GrammarBuilder *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
bool gram_build_ok(const GrammarBuilder *b);
/* what failed the builder ("" when nothing has) */
const char *gram_build_why(const GrammarBuilder *b);
/* a table of ids for a compiler that adds to b more than once, to make its common rules once (-1: not yet made) */
#define GRAM_BUILD_SLOTS 32
int32_t *gram_build_slots(GrammarBuilder *b);
/* whether an alternative of the rules from first on writes byte itself */
bool gram_build_writes(const GrammarBuilder *b, int32_t first_rule, uint8_t byte);

/* Finalize builder into an immutable validated GrammarIr (returns NULL with err on invalid/OOM/cycle) */
GrammarIr *gram_build_finish(GrammarBuilder *b, char err[OSMOS_ERR]);

/* ---- IR Lifecycle, Validation & Deterministic Serialization ---- */

void grammar_ir_destroy(GrammarIr *ir);
/* Validate IR against vocabulary size (pass vocab <= 0 to skip upper token-ID range check) */
bool grammar_ir_validate(const GrammarIr *ir, int32_t vocab, char err[OSMOS_ERR]);
uint64_t grammar_ir_hash(const GrammarIr *ir);

/* Binary encode/decode (caller frees returned buffer via free()) */
uint8_t *grammar_ir_encode(const GrammarIr *ir, size_t *out_len, char err[OSMOS_ERR]);
GrammarIr *grammar_ir_decode(const uint8_t *data, size_t len, int32_t vocab, char err[OSMOS_ERR]);

/* Single-line base64 encode/decode for osmos-serve GRAMMAR wire protocol (NUL-terminated string, caller frees) */
char *grammar_ir_encode_b64(const GrammarIr *ir, size_t *out_len, char err[OSMOS_ERR]);
GrammarIr *grammar_ir_decode_b64(const char *b64, size_t len, int32_t vocab, char err[OSMOS_ERR]);

/* ---- Compressed Vocabulary Byte-Trie ---- */

VocabTrie *vocab_trie_create(const Tokenizer *t, char err[OSMOS_ERR]);
/* Direct builder for unit tests: pieces[i] has length lens[i]; is_special[i] != 0 marks special/non-normal tokens */
VocabTrie *vocab_trie_create_raw(int32_t vocab, const char *const *pieces, const uint16_t *lens,
                                 const uint8_t *is_special, char err[OSMOS_ERR]);
void vocab_trie_destroy(VocabTrie *vt);
int32_t vocab_trie_vocab(const VocabTrie *vt);

/* ---- Per-Lane Reusable Bitmask Cache (optional, thread-local / single-owner) ---- */

GramMaskCache *gram_mask_cache_create(int32_t mask_vocab, uint32_t n_slots);
void gram_mask_cache_destroy(GramMaskCache *cache);

/* ---- Stateful Incremental Grammar Runner ---- */

/* ir must outlive the returned GrammarState */
GrammarState *grammar_state_create(const GrammarIr *ir, char err[OSMOS_ERR]);
GrammarState *grammar_state_clone(const GrammarState *src);
/* Copy src into dst without reallocating when dst has capacity (both must share or rebind ir) */
bool grammar_state_copy(GrammarState *dst, const GrammarState *src);
void grammar_state_destroy(GrammarState *st);

/* Reset state back to initial token-0 state */
bool grammar_state_reset(GrammarState *st);

/* True when the grammar is currently in an accepting state (stop_tokens are allowed) */
bool grammar_state_can_stop(const GrammarState *st);
/* True when the trigger has fired (active constraint phase) */
bool grammar_state_triggered(const GrammarState *st);

/* Compute allowed token bitmask of length (mask_vocab + 31) / 32 words.
 * Bits [vocab_trie_vocab(vt) .. mask_vocab) and unused tail bits are always 0.
 * If *out_unconstrained != NULL and no tokens are restricted (e.g. waiting for trigger with ban_stops=false),
 * sets *out_unconstrained = true (and still fills allow_mask with all valid vocab bits if allow_mask != NULL).
 * Returns false only on internal OOM/bounds error. */
bool grammar_state_mask(const GrammarState *st, const VocabTrie *vt, int32_t mask_vocab, uint32_t *allow_mask,
                        bool *out_unconstrained, uint32_t *out_n_allowed, GramMaskCache *cache);

/* Advance state by one token ID (returns false and leaves state UNCHANGED if token_id is disallowed) */
bool grammar_state_accept(GrammarState *st, const VocabTrie *vt, int32_t token_id);

/* Check whether token_id is allowed without mutating st (O(piece_len) fast check, no full mask needed) */
bool grammar_state_allows_token(const GrammarState *st, const VocabTrie *vt, int32_t token_id);

/* Convenience for tests: feed a raw UTF-8 byte buffer (non-special) into CFG/BAN state */
bool grammar_state_accept_bytes(GrammarState *st, const char *bytes, size_t len);

#endif
