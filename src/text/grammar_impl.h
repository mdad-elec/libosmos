/* Internal shared structures for src/text/grammar*.c */
#pragma once

#include "osmos/text/grammar.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Token / subtree character-category flags for exact fast-accept & subtree pruning */
enum
{
  TF_BADUTF8 = 1u << 0, /* token is NOT a non-empty sequence of complete valid RFC 3629 UTF-8 codepoints */
  TF_CTRL    = 1u << 1, /* contains byte 0x00..0x1F */
  TF_QUOTE   = 1u << 2, /* contains '"' (0x22) */
  TF_BSLASH  = 1u << 3, /* contains '\\' (0x5C) */
  TF_LT      = 1u << 4, /* contains '<' (0x3C) */
  TF_ANY     = 0x1Fu,
};

typedef struct GramRule
{
  uint32_t alt_off;
  uint32_t n_alts;
} GramRule;

typedef struct GramAlt
{
  uint32_t elem_off;
  uint32_t n_elems;
} GramAlt;

typedef struct GramForbid
{
  uint32_t off;
  uint32_t len;
  uint8_t fail[GRAM_MAX_FORBID_LEN]; /* precomputed KMP prefix function */
} GramForbid;

struct GrammarIr
{
  uint8_t mode;          /* GramMode */
  uint8_t trig_kind;     /* GramTrigKind */
  bool trig_ban_stops;
  uint32_t root_rule;

  uint32_t n_trig;
  int32_t trig_toks[GRAM_MAX_TRIG_SEQS];

  uint32_t n_stops;
  int32_t stop_tokens[GRAM_MAX_STOPS];

  uint32_t n_bans;
  int32_t ban_tokens[GRAM_MAX_BANS];

  uint32_t n_rules;
  GramRule *rules;

  uint32_t n_alts;
  GramAlt *alts;

  uint32_t n_elems;
  GramElem *elems;

  uint32_t n_bytes;
  uint8_t *bytes;

  uint32_t n_classes;
  GramByteClass *classes;

  uint32_t n_forbids;
  GramForbid *forbids;

  uint32_t n_spans;
  GramSpan *spans;

  uint64_t uid;       /* unique per-instance identity (never shared across distinct GrammarIr) */
  uint8_t digest[32]; /* deterministic SHA-256 identity of IR */
  uint64_t hash;      /* low 64 bits of digest (deterministic across processes) */
};

/* One frame in a CFG parser stack */
typedef struct GramFrame
{
  uint16_t rule;
  uint16_t alt;
  uint16_t elem;
  uint16_t sub;   /* GRAM_LIT: byte offset; GRAM_UTF8_*: utf8 state 0..7; GRAM_FORBID_STAR, GRAM_SPAN: (text<<8)|kmp */
  uint16_t count; /* GRAM_SPAN: characters taken (an unbounded one's up to its min) */
} GramFrame;

typedef struct GramStackSet
{
  uint16_t n_stacks;
  bool can_stop;
  bool overflowed; /* an alternative was dropped at a cap: the set is not exact, and nothing may be decided from it */
  uint64_t hash;
  uint32_t off[GRAM_MAX_STACKS + 1]; /* frame offsets in frames[]; off[n_stacks] == n_frames */
  GramFrame *frames;
  uint32_t cap_frames;
} GramStackSet;

struct GrammarState
{
  const GrammarIr *ir;
  bool triggered;
  uint8_t trig_pos; /* KMP/prefix progress matching ir->trig_toks */
  uint8_t ban_kmp[GRAM_MAX_FORBIDS];
  GramStackSet cur;
  GramStackSet scratch; /* reusable swap target for accept_token / accept_bytes */
};

/* Compressed Radix (Patricia) Trie over normal vocabulary tokens */
typedef struct TrieNode
{
  uint32_t edge_off;   /* offset into vt->edge_bytes */
  uint16_t edge_len;   /* length of incoming edge (0 for root) */
  uint8_t first_byte;  /* edge_bytes[edge_off] for non-root */
  uint8_t sub_flags;   /* OR of TF_* across all tokens in this subtree */
  uint32_t child_off;  /* start index in vt->nodes[] of children (sorted by first_byte) */
  uint16_t n_children; /* 0..256 */
  uint32_t term_off;   /* start index in vt->term_toks[] */
  uint16_t term_n;     /* number of tokens terminating at this node */
} TrieNode;

struct VocabTrie
{
  uint64_t uid; /* unique per-instance identity (prevents cross-VocabTrie cache poisoning) */
  int32_t vocab;
  uint32_t mask_words; /* (vocab + 31) / 32 */

  /* Per-token piece metadata for O(piece_len) single-token accept/allow */
  uint8_t *is_special;  /* 1 = special/unused (not in byte trie), 0 = normal */
  uint32_t *piece_off;  /* offset into piece_bytes */
  uint16_t *piece_len;  /* byte length */
  uint8_t *tok_flags;   /* TF_* per token */
  uint8_t *piece_bytes;
  size_t piece_bytes_len;

  /* Compressed radix trie */
  TrieNode *nodes;
  uint32_t n_nodes;
  uint32_t max_depth;
  uint8_t *edge_bytes;
  size_t edge_bytes_len;
  int32_t *term_toks;
  uint32_t n_term_toks;

  /* Precomputed exact fast-accept bitsets (length mask_words) */
  uint32_t *bs_all_nonspec; /* all normal tokens */
  uint32_t *bs_all_utf8;    /* normal tokens with !(flags & TF_BADUTF8) */
  uint32_t *bs_no_lt;       /* normal tokens with !(flags & (TF_BADUTF8 | TF_LT)) */
  uint32_t *bs_json_str;    /* normal tokens with !(flags & (TF_BADUTF8 | TF_CTRL | TF_QUOTE | TF_BSLASH)) */
  uint32_t *bs_plain;       /* normal tokens with no flag */

  /* the plain tokens, the most characters first */
  int32_t *by_chars;
  uint16_t *n_chars; /* by_chars[i]'s characters */
  uint32_t n_by_chars;
};

/* Direct-mapped exact-verified bitmask cache */
typedef struct GramCacheSlot
{
  uint64_t vt_uid;
  int32_t vt_vocab;
  uint8_t ir_digest[32];
  uint64_t ir_hash;
  uint64_t st_hash;
  uint8_t mode;
  bool triggered;
  uint8_t n_forbids;
  uint8_t ban_kmp[GRAM_MAX_FORBIDS];
  GramStackSet key;
  uint32_t *mask;
  uint32_t n_allowed;
  bool valid;
} GramCacheSlot;

/* the stack sets a grammar reaches byte by byte, each stepped once (grammar_dfa.c) */
typedef struct GramDfa
{
  uint64_t ir_uid;
  uint64_t ir_hash;
  size_t bytes;
  GramStackSet **states;
  int32_t (*next)[256]; /* a state's successor by byte, or GRAM_DFA_* */
  uint32_t n, cap;
  uint32_t *slots; /* open addressing by hash: index + 1, 0 empty */
  uint32_t n_slots;
} GramDfa;

enum
{
  GRAM_DFA_UNKNOWN = -1,
  GRAM_DFA_DEAD = -2,
  GRAM_DFA_FULL = -3,
  GRAM_DFA_OOM = -4,
  GRAM_DFA_OVERFLOW = -5,
};

struct GramMaskCache
{
  GramDfa dfa;
  int32_t mask_vocab;
  uint32_t mask_words;
  uint32_t n_slots;
  GramCacheSlot *slots;
};

/* ---- Internal helpers shared across grammar.c / grammar_ir.c / grammar_trie.c ---- */

void gram_kmp_build(const uint8_t *pat, uint32_t len, uint8_t *fail);
uint8_t gram_kmp_step(const uint8_t *pat, uint32_t len, const uint8_t *fail, uint8_t state, uint8_t byte);
uint64_t gram_fnv1a_init(void);
uint64_t gram_fnv1a_update(uint64_t h, const void *data, size_t len);

/* the character automaton (grammar_text.c): state 0 between characters, 1..7 inside UTF-8, 8..12 inside a JSON escape */
int gram_text_next(const GramByteClass *cls, uint8_t state, uint8_t b); /* -1: b not allowed */
void gram_text_bytes(const GramByteClass *cls, uint8_t state, GramByteClass *out);

void gram_dfa_reset(GramDfa *d, uint64_t ir_uid);
void gram_dfa_free(GramDfa *d);
/* ss's state, or GRAM_DFA_FULL / GRAM_DFA_OOM */
int32_t gram_dfa_state(GramDfa *d, const GramStackSet *ss);
/* the state after byte from `from`, or GRAM_DFA_DEAD / _FULL / _OOM */
int32_t gram_dfa_step(GramDfa *d, const GrammarIr *ir, int32_t from, uint8_t byte);

/* StackSet operations (implemented in grammar_expand.c) */
void gram_ss_free(GramStackSet *ss);
void gram_ss_clear(GramStackSet *ss);
void gram_ss_rehash(GramStackSet *ss);
bool gram_ss_copy(GramStackSet *dst, const GramStackSet *src);
bool gram_ss_equal(const GramStackSet *a, const GramStackSet *b);
bool gram_ss_merge(GramStackSet *dst, const GramStackSet *src);
bool gram_ss_init_root(const GrammarIr *ir, GramStackSet *out);
bool gram_ss_step_byte(const GrammarIr *ir, const GramStackSet *in, uint8_t byte, GramStackSet *out);
bool gram_ss_step_tok(const GrammarIr *ir, const GramStackSet *in, int32_t tok_id, GramStackSet *out);
void gram_ss_first_bytes(const GrammarIr *ir, const GramStackSet *ss, GramByteClass *out_bytes,
                         bool *out_has_until_tok, uint8_t *out_fast_kind);
/* fast_kind returned by gram_ss_first_bytes:
 *   0 = none
 *   1 = bs_all_utf8  (skip_flags = TF_BADUTF8)
 *   2 = bs_no_lt     (skip_flags = TF_BADUTF8 | TF_LT)
 *   3 = bs_json_str  (skip_flags = TF_BADUTF8 | TF_CTRL | TF_QUOTE | TF_BSLASH)
 */
bool gram_ss_has_direct_toks(const GrammarIr *ir, const GramStackSet *ss, int32_t vocab, uint32_t *allow_mask);
/* whether every plain token (no TF_*) is allowed at ss exactly when it has at most *room characters: spans take them,
   and nothing else at ss, nor what follows a span, begins with a plain character */
bool gram_ss_plain_room(const GrammarIr *ir, const GramStackSet *ss, uint32_t *room);
bool gram_ir_is_stop(const GrammarIr *ir, int32_t tok_id);
bool gram_ir_is_ban_tok(const GrammarIr *ir, int32_t tok_id);

/* Helper for grammar_ir_prepare */
void gram_ir_finalize_runtime(GrammarIr *ir);
