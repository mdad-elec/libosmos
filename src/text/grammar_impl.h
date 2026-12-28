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

  uint64_t hash; /* deterministic FNV-1a identity of IR */
};

/* One frame in a CFG parser stack */
typedef struct GramFrame
{
  uint16_t rule;
  uint16_t alt;
  uint16_t elem;
  uint16_t sub; /* GRAM_LIT: byte offset; GRAM_UTF8_*: utf8 state 0..7; GRAM_FORBID_STAR: (utf8<<8)|kmp */
} GramFrame;

typedef struct GramStackSet
{
  uint16_t n_stacks;
  bool can_stop;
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
  bool overflowed;  /* safety flag if stack limit exceeded */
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
};

/* Direct-mapped exact-verified bitmask cache */
typedef struct GramCacheSlot
{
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

struct GramMaskCache
{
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
bool gram_ir_is_stop(const GrammarIr *ir, int32_t tok_id);
bool gram_ir_is_ban_tok(const GrammarIr *ir, int32_t tok_id);

/* Helper for grammar_ir_prepare */
void gram_ir_finalize_runtime(GrammarIr *ir);
