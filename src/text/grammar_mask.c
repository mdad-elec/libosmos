/* Trie-pruned CFG & BAN allow-bitmask evaluator and exact-verified GramMaskCache (grammar.h) */
#include "grammar_impl.h"

#include <stdlib.h>
#include <string.h>

/* ---- Per-Lane Bitmask Cache ---- */

GramMaskCache *gram_mask_cache_create(int32_t mask_vocab, uint32_t n_slots)
{
  if (mask_vocab <= 0 || n_slots == 0)
    return NULL;
  GramMaskCache *c = calloc(1, sizeof *c);
  if (!c)
    return NULL;
  c->mask_vocab = mask_vocab;
  c->mask_words = ((uint32_t)mask_vocab + 31u) / 32u;
  c->n_slots = n_slots;
  c->slots = calloc(n_slots, sizeof *c->slots);
  if (!c->slots)
    return free(c), NULL;
  for (uint32_t i = 0; i < n_slots; i++)
  {
    c->slots[i].mask = calloc(c->mask_words, sizeof *c->slots[i].mask);
    if (!c->slots[i].mask)
      return gram_mask_cache_destroy(c), NULL;
  }
  return c;
}

void gram_mask_cache_destroy(GramMaskCache *cache)
{
  if (!cache)
    return;
  if (cache->slots)
  {
    for (uint32_t i = 0; i < cache->n_slots; i++)
    {
      gram_ss_free(&cache->slots[i].key);
      free(cache->slots[i].mask);
    }
    free(cache->slots);
  }
  gram_dfa_free(&cache->dfa);
  free(cache);
}

static uint64_t ban_state_hash(const GrammarState *st)
{
  uint64_t h = gram_fnv1a_init();
  const uint8_t meta[3] = {st->ir->mode, st->triggered ? 1 : 0, (uint8_t)st->ir->n_forbids};
  h = gram_fnv1a_update(h, meta, sizeof meta);
  if (st->ir->n_forbids)
    h = gram_fnv1a_update(h, st->ban_kmp, st->ir->n_forbids);
  return h;
}

/* ---- Popcount & Tail Masking ---- */

static uint32_t fill_valid_vocab(uint32_t *mask, int32_t valid_vocab, int32_t mask_vocab)
{
  const uint32_t mask_words = ((uint32_t)mask_vocab + 31u) / 32u;
  const int32_t n = valid_vocab < mask_vocab ? valid_vocab : mask_vocab;
  const uint32_t full_words = (uint32_t)n / 32u;
  const uint32_t rem_bits = (uint32_t)n & 31u;
  if (full_words)
    memset(mask, 0xFF, full_words * sizeof *mask);
  if (full_words < mask_words)
  {
    mask[full_words] = rem_bits ? ((UINT32_C(1) << rem_bits) - 1u) : 0u;
    if (full_words + 1u < mask_words)
      memset(mask + full_words + 1u, 0, (mask_words - full_words - 1u) * sizeof *mask);
  }
  return (uint32_t)n;
}

static void clear_bit(uint32_t *mask, int32_t id, int32_t mask_vocab)
{
  if (id >= 0 && id < mask_vocab)
    mask[(uint32_t)id >> 5] &= ~(UINT32_C(1) << ((uint32_t)id & 31u));
}

static void set_bit(uint32_t *mask, int32_t id, int32_t mask_vocab)
{
  if (id >= 0 && id < mask_vocab)
    mask[(uint32_t)id >> 5] |= UINT32_C(1) << ((uint32_t)id & 31u);
}

static uint32_t mask_popcount(const uint32_t *mask, int32_t valid_vocab, int32_t mask_vocab)
{
  const uint32_t mask_words = ((uint32_t)mask_vocab + 31u) / 32u;
  const int32_t n = valid_vocab < mask_vocab ? valid_vocab : mask_vocab;
  const uint32_t full_words = (uint32_t)n / 32u;
  const uint32_t rem_bits = (uint32_t)n & 31u;
  uint32_t cnt = 0;
  for (uint32_t w = 0; w < full_words; w++)
    cnt += (uint32_t)__builtin_popcount(mask[w]);
  if (full_words < mask_words && rem_bits)
    cnt += (uint32_t)__builtin_popcount(mask[full_words] & ((UINT32_C(1) << rem_bits) - 1u));
  return cnt;
}

/* ---- Trie-Pruned DFS for CFG mode ---- */

/* where the walk stands: a state of the DFA, or (its states full) a set of the walk's own */
typedef struct Cursor
{
  int32_t id;
  const GramStackSet *own;
} Cursor;

typedef struct DfsCtx
{
  const GrammarIr *ir;
  const VocabTrie *vt;
  const GramStackSet *root_ss;
  GramDfa *dfa;
  int32_t limit_vocab;
  uint32_t *allow_mask;
  uint32_t n_until;        /* active GRAM_UNTIL_TOK stacks in root_ss */
  uint8_t fast_skip_flags; /* 0 = no subtree skipping */
  GramStackSet *levels;    /* levels[d]: the own set at depth d */
  GramStackSet tmp;
  bool failed; /* out of memory, or a set that overflowed */
} DfsCtx;

static const GramStackSet *cursor_set(const DfsCtx *ctx, Cursor c) { return c.id >= 0 ? ctx->dfa->states[c.id] : c.own; }

/* the cursor after byte, its own set (when it needs one) in *own; false: dead, or ctx->failed */
static bool cursor_step(DfsCtx *ctx, Cursor *c, uint8_t byte, GramStackSet *own)
{
  if (c->id >= 0)
  {
    const int32_t id = gram_dfa_step(ctx->dfa, ctx->ir, c->id, byte);
    if (id == GRAM_DFA_DEAD)
      return false;
    if (id == GRAM_DFA_OOM || id == GRAM_DFA_OVERFLOW)
      return ctx->failed = true, false;
    if (id >= 0)
    {
      ctx->failed |= ctx->dfa->states[id]->overflowed;
      return c->id = id, !ctx->failed;
    }
  }
  if (!gram_ss_step_byte(ctx->ir, cursor_set(ctx, *c), byte, &ctx->tmp) || ctx->tmp.overflowed)
    return ctx->failed = true, false;
  GramStackSet sw = *own;
  *own = ctx->tmp, ctx->tmp = sw;
  *c = (Cursor){-1, own};
  return own->n_stacks > 0 || own->can_stop;
}

typedef struct DfsFrame
{
  uint32_t node_idx;
  uint32_t child_i;
  Cursor cur;
} DfsFrame;

/* Iterative trie-pruned DFS (O(1) C stack regardless of trie height) */
static void dfs_walk_iter(DfsCtx *ctx, Cursor root_cur, DfsFrame *stk)
{
  uint32_t sp = 0;
  const TrieNode *root = &ctx->vt->nodes[0];
  for (uint32_t i = 0; i < root->term_n; i++)
    set_bit(ctx->allow_mask, ctx->vt->term_toks[root->term_off + i], ctx->limit_vocab);
  stk[sp++] = (DfsFrame){0, 0, root_cur};

  while (sp > 0 && !ctx->failed)
  {
    DfsFrame *f = &stk[sp - 1u];
    const TrieNode *nd = &ctx->vt->nodes[f->node_idx];
    if (f->child_i >= nd->n_children)
    {
      sp--;
      continue;
    }
    const uint32_t ch_idx = nd->child_off + f->child_i++;
    const TrieNode *ch = &ctx->vt->nodes[ch_idx];
    /* every token below is decided already */
    if (ctx->fast_skip_flags && !(ch->sub_flags & ctx->fast_skip_flags))
      continue;
    const uint8_t *eb = ctx->vt->edge_bytes + ch->edge_off;
    Cursor at = f->cur;
    bool alive = true;
    for (uint16_t b = 0; alive && b < ch->edge_len; b++)
      alive = cursor_step(ctx, &at, eb[b], &ctx->levels[sp]);
    if (alive)
    {
      const GramStackSet *ss = cursor_set(ctx, at);
      for (uint32_t i = 0; i < ch->term_n; i++)
      {
        const int32_t tid = ctx->vt->term_toks[ch->term_off + i];
        if (ctx->n_until > 0 && ss->n_stacks + ctx->n_until > GRAM_MAX_STACKS)
        {
          if (!gram_ss_step_tok(ctx->ir, ctx->root_ss, tid, &ctx->tmp))
          {
            ctx->failed = true;
            return;
          }
          if (ctx->tmp.overflowed || !gram_ss_merge(&ctx->tmp, ss) || ctx->tmp.overflowed)
          {
            clear_bit(ctx->allow_mask, tid, ctx->limit_vocab);
            ctx->failed = true;
            return;
          }
        }
        set_bit(ctx->allow_mask, tid, ctx->limit_vocab);
      }
      if (ch->n_children > 0)
        stk[sp++] = (DfsFrame){ch_idx, 0, at};
    }
  }
}

/* the tokens the walk finds from set, added to allow_mask */
static bool walk_vocab(const GrammarIr *ir, const VocabTrie *vt, const GramStackSet *set, GramDfa *dfa,
                       int32_t limit_vocab, uint32_t n_until, uint8_t skip_flags, uint32_t *allow_mask)
{
  GramDfa own_dfa = {0};
  if (!dfa)
    dfa = &own_dfa;
  if (dfa->ir_uid != ir->uid)
    gram_dfa_reset(dfa, ir->uid);
  int32_t id = gram_dfa_state(dfa, set);
  if (id == GRAM_DFA_FULL)
    gram_dfa_reset(dfa, ir->uid), id = gram_dfa_state(dfa, set);
  if (id == GRAM_DFA_OOM)
    return gram_dfa_free(&own_dfa), false;
  const Cursor root_cur = id >= 0 ? (Cursor){id, NULL} : (Cursor){-1, set};
  const uint32_t n_lv = vt->max_depth + 2u;
  GramStackSet *levels = calloc(n_lv, sizeof *levels);
  DfsFrame *stk = malloc(n_lv * sizeof *stk);
  DfsCtx ctx = {.ir = ir, .vt = vt, .root_ss = set, .dfa = dfa, .limit_vocab = limit_vocab, .allow_mask = allow_mask,
                .n_until = n_until, .fast_skip_flags = skip_flags, .levels = levels, .failed = !levels || !stk};
  if (!ctx.failed)
    dfs_walk_iter(&ctx, root_cur, stk);
  for (uint32_t i = 0; levels && i < n_lv; i++)
    gram_ss_free(&levels[i]);
  gram_ss_free(&ctx.tmp);
  free(stk), free(levels);
  gram_dfa_free(&own_dfa);
  return !ctx.failed;
}

/* ---- Iterative Trie DFS for BAN mode with forbid_strs[] ---- */

typedef struct BanFrame
{
  uint32_t node_idx;
  uint32_t child_i;
  bool only_lt;
  uint8_t kmp[GRAM_MAX_FORBIDS];
} BanFrame;

static bool ban_dfs_clear(const GrammarIr *ir, const VocabTrie *vt, int32_t limit_vocab, uint32_t *allow_mask,
                          uint32_t root_idx, const uint8_t kmp[GRAM_MAX_FORBIDS], bool only_lt_subtrees)
{
  const uint32_t max_d = vt->max_depth + 2u;
  BanFrame *bstk = malloc(max_d * sizeof *bstk);
  if (!bstk)
    return false;
  uint32_t bsp = 0;
  bstk[bsp].node_idx = root_idx;
  bstk[bsp].child_i = 0;
  bstk[bsp].only_lt = only_lt_subtrees;
  memcpy(bstk[bsp].kmp, kmp, ir->n_forbids);
  bsp++;

  uint32_t *clr = NULL;
  uint32_t clr_cap = 0;
  bool ok = true;

  while (bsp > 0 && ok)
  {
    BanFrame *bf = &bstk[bsp - 1u];
    const TrieNode *nd = &vt->nodes[bf->node_idx];
    if (bf->child_i >= nd->n_children)
    {
      bsp--;
      continue;
    }
    const uint32_t ch_idx = nd->child_off + bf->child_i++;
    const TrieNode *ch = &vt->nodes[ch_idx];
    if (bf->only_lt && !(ch->sub_flags & TF_LT))
      continue;

    uint8_t nk[GRAM_MAX_FORBIDS];
    memcpy(nk, bf->kmp, ir->n_forbids);
    const uint8_t *eb = vt->edge_bytes + ch->edge_off;
    bool hit = false;
    for (uint16_t bi = 0; bi < ch->edge_len && !hit; bi++)
    {
      const uint8_t b = eb[bi];
      for (uint32_t f = 0; f < ir->n_forbids; f++)
      {
        const GramForbid *fb = &ir->forbids[f];
        nk[f] = gram_kmp_step(ir->bytes + fb->off, fb->len, fb->fail, nk[f], b);
        if (nk[f] >= fb->len)
        {
          hit = true;
          break;
        }
      }
    }
    if (hit)
    {
      uint32_t sp = 0;
      if (clr_cap < 64u)
      {
        uint32_t *ns = realloc(clr, 64u * sizeof *ns);
        if (!ns)
        {
          ok = false;
          break;
        }
        clr = ns, clr_cap = 64u;
      }
      clr[sp++] = ch_idx;
      while (sp > 0 && ok)
      {
        const TrieNode *u = &vt->nodes[clr[--sp]];
        const int32_t *toks = vt->term_toks + u->term_off;
        for (uint32_t i = 0; i < u->term_n; i++)
          clear_bit(allow_mask, toks[i], limit_vocab);
        if (sp + u->n_children > clr_cap)
        {
          uint32_t nc = clr_cap * 2u;
          while (nc < sp + u->n_children)
            nc *= 2u;
          uint32_t *ns = realloc(clr, nc * sizeof *ns);
          if (!ns)
          {
            ok = false;
            break;
          }
          clr = ns, clr_cap = nc;
        }
        for (uint32_t k = 0; k < u->n_children; k++)
          clr[sp++] = u->child_off + k;
      }
    }
    else if (ch->n_children > 0)
    {
      bool all_zero = true;
      for (uint32_t f = 0; f < ir->n_forbids; f++)
        if (nk[f] != 0)
        {
          all_zero = false;
          break;
        }
      bstk[bsp].node_idx = ch_idx;
      bstk[bsp].child_i = 0;
      bstk[bsp].only_lt = bf->only_lt && all_zero;
      memcpy(bstk[bsp].kmp, nk, ir->n_forbids);
      bsp++;
    }
  }
  free(clr), free(bstk);
  return ok;
}

static bool mask_is_trig_tok(const GrammarIr *ir, int32_t tok_id)
{
  for (uint32_t i = 0; i < ir->n_trig; i++)
    if (ir->trig_toks[i] == tok_id)
      return true;
  return false;
}

static bool step_bytes_into(const GrammarIr *ir, const GramStackSet *in, const uint8_t *bytes, size_t len,
                            GramStackSet *out)
{
  GramStackSet a = {0}, b = {0};
  if (!gram_ss_copy(&a, in))
    return false;
  for (size_t i = 0; i < len; i++)
  {
    if (!gram_ss_step_byte(ir, &a, bytes[i], &b))
      return gram_ss_free(&a), gram_ss_free(&b), false;
    GramStackSet sw = a;
    a = b, b = sw;
    if (a.overflowed || (a.n_stacks == 0 && !a.can_stop))
      break;
  }
  gram_ss_free(&b);
  gram_ss_free(out);
  *out = a;
  return true;
}

static bool verify_direct_toks(const GrammarIr *ir, const GrammarState *st, const VocabTrie *vt, int32_t limit_vocab,
                               uint32_t *allow_mask, bool include_until)
{
  GramStackSet tmp = {0}, bout = {0};
  bool ok = true;
  for (uint32_t s = 0; ok && s < st->cur.n_stacks; s++)
  {
    const uint32_t off = st->cur.off[s];
    const uint32_t depth = st->cur.off[s + 1u] - off;
    const GramFrame top = st->cur.frames[off + depth - 1u];
    const GramElem e = ir->elems[ir->alts[top.alt].elem_off + top.elem];
    if (e.kind != GRAM_TOK && !(include_until && e.kind == GRAM_UNTIL_TOK))
      continue;
    const int32_t tid = (int32_t)e.a;
    if (tid < 0 || tid >= limit_vocab)
      continue;
    if (!gram_ss_step_tok(ir, &st->cur, tid, &tmp))
    {
      ok = false;
      break;
    }
    if (tmp.overflowed)
    {
      clear_bit(allow_mask, tid, limit_vocab);
      ok = false;
      break;
    }
    if (!vt->is_special[tid] && vt->piece_len[tid] > 0)
    {
      if (!step_bytes_into(ir, &st->cur, vt->piece_bytes + vt->piece_off[tid], vt->piece_len[tid], &bout))
      {
        ok = false;
        break;
      }
      if (bout.overflowed ||
          ((bout.n_stacks > 0 || bout.can_stop) && (!gram_ss_merge(&tmp, &bout) || tmp.overflowed)))
      {
        clear_bit(allow_mask, tid, limit_vocab);
        ok = false;
        break;
      }
    }
    if (tmp.n_stacks > 0 || tmp.can_stop || (st->cur.can_stop && gram_ir_is_stop(ir, tid)))
      set_bit(allow_mask, tid, limit_vocab);
    else
      clear_bit(allow_mask, tid, limit_vocab);
  }
  gram_ss_free(&tmp), gram_ss_free(&bout);
  return ok;
}

bool grammar_state_mask(const GrammarState *st, const VocabTrie *vt, int32_t mask_vocab, uint32_t *allow_mask,
                        bool *out_unconstrained, uint32_t *out_n_allowed, GramMaskCache *cache)
{
  if (!st || !st->ir || !vt || mask_vocab <= 0 || !allow_mask)
    return false;
  const GrammarIr *ir = st->ir;
  const uint32_t mask_words = ((uint32_t)mask_vocab + 31u) / 32u;
  const int32_t limit_vocab = vt->vocab < mask_vocab ? vt->vocab : mask_vocab;
  const uint32_t copy_words = ((uint32_t)limit_vocab + 31u) / 32u;

  if (out_unconstrained)
    *out_unconstrained = false;
  if (st->cur.overflowed)
    return false;

  /* 1. Trigger-wait phase */
  if (!st->triggered)
  {
    const uint32_t n_all = fill_valid_vocab(allow_mask, vt->vocab, mask_vocab);
    bool cleared_any = false;
    if (ir->trig_ban_stops)
      for (uint32_t i = 0; i < ir->n_stops; i++)
        if (ir->stop_tokens[i] >= 0 && ir->stop_tokens[i] < limit_vocab)
          clear_bit(allow_mask, ir->stop_tokens[i], limit_vocab), cleared_any = true;
    for (uint32_t i = 0; i < ir->n_bans; i++)
    {
      const int32_t tid = ir->ban_tokens[i];
      if (tid >= 0 && tid < limit_vocab && !mask_is_trig_tok(ir, tid))
        clear_bit(allow_mask, tid, limit_vocab), cleared_any = true;
    }
    if (!cleared_any)
    {
      if (out_unconstrained)
        *out_unconstrained = (vt->vocab >= mask_vocab);
      if (out_n_allowed)
        *out_n_allowed = n_all;
      return true;
    }
    if (out_n_allowed)
      *out_n_allowed = mask_popcount(allow_mask, vt->vocab, mask_vocab);
    return true;
  }

  /* 2. Check exact-verified bitmask cache */
  GramCacheSlot *slot = NULL;
  const uint64_t sh = ir->mode == GRAM_MODE_CFG ? st->cur.hash : ban_state_hash(st);
  if (cache && cache->mask_vocab == mask_vocab && cache->n_slots > 0)
  {
    const uint64_t mix = ir->hash ^ (vt->uid * UINT64_C(0xBF58476D1CE4E5B9)) ^ (sh * UINT64_C(0x9E3779B97F4A7C15));
    slot = &cache->slots[mix % cache->n_slots];
    if (slot->valid && slot->vt_uid == vt->uid && slot->vt_vocab == vt->vocab && slot->ir_hash == ir->hash &&
        memcmp(slot->ir_digest, ir->digest, sizeof slot->ir_digest) == 0 && slot->st_hash == sh &&
        slot->mode == ir->mode && slot->triggered == st->triggered)
    {
      bool hit = false;
      if (ir->mode == GRAM_MODE_CFG)
        hit = gram_ss_equal(&slot->key, &st->cur);
      else
        hit = (slot->n_forbids == ir->n_forbids) &&
              (ir->n_forbids == 0 || memcmp(slot->ban_kmp, st->ban_kmp, ir->n_forbids) == 0);
      if (hit)
      {
        memcpy(allow_mask, slot->mask, mask_words * sizeof *allow_mask);
        if (out_n_allowed)
          *out_n_allowed = slot->n_allowed;
        return true;
      }
    }
  }

  /* 3. Compute mask */
  if (ir->mode == GRAM_MODE_BAN)
  {
    fill_valid_vocab(allow_mask, vt->vocab, mask_vocab);
    for (uint32_t i = 0; i < ir->n_bans; i++)
      clear_bit(allow_mask, ir->ban_tokens[i], limit_vocab);
    if (ir->n_forbids > 0 && vt->n_nodes > 0)
    {
      bool all_lt_zero = true;
      for (uint32_t f = 0; f < ir->n_forbids; f++)
        if (st->ban_kmp[f] != 0 || ir->bytes[ir->forbids[f].off] != '<')
        {
          all_lt_zero = false;
          break;
        }
      if (!ban_dfs_clear(ir, vt, limit_vocab, allow_mask, 0, st->ban_kmp, all_lt_zero))
        return false;
    }
  }
  else
  {
    /* GRAM_MODE_CFG */
    GramByteClass first;
    bool has_until_tok = false;
    uint8_t fast_kind = 0;
    gram_ss_first_bytes(ir, &st->cur, &first, &has_until_tok, &fast_kind);

    if (has_until_tok)
    {
      uint32_t n_until = 0;
      for (uint32_t s = 0; s < st->cur.n_stacks; s++)
      {
        const uint32_t off = st->cur.off[s];
        const uint32_t depth = st->cur.off[s + 1u] - off;
        const GramFrame top = st->cur.frames[off + depth - 1u];
        if (ir->elems[ir->alts[top.alt].elem_off + top.elem].kind == GRAM_UNTIL_TOK)
          n_until++;
      }
      fill_valid_vocab(allow_mask, vt->vocab, mask_vocab);
      for (uint32_t i = 0; i < ir->n_bans; i++)
        clear_bit(allow_mask, ir->ban_tokens[i], limit_vocab);
      if (st->cur.can_stop)
        for (uint32_t i = 0; i < ir->n_stops; i++)
          set_bit(allow_mask, ir->stop_tokens[i], limit_vocab);
      else
        for (uint32_t i = 0; i < ir->n_stops; i++)
          clear_bit(allow_mask, ir->stop_tokens[i], limit_vocab);
      /* If sibling byte stacks exist alongside GRAM_UNTIL_TOK, check cleared normal stop/ban tokens & merge overflows */
      if ((first.bits[0] | first.bits[1] | first.bits[2] | first.bits[3]) != 0 && vt->n_nodes > 0)
      {
        if (!walk_vocab(ir, vt, &st->cur, cache ? &cache->dfa : NULL, limit_vocab, n_until, 0, allow_mask))
          return false;
      }
      if (!verify_direct_toks(ir, st, vt, limit_vocab, allow_mask, true))
        return false;
    }
    else
    {
      memset(allow_mask, 0, mask_words * sizeof *allow_mask);

      /* Fast-accept precomputed bitset for unbounded UTF8_STAR / FORBID_STAR loops */
      uint8_t skip_flags = 0;
      const uint32_t *fast_bs = NULL;
      if (fast_kind == 1)
        fast_bs = vt->bs_all_utf8, skip_flags = TF_BADUTF8;
      else if (fast_kind == 2)
        fast_bs = vt->bs_no_lt, skip_flags = TF_BADUTF8 | TF_LT;
      else if (fast_kind == 3)
        fast_bs = vt->bs_json_str, skip_flags = TF_BADUTF8 | TF_CTRL | TF_QUOTE | TF_BSLASH;
      uint32_t room = UINT32_MAX;
      if (!fast_bs && gram_ss_plain_room(ir, &st->cur, &room))
        fast_bs = vt->bs_plain, skip_flags = TF_ANY;

      if (fast_bs)
      {
        memcpy(allow_mask, fast_bs, copy_words * sizeof *allow_mask);
        /* Mask off any bits >= limit_vocab in the last copied word */
        const uint32_t rem = (uint32_t)limit_vocab & 31u;
        if (rem && copy_words > 0)
          allow_mask[copy_words - 1u] &= (UINT32_C(1) << rem) - 1u;
        for (uint32_t i = 0; i < vt->n_by_chars && vt->n_chars[i] > room; i++)
          clear_bit(allow_mask, vt->by_chars[i], limit_vocab);
      }

      if ((first.bits[0] | first.bits[1] | first.bits[2] | first.bits[3]) != 0 && vt->n_nodes > 0 &&
          !walk_vocab(ir, vt, &st->cur, cache ? &cache->dfa : NULL, limit_vocab, 0, skip_flags, allow_mask))
        return false;

      /* Direct GRAM_TOK matches (verified against token+byte merge overflow after walk_vocab) */
      if (!verify_direct_toks(ir, st, vt, limit_vocab, allow_mask, false))
        return false;

      /* Stop tokens when accepting */
      if (st->cur.can_stop)
        for (uint32_t i = 0; i < ir->n_stops; i++)
          set_bit(allow_mask, ir->stop_tokens[i], limit_vocab);
    }
  }

  const uint32_t n_allowed = mask_popcount(allow_mask, vt->vocab, mask_vocab);
  if (out_n_allowed)
    *out_n_allowed = n_allowed;

  /* 4. Store in cache */
  if (slot)
  {
    bool ok = true;
    if (ir->mode == GRAM_MODE_CFG)
      ok = gram_ss_copy(&slot->key, &st->cur);
    if (ok)
    {
      slot->vt_uid = vt->uid;
      slot->vt_vocab = vt->vocab;
      memcpy(slot->ir_digest, ir->digest, sizeof slot->ir_digest);
      slot->ir_hash = ir->hash;
      slot->st_hash = sh;
      slot->mode = ir->mode;
      slot->triggered = st->triggered;
      slot->n_forbids = (uint8_t)ir->n_forbids;
      if (ir->n_forbids)
        memcpy(slot->ban_kmp, st->ban_kmp, ir->n_forbids);
      memcpy(slot->mask, allow_mask, mask_words * sizeof *allow_mask);
      slot->n_allowed = n_allowed;
      slot->valid = true;
    }
    else
      slot->valid = false;
  }

  return true;
}
