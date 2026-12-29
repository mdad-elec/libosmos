/* Compressed Radix (Patricia) VocabTrie builder & exact fast-accept bitsets (grammar.h) */
#define _GNU_SOURCE
#include "grammar_impl.h"
#include "tokenizer_impl.h"
#include "utf8.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

static _Atomic uint64_t g_next_vt_uid = 1;

/* ---- Token character-category classifier ---- */

static uint8_t classify_piece(const uint8_t *p, size_t len)
{
  uint8_t flags = 0;
  size_t i = 0;
  while (i < len)
  {
    const uint8_t b = p[i];
    if (b < 0x80u)
    {
      if (b < 0x20u)
        flags |= TF_CTRL;
      else if (b == '"')
        flags |= TF_QUOTE;
      else if (b == '\\')
        flags |= TF_BSLASH;
      else if (b == '<')
        flags |= TF_LT;
      i++;
    }
    else
    {
      const size_t n = utf8_decode(p + i, len - i, NULL);
      if (n == 0)
      {
        flags |= TF_BADUTF8;
        i++;
      }
      else
        i += n;
    }
  }
  return flags;
}

/* ---- Sorted Radix Trie builder ---- */

typedef struct SortItem
{
  uint32_t off;
  uint16_t len;
  int32_t tok_id;
} SortItem;

typedef struct SortCtx
{
  const uint8_t *pool;
} SortCtx;

static int cmp_item(const void *a, const void *b, void *arg)
{
  const SortCtx *ctx = (const SortCtx *)arg;
  const SortItem *x = (const SortItem *)a, *y = (const SortItem *)b;
  const size_t min_l = x->len < y->len ? x->len : y->len;
  const int c = min_l ? memcmp(ctx->pool + x->off, ctx->pool + y->off, min_l) : 0;
  if (c != 0)
    return c;
  if (x->len != y->len)
    return x->len < y->len ? -1 : 1;
  return (x->tok_id > y->tok_id) - (x->tok_id < y->tok_id);
}

typedef struct TrieBuild
{
  const uint8_t *pool;
  const uint8_t *tok_flags;
  const SortItem *items;

  TrieNode *nodes;
  uint32_t n_nodes, cap_nodes;

  uint8_t *edge_bytes;
  size_t edge_len, edge_cap;

  int32_t *term_toks;
  uint32_t n_terms, cap_terms;

  uint32_t max_depth;
  bool oom;
} TrieBuild;

static int32_t alloc_nodes(TrieBuild *tb, uint32_t count)
{
  if (tb->oom)
    return -1;
  if (tb->n_nodes + count > tb->cap_nodes)
  {
    uint32_t nc = tb->cap_nodes ? tb->cap_nodes : 1024u;
    while (nc < tb->n_nodes + count)
      nc *= 2u;
    TrieNode *nn = realloc(tb->nodes, nc * sizeof *nn);
    if (!nn)
      return tb->oom = true, -1;
    tb->nodes = nn;
    tb->cap_nodes = nc;
  }
  const int32_t base = (int32_t)tb->n_nodes;
  memset(tb->nodes + base, 0, count * sizeof *tb->nodes);
  tb->n_nodes += count;
  return base;
}

static uint32_t alloc_edge(TrieBuild *tb, const uint8_t *bytes, uint16_t len)
{
  if (tb->oom || len == 0)
    return 0;
  if (tb->edge_len + len > tb->edge_cap)
  {
    size_t nc = tb->edge_cap ? tb->edge_cap : 4096u;
    while (nc < tb->edge_len + len)
      nc *= 2u;
    uint8_t *nb = realloc(tb->edge_bytes, nc);
    if (!nb)
      return tb->oom = true, 0;
    tb->edge_bytes = nb;
    tb->edge_cap = nc;
  }
  const uint32_t off = (uint32_t)tb->edge_len;
  memcpy(tb->edge_bytes + off, bytes, len);
  tb->edge_len += len;
  return off;
}

static uint32_t push_terms(TrieBuild *tb, uint32_t lo, uint32_t hi)
{
  const uint32_t cnt = hi - lo;
  if (tb->oom || cnt == 0)
    return 0;
  if (tb->n_terms + cnt > tb->cap_terms)
  {
    uint32_t nc = tb->cap_terms ? tb->cap_terms : 1024u;
    while (nc < tb->n_terms + cnt)
      nc *= 2u;
    int32_t *nt = realloc(tb->term_toks, nc * sizeof *nt);
    if (!nt)
      return tb->oom = true, 0;
    tb->term_toks = nt;
    tb->cap_terms = nc;
  }
  const uint32_t off = tb->n_terms;
  for (uint32_t i = lo; i < hi; i++)
    tb->term_toks[tb->n_terms++] = tb->items[i].tok_id;
  return off;
}

static uint8_t build_node(TrieBuild *tb, uint32_t node_idx, uint32_t lo, uint32_t hi, uint32_t depth_bytes,
                          uint32_t tree_depth, bool is_root)
{
  if (tb->oom)
    return 0;
  if (tree_depth > tb->max_depth)
    tb->max_depth = tree_depth;

  /* Longest common prefix of sorted range [lo, hi) starting at depth_bytes (root never has incoming edge) */
  uint32_t lcp = 0;
  if (!is_root && lo < hi)
  {
    const SortItem *first = &tb->items[lo], *last = &tb->items[hi - 1u];
    const uint32_t max_lcp = (first->len < last->len ? first->len : last->len) - depth_bytes;
    const uint8_t *p0 = tb->pool + first->off + depth_bytes;
    const uint8_t *p1 = tb->pool + last->off + depth_bytes;
    while (lcp < max_lcp && p0[lcp] == p1[lcp])
      lcp++;
    const uint32_t eoff = alloc_edge(tb, p0, (uint16_t)lcp);
    if (tb->oom)
      return 0;
    tb->nodes[node_idx].edge_off = eoff;
    tb->nodes[node_idx].edge_len = (uint16_t)lcp;
    tb->nodes[node_idx].first_byte = p0[0];
  }

  const uint32_t d2 = depth_bytes + lcp;
  uint32_t t_end = lo;
  uint8_t sub_flags = 0;
  while (t_end < hi && tb->items[t_end].len == d2)
  {
    sub_flags |= tb->tok_flags[tb->items[t_end].tok_id];
    t_end++;
  }
  if (t_end > lo)
  {
    if (t_end - lo > UINT16_MAX)
    {
      tb->oom = true;
      return 0;
    }
    const uint32_t toff = push_terms(tb, lo, t_end);
    if (tb->oom)
      return 0;
    tb->nodes[node_idx].term_off = toff;
    tb->nodes[node_idx].term_n = (uint16_t)(t_end - lo);
  }

  if (t_end == hi)
  {
    tb->nodes[node_idx].sub_flags = sub_flags;
    return sub_flags;
  }

  /* Count distinct first bytes at d2 (no per-frame 2 KiB stack arrays) */
  uint32_t n_ch = 0;
  for (uint32_t p = t_end; p < hi;)
  {
    const uint8_t b = tb->pool[tb->items[p].off + d2];
    p++;
    while (p < hi && tb->pool[tb->items[p].off + d2] == b)
      p++;
    n_ch++;
  }

  const int32_t child_base = alloc_nodes(tb, n_ch);
  if (child_base < 0)
    return 0;
  tb->nodes[node_idx].child_off = (uint32_t)child_base;
  tb->nodes[node_idx].n_children = (uint16_t)n_ch;

  uint32_t c = 0;
  for (uint32_t p = t_end; p < hi; c++)
  {
    const uint8_t b = tb->pool[tb->items[p].off + d2];
    const uint32_t start = p++;
    while (p < hi && tb->pool[tb->items[p].off + d2] == b)
      p++;
    sub_flags |= build_node(tb, (uint32_t)child_base + c, start, p, d2, tree_depth + 1u, false);
    if (tb->oom)
      return 0;
  }
  tb->nodes[node_idx].sub_flags = sub_flags;
  return sub_flags;
}

static uint16_t count_chars(const uint8_t *p, uint16_t len)
{
  uint16_t n = 0;
  for (uint16_t i = 0; i < len; i++)
    n += (p[i] & 0xC0u) != 0x80u;
  return n;
}

/* a counting sort: a piece has at most TOKENIZER_PIECE_MAX characters */
static void sort_plain_by_chars(VocabTrie *vt)
{
  uint32_t at[TOKENIZER_PIECE_MAX + 1] = {0}; /* at[n]: how many have more than n, then the next place for n */
  for (int32_t i = 0; i < vt->vocab; i++)
    if (!vt->is_special[i] && !vt->tok_flags[i])
      at[count_chars(vt->piece_bytes + vt->piece_off[i], vt->piece_len[i]) - 1u]++, vt->n_by_chars++;
  for (uint32_t n = TOKENIZER_PIECE_MAX; n > 0; n--)
    at[n - 1u] += at[n];
  for (int32_t i = 0; i < vt->vocab; i++)
    if (!vt->is_special[i] && !vt->tok_flags[i])
    {
      const uint16_t n = count_chars(vt->piece_bytes + vt->piece_off[i], vt->piece_len[i]);
      const uint32_t k = at[n]++;
      vt->by_chars[k] = i, vt->n_chars[k] = n;
    }
}

static void bit_set(uint32_t *bs, int32_t id) { bs[(uint32_t)id >> 5] |= UINT32_C(1) << ((uint32_t)id & 31u); }

VocabTrie *vocab_trie_create_raw(int32_t vocab, const char *const *pieces, const uint16_t *lens,
                                 const uint8_t *is_special, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (vocab <= 0 || !pieces || !lens || !is_special)
    return osmos_fail(err, "vocab_trie: invalid arguments"), NULL;

  size_t total_bytes = 0;
  uint32_t n_normal = 0;
  for (int32_t i = 0; i < vocab; i++)
  {
    if (!is_special[i] && lens[i] > 0 && pieces[i])
    {
      if (lens[i] > TOKENIZER_PIECE_MAX)
        return osmos_fail(err, "vocab_trie: token %d piece exceeds %u bytes", i, (unsigned)TOKENIZER_PIECE_MAX), NULL;
      total_bytes += lens[i];
      n_normal++;
    }
  }

  VocabTrie *vt = calloc(1, sizeof *vt);
  if (!vt)
    return osmos_fail(err, "vocab_trie: out of memory"), NULL;
  vt->uid = atomic_fetch_add_explicit(&g_next_vt_uid, 1, memory_order_relaxed);
  vt->vocab = vocab;
  vt->mask_words = ((uint32_t)vocab + 31u) / 32u;

  vt->is_special = calloc((size_t)vocab, 1);
  vt->piece_off = calloc((size_t)vocab, sizeof *vt->piece_off);
  vt->piece_len = calloc((size_t)vocab, sizeof *vt->piece_len);
  vt->tok_flags = calloc((size_t)vocab, 1);
  vt->piece_bytes = malloc(total_bytes ? total_bytes : 1u);
  vt->bs_all_nonspec = calloc(vt->mask_words, sizeof *vt->bs_all_nonspec);
  vt->bs_all_utf8 = calloc(vt->mask_words, sizeof *vt->bs_all_utf8);
  vt->bs_no_lt = calloc(vt->mask_words, sizeof *vt->bs_no_lt);
  vt->bs_json_str = calloc(vt->mask_words, sizeof *vt->bs_json_str);
  vt->bs_plain = calloc(vt->mask_words, sizeof *vt->bs_plain);
  vt->by_chars = malloc((n_normal ? n_normal : 1u) * sizeof *vt->by_chars);
  vt->n_chars = malloc((n_normal ? n_normal : 1u) * sizeof *vt->n_chars);
  SortItem *items = n_normal ? malloc(n_normal * sizeof *items) : NULL;

  if (!vt->is_special || !vt->piece_off || !vt->piece_len || !vt->tok_flags || !vt->piece_bytes ||
      !vt->bs_all_nonspec || !vt->bs_all_utf8 || !vt->bs_no_lt || !vt->bs_json_str || !vt->bs_plain || !vt->by_chars ||
      !vt->n_chars || (n_normal && !items))
  {
    free(items);
    vocab_trie_destroy(vt);
    return osmos_fail(err, "vocab_trie: out of memory"), NULL;
  }

  size_t off = 0;
  uint32_t ni = 0;
  for (int32_t i = 0; i < vocab; i++)
  {
    if (is_special[i] || lens[i] == 0 || !pieces[i])
    {
      vt->is_special[i] = 1;
      continue;
    }
    vt->is_special[i] = 0;
    vt->piece_off[i] = (uint32_t)off;
    vt->piece_len[i] = lens[i];
    memcpy(vt->piece_bytes + off, pieces[i], lens[i]);
    const uint8_t fl = classify_piece(vt->piece_bytes + off, lens[i]);
    vt->tok_flags[i] = fl;
    bit_set(vt->bs_all_nonspec, i);
    if (!(fl & TF_BADUTF8))
    {
      bit_set(vt->bs_all_utf8, i);
      if (!(fl & TF_LT))
        bit_set(vt->bs_no_lt, i);
      if (!(fl & (TF_CTRL | TF_QUOTE | TF_BSLASH)))
        bit_set(vt->bs_json_str, i);
      if (!fl)
        bit_set(vt->bs_plain, i);
    }
    items[ni++] = (SortItem){(uint32_t)off, lens[i], i};
    off += lens[i];
  }
  vt->piece_bytes_len = off;
  sort_plain_by_chars(vt);

  if (n_normal > 1u)
  {
    SortCtx ctx = {vt->piece_bytes};
    qsort_r(items, n_normal, sizeof *items, cmp_item, &ctx);
  }

  TrieBuild tb = {0};
  tb.pool = vt->piece_bytes;
  tb.tok_flags = vt->tok_flags;
  tb.items = items;

  const int32_t root = alloc_nodes(&tb, 1u);
  if (root == 0 && n_normal > 0)
    build_node(&tb, 0, 0, n_normal, 0, 0, true);
  free(items);

  if (tb.oom)
  {
    free(tb.nodes), free(tb.edge_bytes), free(tb.term_toks);
    vocab_trie_destroy(vt);
    return osmos_fail(err, "vocab_trie: out of memory"), NULL;
  }

  vt->nodes = tb.nodes;
  vt->n_nodes = tb.n_nodes;
  vt->max_depth = tb.max_depth;
  vt->edge_bytes = tb.edge_bytes;
  vt->edge_bytes_len = tb.edge_len;
  vt->term_toks = tb.term_toks;
  vt->n_term_toks = tb.n_terms;
  return vt;
}

VocabTrie *vocab_trie_create(const Tokenizer *t, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!t || t->n <= 0)
    return osmos_fail(err, "vocab_trie: null or empty tokenizer"), NULL;
  const int32_t V = t->n;

  const char **pieces = calloc((size_t)V, sizeof *pieces);
  uint16_t *lens = calloc((size_t)V, sizeof *lens);
  uint8_t *is_spec = calloc((size_t)V, 1);
  char *buf_pool = NULL;
  size_t pool_len = 0, pool_cap = 0;

  if (!pieces || !lens || !is_spec)
  {
    free(pieces), free(lens), free(is_spec);
    return osmos_fail(err, "vocab_trie: out of memory"), NULL;
  }

  char tmp[TOKENIZER_PIECE_MAX];
  uint32_t *offs = calloc((size_t)V, sizeof *offs);
  if (!offs)
  {
    free(pieces), free(lens), free(is_spec);
    return osmos_fail(err, "vocab_trie: out of memory"), NULL;
  }

  bool ok = true;
  for (int32_t i = 0; i < V; i++)
  {
    if (t->type[i] != TOK_TYPE_NORMAL)
    {
      is_spec[i] = 1;
      continue;
    }
    const int n = tokenizer_piece(t, i, false, tmp);
    if (n <= 0)
    {
      is_spec[i] = 1;
      continue;
    }
    if (pool_len + (size_t)n > pool_cap)
    {
      size_t nc = pool_cap ? pool_cap * 2u : (size_t)V * 8u;
      while (nc < pool_len + (size_t)n)
        nc *= 2u;
      char *np = realloc(buf_pool, nc);
      if (!np)
      {
        ok = false;
        break;
      }
      buf_pool = np;
      pool_cap = nc;
    }
    offs[i] = (uint32_t)pool_len;
    lens[i] = (uint16_t)n;
    memcpy(buf_pool + pool_len, tmp, (size_t)n);
    pool_len += (size_t)n;
  }

  VocabTrie *vt = NULL;
  if (ok)
  {
    for (int32_t i = 0; i < V; i++)
      if (!is_spec[i] && lens[i] > 0)
        pieces[i] = buf_pool + offs[i];
    vt = vocab_trie_create_raw(V, pieces, lens, is_spec, err);
  }
  else
    osmos_fail(err, "vocab_trie: out of memory");

  free(offs), free(buf_pool), free(pieces), free(lens), free(is_spec);
  return vt;
}

void vocab_trie_destroy(VocabTrie *vt)
{
  if (!vt)
    return;
  free(vt->is_special);
  free(vt->piece_off);
  free(vt->piece_len);
  free(vt->tok_flags);
  free(vt->piece_bytes);
  free(vt->nodes);
  free(vt->edge_bytes);
  free(vt->term_toks);
  free(vt->bs_all_nonspec);
  free(vt->bs_all_utf8);
  free(vt->bs_no_lt);
  free(vt->bs_json_str);
  free(vt->bs_plain);
  free(vt->by_chars);
  free(vt->n_chars);
  free(vt);
}

int32_t vocab_trie_vocab(const VocabTrie *vt) { return vt ? vt->vocab : 0; }
