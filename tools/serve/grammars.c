/* osmos-serve's staged GRAMMAR table and lazy VocabSource loader (serve.h): mirrors images.c's seam,
   bounded staging, and orphan-eviction model while keeping 0 bytes / 0 ms overhead when unused */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/err.h"
#include "osmos/model/gguf.h"
#include "osmos/text/tokenizer.h"
#include "serve.h"

#define SERVE_GRAM_INIT_CAP    16u   /* initial staged-table slot capacity (matches images.c) */
#define SERVE_GRAM_IR_OVERHEAD 4608u /* GrammarIr struct + fixed arrays overhead for memory-cap accounting */

typedef struct GgufVocabCtx
{
  char model_path[SERVE_PATH_CAP];
} GgufVocabCtx;

static VocabTrie *gguf_vocab_load(void *ctx, char err[OSMOS_ERR])
{
  const GgufVocabCtx *gctx = ctx;
  char gerr[OSMOS_ERR] = "", terr[OSMOS_ERR] = "", verr[OSMOS_ERR] = "";
  Gguf *g = gguf_header(gctx->model_path, gerr);
  if (!g)
    return osmos_fail(err, "GRAMMAR: tokenizer header failed: %s", gerr), NULL;
  Tokenizer *t = tokenizer_create(g, terr);
  if (!t)
    return gguf_destroy(g), osmos_fail(err, "GRAMMAR: tokenizer init failed: %s", terr), NULL;
  VocabTrie *vt = vocab_trie_create(t, verr);
  tokenizer_destroy(t);
  gguf_destroy(g);
  if (!vt)
    return osmos_fail(err, "GRAMMAR: vocab trie init failed: %s", verr), NULL;
  return vt;
}

static void gguf_vocab_destroy(void *ctx) { free(ctx); }

bool grammars_gguf_source(VocabSource *src, const char *model_path, char err[OSMOS_ERR])
{
  if (!src || !model_path || !*model_path)
    return osmos_fail(err, "GRAMMAR: invalid model path");
  GgufVocabCtx *c = calloc(1, sizeof *c);
  if (!c)
    return osmos_fail(err, "out of memory");
  if (snprintf(c->model_path, sizeof c->model_path, "%s", model_path) >= (int)sizeof c->model_path)
    return free(c), osmos_fail(err, "model path too long");
  *src = (VocabSource){c, gguf_vocab_load, gguf_vocab_destroy};
  return true;
}

static void drop_at(Grammars *s, uint32_t i)
{
  s->bytes = s->bytes >= s->v[i].bytes ? s->bytes - s->v[i].bytes : 0;
  grammar_ir_destroy(s->v[i].ir);
  s->v[i] = s->v[--s->n];
}

static bool ensure_vocab_trie(Grammars *s, char err[OSMOS_ERR])
{
  if (s->vt)
    return true;
  if (!s->src.load)
    return osmos_fail(err, "GRAMMAR: engine has no tokenizer vocabulary source");
  s->vt = s->src.load(s->src.ctx, err);
  return s->vt != NULL;
}

bool grammars_give(Grammars *s, uint32_t expected_vocab, long long rid, const char *b64, size_t b64_len,
                   char err[OSMOS_ERR])
{
  osmos_clear(err);
  const size_t bytes_max = s->bytes_max ? s->bytes_max : SERVE_GRAM_BYTES_MAX;
  const size_t ir_bytes = (b64_len / 4u) * 3u + SERVE_GRAM_IR_OVERHEAD;
  if (ir_bytes > bytes_max)
    return osmos_fail(err, "GRAMMAR: IR exceeds staged grammar memory limit (%.2f MiB)",
                      (double)bytes_max / (double)(1ull << 20));

  /* Decode and structurally validate base64 IR BEFORE lazy VocabTrie load so bad wire input never triggers load DoS */
  GrammarIr *ir = grammar_ir_decode_b64(b64, b64_len, 0, err);
  if (!ir)
    return false;

  if (!ensure_vocab_trie(s, err))
    return grammar_ir_destroy(ir), false;
  const int32_t vt_v = vocab_trie_vocab(s->vt);
  if (vt_v <= 0)
    return grammar_ir_destroy(ir), osmos_fail(err, "GRAMMAR: empty tokenizer vocabulary");
  const int32_t lim_v = (expected_vocab > 0 && expected_vocab < (uint32_t)vt_v) ? (int32_t)expected_vocab : vt_v;
  if (!grammar_ir_validate(ir, lim_v, err))
    return grammar_ir_destroy(ir), false;

  /* Count any existing entry for this rid (replaced atomically) without ever evicting a live peer */
  uint32_t freed_slots = 0;
  size_t freed_bytes = 0;
  for (uint32_t i = 0; i < s->n; i++)
    if (s->v[i].rid == rid)
      freed_slots++, freed_bytes += s->v[i].bytes;
  const uint32_t other_n = s->n - freed_slots;
  const size_t other_bytes = s->bytes >= freed_bytes ? s->bytes - freed_bytes : 0;
  if ((s->cap_max && other_n >= s->cap_max) || other_bytes > bytes_max - ir_bytes)
    return grammar_ir_destroy(ir),
           osmos_fail(err, "GRAMMAR: staged grammar limit reached (%u max, %.2f MiB total)", s->cap_max,
                      (double)bytes_max / (double)(1ull << 20));

  /* Grow before dropping any old entry for rid so OOM leaves existing state untouched */
  if (freed_slots == 0 && s->n == s->cap)
  {
    const uint32_t cap = s->cap ? 2u * s->cap : SERVE_GRAM_INIT_CAP;
    GivenGrammar *v = realloc(s->v, (size_t)cap * sizeof *v);
    if (!v)
      return grammar_ir_destroy(ir), osmos_fail(err, "out of memory");
    s->v = v, s->cap = cap;
  }

  for (uint32_t i = 0; i < s->n;)
    if (s->v[i].rid == rid)
      drop_at(s, i);
    else
      i++;

  s->v[s->n++] = (GivenGrammar){rid, ++s->seq, ir_bytes, ir};
  s->bytes += ir_bytes;
  return true;
}

bool grammars_take(Grammars *s, long long rid, Gen *g, char err[OSMOS_ERR])
{
  osmos_clear(err);
  for (uint32_t i = 0; i < s->n; i++)
  {
    if (s->v[i].rid == rid)
    {
      g->grammar_ir = s->v[i].ir;
      g->grammar_bytes = s->v[i].bytes;
      s->v[i].ir = NULL;
      drop_at(s, i);
      grammars_drop(s, rid);
      return true;
    }
  }
  return osmos_fail(err, "grammar=1: no GRAMMAR given for this request (GRAMMAR before its GEN)");
}

void grammars_drop(Grammars *s, long long rid)
{
  for (uint32_t i = 0; i < s->n;)
    if (s->v[i].rid == rid)
      drop_at(s, i);
    else
      i++;
}

void grammars_drop_all(Grammars *s)
{
  for (uint32_t i = 0; i < s->n; i++)
    grammar_ir_destroy(s->v[i].ir);
  s->n = 0, s->bytes = 0;
}

void grammars_destroy(Grammars *s)
{
  grammars_drop_all(s);
  free(s->v);
  vocab_trie_destroy(s->vt);
  if (s->src.destroy)
    s->src.destroy(s->src.ctx);
  memset(s, 0, sizeof *s);
}

int32_t serve_grammar_mask_vocab(const Server *sv)
{
  if (!sv)
    return 0;
  if (sv->vocab > 0 && sv->vocab <= (uint32_t)INT32_MAX)
    return (int32_t)sv->vocab;
  return sv->gram.vt ? vocab_trie_vocab(sv->gram.vt) : 0;
}

uint32_t serve_grammar_mask_clear_if_nonempty(uint32_t *mask, int32_t mask_vocab, uint32_t n_allowed,
                                              const int32_t *ban, uint32_t n_ban, bool *changed)
{
  if (changed)
    *changed = false;
  if (!mask || mask_vocab <= 0 || !n_allowed || !ban || !n_ban)
    return n_allowed;
  int32_t uniq[SERVE_MAX_EOS + 2];
  uint32_t n_uniq = 0;
  for (uint32_t i = 0; i < n_ban && n_uniq < (uint32_t)(sizeof uniq / sizeof *uniq); i++)
  {
    const int32_t id = ban[i];
    if (id < 0 || id >= mask_vocab)
      continue;
    if (!((mask[(uint32_t)id >> 5] >> ((uint32_t)id & 31u)) & 1u))
      continue;
    bool dup = false;
    for (uint32_t j = 0; j < n_uniq; j++)
      if (uniq[j] == id)
      {
        dup = true;
        break;
      }
    if (!dup)
      uniq[n_uniq++] = id;
  }
  if (!n_uniq || n_uniq >= n_allowed)
    return n_allowed;
  for (uint32_t j = 0; j < n_uniq; j++)
    mask[(uint32_t)uniq[j] >> 5] &= ~(UINT32_C(1) << ((uint32_t)uniq[j] & 31u));
  if (changed)
    *changed = true;
  return n_allowed - n_uniq;
}
