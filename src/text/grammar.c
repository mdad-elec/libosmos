/* GrammarState lifecycle and deterministic trigger / BAN / CFG token runner (grammar.h) */
#include "grammar_impl.h"

#include <stdlib.h>
#include <string.h>

bool grammar_state_reset(GrammarState *st)
{
  if (!st || !st->ir)
    return false;
  st->trig_pos = 0;
  memset(st->ban_kmp, 0, sizeof st->ban_kmp);
  st->triggered = (st->ir->trig_kind == GRAM_TRIG_IMMEDIATE);
  gram_ss_clear(&st->cur);
  if (st->triggered && st->ir->mode == GRAM_MODE_CFG)
    return gram_ss_init_root(st->ir, &st->cur) && !st->cur.overflowed;
  gram_ss_rehash(&st->cur);
  return true;
}

GrammarState *grammar_state_create(const GrammarIr *ir, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!ir)
    return osmos_fail(err, "grammar: null IR"), NULL;
  GrammarState *st = calloc(1, sizeof *st);
  if (!st)
    return osmos_fail(err, "grammar: out of memory"), NULL;
  st->ir = ir;
  if (!grammar_state_reset(st) ||
      (!st->triggered && ir->mode == GRAM_MODE_CFG && (!gram_ss_init_root(ir, &st->scratch) || st->scratch.overflowed)))
  {
    const bool ovf = st->cur.overflowed || st->scratch.overflowed;
    grammar_state_destroy(st);
    return osmos_fail(err, "%s", ovf ? "grammar: stack limit exceeded" : "grammar: out of memory"), NULL;
  }
  gram_ss_clear(&st->scratch);
  return st;
}

bool grammar_state_copy(GrammarState *dst, const GrammarState *src)
{
  if (!dst || !src)
    return false;
  if (dst == src)
    return true;
  if (!gram_ss_copy(&dst->cur, &src->cur))
    return false;
  dst->ir = src->ir;
  dst->triggered = src->triggered;
  dst->trig_pos = src->trig_pos;
  memcpy(dst->ban_kmp, src->ban_kmp, sizeof dst->ban_kmp);
  return true;
}

GrammarState *grammar_state_clone(const GrammarState *src)
{
  if (!src)
    return NULL;
  GrammarState *dst = calloc(1, sizeof *dst);
  if (!dst)
    return NULL;
  if (!grammar_state_copy(dst, src))
  {
    grammar_state_destroy(dst);
    return NULL;
  }
  return dst;
}

void grammar_state_destroy(GrammarState *st)
{
  if (!st)
    return;
  gram_ss_free(&st->cur);
  gram_ss_free(&st->scratch);
  free(st);
}

bool grammar_state_can_stop(const GrammarState *st)
{
  if (!st || !st->ir)
    return false;
  if (!st->triggered)
    return !st->ir->trig_ban_stops;
  if (st->ir->mode == GRAM_MODE_BAN)
    return true;
  return !st->cur.overflowed && st->cur.can_stop;
}

bool grammar_state_triggered(const GrammarState *st) { return st && st->triggered; }

/* Advance trigger sequence prefix match (n_trig <= GRAM_MAX_TRIG_SEQS == 4) */
static uint8_t step_trigger_seq(const int32_t *seq, uint32_t n_seq, uint8_t pos, int32_t tok_id)
{
  if (pos < n_seq && seq[pos] == tok_id)
    return (uint8_t)(pos + 1u);
  /* Fallback to longest matching proper prefix ending in tok_id */
  for (uint8_t try_len = pos; try_len > 0; try_len--)
  {
    if (seq[try_len - 1u] != tok_id)
      continue;
    bool match = true;
    for (uint8_t j = 0; j + 1u < try_len; j++)
    {
      if (seq[j] != seq[pos - (try_len - 1u) + j])
      {
        match = false;
        break;
      }
    }
    if (match)
      return try_len;
  }
  return 0;
}

static bool ban_step_bytes(const GrammarIr *ir, uint8_t kmp[GRAM_MAX_FORBIDS], const uint8_t *bytes, size_t len)
{
  for (size_t i = 0; i < len; i++)
  {
    const uint8_t b = bytes[i];
    for (uint32_t f = 0; f < ir->n_forbids; f++)
    {
      const GramForbid *fb = &ir->forbids[f];
      const uint8_t nk = gram_kmp_step(ir->bytes + fb->off, fb->len, fb->fail, kmp[f], b);
      if (nk >= fb->len)
        return false;
      kmp[f] = nk;
    }
  }
  return true;
}

static bool cfg_step_bytes(const GrammarIr *ir, const GramStackSet *start, const uint8_t *bytes, size_t len,
                           GramStackSet *out)
{
  if (!gram_ss_copy(out, start))
    return false;
  GramStackSet tmp = {0};
  for (size_t i = 0; i < len; i++)
  {
    if (!gram_ss_step_byte(ir, out, bytes[i], &tmp))
    {
      gram_ss_free(&tmp);
      return false;
    }
    /* swap out <-> tmp */
    GramStackSet sw = *out;
    *out = tmp;
    tmp = sw;
    if (out->overflowed)
      break;
    if (out->n_stacks == 0 && !out->can_stop)
      break;
    if (out->n_stacks == 0 && i + 1u < len)
    {
      /* reached end-of-grammar before consuming all bytes of this token */
      out->can_stop = false;
      break;
    }
  }
  gram_ss_free(&tmp);
  return true;
}

static bool is_trig_tok(const GrammarIr *ir, int32_t tok_id)
{
  for (uint32_t i = 0; i < ir->n_trig; i++)
    if (ir->trig_toks[i] == tok_id)
      return true;
  return false;
}

bool grammar_state_accept(GrammarState *st, const VocabTrie *vt, int32_t token_id)
{
  if (!st || !st->ir || !vt || token_id < 0 || token_id >= vt->vocab)
    return false;
  const GrammarIr *ir = st->ir;

  if (!st->triggered)
  {
    if (ir->trig_ban_stops && gram_ir_is_stop(ir, token_id))
      return false;
    if (!is_trig_tok(ir, token_id) && gram_ir_is_ban_tok(ir, token_id))
      return false;
    const uint8_t np = step_trigger_seq(ir->trig_toks, ir->n_trig, st->trig_pos, token_id);
    if (np >= ir->n_trig)
    {
      if (ir->mode == GRAM_MODE_CFG)
      {
        if (!gram_ss_init_root(ir, &st->scratch) || st->scratch.overflowed)
          return false;
        GramStackSet sw = st->cur;
        st->cur = st->scratch;
        st->scratch = sw;
      }
      st->triggered = true;
      st->trig_pos = 0;
      memset(st->ban_kmp, 0, sizeof st->ban_kmp);
    }
    else
      st->trig_pos = np;
    return true;
  }

  if (ir->mode == GRAM_MODE_BAN)
  {
    if (gram_ir_is_ban_tok(ir, token_id))
      return false;
    if (ir->n_forbids == 0)
      return true;
    if (vt->is_special[token_id])
      return true; /* preserve ban_kmp across zero-byte/control tokens to prevent split-forbid smuggling */
    uint8_t next_kmp[GRAM_MAX_FORBIDS];
    memcpy(next_kmp, st->ban_kmp, ir->n_forbids);
    const uint8_t *bytes = vt->piece_bytes + vt->piece_off[token_id];
    const size_t blen = vt->piece_len[token_id];
    if (!ban_step_bytes(ir, next_kmp, bytes, blen))
      return false;
    memcpy(st->ban_kmp, next_kmp, ir->n_forbids);
    return true;
  }

  /* GRAM_MODE_CFG */
  if (st->cur.overflowed)
    return false;
  GramStackSet next_tok = {0};
  if (!gram_ss_step_tok(ir, &st->cur, token_id, &next_tok))
    return gram_ss_free(&next_tok), false;

  bool accepted = (next_tok.n_stacks > 0 || next_tok.can_stop);
  bool overflowed = next_tok.overflowed;

  if (!vt->is_special[token_id] && vt->piece_len[token_id] > 0)
  {
    const uint8_t *bytes = vt->piece_bytes + vt->piece_off[token_id];
    const size_t blen = vt->piece_len[token_id];
    if (!cfg_step_bytes(ir, &st->cur, bytes, blen, &st->scratch))
      return gram_ss_free(&next_tok), false;
    overflowed |= st->scratch.overflowed;
    if (st->scratch.n_stacks > 0 || st->scratch.can_stop)
    {
      if (!gram_ss_merge(&next_tok, &st->scratch))
        return gram_ss_free(&next_tok), false;
      accepted = true;
      overflowed |= next_tok.overflowed;
    }
  }
  if (overflowed)
    return gram_ss_free(&next_tok), false;

  if (!accepted)
  {
    if (st->cur.can_stop && gram_ir_is_stop(ir, token_id))
    {
      gram_ss_free(&next_tok);
      gram_ss_clear(&st->cur);
      st->cur.can_stop = true;
      gram_ss_rehash(&st->cur);
      return true;
    }
    gram_ss_free(&next_tok);
    return false;
  }

  GramStackSet sw = st->cur;
  st->cur = next_tok;
  gram_ss_free(&sw);
  return true;
}

bool grammar_state_allows_token(const GrammarState *st, const VocabTrie *vt, int32_t token_id)
{
  if (!st || !st->ir || !vt || token_id < 0 || token_id >= vt->vocab)
    return false;
  const GrammarIr *ir = st->ir;

  if (!st->triggered)
  {
    if (ir->trig_ban_stops && gram_ir_is_stop(ir, token_id))
      return false;
    if (!is_trig_tok(ir, token_id) && gram_ir_is_ban_tok(ir, token_id))
      return false;
    return true;
  }

  if (ir->mode == GRAM_MODE_BAN)
  {
    if (gram_ir_is_ban_tok(ir, token_id))
      return false;
    if (ir->n_forbids == 0 || vt->is_special[token_id])
      return true;
    uint8_t next_kmp[GRAM_MAX_FORBIDS];
    memcpy(next_kmp, st->ban_kmp, ir->n_forbids);
    return ban_step_bytes(ir, next_kmp, vt->piece_bytes + vt->piece_off[token_id], vt->piece_len[token_id]);
  }

  if (st->cur.overflowed)
    return false;

  GramStackSet next_tok = {0};
  if (!gram_ss_step_tok(ir, &st->cur, token_id, &next_tok))
    return gram_ss_free(&next_tok), false;
  bool accepted = (next_tok.n_stacks > 0 || next_tok.can_stop);
  bool overflowed = next_tok.overflowed;

  if (!overflowed && !vt->is_special[token_id] && vt->piece_len[token_id] > 0)
  {
    GramStackSet out = {0};
    const bool ok =
        cfg_step_bytes(ir, &st->cur, vt->piece_bytes + vt->piece_off[token_id], vt->piece_len[token_id], &out);
    if (!ok)
      return gram_ss_free(&out), gram_ss_free(&next_tok), false;
    overflowed |= out.overflowed;
    if (!overflowed && (out.n_stacks > 0 || out.can_stop))
    {
      if (!gram_ss_merge(&next_tok, &out))
        return gram_ss_free(&out), gram_ss_free(&next_tok), false;
      accepted = true;
      overflowed |= next_tok.overflowed;
    }
    gram_ss_free(&out);
  }
  gram_ss_free(&next_tok);
  if (overflowed)
    return false;
  return accepted || (st->cur.can_stop && gram_ir_is_stop(ir, token_id));
}

bool grammar_state_accept_bytes(GrammarState *st, const char *bytes, size_t len)
{
  if (!st || !st->ir || (!bytes && len > 0))
    return false;
  const GrammarIr *ir = st->ir;
  if (!st->triggered)
    return true;
  if (ir->mode == GRAM_MODE_BAN)
  {
    if (ir->n_forbids == 0 || len == 0)
      return true;
    uint8_t next_kmp[GRAM_MAX_FORBIDS];
    memcpy(next_kmp, st->ban_kmp, ir->n_forbids);
    if (!ban_step_bytes(ir, next_kmp, (const uint8_t *)bytes, len))
      return false;
    memcpy(st->ban_kmp, next_kmp, ir->n_forbids);
    return true;
  }
  if (st->cur.overflowed)
    return false;
  if (len == 0)
    return true;
  if (!cfg_step_bytes(ir, &st->cur, (const uint8_t *)bytes, len, &st->scratch))
    return false;
  if (st->scratch.overflowed || (st->scratch.n_stacks == 0 && !st->scratch.can_stop))
    return false;
  GramStackSet sw = st->cur;
  st->cur = st->scratch;
  st->scratch = sw;
  return true;
}
