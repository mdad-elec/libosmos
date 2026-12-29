/* decode round execution: osmos_batch with KV-full draft-strip before Tier 4 eviction,
   0-ULP rejected-draft-safe sampling/verify, and drafter seeding (skipping ending reads_apart lanes) */
#include <stdio.h>
#include <string.h>

#include "multi.h"
#include "osmos/err.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/run/draft.h"

#define MAX_LANES OSMOS_MAX_LANES
_Static_assert(GEN_THINK_SEQ_MAX <= OSMOS_MAX_BLOCK, "think_force fits in decode round token buffers");

typedef struct Entry
{
  Lane *ln;
  int off, k; /* its tokens in the step: off .. off + k (its token, then its k drafts or k forced tokens) */
  int32_t pos;
  bool forced;       /* THINK_FORCE lane: toks[off+1..off+k] are forced close/transition tokens, not drafts */
  uint8_t rem_force; /* remaining forced tokens in active sequence at start of round (0..GEN_THINK_SEQ_MAX) */
} Entry;

typedef struct Settle
{
  int acc, keep;
  const char *end;
  bool forced_cut; /* THINK_WAIT -> THINK_IN -> THINK_FORCE triggered inside accepted draft block */
  int32_t next_t;  /* already-emitted token at cut point when forced_cut is true */
} Settle;

static void repack_batch(Entry *in, int nin, int32_t *toks, OsmosSeq **seqs, int *total_out)
{
  int total = 0;
  for (int j = 0; j < nin; j++)
  {
    const int len = in[j].k + 1;
    if (in[j].off != total)
      memmove(toks + total, toks + in[j].off, (size_t)len * sizeof *toks);
    in[j].off = total;
    for (int i = 0; i < len; i++)
      seqs[total + i] = in[j].ln->c->s;
    total += len;
  }
  *total_out = total;
}

/* run osmos_batch; on osmos_kv_full reclaim idle -> preempt reading -> strip optional drafts (k=0) -> Tier 4 victim */
static bool run_batch(Multi *m, Entry *in, int *nin_p, int32_t *toks, OsmosSeq **seqs, int *total_p)
{
  Server *sv = m->sv;
  char err[OSMOS_ERR] = "";
  for (;;)
  {
    if (osmos_batch(sv->e, seqs, toks, (uint32_t)*total_p, err))
      return true;
    if (osmos_kv_full(sv->e))
    {
      if (multi_reclaim_any(m, true, 0))
        continue;
      if (m->fatal)
        return false;
      /* drop optional speculative drafts across all lanes BEFORE killing any healthy ANSWERING lane */
      bool had_drafts = false;
      for (int j = 0; j < *nin_p; j++)
        if (in[j].k > 0)
          in[j].k = 0, had_drafts = true;
      if (had_drafts)
      {
        repack_batch(in, *nin_p, toks, seqs, total_p);
        continue;
      }
      int v = 0;
      for (int j = 1; j < *nin_p; j++)
        if (in[j].ln->used > in[v].ln->used)
          v = j;
      multi_refuse_kv_full(m, in[v].ln, -1);
      if (m->fatal)
        return false;
      for (int j = v; j + 1 < *nin_p; j++)
        in[j] = in[j + 1];
      (*nin_p)--;
      if (!*nin_p)
        return false;
      repack_batch(in, *nin_p, toks, seqs, total_p);
      continue;
    }
    for (int j = 0; j < *nin_p; j++)
    {
      snprintf(in[j].ln->c->err, sizeof in[j].ln->c->err, "%s", err);
      lane_fail(m, in[j].ln);
      if (m->fatal)
        break;
    }
    return false;
  }
}

bool multi_same_samp_params(const OsmosSampling *a, const OsmosSampling *b)
{
  return a->temperature == b->temperature && a->top_p == b->top_p && a->top_k == b->top_k && a->min_p == b->min_p;
}

/* sample/argmax a lane's rows 0..k; on multi-row failure (e.g. NaN/+inf or dead grammar state in a later draft row),
   fall back row-by-row and cap accepted drafts at i - 1 for any failure at row i >= 1 so rejected, post-EOS,
   or post-limit draft rows never fail a healthy lane early (spec=1 == spec=0 0-ULP) */
static bool sample_lane_rows(Multi *m, const Entry *e, const int32_t *toks, int32_t *picks, bool batch_done,
                             int *acc_cap)
{
  Server *sv = m->sv;
  Lane *ln = e->ln;
  *acc_cap = e->k;
  if (ln->gram_st)
  {
    const int32_t mv = serve_grammar_mask_vocab(sv);
    const uint32_t mw = ln->gram_mask_words;
    if (!grammar_state_copy(ln->gram_tmp, ln->gram_st))
      return osmos_fail(ln->c->err, "out of memory (grammar state copy)");
    bool any_masked = false;
    int masked_n = 0;
    char mask_err[OSMOS_ERR] = "";
    for (int i = 0; i <= e->k; i++)
    {
      uint32_t *rmask = ln->gram_mask + (size_t)i * mw;
      bool unc = false;
      uint32_t n_al = 0;
      if (!grammar_state_mask(ln->gram_tmp, sv->gram.vt, mv, rmask, &unc, &n_al, ln->gram_cache))
      {
        osmos_fail(mask_err, "grammar: mask computation failed");
        break;
      }
      if (!n_al)
      {
        osmos_fail(mask_err, "grammar: dead state (0 allowed tokens)");
        break;
      }
      if (!unc)
        any_masked = true;
      if (sv->answer.blank && sv->n_eos > 0 &&
          answer_unbegun(&sv->answer, ln->c->held.v, ln->c->held.n, toks + e->off, (uint32_t)i + 1))
      {
        bool changed = false;
        n_al = serve_grammar_mask_clear_if_nonempty(rmask, mv, n_al, sv->eos, (uint32_t)sv->n_eos, &changed);
        if (changed)
          any_masked = true;
      }
      masked_n = i + 1;
      if (i < e->k && !grammar_state_accept(ln->gram_tmp, sv->gram.vt, toks[e->off + i + 1]))
      {
        osmos_fail(mask_err, "grammar: internal draft state mismatch");
        break;
      }
    }
    if (masked_n == 0)
      return osmos_fail(ln->c->err, "%s", mask_err);
    if (any_masked)
    {
      const bool ok = osmos_sample_masked(sv->e, (uint32_t)e->off, (uint32_t)masked_n, &ln->g.samp, NULL, NULL,
                                          (uint64_t)ln->c->held.n + 1, ln->gram_mask, mw, picks + e->off, ln->c->err);
      if (!ok)
      {
        if (masked_n == 1)
          return false;
        for (int i = 0; i < masked_n; i++)
        {
          osmos_clear(ln->c->err);
          const uint32_t *rmask = ln->gram_mask + (size_t)i * mw;
          if (!osmos_sample_masked(sv->e, (uint32_t)(e->off + i), 1, &ln->g.samp, NULL, NULL,
                                   (uint64_t)ln->c->held.n + 1 + (uint64_t)i, rmask, mw, &picks[e->off + i], ln->c->err))
          {
            if (i == 0)
              return false;
            osmos_clear(ln->c->err);
            *acc_cap = i - 1;
            return true;
          }
          if (i < e->k && picks[e->off + i] != toks[e->off + i + 1])
            return true; /* draft rejected before any later failing draft row */
        }
      }
      if (masked_n <= e->k)
      {
        bool reached_fail = true;
        for (int i = 0; i < masked_n; i++)
          if (picks[e->off + i] != toks[e->off + i + 1])
          {
            reached_fail = false;
            break;
          }
        if (reached_fail)
          *acc_cap = masked_n - 1;
      }
      return true;
    }
    if (masked_n <= e->k)
    {
      const bool sampled = osmos_sampled(&ln->g.samp);
      for (int i = 0; i < masked_n; i++)
      {
        osmos_clear(ln->c->err);
        const bool rok = sampled ? osmos_sample_batch(sv->e, (uint32_t)(e->off + i), 1, &ln->g.samp,
                                                      (uint64_t)ln->c->held.n + 1 + (uint64_t)i, &picks[e->off + i],
                                                      ln->c->err)
                                 : osmos_greedy(sv->e, (uint32_t)(e->off + i), 1, &picks[e->off + i], ln->c->err);
        if (!rok || !server_answer(sv, &ln->g.samp, &ln->c->held, toks + e->off, (uint32_t)i + 1, (uint32_t)(e->off + i),
                                   &picks[e->off + i], ln->c->err))
        {
          if (i == 0)
            return false;
          osmos_clear(ln->c->err);
          *acc_cap = i - 1;
          return true;
        }
        if (picks[e->off + i] != toks[e->off + i + 1])
          return true;
      }
      *acc_cap = masked_n - 1;
      return true;
    }
  }
  const bool sampled = osmos_sampled(&ln->g.samp);
  bool batch_ok = batch_done;
  if (!batch_ok)
    batch_ok = sampled ? osmos_sample_batch(sv->e, (uint32_t)e->off, (uint32_t)e->k + 1, &ln->g.samp,
                                            (uint64_t)ln->c->held.n + 1, picks + e->off, ln->c->err)
                       : osmos_greedy(sv->e, (uint32_t)e->off, (uint32_t)e->k + 1, picks + e->off, ln->c->err);
  if (!batch_ok && e->k == 0)
    return false;
  for (int i = 0; i <= e->k; i++)
  {
    if (!batch_ok)
    {
      osmos_clear(ln->c->err);
      const bool rok = sampled ? osmos_sample_batch(sv->e, (uint32_t)(e->off + i), 1, &ln->g.samp,
                                                    (uint64_t)ln->c->held.n + 1 + (uint64_t)i, &picks[e->off + i],
                                                    ln->c->err)
                               : osmos_greedy(sv->e, (uint32_t)(e->off + i), 1, &picks[e->off + i], ln->c->err);
      if (!rok)
      {
        if (i == 0)
          return false;
        osmos_clear(ln->c->err);
        *acc_cap = i - 1;
        return true;
      }
    }
    if (!server_answer(sv, &ln->g.samp, &ln->c->held, toks + e->off, (uint32_t)i + 1, (uint32_t)(e->off + i),
                       &picks[e->off + i], ln->c->err))
    {
      if (i == 0)
        return false;
      osmos_clear(ln->c->err);
      *acc_cap = i - 1;
      return true;
    }
    if (i < e->k && picks[e->off + i] != toks[e->off + i + 1])
      break;
  }
  return true;
}

/* sample the single post-force token (row = e->off + e->k) banning think_ban (on first force) and sv->eos[] so a
   thinking-budget cutoff never produces an empty answer or re-enters thinking on a tool-capable dialect */
static bool sample_forced_post(Multi *m, const Entry *e, const int32_t *toks, int32_t *pick_out)
{
  Server *sv = m->sv;
  Lane *ln = e->ln;
  const uint32_t row = (uint32_t)(e->off + e->k);
  const uint64_t pos_key = (uint64_t)ln->c->held.n + 1 + (uint64_t)e->k;
  int32_t ban[SERVE_MAX_EOS + 1];
  uint32_t n_ban = 0;
  if (!ln->think_use_force2 && ln->g.think_ban >= 0)
    ban[n_ban++] = ln->g.think_ban;
  for (int i = 0; i < sv->n_eos; i++)
  {
    bool dup = false;
    for (uint32_t q = 0; q < n_ban; q++)
      if (ban[q] == sv->eos[i])
        dup = true;
    if (!dup)
      ban[n_ban++] = sv->eos[i];
  }
  if (ln->gram_st)
  {
    const int32_t mv = serve_grammar_mask_vocab(sv);
    if (!grammar_state_copy(ln->gram_tmp, ln->gram_st))
      return osmos_fail(ln->c->err, "out of memory (grammar state copy)");
    for (int i = 1; i <= e->k; i++)
      if (!grammar_state_accept(ln->gram_tmp, sv->gram.vt, toks[e->off + i]))
        return osmos_fail(ln->c->err, "grammar: forced thinking-close token rejected by grammar");
    bool unc = false;
    uint32_t n_al = 0;
    if (!grammar_state_mask(ln->gram_tmp, sv->gram.vt, mv, ln->gram_mask, &unc, &n_al, ln->gram_cache))
      return osmos_fail(ln->c->err, "grammar: mask computation failed");
    if (!n_al)
      return osmos_fail(ln->c->err, "grammar: dead state after thinking budget cutoff");
    if (!unc)
    {
      if (n_ban > 0)
        (void)serve_grammar_mask_clear_if_nonempty(ln->gram_mask, mv, n_al, ban, n_ban, NULL);
      return osmos_sample_masked(sv->e, row, 1, &ln->g.samp, NULL, NULL, pos_key, ln->gram_mask, ln->gram_mask_words,
                                 pick_out, ln->c->err);
    }
  }
  bool ok;
  if (n_ban > 0)
    ok = osmos_sample_except(sv->e, row, &ln->g.samp, pos_key, ban, n_ban, pick_out, ln->c->err);
  else
    ok = osmos_sampled(&ln->g.samp)
             ? osmos_sample_batch(sv->e, row, 1, &ln->g.samp, pos_key, pick_out, ln->c->err)
             : osmos_greedy(sv->e, row, 1, pick_out, ln->c->err);
  if (!ok)
    return false;
  return server_answer(sv, &ln->g.samp, &ln->c->held, toks + e->off, (uint32_t)e->k + 1, row, pick_out, ln->c->err);
}

static bool verify_forced_grammar(Multi *m, const Entry *e, const int32_t *toks)
{
  Lane *ln = e->ln;
  if (!ln->gram_st)
    return true;
  if (!grammar_state_copy(ln->gram_tmp, ln->gram_st))
    return osmos_fail(ln->c->err, "out of memory (grammar state copy)");
  for (int i = 1; i <= e->k; i++)
    if (!grammar_state_accept(ln->gram_tmp, m->sv->gram.vt, toks[e->off + i]))
      return osmos_fail(ln->c->err, "grammar: forced thinking-close token rejected by grammar");
  if (e->k < (int)e->rem_force)
  {
    const int32_t *fseq = ln->think_use_force2 ? ln->g.think_force2 : ln->g.think_force;
    if (!grammar_state_accept(ln->gram_tmp, m->sv->gram.vt, fseq[ln->think_force_pos + e->k]))
      return osmos_fail(ln->c->err, "grammar: forced thinking-close token rejected by grammar");
  }
  return true;
}

static bool settle_prepare(Multi *m, const Entry *e, const int32_t *toks, const int32_t *picks, int acc_cap,
                           Settle *st, bool *emitted)
{
  Lane *ln = e->ln;
  const int32_t *dr = toks + e->off + 1, *pk = picks + e->off;
  int acc = 0;
  while (acc < acc_cap && pk[acc] == dr[acc])
    acc++;
  int printed = 1, kept_acc = 0;
  const char *end = NULL;
  bool forced_cut = false;
  int32_t cut_tok = 0;
  for (int i = 1; i <= acc && !end && !forced_cut; i++, printed++)
  {
    const int32_t x = toks[e->off + i];
    if (ln->gram_st && !grammar_state_accept(ln->gram_st, m->sv->gram.vt, x))
    {
      osmos_fail(ln->c->err, "grammar: state rejected accepted draft token");
      lane_fail(m, ln);
      return false;
    }
    emit_tok_q(m, ln, x), ln->produced++, *emitted = true;
    kept_acc = i;
    end = server_eos(m->sv, x) ? "stop" : ln->produced >= ln->limit ? "length" : NULL;
    if (!end)
    {
      lane_think_on_emit(ln, x);
      if (ln->think_st == THINK_FORCE)
      {
        if ((uint32_t)e->pos + (uint32_t)i + 1 >= m->sv->max_ctx)
          end = "length";
        else
          forced_cut = true, cut_tok = x;
      }
    }
  }
  ln->drafted += e->k, ln->accepted += forced_cut ? kept_acc : acc;
  int keep = end ? printed - 1 : forced_cut ? kept_acc : acc + 1;
  if (end && e->k + 1 - keep == 1 && !oseq_reach(ln->c->s))
    keep++;
  if (!oseq_rollback(ln->c->s, (uint32_t)(e->k + 1 - keep)))
  {
    osmos_fail(ln->c->err, "rollback failed");
    lane_fail(m, ln);
    return false;
  }
  *st = (Settle){acc, keep, end, forced_cut, cut_tok};
  return true;
}

static void settle_finish(Multi *m, const Entry *e, const Settle *st, const int32_t *toks, const int32_t *picks,
                          bool *emitted)
{
  Lane *ln = e->ln;
  if (!ids_push_n(&ln->c->held, toks + e->off, (uint32_t)st->keep))
  {
    osmos_fail(ln->c->err, "out of memory");
    lane_fail(m, ln);
    return;
  }
  if (st->end)
    lane_finish_q(m, ln, st->end), *emitted = true;
  else if (st->forced_cut)
    ln->t = st->next_t; /* already emitted during settle_prepare; fed with think_force on next round */
  else
  {
    ln->t = picks[e->off + st->acc];
    (void)multi_emit_pending(m, ln), *emitted = true;
  }
}

static void settle_forced(Multi *m, const Entry *e, const int32_t *toks, const int32_t *picks, bool *emitted)
{
  Lane *ln = e->ln;
  if (!ids_push_n(&ln->c->held, toks + e->off, (uint32_t)e->k + 1))
  {
    osmos_fail(ln->c->err, "out of memory");
    lane_fail(m, ln);
    return;
  }
  for (int i = 1; i <= e->k; i++)
  {
    const int32_t x = toks[e->off + i];
    if (ln->gram_st && !grammar_state_accept(ln->gram_st, m->sv->gram.vt, x))
    {
      osmos_fail(ln->c->err, "grammar: forced thinking-close token rejected by grammar");
      lane_fail(m, ln);
      return;
    }
    emit_tok_q(m, ln, x), ln->produced++, ln->think_force_pos++, *emitted = true;
  }
  if (e->k == (int)e->rem_force)
  {
    if (ln->g.think_multi)
      ln->think_forced_once = true, ln->think_st = THINK_WAIT, ln->think_match = 0;
    else
      ln->think_st = THINK_OFF;
    ln->t = picks[e->off + e->k];
    (void)multi_emit_pending(m, ln), *emitted = true;
  }
  else
  {
    const int32_t *fseq = ln->think_use_force2 ? ln->g.think_force2 : ln->g.think_force;
    ln->t = fseq[ln->think_force_pos++];
    (void)multi_emit_forced(m, ln), *emitted = true;
  }
}

void round_all(Multi *m)
{
  Server *sv = m->sv;
  OsmosSeq *seqs[MAX_LANES * (OSMOS_MAX_BLOCK + 1)];
  int32_t toks[MAX_LANES * (OSMOS_MAX_BLOCK + 1)], picks[MAX_LANES * (OSMOS_MAX_BLOCK + 1)];
  int32_t dr[MAX_LANES][OSMOS_MAX_BLOCK];
  float cf[MAX_LANES][OSMOS_MAX_BLOCK];
  Lane *go[MAX_LANES];
  int kd[MAX_LANES], cap[MAX_LANES], take[MAX_LANES];
  int force_take[MAX_LANES] = {0};
  uint8_t force_rem[MAX_LANES] = {0};
  Entry in[MAX_LANES];
  int nin = 0, total = 0;
  uint32_t need1 = 0;

  round_ensure_decode_pages(m);
  if (m->fatal || m->stdout_closed)
    return;
  const int n = round_plan_lanes(m, go, dr, cf, kd, &need1);
  if (!n || m->fatal || m->stdout_closed)
    return;

  uint32_t slack = (int)sv->round_tokens > n ? sv->round_tokens - (uint32_t)n : 0;
  const uint32_t pt = multi_kv_page_tokens(m);
  const uint32_t free_p = m->kv_pages ? multi_kv_free(m, NULL) : 0;
  uint32_t spare_p = m->kv_pages && free_p > need1 ? free_p - need1 : 0;
  uint32_t force_extra_p = 0;
  for (int j = 0; j < n; j++)
  {
    Lane *ln = go[j];
    if (ln->think_st != THINK_FORCE)
      continue;
    const uint8_t flen = ln->think_use_force2 ? ln->g.n_think_force2 : ln->g.n_think_force;
    const uint8_t rem = flen > ln->think_force_pos ? (uint8_t)(flen - ln->think_force_pos) : 0;
    force_rem[j] = rem;
    int f = (int)rem;
    if (f > OSMOS_MAX_BLOCK)
      f = OSMOS_MAX_BLOCK;
    const long long left = ln->limit - ln->produced - 1;
    if (f > left)
      f = left > 0 ? (int)left : 0;
    const uint32_t pos = (uint32_t)oseq_position(ln->c->s);
    const uint32_t ctx_left = pos + 2 < sv->max_ctx ? sv->max_ctx - pos - 2 : 0;
    if ((uint32_t)f > ctx_left)
      f = (int)ctx_left;
    if ((uint32_t)f > slack)
      f = (int)slack;
    if (f > 0 && m->kv_pages)
    {
      const uint32_t p1 = kv_pages_for((uint64_t)pos + 1, pt);
      const uint32_t pf = kv_pages_for((uint64_t)pos + 1 + (uint32_t)f, pt);
      const uint32_t extra = pf > p1 ? pf - p1 : 0;
      if (extra > spare_p)
      {
        const uint64_t max_pos = (uint64_t)(p1 + spare_p) * pt;
        f = max_pos > (uint64_t)pos + 1 ? (int)(max_pos - ((uint64_t)pos + 1)) : 0;
        const uint32_t pf2 = kv_pages_for((uint64_t)pos + 1 + (uint32_t)f, pt);
        const uint32_t used_e = pf2 > p1 ? pf2 - p1 : 0;
        spare_p -= used_e, force_extra_p += used_e;
      }
      else
        spare_p -= extra, force_extra_p += extra;
    }
    force_take[j] = f;
    slack -= (uint32_t)f;
  }

  for (int j = 0; j < n; j++)
  {
    Lane *ln = go[j];
    int c = (ln->g.spec && ln->think_st != THINK_FORCE) ? round_lane_cap(m, ln, kd[j]) : 0;
    if (c > kd[j])
      c = kd[j];
    /* Clamp speculative drafts at the first grammar-disallowed token before draft_width_budget / draft_rank_alloc so
       disallowed drafts never consume verify-tile width, slack, or KV pages (0-ULP equivalent to full verify + reject) */
    if (c > 0 && ln->gram_st)
    {
      if (!grammar_state_copy(ln->gram_tmp, ln->gram_st))
        c = 0;
      else
      {
        int valid = 0;
        while (valid < c && !server_eos(sv, dr[j][valid]) &&
               grammar_state_accept(ln->gram_tmp, sv->gram.vt, dr[j][valid]))
          valid++;
        c = valid;
      }
    }
    cap[j] = c;
  }
  uint32_t rows = (uint32_t)n;
  for (int j = 0; j < n; j++)
    rows += (uint32_t)force_take[j];
  slack = draft_width_budget(&sv->draft_widths, (uint32_t)n, rows, kd, cap, cf[0], OSMOS_MAX_BLOCK, slack);
  draft_rank_alloc((uint32_t)n, kd, cap, cf[0], OSMOS_MAX_BLOCK, slack, take);
  round_trim_draft_pages(m, go, n, need1 + force_extra_p, cf, take);

  /* Stable-group normal unconstrained lanes by sampling params (greedy first, then identical sampled groups,
     preserving relative lane order), followed by constrained & THINK_FORCE lanes so unconstrained sampling coalesces
     identically as before */
  int order[MAX_LANES], n_ord = 0;
  bool placed[MAX_LANES] = {false};
  for (int j = 0; j < n; j++)
    if (go[j]->think_st != THINK_FORCE && !go[j]->gram_st && !osmos_sampled(&go[j]->g.samp))
      order[n_ord++] = j, placed[j] = true;
  for (int j = 0; j < n; j++)
  {
    if (placed[j] || go[j]->think_st == THINK_FORCE || go[j]->gram_st)
      continue;
    order[n_ord++] = j, placed[j] = true;
    for (int q = j + 1; q < n; q++)
      if (!placed[q] && go[q]->think_st != THINK_FORCE && !go[q]->gram_st &&
          multi_same_samp_params(&go[j]->g.samp, &go[q]->g.samp))
        order[n_ord++] = q, placed[q] = true;
  }
  for (int j = 0; j < n; j++)
    if (!placed[j])
      order[n_ord++] = j, placed[j] = true;
  for (int o = 0; o < n_ord; o++)
  {
    const int j = order[o];
    Lane *ln = go[j];
    const bool is_forced = ln->think_st == THINK_FORCE;
    const int k = is_forced ? force_take[j] : take[j];
    in[nin++] = (Entry){ln, total, k, oseq_position(ln->c->s), is_forced, is_forced ? force_rem[j] : 0};
    toks[total] = ln->t;
    if (k > 0)
    {
      if (is_forced)
      {
        const int32_t *fseq = ln->think_use_force2 ? ln->g.think_force2 : ln->g.think_force;
        memcpy(toks + total + 1, fseq + ln->think_force_pos, (size_t)k * sizeof *toks);
      }
      else
        memcpy(toks + total + 1, dr[j], (size_t)k * sizeof *toks);
    }
    for (int i = 0; i <= k; i++)
      seqs[total + i] = ln->c->s;
    total += k + 1;
  }
  if (!total || !run_batch(m, in, &nin, toks, seqs, &total))
    return;

  bool failed[MAX_LANES] = {false}, picked[MAX_LANES] = {false};
  int acc_cap[MAX_LANES] = {0};
  /* coalesce every contiguous run of normal greedy lanes OR same-parameter sampled lanes into one GPU launch */
  for (int j = 0; j < nin;)
  {
    if (in[j].forced || in[j].ln->gram_st)
    {
      j++;
      continue;
    }
    const bool sampled = osmos_sampled(&in[j].ln->g.samp);
    int end = j + 1;
    if (!sampled)
    {
      while (end < nin && !in[end].forced && !in[end].ln->gram_st && !osmos_sampled(&in[end].ln->g.samp))
        end++;
      const uint32_t row0 = (uint32_t)in[j].off;
      const uint32_t rows = (uint32_t)(in[end - 1].off + in[end - 1].k + 1 - in[j].off);
      char gerr[OSMOS_ERR] = "";
      if (osmos_greedy(sv->e, row0, rows, picks + row0, gerr))
        for (int q = j; q < end; q++)
          picked[q] = true;
    }
    else
    {
      while (end < nin && !in[end].forced && !in[end].ln->gram_st && osmos_sampled(&in[end].ln->g.samp) &&
             multi_same_samp_params(&in[j].ln->g.samp, &in[end].ln->g.samp))
        end++;
      if (end - j > 1)
      {
        uint64_t rseeds[MAX_LANES * (OSMOS_MAX_BLOCK + 1)], rpos[MAX_LANES * (OSMOS_MAX_BLOCK + 1)];
        const uint32_t row0 = (uint32_t)in[j].off;
        uint32_t nr = 0;
        for (int q = j; q < end; q++)
        {
          const uint64_t seed = in[q].ln->g.samp.seed, base = (uint64_t)in[q].ln->c->held.n + 1;
          for (int i = 0; i <= in[q].k; i++)
            rseeds[nr] = seed, rpos[nr] = base + (uint64_t)i, nr++;
        }
        char serr[OSMOS_ERR] = "";
        if (osmos_sample_rows(sv->e, row0, nr, &in[j].ln->g.samp, rseeds, rpos, picks + row0, serr))
          for (int q = j; q < end; q++)
            picked[q] = true;
      }
    }
    j = end;
  }
  for (int j = 0; j < nin; j++)
  {
    bool ok = true;
    if (in[j].forced)
    {
      if (in[j].k == (int)in[j].rem_force)
        ok = sample_forced_post(m, &in[j], toks, &picks[in[j].off + in[j].k]);
      else if (in[j].ln->gram_st)
        ok = verify_forced_grammar(m, &in[j], toks);
    }
    else
      ok = sample_lane_rows(m, &in[j], toks, picks, picked[j], &acc_cap[j]);
    if (!ok)
    {
      failed[j] = true, lane_fail(m, in[j].ln);
      if (m->fatal)
        return;
    }
  }

  const bool apart = osmos_reads_apart(sv->e);
  Settle st[MAX_LANES];
  OsmosSeq *seed_s[MAX_LANES];
  int32_t seed_from[MAX_LANES], seed_to[MAX_LANES];
  int seed_j[MAX_LANES], ns = 0;
  bool mid_emit = false;
  for (int j = 0; j < nin; j++)
  {
    Lane *ln = in[j].ln;
    if (failed[j] || !ln->g.spec)
      continue;
    if (in[j].forced)
    {
      const bool done_force = in[j].k == (int)in[j].rem_force;
      const int32_t next_t = done_force ? picks[in[j].off + in[j].k] : -1;
      const bool will_end = (done_force && server_eos(sv, next_t)) || ln->produced + in[j].k + 1 >= ln->limit ||
                            (uint32_t)oseq_position(ln->c->s) + 1 >= sv->max_ctx;
      if (!(will_end && apart))
        seed_j[ns] = j, seed_s[ns] = ln->c->s, seed_from[ns] = in[j].pos, seed_to[ns] = in[j].pos + in[j].k + 1, ns++;
      continue;
    }
    if (!settle_prepare(m, &in[j], toks, picks, acc_cap[j], &st[j], &mid_emit))
    {
      failed[j] = true;
      if (m->fatal)
        return;
      continue;
    }
    /* 0-ULP perf win: skip drafter seeding on finishing lanes when osmos_reads_apart discards decoded state */
    const int32_t next_t = st[j].forced_cut ? st[j].next_t : picks[in[j].off + st[j].acc];
    const bool will_end = st[j].end != NULL ||
                          (!st[j].forced_cut && (server_eos(sv, next_t) || ln->produced + 1 >= ln->limit ||
                                                 (uint32_t)oseq_position(ln->c->s) + 1 >= sv->max_ctx));
    if (st[j].keep > 0 && !(will_end && apart))
      seed_j[ns] = j, seed_s[ns] = ln->c->s, seed_from[ns] = in[j].pos, seed_to[ns] = in[j].pos + st[j].keep, ns++;
  }
  if (mid_emit && !multi_flush(m))
    ns = 0; /* stdout gone: no seeding, but every lane's settle still finished below - its held tokens its KV's, as
               the slots' set-aside at the end reads them */
  char serr[OSMOS_ERR] = "";
  if (ns && !oseq_seed_all(seed_s, seed_from, seed_to, (uint32_t)ns, serr))
    for (int q = 0; q < ns; q++)
    {
      const int j = seed_j[q];
      if (!oseq_seed(seed_s[q], seed_from[q], seed_to[q], in[j].ln->c->err))
      {
        lane_fail(m, in[j].ln), failed[j] = true;
        if (m->fatal)
          return;
      }
    }
  bool end_emit = false;
  for (int j = 0; j < nin; j++)
  {
    Lane *ln = in[j].ln;
    if (failed[j])
      continue;
    if (in[j].forced)
      settle_forced(m, &in[j], toks, picks, &end_emit);
    else if (ln->g.spec)
      settle_finish(m, &in[j], &st[j], toks, picks, &end_emit);
    else if (!ids_push(&ln->c->held, toks[in[j].off]))
      osmos_fail(ln->c->err, "out of memory"), lane_fail(m, ln);
    else
    {
      ln->t = picks[in[j].off];
      (void)multi_emit_pending(m, ln), end_emit = true;
    }
    if (m->fatal)
      return;
  }
  if (end_emit)
    (void)multi_flush(m);
}
