/* the stack sets a grammar reaches byte by byte, each byte from each stepped once: the vocabulary walk meets the same few
   sets over and over (grammar_impl.h) */
#include "grammar_impl.h"

#include <stdlib.h>
#include <string.h>

/* hard cap on states and resident heap bytes per lane (never exceeds 16 MiB even on max-width stack sets) */
#define DFA_MAX_STATES  8192u
#define DFA_INIT_STATES 64u
#define DFA_MAX_BYTES   (16u << 20)

void gram_dfa_free(GramDfa *d)
{
  for (uint32_t i = 0; i < d->n; i++)
    gram_ss_free(d->states[i]), free(d->states[i]);
  free(d->states), free(d->next), free(d->slots);
  memset(d, 0, sizeof *d);
}

void gram_dfa_reset(GramDfa *d, uint64_t ir_uid)
{
  gram_dfa_free(d);
  d->ir_uid = ir_uid;
}

static bool dfa_grow(GramDfa *d)
{
  const uint32_t cap = d->cap ? d->cap * 2u : DFA_INIT_STATES, n_slots = cap * 2u;
  GramStackSet **ns = realloc(d->states, cap * sizeof *ns);
  if (ns)
    d->states = ns;
  int32_t(*nx)[256] = realloc(d->next, cap * sizeof *nx);
  if (nx)
    d->next = nx;
  uint32_t *sl = calloc(n_slots, sizeof *sl);
  if (!ns || !nx || !sl)
    return free(sl), false;
  free(d->slots);
  d->slots = sl, d->n_slots = n_slots, d->cap = cap;
  for (uint32_t i = 0; i < d->n; i++)
  {
    uint32_t k = (uint32_t)(d->states[i]->hash & (n_slots - 1u));
    while (sl[k])
      k = (k + 1u) & (n_slots - 1u);
    sl[k] = i + 1u;
  }
  return true;
}

static size_t dfa_table_bytes(uint32_t cap)
{
  return (size_t)cap * (sizeof(GramStackSet *) + sizeof(int32_t[256]) + 2u * sizeof(uint32_t));
}

static size_t ss_alloc_bytes(uint32_t n_frames)
{
  uint32_t cap = 64u;
  while (cap < n_frames)
    cap *= 2u;
  return sizeof(GramStackSet) + (size_t)cap * sizeof(GramFrame);
}

int32_t gram_dfa_state(GramDfa *d, const GramStackSet *ss)
{
  if (d->n_slots)
  {
    uint32_t k = (uint32_t)(ss->hash & (d->n_slots - 1u));
    for (; d->slots[k]; k = (k + 1u) & (d->n_slots - 1u))
      if (gram_ss_equal(d->states[d->slots[k] - 1u], ss))
        return (int32_t)d->slots[k] - 1;
  }
  if (d->n == DFA_MAX_STATES)
    return GRAM_DFA_FULL;
  const uint32_t next_cap = d->n == d->cap ? (d->cap ? d->cap * 2u : DFA_INIT_STATES) : d->cap;
  const size_t grow_b = d->n == d->cap ? dfa_table_bytes(next_cap) - dfa_table_bytes(d->cap) : 0u;
  const size_t sb = ss_alloc_bytes(ss->off[ss->n_stacks]);
  if (grow_b > DFA_MAX_BYTES || sb > DFA_MAX_BYTES - grow_b || d->bytes > DFA_MAX_BYTES - grow_b - sb)
    return GRAM_DFA_FULL;
  if (d->n == d->cap && !dfa_grow(d))
    return GRAM_DFA_OOM;
  uint32_t k = (uint32_t)(ss->hash & (d->n_slots - 1u));
  while (d->slots[k])
    k = (k + 1u) & (d->n_slots - 1u);
  GramStackSet *s = calloc(1, sizeof *s);
  if (!s || !gram_ss_copy(s, ss))
    return free(s), GRAM_DFA_OOM;
  for (int b = 0; b < 256; b++)
    d->next[d->n][b] = GRAM_DFA_UNKNOWN;
  d->states[d->n] = s;
  d->slots[k] = d->n + 1u;
  d->bytes += grow_b + sb;
  return (int32_t)d->n++;
}

int32_t gram_dfa_step(GramDfa *d, const GrammarIr *ir, int32_t from, uint8_t byte)
{
  const int32_t known = d->next[from][byte];
  if (known != GRAM_DFA_UNKNOWN)
    return known;
  GramStackSet to = {0};
  int32_t id = GRAM_DFA_OOM;
  if (gram_ss_step_byte(ir, d->states[from], byte, &to))
    id = to.overflowed ? GRAM_DFA_OVERFLOW : (to.n_stacks || to.can_stop) ? gram_dfa_state(d, &to) : GRAM_DFA_DEAD;
  gram_ss_free(&to);
  if (id >= 0 || id == GRAM_DFA_DEAD || id == GRAM_DFA_OVERFLOW)
    d->next[from][byte] = id;
  return id;
}
