/* literal alternatives sharing their prefixes: a set of n strings opens one parser stack a distinct next byte, not n
   (grammar.h) */
#include "grammar_impl.h"

#include <stdlib.h>
#include <string.h>

static int cmp_alt(const void *a, const void *b)
{
  const GramLitAlt *x = *(const GramLitAlt *const *)a, *y = *(const GramLitAlt *const *)b;
  const size_t n = x->len < y->len ? x->len : y->len;
  const int c = n ? memcmp(x->s, y->s, n) : 0;
  if (c)
    return c;
  if (x->len != y->len)
    return x->len < y->len ? -1 : 1;
  return (x > y) - (x < y);
}

static bool add_seq(GrammarBuilder *b, int32_t rule, const char *s, size_t len, const GramElem *tail, uint32_t n_tail)
{
  GramElem *seq = malloc((n_tail + 1u) * sizeof *seq);
  if (!seq)
    return false;
  uint32_t n = 0;
  if (len)
    seq[n++] = gram_build_lit(b, s, len);
  if (n_tail)
    memcpy(seq + n, tail, n_tail * sizeof *seq), n += n_tail;
  const bool ok = gram_build_add_alt(b, rule, seq, n);
  free(seq);
  return ok;
}

/* alts[0..n), sorted and alike in their first `at` bytes, as rule's alternatives from there on */
static bool add_range(GrammarBuilder *b, int32_t rule, const GramLitAlt *const *alts, size_t n, size_t at)
{
  size_t i = 0;
  for (; i < n && alts[i]->len == at; i++)
    if (!add_seq(b, rule, NULL, 0, alts[i]->tail, alts[i]->n_tail))
      return false;
  while (i < n)
  {
    size_t end = i + 1u;
    while (end < n && alts[end]->s[at] == alts[i]->s[at])
      end++;
    const GramLitAlt *first = alts[i], *last = alts[end - 1u];
    if (end - i == 1u)
    {
      if (!add_seq(b, rule, first->s + at, first->len - at, first->tail, first->n_tail))
        return false;
    }
    else
    {
      size_t to = at + 1u;
      while (to < first->len && to < last->len && first->s[to] == last->s[to])
        to++;
      const int32_t rest = gram_build_rule(b);
      if (rest < 0)
        return false;
      const GramElem e = gram_elem_rule(rest);
      if (!add_seq(b, rule, first->s + at, to - at, &e, 1) || !add_range(b, rest, alts + i, end - i, to))
        return false;
    }
    i = end;
  }
  return true;
}

bool gram_build_add_lit_alts(GrammarBuilder *b, int32_t rule, const GramLitAlt *alts, size_t n)
{
  if (!n)
    return true;
  const GramLitAlt **order = malloc(n * sizeof *order);
  if (!order)
    return false;
  for (size_t i = 0; i < n; i++)
    order[i] = &alts[i];
  qsort(order, n, sizeof *order, cmp_alt);
  const bool ok = add_range(b, rule, order, n, 0);
  free(order);
  return ok;
}
