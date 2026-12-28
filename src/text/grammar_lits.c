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

static void add_seq(GrammarBuilder *b, int32_t rule, const char *s, size_t len, const GramElem *tail, uint32_t n_tail)
{
  gram_build_alt(b, rule);
  if (len)
    gram_build_put(b, rule, gram_build_lit(b, s, len));
  for (uint32_t i = 0; i < n_tail; i++)
    gram_build_put(b, rule, tail[i]);
}

/* alts[0..n), sorted and alike in their first `at` bytes, as rule's alternatives from there on */
static void add_range(GrammarBuilder *b, int32_t rule, const GramLitAlt *const *alts, size_t n, size_t at)
{
  size_t i = 0;
  for (; i < n && alts[i]->len == at; i++)
    add_seq(b, rule, NULL, 0, alts[i]->tail, alts[i]->n_tail);
  while (i < n && gram_build_ok(b))
  {
    size_t end = i + 1u;
    while (end < n && alts[end]->s[at] == alts[i]->s[at])
      end++;
    const GramLitAlt *first = alts[i], *last = alts[end - 1u];
    if (end - i == 1u)
      add_seq(b, rule, first->s + at, first->len - at, first->tail, first->n_tail);
    else
    {
      size_t to = at + 1u;
      while (to < first->len && to < last->len && first->s[to] == last->s[to])
        to++;
      const int32_t rest = gram_build_rule(b);
      GRAM_ALT(b, rule, gram_build_lit(b, first->s + at, to - at), gram_elem_rule(rest));
      add_range(b, rest, alts + i, end - i, to);
    }
    i = end;
  }
}

bool gram_build_add_lit_alts(GrammarBuilder *b, int32_t rule, const GramLitAlt *alts, size_t n)
{
  if (!n)
    return gram_build_ok(b);
  const GramLitAlt **order = malloc(n * sizeof *order);
  if (!order)
    return gram_build_fail(b, "grammar: out of memory"), false;
  for (size_t i = 0; i < n; i++)
    order[i] = &alts[i];
  qsort(order, n, sizeof *order, cmp_alt);
  add_range(b, rule, order, n, 0);
  free(order);
  return gram_build_ok(b);
}
