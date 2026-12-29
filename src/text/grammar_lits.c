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

/* alts[0..n), sorted and alike in their first `at` bytes, as rule's alternatives from there on (iterative) */
typedef struct LitJob
{
  int32_t rule;
  size_t lo, hi, at;
} LitJob;

bool gram_build_add_lit_alts(GrammarBuilder *b, int32_t rule, const GramLitAlt *alts, size_t n)
{
  if (!b || !gram_build_ok(b))
    return false;
  if (!n)
    return true;
  if (!alts)
    return gram_build_fail(b, "grammar: null literal alternatives"), false;
  const GramLitAlt **order = malloc(n * sizeof *order);
  size_t cap = 64u, sp = 0;
  LitJob *stk = malloc(cap * sizeof *stk);
  if (!order || !stk)
    return free(order), free(stk), gram_build_fail(b, "grammar: out of memory"), false;
  for (size_t i = 0; i < n; i++)
    order[i] = &alts[i];
  qsort(order, n, sizeof *order, cmp_alt);
  stk[sp++] = (LitJob){rule, 0, n, 0};
  while (sp > 0 && gram_build_ok(b))
  {
    const LitJob job = stk[--sp];
    size_t i = job.lo;
    for (; i < job.hi && order[i]->len == job.at; i++)
      add_seq(b, job.rule, NULL, 0, order[i]->tail, order[i]->n_tail);
    while (i < job.hi && gram_build_ok(b))
    {
      size_t end = i + 1u;
      while (end < job.hi && order[end]->s[job.at] == order[i]->s[job.at])
        end++;
      const GramLitAlt *first = order[i], *last = order[end - 1u];
      if (end - i == 1u)
        add_seq(b, job.rule, first->s + job.at, first->len - job.at, first->tail, first->n_tail);
      else
      {
        size_t to = job.at + 1u;
        while (to < first->len && to < last->len && first->s[to] == last->s[to])
          to++;
        const int32_t rest = gram_build_rule(b);
        GRAM_ALT(b, job.rule, gram_build_lit(b, first->s + job.at, to - job.at), gram_elem_rule(rest));
        if (sp == cap)
        {
          const size_t nc = cap * 2u;
          LitJob *ns = realloc(stk, nc * sizeof *ns);
          if (!ns)
          {
            gram_build_fail(b, "grammar: out of memory");
            break;
          }
          stk = ns, cap = nc;
        }
        stk[sp++] = (LitJob){rest, i, end, to};
      }
      i = end;
    }
  }
  free(stk), free(order);
  return gram_build_ok(b);
}
