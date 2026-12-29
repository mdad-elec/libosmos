/* number and integer schemas: minimum, maximum and their exclusive forms, exactly, digit by digit (schema_impl.h) */
#include "schema_impl.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define INT_DIGITS  19 /* covers full signed 64-bit integer range (INT64_MIN..INT64_MAX) */
#define FRAC_DIGITS 20

/* one end of a range, its sign apart */
typedef struct Bound
{
  bool neg;                 /* below zero */
  bool excl;                /* the number itself is out */
  bool none;                /* no end on this side */
  char ip[INT_DIGITS + 2];  /* digits before the point, no zero first but "0" */
  char fr[FRAC_DIGITS + 2]; /* digits after it, no zero last */
} Bound;

/* text (a JSON number) as out's digits */
static bool read_decimal(const char *text, Bound *out)
{
  char digits[64];
  int n = 0, point = -1;
  const char *p = text + (*text == '-');
  for (; *p && *p != 'e' && *p != 'E'; p++)
  {
    if (*p == '.')
      point = n;
    else if (n < (int)sizeof digits && (n || *p != '0' || point >= 0))
      digits[n++] = *p;
    else if (n)
      return false;
  }
  const long exp10 = *p ? strtol(p + 1, NULL, 10) : 0;
  if (labs(exp10) > INT_DIGITS + FRAC_DIGITS)
    return false;
  const int ints = (point < 0 ? n : point) + (int)exp10; /* digits before the point: fewer than none are zeros after it */
  while (n && digits[n - 1] == '0')
    n--;
  int first = 0;
  while (first < n && digits[first] == '0')
    first++;
  if (n > first && (ints - first > INT_DIGITS || n - ints > FRAC_DIGITS))
    return false;
  int ni = 0, nf = 0;
  for (int i = first; n > first && i < ints; i++)
    out->ip[ni++] = i < n ? digits[i] : '0';
  for (int i = ints; n > first && i < n; i++)
    out->fr[nf++] = i < 0 ? '0' : digits[i];
  if (!ni)
    out->ip[ni++] = '0';
  out->ip[ni] = out->fr[nf] = '\0';
  out->neg = *text == '-' && n > first;
  return true;
}

static int cmp_bound(const Bound *a, const Bound *b)
{
  if (a->neg != b->neg)
    return a->neg ? -1 : 1;
  const size_t na = strlen(a->ip), nb = strlen(b->ip);
  int c = na != nb ? (na < nb ? -1 : 1) : strcmp(a->ip, b->ip);
  c = c ? c : strcmp(a->fr, b->fr);
  return a->neg ? -c : c;
}

/* j (a JSON number) as a decimal Bound, exact to shortest IEEE-754 round-trip for floats */
static bool read_num_ex(SchemaCtx *ctx, const char *kw, const Json *j, bool integer, bool report_err, Bound *out)
{
  if (j->type != JSON_INT && j->type != JSON_FLOAT)
  {
    if (report_err)
      schema_fail(ctx, "schema: '%s' must be a number", kw);
    return false;
  }
  if (j->type == JSON_INT)
  {
    if (!read_decimal(j->s, out))
    {
      if (report_err)
        schema_fail(ctx, "schema: '%s' is out of the supported range", kw);
      return false;
    }
    return true;
  }
  if (!isfinite(j->f) || (integer && fabs(j->f) >= 9007199254740992.0))
  {
    if (report_err)
      schema_fail(ctx, "schema: '%s' is out of the supported range", kw);
    return false;
  }
  JsonBuf jb = {0};
  json_dump(&jb, j);
  if (jb.oom || !jb.p)
  {
    free(jb.p);
    if (report_err)
      schema_fail(ctx, "schema: out of memory");
    return false;
  }
  const bool ok = read_decimal(jb.p, out);
  free(jb.p);
  if (!ok && report_err)
    schema_fail(ctx, "schema: '%s' is out of the supported range", kw);
  return ok;
}

bool schema_cmp_num(SchemaCtx *ctx, const char *kw, const Json *a, const Json *b, int *out)
{
  Bound ba = {0}, bb = {0};
  if (!read_num_ex(ctx, kw, a, false, true, &ba) || !read_num_ex(ctx, kw, b, false, true, &bb))
    return false;
  *out = cmp_bound(&ba, &bb);
  return true;
}

bool schema_num_equal(const Json *a, const Json *b)
{
  Bound ba = {0}, bb = {0};
  if (read_num_ex(NULL, "", a, false, false, &ba) && read_num_ex(NULL, "", b, false, false, &bb))
    return cmp_bound(&ba, &bb) == 0;
  if (a->type == JSON_INT && b->type == JSON_INT)
    return strcmp(a->s, b->s) == 0;
  const double da = a->type == JSON_INT ? strtod(a->s, NULL) : a->f;
  const double db = b->type == JSON_INT ? strtod(b->s, NULL) : b->f;
  return da == db;
}

/* schema's end on one side (side 1: lower, -1: upper), the tighter of kw and its exclusive form */
static bool read_bound(SchemaCtx *ctx, const Json *schema, const char *kw, const char *excl_kw, int side, bool integer,
                       bool report_err, Bound *out)
{
  *out = (Bound){.none = true};
  for (int excl = 0; excl < 2; excl++)
  {
    const char *k = excl ? excl_kw : kw;
    const Json *j = json_get(schema, k);
    if (!j)
      continue;
    Bound b = {.excl = excl};
    if (!read_num_ex(ctx, k, j, integer, report_err, &b))
      return false;
    if (out->none || cmp_bound(&b, out) * side >= 0)
      *out = b;
  }
  return true;
}

bool schema_num_ranges_disjoint(SchemaCtx *ctx, const Json *a, const Json *b)
{
  Bound la, ha, lb, hb;
  if (!read_bound(ctx, a, "minimum", "exclusiveMinimum", 1, false, false, &la) ||
      !read_bound(ctx, a, "maximum", "exclusiveMaximum", -1, false, false, &ha) ||
      !read_bound(ctx, b, "minimum", "exclusiveMinimum", 1, false, false, &lb) ||
      !read_bound(ctx, b, "maximum", "exclusiveMaximum", -1, false, false, &hb))
    return false;
  if (!ha.none && !lb.none)
  {
    const int c = cmp_bound(&ha, &lb);
    if (c < 0 || (c == 0 && (ha.excl || lb.excl)))
      return true;
  }
  if (!hb.none && !la.none)
  {
    const int c = cmp_bound(&hb, &la);
    if (c < 0 || (c == 0 && (hb.excl || la.excl)))
      return true;
  }
  return false;
}

/* the numbers of one sign from lo to hi, by their size: a digit at a time, knowing whether those so far are still lo's
   own (on_lo) and hi's (on_hi). once they are neither, any digit may follow */
typedef struct Range
{
  SchemaCtx *ctx;
  const Bound *lo, *hi;
  bool integer;
  size_t len; /* digits before the point */
} Range;

enum
{
  NOTHING = -2, /* no number is left */
  DONE = -3,    /* the number ends here */
};

static int32_t int_digits(const Range *r, size_t at, bool on_lo, bool on_hi);
static int32_t frac_digits(const Range *r, size_t at, bool on_lo, bool on_hi);

/* the digits before the point, or after it (frac), from the at-th on */
static int32_t next_digits(const Range *r, bool frac, size_t at, bool on_lo, bool on_hi)
{
  return frac ? frac_digits(r, at, on_lo, on_hi) : int_digits(r, at, on_lo, on_hi);
}

static void put_digit(const Range *r, int32_t rule, char from, char to)
{
  GramByteClass c;
  gram_class_clear(&c);
  gram_class_set_range(&c, (uint8_t)from, (uint8_t)to);
  gram_build_put(r->ctx->b, rule, gram_elem_class(gram_build_add_class(r->ctx->b, &c)));
}

/* the rest of a number `at` digits in, whatever they are */
static void put_any(const Range *r, int32_t rule, bool frac, size_t at)
{
  for (; !frac && at < r->len; at++)
    put_digit(r, rule, '0', '9');
  if (frac || !r->integer)
    gram_build_put(r->ctx->b, rule, gram_elem_rule(schema_prim(r->ctx, frac ? PRIM_DIGITS : PRIM_FRACTION)));
}

static void add_digit(const Range *r, int32_t rule, char digit, int32_t rest)
{
  if (rest == NOTHING)
    return;
  gram_build_alt(r->ctx->b, rule);
  put_digit(r, rule, digit, digit);
  if (rest != DONE)
    gram_build_put(r->ctx->b, rule, gram_elem_rule(rest));
}

/* the number may end (ends), or the at-th digit is lo's (a), hi's (b) or one between them */
static int32_t digit_rule(const Range *r, bool frac, size_t at, bool on_lo, bool on_hi, char a, char b, bool ends)
{
  GrammarBuilder *g = r->ctx->b;
  const bool one = on_lo && on_hi && a == b;
  const int32_t as_lo = on_lo ? next_digits(r, frac, at + 1u, true, one) : NOTHING;
  const int32_t as_hi = on_hi && !one ? next_digits(r, frac, at + 1u, false, true) : NOTHING;
  const char from = (char)(a + on_lo), to = (char)(b - on_hi);
  if (!ends && as_lo == NOTHING && as_hi == NOTHING && from > to)
    return NOTHING;
  const int32_t rule = gram_build_rule(g);
  if (ends)
    gram_build_alt(g, rule);
  add_digit(r, rule, a, as_lo);
  add_digit(r, rule, b, as_hi);
  if (from > to)
    return rule;
  gram_build_alt(g, rule);
  put_digit(r, rule, from, to);
  put_any(r, rule, frac, at + 1u);
  return rule;
}

/* whether the number may end after `at` digits of its fraction */
static bool may_end(const Range *r, size_t at, bool on_lo, bool on_hi)
{
  return (!on_lo || (at >= strlen(r->lo->fr) && !r->lo->excl)) && (!on_hi || at < strlen(r->hi->fr) || !r->hi->excl);
}

static int32_t int_digits(const Range *r, size_t at, bool on_lo, bool on_hi)
{
  if (!gram_build_ok(r->ctx->b))
    return -1;
  if (at < r->len)
    return digit_rule(r, false, at, on_lo, on_hi, on_lo ? r->lo->ip[at] : at ? '0' : '1',
                      on_hi ? r->hi->ip[at] : '9', false);
  const bool ends = may_end(r, 0, on_lo, on_hi);
  if (r->integer)
    return ends ? DONE : NOTHING;
  const int32_t frac = frac_digits(r, 0, on_lo, on_hi);
  if (frac == NOTHING)
    return ends ? DONE : NOTHING;
  const int32_t rule = gram_build_rule(r->ctx->b);
  if (ends)
    gram_build_alt(r->ctx->b, rule);
  GRAM_ALT(r->ctx->b, rule, gram_build_text(r->ctx->b, "."), gram_elem_rule(frac));
  return rule;
}

static int32_t frac_digits(const Range *r, size_t at, bool on_lo, bool on_hi)
{
  if (!gram_build_ok(r->ctx->b))
    return -1;
  /* past a bound's digits; at least one follows the point */
  if (at && on_hi && at >= strlen(r->hi->fr))
    return r->hi->excl ? NOTHING : schema_prim(r->ctx, PRIM_ZEROS);
  if (at && on_lo && !on_hi && at >= strlen(r->lo->fr))
    return schema_prim(r->ctx, r->lo->excl ? PRIM_NOT_ZERO : PRIM_DIGITS);
  const char a = on_lo && at < strlen(r->lo->fr) ? r->lo->fr[at] : '0';
  const char b = !on_hi ? '9' : at < strlen(r->hi->fr) ? r->hi->fr[at] : '0';
  return digit_rule(r, true, at, on_lo, on_hi, a, b, at && may_end(r, at, on_lo, on_hi));
}

/* rule's alternatives for the numbers of r, by how many digits they have before the point */
static bool add_range(Range r, int32_t rule, const char *sign)
{
  GrammarBuilder *b = r.ctx->b;
  const size_t n_lo = strlen(r.lo->ip), n_hi = r.hi->none ? n_lo + 1u : strlen(r.hi->ip);
  bool any = false;
  for (r.len = n_lo; r.len <= n_hi; r.len++)
  {
    const bool on_lo = r.len == n_lo, on_hi = !r.hi->none && r.len == n_hi;
    const int32_t sub = on_lo || on_hi ? int_digits(&r, 0, on_lo, on_hi) : DONE;
    if (sub == NOTHING)
      continue;
    any = true;
    gram_build_alt(b, rule);
    if (*sign)
      gram_build_put(b, rule, gram_build_text(b, sign));
    if (sub != DONE)
    {
      gram_build_put(b, rule, gram_elem_rule(sub));
      continue;
    }
    put_digit(&r, rule, '1', '9');
    if (r.hi->none) /* this many digits, or more */
      gram_build_put(b, rule, gram_elem_rule(schema_prim(r.ctx, PRIM_DIGITS)));
    put_any(&r, rule, false, 1);
  }
  return any;
}

int32_t schema_compile_number(SchemaCtx *ctx, const Json *schema, bool integer)
{
  Bound lo, hi;
  if (!read_bound(ctx, schema, "minimum", "exclusiveMinimum", 1, integer, true, &lo) ||
      !read_bound(ctx, schema, "maximum", "exclusiveMaximum", -1, integer, true, &hi))
    return -1;
  if (lo.none && hi.none)
    return schema_prim(ctx, integer ? PRIM_INTEGER : PRIM_NUMBER);
  const int c = lo.none || hi.none ? -1 : cmp_bound(&lo, &hi);
  const Bound zero = {.ip = "0"}, below = {.ip = "0", .excl = true};
  const bool lo_up = !lo.none && !lo.neg, hi_down = !hi.none && hi.neg;
  const int32_t rule = gram_build_rule(ctx->b);
  bool any = false;
  if (c < 0 || (c == 0 && !lo.excl && !hi.excl))
  {
    if (!lo_up)
      any |= add_range((Range){.ctx = ctx, .lo = hi_down ? &hi : &below, .hi = &lo, .integer = integer}, rule, "-");
    if (!hi_down)
      any |= add_range((Range){.ctx = ctx, .lo = lo_up ? &lo : &zero, .hi = &hi, .integer = integer}, rule, "");
  }
  if (!any)
    schema_fail(ctx, "schema: empty range: no number from minimum to maximum");
  return rule;
}
