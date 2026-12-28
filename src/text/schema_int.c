/* Exact decimal bound parser & integer range CFG compiler (schema_num_impl.h) */
#include "schema_num_impl.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Exact Non-Negative Decimal Representation ---- */

int schema_dec_cmp_mag(uint64_t ip_a, const char *fa, uint8_t la, uint64_t ip_b, const char *fb, uint8_t lb)
{
  if (ip_a != ip_b)
    return ip_a < ip_b ? -1 : 1;
  const uint8_t m = la > lb ? la : lb;
  for (uint8_t i = 0; i < m; i++)
  {
    const char da = i < la ? fa[i] : '0';
    const char db = i < lb ? fb[i] : '0';
    if (da != db)
      return da < db ? -1 : 1;
  }
  return 0;
}

int schema_dec_cmp(const DecVal *a, const DecVal *b)
{
  if (a->neg != b->neg)
    return a->neg ? -1 : 1;
  const int c = schema_dec_cmp_mag(a->ip, a->frac, a->flen, b->ip, b->frac, b->flen);
  return a->neg ? -c : c;
}

static bool dec_is_zero(const DecVal *v) { return v->ip == 0 && v->flen == 0; }

/* Parse decimal string (optional '-', digits, optional '.digits', optional 'e/E[+-]exp') into exact DecVal */
static bool parse_dec_str(const char *s, DecVal *out)
{
  memset(out, 0, sizeof *out);
  if (!s || !*s)
    return false;
  const char *p = s;
  bool neg = false;
  if (*p == '-')
    neg = true, p++;
  else if (*p == '+')
    p++;

  char digits[64];
  int nd = 0;
  int frac_digits = 0;
  bool seen_dot = false;
  while (*p && *p != 'e' && *p != 'E')
  {
    if (*p == '.')
    {
      if (seen_dot)
        return false;
      seen_dot = true;
      p++;
      continue;
    }
    if (*p < '0' || *p > '9')
      return false;
    if (nd < 60)
      digits[nd++] = *p;
    if (seen_dot)
      frac_digits++;
    p++;
  }
  if (nd == 0)
    return false;

  long exp10 = 0;
  if (*p == 'e' || *p == 'E')
  {
    p++;
    char *ep = NULL;
    exp10 = strtol(p, &ep, 10);
    if (!ep || *ep != '\0' || exp10 < -18 || exp10 > 18)
      return false;
  }

  /* Decimal point position relative to digits[0..nd): int_len digits before dot */
  const long int_len = (long)nd - (long)frac_digits + exp10;
  if (int_len > 18)
    return false; /* outside safe uint64 decimal range */

  /* Extract integer part */
  uint64_t ip = 0;
  for (long i = 0; i < int_len; i++)
  {
    const int d = (i >= 0 && i < nd) ? (digits[i] - '0') : 0;
    if (ip > (UINT64_MAX - 9u) / 10u)
      return false;
    ip = ip * 10u + (uint64_t)d;
  }

  /* Extract fractional part */
  char frac[24];
  uint8_t fl = 0;
  const long frac_start = int_len;
  const long frac_end = nd > frac_start ? nd : frac_start;
  for (long i = frac_start; i < frac_end; i++)
  {
    const char ch = (i >= 0 && i < nd) ? digits[i] : '0';
    if (fl < 20)
      frac[fl++] = ch;
    else if (ch != '0')
      return false; /* precision past 20 fractional digits */
  }
  while (fl > 0 && frac[fl - 1u] == '0')
    fl--;
  frac[fl] = '\0';

  out->ip = ip;
  out->flen = fl;
  memcpy(out->frac, frac, fl + 1u);
  out->neg = neg && !dec_is_zero(out);
  return true;
}

bool schema_parse_json_dec(SchemaCtx *ctx, const Json *j, const char *kw, DecVal *out)
{
  if (!j)
    return false;
  if (j->type == JSON_INT)
  {
    if (!parse_dec_str(j->s, out))
      return schema_fail(ctx, "schema: %s integer bound out of supported range", kw), false;
    return true;
  }
  if (j->type == JSON_FLOAT)
  {
    if (!isfinite(j->f))
      return schema_fail(ctx, "schema: %s bound must be finite", kw), false;
    if (fabs(j->f) > 1e15)
      return schema_fail(ctx, "schema: %s bound exceeds supported decimal range [-1e15, 1e15]", kw), false;
    char buf[64];
    snprintf(buf, sizeof buf, "%.15g", j->f);
    if (!parse_dec_str(buf, out))
      return schema_fail(ctx, "schema: %s bound '%s' could not be represented in decimal", kw, buf), false;
    return true;
  }
  schema_fail(ctx, "schema: '%s' must be a number", kw);
  return false;
}

/* ---- Exact Unsigned Positive Integer Range Compiler [A, B] (A >= 1) ---- */

static bool add_digit_repeat(SchemaCtx *ctx, GramElem *elems, uint32_t *n, uint32_t cap, uint32_t count)
{
  const int32_t rd = schema_r_digit(ctx);
  if (rd < 0)
    return false;
  for (uint32_t i = 0; i < count; i++)
  {
    if (*n >= cap)
      return schema_fail(ctx, "schema: integer bound too wide"), false;
    elems[(*n)++] = gram_elem_rule(rd);
  }
  return true;
}

/* Match exact length (len - pos) digits with value >= s[pos..len) */
static int32_t compile_ge_len(SchemaCtx *ctx, const char *s, size_t pos, size_t len)
{
  const int32_t r = gram_build_rule(ctx->b);
  if (r < 0)
    return -1;
  const unsigned d = (unsigned)(uint8_t)s[pos];
  if (pos + 1u == len)
  {
    const int32_t cls = schema_byte_range_class(ctx, d, '9');
    if (cls < 0)
      return -1;
    const GramElem e = gram_elem_class(cls);
    return gram_build_add_alt(ctx->b, r, &e, 1) ? r : -1;
  }
  /* Alt 1: exact digit d + ge(pos+1) */
  const int32_t sub = compile_ge_len(ctx, s, pos + 1u, len);
  if (sub < 0)
    return -1;
  const GramElem e1[2] = {gram_build_lit(ctx->b, &s[pos], 1), gram_elem_rule(sub)};
  if (!gram_build_add_alt(ctx->b, r, e1, 2))
    return -1;
  /* Alt 2: [d+1 .. '9'] + (len-pos-1) arbitrary digits */
  if (d < '9')
  {
    const int32_t cls = schema_byte_range_class(ctx, d + 1u, '9');
    if (cls < 0)
      return -1;
    GramElem e2[32];
    uint32_t n = 0;
    e2[n++] = gram_elem_class(cls);
    if (!add_digit_repeat(ctx, e2, &n, 32, (uint32_t)(len - pos - 1u)))
      return -1;
    if (!gram_build_add_alt(ctx->b, r, e2, n))
      return -1;
  }
  return r;
}

/* Match exact length (len - pos) digits with first digit >= min_d and value <= s[pos..len) */
static int32_t compile_le_len(SchemaCtx *ctx, const char *s, size_t pos, size_t len, unsigned min_d)
{
  const int32_t r = gram_build_rule(ctx->b);
  if (r < 0)
    return -1;
  const unsigned d = (unsigned)(uint8_t)s[pos];
  if (pos + 1u == len)
  {
    const int32_t cls = schema_byte_range_class(ctx, min_d, d);
    if (cls < 0)
      return -1;
    const GramElem e = gram_elem_class(cls);
    return gram_build_add_alt(ctx->b, r, &e, 1) ? r : -1;
  }
  /* Alt 1: [min_d .. d-1] + (len-pos-1) arbitrary digits */
  if (min_d < d)
  {
    const int32_t cls = schema_byte_range_class(ctx, min_d, d - 1u);
    if (cls < 0)
      return -1;
    GramElem e1[32];
    uint32_t n = 0;
    e1[n++] = gram_elem_class(cls);
    if (!add_digit_repeat(ctx, e1, &n, 32, (uint32_t)(len - pos - 1u)))
      return -1;
    if (!gram_build_add_alt(ctx->b, r, e1, n))
      return -1;
  }
  /* Alt 2: exact digit d + le(pos+1, '0') */
  const int32_t sub = compile_le_len(ctx, s, pos + 1u, len, '0');
  if (sub < 0)
    return -1;
  const GramElem e2[2] = {gram_build_lit(ctx->b, &s[pos], 1), gram_elem_rule(sub)};
  return gram_build_add_alt(ctx->b, r, e2, 2) ? r : -1;
}

/* Match exact length (len - pos) digits in [sa[pos..], sb[pos..]] (equal length, sa <= sb) */
static int32_t compile_same_len_range(SchemaCtx *ctx, const char *sa, const char *sb, size_t pos, size_t len)
{
  const int32_t r = gram_build_rule(ctx->b);
  if (r < 0)
    return -1;
  /* Collapse any shared leading prefix into one literal */
  size_t p = pos;
  while (p < len && sa[p] == sb[p])
    p++;
  if (p == len)
  {
    const GramElem lit = gram_build_lit(ctx->b, sa + pos, len - pos);
    return gram_build_add_alt(ctx->b, r, &lit, 1) ? r : -1;
  }
  if (p > pos)
  {
    const int32_t tail = compile_same_len_range(ctx, sa, sb, p, len);
    if (tail < 0)
      return -1;
    const GramElem e[2] = {gram_build_lit(ctx->b, sa + pos, p - pos), gram_elem_rule(tail)};
    return gram_build_add_alt(ctx->b, r, e, 2) ? r : -1;
  }
  const unsigned da = (unsigned)(uint8_t)sa[pos];
  const unsigned db = (unsigned)(uint8_t)sb[pos];
  if (pos + 1u == len)
  {
    const int32_t cls = schema_byte_range_class(ctx, da, db);
    if (cls < 0)
      return -1;
    const GramElem e = gram_elem_class(cls);
    return gram_build_add_alt(ctx->b, r, &e, 1) ? r : -1;
  }
  /* 1. da + ge(sa[pos+1..]) */
  const int32_t sub_lo = compile_ge_len(ctx, sa, pos + 1u, len);
  if (sub_lo < 0)
    return -1;
  const GramElem e_lo[2] = {gram_build_lit(ctx->b, &sa[pos], 1), gram_elem_rule(sub_lo)};
  if (!gram_build_add_alt(ctx->b, r, e_lo, 2))
    return -1;
  /* 2. [da+1 .. db-1] + arbitrary digits */
  if (da + 1u < db)
  {
    const int32_t cls = schema_byte_range_class(ctx, da + 1u, db - 1u);
    if (cls < 0)
      return -1;
    GramElem e_mid[32];
    uint32_t n = 0;
    e_mid[n++] = gram_elem_class(cls);
    if (!add_digit_repeat(ctx, e_mid, &n, 32, (uint32_t)(len - pos - 1u)))
      return -1;
    if (!gram_build_add_alt(ctx->b, r, e_mid, n))
      return -1;
  }
  /* 3. db + le(sb[pos+1..], '0') */
  const int32_t sub_hi = compile_le_len(ctx, sb, pos + 1u, len, '0');
  if (sub_hi < 0)
    return -1;
  const GramElem e_hi[2] = {gram_build_lit(ctx->b, &sb[pos], 1), gram_elem_rule(sub_hi)};
  return gram_build_add_alt(ctx->b, r, e_hi, 2) ? r : -1;
}

/* Compile positive decimal integer in [lo, hi] (lo >= 1; if !has_hi, [lo, +inf)) */
int32_t schema_compile_pos_uint_range(SchemaCtx *ctx, uint64_t lo, bool has_hi, uint64_t hi)
{
  const int32_t r = gram_build_rule(ctx->b);
  if (r < 0)
    return -1;
  char sa[32], sb[32];
  const size_t la = (size_t)snprintf(sa, sizeof sa, "%llu", (unsigned long long)lo);

  if (!has_hi)
  {
    if (lo == 1u)
    {
      const int32_t d19 = schema_r_digit19(ctx), ds = schema_r_digits(ctx);
      if (d19 < 0 || ds < 0)
        return -1;
      const GramElem e[2] = {gram_elem_rule(d19), gram_elem_rule(ds)};
      return gram_build_add_alt(ctx->b, r, e, 2) ? r : -1;
    }
    /* Same length la >= sa */
    const int32_t r_eq = compile_ge_len(ctx, sa, 0, la);
    if (r_eq < 0)
      return -1;
    const GramElem e1 = gram_elem_rule(r_eq);
    if (!gram_build_add_alt(ctx->b, r, &e1, 1))
      return -1;
    /* Longer length >= la + 1: [1-9] + la copies of [0-9] + [0-9]* */
    const int32_t d19 = schema_r_digit19(ctx), ds = schema_r_digits(ctx);
    if (d19 < 0 || ds < 0)
      return -1;
    GramElem e2[32];
    uint32_t n = 0;
    e2[n++] = gram_elem_rule(d19);
    if (!add_digit_repeat(ctx, e2, &n, 31, (uint32_t)la))
      return -1;
    e2[n++] = gram_elem_rule(ds);
    return gram_build_add_alt(ctx->b, r, e2, n) ? r : -1;
  }

  const size_t lb = (size_t)snprintf(sb, sizeof sb, "%llu", (unsigned long long)hi);
  if (la == lb)
  {
    const int32_t r_same = compile_same_len_range(ctx, sa, sb, 0, la);
    if (r_same < 0)
      return -1;
    const GramElem e = gram_elem_rule(r_same);
    return gram_build_add_alt(ctx->b, r, &e, 1) ? r : -1;
  }

  /* 1. Exact length la >= sa */
  const int32_t r_lo = compile_ge_len(ctx, sa, 0, la);
  if (r_lo < 0)
    return -1;
  const GramElem elo = gram_elem_rule(r_lo);
  if (!gram_build_add_alt(ctx->b, r, &elo, 1))
    return -1;

  /* 2. Intermediate lengths k in [la+1 .. lb-1] */
  if (lb >= la + 2u)
  {
    const int32_t d19 = schema_r_digit19(ctx);
    if (d19 < 0)
      return -1;
    for (size_t k = la + 1u; k < lb; k++)
    {
      GramElem em[32];
      uint32_t n = 0;
      em[n++] = gram_elem_rule(d19);
      if (!add_digit_repeat(ctx, em, &n, 32, (uint32_t)(k - 1u)))
        return -1;
      if (!gram_build_add_alt(ctx->b, r, em, n))
        return -1;
    }
  }

  /* 3. Exact length lb <= sb (first digit >= '1') */
  const int32_t r_hi = compile_le_len(ctx, sb, 0, lb, '1');
  if (r_hi < 0)
    return -1;
  const GramElem ehi = gram_elem_rule(r_hi);
  return gram_build_add_alt(ctx->b, r, &ehi, 1) ? r : -1;
}

/* ---- Integer Schema Compiler ---- */

static bool dec_to_int_lo(const DecVal *v, bool excl, int64_t *out)
{
  /* smallest integer >= v (or > v if excl) */
  if (!v->neg)
  {
    uint64_t m = v->ip;
    if (v->flen > 0 || excl)
    {
      if (m >= (uint64_t)INT64_MAX)
        return false;
      m++;
    }
    if (m > (uint64_t)INT64_MAX)
      return false;
    *out = (int64_t)m;
    return true;
  }
  /* negative: -ip.frac; smallest integer >= -ip.frac is -ip (or -ip + 1 if excl && flen == 0) */
  uint64_t m = v->ip;
  if (excl && v->flen == 0)
    m--;
  if (m > (uint64_t)INT64_MAX)
    return false;
  *out = -(int64_t)m;
  return true;
}

static bool dec_to_int_hi(const DecVal *v, bool excl, int64_t *out)
{
  /* largest integer <= v (or < v if excl) */
  if (!v->neg)
  {
    if (v->ip == 0 && v->flen == 0 && excl)
    {
      *out = -1;
      return true;
    }
    uint64_t m = v->ip;
    if (excl && v->flen == 0)
      m--;
    if (m > (uint64_t)INT64_MAX)
      return false;
    *out = (int64_t)m;
    return true;
  }
  /* negative: -ip.frac; largest integer <= -ip.frac is -(ip + 1) if flen > 0 || excl, else -ip */
  uint64_t m = v->ip;
  if (v->flen > 0 || excl)
  {
    if (m >= (uint64_t)INT64_MAX)
      return false;
    m++;
  }
  if (m > (uint64_t)INT64_MAX)
    return false;
  *out = -(int64_t)m;
  return true;
}

int32_t schema_compile_integer(SchemaCtx *ctx, const Json *schema)
{
  const Json *j_min = json_get(schema, "minimum");
  const Json *j_max = json_get(schema, "maximum");
  const Json *j_emin = json_get(schema, "exclusiveMinimum");
  const Json *j_emax = json_get(schema, "exclusiveMaximum");

  if (!j_min && !j_max && !j_emin && !j_emax)
    return schema_r_integer(ctx);

  bool has_lo = false, has_hi = false;
  int64_t lo = 0, hi = 0;

  if (j_min)
  {
    DecVal d;
    if (!schema_parse_json_dec(ctx, j_min, "minimum", &d))
      return -1;
    int64_t v = 0;
    if (!dec_to_int_lo(&d, false, &v))
      return schema_fail(ctx, "schema: minimum integer bound out of range"), -1;
    lo = v, has_lo = true;
  }
  if (j_emin)
  {
    DecVal d;
    if (!schema_parse_json_dec(ctx, j_emin, "exclusiveMinimum", &d))
      return -1;
    int64_t v = 0;
    if (!dec_to_int_lo(&d, true, &v))
      return schema_fail(ctx, "schema: exclusiveMinimum integer bound out of range"), -1;
    if (!has_lo || v > lo)
      lo = v, has_lo = true;
  }
  if (j_max)
  {
    DecVal d;
    if (!schema_parse_json_dec(ctx, j_max, "maximum", &d))
      return -1;
    int64_t v = 0;
    if (!dec_to_int_hi(&d, false, &v))
      return schema_fail(ctx, "schema: maximum integer bound out of range"), -1;
    hi = v, has_hi = true;
  }
  if (j_emax)
  {
    DecVal d;
    if (!schema_parse_json_dec(ctx, j_emax, "exclusiveMaximum", &d))
      return -1;
    int64_t v = 0;
    if (!dec_to_int_hi(&d, true, &v))
      return schema_fail(ctx, "schema: exclusiveMaximum integer bound out of range"), -1;
    if (!has_hi || v < hi)
      hi = v, has_hi = true;
  }

  if (has_lo && has_hi && lo > hi)
    return schema_fail(ctx, "schema: empty integer range [%lld, %lld]", (long long)lo, (long long)hi), -1;

  const int32_t r = gram_build_rule(ctx->b);
  if (r < 0)
    return -1;

  /* Negative part: intersects (-inf, -1] */
  if (!has_lo || lo < 0)
  {
    const uint64_t neg_lo = (has_hi && hi < 0) ? (uint64_t)(-hi) : 1u;
    const bool has_neg_hi = has_lo;
    const uint64_t neg_hi = has_lo ? (uint64_t)(-lo) : 0u;
    if (!has_neg_hi || neg_lo <= neg_hi)
    {
      const int32_t rp = schema_compile_pos_uint_range(ctx, neg_lo, has_neg_hi, neg_hi);
      if (rp < 0)
        return -1;
      const GramElem e[2] = {gram_build_lit(ctx->b, "-", 1), gram_elem_rule(rp)};
      if (!gram_build_add_alt(ctx->b, r, e, 2))
        return -1;
    }
  }
  /* Zero */
  if ((!has_lo || lo <= 0) && (!has_hi || hi >= 0))
  {
    const GramElem e = gram_build_lit(ctx->b, "0", 1);
    if (!gram_build_add_alt(ctx->b, r, &e, 1))
      return -1;
  }
  /* Positive part: intersects [1, +inf) */
  if (!has_hi || hi > 0)
  {
    const uint64_t pos_lo = (has_lo && lo > 1) ? (uint64_t)lo : 1u;
    const bool has_pos_hi = has_hi;
    const uint64_t pos_hi = has_hi ? (uint64_t)hi : 0u;
    if (!has_pos_hi || pos_lo <= pos_hi)
    {
      const int32_t rp = schema_compile_pos_uint_range(ctx, pos_lo, has_pos_hi, pos_hi);
      if (rp < 0)
        return -1;
      const GramElem e = gram_elem_rule(rp);
      if (!gram_build_add_alt(ctx->b, r, &e, 1))
        return -1;
    }
  }
  return r;
}
