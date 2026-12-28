/* Exact decimal floating-point number range CFG compiler (schema_num_impl.h) */
#include "schema_num_impl.h"

#include <stdio.h>
#include <string.h>

/* ---- Exact Decimal Floating-Point Range Compiler ---- */

/* Match fractional digits [0-9]+ with value >= 0.fa (or > 0.fa if excl) */
static int32_t compile_frac_ge(SchemaCtx *ctx, const char *fa, uint8_t la, bool excl)
{
  const int32_t r = gram_build_rule(ctx->b);
  if (r < 0)
    return -1;
  const int32_t ds = schema_r_digits(ctx);
  const int32_t d1 = schema_r_digits1(ctx);
  const int32_t fp = schema_r_frac_pos(ctx);
  if (ds < 0 || d1 < 0 || fp < 0)
    return -1;

  if (la == 0)
  {
    const GramElem e = gram_elem_rule(excl ? fp : d1);
    return gram_build_add_alt(ctx->b, r, &e, 1) ? r : -1;
  }

  for (uint8_t i = 0; i < la; i++)
  {
    const unsigned d = (unsigned)(uint8_t)fa[i];
    if (d < '9')
    {
      const int32_t cls = schema_byte_range_class(ctx, d + 1u, '9');
      if (cls < 0)
        return -1;
      GramElem e[3];
      uint32_t n = 0;
      if (i > 0)
        e[n++] = gram_build_lit(ctx->b, fa, i);
      e[n++] = gram_elem_class(cls);
      e[n++] = gram_elem_rule(ds);
      if (!gram_build_add_alt(ctx->b, r, e, n))
        return -1;
    }
  }
  const GramElem e_eq[2] = {gram_build_lit(ctx->b, fa, la), gram_elem_rule(excl ? fp : ds)};
  return gram_build_add_alt(ctx->b, r, e_eq, 2) ? r : -1;
}

/* Match fractional digits [0-9]+ with value <= 0.fb (or < 0.fb if excl). Requires lb >= 1 (0.fb > 0). */
static int32_t compile_frac_le(SchemaCtx *ctx, const char *fb, uint8_t lb, bool excl)
{
  const int32_t r = gram_build_rule(ctx->b);
  if (r < 0)
    return -1;
  const int32_t ds = schema_r_digits(ctx);
  const int32_t zs = schema_r_zero_star(ctx);
  if (ds < 0 || zs < 0)
    return -1;

  for (uint8_t i = 0; i < lb; i++)
  {
    if (i > 0)
    {
      /* Exact prefix fb[0..i) ends early -> strictly < 0.fb since fb[lb-1] > '0' */
      const GramElem e_short = gram_build_lit(ctx->b, fb, i);
      if (!gram_build_add_alt(ctx->b, r, &e_short, 1))
        return -1;
    }
    const unsigned d = (unsigned)(uint8_t)fb[i];
    if (d > '0')
    {
      const int32_t cls = schema_byte_range_class(ctx, '0', d - 1u);
      if (cls < 0)
        return -1;
      GramElem e[3];
      uint32_t n = 0;
      if (i > 0)
        e[n++] = gram_build_lit(ctx->b, fb, i);
      e[n++] = gram_elem_class(cls);
      e[n++] = gram_elem_rule(ds);
      if (!gram_build_add_alt(ctx->b, r, e, n))
        return -1;
    }
  }
  if (!excl)
  {
    const GramElem e_eq[2] = {gram_build_lit(ctx->b, fb, lb), gram_elem_rule(zs)};
    if (!gram_build_add_alt(ctx->b, r, e_eq, 2))
      return -1;
  }
  return r;
}

/* Match fractional digits [0-9]+ in (0.fa, 0.fb) / [0.fa, 0.fb] (requires 0.fa <= 0.fb; if equal, !a_excl && !b_excl) */
static int32_t compile_frac_between(SchemaCtx *ctx, const char *fa, uint8_t la, bool a_excl, const char *fb,
                                    uint8_t lb, bool b_excl)
{
  const int32_t r = gram_build_rule(ctx->b);
  if (r < 0)
    return -1;
  const int32_t ds = schema_r_digits(ctx);
  const int32_t zs = schema_r_zero_star(ctx);
  const int32_t zp = schema_r_zero_plus(ctx);
  const int32_t fp = schema_r_frac_pos(ctx);
  if (ds < 0 || zs < 0 || zp < 0 || fp < 0)
    return -1;

  const int cmp = schema_dec_cmp_mag(0, fa, la, 0, fb, lb);
  if (cmp == 0)
  {
    if (la == 0)
    {
      const GramElem e = gram_elem_rule(zp);
      return gram_build_add_alt(ctx->b, r, &e, 1) ? r : -1;
    }
    const GramElem e[2] = {gram_build_lit(ctx->b, fa, la), gram_elem_rule(zs)};
    return gram_build_add_alt(ctx->b, r, e, 2) ? r : -1;
  }

  /* Find first position k where digit(fa, k) < digit(fb, k) */
  uint8_t k = 0;
  char pref[24];
  for (;;)
  {
    const char da = k < la ? fa[k] : '0';
    const char db = k < lb ? fb[k] : '0';
    if (da != db)
      break;
    pref[k++] = da;
  }
  const unsigned da = (unsigned)(uint8_t)(k < la ? fa[k] : '0');
  const unsigned db = (unsigned)(uint8_t)(k < lb ? fb[k] : '0');

  /* If fa ended at or before k (meaning pref[la..k-1] are all '0'), exact prefixes fa..pref[0..k) equal 0.fa */
  if (la <= k && !a_excl)
  {
    for (uint8_t len = la > 0 ? la : 1u; len <= k; len++)
    {
      const GramElem e = gram_build_lit(ctx->b, pref, len);
      if (!gram_build_add_alt(ctx->b, r, &e, 1))
        return -1;
    }
  }

  /* 1. da branch: pref + da + (>= fa[k+1..]) */
  {
    const char dc = (char)da;
    if (k + 1u >= la)
    {
      /* No further non-zero digits in fa: pref + da + (ds or fp) */
      GramElem e[3];
      uint32_t n = 0;
      if (k > 0)
        e[n++] = gram_build_lit(ctx->b, pref, k);
      e[n++] = gram_build_lit(ctx->b, &dc, 1);
      e[n++] = gram_elem_rule(a_excl ? fp : ds);
      if (!gram_build_add_alt(ctx->b, r, e, n))
        return -1;
    }
    else
    {
      const int32_t r_ge = compile_frac_ge(ctx, fa + k + 1u, (uint8_t)(la - k - 1u), a_excl);
      if (r_ge < 0)
        return -1;
      GramElem e[3];
      uint32_t n = 0;
      if (k > 0)
        e[n++] = gram_build_lit(ctx->b, pref, k);
      e[n++] = gram_build_lit(ctx->b, &dc, 1);
      e[n++] = gram_elem_rule(r_ge);
      if (!gram_build_add_alt(ctx->b, r, e, n))
        return -1;
    }
  }

  /* 2. Strictly between da+1 .. db-1 */
  if (da + 1u < db)
  {
    const int32_t cls = schema_byte_range_class(ctx, da + 1u, db - 1u);
    if (cls < 0)
      return -1;
    GramElem e[3];
    uint32_t n = 0;
    if (k > 0)
      e[n++] = gram_build_lit(ctx->b, pref, k);
    e[n++] = gram_elem_class(cls);
    e[n++] = gram_elem_rule(ds);
    if (!gram_build_add_alt(ctx->b, r, e, n))
      return -1;
  }

  /* 3. db branch: pref + db + (<= fb[k+1..]) */
  {
    const char dc = (char)db;
    if (k + 1u >= lb)
    {
      if (!b_excl)
      {
        GramElem e[3];
        uint32_t n = 0;
        if (k > 0)
          e[n++] = gram_build_lit(ctx->b, pref, k);
        e[n++] = gram_build_lit(ctx->b, &dc, 1);
        e[n++] = gram_elem_rule(zs);
        if (!gram_build_add_alt(ctx->b, r, e, n))
          return -1;
      }
    }
    else
    {
      /* Exact pref + db (ends early, strictly < 0.fb) */
      GramElem e_short[2];
      uint32_t ns = 0;
      if (k > 0)
        e_short[ns++] = gram_build_lit(ctx->b, pref, k);
      e_short[ns++] = gram_build_lit(ctx->b, &dc, 1);
      if (!gram_build_add_alt(ctx->b, r, e_short, ns))
        return -1;

      const int32_t r_le = compile_frac_le(ctx, fb + k + 1u, (uint8_t)(lb - k - 1u), b_excl);
      if (r_le < 0)
        return -1;
      GramElem e[3];
      uint32_t n = 0;
      if (k > 0)
        e[n++] = gram_build_lit(ctx->b, pref, k);
      e[n++] = gram_build_lit(ctx->b, &dc, 1);
      e[n++] = gram_elem_rule(r_le);
      if (!gram_build_add_alt(ctx->b, r, e, n))
        return -1;
    }
  }
  return r;
}

/* Add alternatives to `dst` for non-negative decimal numbers in [A, B] (A >= 0, optional B >= A),
 * optionally prefixed with "-" (when prefix_minus == true). */
static bool add_nonneg_dec_range(SchemaCtx *ctx, int32_t dst, bool prefix_minus, uint64_t ia, const char *fa,
                                 uint8_t la, bool a_excl, bool has_hi, uint64_t ib, const char *fb, uint8_t lb,
                                 bool b_excl)
{
  const int32_t d1 = schema_r_digits1(ctx);
  const int32_t zp = schema_r_zero_plus(ctx);
  if (d1 < 0 || zp < 0)
    return false;

  char sa[32], sb[32];
  const size_t sla = (size_t)snprintf(sa, sizeof sa, "%llu", (unsigned long long)ia);

  /* Optional frac rule (.digits1)? */
  const int32_t r_opt_frac = gram_build_rule(ctx->b);
  if (r_opt_frac < 0)
    return false;
  const GramElem e_dot_d1[2] = {gram_build_lit(ctx->b, ".", 1), gram_elem_rule(d1)};
  if (!gram_build_add_alt(ctx->b, r_opt_frac, NULL, 0) || !gram_build_add_alt(ctx->b, r_opt_frac, e_dot_d1, 2))
    return false;

  /* Subcase 1: same integer part ia == ib */
  if (has_hi && ia == ib)
  {
    if (la == 0 && !a_excl)
    {
      /* Bare integer ia is allowed */
      GramElem e[2];
      uint32_t n = 0;
      if (prefix_minus)
        e[n++] = gram_build_lit(ctx->b, "-", 1);
      e[n++] = gram_build_lit(ctx->b, sa, sla);
      if (!gram_build_add_alt(ctx->b, dst, e, n))
        return false;
      /* Fractional part <= 0.fb */
      if (lb == 0)
      {
        if (!b_excl)
        {
          /* ia.0+ */
          GramElem ez[4];
          uint32_t nz = 0;
          if (prefix_minus)
            ez[nz++] = gram_build_lit(ctx->b, "-", 1);
          ez[nz++] = gram_build_lit(ctx->b, sa, sla);
          ez[nz++] = gram_build_lit(ctx->b, ".", 1);
          ez[nz++] = gram_elem_rule(zp);
          if (!gram_build_add_alt(ctx->b, dst, ez, nz))
            return false;
        }
      }
      else
      {
        const int32_t r_le = compile_frac_le(ctx, fb, lb, b_excl);
        if (r_le < 0)
          return false;
        GramElem ef[4];
        uint32_t nf = 0;
        if (prefix_minus)
          ef[nf++] = gram_build_lit(ctx->b, "-", 1);
        ef[nf++] = gram_build_lit(ctx->b, sa, sla);
        ef[nf++] = gram_build_lit(ctx->b, ".", 1);
        ef[nf++] = gram_elem_rule(r_le);
        if (!gram_build_add_alt(ctx->b, dst, ef, nf))
          return false;
      }
      return true;
    }
    /* Must have fractional part between fa and fb */
    const int32_t r_bt = compile_frac_between(ctx, fa, la, a_excl, fb, lb, b_excl);
    if (r_bt < 0)
      return false;
    GramElem ef[4];
    uint32_t nf = 0;
    if (prefix_minus)
      ef[nf++] = gram_build_lit(ctx->b, "-", 1);
    ef[nf++] = gram_build_lit(ctx->b, sa, sla);
    ef[nf++] = gram_build_lit(ctx->b, ".", 1);
    ef[nf++] = gram_elem_rule(r_bt);
    return gram_build_add_alt(ctx->b, dst, ef, nf);
  }

  /* Subcase 2: ia < ib or unbounded hi */
  /* Band 1: integer part == ia */
  if (la == 0 && !a_excl)
  {
    GramElem e[3];
    uint32_t n = 0;
    if (prefix_minus)
      e[n++] = gram_build_lit(ctx->b, "-", 1);
    e[n++] = gram_build_lit(ctx->b, sa, sla);
    e[n++] = gram_elem_rule(r_opt_frac);
    if (!gram_build_add_alt(ctx->b, dst, e, n))
      return false;
  }
  else
  {
    const int32_t r_ge = compile_frac_ge(ctx, fa, la, a_excl);
    if (r_ge < 0)
      return false;
    GramElem e[4];
    uint32_t n = 0;
    if (prefix_minus)
      e[n++] = gram_build_lit(ctx->b, "-", 1);
    e[n++] = gram_build_lit(ctx->b, sa, sla);
    e[n++] = gram_build_lit(ctx->b, ".", 1);
    e[n++] = gram_elem_rule(r_ge);
    if (!gram_build_add_alt(ctx->b, dst, e, n))
      return false;
  }

  /* Band 2: strictly interior integers [ia + 1 .. ib - 1] (or [ia + 1 .. +inf)) */
  if (!has_hi || ia + 1u <= ib - 1u)
  {
    const int32_t r_mid = schema_compile_pos_uint_range(ctx, ia + 1u, has_hi, has_hi ? ib - 1u : 0u);
    if (r_mid < 0)
      return false;
    GramElem e[3];
    uint32_t n = 0;
    if (prefix_minus)
      e[n++] = gram_build_lit(ctx->b, "-", 1);
    e[n++] = gram_elem_rule(r_mid);
    e[n++] = gram_elem_rule(r_opt_frac);
    if (!gram_build_add_alt(ctx->b, dst, e, n))
      return false;
  }

  /* Band 3: right boundary integer == ib (when has_hi) */
  if (has_hi)
  {
    const size_t slb = (size_t)snprintf(sb, sizeof sb, "%llu", (unsigned long long)ib);
    if (lb == 0)
    {
      if (!b_excl)
      {
        /* ib or ib.0+ */
        GramElem e1[2];
        uint32_t n1 = 0;
        if (prefix_minus)
          e1[n1++] = gram_build_lit(ctx->b, "-", 1);
        e1[n1++] = gram_build_lit(ctx->b, sb, slb);
        if (!gram_build_add_alt(ctx->b, dst, e1, n1))
          return false;

        GramElem e2[4];
        uint32_t n2 = 0;
        if (prefix_minus)
          e2[n2++] = gram_build_lit(ctx->b, "-", 1);
        e2[n2++] = gram_build_lit(ctx->b, sb, slb);
        e2[n2++] = gram_build_lit(ctx->b, ".", 1);
        e2[n2++] = gram_elem_rule(zp);
        if (!gram_build_add_alt(ctx->b, dst, e2, n2))
          return false;
      }
    }
    else
    {
      /* ib alone is strictly < ib.fb */
      GramElem e1[2];
      uint32_t n1 = 0;
      if (prefix_minus)
        e1[n1++] = gram_build_lit(ctx->b, "-", 1);
      e1[n1++] = gram_build_lit(ctx->b, sb, slb);
      if (!gram_build_add_alt(ctx->b, dst, e1, n1))
        return false;

      const int32_t r_le = compile_frac_le(ctx, fb, lb, b_excl);
      if (r_le < 0)
        return false;
      GramElem e2[4];
      uint32_t n2 = 0;
      if (prefix_minus)
        e2[n2++] = gram_build_lit(ctx->b, "-", 1);
      e2[n2++] = gram_build_lit(ctx->b, sb, slb);
      e2[n2++] = gram_build_lit(ctx->b, ".", 1);
      e2[n2++] = gram_elem_rule(r_le);
      if (!gram_build_add_alt(ctx->b, dst, e2, n2))
        return false;
    }
  }
  return true;
}

int32_t schema_compile_number(SchemaCtx *ctx, const Json *schema)
{
  const Json *j_min = json_get(schema, "minimum");
  const Json *j_max = json_get(schema, "maximum");
  const Json *j_emin = json_get(schema, "exclusiveMinimum");
  const Json *j_emax = json_get(schema, "exclusiveMaximum");

  if (!j_min && !j_max && !j_emin && !j_emax)
    return schema_r_number(ctx);

  bool has_lo = false, lo_excl = false, has_hi = false, hi_excl = false;
  DecVal lo = {0}, hi = {0};

  if (j_min)
  {
    if (!schema_parse_json_dec(ctx, j_min, "minimum", &lo))
      return -1;
    has_lo = true, lo_excl = false;
  }
  if (j_emin)
  {
    DecVal d;
    if (!schema_parse_json_dec(ctx, j_emin, "exclusiveMinimum", &d))
      return -1;
    const int c = has_lo ? schema_dec_cmp(&d, &lo) : 1;
    if (!has_lo || c > 0 || (c == 0 && !lo_excl))
      lo = d, has_lo = true, lo_excl = true;
  }
  if (j_max)
  {
    if (!schema_parse_json_dec(ctx, j_max, "maximum", &hi))
      return -1;
    has_hi = true, hi_excl = false;
  }
  if (j_emax)
  {
    DecVal d;
    if (!schema_parse_json_dec(ctx, j_emax, "exclusiveMaximum", &d))
      return -1;
    const int c = has_hi ? schema_dec_cmp(&d, &hi) : -1;
    if (!has_hi || c < 0 || (c == 0 && !hi_excl))
      hi = d, has_hi = true, hi_excl = true;
  }

  if (has_lo && has_hi)
  {
    const int c = schema_dec_cmp(&lo, &hi);
    if (c > 0 || (c == 0 && (lo_excl || hi_excl)))
      return schema_fail(ctx, "schema: empty numeric range"), -1;
  }

  const int32_t r = gram_build_rule(ctx->b);
  if (r < 0)
    return -1;

  /* Negative branch: intersects (-inf, 0) */
  if (!has_lo || lo.neg)
  {
    /* Magnitude range in (0, +inf):
     *   mag_lo = (has_hi && hi.neg) ? |hi| (excl=hi_excl) : 0 (excl=true)
     *   mag_hi = has_lo ? |lo| (excl=lo_excl) : +inf */
    const uint64_t m_ia = (has_hi && hi.neg) ? hi.ip : 0u;
    const char *m_fa = (has_hi && hi.neg) ? hi.frac : "";
    const uint8_t m_la = (has_hi && hi.neg) ? hi.flen : 0u;
    const bool m_a_excl = (has_hi && hi.neg) ? hi_excl : true;
    const bool m_has_hi = has_lo;
    const uint64_t m_ib = has_lo ? lo.ip : 0u;
    const char *m_fb = has_lo ? lo.frac : "";
    const uint8_t m_lb = has_lo ? lo.flen : 0u;
    const bool m_b_excl = lo_excl;

    bool neg_nonempty = true;
    if (m_has_hi)
    {
      const int c = schema_dec_cmp_mag(m_ia, m_fa, m_la, m_ib, m_fb, m_lb);
      if (c > 0 || (c == 0 && (m_a_excl || m_b_excl)))
        neg_nonempty = false;
    }
    if (neg_nonempty &&
        !add_nonneg_dec_range(ctx, r, true, m_ia, m_fa, m_la, m_a_excl, m_has_hi, m_ib, m_fb, m_lb, m_b_excl))
      return -1;
  }

  /* Non-negative branch: intersects [0, +inf) */
  if (!has_hi || !hi.neg)
  {
    const uint64_t p_ia = (has_lo && !lo.neg) ? lo.ip : 0u;
    const char *p_fa = (has_lo && !lo.neg) ? lo.frac : "";
    const uint8_t p_la = (has_lo && !lo.neg) ? lo.flen : 0u;
    const bool p_a_excl = (has_lo && !lo.neg) ? lo_excl : false;
    const bool p_has_hi = has_hi;
    const uint64_t p_ib = has_hi ? hi.ip : 0u;
    const char *p_fb = has_hi ? hi.frac : "";
    const uint8_t p_lb = has_hi ? hi.flen : 0u;
    const bool p_b_excl = hi_excl;

    bool pos_nonempty = true;
    if (p_has_hi)
    {
      const int c = schema_dec_cmp_mag(p_ia, p_fa, p_la, p_ib, p_fb, p_lb);
      if (c > 0 || (c == 0 && (p_a_excl || p_b_excl)))
        pos_nonempty = false;
    }
    if (pos_nonempty &&
        !add_nonneg_dec_range(ctx, r, false, p_ia, p_fa, p_la, p_a_excl, p_has_hi, p_ib, p_fb, p_lb, p_b_excl))
      return -1;
  }

  return r;
}
