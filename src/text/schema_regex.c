/* Regular-language regex (pattern) and standard format CFG emitter (schema_impl.h) */
#include "schema_regex_impl.h"
#include "utf8.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Nullable Computation & Cycle-Free Emission ---- */

static bool rx_mark_nullable(RxNode *n)
{
  if (!n)
    return true;
  switch (n->kind)
  {
  case RX_EMPTY:
    return n->nullable = true;
  case RX_LIT_CP:
  case RX_CLASS:
    return n->nullable = false;
  case RX_SEQ:
  {
    bool all = true;
    for (uint32_t i = 0; i < n->n_kids; i++)
      if (!rx_mark_nullable(n->kids[i]))
        all = false;
    return n->nullable = all;
  }
  case RX_ALT:
  {
    bool any = false;
    for (uint32_t i = 0; i < n->n_kids; i++)
      if (rx_mark_nullable(n->kids[i]))
        any = true;
    return n->nullable = any;
  }
  case RX_REPEAT:
    rx_mark_nullable(n->kids[0]);
    return n->nullable = (n->min_rep == 0 || n->kids[0]->nullable);
  }
  return false;
}

/* Emit a single codepoint literal (JSON-escaped if !raw_mode) */
static int32_t emit_cp_rule(SchemaCtx *ctx, uint32_t cp, bool raw_mode)
{
  const int32_t r = gram_build_rule(ctx->b);
  if (r < 0)
    return -1;
  char buf[8];
  size_t len = 0;
  if (!raw_mode && cp < 0x80u)
  {
    if (cp == '"')
      memcpy(buf, "\\\"", 2), len = 2;
    else if (cp == '\\')
      memcpy(buf, "\\\\", 2), len = 2;
    else if (cp == '\n')
      memcpy(buf, "\\n", 2), len = 2;
    else if (cp == '\r')
      memcpy(buf, "\\r", 2), len = 2;
    else if (cp == '\t')
      memcpy(buf, "\\t", 2), len = 2;
    else if (cp == '\b')
      memcpy(buf, "\\b", 2), len = 2;
    else if (cp == '\f')
      memcpy(buf, "\\f", 2), len = 2;
    else if (cp < 0x20u)
      len = (size_t)snprintf(buf, sizeof buf, "\\u%04x", cp);
    else
      buf[0] = (char)cp, len = 1;
  }
  else
    len = utf8_encode(buf, cp);

  const GramElem e = gram_build_lit(ctx->b, buf, len);
  return gram_build_add_alt(ctx->b, r, &e, 1) ? r : -1;
}

/* Emit a character class (handling JSON escapes cleanly when !raw_mode) */
static int32_t emit_class_rule(SchemaCtx *ctx, const GramByteClass *cls, bool raw_mode)
{
  const int32_t r = gram_build_rule(ctx->b);
  if (r < 0)
    return -1;
  if (raw_mode)
  {
    const int32_t cidx = gram_build_add_class(ctx->b, cls);
    if (cidx < 0)
      return -1;
    const GramElem e = gram_elem_utf8_char(cidx);
    return gram_build_add_alt(ctx->b, r, &e, 1) ? r : -1;
  }

  /* JSON string mode: split into unescaped safe chars (0x20..0x7F except '"' and '\\', plus non-ASCII)
   * plus explicit JSON escapes for '"', '\\', and control chars if present in cls */
  GramByteClass safe = *cls;
  safe.bits[0] &= (~UINT64_C(0) << 0x20u); /* clear 0x00..0x1F */
  gram_class_clr(&safe, '"');
  gram_class_clr(&safe, '\\');

  if (safe.bits[0] || safe.bits[1] || gram_class_has(&safe, 128u))
  {
    const int32_t cidx = gram_build_add_class(ctx->b, &safe);
    if (cidx < 0)
      return -1;
    const GramElem e = gram_elem_utf8_char(cidx);
    if (!gram_build_add_alt(ctx->b, r, &e, 1))
      return -1;
  }
  static const struct
  {
    uint8_t b;
    const char *esc;
  } ESC_MAP[] = {
      {'"', "\\\""},  {'\\', "\\\\"}, {'\n', "\\n"}, {'\r', "\\r"},
      {'\t', "\\t"},  {'\b', "\\b"},  {'\f', "\\f"},
  };
  for (size_t i = 0; i < sizeof ESC_MAP / sizeof ESC_MAP[0]; i++)
  {
    if (gram_class_has(cls, ESC_MAP[i].b))
    {
      const GramElem e = gram_build_lit(ctx->b, ESC_MAP[i].esc, 2);
      if (!gram_build_add_alt(ctx->b, r, &e, 1))
        return -1;
    }
  }
  /* Any other control char 0x00..0x1F -> \u00XX */
  for (unsigned b = 0; b < 0x20u; b++)
  {
    if (b == '\n' || b == '\r' || b == '\t' || b == '\b' || b == '\f')
      continue;
    if (gram_class_has(cls, b))
    {
      char u[8];
      snprintf(u, sizeof u, "\\u%04x", b);
      const GramElem e = gram_build_lit(ctx->b, u, 6);
      if (!gram_build_add_alt(ctx->b, r, &e, 1))
        return -1;
    }
  }
  return r;
}

/* Compile node with `forbid_empty == true` -> returns a rule matching ONLY non-empty strings of L(node)
 * (guarantees zero epsilon cycles inside * / + loops!). Returns -2 if L(node) has no non-empty strings. */
static int32_t emit_rx(SchemaCtx *ctx, const RxNode *n, bool raw_mode, bool forbid_empty)
{
  if (ctx->failed)
    return -1;
  switch (n->kind)
  {
  case RX_EMPTY:
    if (forbid_empty)
      return -2;
    {
      const int32_t r = gram_build_rule(ctx->b);
      if (r < 0)
        return -1;
      return gram_build_add_alt(ctx->b, r, NULL, 0) ? r : -1;
    }
  case RX_LIT_CP:
    return emit_cp_rule(ctx, n->cp, raw_mode);
  case RX_CLASS:
    return emit_class_rule(ctx, &n->cls, raw_mode);
  case RX_ALT:
  {
    const int32_t r = gram_build_rule(ctx->b);
    if (r < 0)
      return -1;
    uint32_t added = 0;
    for (uint32_t i = 0; i < n->n_kids; i++)
    {
      const int32_t sub = emit_rx(ctx, n->kids[i], raw_mode, forbid_empty);
      if (sub == -1)
        return -1;
      if (sub == -2)
        continue;
      const GramElem e = gram_elem_rule(sub);
      if (!gram_build_add_alt(ctx->b, r, &e, 1))
        return -1;
      added++;
    }
    if (added == 0)
      return -2;
    return r;
  }
  case RX_SEQ:
  {
    if (forbid_empty && n->nullable)
    {
      /* Non-empty part of nullable sequence A_0 A_1 ... A_{k-1}:
       * union over i where A_i is non-empty of (A_i_nonempty A_{i+1} ... A_{k-1}) */
      const int32_t r = gram_build_rule(ctx->b);
      if (r < 0)
        return -1;
      int32_t full_kids[64];
      if (n->n_kids > 64u)
        return schema_fail(ctx, "schema: nullable regex sequence too long"), -1;
      for (uint32_t i = 0; i < n->n_kids; i++)
      {
        full_kids[i] = emit_rx(ctx, n->kids[i], raw_mode, false);
        if (full_kids[i] < 0)
          return -1;
      }
      uint32_t added = 0;
      for (uint32_t i = 0; i < n->n_kids; i++)
      {
        const int32_t ne = emit_rx(ctx, n->kids[i], raw_mode, true);
        if (ne == -1)
          return -1;
        if (ne == -2)
          continue;
        GramElem seq[64];
        uint32_t m = 0;
        seq[m++] = gram_elem_rule(ne);
        for (uint32_t j = i + 1u; j < n->n_kids; j++)
          seq[m++] = gram_elem_rule(full_kids[j]);
        if (!gram_build_add_alt(ctx->b, r, seq, m))
          return -1;
        added++;
      }
      return added ? r : -2;
    }

    const int32_t r = gram_build_rule(ctx->b);
    if (r < 0)
      return -1;
    GramElem *seq = malloc(n->n_kids * sizeof *seq);
    if (!seq)
      return schema_fail(ctx, "schema: out of memory"), -1;
    for (uint32_t i = 0; i < n->n_kids; i++)
    {
      const int32_t sub = emit_rx(ctx, n->kids[i], raw_mode, false);
      if (sub < 0)
      {
        free(seq);
        return -1;
      }
      seq[i] = gram_elem_rule(sub);
    }
    const bool ok = gram_build_add_alt(ctx->b, r, seq, n->n_kids);
    free(seq);
    return ok ? r : -1;
  }
  case RX_REPEAT:
  {
    const RxNode *child = n->kids[0];
    if (n->max_rep == 0)
    {
      if (forbid_empty)
        return -2;
      const int32_t r = gram_build_rule(ctx->b);
      if (r < 0)
        return -1;
      return gram_build_add_alt(ctx->b, r, NULL, 0) ? r : -1;
    }

    /* For unbounded repetition (* or + or {m,}): always loop on non-empty child to avoid epsilon cycles! */
    if (n->max_rep < 0)
    {
      const int32_t r_ne = emit_rx(ctx, child, raw_mode, true);
      if (r_ne == -1)
        return -1;
      if (r_ne == -2)
      {
        /* Child only matches empty string */
        if (forbid_empty)
          return -2;
        const int32_t r = gram_build_rule(ctx->b);
        return (r >= 0 && gram_build_add_alt(ctx->b, r, NULL, 0)) ? r : -1;
      }
      const int32_t r_star = gram_build_rule(ctx->b);
      if (r_star < 0)
        return -1;
      const GramElem loop_e[2] = {gram_elem_rule(r_ne), gram_elem_rule(r_star)};
      if (!gram_build_add_alt(ctx->b, r_star, NULL, 0) || !gram_build_add_alt(ctx->b, r_star, loop_e, 2))
        return -1;

      /* Effective minimum mandatory non-empty copies */
      const int32_t eff_min = (child->nullable) ? (forbid_empty ? 1 : 0) : (forbid_empty && n->min_rep == 0 ? 1 : n->min_rep);
      if (eff_min == 0)
        return r_star;
      const int32_t r = gram_build_rule(ctx->b);
      if (r < 0)
        return -1;
      GramElem *seq = malloc(((size_t)eff_min + 1u) * sizeof *seq);
      if (!seq)
        return schema_fail(ctx, "schema: out of memory"), -1;
      for (int32_t i = 0; i < eff_min; i++)
        seq[i] = gram_elem_rule(r_ne);
      seq[eff_min] = gram_elem_rule(r_star);
      const bool ok = gram_build_add_alt(ctx->b, r, seq, (uint32_t)eff_min + 1u);
      free(seq);
      return ok ? r : -1;
    }

    /* Bounded repetition [min_rep, max_rep] */
    const int32_t r_ch = emit_rx(ctx, child, raw_mode, child->nullable ? true : false);
    if (r_ch == -1)
      return -1;
    if (r_ch == -2)
    {
      if (forbid_empty)
        return -2;
      const int32_t r = gram_build_rule(ctx->b);
      return (r >= 0 && gram_build_add_alt(ctx->b, r, NULL, 0)) ? r : -1;
    }
    const int32_t eff_min = child->nullable ? (forbid_empty ? 1 : 0) : (forbid_empty && n->min_rep == 0 ? 1 : n->min_rep);
    const int32_t opt_cnt = n->max_rep - eff_min;

    /* Build right-nested optional chain opt_k ::= eps | r_ch opt_{k-1} (O(opt_cnt) rules, zero exponential fanout!) */
    int32_t r_opt = -1;
    for (int32_t k = 0; k < opt_cnt; k++)
    {
      const int32_t rk = gram_build_rule(ctx->b);
      if (rk < 0)
        return -1;
      if (!gram_build_add_alt(ctx->b, rk, NULL, 0))
        return -1;
      if (r_opt < 0)
      {
        const GramElem e = gram_elem_rule(r_ch);
        if (!gram_build_add_alt(ctx->b, rk, &e, 1))
          return -1;
      }
      else
      {
        const GramElem e[2] = {gram_elem_rule(r_ch), gram_elem_rule(r_opt)};
        if (!gram_build_add_alt(ctx->b, rk, e, 2))
          return -1;
      }
      r_opt = rk;
    }

    if (eff_min == 0)
      return r_opt;
    const int32_t r = gram_build_rule(ctx->b);
    if (r < 0)
      return -1;
    const uint32_t total = (uint32_t)eff_min + (r_opt >= 0 ? 1u : 0u);
    GramElem *seq = malloc(total * sizeof *seq);
    if (!seq)
      return schema_fail(ctx, "schema: out of memory"), -1;
    for (int32_t i = 0; i < eff_min; i++)
      seq[i] = gram_elem_rule(r_ch);
    if (r_opt >= 0)
      seq[eff_min] = gram_elem_rule(r_opt);
    const bool ok = gram_build_add_alt(ctx->b, r, seq, total);
    free(seq);
    return ok ? r : -1;
  }
  }
  return -1;
}

/* Split top-level '|' branches (depth == 0 outside '[...]') so each branch can independently handle ^ and $ */
int32_t schema_compile_pattern(SchemaCtx *ctx, const char *pat, size_t len, bool raw_mode)
{
  if (!pat)
    return schema_fail(ctx, "schema: null regex pattern"), -1;
  if (len > SCHEMA_MAX_REGEX_LEN)
    return schema_fail(ctx, "schema: regex pattern exceeds %u bytes", SCHEMA_MAX_REGEX_LEN), -1;

  const int32_t r_any = raw_mode ? -1 : schema_r_str_any(ctx);
  int32_t r_raw_any = -1;
  if (raw_mode)
  {
    const int32_t c_all = schema_c_utf8_all(ctx);
    if (c_all < 0)
      return -1;
    r_raw_any = gram_build_rule(ctx->b);
    if (r_raw_any < 0)
      return -1;
    const GramElem e = gram_elem_utf8_star(c_all);
    if (!gram_build_add_alt(ctx->b, r_raw_any, &e, 1))
      return -1;
  }
  else if (r_any < 0)
    return -1;

  const int32_t any_rule = raw_mode ? r_raw_any : r_any;
  const int32_t r_root = gram_build_rule(ctx->b);
  if (r_root < 0)
    return -1;

  /* Scan top-level '|' splits */
  size_t b_start = 0;
  int paren = 0;
  bool in_cls = false;
  for (size_t i = 0; i <= len; i++)
  {
    const bool at_end = (i == len);
    if (!at_end)
    {
      if (pat[i] == '\\' && i + 1u < len)
      {
        i++;
        continue;
      }
      if (in_cls)
      {
        if (pat[i] == ']')
          in_cls = false;
        continue;
      }
      if (pat[i] == '[')
      {
        in_cls = true;
        continue;
      }
      if (pat[i] == '(')
      {
        paren++;
        continue;
      }
      if (pat[i] == ')')
      {
        if (paren == 0)
          return schema_fail(ctx, "schema: unmatched ')' in regex pattern"), -1;
        paren--;
        continue;
      }
      if (pat[i] != '|' || paren != 0)
        continue;
    }

    size_t s0 = b_start, s1 = i;
    bool anc_start = false, anc_end = false;
    if (s0 < s1 && pat[s0] == '^')
      anc_start = true, s0++;
    if (s0 < s1 && pat[s1 - 1u] == '$')
    {
      /* Ensure trailing '$' is not escaped */
      size_t bs = 0;
      for (size_t k = s1 - 1u; k > s0 && pat[k - 1u] == '\\'; k--)
        bs++;
      if ((bs & 1u) == 0)
        anc_end = true, s1--;
    }

    RxNode *ast = schema_rx_parse(ctx, pat + s0, s1 - s0);
    if (!ast)
      return -1;
    rx_mark_nullable(ast);
    const int32_t r_body = emit_rx(ctx, ast, raw_mode, false);
    schema_rx_free(ast);
    if (r_body < 0)
      return -1;

    GramElem elems[3];
    uint32_t ne = 0;
    if (!anc_start)
      elems[ne++] = gram_elem_rule(any_rule);
    elems[ne++] = gram_elem_rule(r_body);
    if (!anc_end)
      elems[ne++] = gram_elem_rule(any_rule);
    if (!gram_build_add_alt(ctx->b, r_root, elems, ne))
      return -1;

    b_start = i + 1u;
  }

  return r_root;
}

/* ---- Standard JSON Schema String Formats ---- */

int32_t schema_compile_format(SchemaCtx *ctx, const char *fmt, bool raw_mode)
{
  if (!fmt)
    return schema_fail(ctx, "schema: null format"), -1;
  const char *pat = NULL;
  if (!strcmp(fmt, "date"))
    pat = "^[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])$";
  else if (!strcmp(fmt, "time"))
    pat = "^([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](\\.[0-9]+)?([Zz]|[+-]([01][0-9]|2[0-3]):[0-5][0-9])$";
  else if (!strcmp(fmt, "date-time"))
    pat = "^[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])[Tt]([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](\\.[0-9]+)?([Zz]|[+-]([01][0-9]|2[0-3]):[0-5][0-9])$";
  else if (!strcmp(fmt, "uuid"))
    pat = "^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$";
  else if (!strcmp(fmt, "email"))
    pat = "^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(\\.[A-Za-z0-9-]+)+$";
  else if (!strcmp(fmt, "ipv4"))
    pat = "^((25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\\.){3}(25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])$";
  else if (!strcmp(fmt, "uri"))
    pat = "^[A-Za-z][A-Za-z0-9+.-]*://[^\\s\"\\\\<>]+$";
  else if (!strcmp(fmt, "hostname"))
    pat = "^[A-Za-z0-9]([A-Za-z0-9-]{0,61}[A-Za-z0-9])?(\\.[A-Za-z0-9]([A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*$";
  else
    return schema_fail(ctx, "schema: unsupported string format '%s'", fmt), -1;

  return schema_compile_pattern(ctx, pat, strlen(pat), raw_mode);
}
