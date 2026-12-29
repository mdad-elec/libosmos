/* Regular-language regex (pattern) and standard format CFG emitter (schema_impl.h) */
#include "schema_regex_impl.h"
#include "utf8.h"

#include <stdlib.h>
#include <string.h>

/* ---- Nullable Computation & Cycle-Free Emission ---- */

static bool rx_mark_nullable(RxNode *n)
{
  uint32_t nullable = 0; /* kids */
  for (uint32_t i = 0; i < n->n_kids; i++)
    nullable += rx_mark_nullable(n->kids[i]);
  n->nullable = n->kind == RX_EMPTY || (n->kind == RX_SEQ && nullable == n->n_kids) ||
                (n->kind == RX_ALT && nullable) || (n->kind == RX_REPEAT && (nullable || !n->min_rep));
  return n->nullable;
}

/* rule takes c, as the string writes it */
static void add_char(SchemaCtx *ctx, int32_t rule, uint32_t c, bool raw_mode)
{
  char buf[8];
  const size_t len = utf8_encode(buf, c);
  if (raw_mode || c >= 0x80u)
  {
    GRAM_ALT(ctx->b, rule, gram_build_lit(ctx->b, buf, len));
    return;
  }
  JsonBuf json = {0};
  json_dump_string(&json, buf, len);
  if (json.oom)
    schema_fail(ctx, "schema: out of memory");
  else
    GRAM_ALT(ctx->b, rule, gram_build_lit(ctx->b, json.p + 1, json.n - 2u));
  free(json.p);
}

/* rule takes one of cls: in a JSON string, factor all backslash escapes behind one '\' to avoid 34-way stack fanout */
static void add_class(SchemaCtx *ctx, int32_t rule, const GramByteClass *cls, bool raw_mode)
{
  GramByteClass plain = *cls;
  if (!raw_mode)
  {
    int32_t esc = -1;
    for (unsigned c = 0; c < 0x80u; c++)
    {
      if (!gram_class_has(cls, c) || !(c < 0x20u || c == '"' || c == '\\'))
        continue;
      gram_class_clr(&plain, c);
      char ch = (char)c;
      JsonBuf json = {0};
      json_dump_string(&json, &ch, 1);
      if (json.oom || !json.p || json.n < 4u)
      {
        free(json.p);
        schema_fail(ctx, "schema: out of memory");
        return;
      }
      if (esc < 0)
      {
        esc = gram_build_rule(ctx->b);
        GRAM_ALT(ctx->b, rule, gram_build_text(ctx->b, "\\"), gram_elem_rule(esc));
      }
      /* json.p is "\"\\<suffix>\"" -> skip opening quote and leading backslash */
      GRAM_ALT(ctx->b, esc, gram_build_lit(ctx->b, json.p + 2, json.n - 3u));
      free(json.p);
    }
  }
  if (plain.bits[0] || plain.bits[1] || plain.bits[2])
    GRAM_ALT(ctx->b, rule, gram_elem_utf8_char(gram_build_add_class(ctx->b, &plain)));
}

#define NO_TEXT (-2) /* nothing but the empty text: not a rule */

/* n's texts, or its non-empty ones: what repeats is never empty, so no rule leads back to itself on nothing */
static int32_t emit_rx(SchemaCtx *ctx, const RxNode *n, bool raw_mode, bool non_empty)
{
  GrammarBuilder *b = ctx->b;
  if (!gram_build_ok(b))
    return -1;
  if (non_empty && (n->kind == RX_EMPTY || (n->kind == RX_REPEAT && !n->max_rep)))
    return NO_TEXT;
  const int32_t r = gram_build_rule(b);
  bool any = false;
  switch (n->kind)
  {
  case RX_EMPTY:
    gram_build_alt(b, r);
    return r;
  case RX_LIT_CP:
    add_char(ctx, r, n->cp, raw_mode);
    return r;
  case RX_CLASS:
    add_class(ctx, r, &n->cls, raw_mode);
    return r;
  case RX_ALT:
    for (uint32_t i = 0; i < n->n_kids; i++)
    {
      const int32_t sub = emit_rx(ctx, n->kids[i], raw_mode, non_empty);
      if (sub != NO_TEXT)
        any = true, GRAM_ALT(b, r, gram_elem_rule(sub));
    }
    break;
  case RX_SEQ:
    if (!non_empty || !n->nullable)
    {
      gram_build_alt(b, r);
      for (uint32_t i = 0; i < n->n_kids; i++)
        gram_build_put(b, r, gram_elem_rule(emit_rx(ctx, n->kids[i], raw_mode, false)));
      return r;
    }
    /* its first part that is not empty, then the parts after it */
    for (int32_t i = (int32_t)n->n_kids - 1, after = -1; i >= 0; i--)
    {
      const int32_t first = emit_rx(ctx, n->kids[i], raw_mode, true);
      if (first != NO_TEXT)
      {
        any = true, GRAM_ALT(b, r, gram_elem_rule(first));
        if (after >= 0)
          gram_build_put(b, r, gram_elem_rule(after));
      }
      const int32_t from = gram_build_rule(b);
      GRAM_ALT(b, from, gram_elem_rule(emit_rx(ctx, n->kids[i], raw_mode, false)));
      if (after >= 0)
        gram_build_put(b, from, gram_elem_rule(after));
      after = from;
    }
    break;
  case RX_REPEAT:
  {
    const bool nullable = n->kids[0]->nullable;
    const int32_t once = n->max_rep ? emit_rx(ctx, n->kids[0], raw_mode, nullable) : NO_TEXT;
    gram_build_alt(b, r);
    if (once == NO_TEXT)
    {
      any = !non_empty;
      break;
    }
    const int32_t must = nullable ? 0 : n->min_rep, min = non_empty && !must ? 1 : must;
    for (int32_t i = 0; i < min; i++)
      gram_build_put(b, r, gram_elem_rule(once));
    const bool open = n->max_rep < 0;
    int32_t rest = -1; /* nothing, or one more and the rest: itself where there is no max */
    for (int32_t i = open ? 0 : min; i < (open ? 1 : n->max_rep); i++)
    {
      const int32_t more = gram_build_rule(b);
      gram_build_alt(b, more);
      GRAM_ALT(b, more, gram_elem_rule(once));
      if (open || rest >= 0)
        gram_build_put(b, more, gram_elem_rule(open ? more : rest));
      rest = more;
    }
    if (rest >= 0)
      gram_build_put(b, r, gram_elem_rule(rest));
    return r;
  }
  }
  if (!any)
    gram_build_alt(b, r); /* unused, and a rule needs one */
  return any ? r : NO_TEXT;
}

/* the end of the top-level alternative at pat[i] */
static size_t branch_end(const char *pat, size_t len, size_t i)
{
  int paren = 0;
  for (bool set = false, first = false; i < len; i++)
  {
    if (pat[i] == '\\')
      i++, first = false;
    else if (set)
    {
      if (!first && pat[i] == ']')
        set = false;
      else
        first = false;
    }
    else if (pat[i] == '[')
    {
      set = true, first = true;
      if (i + 1u < len && pat[i + 1u] == '^')
        i++;
    }
    else if (pat[i] == '|' && !paren)
      return i;
    else
      paren += (pat[i] == '(') - (pat[i] == ')');
  }
  return len;
}

static bool ends_anchored(const char *s, size_t n)
{
  size_t slashes = 0;
  while (slashes + 1u < n && s[n - 2u - slashes] == '\\')
    slashes++;
  return n && s[n - 1u] == '$' && !(slashes & 1u);
}

int32_t schema_compile_pattern(SchemaCtx *ctx, const char *pat, size_t len, bool raw_mode)
{
  GrammarBuilder *b = ctx->b;
  if (len > SCHEMA_MAX_REGEX_LEN)
    return schema_fail(ctx, "schema: regex pattern exceeds %u bytes", SCHEMA_MAX_REGEX_LEN), -1;
  int32_t any = -1;
  const int32_t root = gram_build_rule(b);
  /* each alternative has its own anchors; where one has none, any text may stand */
  for (size_t at = 0, end; at <= len && gram_build_ok(b); at = end + 1u)
  {
    end = branch_end(pat, len, at);
    size_t from = at, to = end;
    const bool start = from < to && pat[from] == '^';
    from += start;
    const bool stop = ends_anchored(pat + from, to - from);
    to -= stop;
    RxNode *ast = schema_rx_parse(ctx, pat + from, to - from);
    if (!ast)
      return -1;
    rx_mark_nullable(ast);
    const int32_t body = emit_rx(ctx, ast, raw_mode, false);
    schema_rx_free(ast);
    if ((!start || !stop) && any < 0)
    {
      if (raw_mode)
      {
        any = gram_build_rule(b);
        const GramByteClass all = gram_text_any();
        GRAM_ALT(b, any, gram_elem_utf8_star(gram_build_add_class(b, &all)));
      }
      else if (schema_has_str_restrict(ctx))
      {
        /* Emit a local rule > caller's `first` so gram_build_writes sees the unanchored wildcard bytes */
        any = gram_build_rule(b);
        const GramByteClass chars = schema_jstr_class_for(ctx);
        const GramSpan sp = {.cls = (uint32_t)gram_build_add_class(b, &chars),
                             .forbid = ctx->str_forbid_len ? gram_build_add_forbid(b, ctx->str_forbid, ctx->str_forbid_len)
                                                           : -1,
                             .min = 0,
                             .max = GRAM_SPAN_UNBOUNDED};
        GRAM_ALT(b, any, gram_elem_span(gram_build_add_span(b, &sp)));
      }
      else
        any = schema_prim(ctx, PRIM_CHARS);
    }
    gram_build_alt(b, root);
    if (!start)
      gram_build_put(b, root, gram_elem_rule(any));
    gram_build_put(b, root, gram_elem_rule(body));
    if (!stop)
      gram_build_put(b, root, gram_elem_rule(any));
  }
  return root;
}

/* ---- Standard JSON Schema String Formats ---- */

#define RX_DATE                                                                                                        \
  "[0-9]{4}-((0[13578]|1[02])-(0[1-9]|[12][0-9]|3[01])|(0[469]|11)-(0[1-9]|[12][0-9]|30)|02-(0[1-9]|[12][0-9]))"
#define RX_TIME        "([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](\\.[0-9]+)?([Zz]|[+-]([01][0-9]|2[0-3]):[0-5][0-9])"
#define RX_OCTET       "(25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
#define RX_LABEL       "[A-Za-z0-9]([A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
#define RX_EMAIL_LOCAL "[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+(\\.[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+)*"

int32_t schema_compile_limited(SchemaCtx *ctx, const SchemaStringLimits *lim, bool raw_mode)
{
  static const char *const FORMATS[][2] = {
      {"date", "^" RX_DATE "$"},
      {"time", "^" RX_TIME "$"},
      {"date-time", "^" RX_DATE "[Tt]" RX_TIME "$"},
      {"uuid", "^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"},
      {"email", "^" RX_EMAIL_LOCAL "@" RX_LABEL "(\\." RX_LABEL ")+$"},
      {"ipv4", "^(" RX_OCTET "\\.){3}" RX_OCTET "$"},
      {"uri", "^[A-Za-z][A-Za-z0-9+.-]*://[^\\x00-\\x20\"\\\\<>\\x7f]+$"},
      {"hostname", "^" RX_LABEL "(\\." RX_LABEL ")*$"},
  };
  if (lim->pattern)
    return schema_compile_pattern(ctx, lim->pattern->s, lim->pattern->len, raw_mode);
  if (memchr(lim->format->s, '\0', lim->format->len))
    return schema_fail(ctx, "schema: 'format' contains embedded NUL"), -1;
  for (size_t i = 0; i < sizeof FORMATS / sizeof FORMATS[0]; i++)
    if (!strcmp(lim->format->s, FORMATS[i][0]))
      return schema_compile_pattern(ctx, FORMATS[i][1], strlen(FORMATS[i][1]), raw_mode);
  return schema_fail(ctx, "schema: unsupported string format '%s'", lim->format->s), -1;
}
