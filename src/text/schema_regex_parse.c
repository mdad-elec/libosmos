/* Fail-closed regular-language regex AST parser (schema_regex_impl.h) */
#include "schema_regex_impl.h"
#include "utf8.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

typedef struct RxParser
{
  SchemaCtx *ctx;
  const char *s;
  size_t len, pos;
  uint32_t depth;
  uint32_t n_nodes;
} RxParser;

void schema_rx_free(RxNode *n)
{
  if (!n)
    return;
  for (uint32_t i = 0; i < n->n_kids; i++)
    schema_rx_free(n->kids[i]);
  free(n->kids);
  free(n);
}

static RxNode *rx_new(RxParser *p, RxKind kind)
{
  if (p->ctx->failed)
    return NULL;
  if (++p->n_nodes > SCHEMA_RX_MAX_NODES)
    return schema_fail(p->ctx, "schema: regex pattern is too complex"), NULL;
  RxNode *n = calloc(1, sizeof *n);
  if (!n)
    return schema_fail(p->ctx, "schema: out of memory"), NULL;
  n->kind = kind;
  return n;
}

static bool rx_push(RxParser *p, RxNode *parent, RxNode *child)
{
  if (!parent || !child)
    return false;
  if (parent->n_kids == parent->cap_kids)
  {
    const uint32_t nc = parent->cap_kids ? parent->cap_kids * 2u : 4u;
    RxNode **nk = realloc(parent->kids, nc * sizeof *nk);
    if (!nk)
      return schema_fail(p->ctx, "schema: out of memory"), false;
    parent->kids = nk;
    parent->cap_kids = nc;
  }
  parent->kids[parent->n_kids++] = child;
  return true;
}

static int hex_digit(char c)
{
  if (c >= '0' && c <= '9')
    return c - '0';
  if (c >= 'a' && c <= 'f')
    return c - 'a' + 10;
  if (c >= 'A' && c <= 'F')
    return c - 'A' + 10;
  return -1;
}

static void class_add_shorthand(GramByteClass *cls, char esc)
{
  GramByteClass tmp;
  gram_class_clear(&tmp);
  const char low = (char)tolower((unsigned char)esc);
  const bool neg = (esc != low);
  if (low == 'd')
    gram_class_set_range(&tmp, '0', '9');
  else if (low == 'w')
  {
    gram_class_set_range(&tmp, '0', '9');
    gram_class_set_range(&tmp, 'A', 'Z');
    gram_class_set_range(&tmp, 'a', 'z');
    gram_class_set(&tmp, '_');
  }
  else if (low == 's')
  {
    gram_class_set(&tmp, ' ');
    gram_class_set(&tmp, '\t');
    gram_class_set(&tmp, '\n');
    gram_class_set(&tmp, '\r');
    gram_class_set(&tmp, '\f');
    gram_class_set(&tmp, '\v');
  }
  if (neg)
  {
    tmp.bits[0] = ~tmp.bits[0];
    tmp.bits[1] = ~tmp.bits[1];
    gram_class_set(&tmp, 128u); /* non-ASCII valid UTF-8 */
  }
  cls->bits[0] |= tmp.bits[0];
  cls->bits[1] |= tmp.bits[1];
  cls->bits[2] |= tmp.bits[2];
}

/* Parse an escape after '\'. Returns: 1 = literal cp in *out_cp; 2 = shorthand class in *out_cls; 0 = error */
static int parse_escape(RxParser *p, bool in_class, uint32_t *out_cp, GramByteClass *out_cls)
{
  if (p->pos >= p->len)
    return schema_fail(p->ctx, "schema: trailing backslash in regex pattern"), 0;
  const char c = p->s[p->pos++];
  switch (c)
  {
  case 'd':
  case 'D':
  case 'w':
  case 'W':
  case 's':
  case 'S':
    gram_class_clear(out_cls);
    class_add_shorthand(out_cls, c);
    return 2;
  case 'n':
    *out_cp = '\n';
    return 1;
  case 'r':
    *out_cp = '\r';
    return 1;
  case 't':
    *out_cp = '\t';
    return 1;
  case 'f':
    *out_cp = '\f';
    return 1;
  case 'v':
    *out_cp = '\v';
    return 1;
  case '0':
    *out_cp = 0;
    return 1;
  case 'b':
    if (in_class)
      return *out_cp = '\b', 1;
    return schema_fail(p->ctx, "schema: unsupported regex word boundary '\\b'"), 0;
  case 'B':
    return schema_fail(p->ctx, "schema: unsupported regex word boundary '\\B'"), 0;
  case '1':
  case '2':
  case '3':
  case '4':
  case '5':
  case '6':
  case '7':
  case '8':
  case '9':
    return schema_fail(p->ctx, "schema: unsupported regex backreference '\\%c'", c), 0;
  case 'k':
    return schema_fail(p->ctx, "schema: unsupported regex named backreference '\\k'"), 0;
  case 'p':
  case 'P':
    return schema_fail(p->ctx, "schema: unsupported regex Unicode property escape '\\%c'", c), 0;
  case 'x':
  {
    if (p->pos + 2u > p->len)
      return schema_fail(p->ctx, "schema: truncated '\\xHH' escape in regex"), 0;
    const int h0 = hex_digit(p->s[p->pos]), h1 = hex_digit(p->s[p->pos + 1u]);
    if (h0 < 0 || h1 < 0)
      return schema_fail(p->ctx, "schema: invalid '\\xHH' escape in regex"), 0;
    p->pos += 2u;
    *out_cp = (uint32_t)((h0 << 4) | h1);
    return 1;
  }
  case 'u':
  {
    if (p->pos + 4u > p->len)
      return schema_fail(p->ctx, "schema: truncated '\\uHHHH' escape in regex"), 0;
    uint32_t v = 0;
    for (int i = 0; i < 4; i++)
    {
      const int h = hex_digit(p->s[p->pos + (size_t)i]);
      if (h < 0)
        return schema_fail(p->ctx, "schema: invalid '\\uHHHH' escape in regex"), 0;
      v = (v << 4) | (uint32_t)h;
    }
    p->pos += 4u;
    if (v >= 0xD800u && v <= 0xDFFFu)
      return schema_fail(p->ctx, "schema: surrogate codepoint in regex '\\u' escape"), 0;
    *out_cp = v;
    return 1;
  }
  default:
    *out_cp = (uint8_t)c;
    return 1;
  }
}

static RxNode *parse_alt(RxParser *p);

static RxNode *parse_char_class(RxParser *p)
{
  /* '[' already consumed */
  bool neg = false;
  if (p->pos < p->len && p->s[p->pos] == '^')
    neg = true, p->pos++;

  GramByteClass cls;
  gram_class_clear(&cls);
  bool first = true;
  bool closed = false;

  while (p->pos < p->len)
  {
    if (!first && p->s[p->pos] == ']')
    {
      p->pos++;
      closed = true;
      break;
    }
    first = false;

    uint32_t cp1 = 0;
    GramByteClass sc;
    int kind1 = 1;
    if (p->s[p->pos] == '\\')
    {
      p->pos++;
      kind1 = parse_escape(p, true, &cp1, &sc);
      if (!kind1)
        return NULL;
    }
    else
    {
      const size_t n = utf8_decode((const unsigned char *)p->s + p->pos, p->len - p->pos, &cp1);
      if (n == 0)
        return schema_fail(p->ctx, "schema: invalid UTF-8 in regex character class"), NULL;
      p->pos += n;
    }

    if (kind1 == 2)
    {
      cls.bits[0] |= sc.bits[0];
      cls.bits[1] |= sc.bits[1];
      cls.bits[2] |= sc.bits[2];
      continue;
    }

    if (cp1 >= 0x80u)
      return schema_fail(p->ctx, "schema: non-ASCII character class '[...]' is not supported"), NULL;

    /* Check range a-z */
    if (p->pos + 1u < p->len && p->s[p->pos] == '-' && p->s[p->pos + 1u] != ']')
    {
      p->pos++; /* consume '-' */
      uint32_t cp2 = 0;
      GramByteClass sc2;
      int kind2 = 1;
      if (p->s[p->pos] == '\\')
      {
        p->pos++;
        kind2 = parse_escape(p, true, &cp2, &sc2);
        if (!kind2)
          return NULL;
      }
      else
      {
        const size_t n = utf8_decode((const unsigned char *)p->s + p->pos, p->len - p->pos, &cp2);
        if (n == 0)
          return schema_fail(p->ctx, "schema: invalid UTF-8 in regex range"), NULL;
        p->pos += n;
      }
      if (kind2 != 1 || cp2 >= 0x80u || cp2 < cp1)
        return schema_fail(p->ctx, "schema: invalid range in regex character class"), NULL;
      gram_class_set_range(&cls, cp1, cp2);
    }
    else
      gram_class_set(&cls, cp1);
  }

  if (!closed)
    return schema_fail(p->ctx, "schema: unterminated '[' in regex pattern"), NULL;

  if (neg)
  {
    cls.bits[0] = ~cls.bits[0];
    cls.bits[1] = ~cls.bits[1];
    if (gram_class_has(&cls, 128u))
      gram_class_clr(&cls, 128u);
    else
      gram_class_set(&cls, 128u);
  }

  if (cls.bits[0] == 0 && cls.bits[1] == 0 && !gram_class_has(&cls, 128u))
    return schema_fail(p->ctx, "schema: empty character class in regex pattern"), NULL;

  RxNode *n = rx_new(p, RX_CLASS);
  if (n)
    n->cls = cls;
  return n;
}

static RxNode *parse_atom(RxParser *p)
{
  if (p->pos >= p->len)
    return NULL;
  const char c = p->s[p->pos];
  if (c == '(')
  {
    p->pos++;
    if (p->pos < p->len && p->s[p->pos] == '?')
    {
      if (p->pos + 1u < p->len && p->s[p->pos + 1u] == ':')
        p->pos += 2u; /* non-capturing group (?:...) */
      else
        return schema_fail(p->ctx, "schema: unsupported regex group construct '(?...' (lookaround/flags)"), NULL;
    }
    if (++p->depth > SCHEMA_MAX_DEPTH)
      return schema_fail(p->ctx, "schema: regex nesting too deep"), NULL;
    RxNode *inner = parse_alt(p);
    p->depth--;
    if (!inner)
      return NULL;
    if (p->pos >= p->len || p->s[p->pos] != ')')
      return schema_rx_free(inner), schema_fail(p->ctx, "schema: missing ')' in regex pattern"), NULL;
    p->pos++;
    return inner;
  }
  if (c == '[')
  {
    p->pos++;
    return parse_char_class(p);
  }
  if (c == '.')
  {
    p->pos++;
    RxNode *n = rx_new(p, RX_CLASS);
    if (!n)
      return NULL;
    n->cls.bits[0] = ~UINT64_C(0);
    n->cls.bits[1] = ~UINT64_C(0);
    gram_class_clr(&n->cls, '\n');
    gram_class_clr(&n->cls, '\r');
    gram_class_set(&n->cls, 128u);
    return n;
  }
  if (c == '\\')
  {
    p->pos++;
    uint32_t cp = 0;
    GramByteClass cls;
    const int k = parse_escape(p, false, &cp, &cls);
    if (!k)
      return NULL;
    if (k == 2)
    {
      RxNode *n = rx_new(p, RX_CLASS);
      if (n)
        n->cls = cls;
      return n;
    }
    RxNode *n = rx_new(p, RX_LIT_CP);
    if (n)
      n->cp = cp;
    return n;
  }
  if (c == '^' || c == '$')
    return schema_fail(p->ctx, "schema: unsupported mid-pattern anchor '%c' in regex", c), NULL;
  if (c == '*' || c == '+' || c == '?' || c == '{')
    return schema_fail(p->ctx, "schema: quantifier '%c' without preceding atom in regex", c), NULL;

  uint32_t cp = 0;
  const size_t nb = utf8_decode((const unsigned char *)p->s + p->pos, p->len - p->pos, &cp);
  if (nb == 0)
    return schema_fail(p->ctx, "schema: invalid UTF-8 in regex pattern"), NULL;
  p->pos += nb;
  RxNode *n = rx_new(p, RX_LIT_CP);
  if (n)
    n->cp = cp;
  return n;
}

static RxNode *parse_quantified(RxParser *p)
{
  RxNode *atom = parse_atom(p);
  if (!atom)
    return NULL;

  while (p->pos < p->len)
  {
    const char c = p->s[p->pos];
    int32_t lo = 0, hi = 0;
    if (c == '*')
      lo = 0, hi = -1, p->pos++;
    else if (c == '+')
      lo = 1, hi = -1, p->pos++;
    else if (c == '?')
      lo = 0, hi = 1, p->pos++;
    else if (c == '{')
    {
      const size_t save = p->pos;
      p->pos++;
      if (p->pos >= p->len || !isdigit((unsigned char)p->s[p->pos]))
      {
        p->pos = save;
        break;
      }
      uint32_t m = 0;
      while (p->pos < p->len && isdigit((unsigned char)p->s[p->pos]))
      {
        m = m * 10u + (uint32_t)(p->s[p->pos++] - '0');
        if (m > SCHEMA_RX_MAX_QUANT)
          return schema_rx_free(atom), schema_fail(p->ctx, "schema: regex quantifier exceeds limit %u", SCHEMA_RX_MAX_QUANT), NULL;
      }
      lo = (int32_t)m;
      if (p->pos < p->len && p->s[p->pos] == '}')
        hi = lo, p->pos++;
      else if (p->pos < p->len && p->s[p->pos] == ',')
      {
        p->pos++;
        if (p->pos < p->len && p->s[p->pos] == '}')
          hi = -1, p->pos++;
        else
        {
          if (p->pos >= p->len || !isdigit((unsigned char)p->s[p->pos]))
            return schema_rx_free(atom), schema_fail(p->ctx, "schema: malformed regex '{m,n}' quantifier"), NULL;
          uint32_t mx = 0;
          while (p->pos < p->len && isdigit((unsigned char)p->s[p->pos]))
          {
            mx = mx * 10u + (uint32_t)(p->s[p->pos++] - '0');
            if (mx > SCHEMA_RX_MAX_QUANT)
              return schema_rx_free(atom),
                     schema_fail(p->ctx, "schema: regex quantifier exceeds limit %u", SCHEMA_RX_MAX_QUANT), NULL;
          }
          if (p->pos >= p->len || p->s[p->pos] != '}' || (int32_t)mx < lo)
            return schema_rx_free(atom), schema_fail(p->ctx, "schema: invalid regex '{m,n}' quantifier"), NULL;
          hi = (int32_t)mx;
          p->pos++;
        }
      }
      else
        return schema_rx_free(atom), schema_fail(p->ctx, "schema: malformed regex '{...}' quantifier"), NULL;
    }
    else
      break;

    /* Optional lazy '?' modifier: identical language for full-string membership */
    if (p->pos < p->len && p->s[p->pos] == '?')
      p->pos++;

    RxNode *rep = rx_new(p, RX_REPEAT);
    if (!rep || !rx_push(p, rep, atom))
    {
      schema_rx_free(rep);
      schema_rx_free(atom);
      return NULL;
    }
    rep->min_rep = lo;
    rep->max_rep = hi;
    atom = rep;
  }
  return atom;
}

static RxNode *parse_seq(RxParser *p)
{
  RxNode *seq = rx_new(p, RX_SEQ);
  if (!seq)
    return NULL;
  while (p->pos < p->len && p->s[p->pos] != '|' && p->s[p->pos] != ')')
  {
    RxNode *item = parse_quantified(p);
    if (!item || !rx_push(p, seq, item))
      return schema_rx_free(item), schema_rx_free(seq), NULL;
  }
  if (seq->n_kids == 0)
  {
    seq->kind = RX_EMPTY;
    return seq;
  }
  if (seq->n_kids == 1)
  {
    RxNode *only = seq->kids[0];
    seq->n_kids = 0;
    schema_rx_free(seq);
    return only;
  }
  return seq;
}

static RxNode *parse_alt(RxParser *p)
{
  RxNode *alt = rx_new(p, RX_ALT);
  if (!alt)
    return NULL;
  for (;;)
  {
    RxNode *branch = parse_seq(p);
    if (!branch || !rx_push(p, alt, branch))
      return schema_rx_free(branch), schema_rx_free(alt), NULL;
    if (p->pos < p->len && p->s[p->pos] == '|')
      p->pos++;
    else
      break;
  }
  if (alt->n_kids == 1)
  {
    RxNode *only = alt->kids[0];
    alt->n_kids = 0;
    schema_rx_free(alt);
    return only;
  }
  return alt;
}

RxNode *schema_rx_parse(SchemaCtx *ctx, const char *s, size_t len)
{
  RxParser rp = {.ctx = ctx, .s = s, .len = len, .pos = 0, .depth = 0, .n_nodes = 0};
  RxNode *ast = parse_alt(&rp);
  if (!ast)
    return NULL;
  if (rp.pos != rp.len)
    return schema_rx_free(ast), schema_fail(ctx, "schema: unexpected trailing characters in regex pattern"), NULL;
  return ast;
}
