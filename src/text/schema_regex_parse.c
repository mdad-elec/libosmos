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
  if (!gram_build_ok(p->ctx->b))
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
  const GramByteClass any = gram_text_any();
  for (int i = 0; i < 3; i++)
    cls->bits[i] |= neg ? tmp.bits[i] ^ any.bits[i] : tmp.bits[i];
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
  case 'k':
    return schema_fail(p->ctx, "schema: unsupported regex named backreference '\\k'"), 0;
  case 'p':
  case 'P':
    return schema_fail(p->ctx, "schema: unsupported regex Unicode property escape '\\%c'", c), 0;
  case 'x':
  case 'u':
  {
    uint32_t v = 0;
    for (int i = c == 'x' ? 2 : 4; i > 0; i--, p->pos++)
    {
      const int h = p->pos < p->len ? hex_digit(p->s[p->pos]) : -1;
      if (h < 0)
        return schema_fail(p->ctx, "schema: invalid '\\%c' escape in regex", c), 0;
      v = (v << 4) | (uint32_t)h;
    }
    if (v >= 0xD800u && v <= 0xDFFFu)
      return schema_fail(p->ctx, "schema: surrogate codepoint in regex '\\u' escape"), 0;
    *out_cp = v;
    return 1;
  }
  default:
    if (c >= '1' && c <= '9')
      return schema_fail(p->ctx, "schema: unsupported regex backreference '\\%c'", c), 0;
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))
      return schema_fail(p->ctx, "schema: unsupported regex escape '\\%c'", c), 0;
    if ((unsigned char)c >= 0x80u)
    {
      p->pos--;
      const size_t nb = utf8_decode((const unsigned char *)p->s + p->pos, p->len - p->pos, out_cp);
      if (!nb)
        return schema_fail(p->ctx, "schema: invalid UTF-8 after backslash in regex"), 0;
      p->pos += nb;
      return 1;
    }
    *out_cp = (uint8_t)c;
    return 1;
  }
}

static RxNode *parse_alt(RxParser *p);

/* a class's next character, or its shorthand: as parse_escape */
static int class_item(RxParser *p, uint32_t *cp, GramByteClass *cls)
{
  if (p->s[p->pos] == '\\')
    return p->pos++, parse_escape(p, true, cp, cls);
  const size_t n = utf8_decode((const unsigned char *)p->s + p->pos, p->len - p->pos, cp);
  p->pos += n;
  if (!n)
    schema_fail(p->ctx, "schema: invalid UTF-8 in regex character class");
  return n ? 1 : 0;
}

/* what follows a '[' */
static RxNode *parse_char_class(RxParser *p)
{
  const bool neg = p->pos < p->len && p->s[p->pos] == '^';
  p->pos += neg;
  GramByteClass cls;
  gram_class_clear(&cls);
  bool closed = false;
  for (bool first = true; p->pos < p->len && !closed; first = false)
  {
    if (!first && p->s[p->pos] == ']')
    {
      p->pos++, closed = true;
      break;
    }
    uint32_t from = 0, to = 0;
    GramByteClass sc;
    int kind = class_item(p, &from, &sc);
    if (!kind)
      return NULL;
    if (kind == 2)
    {
      for (int i = 0; i < 3; i++)
        cls.bits[i] |= sc.bits[i];
      continue;
    }
    if (from >= 0x80u)
      return schema_fail(p->ctx, "schema: non-ASCII character class '[...]' is not supported"), NULL;
    to = from;
    if (p->pos + 1u < p->len && p->s[p->pos] == '-' && p->s[p->pos + 1u] != ']')
    {
      p->pos++;
      kind = class_item(p, &to, &sc);
      if (kind != 1 || to >= 0x80u || to < from)
        return schema_fail(p->ctx, "schema: invalid range in regex character class"), NULL;
    }
    gram_class_set_range(&cls, from, to);
  }

  if (!closed)
    return schema_fail(p->ctx, "schema: unterminated '[' in regex pattern"), NULL;

  const GramByteClass any = gram_text_any();
  for (int i = 0; neg && i < 3; i++)
    cls.bits[i] ^= any.bits[i];
  if (!cls.bits[0] && !cls.bits[1] && !cls.bits[2])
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
    n->cls = gram_text_any();
    gram_class_clr(&n->cls, '\n');
    gram_class_clr(&n->cls, '\r');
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

/* the number at p, or -1 */
static int32_t parse_count(RxParser *p)
{
  if (p->pos >= p->len || !isdigit((unsigned char)p->s[p->pos]))
    return -1;
  uint32_t n = 0;
  for (; p->pos < p->len && isdigit((unsigned char)p->s[p->pos]) && n <= SCHEMA_RX_MAX_QUANT; p->pos++)
    n = n * 10u + (uint32_t)(p->s[p->pos] - '0');
  if (n > SCHEMA_RX_MAX_QUANT)
    schema_fail(p->ctx, "schema: regex quantifier exceeds limit %u", SCHEMA_RX_MAX_QUANT);
  return (int32_t)n;
}

/* the quantifier at p, if there is one; hi -1: no end */
static bool parse_quantifier(RxParser *p, int32_t *lo, int32_t *hi)
{
  const char c = p->pos < p->len ? p->s[p->pos] : '\0';
  if (c == '*' || c == '+' || c == '?')
  {
    p->pos++;
    *lo = c == '+', *hi = c == '?' ? 1 : -1;
    return true;
  }
  if (c != '{' || p->pos + 1u >= p->len || !isdigit((unsigned char)p->s[p->pos + 1u]))
    return false;
  p->pos++;
  *lo = *hi = parse_count(p);
  const bool range = p->pos < p->len && p->s[p->pos] == ',';
  if (range)
    p->pos++, *hi = parse_count(p);
  if (p->pos >= p->len || p->s[p->pos] != '}' || (range && *hi >= 0 && *hi < *lo))
    return schema_fail(p->ctx, "schema: invalid regex '{m,n}' quantifier"), false;
  p->pos++;
  return true;
}

static RxNode *parse_quantified(RxParser *p)
{
  RxNode *atom = parse_atom(p);
  int32_t lo = 0, hi = 0;
  if (atom && parse_quantifier(p, &lo, &hi))
  {
    if (!gram_build_ok(p->ctx->b))
      return schema_rx_free(atom), NULL;
    /* Optional lazy '?' modifier: identical language for full-string membership */
    if (p->pos < p->len && p->s[p->pos] == '?')
      p->pos++;
    /* Reject stacked quantifiers (e.g. a**, a?+, a{2}{3}, a+??) */
    if (p->pos < p->len)
    {
      const char nx = p->s[p->pos];
      if (nx == '*' || nx == '+' || nx == '?' ||
          (nx == '{' && p->pos + 1u < p->len && isdigit((unsigned char)p->s[p->pos + 1u])))
        return schema_rx_free(atom), schema_fail(p->ctx, "schema: stacked regex quantifiers are not supported"), NULL;
    }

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
  else if (atom && !gram_build_ok(p->ctx->b))
    return schema_rx_free(atom), NULL;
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
