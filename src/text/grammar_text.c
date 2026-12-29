/* the character automaton the text elements step by: RFC 3629 UTF-8 (utf8.h's, byte by byte), and JSON's escapes where a
   class takes them (grammar_impl.h) */
#include "grammar_impl.h"

#include <string.h>

enum
{
  TEXT_BETWEEN = 0,
  TEXT_ESC = 8,      /* after a backslash */
  TEXT_HEX = 9,      /* after \u: 1st hex digit */
  TEXT_HEX2 = 10,    /* non-D BMP: 3 hex digits left */
  TEXT_HEX3 = 11,    /* 2 hex digits left (BMP or low surrogate tail) */
  TEXT_HEX4 = 12,    /* 1 hex digit left (BMP or low surrogate end) */
  TEXT_UD = 13,      /* after \u[dD]: 0..7 -> BMP, 8..B -> high surrogate, C..F -> rejected */
  TEXT_HI3 = 14,     /* 3rd hex digit of high surrogate */
  TEXT_HI4 = 15,     /* 4th hex digit of high surrogate */
  TEXT_SUR_BS = 16,  /* expecting '\' of low surrogate */
  TEXT_SUR_U = 17,   /* expecting 'u' of low surrogate */
  TEXT_SUR_D = 18,   /* expecting 'd'/'D' of low surrogate */
  TEXT_SUR_LO2 = 19, /* expecting [c-fC-F] of low surrogate -> TEXT_HEX3 */
};

static bool is_simple_escape(uint8_t b) { return b && strchr("\"\\/bfnrt", b); }
static bool is_hex(uint8_t b) { return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F'); }
static bool is_hi_sur2(uint8_t b) { return b == '8' || b == '9' || b == 'a' || b == 'b' || b == 'A' || b == 'B'; }
static bool is_lo_sur2(uint8_t b) { return (b >= 'c' && b <= 'f') || (b >= 'C' && b <= 'F'); }

/* ---- Exact RFC 3629 UTF-8 byte automaton (matches utf8.h bit-for-bit) ---- */

int gram_text_next(const GramByteClass *cls, uint8_t sub, uint8_t b)
{
  switch (sub)
  {
  case TEXT_BETWEEN:
    if (b == '\\' && gram_class_has(cls, GRAM_CLASS_JSON_ESC))
      return TEXT_ESC;
    if (b < 0x80u)
      return gram_class_has(cls, b) ? 0 : -1;
    if (!gram_class_has(cls, 128u))
      return -1;
    if (b >= 0xC2u && b <= 0xDFu)
      return 1;
    if (b == 0xE0u)
      return 2;
    if ((b >= 0xE1u && b <= 0xECu) || (b >= 0xEEu && b <= 0xEFu))
      return 3;
    if (b == 0xEDu)
      return 4;
    if (b == 0xF0u)
      return 5;
    if (b >= 0xF1u && b <= 0xF3u)
      return 6;
    if (b == 0xF4u)
      return 7;
    return -1;
  case 1:
    return (b >= 0x80u && b <= 0xBFu) ? 0 : -1;
  case 2:
    return (b >= 0xA0u && b <= 0xBFu) ? 1 : -1;
  case 3:
    return (b >= 0x80u && b <= 0xBFu) ? 1 : -1;
  case 4:
    return (b >= 0x80u && b <= 0x9Fu) ? 1 : -1;
  case 5:
    return (b >= 0x90u && b <= 0xBFu) ? 3 : -1;
  case 6:
    return (b >= 0x80u && b <= 0xBFu) ? 3 : -1;
  case 7:
    return (b >= 0x80u && b <= 0x8Fu) ? 3 : -1;
  case TEXT_ESC:
    return b == 'u' ? TEXT_HEX : is_simple_escape(b) ? TEXT_BETWEEN : -1;
  case TEXT_HEX:
    return (b == 'd' || b == 'D') ? TEXT_UD : is_hex(b) ? TEXT_HEX2 : -1;
  case TEXT_HEX2:
    return is_hex(b) ? TEXT_HEX3 : -1;
  case TEXT_HEX3:
    return is_hex(b) ? TEXT_HEX4 : -1;
  case TEXT_HEX4:
    return is_hex(b) ? TEXT_BETWEEN : -1;
  case TEXT_UD:
    return (b >= '0' && b <= '7') ? TEXT_HEX3 : is_hi_sur2(b) ? TEXT_HI3 : -1;
  case TEXT_HI3:
    return is_hex(b) ? TEXT_HI4 : -1;
  case TEXT_HI4:
    return is_hex(b) ? TEXT_SUR_BS : -1;
  case TEXT_SUR_BS:
    return b == '\\' ? TEXT_SUR_U : -1;
  case TEXT_SUR_U:
    return b == 'u' ? TEXT_SUR_D : -1;
  case TEXT_SUR_D:
    return (b == 'd' || b == 'D') ? TEXT_SUR_LO2 : -1;
  case TEXT_SUR_LO2:
    return is_lo_sur2(b) ? TEXT_HEX3 : -1;
  default:
    return -1;
  }
}

void gram_text_bytes(const GramByteClass *cls, uint8_t sub, GramByteClass *out)
{
  switch (sub)
  {
  case TEXT_BETWEEN:
    if (gram_class_has(cls, GRAM_CLASS_JSON_ESC))
      gram_class_set(out, '\\');
    out->bits[0] |= cls->bits[0];
    out->bits[1] |= cls->bits[1];
    if (gram_class_has(cls, 128u))
      gram_class_set_range(out, 0xC2u, 0xF4u);
    break;
  case 1:
  case 3:
  case 6:
    gram_class_set_range(out, 0x80u, 0xBFu);
    break;
  case 2:
    gram_class_set_range(out, 0xA0u, 0xBFu);
    break;
  case 4:
    gram_class_set_range(out, 0x80u, 0x9Fu);
    break;
  case 5:
    gram_class_set_range(out, 0x90u, 0xBFu);
    break;
  case 7:
    gram_class_set_range(out, 0x80u, 0x8Fu);
    break;
  case TEXT_ESC:
  case TEXT_HEX:
  case TEXT_HEX2:
  case TEXT_HEX3:
  case TEXT_HEX4:
  case TEXT_UD:
  case TEXT_HI3:
  case TEXT_HI4:
  case TEXT_SUR_BS:
  case TEXT_SUR_U:
  case TEXT_SUR_D:
  case TEXT_SUR_LO2:
    for (unsigned b = 0; b < 0x80u; b++)
      if (gram_text_next(cls, sub, (uint8_t)b) >= 0)
        gram_class_set(out, b);
    break;
  default:
    break;
  }
}

GramByteClass gram_text_any(void)
{
  GramByteClass c;
  c.bits[0] = ~UINT64_C(0);
  c.bits[1] = ~UINT64_C(0);
  c.bits[2] = UINT64_C(1); /* bit 128 = non-ASCII valid UTF-8 */
  c.bits[3] = 0;
  return c;
}

int32_t gram_build_ws(GrammarBuilder *b)
{
  GramByteClass c;
  gram_class_clear(&c);
  for (const char *s = " \t\n\r"; *s; s++)
    gram_class_set(&c, (uint8_t)*s);
  const GramSpan sp = {.cls = (uint32_t)gram_build_add_class(b, &c), .forbid = -1, .max = GRAM_WS_MAX};
  const int32_t span = gram_build_add_span(b, &sp), r = gram_build_rule(b);
  GRAM_ALT(b, r, gram_elem_span(span));
  return r;
}
