/* Deterministic little-endian binary & strict RFC 4648 base64 codec for GrammarIr (grammar.h) */
#include "grammar_impl.h"

#include <stdlib.h>
#include <string.h>

/* ---- Deterministic Little-Endian Binary Codec ---- */

enum
{
  IR_VERSION = 2,
  IR_HEADER = 52, /* magic, version, flags: 8 bytes; the root rule and ten counts: 44 */
};

static void put_u32(uint8_t **p, uint32_t v)
{
  (*p)[0] = (uint8_t)(v & 0xFFu);
  (*p)[1] = (uint8_t)((v >> 8) & 0xFFu);
  (*p)[2] = (uint8_t)((v >> 16) & 0xFFu);
  (*p)[3] = (uint8_t)((v >> 24) & 0xFFu);
  *p += 4;
}

static void put_u64(uint8_t **p, uint64_t v)
{
  put_u32(p, (uint32_t)(v & 0xFFFFFFFFu));
  put_u32(p, (uint32_t)(v >> 32));
}

static bool get_u32(const uint8_t **p, const uint8_t *end, uint32_t *v)
{
  if ((size_t)(end - *p) < 4)
    return false;
  *v = (uint32_t)(*p)[0] | ((uint32_t)(*p)[1] << 8) | ((uint32_t)(*p)[2] << 16) | ((uint32_t)(*p)[3] << 24);
  *p += 4;
  return true;
}

static bool get_u64(const uint8_t **p, const uint8_t *end, uint64_t *v)
{
  uint32_t lo = 0, hi = 0;
  if (!get_u32(p, end, &lo) || !get_u32(p, end, &hi))
    return false;
  *v = (uint64_t)lo | ((uint64_t)hi << 32);
  return true;
}

uint8_t *grammar_ir_encode(const GrammarIr *ir, size_t *out_len, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (out_len)
    *out_len = 0;
  if (!grammar_ir_validate(ir, 0, err))
    return NULL;

  const size_t need = IR_HEADER + (size_t)ir->n_trig * 4u + (size_t)ir->n_stops * 4u + (size_t)ir->n_bans * 4u +
                      (size_t)ir->n_classes * 32u + (size_t)ir->n_forbids * 8u + (size_t)ir->n_rules * 8u +
                      (size_t)ir->n_alts * 8u + (size_t)ir->n_elems * 12u + (size_t)ir->n_spans * 16u +
                      (size_t)ir->n_bytes;
  if (need > GRAM_MAX_IR_BYTES)
    return osmos_fail(err, "the tools or schema are too large: a grammar of %zu bytes (at most %u)", need, GRAM_MAX_IR_BYTES), NULL;

  uint8_t *buf = malloc(need);
  if (!buf)
    return osmos_fail(err, "grammar: out of memory"), NULL;

  uint8_t *p = buf;
  p[0] = 'O', p[1] = 'S', p[2] = 'G', p[3] = 'R';
  p[4] = IR_VERSION;
  p[5] = ir->mode;
  p[6] = ir->trig_kind;
  p[7] = ir->trig_ban_stops ? 1 : 0;
  p += 8;

  put_u32(&p, ir->root_rule);
  put_u32(&p, ir->n_trig);
  put_u32(&p, ir->n_stops);
  put_u32(&p, ir->n_bans);
  put_u32(&p, ir->n_rules);
  put_u32(&p, ir->n_alts);
  put_u32(&p, ir->n_elems);
  put_u32(&p, ir->n_bytes);
  put_u32(&p, ir->n_classes);
  put_u32(&p, ir->n_forbids);
  put_u32(&p, ir->n_spans);

  for (uint32_t i = 0; i < ir->n_trig; i++)
    put_u32(&p, (uint32_t)ir->trig_toks[i]);
  for (uint32_t i = 0; i < ir->n_stops; i++)
    put_u32(&p, (uint32_t)ir->stop_tokens[i]);
  for (uint32_t i = 0; i < ir->n_bans; i++)
    put_u32(&p, (uint32_t)ir->ban_tokens[i]);
  for (uint32_t i = 0; i < ir->n_classes; i++)
    for (int k = 0; k < 4; k++)
      put_u64(&p, ir->classes[i].bits[k]);
  for (uint32_t i = 0; i < ir->n_forbids; i++)
    put_u32(&p, ir->forbids[i].off), put_u32(&p, ir->forbids[i].len);
  for (uint32_t i = 0; i < ir->n_rules; i++)
    put_u32(&p, ir->rules[i].alt_off), put_u32(&p, ir->rules[i].n_alts);
  for (uint32_t i = 0; i < ir->n_alts; i++)
    put_u32(&p, ir->alts[i].elem_off), put_u32(&p, ir->alts[i].n_elems);
  for (uint32_t i = 0; i < ir->n_elems; i++)
  {
    p[0] = ir->elems[i].kind, p[1] = 0, p[2] = 0, p[3] = 0;
    p += 4;
    put_u32(&p, ir->elems[i].a);
    put_u32(&p, ir->elems[i].b);
  }
  for (uint32_t i = 0; i < ir->n_spans; i++)
  {
    put_u32(&p, ir->spans[i].cls), put_u32(&p, (uint32_t)ir->spans[i].forbid);
    put_u32(&p, ir->spans[i].min), put_u32(&p, ir->spans[i].max);
  }
  if (ir->n_bytes)
    memcpy(p, ir->bytes, ir->n_bytes), p += ir->n_bytes;

  if (out_len)
    *out_len = (size_t)(p - buf);
  return buf;
}

GrammarIr *grammar_ir_decode(const uint8_t *data, size_t len, int32_t vocab, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!data || len < IR_HEADER || len > GRAM_MAX_IR_BYTES)
    return osmos_fail(err, "grammar: invalid IR size %zu", len), NULL;
  if (data[0] != 'O' || data[1] != 'S' || data[2] != 'G' || data[3] != 'R')
    return osmos_fail(err, "grammar: bad IR magic"), NULL;
  if (data[4] != IR_VERSION)
    return osmos_fail(err, "grammar: unsupported IR version %u", data[4]), NULL;
  if (data[7] > 1)
    return osmos_fail(err, "grammar: invalid trigger flag"), NULL;

  GrammarIr *ir = calloc(1, sizeof *ir);
  if (!ir)
    return osmos_fail(err, "grammar: out of memory"), NULL;

  ir->mode = data[5];
  ir->trig_kind = data[6];
  ir->trig_ban_stops = data[7] != 0;

  const uint8_t *p = data + 8, *const end = data + len;
  bool ok = get_u32(&p, end, &ir->root_rule) && get_u32(&p, end, &ir->n_trig) && get_u32(&p, end, &ir->n_stops) &&
            get_u32(&p, end, &ir->n_bans) && get_u32(&p, end, &ir->n_rules) && get_u32(&p, end, &ir->n_alts) &&
            get_u32(&p, end, &ir->n_elems) && get_u32(&p, end, &ir->n_bytes) && get_u32(&p, end, &ir->n_classes) &&
            get_u32(&p, end, &ir->n_forbids) && get_u32(&p, end, &ir->n_spans);
  if (!ok || ir->n_trig > GRAM_MAX_TRIG_SEQS || ir->n_stops > GRAM_MAX_STOPS || ir->n_bans > GRAM_MAX_BANS ||
      ir->n_rules > GRAM_MAX_RULES || ir->n_alts > GRAM_MAX_ALTS || ir->n_elems > GRAM_MAX_ELEMS ||
      ir->n_bytes > GRAM_MAX_BYTES || ir->n_classes > GRAM_MAX_CLASSES || ir->n_forbids > GRAM_MAX_FORBIDS ||
      ir->n_spans > GRAM_MAX_SPANS)
  {
    grammar_ir_destroy(ir);
    return osmos_fail(err, "grammar: IR header exceeds safety limits"), NULL;
  }

  const size_t expect = IR_HEADER + (size_t)ir->n_trig * 4u + (size_t)ir->n_stops * 4u + (size_t)ir->n_bans * 4u +
                        (size_t)ir->n_classes * 32u + (size_t)ir->n_forbids * 8u + (size_t)ir->n_rules * 8u +
                        (size_t)ir->n_alts * 8u + (size_t)ir->n_elems * 12u + (size_t)ir->n_spans * 16u +
                      (size_t)ir->n_bytes;
  if (expect != len)
  {
    grammar_ir_destroy(ir);
    return osmos_fail(err, "grammar: IR length mismatch (got %zu, expected %zu)", len, expect), NULL;
  }

  if (ir->n_rules && !(ir->rules = calloc(ir->n_rules, sizeof *ir->rules)))
    ok = false;
  if (ok && ir->n_alts && !(ir->alts = calloc(ir->n_alts, sizeof *ir->alts)))
    ok = false;
  if (ok && ir->n_elems && !(ir->elems = calloc(ir->n_elems, sizeof *ir->elems)))
    ok = false;
  if (ok && ir->n_bytes && !(ir->bytes = malloc(ir->n_bytes)))
    ok = false;
  if (ok && ir->n_classes && !(ir->classes = calloc(ir->n_classes, sizeof *ir->classes)))
    ok = false;
  if (ok && ir->n_forbids && !(ir->forbids = calloc(ir->n_forbids, sizeof *ir->forbids)))
    ok = false;
  if (ok && ir->n_spans && !(ir->spans = calloc(ir->n_spans, sizeof *ir->spans)))
    ok = false;
  if (!ok)
  {
    grammar_ir_destroy(ir);
    return osmos_fail(err, "grammar: out of memory"), NULL;
  }

  uint32_t tmp = 0;
  for (uint32_t i = 0; ok && i < ir->n_trig; i++)
    ok = get_u32(&p, end, &tmp), ir->trig_toks[i] = (int32_t)tmp;
  for (uint32_t i = 0; ok && i < ir->n_stops; i++)
    ok = get_u32(&p, end, &tmp), ir->stop_tokens[i] = (int32_t)tmp;
  for (uint32_t i = 0; ok && i < ir->n_bans; i++)
    ok = get_u32(&p, end, &tmp), ir->ban_tokens[i] = (int32_t)tmp;
  for (uint32_t i = 0; ok && i < ir->n_classes; i++)
    for (int k = 0; ok && k < 4; k++)
      ok = get_u64(&p, end, &ir->classes[i].bits[k]);
  for (uint32_t i = 0; ok && i < ir->n_forbids; i++)
    ok = get_u32(&p, end, &ir->forbids[i].off) && get_u32(&p, end, &ir->forbids[i].len);
  for (uint32_t i = 0; ok && i < ir->n_rules; i++)
    ok = get_u32(&p, end, &ir->rules[i].alt_off) && get_u32(&p, end, &ir->rules[i].n_alts);
  for (uint32_t i = 0; ok && i < ir->n_alts; i++)
    ok = get_u32(&p, end, &ir->alts[i].elem_off) && get_u32(&p, end, &ir->alts[i].n_elems);
  for (uint32_t i = 0; ok && i < ir->n_elems; i++)
  {
    if ((size_t)(end - p) < 4 || p[1] || p[2] || p[3])
    {
      ok = false;
      break;
    }
    ir->elems[i].kind = p[0];
    p += 4;
    ok = get_u32(&p, end, &ir->elems[i].a) && get_u32(&p, end, &ir->elems[i].b);
  }
  for (uint32_t i = 0; ok && i < ir->n_spans; i++)
  {
    ok = get_u32(&p, end, &ir->spans[i].cls) && get_u32(&p, end, &tmp) && get_u32(&p, end, &ir->spans[i].min) &&
         get_u32(&p, end, &ir->spans[i].max);
    ir->spans[i].forbid = (int32_t)tmp;
  }
  if (ok && ir->n_bytes)
    memcpy(ir->bytes, p, ir->n_bytes), p += ir->n_bytes;

  if (!ok || p != end)
  {
    grammar_ir_destroy(ir);
    return osmos_fail(err, "grammar: truncated or corrupt IR payload"), NULL;
  }

  gram_ir_finalize_runtime(ir);
  if (!grammar_ir_validate(ir, vocab, err))
  {
    grammar_ir_destroy(ir);
    return NULL;
  }
  return ir;
}

/* ---- Strict RFC 4648 Base64 Wire Codec ---- */

static const char B64_ENC[65] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

static int b64_val(unsigned char c)
{
  if (c >= 'A' && c <= 'Z')
    return c - 'A';
  if (c >= 'a' && c <= 'z')
    return c - 'a' + 26;
  if (c >= '0' && c <= '9')
    return c - '0' + 52;
  if (c == '+')
    return 62;
  if (c == '/')
    return 63;
  return -1;
}

char *grammar_ir_encode_b64(const GrammarIr *ir, size_t *out_len, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (out_len)
    *out_len = 0;
  size_t raw_len = 0;
  uint8_t *raw = grammar_ir_encode(ir, &raw_len, err);
  if (!raw)
    return NULL;

  const size_t blen = ((raw_len + 2u) / 3u) * 4u;
  char *out = malloc(blen + 1u);
  if (!out)
  {
    free(raw);
    return osmos_fail(err, "grammar: out of memory"), NULL;
  }
  size_t o = 0;
  for (size_t i = 0; i < raw_len; i += 3u)
  {
    const uint32_t a = raw[i];
    const uint32_t b = i + 1u < raw_len ? raw[i + 1u] : 0u;
    const uint32_t c = i + 2u < raw_len ? raw[i + 2u] : 0u;
    const uint32_t v = (a << 16) | (b << 8) | c;
    out[o++] = B64_ENC[(v >> 18) & 63u];
    out[o++] = B64_ENC[(v >> 12) & 63u];
    out[o++] = i + 1u < raw_len ? B64_ENC[(v >> 6) & 63u] : '=';
    out[o++] = i + 2u < raw_len ? B64_ENC[v & 63u] : '=';
  }
  out[o] = '\0';
  free(raw);
  if (out_len)
    *out_len = o;
  return out;
}

GrammarIr *grammar_ir_decode_b64(const char *b64, size_t len, int32_t vocab, char err[OSMOS_ERR])
{
  osmos_clear(err);
  const size_t max_b64 = ((GRAM_MAX_IR_BYTES + 2u) / 3u) * 4u;
  if (!b64 || len == 0 || (len & 3u) != 0 || len > max_b64)
    return osmos_fail(err, "grammar: invalid base64 length %zu", len), NULL;

  size_t pad = 0;
  if (b64[len - 1] == '=')
    pad++;
  if (b64[len - 2] == '=')
    pad++;
  const size_t raw_len = (len / 4u) * 3u - pad;
  if (raw_len > GRAM_MAX_IR_BYTES)
    return osmos_fail(err, "grammar: decoded IR exceeds %u bytes", GRAM_MAX_IR_BYTES), NULL;

  uint8_t *raw = malloc(raw_len ? raw_len : 1u);
  if (!raw)
    return osmos_fail(err, "grammar: out of memory"), NULL;

  size_t o = 0;
  for (size_t i = 0; i < len; i += 4u)
  {
    const bool last = (i + 4u == len);
    const int v0 = b64_val((unsigned char)b64[i]);
    const int v1 = b64_val((unsigned char)b64[i + 1u]);
    const bool p2 = last && b64[i + 2u] == '=';
    const bool p3 = last && b64[i + 3u] == '=';
    if (p2 && !p3)
    {
      free(raw);
      return osmos_fail(err, "grammar: invalid base64 padding"), NULL;
    }
    const int v2 = p2 ? 0 : b64_val((unsigned char)b64[i + 2u]);
    const int v3 = p3 ? 0 : b64_val((unsigned char)b64[i + 3u]);
    if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0)
    {
      free(raw);
      return osmos_fail(err, "grammar: invalid base64 character"), NULL;
    }
    if ((p2 && (v1 & 0x0F)) || (p3 && !p2 && (v2 & 0x03)))
    {
      free(raw);
      return osmos_fail(err, "grammar: non-canonical base64 padding bits"), NULL;
    }
    const uint32_t v = ((uint32_t)v0 << 18) | ((uint32_t)v1 << 12) | ((uint32_t)v2 << 6) | (uint32_t)v3;
    raw[o++] = (uint8_t)((v >> 16) & 0xFFu);
    if (!p2)
      raw[o++] = (uint8_t)((v >> 8) & 0xFFu);
    if (!p3)
      raw[o++] = (uint8_t)(v & 0xFFu);
  }

  GrammarIr *ir = grammar_ir_decode(raw, o, vocab, err);
  free(raw);
  return ir;
}
