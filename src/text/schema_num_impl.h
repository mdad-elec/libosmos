/* Internal exact-decimal representation & integer-range helpers shared by schema_int.c and schema_num.c */
#pragma once

#include "schema_impl.h"

typedef struct DecVal
{
  bool neg;      /* true iff value < 0 (canonical: 0 is always neg=false) */
  uint64_t ip;   /* integer magnitude >= 0 */
  char frac[24]; /* fractional digits, canonicalized with NO trailing '0's */
  uint8_t flen;
} DecVal;

int schema_dec_cmp_mag(uint64_t ip_a, const char *fa, uint8_t la, uint64_t ip_b, const char *fb, uint8_t lb);
int schema_dec_cmp(const DecVal *a, const DecVal *b);
bool schema_parse_json_dec(SchemaCtx *ctx, const Json *j, const char *kw, DecVal *out);
int32_t schema_compile_pos_uint_range(SchemaCtx *ctx, uint64_t lo, bool has_hi, uint64_t hi);
