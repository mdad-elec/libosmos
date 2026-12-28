/* Internal shared definitions for src/text/schema_*.c */
#pragma once

#include "osmos/text/schema_grammar.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define SCHEMA_MAX_DEPTH     64u
#define SCHEMA_MAX_REPEAT    256u
#define SCHEMA_MAX_LENGTH    (GRAM_SPAN_UNBOUNDED - 1u) /* minLength, maxLength */
#define SCHEMA_MAX_MEMO      512u
#define SCHEMA_MAX_REGEX_LEN 2048u

enum
{
  TY_OBJECT  = 1u << 0,
  TY_ARRAY   = 1u << 1,
  TY_STRING  = 1u << 2,
  TY_NUMBER  = 1u << 3,
  TY_INTEGER = 1u << 4,
  TY_BOOLEAN = 1u << 5,
  TY_NULL    = 1u << 6,
  TY_ALL     = 0x7Fu,
};

typedef struct SchemaMemo
{
  const Json *node;
  int32_t rule;
} SchemaMemo;

/* the JSON primitive rules, made once a builder (gram_build_slots; -1: not yet) */
typedef struct SchemaPrims
{
  int32_t r_ws;
  int32_t r_value;
  int32_t r_object;
  int32_t r_array;
  int32_t r_string;
  int32_t r_str_body;
  int32_t r_str_any; /* unquoted zero-or-more JSON string chars (for unanchored regex) */
  int32_t r_str_char;
  int32_t r_esc;
  int32_t r_number;
  int32_t r_integer;
  int32_t r_boolean;
  int32_t r_null;
  int32_t r_digit;      /* [0-9] */
  int32_t r_digit19;    /* [1-9] */
  int32_t r_digits;     /* [0-9]* */
  int32_t r_digits1;    /* [0-9]+ */
  int32_t r_zero_star;  /* 0* */
  int32_t r_zero_plus;  /* 0+ */
  int32_t r_frac_pos;   /* 0* [1-9] [0-9]* (strictly > 0 fractional digits) */
  int32_t c_jstr_unesc; /* class index for unescaped JSON string chars */
  int32_t c_utf8_all;   /* class index for all valid UTF-8 chars */
} SchemaPrims;
_Static_assert(sizeof(SchemaPrims) <= GRAM_BUILD_SLOTS * sizeof(int32_t), "SchemaPrims fits the builder's slots");

typedef struct SchemaCtx
{
  GrammarBuilder *b;
  const Json *root;
  char *err;
  bool failed;
  uint32_t depth;

  SchemaPrims *p;

  SchemaMemo memo[SCHEMA_MAX_MEMO];
  uint32_t n_memo;

  /* schemas merged on the way: memo holds their nodes' addresses, so they live as long as it */
  Json **kept;
  size_t n_kept;
} SchemaCtx;

/* Error & recursive node driver (schema_grammar.c) */
void schema_fail(SchemaCtx *ctx, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
int32_t schema_compile_node(SchemaCtx *ctx, const Json *schema, int32_t target_rule);
void schema_ctx_init(SchemaCtx *ctx, GrammarBuilder *b, const Json *root, char err[OSMOS_ERR]);
void schema_ctx_free(SchemaCtx *ctx);
/* an entry point's end: ctx freed, and err says why where rule < 0 */
int32_t schema_ctx_end(SchemaCtx *ctx, int32_t rule);
/* j, freed with ctx (NULL: out of memory, or the failure that made it NULL) */
Json *schema_keep(SchemaCtx *ctx, Json *j);
/* a copy of obj without kw, $defs and what only describes */
Json *schema_without(SchemaCtx *ctx, const Json *obj, const char *kw);
/* the types schema's own keywords allow */
bool schema_type_mask(SchemaCtx *ctx, const Json *schema, uint32_t *mask);

/* Lazy RFC 8259 JSON primitive rules & const compiler (schema_prim.c) */
int32_t schema_byte_range_class(SchemaCtx *ctx, unsigned lo, unsigned hi);
int32_t schema_r_ws(SchemaCtx *ctx);
int32_t schema_r_value(SchemaCtx *ctx);
int32_t schema_r_object(SchemaCtx *ctx);
int32_t schema_r_array(SchemaCtx *ctx);
int32_t schema_r_string(SchemaCtx *ctx);
int32_t schema_r_str_body(SchemaCtx *ctx);
int32_t schema_r_str_any(SchemaCtx *ctx);
int32_t schema_r_str_char(SchemaCtx *ctx);
int32_t schema_r_esc(SchemaCtx *ctx);
int32_t schema_r_number(SchemaCtx *ctx);
int32_t schema_r_integer(SchemaCtx *ctx);
int32_t schema_r_boolean(SchemaCtx *ctx);
int32_t schema_r_null(SchemaCtx *ctx);
int32_t schema_r_digit(SchemaCtx *ctx);
int32_t schema_r_digit19(SchemaCtx *ctx);
int32_t schema_r_digits(SchemaCtx *ctx);
int32_t schema_r_digits1(SchemaCtx *ctx);
int32_t schema_r_zero_star(SchemaCtx *ctx);
int32_t schema_r_zero_plus(SchemaCtx *ctx);
int32_t schema_r_frac_pos(SchemaCtx *ctx);
int32_t schema_c_jstr_unesc(SchemaCtx *ctx);
GramByteClass schema_jstr_class(void); /* a JSON string's characters, escapes among them */
int32_t schema_c_utf8_all(SchemaCtx *ctx);
int32_t schema_compile_json_const(SchemaCtx *ctx, const Json *v);

/* Keyword validation, $ref resolution, type masks, and allOf merger (schema_merge.c) */
bool schema_is_meta_keyword(const char *k);
bool schema_validate_keywords(SchemaCtx *ctx, const Json *schema);
const Json *schema_resolve_ref(SchemaCtx *ctx, const char *ref);
bool schema_parse_type_mask(SchemaCtx *ctx, const Json *j_type, uint32_t *out);
bool schema_json_matches_type_mask(const Json *v, uint32_t mask);
bool schema_json_equal(const Json *a, const Json *b);
bool schema_parse_nonneg_int(SchemaCtx *ctx, const Json *j, const char *kw, uint32_t max_val, uint32_t *out);
Json *schema_json_clone(const Json *j);
Json *schema_json_type_of_mask(uint32_t mask);
bool schema_json_obj_set(Json *obj, const char *key, Json *val);
Json *schema_resolve_and_flatten(SchemaCtx *ctx, const Json *s, uint32_t depth);
Json *schema_merge_two(SchemaCtx *ctx, const Json *a_raw, const Json *b_raw, uint32_t depth);

/* a string schema's limits (max GRAM_SPAN_UNBOUNDED: none); pattern and format NULL, or its only limit */
typedef struct SchemaStringLimits
{
  uint32_t min, max;
  const Json *pattern, *format;
} SchemaStringLimits;
bool schema_string_limits(SchemaCtx *ctx, const Json *schema, SchemaStringLimits *out);

/* a key none of keys[0..n) (sorted here), of cls's characters (schema_key.c) */
int32_t schema_key_except(SchemaCtx *ctx, SchemaKey *keys, size_t n, const GramByteClass *cls);

/* String, object, and array structure compilers (schema_struct.c) */
int32_t schema_compile_string(SchemaCtx *ctx, const Json *schema);
int32_t schema_compile_object(SchemaCtx *ctx, const Json *schema);
int32_t schema_compile_array(SchemaCtx *ctx, const Json *schema);

/* Exact decimal integer & number range compilers (schema_int.c / schema_num.c) */
int32_t schema_compile_integer(SchemaCtx *ctx, const Json *schema);
int32_t schema_compile_number(SchemaCtx *ctx, const Json *schema);

/* Regular-expression pattern & format compiler (schema_regex.c) */
/* raw_mode == false: matches JSON-escaped string content (WITHOUT surrounding quotes)
 * raw_mode == true:  matches raw unescaped UTF-8 string content */
int32_t schema_compile_pattern(SchemaCtx *ctx, const char *pat, size_t len, bool raw_mode);
int32_t schema_compile_format(SchemaCtx *ctx, const char *fmt, bool raw_mode);
