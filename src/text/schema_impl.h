/* Internal shared definitions for src/text/schema_*.c */
#pragma once

#include "osmos/text/schema_grammar.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define SCHEMA_MAX_DEPTH       64u
#define SCHEMA_MAX_REPEAT      256u
#define SCHEMA_MAX_LENGTH      (GRAM_SPAN_UNBOUNDED - 1u) /* minLength, maxLength */
#define SCHEMA_MAX_MEMO        512u
#define SCHEMA_MAX_REGEX_LEN   2048u
#define SCHEMA_MAX_FLATTEN_OPS 4096u
#define SCHEMA_MAX_VAL_CMPS    65536u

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

/* a rule of JSON's grammar, made once a builder (schema_prim.c, which names its own others) */
#define SCHEMA_PRIMS 26
typedef enum SchemaPrim
{
  PRIM_WS = 'W',
  PRIM_VALUE = 'V',
  PRIM_OBJECT = 'O',
  PRIM_ARRAY = 'A',
  PRIM_STRING = 'S',
  PRIM_CHARS = 'C', /* any characters of a string, no quotes around them */
  PRIM_NUMBER = 'N',
  PRIM_INTEGER = 'I',
  PRIM_BOOLEAN = 'T',
  PRIM_NULL = 'Z',
  PRIM_DIGITS = 'D',   /* [0-9]* */
  PRIM_FRACTION = 'F', /* (.[0-9]+)? */
  PRIM_ZEROS = 'L',    /* 0* */
  PRIM_NOT_ZERO = 'P', /* [0-9]*, not all zeros */
} SchemaPrim;
_Static_assert(SCHEMA_PRIMS <= GRAM_BUILD_SLOTS, "the rules fit the builder's slots");

typedef struct SchemaFlatMemo
{
  const Json *node;
  const Json *flat; /* kept in ctx->kept; immutable after creation */
} SchemaFlatMemo;

typedef struct SchemaCtx
{
  GrammarBuilder *b;
  const Json *root;
  uint32_t depth;
  uint32_t flatten_ops;

  SchemaMemo memo[SCHEMA_MAX_MEMO];
  uint32_t n_memo;

  SchemaFlatMemo flat_memo[SCHEMA_MAX_MEMO];
  uint32_t n_flat_memo;

  /* schemas merged on the way: memo holds their nodes' addresses, so they live as long as it */
  Json **kept;
  size_t n_kept, cap_kept;

  /* optional JSON-string restrictions when embedding JSON inside XML/CDATA tool parameters */
  const char *str_forbid;
  size_t str_forbid_len;
  bool str_no_amp;
  int32_t local_slots[SCHEMA_PRIMS];
} SchemaCtx;

/* b fails with why; as every failure, the first stands */
#define schema_fail(ctx, ...) gram_build_fail((ctx)->b, __VA_ARGS__)

/* schema's rule (schema_grammar.c) */
int32_t schema_compile_node(SchemaCtx *ctx, const Json *schema);
void schema_ctx_init(SchemaCtx *ctx, GrammarBuilder *b, const Json *root);
/* an entry point's end: ctx freed; rule, or -1 with why the builder failed */
int32_t schema_ctx_end(SchemaCtx *ctx, int32_t rule, char err[OSMOS_ERR]);
/* j, freed with ctx (NULL: out of memory, or the failure that made it NULL) */
Json *schema_keep(SchemaCtx *ctx, Json *j);
/* a copy of obj without kw, $defs and what only describes */
Json *schema_without(SchemaCtx *ctx, const Json *obj, const char *kw);
/* the types schema's own keywords allow */
bool schema_type_mask(SchemaCtx *ctx, const Json *schema, uint32_t *mask);

int32_t schema_prim(SchemaCtx *ctx, SchemaPrim prim);
GramByteClass schema_jstr_class(void); /* a JSON string's characters, escapes among them */
GramByteClass schema_jstr_class_for(const SchemaCtx *ctx);
bool schema_has_str_restrict(const SchemaCtx *ctx);
/* v's JSON, added to rule's last alternative */
void schema_put_const(SchemaCtx *ctx, int32_t rule, const Json *v);
bool schema_text_has_sub(const char *s, size_t n, const char *sub, size_t sub_n);
bool schema_json_dump_restricted(const SchemaCtx *ctx, JsonBuf *out, const char *s, size_t len);

/* Keyword validation, $ref resolution, type masks, and allOf merger (schema_merge.c) */
bool schema_is_meta_keyword(const char *k);
bool schema_validate_keywords(SchemaCtx *ctx, const Json *schema);
const Json *schema_resolve_ref(SchemaCtx *ctx, const char *ref);
bool schema_parse_type_mask(SchemaCtx *ctx, const Json *j_type, uint32_t *out);
bool schema_json_matches_type_mask(const Json *v, uint32_t mask);
bool schema_json_equal(const Json *a, const Json *b);
bool schema_parse_nonneg_int(SchemaCtx *ctx, const Json *j, const char *kw, uint32_t max_val, uint32_t *out);
Json *schema_json_clone(const Json *j);
Json *schema_json_type_of_mask(uint32_t mask); /* a "type" array */
bool schema_json_obj_set(Json *obj, const char *key, Json *val);
bool schema_json_obj_set_len(Json *obj, const char *key, size_t klen, Json *val);
Json *schema_resolve_and_flatten(SchemaCtx *ctx, const Json *s, uint32_t depth);
Json *schema_merge_two(SchemaCtx *ctx, const Json *a_raw, const Json *b_raw, uint32_t depth);
bool schema_check_oneof_disjoint(SchemaCtx *ctx, const Json *const *branches, size_t n);
bool schema_val_matches_siblings(SchemaCtx *ctx, const Json *schema, const Json *v);
bool schema_num_ranges_disjoint(SchemaCtx *ctx, const Json *a, const Json *b);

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

int32_t schema_compile_number(SchemaCtx *ctx, const Json *schema, bool integer); /* schema_num.c */
bool schema_cmp_num(SchemaCtx *ctx, const char *kw, const Json *a, const Json *b, int *out);
bool schema_num_equal(const Json *a, const Json *b);

/* schema_regex.c. raw_mode == false: matches JSON-escaped string content (WITHOUT surrounding quotes)
 * raw_mode == true:  matches raw unescaped UTF-8 string content */
int32_t schema_compile_pattern(SchemaCtx *ctx, const char *pat, size_t len, bool raw_mode);
/* lim's pattern or format, the one it has */
int32_t schema_compile_limited(SchemaCtx *ctx, const SchemaStringLimits *lim, bool raw_mode);
