#ifndef OSMOS_TEXT_SCHEMA_GRAMMAR_H
#define OSMOS_TEXT_SCHEMA_GRAMMAR_H
/*
 * Pure-C fail-closed JSON Schema -> CFG compiler producing GrammarIr via GrammarBuilder.
 *
 * Supported validation keywords:
 *   $defs, definitions, $ref (local JSON Pointer, including recursive schemas),
 *   type (string or array), enum, const, anyOf, oneOf, allOf,
 *   properties (canonical declared order), required, additionalProperties (bool or schema),
 *   items (schema or bool or tuple), prefixItems, minItems, maxItems,
 *   minLength, maxLength, pattern (regular language), format (date, time, date-time, uuid, email, ipv4, uri, hostname),
 *   minimum, maximum, exclusiveMinimum, exclusiveMaximum (exact integer & decimal number ranges).
 *
 * Ignored purely descriptive metadata:
 *   title, description, default, examples, $schema, $id, $comment, deprecated, readOnly, writeOnly.
 *
 * Any unsupported validation keyword fails closed with an error message naming the keyword.
 */
#include "osmos/err.h"
#include "osmos/text/grammar.h"
#include "osmos/text/json.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Compile a JSON Schema into an existing GrammarBuilder; returns root rule_id (>= 0) or -1 on error. */
int32_t schema_compile_into(GrammarBuilder *b, const Json *schema, char err[OSMOS_ERR]);
/* Same as schema_compile_into, resolving local $ref pointers against `root` (for sub-property schemas). */
int32_t schema_compile_sub_into(GrammarBuilder *b, const Json *root, const Json *schema, char err[OSMOS_ERR]);

/* Compile an unconstrained RFC 8259 JSON object (for response_format: { "type": "json_object" }). */
int32_t schema_compile_json_object_into(GrammarBuilder *b, char err[OSMOS_ERR]);

/* how a dialect writes a string parameter as bare text */
typedef struct SchemaTextFmt
{
  const char *forbid; /* text a value cannot hold: its close (NULL: a special token closes it) */
  size_t forbid_len;
  bool cdata; /* MiniCPM5's: a value may stand in <![CDATA[ ]]>, and outside one entities are read */
  bool json_apart; /* DeepSeek's: JSON is written apart from text, so a value of any type is both */
} SchemaTextFmt;

/* a parameter's rules: the strings its schema takes, as text, and its other values, as JSON (-1: it takes none) */
typedef struct SchemaParamRules
{
  int32_t text, json;
} SchemaParamRules;

/* schema NULL: any value. $ref read against root */
bool schema_compile_param_into(GrammarBuilder *b, const Json *root, const Json *schema, const SchemaTextFmt *fmt,
                               SchemaParamRules *out, char err[OSMOS_ERR]);

/* schema with its $ref and allOf merged in, the caller's to free (NULL with err, and b failed) */
Json *schema_flatten(GrammarBuilder *b, const Json *root, const Json *schema, char err[OSMOS_ERR]);

typedef struct SchemaKey
{
  const char *s;
  size_t len;
} SchemaKey;
/* a name of cls's characters, none of keys[0..n) (sorted here) */
int32_t schema_compile_key_except_into(GrammarBuilder *b, SchemaKey *keys, size_t n, const GramByteClass *cls,
                                       char err[OSMOS_ERR]);

/* Standalone convenience wrapper: build a complete GrammarIr for schema (or json_object if json_object_only)
 * with optional surrounding JSON whitespace and stop_tokens. */
GrammarIr *schema_compile_ir(const Json *schema, bool json_object_only, const int32_t *stops, uint32_t n_stops,
                             char err[OSMOS_ERR]);

#endif
