/* a tool call's arguments read back from a template's text (chat_qwen_parse.c's, chat_hy4_parse.c's): a parameter's
   schema in the tools given, and its value - JSON where that is no string and of a type the schema allows, else the
   text itself (as a template writes a string raw) */
#pragma once

#include <stddef.h>

#include "osmos/text/json.h"

/* a function's parameter's schema in tools (OpenAI's, or bare {name, parameters}), or NULL: no such tool or parameter.
   when params_out is non-NULL, sets *params_out to the function's root parameters object (for $ref resolution) */
const Json *chat_arg_schema_in(const Json *tools, const char *fn, size_t fn_n, const char *param, size_t param_n,
                               const Json **params_out);
const Json *chat_arg_schema(const Json *tools, const char *fn, size_t fn_n, const char *param, size_t param_n);
/* the value's JSON into args where it parses to no string and the schema allows its type (its "type", anyOf/oneOf/allOf,
   local $ref against root, enum/const, or properties/items; integer where number is; Python True/False/None where only
   boolean/null is allowed), else the text as a JSON string. a schema naming no type: a string's */
void chat_arg_value_in(JsonBuf *args, const char *raw, size_t n, const Json *schema, const Json *root);
void chat_arg_value(JsonBuf *args, const char *raw, size_t n, const Json *schema);
