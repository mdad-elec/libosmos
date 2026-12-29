/* Per-dialect constrained decoding grammar compiler across all 9 supported model families.
 * Compiles tool_choice (none/auto/required/named), strict: true tool parameter schemas,
 * parallel_tool_calls: false, response_format (json_object/json_schema), and thinking-phase
 * triggers into a dialect-agnostic GrammarIr for osmos-serve. */
#pragma once

#include "dialect.h"
#include "osmos/err.h"
#include "osmos/text/grammar.h"
#include "osmos/text/json.h"
#include "osmos/text/tokenizer.h"

#include <stdbool.h>

typedef struct DialectConstraint
{
  ToolChoiceKind tool_choice;
  const char *tool_name;       /* non-NULL iff tool_choice == TC_NAMED */
  bool disable_parallel_tools; /* OpenAI parallel_tool_calls: false / Anthropic disable_parallel_tool_use: true */
  const Json *tools;           /* OpenAI tools array (optional) */
  RespFormatKind rf_kind;
  const Json *rf_schema;    /* JSON Schema when rf_kind == RF_JSON_SCHEMA */
  bool prompt_opened_think; /* true iff rendered prompt ended inside unclosed think_start */
  bool forbid_thinking;     /* true when CHAT_PLAIN (reasoning disabled): omit inline [THINK] / thinking blocks */
} DialectConstraint;

/* True iff c requires constrained decoding (false => 0-overhead unconstrained native generation). */
bool dialect_constraint_active(const DialectConstraint *c);

/* True iff tools declares a tool matching name[0..nlen) under dialect d's naming rules
 * (plain function name, Muse "ns.fn" namespace blocks, DeepSeek "ns::fn" namespaces). */
bool dialect_tools_have_name(const Dialect *d, const Json *tools, const char *name, size_t nlen);

/* Validate and compile c for dialect d and tokenizer tok (tok may be NULL in byte-level unit tests).
 * Returns NULL with err empty when !dialect_constraint_active(c); returns NULL with err set on invalid
 * schema/tool_choice/unsupported keyword (HTTP 400). */
GrammarIr *dialect_grammar_build(const Dialect *d, const Tokenizer *tok, const DialectConstraint *c,
                                 char err[OSMOS_ERR]);
