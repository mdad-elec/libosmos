/* Internal shared types & helpers for tools/api/dialect_grammar*.c */
#pragma once

#include "dialect_grammar.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef enum FamilyKind
{
  FAM_HY4 = 0,
  FAM_QWEN, /* qwen4exp (Qwen3.8 & Qwen4) and lfm3 */
  FAM_DS4,
  FAM_MC5,
  FAM_M5,
  FAM_INK2,
  FAM_MUSE,
} FamilyKind;

typedef struct ToolSpec
{
  const char *name; /* qualified name (e.g. "get_weather", "ns::fn", or "ns.fn") */
  char *owned_name;
  const Json *params; /* parameters schema object, or NULL */
  bool strict;
} ToolSpec;

typedef struct ToolList
{
  ToolSpec *items;
  size_t n;
} ToolList;

typedef struct BuildCtx
{
  const Dialect *d;
  const Tokenizer *tok;
  GrammarBuilder *b;
  FamilyKind fam;
  char *err;
  int32_t r_ws;
  int32_t c_utf8_all;
  int32_t r_param_name; /* non-empty safe XML/tag parameter name */
} BuildCtx;

bool dg_tag_is_special_tok(const Tokenizer *tok, const char *s, int32_t *out_id);
GramElem dg_emit_tag(BuildCtx *bc, const char *s);
int32_t dg_ws(BuildCtx *bc);
int32_t dg_c_utf8_all(BuildCtx *bc);
int32_t dg_param_name(BuildCtx *bc);
int32_t dg_free_until_tag(BuildCtx *bc, const char *close_tag);
bool dg_emit_dsml_tag(BuildCtx *bc, GramElem *out, uint32_t *n, const char *prefix, const char *suffix);

/* Per-family tool call block compiler (dialect_grammar_calls.c) */
int32_t dg_compile_calls_block(BuildCtx *bc, const ToolList *tl, const int32_t *sel, size_t n_sel, bool parallel);
