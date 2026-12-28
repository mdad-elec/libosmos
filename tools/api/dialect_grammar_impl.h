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
  int32_t r_any_params; /* the parameters of a tool that is not strict, one rule for all of them */
} BuildCtx;

/* a sequence of elements as it is written down; a tag is the model's own tokens: a special token inside it is that
   token, never its spelling */
#define DG_SEQ_MAX 40
typedef struct DgSeq
{
  GramElem e[DG_SEQ_MAX];
  uint32_t n;
  bool bad; /* a rule that failed, or no room */
} DgSeq;

void dg_elem(DgSeq *s, GramElem e);
void dg_rule(DgSeq *s, int32_t rule);
void dg_text(BuildCtx *bc, DgSeq *s, const char *text);
void dg_tag(BuildCtx *bc, DgSeq *s, const char *tag);
bool dg_add(BuildCtx *bc, int32_t rule, const DgSeq *s);
/* a rule of s alone, or -1 */
int32_t dg_rule_of(BuildCtx *bc, const DgSeq *s);

/* tag holds a special token: text cannot spell it */
bool dg_tag_has_special(const BuildCtx *bc, const char *tag);
int32_t dg_ws(BuildCtx *bc);
/* text up to where close_tag would begin */
int32_t dg_free_until_tag(BuildCtx *bc, const char *close_tag);

/* how a dialect writes a parameter (dialect_grammar_params.c) */
typedef struct DgParamFmt
{
  const char *open, *named, *close; /* around the name, and after the value */
  const char *no_name;              /* the characters its reader ends or rewrites a name at (NULL: none) */
  bool typed;                       /* DeepSeek's: string="true" text, or string="false" JSON */
  bool ws_between;                  /* white space may stand between parameters */
  bool cdata;                       /* SchemaTextFmt's */
} DgParamFmt;
/* a call's parameters, to where its closing tag begins */
int32_t dg_params(BuildCtx *bc, const DgParamFmt *fmt, const ToolSpec *tool);

/* Per-family tool call block compiler (dialect_grammar_calls.c) */
int32_t dg_compile_calls_block(BuildCtx *bc, const ToolList *tl, const int32_t *sel, size_t n_sel, bool parallel);
