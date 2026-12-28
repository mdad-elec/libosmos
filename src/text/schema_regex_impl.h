/* Internal AST & parser interface shared by schema_regex_parse.c and schema_regex.c */
#pragma once

#include "schema_impl.h"

#define SCHEMA_RX_MAX_NODES 2048u
#define SCHEMA_RX_MAX_QUANT 128u

typedef enum RxKind
{
  RX_EMPTY = 0,
  RX_LIT_CP, /* single Unicode codepoint cp */
  RX_CLASS,  /* ASCII/UTF-8 class (bits 0..127 = ASCII, bit 128 = non-ASCII UTF-8) */
  RX_SEQ,
  RX_ALT,
  RX_REPEAT, /* child repeated [min_rep, max_rep] (max_rep == -1 means unbounded) */
} RxKind;

typedef struct RxNode
{
  RxKind kind;
  uint32_t cp;
  GramByteClass cls;
  struct RxNode **kids;
  uint32_t n_kids, cap_kids;
  int32_t min_rep, max_rep;
  bool nullable;
} RxNode;

void schema_rx_free(RxNode *n);
RxNode *schema_rx_parse(SchemaCtx *ctx, const char *s, size_t len);
