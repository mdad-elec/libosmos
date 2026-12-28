/* Per-dialect constrained decoding grammar driver & tool extraction (dialect_grammar.h) */
#include "dialect_grammar_impl.h"

#include "chat_common.h"
#include "chat_impl.h"
#include "osmos/text/chat_hy4.h"
#include "osmos/text/chat_ink2.h"
#include "osmos/text/chat_lfm3.h"
#include "osmos/text/chat_m5.h"
#include "osmos/text/chat_mc5.h"
#include "osmos/text/chat_muse.h"
#include "osmos/text/chat_qwen.h"
#include "osmos/text/schema_grammar.h"

#include <stdlib.h>
#include <string.h>

#define DG_TAG_MAX 32 /* tokens in a tag */

static bool family_of(const Dialect *d, FamilyKind *out)
{
  if (!d || !d->arch)
    return false;
  if (!strcmp(d->arch, "hy_v4_flash"))
    return *out = FAM_HY4, true;
  if (!strcmp(d->arch, "qwen4exp") || !strcmp(d->arch, "lfm3"))
    return *out = FAM_QWEN, true;
  if (!strcmp(d->arch, "deepseek41"))
    return *out = FAM_DS4, true;
  if (!strcmp(d->arch, "minicpm5_moe"))
    return *out = FAM_MC5, true;
  if (!strcmp(d->arch, "mistral5"))
    return *out = FAM_M5, true;
  if (!strcmp(d->arch, "inkling2") || !strcmp(d->arch, "inkling2_loop"))
    return *out = FAM_INK2, true;
  if (!strcmp(d->arch, "muse-glimmer"))
    return *out = FAM_MUSE, true;
  return false;
}

/* ---- Normalized Tool Extraction ---- */

static void tool_list_free(ToolList *tl)
{
  if (!tl)
    return;
  for (size_t i = 0; i < tl->n; i++)
    free(tl->items[i].owned_name);
  free(tl->items);
  tl->items = NULL;
  tl->n = 0;
}

static bool tool_list_push(ToolList *tl, const char *name, char *owned_name, const Json *params, bool strict)
{
  ToolSpec *ni = realloc(tl->items, (tl->n + 1u) * sizeof *ni);
  if (!ni)
    return free(owned_name), false;
  tl->items = ni;
  tl->items[tl->n++] = (ToolSpec){name, owned_name, params, strict};
  return true;
}

static bool extract_tools(const Json *tools, FamilyKind fam, ToolList *out, char err[OSMOS_ERR])
{
  memset(out, 0, sizeof *out);
  if (!tools || tools->type != JSON_ARRAY)
    return true;
  for (size_t i = 0; i < tools->n; i++)
  {
    const Json *t = tools->item[i];
    if (!t || t->type != JSON_OBJECT)
      continue;
    /* Muse namespace wrapper: { "type": "namespace", "name": "ns", "tools": [ ... ] } */
    if (fam == FAM_MUSE && is_jstr(json_get(t, "type"), "namespace"))
    {
      const Json *ns = json_get(t, "name");
      const Json *sub = json_get(t, "tools");
      if (!ns || ns->type != JSON_STRING || !sub || sub->type != JSON_ARRAY)
        continue;
      for (size_t k = 0; k < sub->n; k++)
      {
        const Json *fn = chat_fn_obj(sub->item[k]);
        const Json *nm = json_get(fn, "name");
        if (!nm || nm->type != JSON_STRING || !nm->len)
          continue;
        const size_t ql = ns->len + 1u + nm->len;
        char *q = malloc(ql + 1u);
        if (!q)
          return tool_list_free(out), osmos_fail(err, "grammar: out of memory");
        memcpy(q, ns->s, ns->len);
        q[ns->len] = '.';
        memcpy(q + ns->len + 1u, nm->s, nm->len);
        q[ql] = '\0';
        const Json *strict_v = json_get(fn, "strict");
        const bool strict = strict_v && strict_v->type == JSON_TRUE;
        if (!tool_list_push(out, q, q, json_get(fn, "parameters"), strict))
          return tool_list_free(out), osmos_fail(err, "grammar: out of memory");
      }
      continue;
    }
    const Json *fn = chat_fn_obj(t);
    const Json *nm = json_get(fn, "name");
    if (!nm || nm->type != JSON_STRING || !nm->len)
      continue;
    const Json *ns_raw = NULL;
    if (fam == FAM_DS4)
    {
      ns_raw = json_get(t, "namespace");
      if (!ns_raw || ns_raw->type == JSON_NULL)
        ns_raw = json_get(fn, "namespace");
    }
    const Json *ns = !ns_raw                       ? NULL
                     : ns_raw->type == JSON_STRING ? ns_raw
                     : ns_raw->type == JSON_OBJECT ? json_get(ns_raw, "name")
                                                   : NULL;
    const char *name = nm->s;
    char *owned = NULL;
    if (ns && ns->type == JSON_STRING && ns->len && !strstr(nm->s, "::"))
    {
      const size_t ql = ns->len + 2u + nm->len;
      owned = malloc(ql + 1u);
      if (!owned)
        return tool_list_free(out), osmos_fail(err, "grammar: out of memory");
      memcpy(owned, ns->s, ns->len);
      owned[ns->len] = ':', owned[ns->len + 1u] = ':';
      memcpy(owned + ns->len + 2u, nm->s, nm->len);
      owned[ql] = '\0';
      name = owned;
    }
    const Json *strict_v = json_get(fn, "strict");
    if (!strict_v)
      strict_v = json_get(t, "strict");
    const bool strict = strict_v && strict_v->type == JSON_TRUE;
    if (!tool_list_push(out, name, owned, json_get(fn, "parameters"), strict))
      return tool_list_free(out), osmos_fail(err, "grammar: out of memory");
  }
  return true;
}

bool dialect_tools_have_name(const Dialect *d, const Json *tools, const char *name, size_t nlen)
{
  if (!tools || tools->type != JSON_ARRAY || !name || !nlen)
    return false;
  FamilyKind fam = FAM_HY4;
  (void)family_of(d, &fam);
  ToolList tl = {0};
  char err[OSMOS_ERR] = "";
  if (!extract_tools(tools, fam, &tl, err))
    return false;
  bool found = false;
  for (size_t i = 0; i < tl.n; i++)
    if (strlen(tl.items[i].name) == nlen && !memcmp(tl.items[i].name, name, nlen))
    {
      found = true;
      break;
    }
  tool_list_free(&tl);
  return found;
}

static bool any_strict_tool(const Json *tools)
{
  if (!tools || tools->type != JSON_ARRAY)
    return false;
  for (size_t i = 0; i < tools->n; i++)
  {
    const Json *t = tools->item[i];
    if (!t || t->type != JSON_OBJECT)
      continue;
    if (is_jstr(json_get(t, "type"), "namespace"))
    {
      if (any_strict_tool(json_get(t, "tools")))
        return true;
      continue;
    }
    const Json *fn = chat_fn_obj(t);
    const Json *sv = json_get(fn, "strict");
    if (!sv)
      sv = json_get(t, "strict");
    if (sv && sv->type == JSON_TRUE)
      return true;
  }
  return false;
}

bool dialect_constraint_active(const DialectConstraint *c)
{
  if (!c)
    return false;
  if (c->rf_kind != RF_NONE)
    return true;
  if (c->tool_choice == TC_REQUIRED || c->tool_choice == TC_NAMED)
    return true;
  const bool has_tools = c->tools && c->tools->type == JSON_ARRAY && c->tools->n > 0;
  if (has_tools && (c->tool_choice == TC_NONE || c->disable_parallel_tools || any_strict_tool(c->tools)))
    return true;
  return false;
}

/* ---- Shared Grammar Builder Helpers ---- */

static bool dg_tag_is_special_tok(const Tokenizer *tok, const char *s, int32_t *out_id)
{
  if (!tok || !s || !*s)
    return false;
  const int32_t id = tokenizer_find(tok, s);
  if (id >= 0 && tokenizer_special(tok, id))
  {
    if (out_id)
      *out_id = id;
    return true;
  }
  return false;
}

void dg_elem(DgSeq *s, GramElem e)
{
  if (s->n == DG_SEQ_MAX)
    s->bad = true;
  else
    s->e[s->n++] = e;
}

void dg_rule(DgSeq *s, int32_t rule)
{
  s->bad |= rule < 0;
  dg_elem(s, gram_elem_rule(rule));
}

void dg_text(BuildCtx *bc, DgSeq *s, const char *text)
{
  if (*text)
    dg_elem(s, gram_build_lit(bc->b, text, strlen(text)));
}

/* tag's tokens: 0 where no special token is in it, -1 past DG_TAG_MAX */
static int64_t tag_ids(const BuildCtx *bc, const char *tag, int32_t ids[DG_TAG_MAX])
{
  if (!dg_tag_has_special(bc, tag))
    return 0;
  const int64_t n = tokenizer_encode(bc->tok, tag, strlen(tag), true, ids, DG_TAG_MAX);
  return n > DG_TAG_MAX ? -1 : n;
}

void dg_tag(BuildCtx *bc, DgSeq *s, const char *tag)
{
  int32_t ids[DG_TAG_MAX];
  const int64_t n = tag_ids(bc, tag, ids);
  if (n <= 0)
  {
    s->bad |= n < 0;
    dg_text(bc, s, tag);
    return;
  }
  const char *run = tag, *at = tag; /* [run, at): text since the last special token */
  for (int64_t i = 0; i < n; i++)
  {
    char piece[TOKENIZER_PIECE_MAX];
    const int len = tokenizer_piece(bc->tok, ids[i], true, piece);
    if (len > 0 && tokenizer_special(bc->tok, ids[i]))
    {
      if (at > run)
        dg_elem(s, gram_build_lit(bc->b, run, (size_t)(at - run)));
      dg_elem(s, gram_elem_tok(ids[i]));
      run = at + len;
    }
    at += len > 0 ? len : 0;
  }
  s->bad |= at != tag + strlen(tag);
  dg_text(bc, s, run);
}

bool dg_add(BuildCtx *bc, int32_t rule, const DgSeq *s)
{
  return !s->bad && rule >= 0 && gram_build_add_alt(bc->b, rule, s->e, s->n);
}

int32_t dg_rule_of(BuildCtx *bc, const DgSeq *s)
{
  const int32_t r = gram_build_rule(bc->b);
  return dg_add(bc, r, s) ? r : -1;
}

bool dg_tag_has_special(const BuildCtx *bc, const char *tag)
{
  return bc->tok && tokenizer_has_special(bc->tok, tag, strlen(tag));
}

/* tag cannot be written: its special token banned, else its text forbidden */
static bool ban_tag(BuildCtx *bc, const char *tag)
{
  int32_t ids[DG_TAG_MAX];
  const int64_t n = tag_ids(bc, tag, ids);
  for (int64_t i = 0; i < n; i++)
    if (tokenizer_special(bc->tok, ids[i]))
      return gram_build_add_ban(bc->b, ids[i]);
  return n == 0 && gram_build_add_forbid(bc->b, tag, strlen(tag)) >= 0;
}

static GramElem dg_emit_tag(BuildCtx *bc, const char *s)
{
  int32_t id = -1;
  if (dg_tag_is_special_tok(bc->tok, s, &id))
    return gram_elem_tok(id);
  return gram_build_lit(bc->b, s, strlen(s));
}

int32_t dg_ws(BuildCtx *bc) { return bc->r_ws >= 0 ? bc->r_ws : (bc->r_ws = gram_build_ws(bc->b)); }

static int32_t dg_c_utf8_all(BuildCtx *bc)
{
  if (bc->c_utf8_all >= 0)
    return bc->c_utf8_all;
  GramByteClass c;
  c.bits[0] = ~UINT64_C(0);
  c.bits[1] = ~UINT64_C(0);
  c.bits[2] = UINT64_C(1);
  c.bits[3] = 0;
  return bc->c_utf8_all = gram_build_add_class(bc->b, &c);
}

int32_t dg_free_until_tag(BuildCtx *bc, const char *close_tag)
{
  const int32_t r = gram_build_rule(bc->b);
  if (r < 0)
    return -1;
  if (dg_tag_has_special(bc, close_tag))
  {
    const int32_t ca = dg_c_utf8_all(bc);
    if (ca < 0)
      return -1;
    const GramElem e = gram_elem_utf8_star(ca);
    return gram_build_add_alt(bc->b, r, &e, 1) ? r : -1;
  }
  const int32_t fb = gram_build_add_forbid(bc->b, close_tag, strlen(close_tag));
  if (fb < 0)
    return -1;
  const GramElem e = gram_elem_forbid_star(fb);
  return gram_build_add_alt(bc->b, r, &e, 1) ? r : -1;
}

/* Match thinking body + closing token (GRAM_UNTIL_TOK when special tok, else FORBID_STAR + LIT for byte tests) */
static int32_t bc_think_until_close(BuildCtx *bc, const char *close_tag)
{
  const int32_t r = gram_build_rule(bc->b);
  if (r < 0)
    return -1;
  int32_t cid = -1;
  if (dg_tag_is_special_tok(bc->tok, close_tag, &cid))
  {
    const GramElem e = gram_elem_until_tok(cid);
    return gram_build_add_alt(bc->b, r, &e, 1) ? r : -1;
  }
  const int32_t fb = gram_build_add_forbid(bc->b, close_tag, strlen(close_tag));
  if (fb < 0)
    return -1;
  const GramElem e[2] = {gram_elem_forbid_star(fb), gram_build_lit(bc->b, close_tag, strlen(close_tag))};
  return gram_build_add_alt(bc->b, r, e, 2) ? r : -1;
}

/* ---- Stop Tokens & Prompt-Opened Thinking Trigger ---- */

static bool add_dialect_stops(BuildCtx *bc)
{
  if (!bc->tok)
    return true;
  if (bc->d->eos)
  {
    const int32_t id = tokenizer_find(bc->tok, bc->d->eos);
    if (id >= 0 && !gram_build_add_stop(bc->b, id))
      return false;
  }
  if (bc->d->eos2)
  {
    const int32_t id = tokenizer_find(bc->tok, bc->d->eos2);
    if (id >= 0 && !gram_build_add_stop(bc->b, id))
      return false;
  }
  return true;
}

static bool configure_prompt_trigger(BuildCtx *bc, const DialectConstraint *c, bool ban_stops)
{
  if (!bc->d->think_start || !c->prompt_opened_think || !bc->d->think_end)
    return true;
  if (!bc->tok)
    return true; /* byte-level test mode wraps thinking directly in CFG root */
  const int32_t tid = tokenizer_find(bc->tok, bc->d->think_end);
  if (tid < 0)
    return osmos_fail(bc->err, "grammar: dialect think_end token '%s' not in vocabulary", bc->d->think_end), false;
  return gram_build_set_trigger(bc->b, GRAM_TRIG_AFTER_SEQ, &tid, 1, ban_stops);
}

/* ---- Build tool_choice: "none" (no response_format) ---- */

/* a model kept from a call may write another token its parse refuses (a second end of thinking): those too. a
   block-shaped dialect's are its own blocks' headers */
static bool ban_refused(BuildCtx *bc)
{
  const Dialect *d = bc->d;
  for (size_t i = 0; bc->tok && !d->header && d->refused && d->refused[i]; i++)
  {
    const char *t = d->refused[i];
    const int32_t id = tokenizer_find(bc->tok, t);
    if (id >= 0 && tokenizer_special(bc->tok, id) && strcmp(t, d->eos) && (!d->eos2 || strcmp(t, d->eos2)) &&
        !gram_build_add_ban(bc->b, id))
      return false;
  }
  return true;
}

static GrammarIr *build_tool_none_only(BuildCtx *bc, const DialectConstraint *c)
{
  if (!add_dialect_stops(bc))
    return osmos_fail(bc->err, "grammar: failed to register stop tokens"), NULL;

  /* Muse uses a tiny CFG allowing (to=self ... <|eom|>)* to=user<|message|> FREE so to=<tool> is impossible */
  if (bc->fam == FAM_MUSE)
  {
    const int32_t r_first = gram_build_rule(bc->b);
    const int32_t r_next = gram_build_rule(bc->b);
    const int32_t r_disp = gram_build_rule(bc->b);
    const int32_t r_think = bc_think_until_close(bc, MUSECHAT_EOM);
    const int32_t ca = dg_c_utf8_all(bc);
    if (r_first < 0 || r_next < 0 || r_disp < 0 || r_think < 0 || ca < 0)
      return osmos_fail(bc->err, "grammar: build failed"), NULL;
    const GramElem f_e[2] = {gram_build_lit(bc->b, " to=", 4), gram_elem_rule(r_disp)};
    const GramElem n_e[3] = {dg_emit_tag(bc, MUSECHAT_START), gram_build_lit(bc->b, "assistant to=", 13),
                             gram_elem_rule(r_disp)};
    const GramElem d_self[4] = {gram_build_lit(bc->b, "self", 4), dg_emit_tag(bc, MUSECHAT_MSG),
                                gram_elem_rule(r_think), gram_elem_rule(r_next)};
    const GramElem d_user[3] = {gram_build_lit(bc->b, "user", 4), dg_emit_tag(bc, MUSECHAT_MSG),
                                gram_elem_utf8_star(ca)};
    if (!gram_build_add_alt(bc->b, r_first, f_e, 2) || !gram_build_add_alt(bc->b, r_next, n_e, 3) ||
        !gram_build_add_alt(bc->b, r_disp, d_self, 4) || !gram_build_add_alt(bc->b, r_disp, d_user, 3) ||
        !gram_build_set_mode(bc->b, GRAM_MODE_CFG, r_first))
      return osmos_fail(bc->err, "grammar: build failed"), NULL;
    return gram_build_finish(bc->b, bc->err);
  }

  /* the others write freely, but for what the dialect says opens a call or its parse refuses */
  if (!gram_build_set_mode(bc->b, GRAM_MODE_BAN, 0) || !configure_prompt_trigger(bc, c, false))
    return NULL;

  if (!ban_tag(bc, bc->d->calls_open) || !ban_refused(bc))
    return osmos_fail(bc->err, "grammar: build failed"), NULL;
  return gram_build_finish(bc->b, bc->err);
}

/* ---- Main Builder Entry Point ---- */

GrammarIr *dialect_grammar_build(const Dialect *d, const Tokenizer *tok, const DialectConstraint *c,
                                 char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!d || !c)
    return osmos_fail(err, "grammar: null dialect or constraint"), NULL;
  if (!dialect_constraint_active(c))
    return NULL;

  FamilyKind fam;
  if (!family_of(d, &fam))
    return osmos_fail(err, "grammar: unsupported dialect '%s'", d->arch ? d->arch : ""), NULL;

  /* Validate tool_choice against tools before building */
  ToolList tl = {0};
  if (!extract_tools(c->tools, fam, &tl, err))
    return NULL;

  int32_t *sel = NULL;
  size_t n_sel = 0;
  const bool need_tools =
      (c->tool_choice == TC_REQUIRED || c->tool_choice == TC_NAMED || (c->tool_choice == TC_AUTO && tl.n > 0));
  if (c->tool_choice == TC_REQUIRED && tl.n == 0)
  {
    tool_list_free(&tl);
    return osmos_fail(err, "tool_choice 'required' requires at least one tool in 'tools'"), NULL;
  }
  if (c->tool_choice == TC_NAMED)
  {
    if (!c->tool_name || !c->tool_name[0])
    {
      tool_list_free(&tl);
      return osmos_fail(err, "tool_choice function name is empty"), NULL;
    }
    sel = calloc(1, sizeof *sel);
    if (!sel)
      return tool_list_free(&tl), osmos_fail(err, "grammar: out of memory"), NULL;
    bool found = false;
    for (size_t i = 0; i < tl.n; i++)
      if (!strcmp(tl.items[i].name, c->tool_name))
      {
        sel[0] = (int32_t)i, n_sel = 1, found = true;
        break;
      }
    if (!found)
    {
      free(sel), tool_list_free(&tl);
      return osmos_fail(err, "tool_choice names unknown tool '%s'", c->tool_name), NULL;
    }
  }
  else if (need_tools)
  {
    sel = calloc(tl.n, sizeof *sel);
    if (!sel)
      return tool_list_free(&tl), osmos_fail(err, "grammar: out of memory"), NULL;
    for (size_t i = 0; i < tl.n; i++)
      sel[n_sel++] = (int32_t)i;
  }

  GrammarBuilder *b = gram_build_create();
  if (!b)
    return free(sel), tool_list_free(&tl), osmos_fail(err, "grammar: out of memory"), NULL;

  BuildCtx bc = {
      .d = d, .tok = tok, .b = b, .fam = fam, .err = err, .r_ws = -1, .c_utf8_all = -1, .r_any_params = -1};

  /* Fast path: tool_choice == "none" with no response_format */
  if (c->tool_choice == TC_NONE && c->rf_kind == RF_NONE)
  {
    GrammarIr *ir = build_tool_none_only(&bc, c);
    gram_build_destroy(b);
    free(sel), tool_list_free(&tl);
    return ir;
  }

  /* CFG mode */
  if (!add_dialect_stops(&bc) || !configure_prompt_trigger(&bc, c, true))
    goto fail;

  const int32_t ws = dg_ws(&bc);
  if (ws < 0)
    goto fail;

  /* Compile JSON response_format body if needed (skipped when tool_choice is REQUIRED or NAMED) */
  const bool allow_answer = (c->tool_choice == TC_AUTO || c->tool_choice == TC_NONE);
  const bool allow_calls =
      (c->tool_choice == TC_REQUIRED || c->tool_choice == TC_NAMED || (c->tool_choice == TC_AUTO && n_sel > 0));
  const bool parallel = !c->disable_parallel_tools;

  int32_t r_json = -1;
  if (allow_answer && c->rf_kind != RF_NONE)
  {
    const int32_t r_raw = (c->rf_kind == RF_JSON_OBJECT) ? schema_compile_json_object_into(b, err)
                                                         : schema_compile_into(b, c->rf_schema, err);
    if (r_raw < 0)
      goto fail;
    r_json = gram_build_rule(b);
    if (r_json < 0)
      goto fail;
    const GramElem je[3] = {gram_elem_rule(ws), gram_elem_rule(r_raw), gram_elem_rule(ws)};
    if (!gram_build_add_alt(b, r_json, je, 3))
      goto fail;
  }

  int32_t r_calls = -1;
  if (allow_calls)
  {
    r_calls = dg_compile_calls_block(&bc, &tl, sel, n_sel, parallel);
    if (r_calls < 0)
      goto fail;
  }

  /* Assemble dialect-level root rule */
  int32_t r_root = -1;

  if (d->think_start)
  {
    const int32_t r_body = gram_build_rule(b);
    if (r_body < 0)
      goto fail;

    if (allow_answer && c->rf_kind == RF_NONE)
    {
      /* TC_AUTO + RF_NONE (active due to strict tool or disable_parallel_tools):
       * free text avoiding call opener + optional calls */
      const char *opener = fam == FAM_HY4  ? d->hy4->calls
                         : fam == FAM_QWEN ? QCHAT_CALL_OPEN
                         : fam == FAM_DS4  ? CHAT_CALLS_OPEN
                                           : MCHAT_CALL_OPEN;
      const int32_t r_free = dg_free_until_tag(&bc, opener);
      if (r_free < 0)
        goto fail;
      const GramElem e_txt = gram_elem_rule(r_free);
      if (!gram_build_add_alt(b, r_body, &e_txt, 1))
        goto fail;
      if (allow_calls)
      {
        const GramElem e_call[2] = {gram_elem_rule(r_free), gram_elem_rule(r_calls)};
        if (!gram_build_add_alt(b, r_body, e_call, 2))
          goto fail;
      }
    }
    else
    {
      if (allow_answer && r_json >= 0)
      {
        const GramElem ej = gram_elem_rule(r_json);
        if (!gram_build_add_alt(b, r_body, &ej, 1))
          goto fail;
      }
      if (allow_calls)
      {
        if (fam == FAM_DS4)
        {
          /* DeepSeek requires "\n\n<｜DSML｜ calls>" directly (CHAT_CALLS_START) */
          const GramElem ec = gram_elem_rule(r_calls);
          if (!gram_build_add_alt(b, r_body, &ec, 1))
            goto fail;
        }
        else
        {
          const GramElem ec[2] = {gram_elem_rule(ws), gram_elem_rule(r_calls)};
          if (!gram_build_add_alt(b, r_body, ec, 2))
            goto fail;
        }
      }
    }

    /* Byte-level unit test mode (tok == NULL) with prompt_opened_think: prepend think_body + think_end */
    if (!tok && c->prompt_opened_think && d->think_end)
    {
      const int32_t r_th = bc_think_until_close(&bc, d->think_end);
      r_root = gram_build_rule(b);
      if (r_th < 0 || r_root < 0)
        goto fail;
      const GramElem e[2] = {gram_elem_rule(r_th), gram_elem_rule(r_body)};
      if (!gram_build_add_alt(b, r_root, e, 2))
        goto fail;
    }
    else
      r_root = r_body;
  }
  else if (fam == FAM_M5)
  {
    /* Mistral 5: (ws [THINK] UNTIL([/THINK]))? body */
    const int32_t r_body = gram_build_rule(b);
    const int32_t r_th = bc_think_until_close(&bc, M5CHAT_THINK_END);
    r_root = gram_build_rule(b);
    if (r_body < 0 || r_th < 0 || r_root < 0)
      goto fail;

    if (allow_answer && c->rf_kind == RF_NONE)
    {
      const int32_t r_free = dg_free_until_tag(&bc, M5CHAT_CALLS);
      if (r_free < 0)
        goto fail;
      const GramElem et = gram_elem_rule(r_free);
      if (!gram_build_add_alt(b, r_body, &et, 1))
        goto fail;
      if (allow_calls)
      {
        const GramElem ec[2] = {gram_elem_rule(r_free), gram_elem_rule(r_calls)};
        if (!gram_build_add_alt(b, r_body, ec, 2))
          goto fail;
      }
    }
    else
    {
      if (allow_answer && r_json >= 0)
      {
        const GramElem ej = gram_elem_rule(r_json);
        if (!gram_build_add_alt(b, r_body, &ej, 1))
          goto fail;
      }
      if (allow_calls)
      {
        const GramElem ec[2] = {gram_elem_rule(ws), gram_elem_rule(r_calls)};
        if (!gram_build_add_alt(b, r_body, ec, 2))
          goto fail;
      }
    }

    const GramElem no_th = gram_elem_rule(r_body);
    if (!gram_build_add_alt(b, r_root, &no_th, 1))
      goto fail;
    if (!c->forbid_thinking)
    {
      const GramElem with_th[4] = {gram_elem_rule(ws), dg_emit_tag(&bc, M5CHAT_THINK), gram_elem_rule(r_th),
                                   gram_elem_rule(r_body)};
      if (!gram_build_add_alt(b, r_root, with_th, 4))
        goto fail;
    }
  }
  else if (fam == FAM_INK2)
  {
    /* Inkling-2: (ws <|message_model|><|content_thinking|> UNTIL(<|end_message|>))* ws (text_blk | call_blks) ws */
    const int32_t r_th = bc_think_until_close(&bc, ICHAT_END);
    const int32_t r_th_star = gram_build_rule(b);
    const int32_t r_body = gram_build_rule(b);
    r_root = gram_build_rule(b);
    if (r_th < 0 || r_th_star < 0 || r_body < 0 || r_root < 0)
      goto fail;

    if (!gram_build_add_alt(b, r_th_star, NULL, 0))
      goto fail;
    if (!c->forbid_thinking)
    {
      const GramElem th_loop[5] = {gram_elem_rule(ws), dg_emit_tag(&bc, ICHAT_MODEL), dg_emit_tag(&bc, ICHAT_THINKING),
                                   gram_elem_rule(r_th), gram_elem_rule(r_th_star)};
      if (!gram_build_add_alt(b, r_th_star, th_loop, 5))
        goto fail;
    }

    if (allow_answer)
    {
      const int32_t r_content = (r_json >= 0) ? r_json : dg_free_until_tag(&bc, ICHAT_END);
      if (r_content < 0)
        goto fail;
      const GramElem txt_blk[6] = {dg_emit_tag(&bc, ICHAT_MODEL), dg_emit_tag(&bc, ICHAT_TEXT),
                                   gram_elem_rule(r_content), dg_emit_tag(&bc, ICHAT_END), gram_elem_rule(ws),
                                   gram_elem_rule(r_calls)};
      if (!gram_build_add_alt(b, r_body, txt_blk, 4))
        goto fail;
      /* text, then the calls it announces */
      if (allow_calls && r_json < 0 && !gram_build_add_alt(b, r_body, txt_blk, 6))
        goto fail;
    }
    if (allow_calls)
    {
      const GramElem ec = gram_elem_rule(r_calls);
      if (!gram_build_add_alt(b, r_body, &ec, 1))
        goto fail;
    }

    const GramElem root_e[4] = {gram_elem_rule(r_th_star), gram_elem_rule(ws), gram_elem_rule(r_body),
                                gram_elem_rule(ws)};
    if (!gram_build_add_alt(b, r_root, root_e, 4))
      goto fail;
  }
  else if (fam == FAM_MUSE)
  {
    /* Muse-Glimmer:
     *   first ::= " to=" dispatch
     *   next  ::= <|start|> "assistant to=" dispatch
     *   dispatch ::= "self" <|message|> UNTIL(<|eom|>) next
     *              | "user" <|message|> (r_json | free)       [if allow_answer]
     *              | "commentary" <|message|> UNTIL(<|eom|>) next   [if text may come before the calls]
     *              | r_calls                                   [if allow_calls]
     */
    const int32_t r_first = gram_build_rule(b);
    const int32_t r_next = gram_build_rule(b);
    const int32_t r_disp = gram_build_rule(b);
    const int32_t r_th = bc_think_until_close(&bc, MUSECHAT_EOM);
    if (r_first < 0 || r_next < 0 || r_disp < 0 || r_th < 0)
      goto fail;

    const GramElem f_e[2] = {gram_build_lit(b, " to=", 4), gram_elem_rule(r_disp)};
    const GramElem n_e[3] = {dg_emit_tag(&bc, MUSECHAT_START), gram_build_lit(b, "assistant to=", 13),
                             gram_elem_rule(r_disp)};
    const GramElem d_self[4] = {gram_build_lit(b, "self", 4), dg_emit_tag(&bc, MUSECHAT_MSG), gram_elem_rule(r_th),
                                gram_elem_rule(r_next)};
    if (!gram_build_add_alt(b, r_first, f_e, 2) || !gram_build_add_alt(b, r_next, n_e, 3) ||
        !gram_build_add_alt(b, r_disp, d_self, 4))
      goto fail;

    if (allow_answer)
    {
      const int32_t r_content = (r_json >= 0) ? r_json : dg_free_until_tag(&bc, MUSECHAT_EOT);
      if (r_content < 0)
        goto fail;
      const GramElem d_user[3] = {gram_build_lit(b, "user", 4), dg_emit_tag(&bc, MUSECHAT_MSG),
                                  gram_elem_rule(r_content)};
      if (!gram_build_add_alt(b, r_disp, d_user, 3))
        goto fail;
    }
    if (allow_calls)
    {
      const GramElem d_said[4] = {gram_build_lit(b, "commentary", 10), dg_emit_tag(&bc, MUSECHAT_MSG),
                                  gram_elem_rule(r_th), gram_elem_rule(r_next)};
      if (allow_answer && r_json < 0 && !gram_build_add_alt(b, r_disp, d_said, 4))
        goto fail;
      const GramElem d_call = gram_elem_rule(r_calls);
      if (!gram_build_add_alt(b, r_disp, &d_call, 1))
        goto fail;
    }
    r_root = r_first;
  }

  if (r_root < 0 || !gram_build_set_mode(b, GRAM_MODE_CFG, r_root))
    goto fail;

  GrammarIr *ir = gram_build_finish(b, err);
  gram_build_destroy(b);
  free(sel), tool_list_free(&tl);
  return ir;

fail:
  if (!gram_build_ok(b))
    osmos_fail(err, "the tools or schema are too large: %s", gram_build_why(b));
  else if (!err[0])
    osmos_fail(err, "grammar: failed to build dialect grammar");
  gram_build_destroy(b);
  free(sel), tool_list_free(&tl);
  return NULL;
}
