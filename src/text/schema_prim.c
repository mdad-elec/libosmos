/* Lazy RFC 8259 JSON primitive rules and exact const/enum literal compiler (schema_impl.h) */
#include "schema_impl.h"

#include <stdlib.h>

int32_t schema_byte_range_class(SchemaCtx *ctx, unsigned lo, unsigned hi)
{
  GramByteClass c;
  gram_class_clear(&c);
  gram_class_set_range(&c, lo, hi);
  const int32_t idx = gram_build_add_class(ctx->b, &c);
  if (idx < 0)
    schema_fail(ctx, "schema: grammar class limit exceeded");
  return idx;
}

/* ---- Lazy RFC 8259 JSON Primitive Rules ---- */

int32_t schema_c_jstr_unesc(SchemaCtx *ctx)
{
  if (ctx->c_jstr_unesc >= 0)
    return ctx->c_jstr_unesc;
  GramByteClass c;
  gram_class_clear(&c);
  gram_class_set_range(&c, 0x20u, 0x7Fu);
  gram_class_clr(&c, '"');
  gram_class_clr(&c, '\\');
  gram_class_set(&c, 128u);
  ctx->c_jstr_unesc = gram_build_add_class(ctx->b, &c);
  if (ctx->c_jstr_unesc < 0)
    schema_fail(ctx, "schema: grammar class limit exceeded");
  return ctx->c_jstr_unesc;
}

int32_t schema_c_utf8_all(SchemaCtx *ctx)
{
  if (ctx->c_utf8_all >= 0)
    return ctx->c_utf8_all;
  GramByteClass c;
  c.bits[0] = ~UINT64_C(0);
  c.bits[1] = ~UINT64_C(0);
  c.bits[2] = UINT64_C(1);
  c.bits[3] = 0;
  ctx->c_utf8_all = gram_build_add_class(ctx->b, &c);
  if (ctx->c_utf8_all < 0)
    schema_fail(ctx, "schema: grammar class limit exceeded");
  return ctx->c_utf8_all;
}

int32_t schema_r_ws(SchemaCtx *ctx)
{
  if (ctx->r_ws >= 0)
    return ctx->r_ws;
  GramByteClass c;
  gram_class_clear(&c);
  gram_class_set(&c, ' ');
  gram_class_set(&c, '\t');
  gram_class_set(&c, '\n');
  gram_class_set(&c, '\r');
  const int32_t cidx = gram_build_add_class(ctx->b, &c);
  const int32_t r = gram_build_rule(ctx->b);
  if (cidx < 0 || r < 0)
    return schema_fail(ctx, "schema: grammar rule limit exceeded"), -1;
  const GramElem more[2] = {gram_elem_class(cidx), gram_elem_rule(r)};
  if (!gram_build_add_alt(ctx->b, r, NULL, 0) || !gram_build_add_alt(ctx->b, r, more, 2))
    return schema_fail(ctx, "schema: grammar build failed"), -1;
  return ctx->r_ws = r;
}

int32_t schema_r_digit(SchemaCtx *ctx)
{
  if (ctx->r_digit >= 0)
    return ctx->r_digit;
  const int32_t cidx = schema_byte_range_class(ctx, '0', '9');
  const int32_t r = gram_build_rule(ctx->b);
  if (cidx < 0 || r < 0)
    return -1;
  const GramElem e = gram_elem_class(cidx);
  if (!gram_build_add_alt(ctx->b, r, &e, 1))
    return schema_fail(ctx, "schema: grammar build failed"), -1;
  return ctx->r_digit = r;
}

int32_t schema_r_digit19(SchemaCtx *ctx)
{
  if (ctx->r_digit19 >= 0)
    return ctx->r_digit19;
  const int32_t cidx = schema_byte_range_class(ctx, '1', '9');
  const int32_t r = gram_build_rule(ctx->b);
  if (cidx < 0 || r < 0)
    return -1;
  const GramElem e = gram_elem_class(cidx);
  if (!gram_build_add_alt(ctx->b, r, &e, 1))
    return schema_fail(ctx, "schema: grammar build failed"), -1;
  return ctx->r_digit19 = r;
}

int32_t schema_r_digits(SchemaCtx *ctx)
{
  if (ctx->r_digits >= 0)
    return ctx->r_digits;
  const int32_t d = schema_r_digit(ctx);
  const int32_t r = gram_build_rule(ctx->b);
  if (d < 0 || r < 0)
    return -1;
  const GramElem more[2] = {gram_elem_rule(d), gram_elem_rule(r)};
  if (!gram_build_add_alt(ctx->b, r, NULL, 0) || !gram_build_add_alt(ctx->b, r, more, 2))
    return schema_fail(ctx, "schema: grammar build failed"), -1;
  return ctx->r_digits = r;
}

int32_t schema_r_digits1(SchemaCtx *ctx)
{
  if (ctx->r_digits1 >= 0)
    return ctx->r_digits1;
  const int32_t d = schema_r_digit(ctx), ds = schema_r_digits(ctx);
  const int32_t r = gram_build_rule(ctx->b);
  if (d < 0 || ds < 0 || r < 0)
    return -1;
  const GramElem e[2] = {gram_elem_rule(d), gram_elem_rule(ds)};
  if (!gram_build_add_alt(ctx->b, r, e, 2))
    return schema_fail(ctx, "schema: grammar build failed"), -1;
  return ctx->r_digits1 = r;
}

int32_t schema_r_zero_star(SchemaCtx *ctx)
{
  if (ctx->r_zero_star >= 0)
    return ctx->r_zero_star;
  const int32_t r = gram_build_rule(ctx->b);
  if (r < 0)
    return -1;
  const GramElem more[2] = {gram_build_lit(ctx->b, "0", 1), gram_elem_rule(r)};
  if (!gram_build_add_alt(ctx->b, r, NULL, 0) || !gram_build_add_alt(ctx->b, r, more, 2))
    return schema_fail(ctx, "schema: grammar build failed"), -1;
  return ctx->r_zero_star = r;
}

int32_t schema_r_zero_plus(SchemaCtx *ctx)
{
  if (ctx->r_zero_plus >= 0)
    return ctx->r_zero_plus;
  const int32_t zs = schema_r_zero_star(ctx);
  const int32_t r = gram_build_rule(ctx->b);
  if (zs < 0 || r < 0)
    return -1;
  const GramElem e[2] = {gram_build_lit(ctx->b, "0", 1), gram_elem_rule(zs)};
  if (!gram_build_add_alt(ctx->b, r, e, 2))
    return schema_fail(ctx, "schema: grammar build failed"), -1;
  return ctx->r_zero_plus = r;
}

int32_t schema_r_frac_pos(SchemaCtx *ctx)
{
  if (ctx->r_frac_pos >= 0)
    return ctx->r_frac_pos;
  const int32_t zs = schema_r_zero_star(ctx), d19 = schema_r_digit19(ctx), ds = schema_r_digits(ctx);
  const int32_t r = gram_build_rule(ctx->b);
  if (zs < 0 || d19 < 0 || ds < 0 || r < 0)
    return -1;
  const GramElem e[3] = {gram_elem_rule(zs), gram_elem_rule(d19), gram_elem_rule(ds)};
  if (!gram_build_add_alt(ctx->b, r, e, 3))
    return schema_fail(ctx, "schema: grammar build failed"), -1;
  return ctx->r_frac_pos = r;
}

int32_t schema_r_esc(SchemaCtx *ctx)
{
  if (ctx->r_esc >= 0)
    return ctx->r_esc;
  GramByteClass simple, hex;
  gram_class_clear(&simple);
  const char *sc = "\"\\/bfnrt";
  for (const char *p = sc; *p; p++)
    gram_class_set(&simple, (unsigned)(uint8_t)*p);
  gram_class_clear(&hex);
  gram_class_set_range(&hex, '0', '9');
  gram_class_set_range(&hex, 'a', 'f');
  gram_class_set_range(&hex, 'A', 'F');

  const int32_t cs = gram_build_add_class(ctx->b, &simple);
  const int32_t ch = gram_build_add_class(ctx->b, &hex);
  const int32_t r = gram_build_rule(ctx->b);
  if (cs < 0 || ch < 0 || r < 0)
    return schema_fail(ctx, "schema: grammar build failed"), -1;

  const GramElem e1 = gram_elem_class(cs);
  const GramElem e2[5] = {gram_build_lit(ctx->b, "u", 1), gram_elem_class(ch), gram_elem_class(ch),
                          gram_elem_class(ch), gram_elem_class(ch)};
  if (!gram_build_add_alt(ctx->b, r, &e1, 1) || !gram_build_add_alt(ctx->b, r, e2, 5))
    return schema_fail(ctx, "schema: grammar build failed"), -1;
  return ctx->r_esc = r;
}

int32_t schema_r_str_body(SchemaCtx *ctx)
{
  if (ctx->r_str_body >= 0)
    return ctx->r_str_body;
  const int32_t cj = schema_c_jstr_unesc(ctx);
  const int32_t re = schema_r_esc(ctx);
  const int32_t rb = gram_build_rule(ctx->b);
  const int32_t rt = gram_build_rule(ctx->b);
  if (cj < 0 || re < 0 || rb < 0 || rt < 0)
    return -1;
  ctx->r_str_body = rb;
  const GramElem eb[2] = {gram_elem_utf8_star(cj), gram_elem_rule(rt)};
  const GramElem et_end = gram_build_lit(ctx->b, "\"", 1);
  const GramElem et_esc[3] = {gram_build_lit(ctx->b, "\\", 1), gram_elem_rule(re), gram_elem_rule(rb)};
  if (!gram_build_add_alt(ctx->b, rb, eb, 2) || !gram_build_add_alt(ctx->b, rt, &et_end, 1) ||
      !gram_build_add_alt(ctx->b, rt, et_esc, 3))
    return schema_fail(ctx, "schema: grammar build failed"), -1;
  return rb;
}

int32_t schema_r_string(SchemaCtx *ctx)
{
  if (ctx->r_string >= 0)
    return ctx->r_string;
  const int32_t rb = schema_r_str_body(ctx);
  const int32_t r = gram_build_rule(ctx->b);
  if (rb < 0 || r < 0)
    return -1;
  const GramElem e[2] = {gram_build_lit(ctx->b, "\"", 1), gram_elem_rule(rb)};
  if (!gram_build_add_alt(ctx->b, r, e, 2))
    return schema_fail(ctx, "schema: grammar build failed"), -1;
  return ctx->r_string = r;
}

int32_t schema_r_str_any(SchemaCtx *ctx)
{
  if (ctx->r_str_any >= 0)
    return ctx->r_str_any;
  const int32_t cj = schema_c_jstr_unesc(ctx);
  const int32_t re = schema_r_esc(ctx);
  const int32_t ra = gram_build_rule(ctx->b);
  const int32_t rt = gram_build_rule(ctx->b);
  if (cj < 0 || re < 0 || ra < 0 || rt < 0)
    return -1;
  ctx->r_str_any = ra;
  const GramElem ea[2] = {gram_elem_utf8_star(cj), gram_elem_rule(rt)};
  const GramElem et_esc[3] = {gram_build_lit(ctx->b, "\\", 1), gram_elem_rule(re), gram_elem_rule(ra)};
  if (!gram_build_add_alt(ctx->b, ra, ea, 2) || !gram_build_add_alt(ctx->b, rt, NULL, 0) ||
      !gram_build_add_alt(ctx->b, rt, et_esc, 3))
    return schema_fail(ctx, "schema: grammar build failed"), -1;
  return ra;
}

int32_t schema_r_str_char(SchemaCtx *ctx)
{
  if (ctx->r_str_char >= 0)
    return ctx->r_str_char;
  const int32_t cj = schema_c_jstr_unesc(ctx);
  const int32_t re = schema_r_esc(ctx);
  const int32_t r = gram_build_rule(ctx->b);
  if (cj < 0 || re < 0 || r < 0)
    return -1;
  const GramElem e1 = gram_elem_utf8_char(cj);
  const GramElem e2[2] = {gram_build_lit(ctx->b, "\\", 1), gram_elem_rule(re)};
  if (!gram_build_add_alt(ctx->b, r, &e1, 1) || !gram_build_add_alt(ctx->b, r, e2, 2))
    return schema_fail(ctx, "schema: grammar build failed"), -1;
  return ctx->r_str_char = r;
}

int32_t schema_r_integer(SchemaCtx *ctx)
{
  if (ctx->r_integer >= 0)
    return ctx->r_integer;
  const int32_t d19 = schema_r_digit19(ctx), ds = schema_r_digits(ctx);
  const int32_t r = gram_build_rule(ctx->b);
  if (d19 < 0 || ds < 0 || r < 0)
    return -1;
  const GramElem e0 = gram_build_lit(ctx->b, "0", 1);
  const GramElem epos[2] = {gram_elem_rule(d19), gram_elem_rule(ds)};
  const GramElem eneg[3] = {gram_build_lit(ctx->b, "-", 1), gram_elem_rule(d19), gram_elem_rule(ds)};
  if (!gram_build_add_alt(ctx->b, r, &e0, 1) || !gram_build_add_alt(ctx->b, r, epos, 2) ||
      !gram_build_add_alt(ctx->b, r, eneg, 3))
    return schema_fail(ctx, "schema: grammar build failed"), -1;
  return ctx->r_integer = r;
}

int32_t schema_r_number(SchemaCtx *ctx)
{
  if (ctx->r_number >= 0)
    return ctx->r_number;
  const int32_t d19 = schema_r_digit19(ctx), ds = schema_r_digits(ctx), d1 = schema_r_digits1(ctx);
  const int32_t r_int = gram_build_rule(ctx->b);
  const int32_t r_frac = gram_build_rule(ctx->b);
  const int32_t r_exp = gram_build_rule(ctx->b);
  const int32_t r_sign = gram_build_rule(ctx->b);
  const int32_t r = gram_build_rule(ctx->b);
  GramByteClass ce, cs;
  gram_class_clear(&ce), gram_class_set(&ce, 'e'), gram_class_set(&ce, 'E');
  gram_class_clear(&cs), gram_class_set(&cs, '+'), gram_class_set(&cs, '-');
  const int32_t c_e = gram_build_add_class(ctx->b, &ce);
  const int32_t c_s = gram_build_add_class(ctx->b, &cs);
  if (d19 < 0 || ds < 0 || d1 < 0 || r_int < 0 || r_frac < 0 || r_exp < 0 || r_sign < 0 || r < 0 || c_e < 0 || c_s < 0)
    return -1;

  const GramElem i0 = gram_build_lit(ctx->b, "0", 1);
  const GramElem ipos[2] = {gram_elem_rule(d19), gram_elem_rule(ds)};
  const GramElem f_some[2] = {gram_build_lit(ctx->b, ".", 1), gram_elem_rule(d1)};
  const GramElem s_some = gram_elem_class(c_s);
  const GramElem e_some[3] = {gram_elem_class(c_e), gram_elem_rule(r_sign), gram_elem_rule(d1)};
  const GramElem n_pos[3] = {gram_elem_rule(r_int), gram_elem_rule(r_frac), gram_elem_rule(r_exp)};
  const GramElem n_neg[4] = {gram_build_lit(ctx->b, "-", 1), gram_elem_rule(r_int), gram_elem_rule(r_frac),
                             gram_elem_rule(r_exp)};

  if (!gram_build_add_alt(ctx->b, r_int, &i0, 1) || !gram_build_add_alt(ctx->b, r_int, ipos, 2) ||
      !gram_build_add_alt(ctx->b, r_frac, NULL, 0) || !gram_build_add_alt(ctx->b, r_frac, f_some, 2) ||
      !gram_build_add_alt(ctx->b, r_sign, NULL, 0) || !gram_build_add_alt(ctx->b, r_sign, &s_some, 1) ||
      !gram_build_add_alt(ctx->b, r_exp, NULL, 0) || !gram_build_add_alt(ctx->b, r_exp, e_some, 3) ||
      !gram_build_add_alt(ctx->b, r, n_pos, 3) || !gram_build_add_alt(ctx->b, r, n_neg, 4))
    return schema_fail(ctx, "schema: grammar build failed"), -1;
  return ctx->r_number = r;
}

int32_t schema_r_boolean(SchemaCtx *ctx)
{
  if (ctx->r_boolean >= 0)
    return ctx->r_boolean;
  const int32_t r = gram_build_rule(ctx->b);
  if (r < 0)
    return -1;
  const GramElem et = gram_build_lit(ctx->b, "true", 4);
  const GramElem ef = gram_build_lit(ctx->b, "false", 5);
  if (!gram_build_add_alt(ctx->b, r, &et, 1) || !gram_build_add_alt(ctx->b, r, &ef, 1))
    return schema_fail(ctx, "schema: grammar build failed"), -1;
  return ctx->r_boolean = r;
}

int32_t schema_r_null(SchemaCtx *ctx)
{
  if (ctx->r_null >= 0)
    return ctx->r_null;
  const int32_t r = gram_build_rule(ctx->b);
  if (r < 0)
    return -1;
  const GramElem en = gram_build_lit(ctx->b, "null", 4);
  if (!gram_build_add_alt(ctx->b, r, &en, 1))
    return schema_fail(ctx, "schema: grammar build failed"), -1;
  return ctx->r_null = r;
}

int32_t schema_r_object(SchemaCtx *ctx)
{
  if (ctx->r_object >= 0)
    return ctx->r_object;
  const int32_t r = gram_build_rule(ctx->b);
  if (r < 0)
    return -1;
  ctx->r_object = r;

  const int32_t ws = schema_r_ws(ctx);
  const int32_t str = schema_r_string(ctx);
  const int32_t val = schema_r_value(ctx);
  const int32_t r_kv = gram_build_rule(ctx->b);
  const int32_t r_tail = gram_build_rule(ctx->b);
  if (ws < 0 || str < 0 || val < 0 || r_kv < 0 || r_tail < 0)
    return -1;

  const GramElem kv[5] = {gram_elem_rule(str), gram_elem_rule(ws), gram_build_lit(ctx->b, ":", 1), gram_elem_rule(ws),
                          gram_elem_rule(val)};
  const GramElem tmore[4] = {gram_elem_rule(ws), gram_build_lit(ctx->b, ",", 1), gram_elem_rule(ws),
                             gram_elem_rule(r_kv)};
  const GramElem tloop[5] = {tmore[0], tmore[1], tmore[2], tmore[3], gram_elem_rule(r_tail)};
  const GramElem oempty[3] = {gram_build_lit(ctx->b, "{", 1), gram_elem_rule(ws), gram_build_lit(ctx->b, "}", 1)};
  const GramElem ononempty[6] = {gram_build_lit(ctx->b, "{", 1), gram_elem_rule(ws), gram_elem_rule(r_kv),
                                 gram_elem_rule(r_tail), gram_elem_rule(ws), gram_build_lit(ctx->b, "}", 1)};

  if (!gram_build_add_alt(ctx->b, r_kv, kv, 5) || !gram_build_add_alt(ctx->b, r_tail, NULL, 0) ||
      !gram_build_add_alt(ctx->b, r_tail, tloop, 5) || !gram_build_add_alt(ctx->b, r, oempty, 3) ||
      !gram_build_add_alt(ctx->b, r, ononempty, 6))
    return schema_fail(ctx, "schema: grammar build failed"), -1;
  return r;
}

int32_t schema_r_array(SchemaCtx *ctx)
{
  if (ctx->r_array >= 0)
    return ctx->r_array;
  const int32_t r = gram_build_rule(ctx->b);
  if (r < 0)
    return -1;
  ctx->r_array = r;

  const int32_t ws = schema_r_ws(ctx);
  const int32_t val = schema_r_value(ctx);
  const int32_t r_tail = gram_build_rule(ctx->b);
  if (ws < 0 || val < 0 || r_tail < 0)
    return -1;

  const GramElem tloop[5] = {gram_elem_rule(ws), gram_build_lit(ctx->b, ",", 1), gram_elem_rule(ws),
                             gram_elem_rule(val), gram_elem_rule(r_tail)};
  const GramElem aempty[3] = {gram_build_lit(ctx->b, "[", 1), gram_elem_rule(ws), gram_build_lit(ctx->b, "]", 1)};
  const GramElem anonempty[6] = {gram_build_lit(ctx->b, "[", 1), gram_elem_rule(ws), gram_elem_rule(val),
                                 gram_elem_rule(r_tail), gram_elem_rule(ws), gram_build_lit(ctx->b, "]", 1)};

  if (!gram_build_add_alt(ctx->b, r_tail, NULL, 0) || !gram_build_add_alt(ctx->b, r_tail, tloop, 5) ||
      !gram_build_add_alt(ctx->b, r, aempty, 3) || !gram_build_add_alt(ctx->b, r, anonempty, 6))
    return schema_fail(ctx, "schema: grammar build failed"), -1;
  return r;
}

int32_t schema_r_value(SchemaCtx *ctx)
{
  if (ctx->r_value >= 0)
    return ctx->r_value;
  const int32_t r = gram_build_rule(ctx->b);
  if (r < 0)
    return -1;
  ctx->r_value = r; /* reserve BEFORE calling r_object / r_array to break mutual recursion */

  const int32_t subs[6] = {schema_r_object(ctx), schema_r_array(ctx),   schema_r_string(ctx),
                           schema_r_number(ctx), schema_r_boolean(ctx), schema_r_null(ctx)};
  for (int i = 0; i < 6; i++)
  {
    if (subs[i] < 0)
      return -1;
    const GramElem e = gram_elem_rule(subs[i]);
    if (!gram_build_add_alt(ctx->b, r, &e, 1))
      return schema_fail(ctx, "schema: grammar build failed"), -1;
  }
  return r;
}

/* ---- Const / Enum JSON Value Compiler ---- */

int32_t schema_compile_json_const(SchemaCtx *ctx, const Json *v)
{
  const int32_t r = gram_build_rule(ctx->b);
  if (r < 0)
    return -1;
  switch (v->type)
  {
  case JSON_NULL:
  case JSON_TRUE:
  case JSON_FALSE:
  case JSON_INT:
  case JSON_FLOAT:
  case JSON_STRING:
  {
    JsonBuf jb = {0};
    json_dump(&jb, v);
    if (jb.oom || !jb.p)
      return free(jb.p), schema_fail(ctx, "schema: out of memory"), -1;
    const GramElem e = gram_build_lit(ctx->b, jb.p, jb.n);
    free(jb.p);
    return gram_build_add_alt(ctx->b, r, &e, 1) ? r : -1;
  }
  case JSON_ARRAY:
  {
    const int32_t ws = schema_r_ws(ctx);
    if (ws < 0)
      return -1;
    if (v->n == 0)
    {
      const GramElem e[3] = {gram_build_lit(ctx->b, "[", 1), gram_elem_rule(ws), gram_build_lit(ctx->b, "]", 1)};
      return gram_build_add_alt(ctx->b, r, e, 3) ? r : -1;
    }
    const uint32_t cap = (uint32_t)(v->n * 4u + 4u);
    GramElem *seq = malloc(cap * sizeof *seq);
    if (!seq)
      return schema_fail(ctx, "schema: out of memory"), -1;
    uint32_t n = 0;
    seq[n++] = gram_build_lit(ctx->b, "[", 1);
    seq[n++] = gram_elem_rule(ws);
    for (size_t i = 0; i < v->n; i++)
    {
      if (i > 0)
      {
        seq[n++] = gram_elem_rule(ws);
        seq[n++] = gram_build_lit(ctx->b, ",", 1);
        seq[n++] = gram_elem_rule(ws);
      }
      const int32_t sub = schema_compile_json_const(ctx, v->item[i]);
      if (sub < 0)
        return free(seq), -1;
      seq[n++] = gram_elem_rule(sub);
    }
    seq[n++] = gram_elem_rule(ws);
    seq[n++] = gram_build_lit(ctx->b, "]", 1);
    const bool ok = gram_build_add_alt(ctx->b, r, seq, n);
    free(seq);
    return ok ? r : -1;
  }
  case JSON_OBJECT:
  {
    const int32_t ws = schema_r_ws(ctx);
    if (ws < 0)
      return -1;
    if (v->n == 0)
    {
      const GramElem e[3] = {gram_build_lit(ctx->b, "{", 1), gram_elem_rule(ws), gram_build_lit(ctx->b, "}", 1)};
      return gram_build_add_alt(ctx->b, r, e, 3) ? r : -1;
    }
    const uint32_t cap = (uint32_t)(v->n * 8u + 4u);
    GramElem *seq = malloc(cap * sizeof *seq);
    if (!seq)
      return schema_fail(ctx, "schema: out of memory"), -1;
    uint32_t n = 0;
    seq[n++] = gram_build_lit(ctx->b, "{", 1);
    seq[n++] = gram_elem_rule(ws);
    for (size_t i = 0; i < v->n; i++)
    {
      if (i > 0)
      {
        seq[n++] = gram_elem_rule(ws);
        seq[n++] = gram_build_lit(ctx->b, ",", 1);
        seq[n++] = gram_elem_rule(ws);
      }
      JsonBuf kb = {0};
      json_dump_string(&kb, v->key[i], v->klen[i]);
      if (kb.oom || !kb.p)
        return free(kb.p), free(seq), schema_fail(ctx, "schema: out of memory"), -1;
      seq[n++] = gram_build_lit(ctx->b, kb.p, kb.n);
      free(kb.p);
      seq[n++] = gram_elem_rule(ws);
      seq[n++] = gram_build_lit(ctx->b, ":", 1);
      seq[n++] = gram_elem_rule(ws);
      const int32_t sub = schema_compile_json_const(ctx, v->item[i]);
      if (sub < 0)
        return free(seq), -1;
      seq[n++] = gram_elem_rule(sub);
    }
    seq[n++] = gram_elem_rule(ws);
    seq[n++] = gram_build_lit(ctx->b, "}", 1);
    const bool ok = gram_build_add_alt(ctx->b, r, seq, n);
    free(seq);
    return ok ? r : -1;
  }
  }
  return -1;
}
