/* a tokenizer built from a GGUF written by hand: the 256 byte tokens, `extra` ordinary ones, then `specials`
   (control tokens) - a family's special-token set without its model file */
#pragma once
#include <unistd.h>

#include "gguf_writer.h"
#include "osmos/err.h"
#include "osmos/text/tokenizer.h"

/* GPT-2's byte-to-unicode spelling of byte b (as src/text/bpe.c reads it) */
static void synth_byte_text(int b, char out[4])
{
  int cp = b;
  if (!((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)))
  {
    cp = 256;
    for (int k = 0; k < b; k++)
      cp += !((k >= 33 && k <= 126) || (k >= 161 && k <= 172) || (k >= 174 && k <= 255));
  }
  if (cp < 0x80)
    out[0] = (char)cp, out[1] = 0;
  else
    out[0] = (char)(0xC0 | (cp >> 6)), out[1] = (char)(0x80 | (cp & 0x3F)), out[2] = 0;
}

static void synth_key(Buf *w, const char *key, uint32_t type) { str(w, key), u32(w, type); }

static Tokenizer *synth_tokenizer(const char *const *extra, int n_extra, const char *const *specials, int n_spec)
{
  const uint32_t type_i32 = 5, type_str = 8, type_arr = 9;
  Buf w = {0};
  u32(&w, 0x46554747u), u32(&w, 3), u64(&w, 0), u64(&w, 5);
  synth_key(&w, "tokenizer.ggml.model", type_str), str(&w, "gpt2");
  synth_key(&w, "tokenizer.ggml.pre", type_str), str(&w, "qwen35");
  synth_key(&w, "tokenizer.ggml.tokens", type_arr), u32(&w, type_str), u64(&w, (uint64_t)(256 + n_extra + n_spec));
  for (int b = 0; b < 256; b++)
  {
    char t[4];
    synth_byte_text(b, t);
    str(&w, t);
  }
  for (int i = 0; i < n_extra; i++)
  {
    char t[256] = "";
    for (const unsigned char *p = (const unsigned char *)extra[i]; *p; p++)
    {
      char one[4];
      synth_byte_text(*p, one);
      strcat(t, one);
    }
    str(&w, t);
  }
  for (int i = 0; i < n_spec; i++)
    str(&w, specials[i]);
  synth_key(&w, "tokenizer.ggml.token_type", type_arr), u32(&w, type_i32), u64(&w, (uint64_t)(256 + n_extra + n_spec));
  for (int i = 0; i < 256 + n_extra; i++)
    u32(&w, 1); /* normal */
  for (int i = 0; i < n_spec; i++)
    u32(&w, 3); /* control */
  synth_key(&w, "tokenizer.ggml.merges", type_arr), u32(&w, type_str), u64(&w, 1);
  str(&w, "a b");
  char path[] = "/tmp/osmos_tok_XXXXXX";
  const int fd = mkstemp(path);
  assert(fd >= 0 && write(fd, w.b, w.len) == (ssize_t)w.len);
  close(fd), free(w.b);
  char err[OSMOS_ERR] = "";
  Gguf *g = gguf_header(path, err);
  unlink(path);
  Tokenizer *t = g ? tokenizer_create(g, err) : NULL;
  if (!t)
    fprintf(stderr, "synth_tokenizer: %s\n", err);
  assert(t);
  gguf_destroy(g);
  return t;
}
