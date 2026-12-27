/* CUDA-only hybrid CPU Q4_128 AVX-512 VNNI expert pool for Hy4.1 Tier-1 pinned-RAM experts (0-ULP vs GPU q8_experts). */
#pragma once
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HY4_CPU_Q4_MAX_TOK 64u
#define HY4_CPU_Q4_MAX_ROWS 640u /* 64 tokens * 10 experts */
#define HY4_CPU_Q4_MAX_THREADS 32

typedef struct Hy4CpuQ4Pool Hy4CpuQ4Pool;

typedef struct Hy4CpuQ4Expert
{
  const void *gate; /* Q4_128 [ff, dim] in host pinned RAM */
  const void *up;   /* Q4_128 [ff, dim] in host pinned RAM */
  const void *down; /* Q4_128 [dim, ff] in host pinned RAM */
  uint32_t out0;    /* first output row index in [0 .. total_cpu_rows) */
  uint32_t cnt;     /* number of token picks routed to this expert */
} Hy4CpuQ4Expert;

typedef struct Hy4CpuQ4Job
{
  uint32_t dim;                   /* latent (e.g. 1536), multiple of 128, < 4096 (16 lanes) */
  uint32_t ff;                    /* ff_exp (e.g. 1536), multiple of 128, < 4096 (16 lanes) */
  float lim;                      /* SwiGLU clamp limit */
  uint32_t n_tok;                 /* number of distinct input tokens in xq/xqd */
  const int8_t *xq;               /* [n_tok, dim] GPU-rounded Q8_0 input activations */
  const float *xqd;               /* [n_tok, dim/32] GPU-rounded Q8_0 scales */
  const Hy4CpuQ4Expert *experts;  /* [n_experts] distinct Tier-1 RAM experts */
  uint32_t n_experts;             /* count of experts */
  uint32_t total_rows;            /* sum of experts[i].cnt (<= max_rows) */
  const uint32_t *row_tok;        /* [total_rows] input token index in [0..n_tok) per output row */
  const float *row_scale;         /* [total_rows] routing weight scale per output row */
  float *y_out;                   /* [total_rows, dim] mapped pinned output buffer */
  volatile uint32_t *seq;         /* coherent mapped GPU ops_wait completion flag */
  uint32_t seq_val;               /* value written to *seq upon job completion */
} Hy4CpuQ4Job;

/* Create persistent spin-waiting worker pool (threads == 0 selects physical core count up to HY4_CPU_Q4_MAX_THREADS). */
Hy4CpuQ4Pool *hy4_cpu_q4_create(int threads, uint32_t max_tok, uint32_t max_rows, uint32_t dim, uint32_t ff);
void hy4_cpu_q4_destroy(Hy4CpuQ4Pool *p);

/* Submit an async job (caller must have ensured previous job completed via hy4_cpu_q4_wait). */
bool hy4_cpu_q4_submit(Hy4CpuQ4Pool *p, const Hy4CpuQ4Job *job);

/* Wait for in-flight job to complete; returns true if no errors occurred. */
bool hy4_cpu_q4_wait(Hy4CpuQ4Pool *p);

/* True when CPU supports AVX-512 VNNI fast path (pool also works via exact scalar fallback). */
bool hy4_cpu_q4_has_vnni(void);

#ifdef __cplusplus
}
#endif
