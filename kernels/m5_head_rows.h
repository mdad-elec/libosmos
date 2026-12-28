// the screened head's parts both its screens share (m5_head.hip: mv.h's sums; m5_head_mm.hip: mm.h's)
#pragma once
#include "mv.h"

extern "C" {
#include "osmos/gpu/m5_head.h"
}

namespace m5_head {

constexpr int kWave = mv::kWave, kThreads = kWave * mv::kWavesPerBlock;
constexpr uint32_t kSeeds = M5_HEAD_SEEDS, kMaxBlocks = M5_HEAD_MAX_COLS / M5_HEAD_BLOCK;
constexpr uint32_t kBlockChunks = M5_HEAD_BLOCK / quant::kChunk;

constexpr float kNormUp = 1.0001f;  // a norm's own rounding, half again over
// added to each norm: covers squares and products under F32's normal range (including under FTZ)
constexpr float kTiny = 0x1p-56f;
// a norm past this is not bounded (its sums could overflow): infinite, so its ids are all scored exactly
constexpr float kHuge = 1e15f;

__device__ inline float wave_sum(float s) {
  for (int o = kWave / 2; o > 0; o >>= 1) s += __shfl_xor(s, o, kWave);
  return s;
}
__device__ inline float wave_max(float m) {
  for (int o = kWave / 2; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, kWave));
  return m;
}
__device__ inline float norm_up(float sq) {
  const float n = sqrtf(sq);
  return n < kHuge ? n : INFINITY;  // (a NaN too)
}

// the bounds' arrays (m5_head_bound_bytes): an id's radius {over the whole row, the unit of its blocks' codes}, then its
// blocks' codes, M5_HEAD_BLOCK values each
struct Bounds {
  float2* radius;
  uint8_t* block;
};
inline Bounds bounds_of(const void* b, uint32_t V) { return {(float2*) b, (uint8_t*) b + (uint64_t) V * sizeof(float2)}; }

// a row's side of the bounds: the least bounded score kept (the greatest seed less the margin, rounded down), |x|, and
// |x| by blocks
struct Row {
  float cut, norm;
  float block[kMaxBlocks];
};

}  // namespace m5_head
