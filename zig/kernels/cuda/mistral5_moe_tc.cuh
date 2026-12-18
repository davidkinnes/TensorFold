// Tile-scheduled PTX mma.sync.m16n8k16 MXFP4 MoE (BM=64, BN=128, 256t, HMUL2 LUT) + parallel conv1d + 48-blk GDP.
#pragma once

__device__ __forceinline__ uint32_t ml5_pack_bf16x2(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void ml5_mma_m16n8k16_bf16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" {

// Builds expert buckets AND flat BM=64 work tiles (1 pass over weights for M=2048, zero stragglers).
__global__ void tf_ml5_moe_build_tiles(
    const int32_t* __restrict__ top_ids,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ sorted_slot,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_cnt,
    int32_t* __restrict__ d_num_tiles,
    int B, int topk, int E) {
  __shared__ int32_t cnt[512];
  __shared__ int32_t pos[512];
  __shared__ int32_t warp_tot[16];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  cnt[tid] = 0;
  __syncthreads();
  const int total = B * topk;
  for (int i = tid; i < total; i += 512) {
    const int e = top_ids[i];
    if (e >= 0 && e < E) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();

  const int32_t c_val = (tid < E) ? cnt[tid] : 0;
  int32_t scan = c_val;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int32_t n = __shfl_up_sync(0xffffffffu, scan, off);
    if (lane >= off) scan += n;
  }
  if (lane == 31) warp_tot[warp] = scan;
  __syncthreads();
  if (warp == 0 && lane < 16) {
    int32_t wt = warp_tot[lane];
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      int32_t n = __shfl_up_sync(0x0000ffffu, wt, off);
      if (lane >= off) wt += n;
    }
    warp_tot[lane] = wt;
  }
  __syncthreads();
  const int32_t excl_off = ((warp > 0) ? warp_tot[warp - 1] : 0) + scan - c_val;
  if (tid < E) pos[tid] = excl_off;
  __syncthreads();

  const int32_t nt = (c_val + 127) >> 7;
  int32_t tscan = nt;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int32_t n = __shfl_up_sync(0xffffffffu, tscan, off);
    if (lane >= off) tscan += n;
  }
  if (lane == 31) warp_tot[warp] = tscan;
  __syncthreads();
  if (warp == 0 && lane < 16) {
    int32_t wt = warp_tot[lane];
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      int32_t n = __shfl_up_sync(0x0000ffffu, wt, off);
      if (lane >= off) wt += n;
    }
    warp_tot[lane] = wt;
  }
  __syncthreads();
  const int32_t excl_t = ((warp > 0) ? warp_tot[warp - 1] : 0) + tscan - nt;
  if (tid < E) {
    for (int k = 0; k < nt; ++k) {
      const int ti = excl_t + k;
      const int rem = c_val - k * 128;
      tile_expert[ti] = tid;
      tile_start[ti] = excl_off + k * 128;
      tile_cnt[ti] = (rem < 128) ? rem : 128;
    }
  }
  if (tid == E - 1) d_num_tiles[0] = excl_t + nt;
  __syncthreads();

  for (int i = tid; i < total; i += 512) {
    const int e = top_ids[i];
    if (e >= 0 && e < E) {
      const int p = atomicAdd(&pos[e], 1);
      sorted_tok[p] = i / topk;
      sorted_slot[p] = i % topk;
    }
  }
}

// Tensor Core MXFP4 MoE W1 + Clamped ReLU^2: BM=128, BN=64, BK=32, 16 warps (4x4 = 512t, 56 regs), HMUL2 LUT!
__global__ void __launch_bounds__(512) tf_ml5_mxfp4_moe_w1_tc(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ w1_codes,
    const uint8_t* __restrict__ w1_scales,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ inter,
    int topk, int N, int K, float clamp_scale, float inv_clamp_scale) {
  const int tile_id = blockIdx.y;
  if (tile_id >= d_num_tiles[0]) return;
  const int n_block = blockIdx.x * 64;
  if (n_block >= N) return;

  const int e = tile_expert[tile_id];
  const int start = tile_start[tile_id];
  const int nb = tile_cnt[tile_id];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2; // 0..3 -> 32 M each = 128 M!
  const int wn = warp & 3;  // 0..3 -> 16 N each = 64 N!
  const int gid = lane >> 2;
  const int tg = lane & 3;

  __shared__ int32_t s_tok[128];
  __shared__ int32_t s_slot[128];
  __shared__ __nv_bfloat16 sX[128][32];
  __shared__ uint8_t sW[64][16];
  __shared__ __nv_bfloat162 sS[64];

  if (tid < 128) {
    s_tok[tid] = (tid < nb) ? sorted_tok[start + tid] : -1;
    s_slot[tid] = (tid < nb) ? sorted_slot[start + tid] : 0;
  }
  __syncthreads();

  float c00 = 0.f, c01 = 0.f, c02 = 0.f, c03 = 0.f;
  float c04 = 0.f, c05 = 0.f, c06 = 0.f, c07 = 0.f;
  float c10 = 0.f, c11 = 0.f, c12 = 0.f, c13 = 0.f;
  float c14 = 0.f, c15 = 0.f, c16 = 0.f, c17 = 0.f;

  const int n_blocks = K >> 5;
  const int64_t e_base_c = ((int64_t)e * N + n_block) * (K >> 1);
  const int64_t e_base_s = ((int64_t)e * N + n_block) * n_blocks;
  const int ld_m = tid >> 2;
  const int ld_k8 = (tid & 3) * 8;
  const int ld_tok = s_tok[ld_m];
  const int m_base = wm * 32;
  const int nw0 = wn * 16 + gid;
  const int nw1 = nw0 + 8;

  for (int blk = 0; blk < n_blocks; ++blk) {
    const int k0 = blk * 32;
    if (ld_tok >= 0) {
      *reinterpret_cast<uint4*>(&sX[ld_m][ld_k8]) =
          __ldg(reinterpret_cast<const uint4*>(X + (int64_t)ld_tok * K + k0 + ld_k8));
    } else {
      *reinterpret_cast<uint4*>(&sX[ld_m][ld_k8]) = make_uint4(0, 0, 0, 0);
    }
    if (tid < 256) {
      const int wr = tid >> 2;
      const int w4 = (tid & 3) * 4;
      *reinterpret_cast<uint32_t*>(&sW[wr][w4]) =
          __ldg(reinterpret_cast<const uint32_t*>(w1_codes + e_base_c + (int64_t)wr * (K >> 1) + blk * 16 + w4));
      if (w4 == 0) sS[wr] = ml5_e8m0_to_bf16x2(__ldg(w1_scales + e_base_s + (int64_t)wr * n_blocks + blk));
    }
    __syncthreads();

    if (m_base < nb) {
      const __nv_bfloat162 sc0 = sS[nw0], sc1 = sS[nw1];
      const uint32_t b0_0 = ml5_fp4x2_scaled_bf16(sW[nw0][tg], sc0);
      const uint32_t b0_1 = ml5_fp4x2_scaled_bf16(sW[nw0][4 + tg], sc0);
      const uint32_t b1_0 = ml5_fp4x2_scaled_bf16(sW[nw1][tg], sc1);
      const uint32_t b1_1 = ml5_fp4x2_scaled_bf16(sW[nw1][4 + tg], sc1);
      const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid][tg * 2]);
      const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid + 8][tg * 2]);
      const uint32_t a0_2 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid][8 + tg * 2]);
      const uint32_t a0_3 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid + 8][8 + tg * 2]);
      ml5_mma_m16n8k16_bf16(c00, c01, c02, c03, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1);
      ml5_mma_m16n8k16_bf16(c04, c05, c06, c07, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1);
      const bool has1 = (m_base + 16 < nb);
      if (has1) {
        const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 16 + gid][tg * 2]);
        const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 24 + gid][tg * 2]);
        const uint32_t a1_2 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 16 + gid][8 + tg * 2]);
        const uint32_t a1_3 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 24 + gid][8 + tg * 2]);
        ml5_mma_m16n8k16_bf16(c10, c11, c12, c13, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1);
        ml5_mma_m16n8k16_bf16(c14, c15, c16, c17, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1);
      }
      const uint32_t b0_2 = ml5_fp4x2_scaled_bf16(sW[nw0][8 + tg], sc0);
      const uint32_t b0_3 = ml5_fp4x2_scaled_bf16(sW[nw0][12 + tg], sc0);
      const uint32_t b1_2 = ml5_fp4x2_scaled_bf16(sW[nw1][8 + tg], sc1);
      const uint32_t b1_3 = ml5_fp4x2_scaled_bf16(sW[nw1][12 + tg], sc1);
      const uint32_t a0_4 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid][16 + tg * 2]);
      const uint32_t a0_5 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid + 8][16 + tg * 2]);
      const uint32_t a0_6 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid][24 + tg * 2]);
      const uint32_t a0_7 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid + 8][24 + tg * 2]);
      ml5_mma_m16n8k16_bf16(c00, c01, c02, c03, a0_4, a0_5, a0_6, a0_7, b0_2, b0_3);
      ml5_mma_m16n8k16_bf16(c04, c05, c06, c07, a0_4, a0_5, a0_6, a0_7, b1_2, b1_3);
      if (has1) {
        const uint32_t a1_4 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 16 + gid][16 + tg * 2]);
        const uint32_t a1_5 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 24 + gid][16 + tg * 2]);
        const uint32_t a1_6 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 16 + gid][24 + tg * 2]);
        const uint32_t a1_7 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 24 + gid][24 + tg * 2]);
        ml5_mma_m16n8k16_bf16(c10, c11, c12, c13, a1_4, a1_5, a1_6, a1_7, b0_2, b0_3);
        ml5_mma_m16n8k16_bf16(c14, c15, c16, c17, a1_4, a1_5, a1_6, a1_7, b1_2, b1_3);
      }
    }
    __syncthreads();
  }

  auto act = [clamp_scale, inv_clamp_scale](float v) -> __nv_bfloat16 {
    float c = clamp_scale * tanhf(v * inv_clamp_scale);
    float r = c > 0.0f ? c : 0.0f;
    return __float2bfloat16(r * r);
  };
  const int n0 = n_block + wn * 16 + tg * 2;
  const int n1 = n0 + 8;
  const int m0 = m_base + gid, m1 = m0 + 8, m2 = m0 + 16, m3 = m0 + 24;
  if (m0 < nb) {
    const int64_t b = ((int64_t)s_tok[m0] * topk + s_slot[m0]) * N;
    inter[b + n0] = act(c00); inter[b + n0 + 1] = act(c01); inter[b + n1] = act(c04); inter[b + n1 + 1] = act(c05);
  }
  if (m1 < nb) {
    const int64_t b = ((int64_t)s_tok[m1] * topk + s_slot[m1]) * N;
    inter[b + n0] = act(c02); inter[b + n0 + 1] = act(c03); inter[b + n1] = act(c06); inter[b + n1 + 1] = act(c07);
  }
  if (m2 < nb) {
    const int64_t b = ((int64_t)s_tok[m2] * topk + s_slot[m2]) * N;
    inter[b + n0] = act(c10); inter[b + n0 + 1] = act(c11); inter[b + n1] = act(c14); inter[b + n1 + 1] = act(c15);
  }
  if (m3 < nb) {
    const int64_t b = ((int64_t)s_tok[m3] * topk + s_slot[m3]) * N;
    inter[b + n0] = act(c12); inter[b + n0 + 1] = act(c13); inter[b + n1] = act(c16); inter[b + n1 + 1] = act(c17);
  }
}

// Tensor Core MXFP4 MoE W2 + weighted atomicAdd: BM=128, BN=64, BK=32, 16 warps (4x4 = 512t, 56 regs), HMUL2 LUT!
__global__ void __launch_bounds__(512) tf_ml5_mxfp4_moe_w2_tc(
    const __nv_bfloat16* __restrict__ inter,
    const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    const float* __restrict__ top_weights,
    float* __restrict__ out_f32,
    int topk, int N, int K) {
  const int tile_id = blockIdx.y;
  if (tile_id >= d_num_tiles[0]) return;
  const int n_block = blockIdx.x * 64;
  if (n_block >= N) return;

  const int e = tile_expert[tile_id];
  const int start = tile_start[tile_id];
  const int nb = tile_cnt[tile_id];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int gid = lane >> 2;
  const int tg = lane & 3;

  __shared__ int32_t s_tok[128];
  __shared__ int32_t s_slot[128];
  __shared__ float s_wt[128];
  __shared__ __nv_bfloat16 sX[128][32];
  __shared__ uint8_t sW[64][16];
  __shared__ __nv_bfloat162 sS[64];

  if (tid < 128) {
    if (tid < nb) {
      const int tk = sorted_tok[start + tid];
      const int sl = sorted_slot[start + tid];
      s_tok[tid] = tk;
      s_slot[tid] = sl;
      s_wt[tid] = top_weights[(int64_t)tk * topk + sl];
    } else {
      s_tok[tid] = -1;
      s_slot[tid] = 0;
      s_wt[tid] = 0.0f;
    }
  }
  __syncthreads();

  float c00 = 0.f, c01 = 0.f, c02 = 0.f, c03 = 0.f;
  float c04 = 0.f, c05 = 0.f, c06 = 0.f, c07 = 0.f;
  float c10 = 0.f, c11 = 0.f, c12 = 0.f, c13 = 0.f;
  float c14 = 0.f, c15 = 0.f, c16 = 0.f, c17 = 0.f;

  const int n_blocks = K >> 5;
  const int64_t e_base_c = ((int64_t)e * N + n_block) * (K >> 1);
  const int64_t e_base_s = ((int64_t)e * N + n_block) * n_blocks;
  const int ld_m = tid >> 2;
  const int ld_k8 = (tid & 3) * 8;
  const int ld_tok = s_tok[ld_m];
  const int64_t ld_base = (ld_tok >= 0) ? ((int64_t)ld_tok * topk + s_slot[ld_m]) * K : 0;
  const int m_base = wm * 32;
  const int nw0 = wn * 16 + gid;
  const int nw1 = nw0 + 8;

  for (int blk = 0; blk < n_blocks; ++blk) {
    const int k0 = blk * 32;
    if (ld_tok >= 0) {
      *reinterpret_cast<uint4*>(&sX[ld_m][ld_k8]) =
          __ldg(reinterpret_cast<const uint4*>(inter + ld_base + k0 + ld_k8));
    } else {
      *reinterpret_cast<uint4*>(&sX[ld_m][ld_k8]) = make_uint4(0, 0, 0, 0);
    }
    if (tid < 256) {
      const int wr = tid >> 2;
      const int w4 = (tid & 3) * 4;
      *reinterpret_cast<uint32_t*>(&sW[wr][w4]) =
          __ldg(reinterpret_cast<const uint32_t*>(w2_codes + e_base_c + (int64_t)wr * (K >> 1) + blk * 16 + w4));
      if (w4 == 0) sS[wr] = ml5_e8m0_to_bf16x2(__ldg(w2_scales + e_base_s + (int64_t)wr * n_blocks + blk));
    }
    __syncthreads();

    if (m_base < nb) {
      const __nv_bfloat162 sc0 = sS[nw0], sc1 = sS[nw1];
      const uint32_t b0_0 = ml5_fp4x2_scaled_bf16(sW[nw0][tg], sc0);
      const uint32_t b0_1 = ml5_fp4x2_scaled_bf16(sW[nw0][4 + tg], sc0);
      const uint32_t b1_0 = ml5_fp4x2_scaled_bf16(sW[nw1][tg], sc1);
      const uint32_t b1_1 = ml5_fp4x2_scaled_bf16(sW[nw1][4 + tg], sc1);
      const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid][tg * 2]);
      const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid + 8][tg * 2]);
      const uint32_t a0_2 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid][8 + tg * 2]);
      const uint32_t a0_3 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid + 8][8 + tg * 2]);
      ml5_mma_m16n8k16_bf16(c00, c01, c02, c03, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1);
      ml5_mma_m16n8k16_bf16(c04, c05, c06, c07, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1);
      const bool has1 = (m_base + 16 < nb);
      if (has1) {
        const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 16 + gid][tg * 2]);
        const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 24 + gid][tg * 2]);
        const uint32_t a1_2 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 16 + gid][8 + tg * 2]);
        const uint32_t a1_3 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 24 + gid][8 + tg * 2]);
        ml5_mma_m16n8k16_bf16(c10, c11, c12, c13, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1);
        ml5_mma_m16n8k16_bf16(c14, c15, c16, c17, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1);
      }
      const uint32_t b0_2 = ml5_fp4x2_scaled_bf16(sW[nw0][8 + tg], sc0);
      const uint32_t b0_3 = ml5_fp4x2_scaled_bf16(sW[nw0][12 + tg], sc0);
      const uint32_t b1_2 = ml5_fp4x2_scaled_bf16(sW[nw1][8 + tg], sc1);
      const uint32_t b1_3 = ml5_fp4x2_scaled_bf16(sW[nw1][12 + tg], sc1);
      const uint32_t a0_4 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid][16 + tg * 2]);
      const uint32_t a0_5 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid + 8][16 + tg * 2]);
      const uint32_t a0_6 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid][24 + tg * 2]);
      const uint32_t a0_7 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid + 8][24 + tg * 2]);
      ml5_mma_m16n8k16_bf16(c00, c01, c02, c03, a0_4, a0_5, a0_6, a0_7, b0_2, b0_3);
      ml5_mma_m16n8k16_bf16(c04, c05, c06, c07, a0_4, a0_5, a0_6, a0_7, b1_2, b1_3);
      if (has1) {
        const uint32_t a1_4 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 16 + gid][16 + tg * 2]);
        const uint32_t a1_5 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 24 + gid][16 + tg * 2]);
        const uint32_t a1_6 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 16 + gid][24 + tg * 2]);
        const uint32_t a1_7 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 24 + gid][24 + tg * 2]);
        ml5_mma_m16n8k16_bf16(c10, c11, c12, c13, a1_4, a1_5, a1_6, a1_7, b0_2, b0_3);
        ml5_mma_m16n8k16_bf16(c14, c15, c16, c17, a1_4, a1_5, a1_6, a1_7, b1_2, b1_3);
      }
    }
    __syncthreads();
  }

  const int n0 = n_block + wn * 16 + tg * 2;
  const int n1 = n0 + 8;
  const int m0 = m_base + gid, m1 = m0 + 8, m2 = m0 + 16, m3 = m0 + 24;
  if (m0 < nb) {
    const float w = s_wt[m0];
    float* dst = out_f32 + (int64_t)s_tok[m0] * N;
    atomicAdd(&dst[n0], w * c00); atomicAdd(&dst[n0 + 1], w * c01);
    atomicAdd(&dst[n1], w * c04); atomicAdd(&dst[n1 + 1], w * c05);
  }
  if (m1 < nb) {
    const float w = s_wt[m1];
    float* dst = out_f32 + (int64_t)s_tok[m1] * N;
    atomicAdd(&dst[n0], w * c02); atomicAdd(&dst[n0 + 1], w * c03);
    atomicAdd(&dst[n1], w * c06); atomicAdd(&dst[n1 + 1], w * c07);
  }
  if (m2 < nb) {
    const float w = s_wt[m2];
    float* dst = out_f32 + (int64_t)s_tok[m2] * N;
    atomicAdd(&dst[n0], w * c10); atomicAdd(&dst[n0 + 1], w * c11);
    atomicAdd(&dst[n1], w * c14); atomicAdd(&dst[n1 + 1], w * c15);
  }
  if (m3 < nb) {
    const float w = s_wt[m3];
    float* dst = out_f32 + (int64_t)s_tok[m3] * N;
    atomicAdd(&dst[n0], w * c12); atomicAdd(&dst[n0 + 1], w * c13);
    atomicAdd(&dst[n1], w * c16); atomicAdd(&dst[n1 + 1], w * c17);
  }
}

// Parallel 2D conv1d + SiLU for prefill (grid=((C+255)/256, (M+7)/8, 1), block=256): 10x faster than serial!
__global__ void tf_ml5_gdp_conv1d_silu_prefill(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ states_pool,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids,
    int M, int C) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int t0 = blockIdx.y * 8;
  if (c >= C || t0 >= M) return;
  const int sl = slot_ids[0];
  const __nv_bfloat16* st = states_pool + ((int64_t)sl * C + c) * 3;
  const __nv_bfloat16* wc = w + (int64_t)c * 4;
  const float w0 = __bfloat162float(__ldg(wc + 0));
  const float w1 = __bfloat162float(__ldg(wc + 1));
  const float w2 = __bfloat162float(__ldg(wc + 2));
  const float w3 = __bfloat162float(__ldg(wc + 3));

  auto load_x = [&](int t) -> float {
    if (t < 0) return __bfloat162float(__ldg(st + (t + 3)));
    return __bfloat162float(__ldg(X + (int64_t)t * C + c));
  };
  float s0 = load_x(t0 - 3);
  float s1 = load_x(t0 - 2);
  float s2 = load_x(t0 - 1);
  const int t_end = (t0 + 8 < M) ? (t0 + 8) : M;
  for (int t = t0; t < t_end; ++t) {
    const float cur = __bfloat162float(__ldg(X + (int64_t)t * C + c));
    out[(int64_t)t * C + c] = __float2bfloat16(silu_f32(s0 * w0 + s1 * w1 + s2 * w2 + cur * w3));
    s0 = s1; s1 = s2; s2 = cur;
  }
}

// Updates conv1d shift-register state after parallel prefill (saves last 3 tokens of X[0..M-1]).
__global__ void tf_ml5_gdp_conv1d_save_state(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ states_pool,
    const int32_t* __restrict__ slot_ids,
    int M, int C) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int sl = slot_ids[0];
  __nv_bfloat16* st = states_pool + ((int64_t)sl * C + c) * 3;
  const __nv_bfloat16 old0 = st[0], old1 = st[1], old2 = st[2];
  auto get_x = [&](int t) -> __nv_bfloat16 {
    if (t >= 0) return X[(int64_t)t * C + c];
    if (t == -1) return old2;
    if (t == -2) return old1;
    return old0;
  };
  const __nv_bfloat16 n0 = get_x(M - 3);
  const __nv_bfloat16 n1 = get_x(M - 2);
  const __nv_bfloat16 n2 = get_x(M - 1);
  st[0] = n0; st[1] = n1; st[2] = n2;
}

// Fast 48-block (2 blocks/head, 256t) BT=8 smem-tiled + ILP-interleaved GDP prefill recurrence!
__global__ void __launch_bounds__(256) tf_ml5_gdp_prefill_recur(
    float* __restrict__ s_pool,
    const __nv_bfloat16* __restrict__ Q_c,
    const __nv_bfloat16* __restrict__ K_c,
    const __nv_bfloat16* __restrict__ V_c,
    const float* __restrict__ G_in,
    const __nv_bfloat16* __restrict__ Beta_in,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids, int M, int n_heads) {
  constexpr int DK = 128;
  constexpr int DV = 64;
  constexpr int HH = 3;
  constexpr int BT = 8;
  const int hd = blockIdx.x >> 1;
  const int half = blockIdx.x & 1;
  if (hd >= n_heads) return;
  const int sl = slot_ids[0];

  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int dv_base = half * 32 + warp * 4;

  __shared__ float qs[BT][DK];
  __shared__ float ks[BT][HH][DK];
  __shared__ float vs[BT][HH][32];
  __shared__ float s_beta[BT][HH];
  __shared__ float s_decay[BT];

  const int64_t s_base = ((int64_t)sl * n_heads + hd) * DV * DK;
  float s[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      s[j][i] = s_pool[s_base + (int64_t)(dv_base + j) * DK + lane * 4 + i];
    }

  const int q_dim = n_heads * DK;
  const int k_dim = n_heads * HH * DK;
  const int v_dim = n_heads * HH * DV;
  const int o_dim = n_heads * DV;

  for (int t0 = 0; t0 < M; t0 += BT) {
    const int nt = (M - t0 < BT) ? (M - t0) : BT;
    // All 8 warps cooperatively load + L2-norm BT=8 tokens of Q & K (1 warp per token!) + V/decay/beta!
    if (warp < nt) {
      const int step = t0 + warp;
      // Load & L2-norm Q[step]
      {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(Q_c + (int64_t)step * q_dim + hd * DK) + lane);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(p2[0]), f1 = __bfloat1622float2(p2[1]);
        float ss = warp_reduce_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
        float inv = __shfl_sync(0xffffffffu, rsqrtf(ss + 1e-6f) * rsqrtf((float)DK), 0);
        qs[warp][lane * 4 + 0] = f0.x * inv; qs[warp][lane * 4 + 1] = f0.y * inv;
        qs[warp][lane * 4 + 2] = f1.x * inv; qs[warp][lane * 4 + 3] = f1.y * inv;
      }
      // Load & L2-norm K[step][0..2] + load V[step][0..2]
#pragma unroll
      for (int h = 0; h < HH; ++h) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(K_c + (int64_t)step * k_dim + (hd * HH + h) * DK) + lane);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(p2[0]), f1 = __bfloat1622float2(p2[1]);
        float ss = warp_reduce_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
        float inv = __shfl_sync(0xffffffffu, rsqrtf(ss + 1e-6f), 0);
        ks[warp][h][lane * 4 + 0] = f0.x * inv; ks[warp][h][lane * 4 + 1] = f0.y * inv;
        ks[warp][h][lane * 4 + 2] = f1.x * inv; ks[warp][h][lane * 4 + 3] = f1.y * inv;
        vs[warp][h][lane] = __bfloat162float(__ldg(V_c + (int64_t)step * v_dim + (hd * HH + h) * DV + half * 32 + lane));
      }
      if (lane == 0) {
        s_decay[warp] = expf(G_in[(int64_t)step * n_heads + hd]);
#pragma unroll
        for (int h = 0; h < HH; ++h) {
          s_beta[warp][h] = sigmoid_f32(__bfloat162float(Beta_in[((int64_t)step * n_heads + hd) * HH + h]));
        }
      }
    }
    __syncthreads();

    // Run BT=8 steps back-to-back with ZERO barriers and 4-row ILP-interleaved reductions!
    for (int bi = 0; bi < nt; ++bi) {
      const float dec = s_decay[bi];
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[j][i] *= dec;

#pragma unroll
      for (int h = 0; h < HH; ++h) {
        const float bh = s_beta[bi][h];
        const float k0 = ks[bi][h][lane * 4 + 0], k1 = ks[bi][h][lane * 4 + 1];
        const float k2 = ks[bi][h][lane * 4 + 2], k3 = ks[bi][h][lane * 4 + 3];
        float p0 = s[0][0] * k0 + s[0][1] * k1 + s[0][2] * k2 + s[0][3] * k3;
        float p1 = s[1][0] * k0 + s[1][1] * k1 + s[1][2] * k2 + s[1][3] * k3;
        float p2 = s[2][0] * k0 + s[2][1] * k1 + s[2][2] * k2 + s[2][3] * k3;
        float p3 = s[3][0] * k0 + s[3][1] * k1 + s[3][2] * k2 + s[3][3] * k3;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          p0 += __shfl_down_sync(0xffffffffu, p0, off);
          p1 += __shfl_down_sync(0xffffffffu, p1, off);
          p2 += __shfl_down_sync(0xffffffffu, p2, off);
          p3 += __shfl_down_sync(0xffffffffu, p3, off);
        }
        const float d0 = __shfl_sync(0xffffffffu, bh * (vs[bi][h][warp * 4 + 0] - p0), 0);
        const float d1 = __shfl_sync(0xffffffffu, bh * (vs[bi][h][warp * 4 + 1] - p1), 0);
        const float d2 = __shfl_sync(0xffffffffu, bh * (vs[bi][h][warp * 4 + 2] - p2), 0);
        const float d3 = __shfl_sync(0xffffffffu, bh * (vs[bi][h][warp * 4 + 3] - p3), 0);
        s[0][0] = fmaf(d0, k0, s[0][0]); s[0][1] = fmaf(d0, k1, s[0][1]); s[0][2] = fmaf(d0, k2, s[0][2]); s[0][3] = fmaf(d0, k3, s[0][3]);
        s[1][0] = fmaf(d1, k0, s[1][0]); s[1][1] = fmaf(d1, k1, s[1][1]); s[1][2] = fmaf(d1, k2, s[1][2]); s[1][3] = fmaf(d1, k3, s[1][3]);
        s[2][0] = fmaf(d2, k0, s[2][0]); s[2][1] = fmaf(d2, k1, s[2][1]); s[2][2] = fmaf(d2, k2, s[2][2]); s[2][3] = fmaf(d2, k3, s[2][3]);
        s[3][0] = fmaf(d3, k0, s[3][0]); s[3][1] = fmaf(d3, k1, s[3][1]); s[3][2] = fmaf(d3, k2, s[3][2]); s[3][3] = fmaf(d3, k3, s[3][3]);
      }

      const float q0 = qs[bi][lane * 4 + 0], q1 = qs[bi][lane * 4 + 1];
      const float q2 = qs[bi][lane * 4 + 2], q3 = qs[bi][lane * 4 + 3];
      float a0 = s[0][0] * q0 + s[0][1] * q1 + s[0][2] * q2 + s[0][3] * q3;
      float a1 = s[1][0] * q0 + s[1][1] * q1 + s[1][2] * q2 + s[1][3] * q3;
      float a2 = s[2][0] * q0 + s[2][1] * q1 + s[2][2] * q2 + s[2][3] * q3;
      float a3 = s[3][0] * q0 + s[3][1] * q1 + s[3][2] * q2 + s[3][3] * q3;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, off);
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
        a2 += __shfl_down_sync(0xffffffffu, a2, off);
        a3 += __shfl_down_sync(0xffffffffu, a3, off);
      }
      if (lane == 0) {
        __nv_bfloat16* dst = out + (int64_t)(t0 + bi) * o_dim + hd * DV + dv_base;
        dst[0] = __float2bfloat16(a0); dst[1] = __float2bfloat16(a1);
        dst[2] = __float2bfloat16(a2); dst[3] = __float2bfloat16(a3);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      s_pool[s_base + (int64_t)(dv_base + j) * DK + lane * 4 + i] = s[j][i];
    }
}

}  // extern "C"
