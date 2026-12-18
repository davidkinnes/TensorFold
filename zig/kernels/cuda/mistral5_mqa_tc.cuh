// Tensor Core (mma.sync.m16n8k16) Flash-MQA FP8 Sparse Attention prefill kernel (16 heads x head_dim 256).
#pragma once

extern "C" {

// 2-query, 16-head, head_dim-256 Flash-MQA with FP8 KV -> BF16 TC MMA (grid=(B+1)/2, block=128).
// A warp owns one query and one half of the 256 output dims; both warps of a query compute the same
// 16x16 score tile over all 256 dims, so their softmax state is identical. The caller must check 16 x 256.
__global__ void __launch_bounds__(128) tf_ml5_sparse_mqa_fp8_tc(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool,
    const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ vs_pool,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int B, int max_seq, int n_heads, int topk, float scale) {
  constexpr int BKV = 16;
  const int b0 = blockIdx.x * 2;
  if (b0 >= B) return;
  const int nb = (B - b0 < 2) ? (B - b0) : 2;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2; // 0..7
  const int tg = lane & 3;   // 0..3

  const int qi = warp >> 1;      // 0 or 1 (which query in the pair)
  const int d_half = warp & 1;   // 0: output dims 0..127, 1: dims 128..255
  const int b = b0 + qi;
  const bool active = (qi < nb);

  constexpr int HD = 256;
  constexpr int NH = 16;
  __shared__ __nv_bfloat16 smQ[2 * NH][HD];
  __shared__ __nv_bfloat16 smK[BKV][HD];
  __shared__ __nv_bfloat16 smVT[HD][BKV + 2];

  // Cooperatively load Q for b0 (rows 0..15) and b1 (rows 16..31) into smQ, 8 bf16 per load.
  for (int idx = tid; idx < nb * NH * (HD / 8); idx += 128) {
    const int row = idx >> 5;          // 0..31
    const int c8 = (idx & 31) * 8;     // 0..248 step 8
    const int qb = b0 + (row >> 4);
    const int qh = row & 15;
    *reinterpret_cast<uint4*>(&smQ[row][c8]) =
        __ldg(reinterpret_cast<const uint4*>(Q + ((int64_t)qb * n_heads + qh) * HD + c8));
  }
  __syncthreads();

  const int sl = slot_ids[b0];
  const int p_first = positions[b0];
  const int p_last = positions[b0 + nb - 1];
  const int seq_last = p_last + 1;
  const int start_min = (p_first + 1 <= topk) ? 0 : (p_first + 1 - topk);
  const int64_t sl_base = (int64_t)sl * max_seq;

  const int my_pos = active ? positions[b] : -1;
  const int my_lo = (my_pos + 1 <= topk) ? 0 : (my_pos + 1 - topk);
  const int my_hi = my_pos;

  // Output accumulators O[16 heads, 128 dims of this warp's half] = 16 N-tiles x 4 floats in registers.
  float o[16][4];
#pragma unroll
  for (int d = 0; d < 16; ++d) { o[d][0] = 0.f; o[d][1] = 0.f; o[d][2] = 0.f; o[d][3] = 0.f; }
  float m0 = -1e30f, m1 = -1e30f;
  float l0 = 0.0f, l1 = 0.0f;

  const int q_row0 = qi * NH + gid;
  const int q_row1 = q_row0 + 8;

  for (int t0 = start_min; t0 < seq_last; t0 += BKV) {
    const int nt = (seq_last - t0 < BKV) ? (seq_last - t0) : BKV;
    // Load nt x 256 FP8 K into smK[BKV][256] and FP8 V transposed into smVT[256][BKV+2].
    for (int idx = tid; idx < BKV * HD; idx += 128) {
      const int ti = idx >> 8;
      const int d = idx & (HD - 1);
      if (ti < nt) {
        const int64_t row = sl_base + t0 + ti;
        __nv_fp8_e4m3 qk; qk.__x = __ldg(k_pool + row * HD + d);
        __nv_fp8_e4m3 qv; qv.__x = __ldg(v_pool + row * HD + d);
        smK[ti][d] = __float2bfloat16((float)qk * __ldg(ks_pool + row));
        smVT[d][ti] = __float2bfloat16((float)qv * __ldg(vs_pool + row));
      } else {
        smK[ti][d] = __float2bfloat16(0.0f);
        smVT[d][ti] = __float2bfloat16(0.0f);
      }
    }
    __syncthreads();

    if (active) {
      // 1. S[16, 16] = Q[16, 256] @ K[16, 256]^T via 2 N-tiles x 16 K-steps of mma.sync.m16n8k16.
      float s[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
#pragma unroll 2
      for (int k0 = 0; k0 < HD; k0 += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smQ[q_row0][k0 + tg * 2]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smQ[q_row1][k0 + tg * 2]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smQ[q_row0][k0 + 8 + tg * 2]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smQ[q_row1][k0 + 8 + tg * 2]);
#pragma unroll
        for (int nt_i = 0; nt_i < 2; ++nt_i) {
          const int kr = nt_i * 8 + gid;
          const uint32_t b0_r = *reinterpret_cast<const uint32_t*>(&smK[kr][k0 + tg * 2]);
          const uint32_t b1_r = *reinterpret_cast<const uint32_t*>(&smK[kr][k0 + 8 + tg * 2]);
          ml5_mma_m16n8k16_bf16(s[nt_i][0], s[nt_i][1], s[nt_i][2], s[nt_i][3], a0, a1, a2, a3, b0_r, b1_r);
        }
      }

      // 2. Apply scale + causal/window mask and exact warp-group (4-lane) online softmax.
      float rmax0 = -1e30f, rmax1 = -1e30f;
#pragma unroll
      for (int nt_i = 0; nt_i < 2; ++nt_i) {
        const int kv0 = t0 + nt_i * 8 + tg * 2;
        const int kv1 = kv0 + 1;
        const bool ok0 = (kv0 < t0 + nt) && (kv0 >= my_lo) && (kv0 <= my_hi);
        const bool ok1 = (kv1 < t0 + nt) && (kv1 >= my_lo) && (kv1 <= my_hi);
        s[nt_i][0] = ok0 ? (s[nt_i][0] * scale) : -1e30f;
        s[nt_i][1] = ok1 ? (s[nt_i][1] * scale) : -1e30f;
        s[nt_i][2] = ok0 ? (s[nt_i][2] * scale) : -1e30f;
        s[nt_i][3] = ok1 ? (s[nt_i][3] * scale) : -1e30f;
        rmax0 = fmaxf(rmax0, fmaxf(s[nt_i][0], s[nt_i][1]));
        rmax1 = fmaxf(rmax1, fmaxf(s[nt_i][2], s[nt_i][3]));
      }
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

      const float m0_new = fmaxf(m0, rmax0);
      const float m1_new = fmaxf(m1, rmax1);
      const float alpha0 = (m0 > -1e29f) ? expf(m0 - m0_new) : 0.0f;
      const float alpha1 = (m1 > -1e29f) ? expf(m1 - m1_new) : 0.0f;
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        o[d][0] *= alpha0; o[d][1] *= alpha0;
        o[d][2] *= alpha1; o[d][3] *= alpha1;
      }

      const float p00 = (s[0][0] > -1e29f) ? expf(s[0][0] - m0_new) : 0.0f;
      const float p01 = (s[0][1] > -1e29f) ? expf(s[0][1] - m0_new) : 0.0f;
      const float p02 = (s[0][2] > -1e29f) ? expf(s[0][2] - m1_new) : 0.0f;
      const float p03 = (s[0][3] > -1e29f) ? expf(s[0][3] - m1_new) : 0.0f;
      const float p10 = (s[1][0] > -1e29f) ? expf(s[1][0] - m0_new) : 0.0f;
      const float p11 = (s[1][1] > -1e29f) ? expf(s[1][1] - m0_new) : 0.0f;
      const float p12 = (s[1][2] > -1e29f) ? expf(s[1][2] - m1_new) : 0.0f;
      const float p13 = (s[1][3] > -1e29f) ? expf(s[1][3] - m1_new) : 0.0f;

      float psum0 = p00 + p01 + p10 + p11;
      float psum1 = p02 + p03 + p12 + p13;
      psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1);
      psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2);
      psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1);
      psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2);
      l0 = l0 * alpha0 + psum0;
      l1 = l1 * alpha1 + psum1;
      m0 = m0_new;
      m1 = m1_new;

      const uint32_t pa0 = ml5_pack_bf16x2(p00, p01);
      const uint32_t pa1 = ml5_pack_bf16x2(p02, p03);
      const uint32_t pa2 = ml5_pack_bf16x2(p10, p11);
      const uint32_t pa3 = ml5_pack_bf16x2(p12, p13);

      // 3. O[16, 128] += P[16, 16] @ V[16, this half's 128 dims] via 16 N-tiles x 1 K-step of mma.sync.m16n8k16.
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        const int dr = d_half * 128 + d * 8 + gid;
        const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&smVT[dr][tg * 2]);
        const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&smVT[dr][8 + tg * 2]);
        ml5_mma_m16n8k16_bf16(o[d][0], o[d][1], o[d][2], o[d][3], pa0, pa1, pa2, pa3, vb0, vb1);
      }
    }
    __syncthreads();
  }

  if (active) {
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int h0 = gid;
    const int h1 = gid + 8;
    __nv_bfloat16* op0 = out + ((int64_t)b * n_heads + h0) * HD + d_half * 128;
    __nv_bfloat16* op1 = out + ((int64_t)b * n_heads + h1) * HD + d_half * 128;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      const int col = d * 8 + tg * 2;
      op0[col] = __float2bfloat16(o[d][0] * inv0);
      op0[col + 1] = __float2bfloat16(o[d][1] * inv0);
      op1[col] = __float2bfloat16(o[d][2] * inv1);
      op1[col + 1] = __float2bfloat16(o[d][3] * inv1);
    }
  }
}

}  // extern "C"
