// Flash-Next-inspired sm_121 fast kernels: fused GDP chain, N2 FP8 GEMM, fused LM-head argmax, MTP helpers.
#pragma once

extern "C" {

// Zero-spill FP8 E4M3 GEMM (BT<=16 rows per warp, reading W_fp8 once per 16 rows, decoding 4 bytes at a time).
__global__ void tf_ml5_fp8_gemm_n2(
    const uint8_t* __restrict__ W,
    const float* __restrict__ row_scales,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int B, int N, int K) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int b0 = blockIdx.y * 16;
  if (row >= N || b0 >= B) return;
  const int nb = (B - b0 < 16) ? (B - b0) : 16;

  const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
  const int k16 = K >> 4;
  float acc[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int i = lane; i < k16; i += 32) {
    const uint4 wv = __ldg(w_row + i);
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
    for (int bi = 0; bi < nb; ++bi) {
      const uint4* x_vec = reinterpret_cast<const uint4*>(X + (int64_t)(b0 + bi) * K);
      const uint4 xv0 = __ldg(x_vec + (i << 1));
      const uint4 xv1 = __ldg(x_vec + (i << 1) + 1);
      const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
      const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
      float a = acc[bi];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 xf = __bfloat1622float2(xp0[j]);
        __nv_fp8_e4m3 q0; q0.__x = wb[2 * j];
        __nv_fp8_e4m3 q1; q1.__x = wb[2 * j + 1];
        a = fmaf((float)q0, xf.x, a);
        a = fmaf((float)q1, xf.y, a);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 xf = __bfloat1622float2(xp1[j]);
        __nv_fp8_e4m3 q0; q0.__x = wb[8 + 2 * j];
        __nv_fp8_e4m3 q1; q1.__x = wb[8 + 2 * j + 1];
        a = fmaf((float)q0, xf.x, a);
        a = fmaf((float)q1, xf.y, a);
      }
      acc[bi] = a;
    }
  }
  const float sc = __ldg(row_scales + row);
  for (int bi = 0; bi < nb; ++bi) {
    float s = warp_reduce_sum(acc[bi]);
    if (lane == 0) Y[(int64_t)(b0 + bi) * N + row] = __float2bfloat16(s * sc);
  }
}

// Fused FP8 LM-head + partial argmax (BT<=16 rows per block, 256 parts, zero register spill).
__global__ void tf_ml5_fp8_lm_head_argmax_part(
    const uint8_t* __restrict__ W,
    const float* __restrict__ row_scales,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_ids,
    int B, int V, int K, int num_parts) {
  const int part = blockIdx.x;
  const int b0 = blockIdx.y * 16;
  if (part >= num_parts || b0 >= B) return;
  const int nb = (B - b0 < 16) ? (B - b0) : 16;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int rows_per_part = (V + num_parts - 1) / num_parts;
  const int r_lo = part * rows_per_part;
  const int r_hi = (r_lo + rows_per_part < V) ? (r_lo + rows_per_part) : V;
  const int k16 = K >> 4;

  float best_v[16];
  int32_t best_i[16];
#pragma unroll
  for (int bi = 0; bi < 16; ++bi) {
    best_v[bi] = -1e30f;
    best_i[bi] = 0;
  }

  for (int row = r_lo + warp_id; row < r_hi; row += 4) {
    const uint4* w_r = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
    float acc[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int i = lane; i < k16; i += 32) {
      const uint4 wv = __ldg(w_r + i);
      const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
      for (int bi = 0; bi < nb; ++bi) {
        const uint4* x_vec = reinterpret_cast<const uint4*>(X + (int64_t)(b0 + bi) * K);
        const uint4 xv0 = __ldg(x_vec + (i << 1));
        const uint4 xv1 = __ldg(x_vec + (i << 1) + 1);
        const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        float a = acc[bi];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 xf = __bfloat1622float2(xp0[j]);
          __nv_fp8_e4m3 q0; q0.__x = wb[2 * j];
          __nv_fp8_e4m3 q1; q1.__x = wb[2 * j + 1];
          a = fmaf((float)q0, xf.x, a);
          a = fmaf((float)q1, xf.y, a);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 xf = __bfloat1622float2(xp1[j]);
          __nv_fp8_e4m3 q0; q0.__x = wb[8 + 2 * j];
          __nv_fp8_e4m3 q1; q1.__x = wb[8 + 2 * j + 1];
          a = fmaf((float)q0, xf.x, a);
          a = fmaf((float)q1, xf.y, a);
        }
        acc[bi] = a;
      }
    }
    const float sc = __ldg(row_scales + row);
    for (int bi = 0; bi < nb; ++bi) {
      float v = __bfloat162float(__float2bfloat16(warp_reduce_sum(acc[bi]) * sc));
      if (lane == 0 && v > best_v[bi]) {
        best_v[bi] = v;
        best_i[bi] = row;
      }
    }
  }

  __shared__ float sw_v[16][4];
  __shared__ int32_t sw_i[16][4];
  if (lane == 0) {
    for (int bi = 0; bi < nb; ++bi) {
      sw_v[bi][warp_id] = best_v[bi];
      sw_i[bi][warp_id] = best_i[bi];
    }
  }
  __syncthreads();
  if (threadIdx.x < nb) {
    const int bi = threadIdx.x;
    float bv = sw_v[bi][0];
    int32_t bi_id = sw_i[bi][0];
    for (int w = 1; w < 4; ++w) {
      if (sw_v[bi][w] > bv) { bv = sw_v[bi][w]; bi_id = sw_i[bi][w]; }
    }
    part_vals[(int64_t)(b0 + bi) * num_parts + part] = bv;
    part_ids[(int64_t)(b0 + bi) * num_parts + part] = bi_id;
  }
}

// Finalizes partial LM-head argmax across num_parts (gridDim.x = B, blockDim.x = 256).
__global__ void tf_ml5_argmax_reduce(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_ids,
    int32_t* __restrict__ out_ids,
    int B, int num_parts) {
  const int b = blockIdx.x;
  if (b >= B) return;
  __shared__ float sv[256];
  __shared__ int32_t si[256];
  float bv = -1e30f;
  int32_t bi = 0;
  for (int p = threadIdx.x; p < num_parts; p += blockDim.x) {
    float v = part_vals[(int64_t)b * num_parts + p];
    if (v > bv) { bv = v; bi = part_ids[(int64_t)b * num_parts + p]; }
  }
  sv[threadIdx.x] = bv;
  si[threadIdx.x] = bi;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s && sv[threadIdx.x + s] > sv[threadIdx.x]) {
      sv[threadIdx.x] = sv[threadIdx.x + s];
      si[threadIdx.x] = si[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) out_ids[b] = si[0];
}

// Fused register-resident GDP chain (512t/head, conv1d+SiLU, L2-norm, 3-HH regs, Gated RMSNorm, snaps).
__global__ void __launch_bounds__(512) tf_ml5_gdp_chain_fused(
    float* __restrict__ s_pool,
    __nv_bfloat16* __restrict__ q_conv_pool,
    __nv_bfloat16* __restrict__ k_conv_pool,
    __nv_bfloat16* __restrict__ v_conv_pool,
    float* __restrict__ s_snaps,
    __nv_bfloat16* __restrict__ q_conv_snaps,
    __nv_bfloat16* __restrict__ k_conv_snaps,
    __nv_bfloat16* __restrict__ v_conv_snaps,
    const __nv_bfloat16* __restrict__ Q_in,
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    const __nv_bfloat16* __restrict__ Gate_in,
    const __nv_bfloat16* __restrict__ Decay_in,
    const __nv_bfloat16* __restrict__ Beta_in,
    const __nv_bfloat16* __restrict__ q_cw,
    const __nv_bfloat16* __restrict__ k_cw,
    const __nv_bfloat16* __restrict__ v_cw,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ o_norm_w,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids,
    int n_seqs, int steps_per_seq, int n_heads, float eps) {
  constexpr int DK = 128;
  constexpr int DV = 64;
  constexpr int HH = 3;
  const int hd = blockIdx.x;
  const int seq = blockIdx.y;
  if (hd >= n_heads || seq >= n_seqs) return;

  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int sl = slot_ids[seq];

  __shared__ float qs[DK];
  __shared__ float ks[HH * DK];
  __shared__ float vs[HH * DV];
  __shared__ float ys[DV];
  __shared__ float s_beta[HH];
  __shared__ float s_decay;
  __shared__ float s_inv_rms;

  // Load S[DV, DK] into per-thread registers s[4][4] once!
  const int64_t s_base = ((int64_t)sl * n_heads + hd) * DV * DK;
  float s[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      s[j][i] = s_pool[s_base + (int64_t)(warp * 4 + j) * DK + lane * 4 + i];
    }
  }

  const int q_dim = n_heads * DK;
  const int k_dim = n_heads * HH * DK;
  const int v_dim = n_heads * HH * DV;
  const int o_dim = n_heads * DV;

  // Keep conv1d shift-register state in per-thread registers across steps_per_seq!
  float qc0 = 0.f, qc1 = 0.f, qc2 = 0.f, qw0 = 0.f, qw1 = 0.f, qw2 = 0.f, qw3 = 0.f;
  float kc0 = 0.f, kc1 = 0.f, kc2 = 0.f, kw0 = 0.f, kw1 = 0.f, kw2 = 0.f, kw3 = 0.f;
  float vc0 = 0.f, vc1 = 0.f, vc2 = 0.f, vw0 = 0.f, vw1 = 0.f, vw2 = 0.f, vw3 = 0.f;
  const int q_ch = (t < DK) ? (hd * DK + t) : -1;
  const int k_ch = (t < HH * DK) ? (hd * HH * DK + t) : -1;
  const int v_ch = (t < HH * DV) ? (hd * HH * DV + t) : -1;

  if (q_ch >= 0) {
    const __nv_bfloat16* st = q_conv_pool + ((int64_t)sl * q_dim + q_ch) * 3;
    const __nv_bfloat16* cw = q_cw + (int64_t)q_ch * 4;
    qc0 = __bfloat162float(st[0]); qc1 = __bfloat162float(st[1]); qc2 = __bfloat162float(st[2]);
    qw0 = __bfloat162float(cw[0]); qw1 = __bfloat162float(cw[1]); qw2 = __bfloat162float(cw[2]); qw3 = __bfloat162float(cw[3]);
  }
  if (k_ch >= 0) {
    const __nv_bfloat16* st = k_conv_pool + ((int64_t)sl * k_dim + k_ch) * 3;
    const __nv_bfloat16* cw = k_cw + (int64_t)k_ch * 4;
    kc0 = __bfloat162float(st[0]); kc1 = __bfloat162float(st[1]); kc2 = __bfloat162float(st[2]);
    kw0 = __bfloat162float(cw[0]); kw1 = __bfloat162float(cw[1]); kw2 = __bfloat162float(cw[2]); kw3 = __bfloat162float(cw[3]);
  }
  if (v_ch >= 0) {
    const __nv_bfloat16* st = v_conv_pool + ((int64_t)sl * v_dim + v_ch) * 3;
    const __nv_bfloat16* cw = v_cw + (int64_t)v_ch * 4;
    vc0 = __bfloat162float(st[0]); vc1 = __bfloat162float(st[1]); vc2 = __bfloat162float(st[2]);
    vw0 = __bfloat162float(cw[0]); vw1 = __bfloat162float(cw[1]); vw2 = __bfloat162float(cw[2]); vw3 = __bfloat162float(cw[3]);
  }

  for (int step = 0; step < steps_per_seq; ++step) {
    const int row = seq * steps_per_seq + step;

    // 1. Conv1d + SiLU into shared memory.
    if (q_ch >= 0) {
      const float cur = __bfloat162float(Q_in[(int64_t)row * q_dim + q_ch]);
      qs[t] = silu_f32(qc0 * qw0 + qc1 * qw1 + qc2 * qw2 + cur * qw3);
      qc0 = qc1; qc1 = qc2; qc2 = cur;
    }
    if (k_ch >= 0) {
      const float cur = __bfloat162float(K_in[(int64_t)row * k_dim + k_ch]);
      ks[t] = silu_f32(kc0 * kw0 + kc1 * kw1 + kc2 * kw2 + cur * kw3);
      kc0 = kc1; kc1 = kc2; kc2 = cur;
    }
    if (v_ch >= 0) {
      const float cur = __bfloat162float(V_in[(int64_t)row * v_dim + v_ch]);
      vs[t] = silu_f32(vc0 * vw0 + vc1 * vw1 + vc2 * vw2 + cur * vw3);
      vc0 = vc1; vc1 = vc2; vc2 = cur;
    }
    if (t == 0) {
      const float dx = __bfloat162float(Decay_in[(int64_t)row * n_heads + hd]) + __bfloat162float(dt_bias[hd]);
      const float sp = (dx <= 20.0f) ? logf(1.0f + expf(dx)) : dx;
      s_decay = expf(-expf(__bfloat162float(a_log[hd])) * sp);
      for (int h = 0; h < HH; ++h) {
        s_beta[h] = sigmoid_f32(__bfloat162float(Beta_in[((int64_t)row * n_heads + hd) * HH + h]));
      }
    }
    __syncthreads();

    // 2. L2-norm Q (with 1/sqrt(DK)) and K[0..2] in parallel across warps 0..3.
    if (warp < 4) {
      float* vec = (warp == 0) ? qs : (ks + (warp - 1) * DK);
      float v4[4], ss = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v4[i] = vec[lane * 4 + i];
        ss = fmaf(v4[i], v4[i], ss);
      }
      ss = warp_reduce_sum(ss);
      float inv = rsqrtf(ss + 1e-6f);
      if (warp == 0) inv *= rsqrtf((float)DK);
      inv = __shfl_sync(0xffffffffu, inv, 0);
#pragma unroll
      for (int i = 0; i < 4; ++i) vec[lane * 4 + i] = v4[i] * inv;
    }
    __syncthreads();

    // 3. Apply decay once + 3 sequential Householder updates 100% in registers!
    const float dec = s_decay;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int i = 0; i < 4; ++i) s[j][i] *= dec;

    for (int h = 0; h < HH; ++h) {
      const float bh = s_beta[h];
      float kk[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) kk[i] = ks[h * DK + lane * 4 + i];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float pred = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) pred = fmaf(s[j][i], kk[i], pred);
        pred = warp_reduce_sum(pred);
        float delta = bh * (vs[h * DV + warp * 4 + j] - pred);
        delta = __shfl_sync(0xffffffffu, delta, 0);
#pragma unroll
        for (int i = 0; i < 4; ++i) s[j][i] = fmaf(delta, kk[i], s[j][i]);
      }
    }

    // 4. Readout with Q + Gated RMSNorm (norm_before_gate=False, silu(gate)).
    float qq[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) qq[i] = qs[lane * 4 + i];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float acc = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) acc = fmaf(s[j][i], qq[i], acc);
      acc = warp_reduce_sum(acc);
      if (lane == 0) {
        const int dv_i = warp * 4 + j;
        const float gv = __bfloat162float(Gate_in[(int64_t)row * o_dim + hd * DV + dv_i]);
        ys[dv_i] = __bfloat162float(__float2bfloat16(acc)) * silu_f32(gv);
      }
    }
    __syncthreads();

    if (warp == 0) {
      float ss = 0.0f;
      const float y0 = ys[lane];
      const float y1 = ys[lane + 32];
      ss = warp_reduce_sum(y0 * y0 + y1 * y1);
      if (lane == 0) s_inv_rms = rsqrtf(ss / (float)DV + eps);
    }
    __syncthreads();

    if (t < DV) {
      const float wv = __bfloat162float(o_norm_w[hd * DV + t]);
      out[(int64_t)row * o_dim + hd * DV + t] = __float2bfloat16(ys[t] * s_inv_rms * wv);
    }

    // 5. Optional snapshot for MTP verify rollback.
    if (s_snaps != nullptr) {
      const int64_t snap_s_base = (((int64_t)seq * steps_per_seq + step) * n_heads + hd) * DV * DK;
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          s_snaps[snap_s_base + (int64_t)(warp * 4 + j) * DK + lane * 4 + i] = s[j][i];
        }
      if (q_ch >= 0) {
        __nv_bfloat16* ds = q_conv_snaps + (((int64_t)seq * steps_per_seq + step) * q_dim + q_ch) * 3;
        ds[0] = __float2bfloat16(qc0); ds[1] = __float2bfloat16(qc1); ds[2] = __float2bfloat16(qc2);
      }
      if (k_ch >= 0) {
        __nv_bfloat16* ds = k_conv_snaps + (((int64_t)seq * steps_per_seq + step) * k_dim + k_ch) * 3;
        ds[0] = __float2bfloat16(kc0); ds[1] = __float2bfloat16(kc1); ds[2] = __float2bfloat16(kc2);
      }
      if (v_ch >= 0) {
        __nv_bfloat16* ds = v_conv_snaps + (((int64_t)seq * steps_per_seq + step) * v_dim + v_ch) * 3;
        ds[0] = __float2bfloat16(vc0); ds[1] = __float2bfloat16(vc1); ds[2] = __float2bfloat16(vc2);
      }
    }
    __syncthreads();
  }

  // Write final S and conv states back to global pool once.
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      s_pool[s_base + (int64_t)(warp * 4 + j) * DK + lane * 4 + i] = s[j][i];
    }
  if (q_ch >= 0) {
    __nv_bfloat16* st = q_conv_pool + ((int64_t)sl * q_dim + q_ch) * 3;
    st[0] = __float2bfloat16(qc0); st[1] = __float2bfloat16(qc1); st[2] = __float2bfloat16(qc2);
  }
  if (k_ch >= 0) {
    __nv_bfloat16* st = k_conv_pool + ((int64_t)sl * k_dim + k_ch) * 3;
    st[0] = __float2bfloat16(kc0); st[1] = __float2bfloat16(kc1); st[2] = __float2bfloat16(kc2);
  }
  if (v_ch >= 0) {
    __nv_bfloat16* st = v_conv_pool + ((int64_t)sl * v_dim + v_ch) * 3;
    st[0] = __float2bfloat16(vc0); st[1] = __float2bfloat16(vc1); st[2] = __float2bfloat16(vc2);
  }
}

// MTP input prep: concat(rms_norm(emb[tid], norm_e), rms_norm(h, norm_h)) -> out[B, 2*dim].
__global__ void tf_ml5_mtp_prep_input(
    const __nv_bfloat16* __restrict__ tok_emb,
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ norm_e,
    const __nv_bfloat16* __restrict__ norm_h,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ token_ids,
    int B, int dim, float eps) {
  const int b = blockIdx.x;
  if (b >= B) return;
  extern __shared__ float smem[];
  float* re = smem;
  float* rh = smem + blockDim.x;
  const __nv_bfloat16* emb = tok_emb + (int64_t)token_ids[b] * dim;
  const __nv_bfloat16* hr = h_in + (int64_t)b * dim;
  float se = 0.0f, sh = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    float ev = __bfloat162float(emb[c]);
    float hv = __bfloat162float(hr[c]);
    se += ev * ev;
    sh += hv * hv;
  }
  re[threadIdx.x] = se;
  rh[threadIdx.x] = sh;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      re[threadIdx.x] += re[threadIdx.x + s];
      rh[threadIdx.x] += rh[threadIdx.x + s];
    }
    __syncthreads();
  }
  const float inv_e = rsqrtf(re[0] / (float)dim + eps);
  const float inv_h = rsqrtf(rh[0] / (float)dim + eps);
  __nv_bfloat16* dst = out + (int64_t)b * (2 * dim);
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    dst[c] = __float2bfloat16(__bfloat162float(emb[c]) * inv_e * __bfloat162float(norm_e[c]));
    dst[dim + c] = __float2bfloat16(__bfloat162float(hr[c]) * inv_h * __bfloat162float(norm_h[c]));
  }
}

// Fused residual add + RMSNorm (for MTP single-stream residual): res += x; out = rms_norm(res, w).
__global__ void tf_ml5_add_rms_norm(
    __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int B, int dim, float eps) {
  const int b = blockIdx.x;
  if (b >= B) return;
  extern __shared__ float red[];
  __nv_bfloat16* rr = res + (int64_t)b * dim;
  const __nv_bfloat16* xr = x + (int64_t)b * dim;
  __nv_bfloat16* dst = out + (int64_t)b * dim;
  float ss = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    float v = __bfloat162float(rr[c]) + __bfloat162float(xr[c]);
    __nv_bfloat16 bv = __float2bfloat16(v);
    rr[c] = bv;
    float fv = __bfloat162float(bv);
    ss += fv * fv;
  }
  red[threadIdx.x] = ss;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  const float inv = rsqrtf(red[0] / (float)dim + eps);
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    dst[c] = __float2bfloat16(__bfloat162float(rr[c]) * inv * __bfloat162float(w[c]));
  }
}

// Restores GDP state + conv pools for a slot from snapshot index `accept_idx` (0..steps-1) after MTP verify.
__global__ void tf_ml5_gdp_rollback_snap(
    float* __restrict__ s_pool,
    __nv_bfloat16* __restrict__ q_conv_pool,
    __nv_bfloat16* __restrict__ k_conv_pool,
    __nv_bfloat16* __restrict__ v_conv_pool,
    const float* __restrict__ s_snaps,
    const __nv_bfloat16* __restrict__ q_conv_snaps,
    const __nv_bfloat16* __restrict__ k_conv_snaps,
    const __nv_bfloat16* __restrict__ v_conv_snaps,
    int sl, int seq, int accept_idx, int steps_per_seq, int n_heads) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t s_elems = (int64_t)n_heads * 64 * 128;
  const int64_t snap_slot = (int64_t)seq * steps_per_seq + accept_idx;
  if (idx < s_elems) {
    s_pool[(int64_t)sl * s_elems + idx] = s_snaps[snap_slot * s_elems + idx];
  }
  const int64_t q_elems = (int64_t)n_heads * 128 * 3;
  const int64_t k_elems = (int64_t)n_heads * 3 * 128 * 3;
  const int64_t v_elems = (int64_t)n_heads * 3 * 64 * 3;
  if (idx < q_elems) q_conv_pool[(int64_t)sl * q_elems + idx] = q_conv_snaps[snap_slot * q_elems + idx];
  if (idx < k_elems) k_conv_pool[(int64_t)sl * k_elems + idx] = k_conv_snaps[snap_slot * k_elems + idx];
  if (idx < v_elems) v_conv_pool[(int64_t)sl * v_elems + idx] = v_conv_snaps[snap_slot * v_elems + idx];
}

// Packs (cur_tids[S], drafts[0..2][S]) into verify_tids[S*4] and shifts mtp_pos by +1 on GPU (zero CPU sync).
__global__ void tf_ml5_mtp_advance_step(
    const int32_t* __restrict__ draft_out,
    int32_t* __restrict__ mtp_tids,
    int32_t* __restrict__ mtp_pos,
    int32_t* __restrict__ verify_tids,
    int32_t* __restrict__ all_drafts,
    int S, int step_idx) {
  const int i = threadIdx.x;
  if (i >= S) return;
  const int32_t tok = draft_out[i];
  mtp_tids[i] = tok;
  mtp_pos[i] += 1;
  verify_tids[i * 4 + 1 + step_idx] = tok;
  all_drafts[step_idx * S + i] = tok;
}

}  // extern "C"
