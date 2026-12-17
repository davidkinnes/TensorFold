// Mistral 5 batched M=B decode and chunked prefill CUDA kernels for sm_121.
#pragma once

extern "C" {

// Batched embedding lookup: d_token_ids[B] -> streams[B, num_res, dim] (f32).
__global__ void tf_ml5_embed_init_batch(
    const __nv_bfloat16* __restrict__ tok_emb,
    float* __restrict__ streams,
    const int32_t* __restrict__ d_token_ids,
    int B, int num_res, int dim) {
  const int b = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B || c >= dim) return;
  const int tid = d_token_ids[b];
  const float v = __bfloat162float(tok_emb[(int64_t)tid * dim + c]);
  float* dst = streams + (int64_t)b * num_res * dim + c;
  for (int r = 0; r < num_res; ++r) dst[(int64_t)r * dim] = v;
}

// Batched FP8 E4M3 GEMM (tile BT<=8 rows of X per warp, reading W_fp8 once per tile).
__global__ void tf_ml5_fp8_gemm_batch(
    const uint8_t* __restrict__ W,
    const float* __restrict__ row_scales,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int B, int N, int K) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int b0 = blockIdx.y * 8;
  if (row >= N || b0 >= B) return;
  const int nb = (B - b0 < 8) ? (B - b0) : 8;

  const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
  const int k16 = K >> 4;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int i = lane; i < k16; i += 32) {
    const uint4 wv = __ldg(w_row + i);
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
    float wf[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      __nv_fp8_e4m3 q;
      q.__x = wb[j];
      wf[j] = (float)q;
    }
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
        a = fmaf(wf[2 * j], xf.x, a);
        a = fmaf(wf[2 * j + 1], xf.y, a);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 xf = __bfloat1622float2(xp1[j]);
        a = fmaf(wf[8 + 2 * j], xf.x, a);
        a = fmaf(wf[8 + 2 * j + 1], xf.y, a);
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

// Batched BF16 GEMM (tile BT<=8 rows of X per warp) writing BF16 output.
__global__ void tf_ml5_bf16_gemm_batch(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int B, int N, int K) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int b0 = blockIdx.y * 8;
  if (row >= N || b0 >= B) return;
  const int nb = (B - b0 < 8) ? (B - b0) : 8;

  const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
  const int k8 = K >> 3;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int i = lane; i < k8; i += 32) {
    const uint4 wv = __ldg(w_row + i);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 wf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);
    for (int bi = 0; bi < nb; ++bi) {
      const uint4* x_vec = reinterpret_cast<const uint4*>(X + (int64_t)(b0 + bi) * K);
      const uint4 xv = __ldg(x_vec + i);
      const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
      float a = acc[bi];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 xf = __bfloat1622float2(xp[j]);
        a = fmaf(wf[j].x, xf.x, a);
        a = fmaf(wf[j].y, xf.y, a);
      }
      acc[bi] = a;
    }
  }
  for (int bi = 0; bi < nb; ++bi) {
    float s = warp_reduce_sum(acc[bi]);
    if (lane == 0) Y[(int64_t)(b0 + bi) * N + row] = __float2bfloat16(s);
  }
}

// Batched BF16 GEMM writing FP32 output (router logits [B, E]).
__global__ void tf_ml5_bf16_gemm_batch_f32out(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y,
    int B, int N, int K) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int b0 = blockIdx.y * 8;
  if (row >= N || b0 >= B) return;
  const int nb = (B - b0 < 8) ? (B - b0) : 8;

  const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
  const int k8 = K >> 3;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int i = lane; i < k8; i += 32) {
    const uint4 wv = __ldg(w_row + i);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 wf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);
    for (int bi = 0; bi < nb; ++bi) {
      const uint4* x_vec = reinterpret_cast<const uint4*>(X + (int64_t)(b0 + bi) * K);
      const uint4 xv = __ldg(x_vec + i);
      const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
      float a = acc[bi];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 xf = __bfloat1622float2(xp[j]);
        a = fmaf(wf[j].x, xf.x, a);
        a = fmaf(wf[j].y, xf.y, a);
      }
      acc[bi] = a;
    }
  }
  for (int bi = 0; bi < nb; ++bi) {
    float s = warp_reduce_sum(acc[bi]);
    if (lane == 0) Y[(int64_t)(b0 + bi) * N + row] = s;
  }
}

// Batched MXFP4 MoE W1 + Clamped ReLU^2 across B tokens (gridDim.z = B, gridDim.y = topk).
__global__ void tf_ml5_mxfp4_moe_w1_relu2_batch(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ w1_codes,
    const uint8_t* __restrict__ w1_scales,
    const int32_t* __restrict__ top_ids,
    __nv_bfloat16* __restrict__ inter,
    int B, int topk, int N, int K, float clamp_scale, float inv_clamp_scale) {
  const int b = blockIdx.z;
  const int slot = blockIdx.y;
  if (b >= B || slot >= topk) return;
  const int e = top_ids[(int64_t)b * topk + slot];
  if (e < 0) return;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= N) return;

  const int n_blocks = K >> 5;
  const int64_t row_idx = (int64_t)e * N + row;
  const uint8_t* codes = w1_codes + row_idx * (K >> 1);
  const uint8_t* scales = w1_scales + row_idx * n_blocks;
  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(X + (int64_t)b * K);

  const int sub_blk = lane >> 4;
  const int byte_in_blk = lane & 15;
  float acc = 0.0f;
  for (int blk = sub_blk; blk < n_blocks; blk += 2) {
    const float sc = e8m0_to_f32(__ldg(scales + blk));
    const uint8_t packed = __ldg(codes + blk * 16 + byte_in_blk);
    const float2 xv = __bfloat1622float2(__ldg(x2 + blk * 16 + byte_in_blk));
    acc = fmaf(fp4_e2m1(packed & 0xFu) * sc, xv.x, acc);
    acc = fmaf(fp4_e2m1(packed >> 4) * sc, xv.y, acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    float c = clamp_scale * tanhf(acc * inv_clamp_scale);
    float r = c > 0.0f ? c : 0.0f;
    inter[((int64_t)b * topk + slot) * N + row] = __float2bfloat16(r * r);
  }
}

// Batched MXFP4 MoE W2 + weighted sum across B tokens (gridDim.y = B).
__global__ void tf_ml5_mxfp4_moe_w2_accum_batch(
    const __nv_bfloat16* __restrict__ inter,
    const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    __nv_bfloat16* __restrict__ out,
    int B, int N, int K, int topk) {
  const int b = blockIdx.y;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (b >= B || row >= N) return;

  const int n_blocks = K >> 5;
  const int sub_blk = lane >> 4;
  const int byte_in_blk = lane & 15;

  float total = 0.0f;
  for (int slot = 0; slot < topk; ++slot) {
    const int e = top_ids[(int64_t)b * topk + slot];
    if (e < 0) continue;
    const float wt = top_weights[(int64_t)b * topk + slot];
    const int64_t row_idx = (int64_t)e * N + row;
    const uint8_t* codes = w2_codes + row_idx * (K >> 1);
    const uint8_t* scales = w2_scales + row_idx * n_blocks;
    const __nv_bfloat162* xs2 = reinterpret_cast<const __nv_bfloat162*>(inter + ((int64_t)b * topk + slot) * K);
    float acc = 0.0f;
    for (int blk = sub_blk; blk < n_blocks; blk += 2) {
      const float sc = e8m0_to_f32(__ldg(scales + blk));
      const uint8_t packed = __ldg(codes + blk * 16 + byte_in_blk);
      const float2 xv = __bfloat1622float2(__ldg(xs2 + blk * 16 + byte_in_blk));
      acc = fmaf(fp4_e2m1(packed & 0xFu) * sc, xv.x, acc);
      acc = fmaf(fp4_e2m1(packed >> 4) * sc, xv.y, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) total = fmaf(wt, acc, total);
  }
  if (lane == 0) out[(int64_t)b * N + row] = __float2bfloat16(total);
}

// Batched GDP conv1d+SiLU: mode=0 (decode across B slots), mode=1 (prefill M tokens on slot_ids[0]).
__global__ void tf_ml5_gdp_conv1d_silu_batch(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ states_pool,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids,
    int B, int C, int is_prefill) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const __nv_bfloat16* wc = w + (int64_t)c * 4;
  const float w0 = __bfloat162float(wc[0]);
  const float w1 = __bfloat162float(wc[1]);
  const float w2 = __bfloat162float(wc[2]);
  const float w3 = __bfloat162float(wc[3]);

  if (is_prefill) {
    const int sl = slot_ids[0];
    __nv_bfloat16* st = states_pool + ((int64_t)sl * C + c) * 3;
    float s0 = __bfloat162float(st[0]);
    float s1 = __bfloat162float(st[1]);
    float s2 = __bfloat162float(st[2]);
    for (int t = 0; t < B; ++t) {
      const __nv_bfloat16 xb = X[(int64_t)t * C + c];
      const float cur = __bfloat162float(xb);
      const float acc = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
      out[(int64_t)t * C + c] = __float2bfloat16(silu_f32(acc));
      s0 = s1;
      s1 = s2;
      s2 = cur;
    }
    st[0] = __float2bfloat16(s0);
    st[1] = __float2bfloat16(s1);
    st[2] = __float2bfloat16(s2);
  } else {
    const int b = blockIdx.y;
    if (b >= B) return;
    const int sl = slot_ids[b];
    __nv_bfloat16* st = states_pool + ((int64_t)sl * C + c) * 3;
    const __nv_bfloat16 xb = X[(int64_t)b * C + c];
    const float acc = __bfloat162float(st[0]) * w0 + __bfloat162float(st[1]) * w1
                    + __bfloat162float(st[2]) * w2 + __bfloat162float(xb) * w3;
    st[0] = st[1];
    st[1] = st[2];
    st[2] = xb;
    out[(int64_t)b * C + c] = __float2bfloat16(silu_f32(acc));
  }
}

// Batched GDP log-decay across B tokens [B, n_heads].
__global__ void tf_ml5_gdp_log_decay_batch(
    const __nv_bfloat16* __restrict__ decay_logit,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ g_out,
    int B, int n_heads) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= B * n_heads) return;
  const int h = idx % n_heads;
  const float x = __bfloat162float(decay_logit[idx]) + __bfloat162float(dt_bias[h]);
  const float sp = (x <= 20.0f) ? logf(1.0f + expf(x)) : x;
  g_out[idx] = -expf(__bfloat162float(a_log[h])) * sp;
}

// Batched GDP decode (is_prefill=0: B slots) or chunked prefill (is_prefill=1: B tokens on slot_ids[0]).
__global__ void tf_ml5_gdp_step_batch(
    float* __restrict__ state_pool,
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const float* __restrict__ G,
    const __nv_bfloat16* __restrict__ beta_logit,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids,
    int B, int n_heads, int qk_dim, int v_dim, int num_h, int is_prefill) {
  const int hd = blockIdx.x;
  const int bi = is_prefill ? 0 : blockIdx.y;
  if (hd >= n_heads || (!is_prefill && bi >= B)) return;

  extern __shared__ float smem[];
  float* q_s = smem;
  float* k_s = smem + qk_dim;
  float* red = k_s + num_h * qk_dim;

  const int sl = slot_ids[bi];
  float* S = state_pool + ((int64_t)sl * n_heads + hd) * qk_dim * v_dim;
  const int t_start = is_prefill ? 0 : bi;
  const int t_end = is_prefill ? B : (bi + 1);

  for (int t = t_start; t < t_end; ++t) {
    const int th = t * n_heads + hd;
    const __nv_bfloat16* q_ptr = Q + (int64_t)th * qk_dim;
    const __nv_bfloat16* k_base = K + (int64_t)th * num_h * qk_dim;
    const __nv_bfloat16* v_base = V + (int64_t)th * num_h * v_dim;
    const __nv_bfloat16* beta_base = beta_logit + (int64_t)th * num_h;

    float q_sq = 0.0f;
    for (int dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) {
      float qv = __bfloat162float(q_ptr[dk]);
      q_s[dk] = qv;
      q_sq += qv * qv;
    }
    red[threadIdx.x] = q_sq;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
      if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
      __syncthreads();
    }
    const float q_inv = rsqrtf(red[0] + 1e-6f) * rsqrtf((float)qk_dim);
    for (int dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) q_s[dk] *= q_inv;
    __syncthreads();

    for (int h = 0; h < num_h; ++h) {
      const __nv_bfloat16* kh = k_base + h * qk_dim;
      float* dst = k_s + h * qk_dim;
      float k_sq = 0.0f;
      for (int dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) {
        float kv = __bfloat162float(kh[dk]);
        dst[dk] = kv;
        k_sq += kv * kv;
      }
      red[threadIdx.x] = k_sq;
      __syncthreads();
      for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
      }
      const float k_inv = rsqrtf(red[0] + 1e-6f);
      for (int dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) dst[dk] *= k_inv;
      __syncthreads();
    }

    const float decay = expf(G[th]);
    for (int dv = threadIdx.x; dv < v_dim; dv += blockDim.x) {
      for (int dk = 0; dk < qk_dim; ++dk) S[dk * v_dim + dv] *= decay;
      for (int h = 0; h < num_h; ++h) {
        const float* kh = k_s + h * qk_dim;
        const float vh = __bfloat162float(v_base[h * v_dim + dv]);
        const float bh = sigmoid_f32(__bfloat162float(beta_base[h]));
        float pred = 0.0f;
        for (int dk = 0; dk < qk_dim; ++dk) pred += S[dk * v_dim + dv] * kh[dk];
        const float delta = bh * (vh - pred);
        for (int dk = 0; dk < qk_dim; ++dk) S[dk * v_dim + dv] += delta * kh[dk];
      }
      float acc = 0.0f;
      for (int dk = 0; dk < qk_dim; ++dk) acc += S[dk * v_dim + dv] * q_s[dk];
      out[(int64_t)th * v_dim + dv] = __float2bfloat16(acc);
    }
    __syncthreads();
  }
}

// Batched GDP Gated RMSNorm across B tokens (gridDim.x = n_groups, gridDim.y = B).
__global__ void tf_ml5_gdp_gated_rms_norm_batch(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int B, int n_groups, int group_size, float eps) {
  const int g = blockIdx.x;
  const int b = blockIdx.y;
  if (g >= n_groups || b >= B) return;
  extern __shared__ float smem[];
  float* y = smem;
  float* red = smem + group_size;
  const int row_off = b * n_groups * group_size;
  const int w_off = g * group_size;
  const int base = row_off + w_off;
  float sum_sq = 0.0f;
  for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
    float v = __bfloat162float(X[base + i]) * silu_f32(__bfloat162float(gate[base + i]));
    y[i] = v;
    sum_sq += v * v;
  }
  red[threadIdx.x] = sum_sq;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(red[0] / (float)group_size + eps);
  for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
    out[base + i] = __float2bfloat16(y[i] * inv_rms * __bfloat162float(weight[w_off + i]));
  }
}

// Batched FP8 KV write into pooled [num_slots, max_seq, ...] caches (gridDim.x = B).
__global__ void tf_ml5_kv_write_fp8_batch(
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    uint8_t* __restrict__ k_pool,
    float* __restrict__ ks_pool,
    uint8_t* __restrict__ v_pool,
    float* __restrict__ vs_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int B, int max_seq, int head_dim) {
  const int b = blockIdx.x;
  if (b >= B) return;
  const int sl = slot_ids[b];
  const int pos = positions[b];
  const int tid = threadIdx.x;
  __shared__ float sk[256];
  __shared__ float sv[256];

  const float kv = (tid < head_dim) ? __bfloat162float(K[(int64_t)b * head_dim + tid]) : 0.0f;
  const float vv = (tid < head_dim) ? __bfloat162float(V[(int64_t)b * head_dim + tid]) : 0.0f;
  sk[tid] = fabsf(kv);
  sv[tid] = fabsf(vv);
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      sk[tid] = fmaxf(sk[tid], sk[tid + s]);
      sv[tid] = fmaxf(sv[tid], sv[tid + s]);
    }
    __syncthreads();
  }
  const float ks = (sk[0] > 0.0f) ? (sk[0] / 448.0f) : 1.0f;
  const float vs = (sv[0] > 0.0f) ? (sv[0] / 448.0f) : 1.0f;
  const int64_t row = (int64_t)sl * max_seq + pos;
  if (tid == 0) {
    ks_pool[row] = ks;
    vs_pool[row] = vs;
  }
  if (tid < head_dim) {
    __nv_fp8_e4m3 qk(fminf(fmaxf(kv / ks, -448.0f), 448.0f));
    __nv_fp8_e4m3 qv(fminf(fmaxf(vv / vs, -448.0f), 448.0f));
    k_pool[row * head_dim + tid] = qk.__x;
    v_pool[row * head_dim + tid] = qv.__x;
  }
}

// Batched FP8 NoPE Sparse MQA attention (gridDim.x = n_heads, gridDim.y = B).
__global__ void tf_ml5_sparse_mqa_fp8_batch(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool,
    const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ vs_pool,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int B, int max_seq, int n_heads, int head_dim, int topk, float scale) {
  const int h = blockIdx.x;
  const int b = blockIdx.y;
  if (h >= n_heads || b >= B) return;
  const int d = threadIdx.x;
  extern __shared__ float red[];

  const int sl = slot_ids[b];
  const int seq_len = positions[b] + 1;
  const int num_active = (seq_len <= topk) ? seq_len : topk;
  const int start_pos = (seq_len <= topk) ? 0 : (seq_len - topk);
  const float qd = (d < head_dim) ? __bfloat162float(Q[((int64_t)b * n_heads + h) * head_dim + d]) : 0.0f;

  const int64_t sl_base = (int64_t)sl * max_seq;
  float m = -1e30f;
  float l = 0.0f;
  float acc = 0.0f;

  for (int i = 0; i < num_active; ++i) {
    const int64_t row = sl_base + start_pos + i;
    const float ks = __ldg(ks_pool + row);
    const float vs = __ldg(vs_pool + row);
    __nv_fp8_e4m3 qk;
    qk.__x = __ldg(k_pool + row * head_dim + d);
    __nv_fp8_e4m3 qv;
    qv.__x = __ldg(v_pool + row * head_dim + d);

    red[d] = (d < head_dim) ? qd * ((float)qk * ks) : 0.0f;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
      if (d < s) red[d] += red[d + s];
      __syncthreads();
    }
    const float score = red[0] * scale;
    const float m_new = fmaxf(m, score);
    const float alpha = expf(m - m_new);
    const float p = expf(score - m_new);
    acc = acc * alpha + p * ((d < head_dim) ? ((float)qv * vs) : 0.0f);
    l = l * alpha + p;
    m = m_new;
    __syncthreads();
  }
  if (d < head_dim) {
    out[((int64_t)b * n_heads + h) * head_dim + d] = __float2bfloat16(l > 0.0f ? (acc / l) : 0.0f);
  }
}

// Batched GPU argmax over BF16 logits [B, vocab_size] -> out_ids[B].
__global__ void tf_ml5_argmax_bf16_batch(
    const __nv_bfloat16* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int B, int vocab_size) {
  const int b = blockIdx.x;
  if (b >= B) return;
  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];
  const __nv_bfloat16* row = logits + (int64_t)b * vocab_size;
  float best_v = -1e30f;
  int32_t best_i = 0;
  for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
    float v = __bfloat162float(row[i]);
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }
  s_val[threadIdx.x] = best_v;
  s_idx[threadIdx.x] = best_i;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s && s_val[threadIdx.x + s] > s_val[threadIdx.x]) {
      s_val[threadIdx.x] = s_val[threadIdx.x + s];
      s_idx[threadIdx.x] = s_idx[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) out_ids[b] = s_idx[0];
}

}  // extern "C"
