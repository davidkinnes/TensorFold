//! Mistral 5 CUDA kernel handles, pooled slot buffers, shard loader, and BF16 logit sampler.
const std = @import("std");
const config_mod = @import("config.zig");
const cuda_api = @import("cuda_api.zig");
const Cuda = cuda_api.Cuda;
const CUdeviceptr = cuda_api.CUdeviceptr;
const CUfunction = cuda_api.CUfunction;

pub const MAX_PREFILL_CHUNK: usize = 4096;
pub const MAX_DECODE_SLOTS: usize = 8;

pub const Fp8Linear = struct {
    w: CUdeviceptr = 0,
    scale: CUdeviceptr = 0,
};

pub const Kernels = struct {
    mod: cuda_api.CUmodule,
    embed_init_batch: CUfunction,
    wide_read_rms_norm: CUfunction,
    wide_read_dual_rms_norm: CUfunction,
    wide_write_read_rms_norm: CUfunction,
    wide_write: CUfunction,
    rms_norm: CUfunction,
    clamped_relu2: CUfunction,
    quantize_bf16_to_fp8: CUfunction,
    quant_x_fp8_row: CUfunction,
    epilogue_scale_bf16_inplace: CUfunction,
    f32_to_bf16: CUfunction,
    fp8_gemm_n2: CUfunction,
    fp8_lm_head_argmax_part: CUfunction,
    argmax_reduce: CUfunction,
    bf16_gemm_batch: CUfunction,
    bf16_gemm_batch_f32out: CUfunction,
    router_topk: CUfunction,
    mxfp4_moe_w1_vec: CUfunction,
    mxfp4_moe_w2_vec: CUfunction,
    moe_build_tiles: CUfunction,
    mxfp4_moe_w1_tc: CUfunction,
    mxfp4_moe_w2_tc: CUfunction,
    gdp_chain_fused: CUfunction,
    gdp_conv1d_silu_prefill: CUfunction,
    gdp_conv1d_save_state: CUfunction,
    gdp_log_decay_batch: CUfunction,
    gdp_prefill_recur: CUfunction,
    gdp_gated_rms_norm_batch: CUfunction,
    gdp_rollback_snap: CUfunction,
    kv_write_fp8_batch: CUfunction,
    sparse_mqa_fp8_tiled: CUfunction,
    sparse_mqa_fp8_tc: CUfunction,
    mtp_prep_input: CUfunction,
    mtp_advance_step: CUfunction,
    add_rms_norm: CUfunction,
    add_bf16: CUfunction,
    argmax_bf16_batch: CUfunction,
    sample_topp_bf16: CUfunction,
    mtp_verify_sample: CUfunction,

    pub fn load(c: *const Cuda, cubin: []const u8) !Kernels {
        const mod = try c.loadModule(cubin);
        return .{
            .mod = mod,
            .embed_init_batch = try c.getFn(mod, "tf_ml5_embed_init_batch"),
            .wide_read_rms_norm = try c.getFn(mod, "tf_ml5_wide_read_rms_norm"),
            .wide_read_dual_rms_norm = try c.getFn(mod, "tf_ml5_wide_read_dual_rms_norm"),
            .wide_write_read_rms_norm = try c.getFn(mod, "tf_ml5_wide_write_read_rms_norm"),
            .wide_write = try c.getFn(mod, "tf_ml5_wide_write"),
            .rms_norm = try c.getFn(mod, "tf_ml5_rms_norm"),
            .clamped_relu2 = try c.getFn(mod, "tf_ml5_clamped_relu2"),
            .quantize_bf16_to_fp8 = try c.getFn(mod, "tf_ml5_quantize_bf16_to_fp8"),
            .quant_x_fp8_row = try c.getFn(mod, "tf_ml5_quant_x_fp8_row"),
            .epilogue_scale_bf16_inplace = try c.getFn(mod, "tf_ml5_epilogue_scale_bf16_inplace"),
            .f32_to_bf16 = try c.getFn(mod, "tf_ml5_f32_to_bf16"),
            .fp8_gemm_n2 = try c.getFn(mod, "tf_ml5_fp8_gemm_n2"),
            .fp8_lm_head_argmax_part = try c.getFn(mod, "tf_ml5_fp8_lm_head_argmax_part"),
            .argmax_reduce = try c.getFn(mod, "tf_ml5_argmax_reduce"),
            .bf16_gemm_batch = try c.getFn(mod, "tf_ml5_bf16_gemm_batch"),
            .bf16_gemm_batch_f32out = try c.getFn(mod, "tf_ml5_bf16_gemm_batch_f32out"),
            .router_topk = try c.getFn(mod, "tf_ml5_router_topk"),
            .mxfp4_moe_w1_vec = try c.getFn(mod, "tf_ml5_mxfp4_moe_w1_vec"),
            .mxfp4_moe_w2_vec = try c.getFn(mod, "tf_ml5_mxfp4_moe_w2_vec"),
            .moe_build_tiles = try c.getFn(mod, "tf_ml5_moe_build_tiles"),
            .mxfp4_moe_w1_tc = try c.getFn(mod, "tf_ml5_mxfp4_moe_w1_tc"),
            .mxfp4_moe_w2_tc = try c.getFn(mod, "tf_ml5_mxfp4_moe_w2_tc"),
            .gdp_chain_fused = try c.getFn(mod, "tf_ml5_gdp_chain_fused"),
            .gdp_conv1d_silu_prefill = try c.getFn(mod, "tf_ml5_gdp_conv1d_silu_prefill"),
            .gdp_conv1d_save_state = try c.getFn(mod, "tf_ml5_gdp_conv1d_save_state"),
            .gdp_log_decay_batch = try c.getFn(mod, "tf_ml5_gdp_log_decay_batch"),
            .gdp_prefill_recur = try c.getFn(mod, "tf_ml5_gdp_prefill_recur"),
            .gdp_gated_rms_norm_batch = try c.getFn(mod, "tf_ml5_gdp_gated_rms_norm_batch"),
            .gdp_rollback_snap = try c.getFn(mod, "tf_ml5_gdp_rollback_snap"),
            .kv_write_fp8_batch = try c.getFn(mod, "tf_ml5_kv_write_fp8_batch"),
            .sparse_mqa_fp8_tiled = try c.getFn(mod, "tf_ml5_sparse_mqa_fp8_tiled"),
            .sparse_mqa_fp8_tc = try c.getFn(mod, "tf_ml5_sparse_mqa_fp8_tc"),
            .mtp_prep_input = try c.getFn(mod, "tf_ml5_mtp_prep_input"),
            .mtp_advance_step = try c.getFn(mod, "tf_ml5_mtp_advance_step"),
            .add_rms_norm = try c.getFn(mod, "tf_ml5_add_rms_norm"),
            .add_bf16 = try c.getFn(mod, "tf_ml5_add_bf16"),
            .argmax_bf16_batch = try c.getFn(mod, "tf_ml5_argmax_bf16_batch"),
            .sample_topp_bf16 = try c.getFn(mod, "tf_ml5_sample_topp_bf16"),
            .mtp_verify_sample = try c.getFn(mod, "tf_ml5_mtp_verify_sample"),
        };
    }
};

pub const WideConnWeights = struct {
    read_logit: CUdeviceptr = 0,
    write_logit: CUdeviceptr = 0,
    retention_logit: CUdeviceptr = 0,
};

pub const GdpWeights = struct {
    wq: Fp8Linear = .{},
    wk: Fp8Linear = .{},
    wv: Fp8Linear = .{},
    wo_gate: Fp8Linear = .{},
    wo: Fp8Linear = .{},
    w_decay: CUdeviceptr = 0,
    w_beta: CUdeviceptr = 0,
    q_conv1d: CUdeviceptr = 0,
    k_conv1d: CUdeviceptr = 0,
    v_conv1d: CUdeviceptr = 0,
    a_log: CUdeviceptr = 0,
    dt_bias: CUdeviceptr = 0,
    o_norm: CUdeviceptr = 0,
};

pub const SparseMqaWeights = struct {
    wq: Fp8Linear = .{},
    wk: Fp8Linear = .{},
    wv: Fp8Linear = .{},
    wo: Fp8Linear = .{},
};

pub const DenseFfnWeights = struct {
    w1: Fp8Linear = .{},
    w2: Fp8Linear = .{},
};

pub const MoeWeights = struct {
    shortcut_read_logit: CUdeviceptr = 0,
    shortcut_pre_norm: CUdeviceptr = 0,
    gate: CUdeviceptr = 0,
    router_biases: CUdeviceptr = 0,
    down_proj: Fp8Linear = .{},
    expert_norm: CUdeviceptr = 0,
    up_proj: Fp8Linear = .{},
    shared_w1: Fp8Linear = .{},
    shared_w2: Fp8Linear = .{},
    w1_codes: CUdeviceptr = 0,
    w1_scales: CUdeviceptr = 0,
    w2_codes: CUdeviceptr = 0,
    w2_scales: CUdeviceptr = 0,
};

pub const LayerWeights = struct {
    spec: config_mod.LayerSpec,
    attn_norm: CUdeviceptr = 0,
    attn_conn: WideConnWeights = .{},
    gdp: GdpWeights = .{},
    mqa: SparseMqaWeights = .{},
    ffn_norm: CUdeviceptr = 0,
    ffn_conn: WideConnWeights = .{},
    dense_ffn: DenseFfnWeights = .{},
    moe: MoeWeights = .{},
    gdp_pool_idx: usize = 0,
    mqa_pool_idx: usize = 0,
};

pub const GdpPool = struct {
    s_pool: CUdeviceptr = 0,
    q_conv_pool: CUdeviceptr = 0,
    k_conv_pool: CUdeviceptr = 0,
    v_conv_pool: CUdeviceptr = 0,
};

pub const MqaPool = struct {
    k_pool: CUdeviceptr = 0,
    ks_pool: CUdeviceptr = 0,
    v_pool: CUdeviceptr = 0,
    vs_pool: CUdeviceptr = 0,
};

pub const Target = union(enum) {
    alloc_into: *CUdeviceptr,
    copy_at: CUdeviceptr,
    quant_fp8: *Fp8Linear,
};

pub fn resolveLayerTarget(cfg: *const config_mod.Config, l: *LayerWeights, sub: []const u8) ?Target {
    if (std.mem.endsWith(u8, sub, ".qscale_weight")) return null;
    if (std.mem.startsWith(u8, sub, "experts.")) {
        const erest = sub["experts.".len..];
        const edot = std.mem.indexOfScalar(u8, erest, '.') orelse return null;
        const e = std.fmt.parseInt(usize, erest[0..edot], 10) catch return null;
        const esub = erest[edot + 1 ..];
        const hidden_e: usize = cfg.moe.expert_hidden_dim;
        const latent: usize = cfg.moe.expert_latent_dim;
        if (std.mem.eql(u8, esub, "w1.weight")) return .{ .copy_at = l.moe.w1_codes + e * hidden_e * (latent / 2) };
        if (std.mem.eql(u8, esub, "w1.weight_scale")) return .{ .copy_at = l.moe.w1_scales + e * hidden_e * (latent / 32) };
        if (std.mem.eql(u8, esub, "w2.weight")) return .{ .copy_at = l.moe.w2_codes + e * latent * (hidden_e / 2) };
        if (std.mem.eql(u8, esub, "w2.weight_scale")) return .{ .copy_at = l.moe.w2_scales + e * latent * (hidden_e / 32) };
        return null;
    }

    if (std.mem.eql(u8, sub, "attention_norm.weight")) return .{ .alloc_into = &l.attn_norm };
    if (std.mem.eql(u8, sub, "attention_connection.reader.read_logit")) return .{ .alloc_into = &l.attn_conn.read_logit };
    if (std.mem.eql(u8, sub, "attention_connection.writer.write_logit")) return .{ .alloc_into = &l.attn_conn.write_logit };
    if (std.mem.eql(u8, sub, "attention_connection.writer.discount.retention_logit")) return .{ .alloc_into = &l.attn_conn.retention_logit };

    if (l.spec.mixer == .gdp) {
        if (std.mem.eql(u8, sub, "attention.wq.weight")) return .{ .quant_fp8 = &l.gdp.wq };
        if (std.mem.eql(u8, sub, "attention.wk.weight")) return .{ .quant_fp8 = &l.gdp.wk };
        if (std.mem.eql(u8, sub, "attention.wv.weight")) return .{ .quant_fp8 = &l.gdp.wv };
        if (std.mem.eql(u8, sub, "attention.wo_gate.weight")) return .{ .quant_fp8 = &l.gdp.wo_gate };
        if (std.mem.eql(u8, sub, "attention.wo.weight")) return .{ .quant_fp8 = &l.gdp.wo };
        if (std.mem.eql(u8, sub, "attention.w_decay.weight")) return .{ .alloc_into = &l.gdp.w_decay };
        if (std.mem.eql(u8, sub, "attention.w_beta.weight")) return .{ .alloc_into = &l.gdp.w_beta };
        if (std.mem.eql(u8, sub, "attention.q_conv1d.weight")) return .{ .alloc_into = &l.gdp.q_conv1d };
        if (std.mem.eql(u8, sub, "attention.k_conv1d.weight")) return .{ .alloc_into = &l.gdp.k_conv1d };
        if (std.mem.eql(u8, sub, "attention.v_conv1d.weight")) return .{ .alloc_into = &l.gdp.v_conv1d };
        if (std.mem.eql(u8, sub, "attention.decay.A_log")) return .{ .alloc_into = &l.gdp.a_log };
        if (std.mem.eql(u8, sub, "attention.decay.dt_bias")) return .{ .alloc_into = &l.gdp.dt_bias };
        if (std.mem.eql(u8, sub, "attention.o_norm.weight")) return .{ .alloc_into = &l.gdp.o_norm };
    } else if (l.spec.mixer == .sparse_mqa) {
        if (std.mem.eql(u8, sub, "attention.wq.weight")) return .{ .quant_fp8 = &l.mqa.wq };
        if (std.mem.eql(u8, sub, "attention.wk.weight")) return .{ .quant_fp8 = &l.mqa.wk };
        if (std.mem.eql(u8, sub, "attention.wv.weight")) return .{ .quant_fp8 = &l.mqa.wv };
        if (std.mem.eql(u8, sub, "attention.wo.weight")) return .{ .quant_fp8 = &l.mqa.wo };
    }

    if (std.mem.eql(u8, sub, "ffn_norm.weight")) return .{ .alloc_into = &l.ffn_norm };
    if (std.mem.eql(u8, sub, "ffn_connection.reader.read_logit")) return .{ .alloc_into = &l.ffn_conn.read_logit };
    if (std.mem.eql(u8, sub, "ffn_connection.writer.write_logit")) return .{ .alloc_into = &l.ffn_conn.write_logit };
    if (std.mem.eql(u8, sub, "ffn_connection.writer.discount.retention_logit")) return .{ .alloc_into = &l.ffn_conn.retention_logit };

    if (l.spec.ffn == .dense_ffn) {
        if (std.mem.eql(u8, sub, "ffn.ffn.w1.weight")) return .{ .quant_fp8 = &l.dense_ffn.w1 };
        if (std.mem.eql(u8, sub, "ffn.ffn.w2.weight")) return .{ .quant_fp8 = &l.dense_ffn.w2 };
    } else if (l.spec.ffn == .moe) {
        if (std.mem.eql(u8, sub, "shortcut_moe_reader.read_logit")) return .{ .alloc_into = &l.moe.shortcut_read_logit };
        if (std.mem.eql(u8, sub, "shortcut_moe_pre_norm.weight")) return .{ .alloc_into = &l.moe.shortcut_pre_norm };
        if (std.mem.eql(u8, sub, "gate.weight")) return .{ .alloc_into = &l.moe.gate };
        if (std.mem.eql(u8, sub, "router_biases")) return .{ .alloc_into = &l.moe.router_biases };
        if (std.mem.eql(u8, sub, "routed_expert_down_proj.weight")) return .{ .quant_fp8 = &l.moe.down_proj };
        if (std.mem.eql(u8, sub, "routed_expert_norm.weight")) return .{ .alloc_into = &l.moe.expert_norm };
        if (std.mem.eql(u8, sub, "routed_expert_up_proj.weight")) return .{ .quant_fp8 = &l.moe.up_proj };
        if (std.mem.eql(u8, sub, "shared_experts.w1.weight")) return .{ .quant_fp8 = &l.moe.shared_w1 };
        if (std.mem.eql(u8, sub, "shared_experts.w2.weight")) return .{ .quant_fp8 = &l.moe.shared_w2 };
    }
    return null;
}

pub fn allocRuntimeBuffers(self: anytype) !void {
    const cfg = &self.cfg;
    const ns: usize = self.num_slots;
    const mb: usize = MAX_PREFILL_CHUNK;
    const q_dim: usize = cfg.gdp.n_qk_heads * cfg.gdp.qk_head_dim;
    const k_dim: usize = q_dim * cfg.gdp.num_householder;
    const v_dim: usize = cfg.gdp.n_v_heads * cfg.gdp.v_head_dim * cfg.gdp.num_householder;
    const o_dim: usize = cfg.gdp.n_v_heads * cfg.gdp.v_head_dim;
    const dim: usize = cfg.dim;
    const E: usize = cfg.moe.num_experts;
    const hidden_e: usize = cfg.moe.expert_hidden_dim;
    const latent: usize = cfg.moe.expert_latent_dim;

    for (self.gdp_pools) |*gp| {
        gp.s_pool = try self.trackAlloc(ns * @as(usize, cfg.gdp.n_qk_heads) * cfg.gdp.qk_head_dim * cfg.gdp.v_head_dim * 4);
        gp.q_conv_pool = try self.trackAlloc(ns * q_dim * 3 * 2);
        gp.k_conv_pool = try self.trackAlloc(ns * k_dim * 3 * 2);
        gp.v_conv_pool = try self.trackAlloc(ns * v_dim * 3 * 2);
    }
    for (self.mqa_pools) |*mp| {
        mp.k_pool = try self.trackAlloc(ns * @as(usize, self.max_seq) * cfg.head_dim);
        mp.ks_pool = try self.trackAlloc(ns * @as(usize, self.max_seq) * 4);
        mp.v_pool = try self.trackAlloc(ns * @as(usize, self.max_seq) * cfg.head_dim);
        mp.vs_pool = try self.trackAlloc(ns * @as(usize, self.max_seq) * 4);
    }

    self.d_token_ids = try self.trackAlloc(mb * 4);
    self.d_slot_ids = try self.trackAlloc(mb * 4);
    self.d_positions = try self.trackAlloc(mb * 4);
    self.streams = try self.trackAlloc(mb * cfg.wide_residual.num_residuals * dim * 4);
    self.norm_buf = try self.trackAlloc(mb * dim * 2);
    self.shortcut_buf = try self.trackAlloc(mb * dim * 2);
    self.mixer_out = try self.trackAlloc(mb * dim * 2);
    self.ffn_in = try self.trackAlloc(mb * dim * 2);
    self.ffn_out = try self.trackAlloc(mb * dim * 2);
    self.shared_out = try self.trackAlloc(mb * dim * 2);
    self.routed_out = try self.trackAlloc(mb * dim * 2);
    self.dense_inter = try self.trackAlloc(mb * @as(usize, cfg.hidden_dim) * 2);
    self.gdp_q = try self.trackAlloc(mb * q_dim * 2);
    self.gdp_k = try self.trackAlloc(mb * k_dim * 2);
    self.gdp_v = try self.trackAlloc(mb * v_dim * 2);
    self.gdp_q_c = try self.trackAlloc(mb * q_dim * 2);
    self.gdp_k_c = try self.trackAlloc(mb * k_dim * 2);
    self.gdp_v_c = try self.trackAlloc(mb * v_dim * 2);
    self.gdp_gate = try self.trackAlloc(mb * o_dim * 2);
    self.gdp_decay_logit = try self.trackAlloc(mb * cfg.gdp.n_v_heads * 2);
    self.gdp_beta_logit = try self.trackAlloc(mb * cfg.gdp.n_v_heads * cfg.gdp.num_householder * 2);
    self.gdp_g = try self.trackAlloc(mb * cfg.gdp.n_v_heads * 4);
    self.gdp_out = try self.trackAlloc(mb * o_dim * 2);
    self.gdp_norm_out = try self.trackAlloc(mb * o_dim * 2);
    self.mqa_q = try self.trackAlloc(mb * @as(usize, cfg.n_heads) * cfg.head_dim * 2);
    self.mqa_k = try self.trackAlloc(mb * @as(usize, cfg.head_dim) * 2);
    self.mqa_v = try self.trackAlloc(mb * @as(usize, cfg.head_dim) * 2);
    self.mqa_out = try self.trackAlloc(mb * @as(usize, cfg.n_heads) * cfg.head_dim * 2);
    self.router_logits = try self.trackAlloc(mb * E * 4);
    self.top_ids = try self.trackAlloc(mb * 16 * 4);
    self.top_weights = try self.trackAlloc(mb * 16 * 4);
    self.latent_in = try self.trackAlloc(mb * latent * 2);
    self.moe_inter = try self.trackAlloc(mb * @as(usize, cfg.moe.num_experts_per_tok) * hidden_e * 2);
    self.latent_out = try self.trackAlloc(mb * latent * 2);
    self.latent_out_f32 = try self.trackAlloc(mb * latent * 4);
    self.latent_norm = try self.trackAlloc(mb * latent * 2);
    self.moe_offsets = try self.trackAlloc((E + 1) * 4);
    self.moe_sorted_tok = try self.trackAlloc(mb * @as(usize, cfg.moe.num_experts_per_tok) * 4);
    self.moe_sorted_slot = try self.trackAlloc(mb * @as(usize, cfg.moe.num_experts_per_tok) * 4);
    const max_tiles: usize = E + (mb * @as(usize, cfg.moe.num_experts_per_tok)) / 128 + 64;
    self.moe_tile_expert = try self.trackAlloc(max_tiles * 4);
    self.moe_tile_start = try self.trackAlloc(max_tiles * 4);
    self.moe_tile_cnt = try self.trackAlloc(max_tiles * 4);
    self.moe_num_tiles = try self.trackAlloc(4);
    self.logits_buf = try self.trackAlloc(@max(ns, 4) * @as(usize, cfg.vocab_size) * 2);
    self.argmax_buf = try self.trackAlloc(mb * 4);
    self.d_temps = try self.trackAlloc(MAX_DECODE_SLOTS * 4);
    self.d_top_ps = try self.trackAlloc(MAX_DECODE_SLOTS * 4);
    self.d_min_ps = try self.trackAlloc(MAX_DECODE_SLOTS * 4);
    self.d_seeds = try self.trackAlloc(MAX_DECODE_SLOTS * 8);
}

pub fn loadShards(eng: anytype, io: std.Io, dir: []const u8) !void {
    const idx_path = try std.fs.path.join(eng.a, &.{ dir, "consolidated.safetensors.index.json" });
    defer eng.a.free(idx_path);
    const idx_text = try std.Io.Dir.cwd().readFileAlloc(io, idx_path, eng.a, .limited(64 << 20));
    defer eng.a.free(idx_text);

    const parsed = try std.json.parseFromSlice(std.json.Value, eng.a, idx_text, .{});
    defer parsed.deinit();
    const wm = parsed.value.object.get("weight_map").?.object;

    var shard_set: std.StringHashMapUnmanaged(void) = .empty;
    defer shard_set.deinit(eng.a);
    var it = wm.iterator();
    while (it.next()) |e| {
        if (e.value_ptr.* == .string) try shard_set.put(eng.a, e.value_ptr.string, {});
    }

    var stage: []u8 = &.{};
    defer if (stage.len > 0) eng.a.free(stage);
    var gpu_stage: CUdeviceptr = 0;
    var gpu_stage_cap: usize = 0;
    defer if (gpu_stage != 0) eng.cuda.free(gpu_stage);

    var sit = shard_set.keyIterator();
    while (sit.next()) |shard_name_ptr| {
        const spath = try std.fs.path.join(eng.a, &.{ dir, shard_name_ptr.* });
        defer eng.a.free(spath);

        const file = try std.Io.Dir.cwd().openFile(io, spath, .{});
        defer file.close(io);

        var hdr_len_bytes: [8]u8 = undefined;
        if (try file.readPositionalAll(io, &hdr_len_bytes, 0) != 8) return error.BadSafetensors;
        const hdr_len: usize = @intCast(std.mem.readInt(u64, &hdr_len_bytes, .little));
        const hdr_buf = try eng.a.alloc(u8, hdr_len);
        defer eng.a.free(hdr_buf);
        if (try file.readPositionalAll(io, hdr_buf, 8) != hdr_len) return error.BadSafetensors;

        const data_base: u64 = 8 + hdr_len;
        const hdr_parsed = try std.json.parseFromSlice(std.json.Value, eng.a, hdr_buf, .{});
        defer hdr_parsed.deinit();

        var hit = hdr_parsed.value.object.iterator();
        while (hit.next()) |entry| {
            const name = entry.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            const dest = eng.resolveTarget(name) orelse continue;

            const obj = entry.value_ptr.object;
            const offs = obj.get("data_offsets").?.array.items;
            const off0: u64 = @intCast(offs[0].integer);
            const off1: u64 = @intCast(offs[1].integer);
            const nbytes: usize = @intCast(off1 - off0);

            if (stage.len < nbytes) {
                if (stage.len > 0) eng.a.free(stage);
                stage = try eng.a.alloc(u8, nbytes);
            }
            if (try file.readPositionalAll(io, stage[0..nbytes], data_base + off0) != nbytes) {
                return error.ShortRead;
            }

            switch (dest) {
                .alloc_into => |slot_ptr| {
                    const gpu = try eng.trackAlloc(nbytes);
                    try eng.cuda.htod(gpu, stage[0..nbytes]);
                    slot_ptr.* = gpu;
                },
                .copy_at => |dst_ptr| try eng.cuda.htod(dst_ptr, stage[0..nbytes]),
                .quant_fp8 => |lin_ptr| {
                    const shape = obj.get("shape").?.array.items;
                    const N: i32 = @intCast(shape[0].integer);
                    const K: i32 = @intCast(shape[1].integer);
                    if (gpu_stage_cap < nbytes) {
                        if (gpu_stage != 0) eng.cuda.free(gpu_stage);
                        gpu_stage = try eng.cuda.alloc(nbytes);
                        gpu_stage_cap = nbytes;
                    }
                    try eng.cuda.htod(gpu_stage, stage[0..nbytes]);
                    lin_ptr.w = try eng.trackAlloc(@as(usize, @intCast(N)) * @as(usize, @intCast(K)));
                    lin_ptr.scale = try eng.trackAlloc(@as(usize, @intCast(N)) * 4);
                    var p_src = gpu_stage;
                    var p_dst = lin_ptr.w;
                    var p_sc = lin_ptr.scale;
                    var pn = N;
                    var pk = K;
                    var args = [_]?*anyopaque{ &p_src, &p_dst, &p_sc, &pn, &pk };
                    try eng.cuda.launch(eng.k.quantize_bf16_to_fp8, .{ @intCast(N), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
                    try eng.cuda.sync();
                },
            }
        }
    }
}

pub fn launchSampleTopp(
    eng: anytype,
    logits: CUdeviceptr,
    temps: []const f32,
    top_ps: []const f32,
    min_ps: []const f32,
    seeds: []const u64,
    out_ids: CUdeviceptr,
    B: i32,
) !void {
    const bu: usize = @intCast(B);
    try eng.cuda.htodAsync(eng.d_temps, std.mem.sliceAsBytes(temps[0..bu]), eng.stream);
    try eng.cuda.htodAsync(eng.d_top_ps, std.mem.sliceAsBytes(top_ps[0..bu]), eng.stream);
    try eng.cuda.htodAsync(eng.d_min_ps, std.mem.sliceAsBytes(min_ps[0..bu]), eng.stream);
    try eng.cuda.htodAsync(eng.d_seeds, std.mem.sliceAsBytes(seeds[0..bu]), eng.stream);
    var pl = logits;
    var pt = eng.d_temps;
    var ptp = eng.d_top_ps;
    var pmp = eng.d_min_ps;
    var psd = eng.d_seeds;
    var po = out_ids;
    var pb = B;
    var pv: i32 = @intCast(eng.cfg.vocab_size);
    var args = [_]?*anyopaque{ &pl, &pt, &ptp, &pmp, &psd, &po, &pb, &pv };
    try eng.cuda.launchOn(eng.stream, eng.k.sample_topp_bf16, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

fn bucketM(B: i32) i32 {
    if (B <= 32) return 32;
    if (B <= 64) return 64;
    if (B <= 128) return 128;
    if (B <= 256) return 256;
    if (B <= 512) return 512;
    if (B <= 1024) return 1024;
    if (B <= 2048) return 2048;
    return 4096;
}

pub fn gemmFp8(eng: anytype, lin: Fp8Linear, x: CUdeviceptr, y: CUdeviceptr, B: i32, N: i32, K: i32) !void {
    return gemmFp8Opt(eng, lin, x, y, B, N, K, false);
}

pub fn gemmFp8Reuse(eng: anytype, lin: Fp8Linear, x: CUdeviceptr, y: CUdeviceptr, B: i32, N: i32, K: i32) !void {
    return gemmFp8Opt(eng, lin, x, y, B, N, K, true);
}

fn gemmFp8Opt(eng: anytype, lin: Fp8Linear, x: CUdeviceptr, y: CUdeviceptr, B: i32, N: i32, K: i32, reuse_x: bool) !void {
    if (B >= 16 and B <= @as(i32, @intCast(MAX_PREFILL_CHUNK)) and eng.cublas != null) {
        const m_pad: i32 = bucketM(B);
        var clt = &eng.cublas.?;
        if (!reuse_x) {
            var px = x;
            var pdst = clt.fp8_x;
            var psc = clt.fp8_x_scale;
            var pm = B;
            var pmp = m_pad;
            var pk = K;
            var args = [_]?*anyopaque{ &px, &pdst, &psc, &pm, &pmp, &pk };
            try eng.cuda.launchOn(eng.stream, eng.k.quant_x_fp8_row, .{ @intCast(m_pad), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        }
        const rc = clt.runFp8(lin.w, lin.scale, y, @intCast(m_pad), @intCast(N), @intCast(K), eng.stream);
        if (rc == 1) {
            var py = y;
            var pws = lin.scale;
            var pxs = clt.fp8_x_scale;
            var pm = B;
            var pn = N;
            var args = [_]?*anyopaque{ &py, &pws, &pxs, &pm, &pn };
            const tot2: u32 = @intCast(@as(usize, @intCast(B)) * @as(usize, @intCast(@divTrunc(N, 2))));
            try eng.cuda.launchOn(eng.stream, eng.k.epilogue_scale_bf16_inplace, .{ (tot2 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
            return;
        }
    }
    var pw = lin.w;
    var psc = lin.scale;
    var px = x;
    var py = y;
    var pb = B;
    var pn = N;
    var pk = K;
    var args = [_]?*anyopaque{ &pw, &psc, &px, &py, &pb, &pn, &pk };
    try eng.cuda.launchOn(eng.stream, eng.k.fp8_gemm_n2, .{ @intCast(@divTrunc(N + 3, 4)), @intCast(@divTrunc(B + 7, 8)), 1 }, .{ 128, 1, 1 }, 0, &args);
}

pub fn gemmBf16(eng: anytype, w: CUdeviceptr, x: CUdeviceptr, y: CUdeviceptr, B: i32, N: i32, K: i32) !void {
    if (B >= 16 and B <= @as(i32, @intCast(MAX_PREFILL_CHUNK)) and eng.cublas != null) {
        if (eng.cublas.?.runBf16(w, x, y, @intCast(B), @intCast(N), @intCast(K), false, eng.stream)) return;
    }
    var pw = w;
    var px = x;
    var py = y;
    var pb = B;
    var pn = N;
    var pk = K;
    var args = [_]?*anyopaque{ &pw, &px, &py, &pb, &pn, &pk };
    try eng.cuda.launchOn(eng.stream, eng.k.bf16_gemm_batch, .{ @intCast(@divTrunc(N + 3, 4)), @intCast(@divTrunc(B + 7, 8)), 1 }, .{ 128, 1, 1 }, 0, &args);
}

pub fn gemmF32(eng: anytype, w: CUdeviceptr, x: CUdeviceptr, y: CUdeviceptr, B: i32, N: i32, K: i32) !void {
    if (B >= 16 and B <= @as(i32, @intCast(MAX_PREFILL_CHUNK)) and eng.cublas != null) {
        if (eng.cublas.?.runBf16(w, x, y, @intCast(B), @intCast(N), @intCast(K), true, eng.stream)) return;
    }
    var pw = w;
    var px = x;
    var py = y;
    var pb = B;
    var pn = N;
    var pk = K;
    var args = [_]?*anyopaque{ &pw, &px, &py, &pb, &pn, &pk };
    try eng.cuda.launchOn(eng.stream, eng.k.bf16_gemm_batch_f32out, .{ @intCast(@divTrunc(N + 3, 4)), @intCast(@divTrunc(B + 7, 8)), 1 }, .{ 128, 1, 1 }, 0, &args);
}

pub fn wideReadNorm(eng: anytype, read_logit: CUdeviceptr, norm_w: CUdeviceptr, out: CUdeviceptr, B: i32) !void {
    var p_st = eng.streams;
    var p_rl = read_logit;
    var p_nw = norm_w;
    var p_out = out;
    var rows = B;
    var num_res: i32 = @intCast(eng.cfg.wide_residual.num_residuals);
    var dim: i32 = @intCast(eng.cfg.dim);
    var eps: f32 = eng.cfg.norm_eps;
    var args = [_]?*anyopaque{ &p_st, &p_rl, &p_nw, &p_out, &rows, &num_res, &dim, &eps };
    try eng.cuda.launchOn(eng.stream, eng.k.wide_read_rms_norm, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn wideReadDualNorm(
    eng: anytype,
    rl0: CUdeviceptr,
    nw0: CUdeviceptr,
    out0: CUdeviceptr,
    rl1: CUdeviceptr,
    nw1: CUdeviceptr,
    out1: CUdeviceptr,
    B: i32,
) !void {
    var p_st = eng.streams;
    var p_rl0 = rl0;
    var p_nw0 = nw0;
    var p_o0 = out0;
    var p_rl1 = rl1;
    var p_nw1 = nw1;
    var p_o1 = out1;
    var rows = B;
    var num_res: i32 = @intCast(eng.cfg.wide_residual.num_residuals);
    var dim: i32 = @intCast(eng.cfg.dim);
    var eps: f32 = eng.cfg.norm_eps;
    var args = [_]?*anyopaque{ &p_st, &p_rl0, &p_nw0, &p_o0, &p_rl1, &p_nw1, &p_o1, &rows, &num_res, &dim, &eps };
    try eng.cuda.launchOn(eng.stream, eng.k.wide_read_dual_rms_norm, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn wideWriteReadNorm(
    eng: anytype,
    update: CUdeviceptr,
    conn: WideConnWeights,
    read_logit: CUdeviceptr,
    norm_w: CUdeviceptr,
    out: CUdeviceptr,
    B: i32,
) !void {
    var p_st = eng.streams;
    var p_up = update;
    var p_wl = conn.write_logit;
    var p_rl = conn.retention_logit;
    var p_rd = read_logit;
    var p_nw = norm_w;
    var p_out = out;
    var rows = B;
    var num_res: i32 = @intCast(eng.cfg.wide_residual.num_residuals);
    var dim: i32 = @intCast(eng.cfg.dim);
    var mf: f32 = eng.cfg.wide_residual.max_forget;
    var eps: f32 = eng.cfg.norm_eps;
    var args = [_]?*anyopaque{ &p_st, &p_up, &p_wl, &p_rl, &p_rd, &p_nw, &p_out, &rows, &num_res, &dim, &mf, &eps };
    try eng.cuda.launchOn(eng.stream, eng.k.wide_write_read_rms_norm, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn wideWrite(eng: anytype, update: CUdeviceptr, conn: WideConnWeights, B: i32) !void {
    var p_st = eng.streams;
    var p_up = update;
    var p_wl = conn.write_logit;
    var p_rl = conn.retention_logit;
    var rows = B;
    var num_res: i32 = @intCast(eng.cfg.wide_residual.num_residuals);
    var dim: i32 = @intCast(eng.cfg.dim);
    var mf: f32 = eng.cfg.wide_residual.max_forget;
    var args = [_]?*anyopaque{ &p_st, &p_up, &p_wl, &p_rl, &rows, &num_res, &dim, &mf };
    const total4: u32 = @intCast(@as(usize, @intCast(B)) * (eng.cfg.dim / 4));
    try eng.cuda.launchOn(eng.stream, eng.k.wide_write, .{ (total4 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn clampedRelu2(eng: anytype, x: CUdeviceptr, out: CUdeviceptr, n: i64) !void {
    var px = x;
    var po = out;
    var pn = n;
    var sc: f32 = eng.cfg.squared_relu_tanh_clamp_scale;
    var inv: f32 = 1.0 / sc;
    var args = [_]?*anyopaque{ &px, &po, &pn, &sc, &inv };
    try eng.cuda.launchOn(eng.stream, eng.k.clamped_relu2, .{ @intCast(@divTrunc(n + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn recordMoeWeights(self: anytype, m: *const MoeWeights, B: i32, dim: i32) !void {
    const E: i32 = @intCast(self.cfg.moe.num_experts);
    const topk: i32 = @intCast(self.cfg.moe.num_experts_per_tok);
    const hidden_e: i32 = @intCast(self.cfg.moe.expert_hidden_dim);
    const latent: i32 = @intCast(self.cfg.moe.expert_latent_dim);

    try gemmFp8(self, m.shared_w1, self.ffn_in, self.dense_inter, B, hidden_e, dim);
    try clampedRelu2(self, self.dense_inter, self.dense_inter, @as(i64, B) * hidden_e);
    try gemmFp8(self, m.shared_w2, self.dense_inter, self.shared_out, B, dim, hidden_e);
    try gemmF32(self, m.gate, self.shortcut_buf, self.router_logits, B, E, dim);
    {
        var pl = self.router_logits;
        var pb = m.router_biases;
        var pids = self.top_ids;
        var pwts = self.top_weights;
        var rows = B;
        var pe = E;
        var pk = topk;
        var psc: f32 = self.cfg.moe.routed_scale;
        var args = [_]?*anyopaque{ &pl, &pb, &pids, &pwts, &rows, &pe, &pk, &psc };
        try self.cuda.launchOn(self.stream, self.k.router_topk, .{ @intCast(B), 1, 1 }, .{ 32, 1, 1 }, 0, &args);
    }
    try gemmFp8(self, m.down_proj, self.shortcut_buf, self.latent_in, B, latent, dim);
    if (B >= 32) {
        const max_t: u32 = @intCast(@as(usize, @intCast(E)) + (@as(usize, @intCast(B)) * @as(usize, @intCast(topk))) / 128 + 16);
        {
            var pids = self.top_ids;
            var pst = self.moe_sorted_tok;
            var pss = self.moe_sorted_slot;
            var pte = self.moe_tile_expert;
            var pts = self.moe_tile_start;
            var ptc = self.moe_tile_cnt;
            var pnt = self.moe_num_tiles;
            var pB = B;
            var ptk = topk;
            var pe = E;
            var args = [_]?*anyopaque{ &pids, &pst, &pss, &pte, &pts, &ptc, &pnt, &pB, &ptk, &pe };
            try self.cuda.launchOn(self.stream, self.k.moe_build_tiles, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &args);
        }
        {
            var px = self.latent_in;
            var pc = m.w1_codes;
            var ps = m.w1_scales;
            var pst = self.moe_sorted_tok;
            var pss = self.moe_sorted_slot;
            var pte = self.moe_tile_expert;
            var pts = self.moe_tile_start;
            var ptc = self.moe_tile_cnt;
            var pnt = self.moe_num_tiles;
            var po = self.moe_inter;
            var ptk = topk;
            var pn = hidden_e;
            var pk = latent;
            var psc: f32 = self.cfg.squared_relu_tanh_clamp_scale;
            var pinv: f32 = 1.0 / psc;
            var args = [_]?*anyopaque{ &px, &pc, &ps, &pst, &pss, &pte, &pts, &ptc, &pnt, &po, &ptk, &pn, &pk, &psc, &pinv };
            try self.cuda.launchOn(self.stream, self.k.mxfp4_moe_w1_tc, .{ @intCast(@divTrunc(hidden_e + 63, 64)), max_t, 1 }, .{ 512, 1, 1 }, 0, &args);
        }
        try self.cuda.zeroAsync(self.latent_out_f32, @as(usize, @intCast(B)) * @as(usize, @intCast(latent)) * 4, self.stream);
        {
            var px = self.moe_inter;
            var pc = m.w2_codes;
            var ps = m.w2_scales;
            var pst = self.moe_sorted_tok;
            var pss = self.moe_sorted_slot;
            var pte = self.moe_tile_expert;
            var pts = self.moe_tile_start;
            var ptc = self.moe_tile_cnt;
            var pnt = self.moe_num_tiles;
            var pwts = self.top_weights;
            var po = self.latent_out_f32;
            var ptk = topk;
            var pn = latent;
            var pk = hidden_e;
            var args = [_]?*anyopaque{ &px, &pc, &ps, &pst, &pss, &pte, &pts, &ptc, &pnt, &pwts, &po, &ptk, &pn, &pk };
            try self.cuda.launchOn(self.stream, self.k.mxfp4_moe_w2_tc, .{ @intCast(@divTrunc(latent + 63, 64)), max_t, 1 }, .{ 512, 1, 1 }, 0, &args);
        }
        {
            var pin = self.latent_out_f32;
            var po = self.latent_out;
            var pn: i64 = @as(i64, B) * latent;
            var args = [_]?*anyopaque{ &pin, &po, &pn };
            try self.cuda.launchOn(self.stream, self.k.f32_to_bf16, .{ @intCast(@divTrunc(pn + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        }
    } else {
        {
            var px = self.latent_in;
            var pc = m.w1_codes;
            var ps = m.w1_scales;
            var pids = self.top_ids;
            var po = self.moe_inter;
            var pB = B;
            var ptk = topk;
            var pn = hidden_e;
            var pk = latent;
            var psc: f32 = self.cfg.squared_relu_tanh_clamp_scale;
            var pinv: f32 = 1.0 / psc;
            var args = [_]?*anyopaque{ &px, &pc, &ps, &pids, &po, &pB, &ptk, &pn, &pk, &psc, &pinv };
            try self.cuda.launchOn(self.stream, self.k.mxfp4_moe_w1_vec, .{ @intCast(@divTrunc(hidden_e + 3, 4)), @intCast(topk), @intCast(B) }, .{ 128, 1, 1 }, 0, &args);
        }
        {
            var px = self.moe_inter;
            var pc = m.w2_codes;
            var ps = m.w2_scales;
            var pids = self.top_ids;
            var pwts = self.top_weights;
            var po = self.latent_out;
            var pB = B;
            var pn = latent;
            var pk = hidden_e;
            var ptk = topk;
            var args = [_]?*anyopaque{ &px, &pc, &ps, &pids, &pwts, &po, &pB, &pn, &pk, &ptk };
            try self.cuda.launchOn(self.stream, self.k.mxfp4_moe_w2_vec, .{ @intCast(@divTrunc(latent + 3, 4)), @intCast(B), 1 }, .{ 128, 1, 1 }, 0, &args);
        }
    }
    {
        var px = self.latent_out;
        var pw = m.expert_norm;
        var po = self.latent_norm;
        var rows = B;
        var pd = latent;
        var peps: f32 = self.cfg.norm_eps;
        var args = [_]?*anyopaque{ &px, &pw, &po, &rows, &pd, &peps };
        try self.cuda.launchOn(self.stream, self.k.rms_norm, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 256 * 4, &args);
    }
    try gemmFp8(self, m.up_proj, self.latent_norm, self.routed_out, B, dim, latent);
    var pa = self.shared_out;
    var pb = self.routed_out;
    var po = self.ffn_out;
    var pn: i64 = @as(i64, B) * dim;
    var args = [_]?*anyopaque{ &pa, &pb, &po, &pn };
    try self.cuda.launchOn(self.stream, self.k.add_bf16, .{ @intCast(@divTrunc(pn + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}
