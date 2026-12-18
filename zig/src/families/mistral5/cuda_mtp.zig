//! Mistral 5 built-in MTP-3 speculative drafter, batched verify, and GDP snapshot rollback.
const std = @import("std");
const config_mod = @import("config.zig");
const cuda_api = @import("cuda_api.zig");
const types = @import("cuda_types.zig");
const CUdeviceptr = cuda_api.CUdeviceptr;

pub const MTP_DEPTH: usize = 3;
pub const VERIFY_K: usize = MTP_DEPTH + 1;
pub const MAX_VERIFY_SEQS: usize = 4;
pub const LM_ARGMAX_PARTS: i32 = 256;

pub const MtpWeights = struct {
    linear: types.Fp8Linear = .{},
    norm: CUdeviceptr = 0,
    norm_e: CUdeviceptr = 0,
    norm_h: CUdeviceptr = 0,
    attn_norm: CUdeviceptr = 0,
    mqa: types.SparseMqaWeights = .{},
    ffn_norm: CUdeviceptr = 0,
    moe: types.MoeWeights = .{},
    loaded: bool = false,
};

pub const GdpSnaps = struct {
    s_snaps: CUdeviceptr = 0,
    q_conv_snaps: CUdeviceptr = 0,
    k_conv_snaps: CUdeviceptr = 0,
    v_conv_snaps: CUdeviceptr = 0,
};

pub const MtpRuntime = struct {
    w: MtpWeights = .{},
    kv: types.MqaPool = .{},
    snaps: []GdpSnaps = &.{},
    // Per-slot last accepted base hidden state [num_slots, dim] (bf16).
    slot_base_h: CUdeviceptr = 0,
    // Scratch for MTP forward [MAX_VERIFY_SEQS * VERIFY_K, ...].
    concat_in: CUdeviceptr = 0,
    res_buf: CUdeviceptr = 0,
    h_cur: CUdeviceptr = 0,
    h_next: CUdeviceptr = 0,
    // Saved base hidden states from a verify pass [MAX_VERIFY_SEQS * VERIFY_K, dim] (bf16).
    verify_base_h: CUdeviceptr = 0,
    // Fused LM-head partial argmax buffers [MAX_VERIFY_SEQS * VERIFY_K, LM_ARGMAX_PARTS].
    part_vals: CUdeviceptr = 0,
    part_ids: CUdeviceptr = 0,
    // Device buffers for MTP step inputs.
    d_mtp_tids: CUdeviceptr = 0,
    d_mtp_slots: CUdeviceptr = 0,
    d_mtp_pos: CUdeviceptr = 0,
    d_mtp_out_ids: CUdeviceptr = 0,
    d_all_drafts: CUdeviceptr = 0,
    draft_logits: CUdeviceptr = 0,
    d_sample_out: CUdeviceptr = 0,
    d_sample_nacc: CUdeviceptr = 0,
    prev_chunk_h: CUdeviceptr = 0,
};

pub fn resolveMtpTarget(mtp: *MtpRuntime, cfg: *const config_mod.Config, name: []const u8) ?types.Target {
    if (std.mem.endsWith(u8, name, ".qscale_weight")) return null;
    if (std.mem.eql(u8, name, "mtp_linear.weight")) {
        mtp.w.loaded = true;
        return .{ .quant_fp8 = &mtp.w.linear };
    }
    if (std.mem.eql(u8, name, "mtp_norm.weight")) return .{ .alloc_into = &mtp.w.norm };
    if (std.mem.eql(u8, name, "mtp_norm_e.weight")) return .{ .alloc_into = &mtp.w.norm_e };
    if (std.mem.eql(u8, name, "mtp_norm_h.weight")) return .{ .alloc_into = &mtp.w.norm_h };

    if (!std.mem.startsWith(u8, name, "mtp_layers.0.")) return null;
    const sub = name["mtp_layers.0.".len..];

    if (std.mem.startsWith(u8, sub, "experts.")) {
        const erest = sub["experts.".len..];
        const edot = std.mem.indexOfScalar(u8, erest, '.') orelse return null;
        const e = std.fmt.parseInt(usize, erest[0..edot], 10) catch return null;
        const esub = erest[edot + 1 ..];
        const hidden_e: usize = cfg.moe.expert_hidden_dim;
        const latent: usize = cfg.moe.expert_latent_dim;
        if (std.mem.eql(u8, esub, "w1.weight")) return .{ .copy_at = mtp.w.moe.w1_codes + e * hidden_e * (latent / 2) };
        if (std.mem.eql(u8, esub, "w1.weight_scale")) return .{ .copy_at = mtp.w.moe.w1_scales + e * hidden_e * (latent / 32) };
        if (std.mem.eql(u8, esub, "w2.weight")) return .{ .copy_at = mtp.w.moe.w2_codes + e * latent * (hidden_e / 2) };
        if (std.mem.eql(u8, esub, "w2.weight_scale")) return .{ .copy_at = mtp.w.moe.w2_scales + e * latent * (hidden_e / 32) };
        return null;
    }

    if (std.mem.eql(u8, sub, "attention_norm.weight")) return .{ .alloc_into = &mtp.w.attn_norm };
    if (std.mem.eql(u8, sub, "attention.wq.weight")) return .{ .quant_fp8 = &mtp.w.mqa.wq };
    if (std.mem.eql(u8, sub, "attention.wk.weight")) return .{ .quant_fp8 = &mtp.w.mqa.wk };
    if (std.mem.eql(u8, sub, "attention.wv.weight")) return .{ .quant_fp8 = &mtp.w.mqa.wv };
    if (std.mem.eql(u8, sub, "attention.wo.weight")) return .{ .quant_fp8 = &mtp.w.mqa.wo };
    if (std.mem.eql(u8, sub, "ffn_norm.weight")) return .{ .alloc_into = &mtp.w.ffn_norm };
    if (std.mem.eql(u8, sub, "shortcut_moe_pre_norm.weight")) return .{ .alloc_into = &mtp.w.moe.shortcut_pre_norm };
    if (std.mem.eql(u8, sub, "gate.weight")) return .{ .alloc_into = &mtp.w.moe.gate };
    if (std.mem.eql(u8, sub, "router_biases")) return .{ .alloc_into = &mtp.w.moe.router_biases };
    if (std.mem.eql(u8, sub, "routed_expert_down_proj.weight")) return .{ .quant_fp8 = &mtp.w.moe.down_proj };
    if (std.mem.eql(u8, sub, "routed_expert_norm.weight")) return .{ .alloc_into = &mtp.w.moe.expert_norm };
    if (std.mem.eql(u8, sub, "routed_expert_up_proj.weight")) return .{ .quant_fp8 = &mtp.w.moe.up_proj };
    if (std.mem.eql(u8, sub, "shared_experts.w1.weight")) return .{ .quant_fp8 = &mtp.w.moe.shared_w1 };
    if (std.mem.eql(u8, sub, "shared_experts.w2.weight")) return .{ .quant_fp8 = &mtp.w.moe.shared_w2 };
    return null;
}

pub fn preallocExperts(eng: anytype) !void {
    const cfg = &eng.cfg;
    const E: usize = cfg.moe.num_experts;
    const hidden_e: usize = cfg.moe.expert_hidden_dim;
    const latent: usize = cfg.moe.expert_latent_dim;
    eng.mtp.w.moe.w1_codes = try eng.trackAlloc(E * hidden_e * (latent / 2));
    eng.mtp.w.moe.w1_scales = try eng.trackAlloc(E * hidden_e * (latent / 32));
    eng.mtp.w.moe.w2_codes = try eng.trackAlloc(E * latent * (hidden_e / 2));
    eng.mtp.w.moe.w2_scales = try eng.trackAlloc(E * latent * (hidden_e / 32));
}

pub fn allocRuntime(eng: anytype) !void {
    const cfg = &eng.cfg;
    const ns: usize = eng.num_slots;
    const max_b: usize = MAX_VERIFY_SEQS * VERIFY_K;
    const max_m: usize = @max(max_b, types.MAX_PREFILL_CHUNK);
    const dim: usize = cfg.dim;

    eng.mtp.kv.k_pool = try eng.trackAlloc(ns * @as(usize, eng.max_seq) * cfg.head_dim);
    eng.mtp.kv.ks_pool = try eng.trackAlloc(ns * @as(usize, eng.max_seq) * 4);
    eng.mtp.kv.v_pool = try eng.trackAlloc(ns * @as(usize, eng.max_seq) * cfg.head_dim);
    eng.mtp.kv.vs_pool = try eng.trackAlloc(ns * @as(usize, eng.max_seq) * 4);

    eng.mtp.snaps = try eng.a.alloc(GdpSnaps, eng.gdp_pools.len);
    const q_dim: usize = cfg.gdp.n_qk_heads * cfg.gdp.qk_head_dim;
    const k_dim: usize = q_dim * cfg.gdp.num_householder;
    const v_dim: usize = cfg.gdp.n_v_heads * cfg.gdp.v_head_dim * cfg.gdp.num_householder;
    const s_elems: usize = @as(usize, cfg.gdp.n_qk_heads) * cfg.gdp.qk_head_dim * cfg.gdp.v_head_dim;
    for (eng.mtp.snaps) |*sn| {
        sn.s_snaps = try eng.trackAlloc(max_b * s_elems * 4);
        sn.q_conv_snaps = try eng.trackAlloc(max_b * q_dim * 3 * 2);
        sn.k_conv_snaps = try eng.trackAlloc(max_b * k_dim * 3 * 2);
        sn.v_conv_snaps = try eng.trackAlloc(max_b * v_dim * 3 * 2);
    }

    eng.mtp.slot_base_h = try eng.trackAlloc(ns * dim * 2);
    eng.mtp.concat_in = try eng.trackAlloc(max_m * 2 * dim * 2);
    eng.mtp.res_buf = try eng.trackAlloc(max_m * dim * 2);
    eng.mtp.h_cur = try eng.trackAlloc(max_m * dim * 2);
    eng.mtp.h_next = try eng.trackAlloc(max_m * dim * 2);
    eng.mtp.verify_base_h = try eng.trackAlloc(max_b * dim * 2);
    eng.mtp.part_vals = try eng.trackAlloc(max_b * @as(usize, @intCast(LM_ARGMAX_PARTS)) * 4);
    eng.mtp.part_ids = try eng.trackAlloc(max_b * @as(usize, @intCast(LM_ARGMAX_PARTS)) * 4);
    eng.mtp.d_mtp_tids = try eng.trackAlloc(max_m * 4);
    eng.mtp.d_mtp_slots = try eng.trackAlloc(max_m * 4);
    eng.mtp.d_mtp_pos = try eng.trackAlloc(max_m * 4);
    eng.mtp.d_mtp_out_ids = try eng.trackAlloc(max_m * 4);
    eng.mtp.d_all_drafts = try eng.trackAlloc(MTP_DEPTH * MAX_VERIFY_SEQS * 4);
    eng.mtp.draft_logits = try eng.trackAlloc(MTP_DEPTH * @as(usize, cfg.vocab_size) * 2);
    eng.mtp.d_sample_out = try eng.trackAlloc(VERIFY_K * 4);
    eng.mtp.d_sample_nacc = try eng.trackAlloc(4);
    eng.mtp.prev_chunk_h = try eng.trackAlloc(dim * 2);
}

pub fn launchFusedLmHeadArgmax(eng: anytype, x_ptr: CUdeviceptr, out_ids_ptr: CUdeviceptr, B: i32) !void {
    const dim: i32 = @intCast(eng.cfg.dim);
    const vocab: i32 = @intCast(eng.cfg.vocab_size);
    var pw = eng.lm_head.w;
    var psc = eng.lm_head.scale;
    var px = x_ptr;
    var pv = eng.mtp.part_vals;
    var pi = eng.mtp.part_ids;
    var pb = B;
    var pvoc = vocab;
    var pk = dim;
    var pnp = LM_ARGMAX_PARTS;
    var args1 = [_]?*anyopaque{ &pw, &psc, &px, &pv, &pi, &pb, &pvoc, &pk, &pnp };
    const gy: u32 = @intCast(@divTrunc(B + 7, 8));
    try eng.cuda.launchOn(eng.stream, eng.k.fp8_lm_head_argmax_part, .{ @intCast(LM_ARGMAX_PARTS), gy, 1 }, .{ 128, 1, 1 }, 0, &args1);

    var po = out_ids_ptr;
    var args2 = [_]?*anyopaque{ &pv, &pi, &po, &pb, &pnp };
    try eng.cuda.launchOn(eng.stream, eng.k.argmax_reduce, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args2);
}

/// Runs one batched MTP layer step on B rows: (d_mtp_tids, h_in_ptr) at (d_mtp_slots, d_mtp_pos) -> h_out_ptr.
pub fn recordMtpLayer(eng: anytype, h_in_ptr: CUdeviceptr, h_out_ptr: CUdeviceptr, B: i32, compute_argmax: bool) !void {
    const dim: i32 = @intCast(eng.cfg.dim);
    const w = &eng.mtp.w;
    // 1. concat(rms_norm(emb[tid], norm_e), rms_norm(h, norm_h)) -> concat_in [B, 2*dim]
    {
        var pe = eng.tok_embeddings;
        var ph = h_in_ptr;
        var pne = w.norm_e;
        var pnh = w.norm_h;
        var po = eng.mtp.concat_in;
        var pt = eng.mtp.d_mtp_tids;
        var pb = B;
        var pd = dim;
        var peps: f32 = eng.cfg.norm_eps;
        var args = [_]?*anyopaque{ &pe, &ph, &pne, &pnh, &po, &pt, &pb, &pd, &peps };
        try eng.cuda.launchOn(eng.stream, eng.k.mtp_prep_input, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 2 * 256 * 4, &args);
    }
    // 2. res_buf = mtp_linear(concat_in) [B, dim]
    try types.gemmFp8(eng, w.linear, eng.mtp.concat_in, eng.mtp.res_buf, B, dim, 2 * dim);

    // 3. Pre-norms on res_buf BEFORE attention (both attn_norm and shortcut_moe_pre_norm!)
    {
        var px = eng.mtp.res_buf;
        var pw = w.attn_norm;
        var po = eng.norm_buf;
        var pb = B;
        var pd = dim;
        var peps: f32 = eng.cfg.norm_eps;
        var args = [_]?*anyopaque{ &px, &pw, &po, &pb, &pd, &peps };
        try eng.cuda.launchOn(eng.stream, eng.k.rms_norm, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 256 * 4, &args);
    }
    {
        var px = eng.mtp.res_buf;
        var pw = w.moe.shortcut_pre_norm;
        var po = eng.shortcut_buf;
        var pb = B;
        var pd = dim;
        var peps: f32 = eng.cfg.norm_eps;
        var args = [_]?*anyopaque{ &px, &pw, &po, &pb, &pd, &peps };
        try eng.cuda.launchOn(eng.stream, eng.k.rms_norm, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 256 * 4, &args);
    }

    // 4. Sparse MQA with MTP's own FP8 KV cache
    const q_total: i32 = @intCast(eng.cfg.n_heads * eng.cfg.head_dim);
    const hd: i32 = @intCast(eng.cfg.head_dim);
    try types.gemmFp8(eng, w.mqa.wq, eng.norm_buf, eng.mqa_q, B, q_total, dim);
    try types.gemmFp8Reuse(eng, w.mqa.wk, eng.norm_buf, eng.mqa_k, B, hd, dim);
    try types.gemmFp8Reuse(eng, w.mqa.wv, eng.norm_buf, eng.mqa_v, B, hd, dim);
    {
        var pk = eng.mqa_k;
        var pv = eng.mqa_v;
        var pkc = eng.mtp.kv.k_pool;
        var pks = eng.mtp.kv.ks_pool;
        var pvc = eng.mtp.kv.v_pool;
        var pvs = eng.mtp.kv.vs_pool;
        var psl = eng.mtp.d_mtp_slots;
        var ppos = eng.mtp.d_mtp_pos;
        var pB = B;
        var pms: i32 = @intCast(eng.max_seq);
        var phd = hd;
        var args = [_]?*anyopaque{ &pk, &pv, &pkc, &pks, &pvc, &pvs, &psl, &ppos, &pB, &pms, &phd };
        try eng.cuda.launchOn(eng.stream, eng.k.kv_write_fp8_batch, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    {
        var pq = eng.mqa_q;
        var pkc = eng.mtp.kv.k_pool;
        var pks = eng.mtp.kv.ks_pool;
        var pvc = eng.mtp.kv.v_pool;
        var pvs = eng.mtp.kv.vs_pool;
        var po = eng.mqa_out;
        var psl = eng.mtp.d_mtp_slots;
        var ppos = eng.mtp.d_mtp_pos;
        var pB = B;
        var pms: i32 = @intCast(eng.max_seq);
        var pnh: i32 = @intCast(eng.cfg.n_heads);
        var phd = hd;
        var ptk: i32 = @intCast(eng.cfg.dsa.topk);
        var pscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.cfg.head_dim)));
        if (B >= 32 and eng.cfg.n_heads == 16 and eng.cfg.head_dim == 256) {
            var args = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &po, &psl, &ppos, &pB, &pms, &pnh, &ptk, &pscale };
            try eng.cuda.launchOn(eng.stream, eng.k.sparse_mqa_fp8_tc, .{ @intCast(@divTrunc(B + 1, 2)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
        } else {
            var args = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &po, &psl, &ppos, &pB, &pms, &pnh, &phd, &ptk, &pscale };
            try eng.cuda.launchOn(eng.stream, eng.k.sparse_mqa_fp8_tiled, .{ (eng.cfg.n_heads + 7) / 8, @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &args);
        }
    }
    try types.gemmFp8(eng, w.mqa.wo, eng.mqa_out, eng.mixer_out, B, dim, q_total);

    // 5. Fused residual add + post-attention ffn_norm: res_buf += mixer_out; ffn_in = rms_norm(res_buf)
    {
        var pr = eng.mtp.res_buf;
        var px = eng.mixer_out;
        var pw = w.ffn_norm;
        var po = eng.ffn_in;
        var pb = B;
        var pd = dim;
        var peps: f32 = eng.cfg.norm_eps;
        var args = [_]?*anyopaque{ &pr, &px, &pw, &po, &pb, &pd, &peps };
        try eng.cuda.launchOn(eng.stream, eng.k.add_rms_norm, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 256 * 4, &args);
    }

    // 6. Shortcut Latent MXFP4 MoE + shared expert
    try eng.recordMoeWeights(&w.moe, B, dim);

    // 7. Fused final residual add + mtp_norm -> h_out_ptr
    {
        var pr = eng.mtp.res_buf;
        var px = eng.ffn_out;
        var pw = w.norm;
        var po = h_out_ptr;
        var pb = B;
        var pd = dim;
        var peps: f32 = eng.cfg.norm_eps;
        var args = [_]?*anyopaque{ &pr, &px, &pw, &po, &pb, &pd, &peps };
        try eng.cuda.launchOn(eng.stream, eng.k.add_rms_norm, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 256 * 4, &args);
    }

    if (compute_argmax) {
        try launchFusedLmHeadArgmax(eng, h_out_ptr, eng.mtp.d_mtp_out_ids, B);
    }
}

/// Restores GDP state + conv pools for `slot` from snapshot `accept_idx` (0..VERIFY_K-1).
pub fn rollbackSlot(eng: anytype, slot: usize, seq_idx: usize, accept_idx: usize) !void {
    if (accept_idx + 1 >= VERIFY_K) return;
    const nh: i32 = @intCast(eng.cfg.gdp.n_qk_heads);
    const total: u32 = @intCast(@as(usize, eng.cfg.gdp.n_qk_heads) * 64 * 128);
    const gx: u32 = (total + 255) / 256;
    for (eng.gdp_pools, eng.mtp.snaps) |gp, sn| {
        var ps = gp.s_pool;
        var pq = gp.q_conv_pool;
        var pk = gp.k_conv_pool;
        var pv = gp.v_conv_pool;
        var pss = sn.s_snaps;
        var pqs = sn.q_conv_snaps;
        var pks = sn.k_conv_snaps;
        var pvs = sn.v_conv_snaps;
        var psl: i32 = @intCast(slot);
        var pseq: i32 = @intCast(seq_idx);
        var pacc: i32 = @intCast(accept_idx);
        var pst: i32 = @intCast(VERIFY_K);
        var pnh = nh;
        var args = [_]?*anyopaque{ &ps, &pq, &pk, &pv, &pss, &pqs, &pks, &pvs, &psl, &pseq, &pacc, &pst, &pnh };
        try eng.cuda.launchOn(eng.stream, eng.k.gdp_rollback_snap, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
}

/// Runs fused 3-step MTP draft + 4-token base verify in one CUDA Graph launch for S<=4 greedy slots.
pub fn forwardMtpBatch(
    self: anytype,
    slots: []const i32,
    cur_tokens: []const i32,
    positions: []const i32,
    out_tokens: *[MAX_VERIFY_SEQS][VERIFY_K]u32,
    out_counts: *[MAX_VERIFY_SEQS]usize,
) !void {
    const S = slots.len;
    const dim_bytes: usize = self.cfg.dim * 2;
    var step_pos: [MAX_VERIFY_SEQS]i32 = undefined;
    var v_tids: [MAX_VERIFY_SEQS * VERIFY_K]i32 = @splat(0);
    var v_slots: [MAX_VERIFY_SEQS * VERIFY_K]i32 = undefined;
    var v_pos: [MAX_VERIFY_SEQS * VERIFY_K]i32 = undefined;

    for (0..S) |i| {
        const sl: usize = @intCast(slots[i]);
        try self.cuda.dtodAsync(self.mtp.h_cur + i * dim_bytes, self.mtp.slot_base_h + sl * dim_bytes, dim_bytes, self.stream);
        step_pos[i] = positions[i] - 1;
        v_tids[i * VERIFY_K] = cur_tokens[i];
        for (0..VERIFY_K) |k| {
            v_slots[i * VERIFY_K + k] = slots[i];
            v_pos[i * VERIFY_K + k] = positions[i] + @as(i32, @intCast(k));
        }
    }
    const total = S * VERIFY_K;
    try self.cuda.htodAsync(self.mtp.d_mtp_slots, std.mem.sliceAsBytes(slots), self.stream);
    try self.cuda.htodAsync(self.mtp.d_mtp_tids, std.mem.sliceAsBytes(cur_tokens), self.stream);
    try self.cuda.htodAsync(self.mtp.d_mtp_pos, std.mem.sliceAsBytes(step_pos[0..S]), self.stream);
    try self.cuda.htodAsync(self.d_seq_slots, std.mem.sliceAsBytes(slots), self.stream);
    try self.cuda.htodAsync(self.d_token_ids, std.mem.sliceAsBytes(v_tids[0..total]), self.stream);
    try self.cuda.htodAsync(self.d_slot_ids, std.mem.sliceAsBytes(v_slots[0..total]), self.stream);
    try self.cuda.htodAsync(self.d_positions, std.mem.sliceAsBytes(v_pos[0..total]), self.stream);

    try cuda_api.check(self.cuda.cuGraphLaunch(self.verify_graphs[S - 1].?, self.stream));

    var all_drafts: [MTP_DEPTH * MAX_VERIFY_SEQS]i32 = undefined;
    var preds: [MAX_VERIFY_SEQS * VERIFY_K]i32 = undefined;
    try self.cuda.dtohAsync(std.mem.sliceAsBytes(all_drafts[0 .. MTP_DEPTH * S]), self.mtp.d_all_drafts, self.stream);
    try self.cuda.dtohAsync(std.mem.sliceAsBytes(preds[0..total]), self.argmax_buf, self.stream);
    try self.cuda.syncStream(self.stream);

    var r_tids: [MAX_VERIFY_SEQS * MTP_DEPTH]i32 = undefined;
    var r_slots: [MAX_VERIFY_SEQS * MTP_DEPTH]i32 = undefined;
    var r_pos: [MAX_VERIFY_SEQS * MTP_DEPTH]i32 = undefined;
    var r_cnt: usize = 0;

    for (0..S) |i| {
        const sl: usize = @intCast(slots[i]);
        var n_acc: usize = 0;
        while (n_acc < MTP_DEPTH) : (n_acc += 1) {
            const d_tok = all_drafts[n_acc * S + i];
            if (preds[i * VERIFY_K + n_acc] != d_tok) break;
            out_tokens[i][n_acc] = @intCast(d_tok);
        }
        out_tokens[i][n_acc] = @intCast(preds[i * VERIFY_K + n_acc]);
        out_counts[i] = n_acc + 1;

        try rollbackSlot(self, sl, i, n_acc);
        const base_h_src = self.mtp.verify_base_h + (i * VERIFY_K + n_acc) * dim_bytes;
        try self.cuda.dtodAsync(self.mtp.slot_base_h + sl * dim_bytes, base_h_src, dim_bytes, self.stream);

        for (0..n_acc) |j| {
            r_tids[r_cnt] = all_drafts[j * S + i];
            r_slots[r_cnt] = slots[i];
            r_pos[r_cnt] = positions[i] + @as(i32, @intCast(j));
            try self.cuda.dtodAsync(
                self.mtp.h_cur + r_cnt * dim_bytes,
                self.mtp.verify_base_h + (i * VERIFY_K + j) * dim_bytes,
                dim_bytes,
                self.stream,
            );
            r_cnt += 1;
        }
    }
    if (r_cnt > 0) {
        try self.cuda.htodAsync(self.mtp.d_mtp_tids, std.mem.sliceAsBytes(r_tids[0..r_cnt]), self.stream);
        try self.cuda.htodAsync(self.mtp.d_mtp_slots, std.mem.sliceAsBytes(r_slots[0..r_cnt]), self.stream);
        try self.cuda.htodAsync(self.mtp.d_mtp_pos, std.mem.sliceAsBytes(r_pos[0..r_cnt]), self.stream);
        try recordMtpLayer(self, self.mtp.h_cur, self.mtp.h_next, @intCast(r_cnt), false);
        try self.cuda.syncStream(self.stream);
    }
}

/// Lossless sampled MTP-3 speculative decode for B==1 (temperature > 0, top_p >= 0.999, any min_p).
pub fn forwardMtpSampled(
    self: anytype,
    slot: i32,
    cur_token: i32,
    pos: i32,
    temp: f32,
    top_p: f32,
    min_p: f32,
    rng: *std.Random.DefaultPrng,
    out_tokens: *[VERIFY_K]u32,
    out_count: *usize,
) !void {
    const sl: usize = @intCast(slot);
    const dim_bytes: usize = self.cfg.dim * 2;
    const vocab: usize = self.cfg.vocab_size;
    const vocab_bytes: usize = vocab * 2;

    try self.cuda.dtodAsync(self.mtp.h_cur, self.mtp.slot_base_h + sl * dim_bytes, dim_bytes, self.stream);
    const step_pos = [_]i32{pos - 1};
    const sl_arr = [_]i32{slot};
    const ct_arr = [_]i32{cur_token};
    var v_tids: [VERIFY_K]i32 = .{ cur_token, 0, 0, 0 };
    var v_slots: [VERIFY_K]i32 = .{ slot, slot, slot, slot };
    var v_pos: [VERIFY_K]i32 = .{ pos, pos + 1, pos + 2, pos + 3 };

    try self.cuda.htodAsync(self.mtp.d_mtp_slots, std.mem.sliceAsBytes(&sl_arr), self.stream);
    try self.cuda.htodAsync(self.mtp.d_mtp_tids, std.mem.sliceAsBytes(&ct_arr), self.stream);
    try self.cuda.htodAsync(self.mtp.d_mtp_pos, std.mem.sliceAsBytes(&step_pos), self.stream);
    try self.cuda.htodAsync(self.d_seq_slots, std.mem.sliceAsBytes(&sl_arr), self.stream);
    try self.cuda.htodAsync(self.d_token_ids, std.mem.sliceAsBytes(&v_tids), self.stream);
    try self.cuda.htodAsync(self.d_slot_ids, std.mem.sliceAsBytes(&v_slots), self.stream);
    try self.cuda.htodAsync(self.d_positions, std.mem.sliceAsBytes(&v_pos), self.stream);

    // 1. Draft 3 tokens on GPU with sampled logits saved in mtp.draft_logits[0..2].
    const t_arr = [_]f32{temp};
    const tp_arr = [_]f32{top_p};
    const mp_arr = [_]f32{min_p};
    var sd_arrs: [MTP_DEPTH][1]u64 = undefined;
    for (0..MTP_DEPTH) |d| sd_arrs[d] = .{rng.random().int(u64)};
    for (0..MTP_DEPTH) |d| {
        const h_in = if (d % 2 == 0) self.mtp.h_cur else self.mtp.h_next;
        const h_out = if (d % 2 == 0) self.mtp.h_next else self.mtp.h_cur;
        try recordMtpLayer(self, h_in, h_out, 1, false);
        const dl_ptr = self.mtp.draft_logits + d * vocab_bytes;
        try types.gemmFp8(self, self.lm_head, h_out, dl_ptr, 1, @intCast(vocab), @intCast(self.cfg.dim));
        try types.launchSampleTopp(self, dl_ptr, &t_arr, &tp_arr, &mp_arr, &sd_arrs[d], self.mtp.d_mtp_out_ids, 1);
        var pdo = self.mtp.d_mtp_out_ids;
        var pmt = self.mtp.d_mtp_tids;
        var pmp = self.mtp.d_mtp_pos;
        var pvt = self.d_token_ids;
        var pad = self.mtp.d_all_drafts;
        var pS: i32 = 1;
        var pst: i32 = @intCast(d);
        var args = [_]?*anyopaque{ &pdo, &pmt, &pmp, &pvt, &pad, &pS, &pst };
        try self.cuda.launchOn(self.stream, self.k.mtp_advance_step, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &args);
    }

    // 2. Run 4-token base verify CUDA Graph writing logits_buf[0..3].
    try cuda_api.check(self.cuda.cuGraphLaunch(self.verify_sampled_graph.?, self.stream));

    // 3. Exact GPU speculative rejection sampling (copies only 20 bytes back to CPU!).
    {
        var pdl = self.mtp.draft_logits;
        var pbl = self.logits_buf;
        var pdi = self.mtp.d_all_drafts;
        var pt = temp;
        var pmp = min_p;
        var psd: u64 = rng.random().int(u64);
        var pot = self.mtp.d_sample_out;
        var pna = self.mtp.d_sample_nacc;
        var pv: i32 = @intCast(vocab);
        var args = [_]?*anyopaque{ &pdl, &pbl, &pdi, &pt, &pmp, &psd, &pot, &pna, &pv };
        try self.cuda.launchOn(self.stream, self.k.mtp_verify_sample, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }

    var h_toks: [VERIFY_K]i32 = undefined;
    var h_nacc: i32 = 0;
    try self.cuda.dtohAsync(std.mem.sliceAsBytes(&h_toks), self.mtp.d_sample_out, self.stream);
    try self.cuda.dtohAsync(std.mem.asBytes(&h_nacc), self.mtp.d_sample_nacc, self.stream);
    try self.cuda.syncStream(self.stream);

    const n_acc: usize = @intCast(@max(0, @min(h_nacc, @as(i32, @intCast(MTP_DEPTH)))));
    for (0..n_acc + 1) |k| out_tokens[k] = @intCast(h_toks[k]);
    out_count.* = n_acc + 1;

    try rollbackSlot(self, sl, 0, n_acc);
    try self.cuda.dtodAsync(self.mtp.slot_base_h + sl * dim_bytes, self.mtp.verify_base_h + n_acc * dim_bytes, dim_bytes, self.stream);
    if (n_acc > 0) {
        var r_tids: [MTP_DEPTH]i32 = undefined;
        var r_slots: [MTP_DEPTH]i32 = undefined;
        var r_pos: [MTP_DEPTH]i32 = undefined;
        for (0..n_acc) |j| {
            r_tids[j] = h_toks[j];
            r_slots[j] = slot;
            r_pos[j] = pos + @as(i32, @intCast(j));
            try self.cuda.dtodAsync(self.mtp.h_cur + j * dim_bytes, self.mtp.verify_base_h + j * dim_bytes, dim_bytes, self.stream);
        }
        try self.cuda.htodAsync(self.mtp.d_mtp_tids, std.mem.sliceAsBytes(r_tids[0..n_acc]), self.stream);
        try self.cuda.htodAsync(self.mtp.d_mtp_slots, std.mem.sliceAsBytes(r_slots[0..n_acc]), self.stream);
        try self.cuda.htodAsync(self.mtp.d_mtp_pos, std.mem.sliceAsBytes(r_pos[0..n_acc]), self.stream);
        try recordMtpLayer(self, self.mtp.h_cur, self.mtp.h_next, @intCast(n_acc), false);
        try self.cuda.syncStream(self.stream);
    }
}
