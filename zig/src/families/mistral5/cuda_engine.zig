//! Mistral 5 batched M=B continuous decode, chunked prefill, and MTP-3 verify CUDA engine.
const std = @import("std");
const config_mod = @import("config.zig");
const cuda_api = @import("cuda_api.zig");
const types = @import("cuda_types.zig");
const mtp_mod = @import("cuda_mtp.zig");
const Allocator = std.mem.Allocator;
const Cuda = cuda_api.Cuda;
const CUdeviceptr = cuda_api.CUdeviceptr;
const CUstream = cuda_api.CUstream;

pub const Fp8Linear = types.Fp8Linear;
pub const Kernels = types.Kernels;
pub const WideConnWeights = types.WideConnWeights;
pub const LayerWeights = types.LayerWeights;
pub const GdpPool = types.GdpPool;
pub const MqaPool = types.MqaPool;
pub const MAX_PREFILL_CHUNK = types.MAX_PREFILL_CHUNK;
pub const MAX_DECODE_SLOTS = types.MAX_DECODE_SLOTS;
pub const MTP_DEPTH = mtp_mod.MTP_DEPTH;
pub const VERIFY_K = mtp_mod.VERIFY_K;
pub const MAX_VERIFY_SEQS = mtp_mod.MAX_VERIFY_SEQS;

pub const Engine = struct {
    a: Allocator,
    cuda: Cuda,
    stream: CUstream,
    k: Kernels,
    cfg: config_mod.Config,
    max_seq: u32,
    num_slots: u32,

    tok_embeddings: CUdeviceptr = 0,
    readout_logit: CUdeviceptr = 0,
    final_norm: CUdeviceptr = 0,
    lm_head: Fp8Linear = .{},

    layers: []LayerWeights,
    gdp_pools: []GdpPool,
    mqa_pools: []MqaPool,
    decode_graphs: []?cuda_api.CUgraphExec,
    verify_graphs: [MAX_VERIFY_SEQS]?cuda_api.CUgraphExec = @splat(null),
    mtp: mtp_mod.MtpRuntime = .{},
    allocs: std.ArrayList(CUdeviceptr) = .empty,

    d_token_ids: CUdeviceptr = 0,
    d_slot_ids: CUdeviceptr = 0,
    d_seq_slots: CUdeviceptr = 0,
    d_positions: CUdeviceptr = 0,
    streams: CUdeviceptr = 0,
    norm_buf: CUdeviceptr = 0,
    shortcut_buf: CUdeviceptr = 0,
    mixer_out: CUdeviceptr = 0,
    ffn_in: CUdeviceptr = 0,
    ffn_out: CUdeviceptr = 0,
    shared_out: CUdeviceptr = 0,
    routed_out: CUdeviceptr = 0,
    dense_inter: CUdeviceptr = 0,
    gdp_q: CUdeviceptr = 0,
    gdp_k: CUdeviceptr = 0,
    gdp_v: CUdeviceptr = 0,
    gdp_q_c: CUdeviceptr = 0,
    gdp_k_c: CUdeviceptr = 0,
    gdp_v_c: CUdeviceptr = 0,
    gdp_gate: CUdeviceptr = 0,
    gdp_decay_logit: CUdeviceptr = 0,
    gdp_beta_logit: CUdeviceptr = 0,
    gdp_g: CUdeviceptr = 0,
    gdp_out: CUdeviceptr = 0,
    gdp_norm_out: CUdeviceptr = 0,
    mqa_q: CUdeviceptr = 0,
    mqa_k: CUdeviceptr = 0,
    mqa_v: CUdeviceptr = 0,
    mqa_out: CUdeviceptr = 0,
    router_logits: CUdeviceptr = 0,
    top_ids: CUdeviceptr = 0,
    top_weights: CUdeviceptr = 0,
    latent_in: CUdeviceptr = 0,
    moe_inter: CUdeviceptr = 0,
    latent_out: CUdeviceptr = 0,
    latent_norm: CUdeviceptr = 0,
    logits_buf: CUdeviceptr = 0,
    argmax_buf: CUdeviceptr = 0,

    pub fn trackAlloc(self: *Engine, bytes: usize) !CUdeviceptr {
        const ptr = try self.cuda.alloc(bytes);
        errdefer self.cuda.free(ptr);
        try self.allocs.append(self.a, ptr);
        return ptr;
    }

    pub fn load(io: std.Io, a: Allocator, dir: []const u8, cubin_path: []const u8, max_seq: u32) !Engine {
        return loadWithSlots(io, a, dir, cubin_path, max_seq, 1);
    }

    pub fn loadWithSlots(io: std.Io, a: Allocator, dir: []const u8, cubin_path: []const u8, max_seq: u32, num_slots: u32) !Engine {
        const clamped_slots = @min(@max(num_slots, 1), @as(u32, MAX_DECODE_SLOTS));
        var cfg = try config_mod.Config.load(io, a, dir);
        errdefer cfg.deinit(a);

        var cuda = try Cuda.init(0);
        errdefer cuda.deinit();
        const stream = try cuda.createStream();

        const cubin = try std.Io.Dir.cwd().readFileAlloc(io, cubin_path, a, .limited(16 << 20));
        defer a.free(cubin);
        const kernels = try Kernels.load(&cuda, cubin);

        const layers = try a.alloc(LayerWeights, cfg.layers.len);
        errdefer a.free(layers);
        var n_gdp: usize = 0;
        var n_mqa: usize = 0;
        for (cfg.layers, 0..) |spec, i| {
            layers[i] = .{ .spec = spec };
            if (spec.mixer == .gdp) {
                layers[i].gdp_pool_idx = n_gdp;
                n_gdp += 1;
            } else if (spec.mixer == .sparse_mqa) {
                layers[i].mqa_pool_idx = n_mqa;
                n_mqa += 1;
            }
        }

        const gdp_pools = try a.alloc(GdpPool, n_gdp);
        errdefer a.free(gdp_pools);
        const mqa_pools = try a.alloc(MqaPool, n_mqa);
        errdefer a.free(mqa_pools);
        const decode_graphs = try a.alloc(?cuda_api.CUgraphExec, clamped_slots);
        errdefer a.free(decode_graphs);
        @memset(decode_graphs, null);

        var self = Engine{
            .a = a,
            .cuda = cuda,
            .stream = stream,
            .k = kernels,
            .cfg = cfg,
            .max_seq = max_seq,
            .num_slots = clamped_slots,
            .layers = layers,
            .gdp_pools = gdp_pools,
            .mqa_pools = mqa_pools,
            .decode_graphs = decode_graphs,
        };
        errdefer self.deinit();

        const E: usize = cfg.moe.num_experts;
        const hidden_e: usize = cfg.moe.expert_hidden_dim;
        const latent: usize = cfg.moe.expert_latent_dim;
        for (self.layers) |*l| {
            if (l.spec.ffn == .moe) {
                l.moe.w1_codes = try self.trackAlloc(E * hidden_e * (latent / 2));
                l.moe.w1_scales = try self.trackAlloc(E * hidden_e * (latent / 32));
                l.moe.w2_codes = try self.trackAlloc(E * latent * (hidden_e / 2));
                l.moe.w2_scales = try self.trackAlloc(E * latent * (hidden_e / 32));
            }
        }
        try mtp_mod.preallocExperts(&self);
        try types.loadShards(&self, io, dir);
        try types.allocRuntimeBuffers(&self);
        self.d_seq_slots = try self.trackAlloc(MAX_PREFILL_CHUNK * 4);
        try mtp_mod.allocRuntime(&self);
        try self.resetState();
        try self.captureGraphs();
        return self;
    }

    pub fn deinit(self: *Engine) void {
        for (self.decode_graphs) |mg| if (mg) |g| {
            _ = self.cuda.cuGraphExecDestroy(g);
        };
        for (self.verify_graphs) |mg| if (mg) |g| {
            _ = self.cuda.cuGraphExecDestroy(g);
        };
        if (self.mtp.snaps.len > 0) self.a.free(self.mtp.snaps);
        self.a.free(self.decode_graphs);
        self.a.free(self.gdp_pools);
        self.a.free(self.mqa_pools);
        if (self.stream != null) _ = self.cuda.cuStreamDestroy_v2(self.stream);
        for (self.allocs.items) |ptr| self.cuda.free(ptr);
        self.allocs.deinit(self.a);
        self.a.free(self.layers);
        self.cfg.deinit(self.a);
        self.cuda.deinit();
        self.* = undefined;
    }

    pub fn resetState(self: *Engine) !void {
        for (0..self.num_slots) |s| try self.resetSlot(s);
    }

    pub fn resetSlot(self: *Engine, slot: usize) !void {
        const q_dim: usize = self.cfg.gdp.n_qk_heads * self.cfg.gdp.qk_head_dim;
        const k_dim: usize = q_dim * self.cfg.gdp.num_householder;
        const v_dim: usize = self.cfg.gdp.n_v_heads * self.cfg.gdp.v_head_dim * self.cfg.gdp.num_householder;
        const s_bytes: usize = @as(usize, self.cfg.gdp.n_qk_heads) * self.cfg.gdp.qk_head_dim * self.cfg.gdp.v_head_dim * 4;
        for (self.gdp_pools) |gp| {
            try self.cuda.zero(gp.s_pool + slot * s_bytes, s_bytes);
            try self.cuda.zero(gp.q_conv_pool + slot * q_dim * 3 * 2, q_dim * 3 * 2);
            try self.cuda.zero(gp.k_conv_pool + slot * k_dim * 3 * 2, k_dim * 3 * 2);
            try self.cuda.zero(gp.v_conv_pool + slot * v_dim * 3 * 2, v_dim * 3 * 2);
        }
    }

    fn captureGraphs(self: *Engine) !void {
        for (1..self.num_slots + 1) |bs| {
            try cuda_api.check(self.cuda.cuStreamBeginCapture_v2(self.stream, 0));
            try self.recordBatch(@intCast(bs), 1, false, true, false);
            var graph: cuda_api.CUgraph = undefined;
            try cuda_api.check(self.cuda.cuStreamEndCapture(self.stream, &graph));
            defer _ = self.cuda.cuGraphDestroy(graph);
            var exec: cuda_api.CUgraphExec = undefined;
            try cuda_api.check(self.cuda.cuGraphInstantiateWithFlags(&exec, graph, 0));
            self.decode_graphs[bs - 1] = exec;
        }
        const max_vs = @min(@as(usize, self.num_slots), MAX_VERIFY_SEQS);
        for (1..max_vs + 1) |ns| {
            try cuda_api.check(self.cuda.cuStreamBeginCapture_v2(self.stream, 0));
            // Capture all 3 MTP draft steps + on-GPU advance + 4-token base verify into ONE graph!
            for (0..MTP_DEPTH) |d| {
                const h_in = if (d % 2 == 0) self.mtp.h_cur else self.mtp.h_next;
                const h_out = if (d % 2 == 0) self.mtp.h_next else self.mtp.h_cur;
                try mtp_mod.recordMtpLayer(self, h_in, h_out, @intCast(ns), true);
                var pdo = self.mtp.d_mtp_out_ids;
                var pmt = self.mtp.d_mtp_tids;
                var pmp = self.mtp.d_mtp_pos;
                var pvt = self.d_token_ids;
                var pad = self.mtp.d_all_drafts;
                var pS: i32 = @intCast(ns);
                var pst: i32 = @intCast(d);
                var args = [_]?*anyopaque{ &pdo, &pmt, &pmp, &pvt, &pad, &pS, &pst };
                try self.cuda.launchOn(self.stream, self.k.mtp_advance_step, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &args);
            }
            try self.recordBatch(@intCast(ns), @intCast(VERIFY_K), true, true, true);
            var graph: cuda_api.CUgraph = undefined;
            try cuda_api.check(self.cuda.cuStreamEndCapture(self.stream, &graph));
            defer _ = self.cuda.cuGraphDestroy(graph);
            var exec: cuda_api.CUgraphExec = undefined;
            try cuda_api.check(self.cuda.cuGraphInstantiateWithFlags(&exec, graph, 0));
            self.verify_graphs[ns - 1] = exec;
        }
    }

    fn findLayerByCkpt(self: *Engine, ckpt_idx: usize) ?*LayerWeights {
        for (self.layers) |*l| {
            if (l.spec.ckpt_index == ckpt_idx) return l;
        }
        return null;
    }

    pub fn resolveTarget(self: *Engine, name: []const u8) ?types.Target {
        if (std.mem.eql(u8, name, "tok_embeddings.weight")) return .{ .alloc_into = &self.tok_embeddings };
        if (std.mem.eql(u8, name, "wide_residual_readout.read_logit")) return .{ .alloc_into = &self.readout_logit };
        if (std.mem.eql(u8, name, "norm.weight")) return .{ .alloc_into = &self.final_norm };
        if (std.mem.eql(u8, name, "output.weight")) return .{ .quant_fp8 = &self.lm_head };
        if (std.mem.startsWith(u8, name, "mtp")) return mtp_mod.resolveMtpTarget(&self.mtp, &self.cfg, name);

        if (!std.mem.startsWith(u8, name, "layers.")) return null;
        const rest = name["layers.".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
        const ckpt_idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch return null;
        const l = self.findLayerByCkpt(ckpt_idx) orelse return null;
        return types.resolveLayerTarget(&self.cfg, l, rest[dot + 1 ..]);
    }

    fn recordBatch(self: *Engine, n_seqs: i32, steps_per_seq: i32, write_snaps: bool, compute_logits: bool, fused_argmax: bool) !void {
        const B: i32 = n_seqs * steps_per_seq;
        const dim: i32 = @intCast(self.cfg.dim);
        {
            var p_emb = self.tok_embeddings;
            var p_st = self.streams;
            var p_tids = self.d_token_ids;
            var pb = B;
            var nres: i32 = @intCast(self.cfg.wide_residual.num_residuals);
            var d = dim;
            var args = [_]?*anyopaque{ &p_emb, &p_st, &p_tids, &pb, &nres, &d };
            try self.cuda.launchOn(self.stream, self.k.embed_init_batch, .{ (self.cfg.dim + 255) / 256, @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &args);
        }

        for (self.layers) |*l| {
            if (l.spec.ffn == .moe) {
                try types.wideReadNorm(self, l.moe.shortcut_read_logit, l.moe.shortcut_pre_norm, self.shortcut_buf, B);
            }
            if (l.spec.mixer) |mixer| {
                try types.wideReadNorm(self, l.attn_conn.read_logit, l.attn_norm, self.norm_buf, B);
                switch (mixer) {
                    .gdp => try self.recordGdp(l, n_seqs, steps_per_seq, dim, write_snaps),
                    .sparse_mqa => try self.recordSparseMqa(l, B, dim),
                    else => {},
                }
                try types.wideWrite(self, self.mixer_out, l.attn_conn, B);
            }
            if (l.spec.ffn) |ffn| {
                try types.wideReadNorm(self, l.ffn_conn.read_logit, l.ffn_norm, self.ffn_in, B);
                switch (ffn) {
                    .dense_ffn => {
                        const inter: i32 = @intCast(self.cfg.hidden_dim);
                        try types.gemmFp8(self, l.dense_ffn.w1, self.ffn_in, self.dense_inter, B, inter, dim);
                        try types.clampedRelu2(self, self.dense_inter, self.dense_inter, @as(i64, B) * inter);
                        try types.gemmFp8(self, l.dense_ffn.w2, self.dense_inter, self.ffn_out, B, dim, inter);
                    },
                    .moe => try self.recordMoeWeights(&l.moe, B, dim),
                    else => {},
                }
                try types.wideWrite(self, self.ffn_out, l.ffn_conn, B);
            }
        }

        // Always compute final readout + norm into norm_buf [B, dim] (needed for MTP hidden states).
        try types.wideReadNorm(self, self.readout_logit, self.final_norm, self.norm_buf, B);
        if (write_snaps) {
            try self.cuda.dtodAsync(self.mtp.verify_base_h, self.norm_buf, @as(usize, @intCast(B)) * self.cfg.dim * 2, self.stream);
        }
        if (!compute_logits) return;

        if (fused_argmax) {
            try mtp_mod.launchFusedLmHeadArgmax(self, self.norm_buf, self.argmax_buf, B);
        } else {
            const vocab: i32 = @intCast(self.cfg.vocab_size);
            try types.gemmFp8(self, self.lm_head, self.norm_buf, self.logits_buf, B, vocab, dim);
            var pl = self.logits_buf;
            var po = self.argmax_buf;
            var pb = B;
            var pv = vocab;
            var args = [_]?*anyopaque{ &pl, &po, &pb, &pv };
            try self.cuda.launchOn(self.stream, self.k.argmax_bf16_batch, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        }
    }

    fn recordGdp(self: *Engine, l: *const LayerWeights, n_seqs: i32, steps_per_seq: i32, dim: i32, write_snaps: bool) !void {
        const B: i32 = n_seqs * steps_per_seq;
        const g = &l.gdp;
        const gp = &self.gdp_pools[l.gdp_pool_idx];
        const sn = &self.mtp.snaps[l.gdp_pool_idx];
        const q_dim: i32 = @intCast(self.cfg.gdp.n_qk_heads * self.cfg.gdp.qk_head_dim);
        const k_dim: i32 = q_dim * @as(i32, @intCast(self.cfg.gdp.num_householder));
        const v_dim: i32 = @intCast(self.cfg.gdp.n_v_heads * self.cfg.gdp.v_head_dim * self.cfg.gdp.num_householder);
        const o_dim: i32 = @intCast(self.cfg.gdp.n_v_heads * self.cfg.gdp.v_head_dim);
        const nh: i32 = @intCast(self.cfg.gdp.n_v_heads);
        const nb: i32 = nh * @as(i32, @intCast(self.cfg.gdp.num_householder));

        try types.gemmFp8(self, g.wq, self.norm_buf, self.gdp_q, B, q_dim, dim);
        try types.gemmFp8(self, g.wk, self.norm_buf, self.gdp_k, B, k_dim, dim);
        try types.gemmFp8(self, g.wv, self.norm_buf, self.gdp_v, B, v_dim, dim);
        try types.gemmFp8(self, g.wo_gate, self.norm_buf, self.gdp_gate, B, o_dim, dim);
        try types.gemmBf16(self, g.w_decay, self.norm_buf, self.gdp_decay_logit, B, nh, dim);
        try types.gemmBf16(self, g.w_beta, self.norm_buf, self.gdp_beta_logit, B, nb, dim);
        {
            var ps = gp.s_pool;
            var pqc = gp.q_conv_pool;
            var pkc = gp.k_conv_pool;
            var pvc = gp.v_conv_pool;
            var pss: CUdeviceptr = if (write_snaps) sn.s_snaps else 0;
            var pqs: CUdeviceptr = if (write_snaps) sn.q_conv_snaps else 0;
            var pks: CUdeviceptr = if (write_snaps) sn.k_conv_snaps else 0;
            var pvs: CUdeviceptr = if (write_snaps) sn.v_conv_snaps else 0;
            var pq = self.gdp_q;
            var pk = self.gdp_k;
            var pv = self.gdp_v;
            var pgate = self.gdp_gate;
            var pdec = self.gdp_decay_logit;
            var pbet = self.gdp_beta_logit;
            var pqcw = g.q_conv1d;
            var pkcw = g.k_conv1d;
            var pvcw = g.v_conv1d;
            var palog = g.a_log;
            var pdtb = g.dt_bias;
            var ponw = g.o_norm;
            var po = self.gdp_norm_out;
            var psl = self.d_seq_slots;
            var pns = n_seqs;
            var pst = steps_per_seq;
            var pnh = nh;
            var peps: f32 = self.cfg.norm_eps;
            var args = [_]?*anyopaque{ &ps, &pqc, &pkc, &pvc, &pss, &pqs, &pks, &pvs, &pq, &pk, &pv, &pgate, &pdec, &pbet, &pqcw, &pkcw, &pvcw, &palog, &pdtb, &ponw, &po, &psl, &pns, &pst, &pnh, &peps };
            try self.cuda.launchOn(self.stream, self.k.gdp_chain_fused, .{ self.cfg.gdp.n_qk_heads, @intCast(n_seqs), 1 }, .{ 512, 1, 1 }, 0, &args);
        }
        try types.gemmFp8(self, g.wo, self.gdp_norm_out, self.mixer_out, B, dim, o_dim);
    }

    fn recordSparseMqa(self: *Engine, l: *const LayerWeights, B: i32, dim: i32) !void {
        const m = &l.mqa;
        const mp = &self.mqa_pools[l.mqa_pool_idx];
        const q_total: i32 = @intCast(self.cfg.n_heads * self.cfg.head_dim);
        const hd: i32 = @intCast(self.cfg.head_dim);
        try types.gemmFp8(self, m.wq, self.norm_buf, self.mqa_q, B, q_total, dim);
        try types.gemmFp8(self, m.wk, self.norm_buf, self.mqa_k, B, hd, dim);
        try types.gemmFp8(self, m.wv, self.norm_buf, self.mqa_v, B, hd, dim);
        {
            var pk = self.mqa_k;
            var pv = self.mqa_v;
            var pkc = mp.k_pool;
            var pks = mp.ks_pool;
            var pvc = mp.v_pool;
            var pvs = mp.vs_pool;
            var psl = self.d_slot_ids;
            var ppos = self.d_positions;
            var pB = B;
            var pms: i32 = @intCast(self.max_seq);
            var phd = hd;
            var args = [_]?*anyopaque{ &pk, &pv, &pkc, &pks, &pvc, &pvs, &psl, &ppos, &pB, &pms, &phd };
            try self.cuda.launchOn(self.stream, self.k.kv_write_fp8_batch, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        }
        {
            var pq = self.mqa_q;
            var pkc = mp.k_pool;
            var pks = mp.ks_pool;
            var pvc = mp.v_pool;
            var pvs = mp.vs_pool;
            var po = self.mqa_out;
            var psl = self.d_slot_ids;
            var ppos = self.d_positions;
            var pB = B;
            var pms: i32 = @intCast(self.max_seq);
            var pnh: i32 = @intCast(self.cfg.n_heads);
            var phd = hd;
            var ptk: i32 = @intCast(self.cfg.dsa.topk);
            var pscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.head_dim)));
            var args = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &po, &psl, &ppos, &pB, &pms, &pnh, &phd, &ptk, &pscale };
            try self.cuda.launchOn(self.stream, self.k.sparse_mqa_fp8_batch, .{ self.cfg.n_heads, @intCast(B), 1 }, .{ self.cfg.head_dim, 1, 1 }, self.cfg.head_dim * 4, &args);
        }
        try types.gemmFp8(self, m.wo, self.mqa_out, self.mixer_out, B, dim, q_total);
    }

    pub fn recordMoeWeights(self: *Engine, m: *const types.MoeWeights, B: i32, dim: i32) !void {
        return types.recordMoeWeights(self, m, B, dim);
    }

    pub fn forwardPrefill(
        self: *Engine,
        slot: usize,
        tokens: []const u32,
        temperature: f32,
        top_p: f32,
        rng: ?*std.Random.DefaultPrng,
    ) !u32 {
        try self.resetSlot(slot);
        var off: usize = 0;
        var last_tok: u32 = 0;
        var h_tids: [MAX_PREFILL_CHUNK]i32 = undefined;
        var h_slots: [MAX_PREFILL_CHUNK]i32 = undefined;
        var h_pos: [MAX_PREFILL_CHUNK]i32 = undefined;
        const seq_slot = [_]i32{@intCast(slot)};
        const dim_bytes: usize = self.cfg.dim * 2;
        try self.cuda.htodAsync(self.d_seq_slots, std.mem.sliceAsBytes(&seq_slot), self.stream);

        while (off < tokens.len) {
            const n = @min(MAX_PREFILL_CHUNK, tokens.len - off);
            const is_last = (off + n == tokens.len);
            for (0..n) |i| {
                h_tids[i] = @intCast(tokens[off + i]);
                h_slots[i] = @intCast(slot);
                h_pos[i] = @intCast(off + i);
            }
            try self.cuda.htodAsync(self.d_token_ids, std.mem.sliceAsBytes(h_tids[0..n]), self.stream);
            try self.cuda.htodAsync(self.d_slot_ids, std.mem.sliceAsBytes(h_slots[0..n]), self.stream);
            try self.cuda.htodAsync(self.d_positions, std.mem.sliceAsBytes(h_pos[0..n]), self.stream);
            try self.recordBatch(1, @intCast(n), false, false, false);

            // Warm MTP KV cache on [off .. off + n - 1] paired with next token [off+1 .. off+n].
            if (self.mtp.w.loaded and n >= 2) {
                const m_cnt = n - 1;
                try self.cuda.htodAsync(self.mtp.d_mtp_tids, std.mem.sliceAsBytes(h_tids[1..n]), self.stream);
                try self.cuda.htodAsync(self.mtp.d_mtp_slots, std.mem.sliceAsBytes(h_slots[0..m_cnt]), self.stream);
                try self.cuda.htodAsync(self.mtp.d_mtp_pos, std.mem.sliceAsBytes(h_pos[0..m_cnt]), self.stream);
                try self.cuda.dtodAsync(self.mtp.h_cur, self.norm_buf, m_cnt * dim_bytes, self.stream);
                try mtp_mod.recordMtpLayer(self, self.mtp.h_cur, self.mtp.h_next, @intCast(m_cnt), false);
            }

            if (is_last) {
                const last_h = self.norm_buf + (n - 1) * dim_bytes;
                try self.cuda.dtodAsync(self.mtp.slot_base_h + slot * dim_bytes, last_h, dim_bytes, self.stream);
                if (temperature <= 0.0 or rng == null) {
                    try mtp_mod.launchFusedLmHeadArgmax(self, last_h, self.argmax_buf, 1);
                    var next_id: i32 = 0;
                    try self.cuda.dtohAsync(std.mem.asBytes(&next_id), self.argmax_buf, self.stream);
                    try self.cuda.syncStream(self.stream);
                    last_tok = @intCast(next_id);
                } else {
                    try types.gemmFp8(self, self.lm_head, last_h, self.logits_buf, 1, @intCast(self.cfg.vocab_size), @intCast(self.cfg.dim));
                    const raw = try self.a.alloc(u16, self.cfg.vocab_size);
                    defer self.a.free(raw);
                    try self.cuda.dtohAsync(std.mem.sliceAsBytes(raw), self.logits_buf, self.stream);
                    try self.cuda.syncStream(self.stream);
                    last_tok = types.sampleBf16Logits(raw, temperature, top_p, rng.?);
                }
            }
            off += n;
        }
        return last_tok;
    }

    pub fn forwardMtpBatch(
        self: *Engine,
        slots: []const i32,
        cur_tokens: []const i32,
        positions: []const i32,
        out_tokens: *[MAX_VERIFY_SEQS][VERIFY_K]u32,
        out_counts: *[MAX_VERIFY_SEQS]usize,
    ) !void {
        return mtp_mod.forwardMtpBatch(self, slots, cur_tokens, positions, out_tokens, out_counts);
    }

    pub fn forwardDecodeBatch(
        self: *Engine,
        slots: []const i32,
        token_ids: []const i32,
        positions: []const i32,
        temps: []const f32,
        top_ps: []const f32,
        rngs: []*std.Random.DefaultPrng,
        out_tokens: []u32,
    ) !void {
        const B = slots.len;
        if (B == 0) return;
        try self.cuda.htodAsync(self.d_seq_slots, std.mem.sliceAsBytes(slots), self.stream);
        try self.cuda.htodAsync(self.d_slot_ids, std.mem.sliceAsBytes(slots), self.stream);
        try self.cuda.htodAsync(self.d_token_ids, std.mem.sliceAsBytes(token_ids), self.stream);
        try self.cuda.htodAsync(self.d_positions, std.mem.sliceAsBytes(positions), self.stream);
        try cuda_api.check(self.cuda.cuGraphLaunch(self.decode_graphs[B - 1].?, self.stream));

        // Keep per-slot base hidden state fresh for seamless B>=2 -> B==1 MTP-3 transitions.
        const dim_bytes: usize = self.cfg.dim * 2;
        for (0..B) |i| {
            const sl: usize = @intCast(slots[i]);
            try self.cuda.dtodAsync(self.mtp.slot_base_h + sl * dim_bytes, self.norm_buf + i * dim_bytes, dim_bytes, self.stream);
        }

        var any_sampled = false;
        for (temps) |t| if (t > 0.0) {
            any_sampled = true;
            break;
        };
        if (!any_sampled) {
            var h_out: [MAX_DECODE_SLOTS]i32 = undefined;
            try self.cuda.dtohAsync(std.mem.sliceAsBytes(h_out[0..B]), self.argmax_buf, self.stream);
            try self.cuda.syncStream(self.stream);
            for (0..B) |i| out_tokens[i] = @intCast(h_out[i]);
            return;
        }
        const vocab: usize = self.cfg.vocab_size;
        const raw = try self.a.alloc(u16, B * vocab);
        defer self.a.free(raw);
        var h_arg: [MAX_DECODE_SLOTS]i32 = undefined;
        try self.cuda.dtohAsync(std.mem.sliceAsBytes(raw), self.logits_buf, self.stream);
        try self.cuda.dtohAsync(std.mem.sliceAsBytes(h_arg[0..B]), self.argmax_buf, self.stream);
        try self.cuda.syncStream(self.stream);
        for (0..B) |i| {
            out_tokens[i] = if (temps[i] <= 0.0) @intCast(h_arg[i]) else types.sampleBf16Logits(raw[i * vocab .. (i + 1) * vocab], temps[i], top_ps[i], rngs[i]);
        }
    }

    pub fn forwardToken(self: *Engine, token_id: u32, pos: u32, compute_logits: bool) !u32 {
        const sl = [_]i32{0};
        const tid = [_]i32{@intCast(token_id)};
        const p = [_]i32{@intCast(pos)};
        const t = [_]f32{0.0};
        const tp = [_]f32{1.0};
        var dummy_rng = std.Random.DefaultPrng.init(1);
        var rngs = [_]*std.Random.DefaultPrng{&dummy_rng};
        var out = [_]u32{0};
        if (!compute_logits) {
            try self.cuda.htodAsync(self.d_seq_slots, std.mem.sliceAsBytes(&sl), self.stream);
            try self.cuda.htodAsync(self.d_slot_ids, std.mem.sliceAsBytes(&sl), self.stream);
            try self.cuda.htodAsync(self.d_token_ids, std.mem.sliceAsBytes(&tid), self.stream);
            try self.cuda.htodAsync(self.d_positions, std.mem.sliceAsBytes(&p), self.stream);
            try self.recordBatch(1, 1, false, false, false);
            return 0;
        }
        try self.forwardDecodeBatch(&sl, &tid, &p, &t, &tp, &rngs, &out);
        return out[0];
    }
};
