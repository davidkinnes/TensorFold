//! Per-slot prefix KV/GDP state cache for zero-recompute multi-turn and shared-prompt prefill.
const std = @import("std");
const cuda_api = @import("cuda_api.zig");
const types = @import("cuda_types.zig");
const Allocator = std.mem.Allocator;
const CUdeviceptr = cuda_api.CUdeviceptr;

pub const SlotPrefix = struct {
    // Live token sequence currently reflected in slot's GDP + MQA + MTP caches.
    live_tokens: std.ArrayList(u32) = .empty,
    // Prompt-end checkpoint (saved right after prefill when prompt >= 64 tokens).
    snap_tokens: std.ArrayList(u32) = .empty,
    snap_s: []CUdeviceptr = &.{},
    snap_q: []CUdeviceptr = &.{},
    snap_k: []CUdeviceptr = &.{},
    snap_v: []CUdeviceptr = &.{},
    snap_last_h: CUdeviceptr = 0,
    snap_valid: bool = false,
};

pub const MatchKind = enum { none, live, snap };

pub const PrefixMatch = struct {
    slot: usize = 0,
    kind: MatchKind = .none,
    matched: usize = 0,
};

pub const PrefixCache = struct {
    slots: []SlotPrefix = &.{},
    n_gdp: usize = 0,
    s_bytes: usize = 0,
    q_bytes: usize = 0,
    k_bytes: usize = 0,
    v_bytes: usize = 0,
    dim_bytes: usize = 0,

    pub fn init(eng: anytype) !PrefixCache {
        const cfg = &eng.cfg;
        const ns: usize = eng.num_slots;
        const n_gdp = eng.gdp_pools.len;
        const q_dim: usize = cfg.gdp.n_qk_heads * cfg.gdp.qk_head_dim;
        const k_dim: usize = q_dim * cfg.gdp.num_householder;
        const v_dim: usize = cfg.gdp.n_v_heads * cfg.gdp.v_head_dim * cfg.gdp.num_householder;
        const s_bytes: usize = @as(usize, cfg.gdp.n_qk_heads) * cfg.gdp.qk_head_dim * cfg.gdp.v_head_dim * 4;
        const q_bytes: usize = q_dim * 3 * 2;
        const k_bytes: usize = k_dim * 3 * 2;
        const v_bytes: usize = v_dim * 3 * 2;
        const dim_bytes: usize = cfg.dim * 2;

        const slots = try eng.a.alloc(SlotPrefix, ns);
        for (slots) |*sp| {
            sp.* = .{};
            sp.snap_s = try eng.a.alloc(CUdeviceptr, n_gdp);
            sp.snap_q = try eng.a.alloc(CUdeviceptr, n_gdp);
            sp.snap_k = try eng.a.alloc(CUdeviceptr, n_gdp);
            sp.snap_v = try eng.a.alloc(CUdeviceptr, n_gdp);
            for (0..n_gdp) |l| {
                sp.snap_s[l] = try eng.trackAlloc(s_bytes);
                sp.snap_q[l] = try eng.trackAlloc(q_bytes);
                sp.snap_k[l] = try eng.trackAlloc(k_bytes);
                sp.snap_v[l] = try eng.trackAlloc(v_bytes);
            }
            sp.snap_last_h = try eng.trackAlloc(dim_bytes);
        }
        return .{
            .slots = slots,
            .n_gdp = n_gdp,
            .s_bytes = s_bytes,
            .q_bytes = q_bytes,
            .k_bytes = k_bytes,
            .v_bytes = v_bytes,
            .dim_bytes = dim_bytes,
        };
    }

    pub fn deinit(self: *PrefixCache, a: Allocator) void {
        for (self.slots) |*sp| {
            sp.live_tokens.deinit(a);
            sp.snap_tokens.deinit(a);
            if (sp.snap_s.len > 0) a.free(sp.snap_s);
            if (sp.snap_q.len > 0) a.free(sp.snap_q);
            if (sp.snap_k.len > 0) a.free(sp.snap_k);
            if (sp.snap_v.len > 0) a.free(sp.snap_v);
        }
        if (self.slots.len > 0) a.free(self.slots);
        self.slots = &.{};
    }

    /// Finds the best idle slot for `prompt`: prefers longest exact prefix (live or prompt snapshot).
    /// Note: leaves at least 1 token to run forward so logits & base_h for the final prompt token are always fresh.
    pub fn findBestIdle(self: *const PrefixCache, idle_mask: []const bool, prompt: []const u32) ?PrefixMatch {
        if (prompt.len == 0) return null;
        var best: ?PrefixMatch = null;
        var best_empty: ?usize = null;
        const max_usable = if (prompt.len > 1) prompt.len - 1 else 0;
        for (self.slots, 0..) |*sp, sl| {
            if (!idle_mask[sl]) continue;
            if (best == null) best = .{ .slot = sl, .kind = .none, .matched = 0 };
            if (best_empty == null and sp.live_tokens.items.len == 0 and !sp.snap_valid) best_empty = sl;
            if (max_usable == 0) continue;

            const live_len = sp.live_tokens.items.len;
            if (live_len > 0 and live_len <= max_usable and std.mem.eql(u32, sp.live_tokens.items, prompt[0..live_len])) {
                if (live_len > best.?.matched) {
                    best = .{ .slot = sl, .kind = .live, .matched = live_len };
                }
            }
            if (sp.snap_valid) {
                const sn_len = sp.snap_tokens.items.len;
                if (sn_len > 0 and sn_len <= max_usable and std.mem.eql(u32, sp.snap_tokens.items, prompt[0..sn_len])) {
                    if (sn_len > best.?.matched) {
                        best = .{ .slot = sl, .kind = .snap, .matched = sn_len };
                    }
                }
            }
        }
        if (best) |b| {
            if (b.matched == 0) if (best_empty) |es| return .{ .slot = es, .kind = .none, .matched = 0 };
        }
        return best;
    }

    /// Saves the slot's current GDP state + last hidden state as its prompt-end snapshot (only ~30 MB D2D = 0.1 ms).
    pub fn savePromptSnap(self: *PrefixCache, eng: anytype, slot: usize, prompt: []const u32, last_h: CUdeviceptr) !void {
        if (prompt.len < 64) return;
        const sp = &self.slots[slot];
        for (eng.gdp_pools, 0..) |gp, l| {
            try eng.cuda.dtodAsync(sp.snap_s[l], gp.s_pool + slot * self.s_bytes, self.s_bytes, eng.stream);
            try eng.cuda.dtodAsync(sp.snap_q[l], gp.q_conv_pool + slot * self.q_bytes, self.q_bytes, eng.stream);
            try eng.cuda.dtodAsync(sp.snap_k[l], gp.k_conv_pool + slot * self.k_bytes, self.k_bytes, eng.stream);
            try eng.cuda.dtodAsync(sp.snap_v[l], gp.v_conv_pool + slot * self.v_bytes, self.v_bytes, eng.stream);
        }
        try eng.cuda.dtodAsync(sp.snap_last_h, last_h, self.dim_bytes, eng.stream);
        sp.snap_tokens.clearRetainingCapacity();
        try sp.snap_tokens.appendSlice(eng.a, prompt);
        sp.snap_valid = true;
    }

    /// Restores the slot's GDP state from its prompt-end snapshot (MQA + MTP KV caches [0..snap_len) are still intact!).
    pub fn restorePromptSnap(self: *const PrefixCache, eng: anytype, slot: usize) !CUdeviceptr {
        const sp = &self.slots[slot];
        for (eng.gdp_pools, 0..) |gp, l| {
            try eng.cuda.dtodAsync(gp.s_pool + slot * self.s_bytes, sp.snap_s[l], self.s_bytes, eng.stream);
            try eng.cuda.dtodAsync(gp.q_conv_pool + slot * self.q_bytes, sp.snap_q[l], self.q_bytes, eng.stream);
            try eng.cuda.dtodAsync(gp.k_conv_pool + slot * self.k_bytes, sp.snap_k[l], self.k_bytes, eng.stream);
            try eng.cuda.dtodAsync(gp.v_conv_pool + slot * self.v_bytes, sp.snap_v[l], self.v_bytes, eng.stream);
        }
        return sp.snap_last_h;
    }

    pub fn setLivePrompt(self: *PrefixCache, a: Allocator, slot: usize, prompt: []const u32) !void {
        const sp = &self.slots[slot];
        sp.live_tokens.clearRetainingCapacity();
        try sp.live_tokens.appendSlice(a, prompt);
    }

    pub fn appendLiveToken(self: *PrefixCache, a: Allocator, slot: usize, tok: u32) void {
        self.slots[slot].live_tokens.append(a, tok) catch {};
    }

    pub fn invalidateSlot(self: *PrefixCache, slot: usize) void {
        self.slots[slot].live_tokens.clearRetainingCapacity();
        self.slots[slot].snap_valid = false;
        self.slots[slot].snap_tokens.clearRetainingCapacity();
    }
};
