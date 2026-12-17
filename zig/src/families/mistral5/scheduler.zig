//! Continuous batching GPU scheduler for Mistral 5 (batched prefill + M=B decode).
const std = @import("std");
const engine_mod = @import("cuda_engine.zig");
const chat_mod = @import("chat.zig");
const Allocator = std.mem.Allocator;

pub const ReqState = struct {
    a: Allocator,
    io: std.Io,
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    prompt_ids: []const u32,
    max_tokens: u32,
    temperature: f32,
    top_p: f32,
    rng: std.Random.DefaultPrng,
    tokens: std.ArrayList(u32) = .empty,
    read_idx: usize = 0,
    done: bool = false,
    failed: bool = false,
    cancelled: bool = false,
    finish_reason: []const u8 = "length",
    prefill_ns: i64 = 0,
    decode_start_ns: i64 = 0,
    decode_end_ns: i64 = 0,
    slot: usize = 0,
    pos: u32 = 0,
    next_tok: u32 = 0,
    generated: u32 = 0,

    pub fn pushToken(self: *ReqState, tok: u32) !void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        try self.tokens.append(self.a, tok);
        self.cond.signal(self.io);
    }

    pub fn markDone(self: *ReqState, reason: []const u8, failed: bool) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.finish_reason = reason;
        self.failed = failed;
        self.done = true;
        self.cond.signal(self.io);
    }

    pub fn popToken(self: *ReqState) ?u32 {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        while (self.read_idx >= self.tokens.items.len and !self.done) {
            self.cond.waitUncancelable(self.io, &self.mu);
        }
        if (self.read_idx < self.tokens.items.len) {
            const t = self.tokens.items[self.read_idx];
            self.read_idx += 1;
            return t;
        }
        return null;
    }

    pub fn cancel(self: *ReqState) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.cancelled = true;
    }
};

pub const Scheduler = struct {
    a: Allocator,
    io: std.Io,
    eng: *engine_mod.Engine,
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    pending: std.ArrayList(*ReqState) = .empty,
    active: []?*ReqState,
    stop_flag: bool = false,
    prompt_tokens_total: u64 = 0,
    prefill_ns_total: u64 = 0,
    completion_tokens_total: u64 = 0,
    decode_ns_total: u64 = 0,
    drafted_total: u64 = 0,
    accepted_total: u64 = 0,
    requests_started: u64 = 0,
    prefilling_count: usize = 0,
    last_decode_tps: f64 = 0.0,
    last_prefill_tps: f64 = 0.0,

    pub const Stats = struct {
        running: usize,
        prefilling: usize,
        decoding: usize,
        waiting: usize,
        requests_started: u64,
        used_kv_tokens: u64,
        prompt_tokens_total: u64,
        prefill_seconds_total: f64,
        completion_tokens_total: u64,
        decode_seconds_total: f64,
        drafted_total: u64,
        accepted_total: u64,
        live_decode_tps: f64,
        live_prefill_tps: f64,
    };

    pub fn snapshotStats(self: *Scheduler) Stats {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        var running: usize = 0;
        var used_kv: u64 = 0;
        for (self.active) |mreq| if (mreq) |r| {
            running += 1;
            used_kv += r.pos;
        };
        const pref = self.prefilling_count;
        const dec = if (running > pref) running - pref else 0;
        return .{
            .running = running,
            .prefilling = pref,
            .decoding = dec,
            .waiting = self.pending.items.len,
            .requests_started = self.requests_started,
            .used_kv_tokens = used_kv,
            .prompt_tokens_total = self.prompt_tokens_total,
            .prefill_seconds_total = @as(f64, @floatFromInt(self.prefill_ns_total)) / 1e9,
            .completion_tokens_total = self.completion_tokens_total,
            .decode_seconds_total = @as(f64, @floatFromInt(self.decode_ns_total)) / 1e9,
            .drafted_total = self.drafted_total,
            .accepted_total = self.accepted_total,
            .live_decode_tps = if (dec > 0) self.last_decode_tps else 0.0,
            .live_prefill_tps = if (pref > 0) self.last_prefill_tps else 0.0,
        };
    }

    pub fn init(a: Allocator, io: std.Io, eng: *engine_mod.Engine) !Scheduler {
        const active = try a.alloc(?*ReqState, eng.num_slots);
        @memset(active, null);
        return .{ .a = a, .io = io, .eng = eng, .active = active };
    }

    pub fn deinit(self: *Scheduler) void {
        self.a.free(self.active);
        self.pending.deinit(self.a);
    }

    pub fn submit(self: *Scheduler, req: *ReqState) !void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        try self.pending.append(self.a, req);
        self.cond.signal(self.io);
    }

    pub fn runLoop(self: *Scheduler) void {
        _ = self.eng.cuda.cuCtxSetCurrent(self.eng.cuda.ctx);
        while (true) {
            // 1. Admit pending requests into free slots and run batched prefill.
            while (self.admitOne()) |req| {
                {
                    self.mu.lockUncancelable(self.io);
                    self.prefilling_count += 1;
                    self.requests_started += 1;
                    self.mu.unlock(self.io);
                }
                const t0 = std.Io.Clock.awake.now(self.io);
                const first_tok = self.eng.forwardPrefill(
                    req.slot,
                    req.prompt_ids,
                    req.temperature,
                    req.top_p,
                    &req.rng,
                ) catch {
                    self.mu.lockUncancelable(self.io);
                    self.prefilling_count -= 1;
                    self.mu.unlock(self.io);
                    req.markDone("error", true);
                    self.releaseSlot(req.slot);
                    continue;
                };
                const t1 = std.Io.Clock.awake.now(self.io);
                req.prefill_ns = @intCast(t1.nanoseconds - t0.nanoseconds);
                req.decode_start_ns = @intCast(t1.nanoseconds);
                req.pos = @intCast(req.prompt_ids.len);
                req.next_tok = first_tok;
                {
                    self.mu.lockUncancelable(self.io);
                    defer self.mu.unlock(self.io);
                    self.prefilling_count -= 1;
                    self.prompt_tokens_total += req.prompt_ids.len;
                    self.prefill_ns_total += @intCast(@max(req.prefill_ns, 1));
                    self.completion_tokens_total += 1;
                    self.last_prefill_tps = @as(f64, @floatFromInt(req.prompt_ids.len)) / (@as(f64, @floatFromInt(@max(req.prefill_ns, 1))) / 1e9);
                }

                if (first_tok == chat_mod.Special.eos or req.max_tokens == 0) {
                    req.decode_end_ns = @intCast(t1.nanoseconds);
                    req.markDone("stop", false);
                    self.releaseSlot(req.slot);
                    continue;
                }
                req.generated = 1;
                req.pushToken(first_tok) catch {
                    req.markDone("error", true);
                    self.releaseSlot(req.slot);
                    continue;
                };
                if (req.generated >= req.max_tokens or req.pos >= self.eng.max_seq) {
                    req.decode_end_ns = @intCast(t1.nanoseconds);
                    req.markDone("length", false);
                    self.releaseSlot(req.slot);
                }
            }

            // 2. Gather all active decoding slots.
            var slots: [engine_mod.MAX_DECODE_SLOTS]i32 = undefined;
            var tids: [engine_mod.MAX_DECODE_SLOTS]i32 = undefined;
            var pos_arr: [engine_mod.MAX_DECODE_SLOTS]i32 = undefined;
            var temps: [engine_mod.MAX_DECODE_SLOTS]f32 = undefined;
            var top_ps: [engine_mod.MAX_DECODE_SLOTS]f32 = undefined;
            var rngs: [engine_mod.MAX_DECODE_SLOTS]*std.Random.DefaultPrng = undefined;
            var reqs: [engine_mod.MAX_DECODE_SLOTS]*ReqState = undefined;
            var out_toks: [engine_mod.MAX_DECODE_SLOTS]u32 = undefined;
            var B: usize = 0;

            {
                self.mu.lockUncancelable(self.io);
                defer self.mu.unlock(self.io);
                for (self.active, 0..) |mreq, sl| {
                    if (mreq) |r| {
                        r.mu.lockUncancelable(self.io);
                        const canc = r.cancelled;
                        r.mu.unlock(self.io);
                        if (canc) {
                            r.markDone("cancelled", false);
                            self.active[sl] = null;
                            continue;
                        }
                        slots[B] = @intCast(sl);
                        tids[B] = @intCast(r.next_tok);
                        pos_arr[B] = @intCast(r.pos);
                        temps[B] = r.temperature;
                        top_ps[B] = r.top_p;
                        rngs[B] = &r.rng;
                        reqs[B] = r;
                        B += 1;
                    }
                }
                if (B == 0 and self.pending.items.len == 0) {
                    if (self.stop_flag) return;
                    self.cond.waitUncancelable(self.io, &self.mu);
                    continue;
                }
            }
            if (B == 0) continue;

            // 3. Adaptive: MTP-3 at B==1 (maximizes 1x tok/s), plain batched M=B at B>=2 (maximizes 2x-8x agg tok/s).
            var all_greedy = self.eng.mtp.w.loaded and B == 1;
            if (all_greedy) {
                for (0..B) |i| {
                    if (temps[i] > 0.0 or pos_arr[i] < 1 or pos_arr[i] + @as(i32, @intCast(engine_mod.VERIFY_K)) >= @as(i32, @intCast(self.eng.max_seq))) {
                        all_greedy = false;
                        break;
                    }
                }
            }

            if (all_greedy) {
                var spec_toks: [engine_mod.MAX_VERIFY_SEQS][engine_mod.VERIFY_K]u32 = undefined;
                var spec_cnts: [engine_mod.MAX_VERIFY_SEQS]usize = undefined;
                const td_s = std.Io.Clock.awake.now(self.io);
                self.eng.forwardMtpBatch(
                    slots[0..B],
                    tids[0..B],
                    pos_arr[0..B],
                    &spec_toks,
                    &spec_cnts,
                ) catch {
                    for (0..B) |i| {
                        reqs[i].markDone("error", true);
                        self.releaseSlot(reqs[i].slot);
                    }
                    continue;
                };
                const td_e = std.Io.Clock.awake.now(self.io);
                const round_ns: u64 = @intCast(@max(td_e.nanoseconds - td_s.nanoseconds, 1));
                const now_ns: i64 = @intCast(td_e.nanoseconds);
                var round_toks: u64 = 0;
                var round_acc: u64 = 0;
                for (0..B) |i| {
                    round_toks += spec_cnts[i];
                    round_acc += spec_cnts[i] - 1;
                }
                {
                    self.mu.lockUncancelable(self.io);
                    defer self.mu.unlock(self.io);
                    self.completion_tokens_total += round_toks;
                    self.decode_ns_total += round_ns;
                    self.drafted_total += @as(u64, B) * engine_mod.MTP_DEPTH;
                    self.accepted_total += round_acc;
                    self.last_decode_tps = @as(f64, @floatFromInt(round_toks)) / (@as(f64, @floatFromInt(round_ns)) / 1e9);
                }
                for (0..B) |i| {
                    const r = reqs[i];
                    const cnt = spec_cnts[i];
                    for (0..cnt) |k| {
                        const tok = spec_toks[i][k];
                        r.pos += 1;
                        r.next_tok = tok;
                        if (tok == chat_mod.Special.eos) {
                            r.decode_end_ns = now_ns;
                            r.markDone("stop", false);
                            self.releaseSlot(r.slot);
                            break;
                        }
                        r.generated += 1;
                        r.pushToken(tok) catch {
                            r.decode_end_ns = now_ns;
                            r.markDone("error", true);
                            self.releaseSlot(r.slot);
                            break;
                        };
                        if (r.generated >= r.max_tokens or r.pos >= self.eng.max_seq) {
                            r.decode_end_ns = now_ns;
                            r.markDone("length", false);
                            self.releaseSlot(r.slot);
                            break;
                        }
                    }
                }
                continue;
            }

            // Fallback: plain batched M=B CUDA Graph decode step across all active slots.
            const tp_s = std.Io.Clock.awake.now(self.io);
            self.eng.forwardDecodeBatch(
                slots[0..B],
                tids[0..B],
                pos_arr[0..B],
                temps[0..B],
                top_ps[0..B],
                rngs[0..B],
                out_toks[0..B],
            ) catch {
                for (0..B) |i| {
                    reqs[i].markDone("error", true);
                    self.releaseSlot(reqs[i].slot);
                }
                continue;
            };

            const tp_e = std.Io.Clock.awake.now(self.io);
            const p_ns: u64 = @intCast(@max(tp_e.nanoseconds - tp_s.nanoseconds, 1));
            {
                self.mu.lockUncancelable(self.io);
                defer self.mu.unlock(self.io);
                self.completion_tokens_total += B;
                self.decode_ns_total += p_ns;
                self.last_decode_tps = @as(f64, @floatFromInt(B)) / (@as(f64, @floatFromInt(p_ns)) / 1e9);
            }
            const now_ns: i64 = @intCast(tp_e.nanoseconds);
            for (0..B) |i| {
                const r = reqs[i];
                const tok = out_toks[i];
                r.pos += 1;
                r.next_tok = tok;
                if (tok == chat_mod.Special.eos) {
                    r.decode_end_ns = now_ns;
                    r.markDone("stop", false);
                    self.releaseSlot(r.slot);
                    continue;
                }
                r.generated += 1;
                r.pushToken(tok) catch {
                    r.decode_end_ns = now_ns;
                    r.markDone("error", true);
                    self.releaseSlot(r.slot);
                    continue;
                };
                if (r.generated >= r.max_tokens or r.pos >= self.eng.max_seq) {
                    r.decode_end_ns = now_ns;
                    r.markDone("length", false);
                    self.releaseSlot(r.slot);
                }
            }
        }
    }

    fn admitOne(self: *Scheduler) ?*ReqState {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.pending.items.len == 0) return null;
        for (self.active, 0..) |*slot_ptr, sl| {
            if (slot_ptr.* == null) {
                const req = self.pending.orderedRemove(0);
                req.slot = sl;
                slot_ptr.* = req;
                return req;
            }
        }
        return null;
    }

    fn releaseSlot(self: *Scheduler, slot: usize) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.active[slot] = null;
    }
};
