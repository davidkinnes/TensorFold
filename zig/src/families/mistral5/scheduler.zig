//! Continuous batching GPU scheduler for Mistral 5 (batched prefill + M=B decode).
const std = @import("std");
const engine_mod = @import("cuda_engine.zig");
const prefix_mod = @import("cuda_prefix.zig");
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
    min_p: f32 = 0.0,
    rng: std.Random.DefaultPrng,
    tokens: std.ArrayList(u32) = .empty,
    read_idx: usize = 0,
    done: bool = false,
    failed: bool = false,
    cancelled: bool = false,
    finish_reason: []const u8 = "length",
    submit_ns: i64 = 0,
    prefill_ns: i64 = 0,
    decode_start_ns: i64 = 0,
    decode_end_ns: i64 = 0,
    slot: usize = 0,
    prefix_kind: prefix_mod.MatchKind = .none,
    prefix_matched: usize = 0,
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
    prefill_cache_tokens_total: u64 = 0,
    prefill_ns_total: u64 = 0,
    completion_tokens_total: u64 = 0,
    decode_ns_total: u64 = 0,
    drafted_total: u64 = 0,
    accepted_total: u64 = 0,
    requests_started: u64 = 0,
    prefilling_count: usize = 0,
    /// Decode rounds of the last 2 s (tokens landed, and when): the live decode rate is their sum over the window.
    marks: [512]Mark = @splat(.{}),
    mark_head: usize = 0,
    /// Computed (not cache-restored) prompt tokens per second of the last finished prefill, shown for one window.
    prefill_rate: f64 = 0.0,
    prefill_at: i96 = 0,

    /// Totals over finished requests only, the shape upstream TensorFold's /metrics publishes and dashboards difference.
    fin: Finished = .{},
    decode_rounds_total: u64 = 0,

    pub const Finished = struct {
        requests: u64 = 0,
        prompt_tokens: u64 = 0,
        cached_tokens: u64 = 0,
        generation_tokens: u64 = 0,
        prefill_ns: u64 = 0,
        decode_ns: u64 = 0,
        ttft_ns: u64 = 0,
        latency_ns: u64 = 0,
        /// Sum over requests of their mean seconds per output token.
        tpot_seconds: f64 = 0,
    };

    const Mark = struct { at: i96 = 0, tokens: u64 = 0 };
    const window_ns: i96 = 2 * std.time.ns_per_s;

    fn markDecode(self: *Scheduler, at: i96, tokens: u64) void {
        self.marks[self.mark_head] = .{ .at = at, .tokens = tokens };
        self.mark_head = (self.mark_head + 1) % self.marks.len;
    }

    pub const Stats = struct {
        running: usize,
        prefilling: usize,
        decoding: usize,
        waiting: usize,
        requests_started: u64,
        used_kv_tokens: u64,
        prompt_tokens_total: u64,
        prefill_cache_tokens_total: u64,
        prefill_seconds_total: f64,
        completion_tokens_total: u64,
        decode_seconds_total: f64,
        drafted_total: u64,
        accepted_total: u64,
        live_decode_tps: f64,
        live_prefill_tps: f64,
        generation_tokens_running: u64,
        decode_rounds_total: u64,
        fin: Finished,
    };

    pub fn snapshotStats(self: *Scheduler) Stats {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        var running: usize = 0;
        var used_kv: u64 = 0;
        var gen_running: u64 = 0;
        for (self.active) |mreq| if (mreq) |r| {
            running += 1;
            used_kv += r.pos;
            gen_running += r.generated;
        };
        const pref = self.prefilling_count;
        const dec = if (running > pref) running - pref else 0;
        const now: i96 = std.Io.Clock.awake.now(self.io).nanoseconds;
        var window_toks: u64 = 0;
        for (self.marks) |m| {
            if (m.tokens > 0 and m.at >= now - window_ns) window_toks += m.tokens;
        }
        return .{
            .running = running,
            .prefilling = pref,
            .decoding = dec,
            .waiting = self.pending.items.len,
            .requests_started = self.requests_started,
            .used_kv_tokens = used_kv,
            .prompt_tokens_total = self.prompt_tokens_total,
            .prefill_cache_tokens_total = self.prefill_cache_tokens_total,
            .prefill_seconds_total = @as(f64, @floatFromInt(self.prefill_ns_total)) / 1e9,
            .completion_tokens_total = self.completion_tokens_total,
            .decode_seconds_total = @as(f64, @floatFromInt(self.decode_ns_total)) / 1e9,
            .drafted_total = self.drafted_total,
            .accepted_total = self.accepted_total,
            .live_decode_tps = @as(f64, @floatFromInt(window_toks)) / 2.0,
            .generation_tokens_running = gen_running,
            .decode_rounds_total = self.decode_rounds_total,
            .fin = self.fin,
            .live_prefill_tps = if (self.prefill_at != 0 and now - self.prefill_at <= window_ns) self.prefill_rate else 0.0,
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
        req.submit_ns = @intCast(std.Io.Clock.awake.now(self.io).nanoseconds);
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
                const first_tok = self.eng.forwardPrefillFrom(
                    req.slot,
                    req.prompt_ids,
                    req.prefix_matched,
                    req.prefix_kind,
                    req.temperature,
                    req.top_p,
                    req.min_p,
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
                    self.prefill_cache_tokens_total += req.prefix_matched;
                    self.prefill_ns_total += @intCast(@max(req.prefill_ns, 1));
                    self.completion_tokens_total += 1;
                    const computed = req.prompt_ids.len - @min(req.prefix_matched, req.prompt_ids.len);
                    self.prefill_rate = @as(f64, @floatFromInt(computed)) / (@as(f64, @floatFromInt(@max(req.prefill_ns, 1))) / 1e9);
                    self.prefill_at = t1.nanoseconds;
                    self.markDecode(t1.nanoseconds, 1);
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
            var min_ps: [engine_mod.MAX_DECODE_SLOTS]f32 = undefined;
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
                        min_ps[B] = r.min_p;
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

            // 3. Adaptive: MTP-3 at B==1 (both greedy and lossless sampled), plain M=B at B>=2.
            const can_mtp_pos = B == 1 and self.eng.mtp.w.loaded and pos_arr[0] >= 1 and
                pos_arr[0] + @as(i32, @intCast(engine_mod.VERIFY_K)) < @as(i32, @intCast(self.eng.max_seq));
            const use_greedy_mtp = can_mtp_pos and temps[0] <= 0.0;
            const use_sampled_mtp = can_mtp_pos and temps[0] > 0.0 and top_ps[0] >= 0.999;

            if (use_greedy_mtp or use_sampled_mtp) {
                var spec_toks: [engine_mod.MAX_VERIFY_SEQS][engine_mod.VERIFY_K]u32 = undefined;
                var spec_cnts: [engine_mod.MAX_VERIFY_SEQS]usize = undefined;
                const td_s = std.Io.Clock.awake.now(self.io);
                const mtp_res = if (use_greedy_mtp)
                    self.eng.forwardMtpBatch(slots[0..B], tids[0..B], pos_arr[0..B], &spec_toks, &spec_cnts)
                else
                    self.eng.forwardMtpSampled(slots[0], tids[0], pos_arr[0], temps[0], top_ps[0], min_ps[0], rngs[0], &spec_toks[0], &spec_cnts[0]);
                mtp_res catch {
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
                    self.markDecode(td_e.nanoseconds, round_toks);
                    self.decode_rounds_total += 1;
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
                min_ps[0..B],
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
                self.markDecode(tp_e.nanoseconds, B);
                self.decode_rounds_total += 1;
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
        var idle_mask: [engine_mod.MAX_DECODE_SLOTS]bool = @splat(false);
        var any_idle = false;
        for (self.active, 0..) |mreq, sl| {
            if (mreq == null) {
                idle_mask[sl] = true;
                any_idle = true;
            }
        }
        if (!any_idle) return null;
        const req = self.pending.orderedRemove(0);
        const match = self.eng.prefix.findBestIdle(idle_mask[0..self.active.len], req.prompt_ids).?;
        req.slot = match.slot;
        req.prefix_kind = match.kind;
        req.prefix_matched = match.matched;
        self.active[match.slot] = req;
        return req;
    }

    fn releaseSlot(self: *Scheduler, slot: usize) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.active[slot]) |r| self.accountFinished(r);
        self.active[slot] = null;
    }

    /// A request left its slot: fold it into the finished-request totals. Caller holds `mu`.
    fn accountFinished(self: *Scheduler, r: *const ReqState) void {
        if (r.decode_start_ns == 0) return; // failed before its prompt pass ended: nothing measured
        const end = @max(r.decode_end_ns, r.decode_start_ns);
        const decode_ns: u64 = @intCast(end - r.decode_start_ns);
        const f = &self.fin;
        f.requests += 1;
        f.prompt_tokens += r.prompt_ids.len;
        f.cached_tokens += @min(r.prefix_matched, r.prompt_ids.len);
        f.generation_tokens += r.generated;
        f.prefill_ns += @intCast(@max(r.prefill_ns, 0));
        f.decode_ns += decode_ns;
        f.ttft_ns += @intCast(@max(r.decode_start_ns - r.submit_ns, 0));
        f.latency_ns += @intCast(@max(end - r.submit_ns, 0));
        if (r.generated > 1) f.tpot_seconds += (@as(f64, @floatFromInt(decode_ns)) / 1e9) / @as(f64, @floatFromInt(r.generated - 1));
    }
};
