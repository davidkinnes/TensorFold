//! OpenAI-compatible HTTP/1.1 inference server for Mistral 5 on CUDA.
const std = @import("std");
const engine_mod = @import("cuda_engine.zig");
const sched_mod = @import("scheduler.zig");
const chat_mod = @import("chat.zig");
const tekken = @import("tekken");
const Allocator = std.mem.Allocator;

const MODEL_ID = "NemoChonk-Nano-95B-A7B-Preview";

const c = std.c;
const posix = std.posix;

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    var args = try init.minimal.args.iterateAllocator(a);
    defer args.deinit();
    _ = args.next();

    const model_dir = args.next() orelse return error.MissingModelDir;
    const cubin_path = args.next() orelse "mistral5_ops.cubin";
    const port: u16 = if (args.next()) |s| try std.fmt.parseInt(u16, s, 10) else 30000;
    const max_seq: u32 = if (args.next()) |s| try std.fmt.parseInt(u32, s, 10) else 524288;
    const num_slots: u32 = if (args.next()) |s| try std.fmt.parseInt(u32, s, 10) else 8;

    std.debug.print("Loading Tekken v15 tokenizer from {s}...\n", .{model_dir});
    var tk = try tekken.Tekken.load(io, a, model_dir);
    defer tk.deinit();

    std.debug.print("Loading Mistral 5 CUDA engine (max_seq={d}, slots={d}, FP8 KV)...\n", .{ max_seq, num_slots });
    const t0 = std.Io.Clock.awake.now(io);
    var eng = try engine_mod.Engine.loadWithSlots(io, a, model_dir, cubin_path, max_seq, num_slots);
    defer eng.deinit();
    const t1 = std.Io.Clock.awake.now(io);
    const load_s = @as(f64, @floatFromInt(t1.nanoseconds - t0.nanoseconds)) / 1e9;
    std.debug.print("Mistral 5 ready in {d:.2}s on port {d} (max_seq={d}, slots={d})\n", .{ load_s, port, max_seq, num_slots });

    const listen_fd = c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (listen_fd < 0) return error.SocketFailed;
    defer _ = c.close(listen_fd);

    var yes: c_int = 1;
    _ = c.setsockopt(listen_fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&yes), @sizeOf(c_int));

    var addr: posix.sockaddr.in = std.mem.zeroes(posix.sockaddr.in);
    addr.family = posix.AF.INET;
    addr.addr = 0; // INADDR_ANY
    addr.port = std.mem.nativeToBig(u16, port);

    if (c.bind(listen_fd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) < 0) return error.BindFailed;
    if (c.listen(listen_fd, 64) < 0) return error.ListenFailed;

    var sched = try sched_mod.Scheduler.init(a, io, &eng);
    defer sched.deinit();
    const sched_th = try std.Thread.spawn(.{}, sched_mod.Scheduler.runLoop, .{&sched});
    sched_th.detach();

    var shared = SharedState{ .a = a, .io = io, .eng = &eng, .sched = &sched, .tk = &tk };

    var req_counter: u64 = 1;
    while (true) {
        const fd = c.accept(listen_fd, null, null);
        if (fd < 0) continue;
        var nodelay: c_int = 1;
        _ = c.setsockopt(fd, posix.IPPROTO.TCP, posix.TCP.NODELAY, @ptrCast(&nodelay), @sizeOf(c_int));

        const id = req_counter;
        req_counter += 1;
        const th = std.Thread.spawn(.{}, workerEntry, .{ &shared, fd, id }) catch {
            _ = c.close(fd);
            continue;
        };
        th.detach();
    }
}

const SharedState = struct {
    a: Allocator,
    io: std.Io,
    eng: *engine_mod.Engine,
    sched: *sched_mod.Scheduler,
    tk: *const tekken.Tekken,
};

fn workerEntry(shared: *SharedState, fd: c_int, req_id: u64) void {
    defer _ = c.close(fd);
    var rng = std.Random.DefaultPrng.init(0x5eed1234abcd5678 ^ req_id);
    handleConn(shared, fd, &rng, req_id) catch |err| {
        std.debug.print("Request #{d} error: {s}\n", .{ req_id, @errorName(err) });
    };
}

fn writeAll(fd: c_int, data: []const u8) !void {
    var sent: usize = 0;
    while (sent < data.len) {
        const n = c.write(fd, data.ptr + sent, data.len - sent);
        if (n <= 0) return error.WriteFailed;
        sent += @intCast(n);
    }
}

fn readHttpRequest(a: Allocator, fd: c_int) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(a);
    var tmp: [8192]u8 = undefined;
    var header_end: ?usize = null;
    var content_len: usize = 0;

    while (true) {
        const n = c.read(fd, &tmp, tmp.len);
        if (n <= 0) break;
        try buf.appendSlice(a, tmp[0..@intCast(n)]);
        if (header_end == null) {
            if (std.mem.indexOf(u8, buf.items, "\r\n\r\n")) |idx| {
                header_end = idx + 4;
                content_len = parseContentLength(buf.items[0..idx]);
            }
        }
        if (header_end) |he| {
            if (buf.items.len >= he + content_len) break;
        }
        if (buf.items.len > 16 * 1024 * 1024) return error.RequestTooLarge;
    }
    return buf.toOwnedSlice(a);
}

fn parseContentLength(headers: []const u8) usize {
    var it = std.mem.splitSequence(u8, headers, "\r\n");
    while (it.next()) |line| {
        if (line.len > 15 and std.ascii.eqlIgnoreCase(line[0..15], "content-length:")) {
            const val = std.mem.trim(u8, line[15..], " \t");
            return std.fmt.parseInt(usize, val, 10) catch 0;
        }
    }
    return 0;
}

fn sendJson(a: Allocator, fd: c_int, status: []const u8, body: []const u8) !void {
    const hdr = try std.fmt.allocPrint(
        a,
        "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ status, body.len },
    );
    defer a.free(hdr);
    try writeAll(fd, hdr);
    try writeAll(fd, body);
}

fn sendText(a: Allocator, fd: c_int, status: []const u8, body: []const u8) !void {
    const hdr = try std.fmt.allocPrint(
        a,
        "HTTP/1.1 {s}\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ status, body.len },
    );
    defer a.free(hdr);
    try writeAll(fd, hdr);
    try writeAll(fd, body);
}

fn sendSseHeaders(fd: c_int) !void {
    try writeAll(
        fd,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
    );
}

fn appendJsonEscaped(a: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(a, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            0x00...0x08, 0x0b, 0x0c, 0x0e...0x1f => {
                var b: [6]u8 = undefined;
                const esc = try std.fmt.bufPrint(&b, "\\u{x:0>4}", .{ch});
                try out.appendSlice(a, esc);
            },
            else => try out.append(a, ch),
        }
    }
    try out.append(a, '"');
}

fn handleConn(
    shared: *SharedState,
    fd: c_int,
    rng: *std.Random.DefaultPrng,
    req_id: u64,
) !void {
    const a = shared.a;
    const raw = try readHttpRequest(a, fd);
    defer a.free(raw);
    if (raw.len == 0) return;

    const line_end = std.mem.indexOf(u8, raw, "\r\n") orelse return;
    const req_line = raw[0..line_end];
    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method = parts.next() orelse return;
    const path_raw = parts.next() orelse return;
    const path = if (std.mem.indexOfScalar(u8, path_raw, '?')) |q| path_raw[0..q] else path_raw;

    const body_start = (std.mem.indexOf(u8, raw, "\r\n\r\n") orelse raw.len) + 4;
    const body = if (body_start <= raw.len) raw[body_start..] else "";

    // No cumulative totals here, as upstream: a dashboard that finds them in /health skips the /metrics scrape.
    if (std.mem.eql(u8, method, "GET") and (std.mem.eql(u8, path, "/health") or std.mem.eql(u8, path, "/healthz"))) {
        const st = shared.sched.snapshotStats();
        const pool_toks: u64 = @as(u64, shared.eng.num_slots) * shared.eng.max_seq;
        const free_toks: u64 = if (pool_toks > st.used_kv_tokens) pool_toks - st.used_kv_tokens else 0;
        const resp = try std.fmt.allocPrint(
            a,
            "{{\"status\":\"ok\",\"model\":\"{s}\",\"model_ids\":[\"{s}\"],\"max_batch_size\":{d},\"warming\":false,\"backend\":\"cuda\",\"device\":\"NVIDIA GB10\",\"context_length\":{d},\"max_model_len\":{d},\"lanes\":{d},\"requests_running\":{d},\"requests_waiting\":{d},\"streams\":{{\"decoding\":{d},\"prefilling\":{d},\"paused\":0}},\"pool_tokens\":{d},\"pool_free_tokens\":{d},\"live\":{{\"connections\":{d},\"waiting\":{d},\"decode_tokens_per_second\":{d:.1},\"prefill_tokens_per_second\":{d:.1}}}}}",
            .{ MODEL_ID, MODEL_ID, shared.eng.num_slots, shared.eng.max_seq, shared.eng.max_seq, shared.eng.num_slots, st.running, st.waiting, st.decoding, st.prefilling, pool_toks, free_toks, st.running, st.waiting, st.live_decode_tps, st.live_prefill_tps },
        );
        defer a.free(resp);
        return sendJson(a, fd, "200 OK", resp);
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/load")) {
        const st = shared.sched.snapshotStats();
        const pf_comp = st.prompt_tokens_total -| st.prefill_cache_tokens_total;
        const resp = try std.fmt.allocPrint(
            a,
            "{{\"model\":\"{s}\",\"parked\":false,\"lanes\":{d},\"running\":{d},\"waiting\":{d},\"requests_started\":{d},\"tokens\":{{\"prefill_compute\":{d},\"prefill_cache\":{d},\"decode\":{d}}},\"busy_us\":{{\"prefill\":{d},\"decode\":{d}}}}}",
            .{ MODEL_ID, shared.eng.num_slots, st.running, st.waiting, st.requests_started, pf_comp, st.prefill_cache_tokens_total, st.completion_tokens_total, @as(u64, @intFromFloat(st.prefill_seconds_total * 1e6)), @as(u64, @intFromFloat(st.decode_seconds_total * 1e6)) },
        );
        defer a.free(resp);
        return sendJson(a, fd, "200 OK", resp);
    }
    if (std.mem.eql(u8, method, "GET") and (std.mem.eql(u8, path, "/metrics") or std.mem.eql(u8, path, "/v1/metrics"))) {
        const st = shared.sched.snapshotStats();
        const pool_toks: f64 = @floatFromInt(@as(u64, shared.eng.num_slots) * shared.eng.max_seq);
        const kv_ratio: f64 = if (pool_toks > 0.0) @as(f64, @floatFromInt(st.used_kv_tokens)) / pool_toks else 0.0;
        const pf_comp = st.prompt_tokens_total -| st.prefill_cache_tokens_total;
        const f = st.fin;
        const sec = struct {
            fn of(ns: u64) f64 {
                return @as(f64, @floatFromInt(ns)) / 1e9;
            }
        }.of;
        // Upstream TensorFold's series names and meanings: the token and time totals move when a request finishes,
        // scheduler_tokens_total as the work happens, and the two rates are the 2 s live figures /health reports.
        const body_txt = try std.fmt.allocPrint(
            a,
            "tensorfold:lanes {d}\ntensorfold:requests_running {d}\ntensorfold:requests_waiting {d}\ntensorfold:requests_started_total {d}\n" ++
                "tensorfold:generation_tokens_running {d}\ntensorfold:generation_tokens_total {d}\n" ++
                "tensorfold:prompt_tokens_total {d}\ntensorfold:prompt_tokens_cached_total {d}\n" ++
                "tensorfold:request_prefill_seconds_sum {d:.6}\ntensorfold:request_prefill_seconds_count {d}\n" ++
                "tensorfold:request_decode_seconds_sum {d:.6}\ntensorfold:request_decode_seconds_count {d}\n" ++
                "tensorfold:request_time_per_output_token_seconds_sum {d:.6}\ntensorfold:request_time_per_output_token_seconds_count {d}\n" ++
                "tensorfold:time_to_first_token_seconds_sum {d:.6}\ntensorfold:time_to_first_token_seconds_count {d}\n" ++
                "tensorfold:request_latency_seconds_sum {d:.6}\ntensorfold:request_latency_seconds_count {d}\n" ++
                "tensorfold:decode_rounds_total {d}\n" ++
                "tensorfold:scheduler_tokens_total{{mode=\"prefill_compute\"}} {d}\ntensorfold:scheduler_tokens_total{{mode=\"prefill_cache\"}} {d}\ntensorfold:scheduler_tokens_total{{mode=\"decode\"}} {d}\n" ++
                "tensorfold:prefill_busy_seconds_total {d:.6}\ntensorfold:decode_tokens_per_second {d:.1}\ntensorfold:prefill_tokens_per_second {d:.1}\n" ++
                "tensorfold:mtp_drafted_total {d}\ntensorfold:mtp_accepted_total {d}\n" ++
                "tensorfold:num_requests_running {d}\ntensorfold:num_requests_waiting {d}\ntensorfold:kv_cache_usage_ratio {d:.6}\n",
            .{
                shared.eng.num_slots,          st.running,                 st.waiting,               st.requests_started,
                st.generation_tokens_running,  f.generation_tokens,        f.prompt_tokens,          f.cached_tokens,
                sec(f.prefill_ns),             f.requests,                 sec(f.decode_ns),         f.requests,
                f.tpot_seconds,                f.requests,                 sec(f.ttft_ns),           f.requests,
                sec(f.latency_ns),             f.requests,                 st.decode_rounds_total,   pf_comp,
                st.prefill_cache_tokens_total, st.completion_tokens_total, st.prefill_seconds_total, st.live_decode_tps,
                st.live_prefill_tps,           st.drafted_total,           st.accepted_total,        st.running,
                st.waiting,                    kv_ratio,
            },
        );
        defer a.free(body_txt);
        return sendText(a, fd, "200 OK", body_txt);
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) {
        const resp = try std.fmt.allocPrint(
            a,
            "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"tensorfold\",\"arch\":\"mistral5\",\"context_length\":{d},\"max_model_len\":{d}}}]}}",
            .{ MODEL_ID, shared.eng.max_seq, shared.eng.max_seq },
        );
        defer a.free(resp);
        return sendJson(a, fd, "200 OK", resp);
    }
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/tokenize")) {
        return handleTokenize(a, fd, shared.tk, body);
    }
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/completions")) {
        return handleCompletions(shared, fd, rng, req_id, body, false);
    }
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/chat/completions")) {
        return handleCompletions(shared, fd, rng, req_id, body, true);
    }
    return sendJson(a, fd, "404 Not Found", "{\"error\":\"not found\"}");
}

fn handleTokenize(a: Allocator, fd: c_int, tk: *const tekken.Tekken, body: []const u8) !void {
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch {
        return sendJson(a, fd, "400 Bad Request", "{\"error\":\"invalid json\"}");
    };
    defer parsed.deinit();
    const o = parsed.value.object;
    const prompt = if (o.get("prompt")) |v| (if (v == .string) v.string else "") else "";
    const add_spec = if (o.get("add_special_tokens")) |v| (if (v == .bool) v.bool else true) else true;
    const enc = try tk.encode(prompt, false);
    defer a.free(enc);

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try out.appendSlice(a, "{\"tokens\":[");
    var first = true;
    if (add_spec) {
        try out.appendSlice(a, "1");
        first = false;
    }
    for (enc) |id| {
        if (!first) try out.append(a, ',');
        first = false;
        var b: [16]u8 = undefined;
        try out.appendSlice(a, try std.fmt.bufPrint(&b, "{d}", .{id}));
    }
    try out.appendSlice(a, "]}");
    return sendJson(a, fd, "200 OK", out.items);
}

fn getJsonF32(o: std.json.ObjectMap, key: []const u8, default: f32) f32 {
    const v = o.get(key) orelse return default;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => default,
    };
}

fn getJsonU32(o: std.json.ObjectMap, key: []const u8, default: u32) u32 {
    const v = o.get(key) orelse return default;
    return if (v == .integer and v.integer > 0) @intCast(v.integer) else default;
}

fn getJsonBool(o: std.json.ObjectMap, key: []const u8, default: bool) bool {
    const v = o.get(key) orelse return default;
    return if (v == .bool) v.bool else default;
}

fn handleCompletions(
    shared: *SharedState,
    fd: c_int,
    rng: *std.Random.DefaultPrng,
    req_id: u64,
    body: []const u8,
    is_chat: bool,
) !void {
    const a = shared.a;
    const io = shared.io;
    const eng = shared.eng;
    const tk = shared.tk;
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch {
        return sendJson(a, fd, "400 Bad Request", "{\"error\":\"invalid json\"}");
    };
    defer parsed.deinit();
    if (parsed.value != .object) return sendJson(a, fd, "400 Bad Request", "{\"error\":\"expected object\"}");
    const o = parsed.value.object;

    const max_tokens = getJsonU32(o, "max_tokens", getJsonU32(o, "max_completion_tokens", 1024));
    const temperature = getJsonF32(o, "temperature", 0.0);
    const top_p = getJsonF32(o, "top_p", 0.95);
    const min_p = getJsonF32(o, "min_p", 0.0);
    const stream = getJsonBool(o, "stream", false);

    // Encode prompt / messages into Tekken v15 token IDs
    var in_ids: []u32 = undefined;
    if (is_chat) {
        const msgs_val = o.get("messages") orelse return sendJson(a, fd, "400 Bad Request", "{\"error\":\"missing messages\"}");
        if (msgs_val != .array) return sendJson(a, fd, "400 Bad Request", "{\"error\":\"messages must be array\"}");
        var msgs: std.ArrayList(chat_mod.Message) = .empty;
        defer msgs.deinit(a);
        for (msgs_val.array.items) |mv| {
            if (mv != .object) continue;
            const role = if (mv.object.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
            var content: []const u8 = "";
            if (mv.object.get("content")) |cv| {
                if (cv == .string) {
                    content = cv.string;
                } else if (cv == .array) {
                    // Concatenate text parts for multimodal/OpenCode content arrays
                    var joined: std.ArrayList(u8) = .empty;
                    for (cv.array.items) |part| {
                        if (part == .object) if (part.object.get("text")) |tv| if (tv == .string) {
                            try joined.appendSlice(a, tv.string);
                        };
                    }
                    content = try joined.toOwnedSlice(a);
                }
            }
            try msgs.append(a, .{ .role = role, .content = content });
        }
        in_ids = try chat_mod.formatMessages(a, tk, msgs.items);
    } else {
        const prompt = if (o.get("prompt")) |v| (if (v == .string) v.string else "") else "";
        const raw_enc = try tk.encode(prompt, false);
        defer a.free(raw_enc);
        in_ids = try a.alloc(u32, raw_enc.len + 1);
        in_ids[0] = chat_mod.Special.bos;
        @memcpy(in_ids[1..], raw_enc);
    }
    defer a.free(in_ids);

    if (in_ids.len + 1 >= eng.max_seq) {
        return sendJson(a, fd, "400 Bad Request", "{\"error\":\"prompt exceeds max_seq\"}");
    }

    // Submit to continuous batching scheduler (batched prefill + M=B decode).
    var req_state = sched_mod.ReqState{
        .a = a,
        .io = io,
        .prompt_ids = in_ids,
        .max_tokens = max_tokens,
        .temperature = temperature,
        .top_p = top_p,
        .min_p = min_p,
        .rng = rng.*,
    };
    defer {
        req_state.cancel();
        // Wait for scheduler to release req_state before stack unwind.
        while (true) {
            req_state.mu.lockUncancelable(io);
            const is_done = req_state.done;
            if (!is_done) req_state.cond.waitUncancelable(io, &req_state.mu);
            req_state.mu.unlock(io);
            if (is_done) break;
        }
        req_state.tokens.deinit(a);
    }
    try shared.sched.submit(&req_state);

    if (stream) try sendSseHeaders(fd);

    var gen_content: std.ArrayList(u8) = .empty;
    defer gen_content.deinit(a);
    var gen_reason: std.ArrayList(u8) = .empty;
    defer gen_reason.deinit(a);

    var in_think = false;
    var comp_tokens: u32 = 0;

    while (req_state.popToken()) |tok| {
        comp_tokens += 1;
        var is_control = false;
        if (is_chat and tok == chat_mod.Special.think) {
            in_think = true;
            is_control = true;
        } else if (is_chat and tok == chat_mod.Special.think_end) {
            in_think = false;
            is_control = true;
        }

        if (!is_control) {
            const single = [_]u32{tok};
            const piece = try tk.decode(&single, true);
            defer a.free(piece);

            if (stream) {
                var chunk: std.ArrayList(u8) = .empty;
                defer chunk.deinit(a);
                if (is_chat) {
                    const field = if (in_think) "reasoning_content" else "content";
                    try chunk.appendSlice(a, "data: {\"id\":\"cmpl-");
                    var idb: [24]u8 = undefined;
                    try chunk.appendSlice(a, try std.fmt.bufPrint(&idb, "{d}", .{req_id}));
                    try chunk.appendSlice(a, "\",\"object\":\"chat.completion.chunk\",\"model\":\"" ++ MODEL_ID ++ "\",\"choices\":[{\"index\":0,\"delta\":{\"");
                    try chunk.appendSlice(a, field);
                    try chunk.appendSlice(a, "\":");
                    try appendJsonEscaped(a, &chunk, piece);
                    try chunk.appendSlice(a, "},\"finish_reason\":null}]}\n\n");
                } else {
                    try chunk.appendSlice(a, "data: {\"id\":\"cmpl-");
                    var idb: [24]u8 = undefined;
                    try chunk.appendSlice(a, try std.fmt.bufPrint(&idb, "{d}", .{req_id}));
                    try chunk.appendSlice(a, "\",\"object\":\"text_completion\",\"model\":\"" ++ MODEL_ID ++ "\",\"choices\":[{\"index\":0,\"text\":");
                    try appendJsonEscaped(a, &chunk, piece);
                    try chunk.appendSlice(a, ",\"finish_reason\":null}]}\n\n");
                }
                writeAll(fd, chunk.items) catch {
                    req_state.cancel();
                    return;
                };
            } else {
                if (in_think) {
                    try gen_reason.appendSlice(a, piece);
                } else {
                    try gen_content.appendSlice(a, piece);
                }
            }
        }
    }
    const finish_reason = req_state.finish_reason;
    const pref_s = @as(f64, @floatFromInt(req_state.prefill_ns)) / 1e9;
    const dec_s = @as(f64, @floatFromInt(@max(req_state.decode_end_ns - req_state.decode_start_ns, 1))) / 1e9;
    const tok_s = if (comp_tokens > 1) @as(f64, @floatFromInt(comp_tokens - 1)) / dec_s else 0.0;
    std.debug.print("Req #{d}: prompt={d} ({d:.3}s) gen={d} ({d:.2} tok/s) finish={s}\n", .{
        req_id,
        in_ids.len,
        pref_s,
        comp_tokens,
        tok_s,
        finish_reason,
    });

    if (stream) {
        var fin: std.ArrayList(u8) = .empty;
        defer fin.deinit(a);
        const obj_type = if (is_chat) "chat.completion.chunk" else "text_completion";
        const body_chunk = try std.fmt.allocPrint(
            a,
            "data: {{\"id\":\"cmpl-{d}\",\"object\":\"{s}\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n\ndata: [DONE]\n\n",
            .{ req_id, obj_type, MODEL_ID, finish_reason, in_ids.len, comp_tokens, in_ids.len + comp_tokens },
        );
        defer a.free(body_chunk);
        try writeAll(fd, body_chunk);
        return;
    }

    var resp: std.ArrayList(u8) = .empty;
    defer resp.deinit(a);
    if (is_chat) {
        const hdr = try std.fmt.allocPrint(
            a,
            "{{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":",
            .{ req_id, MODEL_ID },
        );
        defer a.free(hdr);
        try resp.appendSlice(a, hdr);
        try appendJsonEscaped(a, &resp, gen_content.items);
        if (gen_reason.items.len > 0) {
            try resp.appendSlice(a, ",\"reasoning_content\":");
            try appendJsonEscaped(a, &resp, gen_reason.items);
        }
        const tail = try std.fmt.allocPrint(
            a,
            "}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}",
            .{ finish_reason, in_ids.len, comp_tokens, in_ids.len + comp_tokens },
        );
        defer a.free(tail);
        try resp.appendSlice(a, tail);
    } else {
        const hdr = try std.fmt.allocPrint(
            a,
            "{{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":",
            .{ req_id, MODEL_ID },
        );
        defer a.free(hdr);
        try resp.appendSlice(a, hdr);
        try appendJsonEscaped(a, &resp, gen_content.items);
        const tail = try std.fmt.allocPrint(
            a,
            ",\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}",
            .{ finish_reason, in_ids.len, comp_tokens, in_ids.len + comp_tokens },
        );
        defer a.free(tail);
        try resp.appendSlice(a, tail);
    }
    return sendJson(a, fd, "200 OK", resp.items);
}
