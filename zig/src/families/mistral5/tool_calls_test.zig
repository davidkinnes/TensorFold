//! Run from the repository root:
//! zig test -lc --dep tekken -Mroot=zig/src/families/mistral5/server.zig -Mtekken=zig/src/core/tokenizer/tekken.zig
const Tekken = @import("tekken").Tekken;
const std = @import("std");
const chat = @import("chat.zig");
const protocol = @import("tool_calls.zig");
const testing = std.testing;
const Value = std.json.Value;
const Allocator = std.mem.Allocator;
const S = chat.Special;

const fixture =
    \\{"tools":[{"type":"function","function":{"name":"execute","description":"Run","parameters":{"type":"object"},"strict":true}}],
    \\ "messages":[{"role":"system","content":"sys"},{"role":"user","content":[{"type":"text","text":"go"}]},
    \\ {"role":"assistant","content":null,"tool_calls":[
    \\ {"id":"one","type":"function","function":{"name":"execute","arguments":"{\"command\":\"a:b,c\"}"}},
    \\ {"id":"two","type":"function","function":{"name":"execute","arguments":{}}}]},
    \\ {"role":"tool","tool_call_id":"two","content":"B"},
    \\ {"role":"tool","tool_call_id":"one","content":"A"},
    \\ {"role":"user","content":"[TOOL_CALLS]"}]}
;

// Real Tekken encoder/decoder with the byte vocabulary and no merges.
fn tokenizer() !Tekken {
    const a = testing.allocator;
    var tk = Tekken{ .a = a, .bytes = try a.alloc(u8, 256) };
    errdefer tk.deinit();
    for (tk.bytes, 0..) |*b, i| {
        b.* = @intCast(i);
        const token = tk.bytes[i..][0..1];
        try tk.tokens.append(a, token);
        try tk.ranks.put(a, token, @intCast(i));
    }
    try tk.specials.ensureUnusedCapacity(a, 1);
    tk.specials.appendAssumeCapacity(.{ .id = S.calls, .content = try a.dupe(u8, "[TOOL_CALLS]"), .is_control = true });
    return tk;
}

test "v15 tool placement, parallel result order, JSON spacing and literal markers" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const o = (try std.json.parseFromSliceLeaky(Value, a, fixture, .{})).object;
    const opts = try chat.Options.parse(a, o);
    var tk = try tokenizer();
    defer tk.deinit();
    const msgs = o.get("messages").?.array.items;
    const ids = try chat.formatMessages(testing.allocator, &tk, msgs, opts);
    defer testing.allocator.free(ids);
    var rendered: std.ArrayList(u8) = .empty;
    for (ids) |id| {
        if (id < 1000)
            try rendered.appendSlice(a, try std.fmt.allocPrint(a, "<{d}>", .{id}))
        else
            try rendered.append(a, @intCast(id - 1000));
    }
    try testing.expectEqualStrings(
        \\<1><17>sys<18><5>[{"type": "function", "function": {"name": "execute", "description": "Run", "parameters": {"type": "object"}}}]<6><3>go<4><9>execute<32>{"command": "a:b,c"}<9>execute<32>{}<2><7>A<8><7>B<8><3>[TOOL_CALLS]<4>
    , rendered.items);
    try testing.expectError(error.MissingToolResult, chat.formatMessages(testing.allocator, &tk, msgs[0..4], opts));
    msgs[3].object.getPtr("tool_call_id").?.* = .{ .string = "one" };
    try testing.expectError(error.InvalidToolId, chat.formatMessages(testing.allocator, &tk, msgs, opts));
}

fn parser(a: Allocator) !protocol.Parser {
    const o = (try std.json.parseFromSliceLeaky(Value, a, fixture, .{})).object;
    return .{ .arena = a, .options = try chat.Options.parse(a, o), .request = 3453 };
}

const Sink = struct {
    arena: Allocator,
    frames: std.ArrayList(Value) = .empty,

    pub fn send(self: *Sink, frame: []const u8) !void {
        try testing.expect(std.mem.startsWith(u8, frame, "data: "));
        try testing.expect(std.mem.endsWith(u8, frame, "\n\n"));
        const event = try std.json.parseFromSliceLeaky(Value, self.arena, frame[6 .. frame.len - 2], .{});
        const choice = event.object.get("choices").?.array.items[0];
        try testing.expect(choice.object.get("finish_reason").? == .null);
        const call = choice.object.get("delta").?.object.get("tool_calls").?.array.items[0];
        try self.frames.append(self.arena, call);
    }
};

test "reasoning to tool calls, fragmented arguments and matching SSE / JSON" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var p = try parser(a);
    try testing.expect(!try p.consume("Checking."));
    try testing.expect(try p.control(S.think));
    try testing.expect(p.reasoning());
    try testing.expect(try p.control(S.calls));
    try testing.expect(!p.reasoning());
    try testing.expect(try p.consume("exec"));
    try testing.expect(try p.consume("ute"));
    try testing.expect(try p.control(S.args));
    const args =
        \\{"command":"echo \"x}\" 🚀","nested":{"a":[1,2]}}
    ;
    for (args, 0..) |_, i| try testing.expect(try p.consume(args[i..][0..1]));
    try testing.expect(try p.control(S.calls));
    try testing.expect(try p.consume("execute{}"));
    try testing.expectEqualStrings("tool_calls", try p.finish("stop"));
    try testing.expectEqual(2, p.calls.items.len);
    try testing.expect(!std.mem.eql(u8, p.calls.items[0].id, p.calls.items[1].id));
    try testing.expectEqualStrings(args, p.calls.items[0].function.arguments);

    var sink = Sink{ .arena = a };
    try protocol.streamCalls(testing.allocator, &sink, p.request, "model", p.calls.items);
    try testing.expectEqual(2, sink.frames.items.len);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(testing.allocator);
    try out.appendSlice(testing.allocator, "{\"content\":null");
    try protocol.appendCalls(testing.allocator, &out, p.calls.items);
    try out.append(testing.allocator, '}');
    const msg = try std.json.parseFromSliceLeaky(Value, a, out.items, .{});
    const full = msg.object.get("tool_calls").?.array.items;
    for (sink.frames.items, full, p.calls.items, 0..) |chunk, call, want, i| {
        try testing.expectEqual(@as(i64, @intCast(i)), chunk.object.get("index").?.integer);
        try testing.expect(!call.object.contains("index"));
        for ([_]Value{ chunk, call }) |v| {
            try testing.expectEqualStrings(want.id, v.object.get("id").?.string);
            try testing.expectEqualStrings("function", v.object.get("type").?.string);
            const f = v.object.get("function").?.object;
            try testing.expectEqualStrings("execute", f.get("name").?.string);
            try testing.expectEqualStrings(want.function.arguments, f.get("arguments").?.string);
        }
    }
}

test "plain prose never triggers tools and reasoning resumes content" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var p = try parser(arena.allocator());
    try testing.expect(try p.control(S.think));
    try testing.expect(try p.control(S.think_end));
    try testing.expect(!p.reasoning());
    try testing.expect(!try p.consume("[TOOL_CALLS]execute[ARGS]{}"));
    try testing.expect(!try p.consume("execute{\"command\":\"echo\"}"));
    try testing.expectEqualStrings("stop", try p.finish("stop"));
    try testing.expectEqual(0, p.calls.items.len);
}

test "no partial parallel dispatch after malformed, undeclared or truncated calls" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    for ([_][]const u8{ "execute{", "execute", "undeclared{}", "execute{}junk", "execute{\"a\":1,\"a\":2}" }) |bad| {
        var p = try parser(arena.allocator());
        _ = try p.control(S.calls);
        _ = try p.consume("execute{}");
        _ = try p.control(S.calls);
        _ = try p.consume(bad);
        try testing.expectEqualStrings("error", try p.finish("stop"));
        try testing.expectEqual(0, p.calls.items.len);
    }
    var p = try parser(arena.allocator());
    _ = try p.control(S.calls);
    _ = try p.consume("execute{}");
    _ = try p.control(S.calls);
    try testing.expectEqualStrings("length", try p.finish("length"));
    try testing.expectEqual(0, p.calls.items.len);
}

test "none, unsupported choices and single-call limits" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var o = (try std.json.parseFromSliceLeaky(Value, a, fixture, .{})).object;
    try o.put(a, "tool_choice", .{ .string = "none" });
    var p = try parser(a);
    p.options = try chat.Options.parse(a, o);
    try testing.expectEqual(0, p.options.tools.len);
    _ = try p.control(S.calls);
    _ = try p.consume("execute{}");
    try testing.expectEqualStrings("error", try p.finish("stop"));
    try o.put(a, "tool_choice", .{ .string = "required" });
    try testing.expectError(error.UnsupportedToolChoice, chat.Options.parse(a, o));
    try o.put(a, "tool_choice", .{ .string = "auto" });
    try o.put(a, "parallel_tool_calls", .{ .bool = false });
    var single = try parser(a);
    single.options = try chat.Options.parse(a, o);
    for (0..2) |_| {
        _ = try single.control(S.calls);
        _ = try single.consume("execute{}");
    }
    try testing.expectEqualStrings("error", try single.finish("stop"));
    try testing.expectEqual(0, single.calls.items.len);
}

// Exercise the actual HTTP handler and request queue with deterministic
// token output. No network, checkpoint, shell or GPU required.
const Replay = struct {
    pub fn submit(_: Replay, req: anytype) !void {
        defer req.markDone("stop", false);
        req.decode_end_ns = 1_000_000_000;
        try testing.expect(std.mem.indexOfScalar(u32, req.prompt_ids, S.tools) != null);
        try req.pushToken(S.calls);
        for ("execute") |ch| try req.pushToken(1000 + @as(u32, ch));
        try req.pushToken(S.args);
        for ("{\"command\":\"echo\"}") |ch| try req.pushToken(1000 + @as(u32, ch));
    }
};

pub fn checkHttp(comptime handler: anytype) !void {
    var tk = try tokenizer();
    defer tk.deinit();
    const shared = .{
        .a = testing.allocator,
        .io = testing.io,
        .tk = &tk,
        .eng = .{ .max_seq = 4096 },
        .sched = Replay{},
    };
    var rng = std.Random.DefaultPrng.init(1);
    for ([_]bool{ false, true }) |stream| {
        var pipe: [2]std.c.fd_t = undefined;
        try testing.expect(std.c.pipe(&pipe) == 0);
        defer _ = std.c.close(pipe[0]);
        const body = try std.fmt.allocPrint(testing.allocator, "{{\"stream\":{}, {s}", .{ stream, fixture[1..] });
        defer testing.allocator.free(body);
        {
            defer _ = std.c.close(pipe[1]);
            try handler(&shared, pipe[1], &rng, 1, body, true);
        }
        var buffer: [4096]u8 = undefined;
        var n: usize = 0;
        while (n < buffer.len) {
            const count = std.c.read(pipe[0], buffer[n..].ptr, buffer.len - n);
            try testing.expect(count >= 0);
            if (count == 0) break;
            n += @intCast(count);
        }
        const response = buffer[0..n];
        try testing.expect(std.mem.startsWith(u8, response, "HTTP/1.1 200 OK\r\n"));
        const payload = response[(std.mem.indexOf(u8, response, "\r\n\r\n") orelse return error.NoHeaders) + 4 ..];
        var frames = std.mem.splitSequence(u8, payload, "\n\n");
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const result = try std.json.parseFromSliceLeaky(Value, a, if (stream) frames.next().?["data: ".len..] else payload, .{});
        const choice = result.object.get("choices").?.array.items[0].object;
        const message = choice.get(if (stream) "delta" else "message").?.object;
        if (!stream) try testing.expect(message.get("content").? == .null);
        const f = message.get("tool_calls").?.array.items[0].object.get("function").?.object;
        try testing.expectEqualStrings("execute", f.get("name").?.string);
        try testing.expectEqualStrings("{\"command\":\"echo\"}", f.get("arguments").?.string);
        const last = if (stream) try std.json.parseFromSliceLeaky(Value, a, frames.next().?["data: ".len..], .{}) else result;
        try testing.expectEqualStrings("tool_calls", last.object.get("choices").?.array.items[0].object.get("finish_reason").?.string);
        if (stream) try testing.expectEqualStrings("data: [DONE]", frames.next().?);
    }
}
