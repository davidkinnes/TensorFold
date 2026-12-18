//! Tekken v15 tool output. Only an actual [TOOL_CALLS] token can open
//! a call. Never infer a command from untrusted prose or a code sample.
const std = @import("std");
const chat = @import("chat.zig");
const Special = chat.Special;
const Allocator = std.mem.Allocator;

pub const Call = struct {
    id: []const u8,
    type: []const u8 = "function",
    function: struct { name: []const u8, arguments: []const u8 },
};

fn callId(arena: Allocator, request: u64, index: usize) ![]const u8 {
    // Mistral's API uses nine alphanumeric characters. Reserve the low
    // 20 bits for calls in this response (more than the context length).
    const alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    var n = (request << 20) +% index;
    const id = try arena.alloc(u8, 9);
    for (id) |*c| {
        c.* = alphabet[n % alphabet.len];
        n /= alphabet.len;
    }
    return id;
}

pub const Parser = struct {
    arena: Allocator,
    options: chat.Options,
    request: u64,
    state: enum { content, reasoning, name, arguments, invalid } = .content,
    name: std.ArrayList(u8) = .empty,
    arguments: std.ArrayList(u8) = .empty,
    calls: std.ArrayList(Call) = .empty,

    pub fn reasoning(self: *const Parser) bool {
        return self.state == .reasoning;
    }

    /// Return true for tokens consumed by the protocol. Reasoning can end
    /// directly in a call. Ordinary tokens are decoded by the caller.
    pub fn control(self: *Parser, tok: u32) !bool {
        if (self.state == .invalid) return true;
        switch (tok) {
            Special.calls => {
                if (self.state == .arguments) try self.complete();
                if (self.state == .name or self.state == .invalid or self.options.tools.len == 0 or
                    (self.calls.items.len > 0 and !self.options.parallel))
                {
                    self.state = .invalid;
                    return true;
                }
                self.name = .empty;
                self.arguments = .empty;
                self.state = .name;
            },
            Special.args => self.state = if (self.state == .name) .arguments else .invalid,
            Special.think, Special.think_end => {
                if (self.state == .name or self.state == .arguments) {
                    self.state = .invalid;
                } else {
                    self.state = if (tok == Special.think) .reasoning else .content;
                }
            },
            else => return false,
        }
        return true;
    }

    pub fn consume(self: *Parser, piece: []const u8) !bool {
        switch (self.state) {
            .content, .reasoning => return false,
            .invalid => {},
            .arguments => try self.arguments.appendSlice(self.arena, piece),
            .name => {
                // Some generations omit [ARGS]. The opening brace can be
                // merged with either the function name or the first JSON key.
                if (std.mem.indexOfScalar(u8, piece, '{')) |i| {
                    try self.name.appendSlice(self.arena, piece[0..i]);
                    try self.arguments.appendSlice(self.arena, piece[i..]);
                    self.state = .arguments;
                } else try self.name.appendSlice(self.arena, piece);
            },
        }
        return true;
    }

    fn complete(self: *Parser) !void {
        const name = std.mem.trim(u8, self.name.items, " \n\t\r");
        const args = std.mem.trim(u8, self.arguments.items, " \n\t\r");
        self.state = .invalid;
        if (!self.options.allows(name)) return;
        const parsed = std.json.parseFromSlice(std.json.Value, self.arena, args, .{}) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return,
        };
        defer parsed.deinit();
        if (parsed.value != .object) return;
        try self.calls.append(self.arena, .{
            .id = try callId(self.arena, self.request, self.calls.items.len),
            .function = .{ .name = name, .arguments = args },
        });
        self.state = .content;
    }

    /// Validate the entire set before exposing executable calls. Never
    /// dispatch part of a parallel set after a token limit or malformed JSON.
    pub fn finish(self: *Parser, reason: []const u8) ![]const u8 {
        if (!std.mem.eql(u8, reason, "stop")) {
            self.calls.clearRetainingCapacity();
            return reason;
        }
        if (self.state == .arguments) try self.complete();
        if (self.state == .invalid or self.state == .name) {
            self.calls.clearRetainingCapacity();
            return "error";
        }
        return if (self.calls.items.len != 0) "tool_calls" else reason;
    }
};

/// Emit OpenAI deltas only after validation, with a stable index per call.
pub fn streamCalls(a: Allocator, sink: anytype, request: u64, model: []const u8, calls: []const Call) !void {
    for (calls, 0..) |call, i| {
        const id = try std.fmt.allocPrint(a, "cmpl-{d}", .{request});
        defer a.free(id);
        const item = .{
            .index = i,
            .id = call.id,
            .type = call.type,
            .function = call.function,
        };
        const event = .{
            .id = id,
            .object = "chat.completion.chunk",
            .model = model,
            .choices = .{.{
                .index = 0,
                .delta = .{ .tool_calls = .{item} },
                .finish_reason = null,
            }},
        };
        const json = try std.json.Stringify.valueAlloc(a, event, .{});
        defer a.free(json);
        const frame = try std.fmt.allocPrint(a, "data: {s}\n\n", .{json});
        defer a.free(frame);
        try sink.send(frame);
    }
}

pub fn appendCalls(a: Allocator, out: *std.ArrayList(u8), calls: []const Call) !void {
    if (calls.len == 0) return;
    const json = try std.json.Stringify.valueAlloc(a, calls, .{});
    defer a.free(json);
    try out.appendSlice(a, ",\"tool_calls\":");
    try out.appendSlice(a, json);
}
