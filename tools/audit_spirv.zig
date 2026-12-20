//! Build-time SPIR-V disassembly auditor (`zig build audit-shaders`).
//! Guards against two verified Zig 0.17 SPIR-V pitfalls:
//! 1. `OpSConvert` widening unsigned 8/16-bit types (`u8` / `u16` scalar or vector), which sign-extends instead of zero-extending.
//! 2. 64-bit `OpIMul` in BDA address/index math (emulated on NVIDIA).

const std = @import("std");

pub const AuditResult = struct {
    signed_sconvert_count: usize = 0,
    unsigned_sconvert_count: usize = 0,
    unresolved_sconvert_count: usize = 0,
    imul64_count: usize = 0,
};

pub const AuditError = error{
    AuditFailed64BitMul,
    AuditFailedUnsignedSConvert,
    AuditFailedUnresolvedSConvert,
    OutOfMemory,
};

const IntType = struct {
    width: u32,
    signed: bool,
};

fn stripComment(raw_line: []const u8) []const u8 {
    const no_comment = if (std.mem.findScalar(u8, raw_line, ';')) |idx| raw_line[0..idx] else raw_line;
    return std.mem.trim(u8, no_comment, " \t\r");
}

/// Inspect SPIR-V disassembly text. Tracks `OpTypeInt`, `OpTypeVector`, and typed SSA value
/// definitions so `OpSConvert` operands are verified by source integer width and signedness,
/// independent of `spirv-dis` friendly names.
pub fn auditDisassembly(
    allocator: std.mem.Allocator,
    kernel_name: []const u8,
    text: []const u8,
    emit_logs: bool,
) AuditError!AuditResult {
    var int_types: std.StringHashMap(IntType) = .init(allocator);
    defer int_types.deinit();

    var vec_elem_types: std.StringHashMap([]const u8) = .init(allocator);
    defer vec_elem_types.deinit();

    var value_types: std.StringHashMap([]const u8) = .init(allocator);
    defer value_types.deinit();

    // Pass 1: collect integer types, vector element types, and typed SSA definitions.
    var pass1 = std.mem.splitScalar(u8, text, '\n');
    while (pass1.next()) |raw_line| {
        const line = stripComment(raw_line);
        if (line.len == 0) continue;

        var tok = std.mem.tokenizeAny(u8, line, " \t");
        const lhs = tok.next() orelse continue;
        const eq = tok.next() orelse continue;
        if (!std.mem.eql(u8, eq, "=")) continue;
        const op = tok.next() orelse continue;

        if (std.mem.eql(u8, op, "OpTypeInt")) {
            const w_s = tok.next() orelse continue;
            const s_s = tok.next() orelse continue;
            const width = std.fmt.parseInt(u32, w_s, 10) catch continue;
            const signedness = std.fmt.parseInt(u32, s_s, 10) catch continue;
            try int_types.put(lhs, .{ .width = width, .signed = signedness != 0 });
        } else if (std.mem.eql(u8, op, "OpTypeVector")) {
            const elem_ty = tok.next() orelse continue;
            try vec_elem_types.put(lhs, elem_ty);
        } else if (!std.mem.startsWith(u8, op, "OpType") and
            !std.mem.eql(u8, op, "OpExtInstImport") and
            !std.mem.eql(u8, op, "OpString") and
            !std.mem.eql(u8, op, "OpLabel") and
            !std.mem.eql(u8, op, "OpFunction"))
        {
            const res_ty = tok.next() orelse continue;
            if (res_ty.len > 0 and res_ty[0] == '%') {
                try value_types.put(lhs, res_ty);
            }
        }
    }

    // Resolve vector types whose components are integer types (handles arbitrary declaration order).
    var vit = vec_elem_types.iterator();
    while (vit.next()) |entry| {
        if (int_types.get(entry.value_ptr.*)) |elem_int| {
            try int_types.put(entry.key_ptr.*, elem_int);
        }
    }

    // Pass 2: check `OpSConvert` operand signedness/width and 64-bit `OpIMul`.
    var res: AuditResult = .{};
    var line_no: usize = 0;
    var pass2 = std.mem.splitScalar(u8, text, '\n');
    while (pass2.next()) |raw_line| {
        line_no += 1;
        const line = stripComment(raw_line);
        if (line.len == 0) continue;

        var tok = std.mem.tokenizeAny(u8, line, " \t");
        _ = tok.next() orelse continue; // %result
        const eq = tok.next() orelse continue;
        if (!std.mem.eql(u8, eq, "=")) continue;
        const op = tok.next() orelse continue;

        if (std.mem.eql(u8, op, "OpSConvert")) {
            const dst_ty_id = tok.next();
            const src_val_id = tok.next();
            const dst_int = if (dst_ty_id) |id| int_types.get(id) else null;
            const src_ty_id = if (src_val_id) |id| value_types.get(id) else null;
            const src_int = if (src_ty_id) |id| int_types.get(id) else null;

            if (dst_int == null or src_int == null) {
                if (emit_logs) {
                    std.log.err(
                        "{s}:{d}: OpSConvert has unresolved operand/destination type (operand={s}): {s}",
                        .{ kernel_name, line_no, src_val_id orelse "<missing>", line },
                    );
                }
                res.unresolved_sconvert_count += 1;
            } else if (!src_int.?.signed and (src_int.?.width == 8 or src_int.?.width == 16) and dst_int.?.width > src_int.?.width) {
                if (emit_logs) {
                    std.log.err(
                        "{s}:{d}: OpSConvert widens unsigned {d}-bit operand {s} to {d}-bit (sign-extension bug): {s}",
                        .{ kernel_name, line_no, src_int.?.width, src_val_id.?, dst_int.?.width, line },
                    );
                }
                res.unsigned_sconvert_count += 1;
            } else if (!src_int.?.signed) {
                if (emit_logs) {
                    std.log.warn(
                        "{s}:{d}: OpSConvert on unsigned {d}-bit operand {s} to {d}-bit: {s}",
                        .{ kernel_name, line_no, src_int.?.width, src_val_id.?, dst_int.?.width, line },
                    );
                }
            } else {
                res.signed_sconvert_count += 1;
            }
        } else if (std.mem.eql(u8, op, "OpIMul")) {
            const dst_ty_id = tok.next() orelse continue;
            const is_64 = if (int_types.get(dst_ty_id)) |it|
                it.width == 64
            else
                (std.mem.eql(u8, dst_ty_id, "%ulong") or std.mem.eql(u8, dst_ty_id, "%long"));
            if (is_64) {
                if (emit_logs) {
                    std.log.err(
                        "{s}:{d}: 64-bit OpIMul found (compute BDA offsets in u32 then widen once): {s}",
                        .{ kernel_name, line_no, line },
                    );
                }
                res.imul64_count += 1;
            }
        }
    }

    if (res.imul64_count > 0) return error.AuditFailed64BitMul;
    if (res.unsigned_sconvert_count > 0) return error.AuditFailedUnsignedSConvert;
    if (res.unresolved_sconvert_count > 0) return error.AuditFailedUnresolvedSConvert;
    return res;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var args = try init.minimal.args.iterateAllocator(allocator);
    defer args.deinit();
    _ = args.next(); // exe name
    const kernel_name = args.next() orelse return error.InvalidArgs;
    const spvasm_path = args.next() orelse return error.InvalidArgs;

    const text = try std.Io.Dir.cwd().readFileAlloc(io, spvasm_path, allocator, .limited(16 * 1024 * 1024));
    defer allocator.free(text);

    const res = try auditDisassembly(allocator, kernel_name, text, true);
    if (res.signed_sconvert_count > 0) {
        std.log.info("{s}: audited OK ({d} verified signed OpSConvert, 0 unsigned, 0 64-bit OpIMul)", .{
            kernel_name,
            res.signed_sconvert_count,
        });
    }
}

test "rejects unsigned 8-bit OpSConvert with symbolic IDs and CRLF" {
    const asm_text =
        "%uchar = OpTypeInt 8 0\r\n" ++
        "%int = OpTypeInt 32 1\r\n" ++
        "%val = OpLoad %uchar %ptr ; load u8\r\n" ++
        "%bad = OpSConvert %int %val\r\n";
    try std.testing.expectError(
        error.AuditFailedUnsignedSConvert,
        auditDisassembly(std.testing.allocator, "test_u8", asm_text, false),
    );
}

test "rejects unsigned 16-bit OpSConvert with numeric IDs" {
    const asm_text =
        "%1 = OpTypeInt 16 0\n" ++
        "%2 = OpTypeInt 32 1\n" ++
        "%3 = OpLoad %1 %99\n" ++
        "%4 = OpSConvert %2 %3\n";
    try std.testing.expectError(
        error.AuditFailedUnsignedSConvert,
        auditDisassembly(std.testing.allocator, "test_u16_num", asm_text, false),
    );
}

test "rejects unsigned vector OpSConvert even with forward type reference" {
    const asm_text =
        "%v_src = OpTypeVector %u16_ty 4\n" ++
        "%v_dst = OpTypeVector %i32_ty 4\n" ++
        "%u16_ty = OpTypeInt 16 0\n" ++
        "%i32_ty = OpTypeInt 32 1\n" ++
        "%loaded = OpLoad %v_src %ptr\n" ++
        "%bad = OpSConvert %v_dst %loaded\n";
    try std.testing.expectError(
        error.AuditFailedUnsignedSConvert,
        auditDisassembly(std.testing.allocator, "test_vec", asm_text, false),
    );
}

test "rejects unresolved OpSConvert operand" {
    const asm_text =
        "%int = OpTypeInt 32 1\n" ++
        "%bad = OpSConvert %int %mystery\n";
    try std.testing.expectError(
        error.AuditFailedUnresolvedSConvert,
        auditDisassembly(std.testing.allocator, "test_unresolved", asm_text, false),
    );
}

test "rejects 64-bit OpIMul by declared type and symbolic name" {
    const asm_num =
        "%1 = OpTypeInt 64 0\n" ++
        "%2 = OpIMul %1 %3 %4\n";
    try std.testing.expectError(
        error.AuditFailed64BitMul,
        auditDisassembly(std.testing.allocator, "test_imul64_num", asm_num, false),
    );
    const asm_sym =
        "%2 = OpIMul %ulong %3 %4\n";
    try std.testing.expectError(
        error.AuditFailed64BitMul,
        auditDisassembly(std.testing.allocator, "test_imul64_sym", asm_sym, false),
    );
}

test "permits signed 16-bit OpSConvert, OpUConvert+OpBitcast, and commented-out instructions" {
    const asm_text =
        "; %bad = OpSConvert %int %u8_val\n" ++
        "; %bad2 = OpIMul %ulong %a %b\n" ++
        "%short = OpTypeInt 16 1\n" ++
        "%ushort = OpTypeInt 16 0\n" ++
        "%uint = OpTypeInt 32 0\n" ++
        "%int = OpTypeInt 32 1\n" ++
        "%s16 = OpLoad %short %p0\n" ++
        "%s32 = OpSConvert %int %s16 ; valid signed widening\n" ++
        "%u16 = OpLoad %ushort %p1\n" ++
        "%u32 = OpUConvert %uint %u16\n" ++
        "%i32_from_u = OpBitcast %int %u32\n";
    const res = try auditDisassembly(std.testing.allocator, "test_ok", asm_text, false);
    try std.testing.expectEqual(@as(usize, 1), res.signed_sconvert_count);
    try std.testing.expectEqual(@as(usize, 0), res.unsigned_sconvert_count);
    try std.testing.expectEqual(@as(usize, 0), res.unresolved_sconvert_count);
    try std.testing.expectEqual(@as(usize, 0), res.imul64_count);
}
