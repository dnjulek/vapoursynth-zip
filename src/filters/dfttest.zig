//! Host-free CPU DFTTest SIMD kernel (`sbsize=16`, `tbsize` in `{1, 3, 5, 7}`).
//!
//! Architecture (`batch_kxfused_opt`):
//! - Cross-block `V`-wide SIMD (`V = 16` on AVX-512F `.zn4`, `V = 8` on AVX2
//!   `.avx2`, `V = 4` on SSE2 / AArch64 NEON): processes `V` horizontal blocks
//!   in lockstep with zero FFT transposes and 100% lane utilization across all
//!   9 spatial frequency columns (`kx = 0..8`).
//! - Rolling 16-row `f32` ring buffers (`pad_strip` + `acc_strip`) keep per-
//!   thread memory L2/L3-resident (`246..984 KiB` at 1080p) with full FP32
//!   accumulation precision.
//! - `kx`-fused column pipeline with precomputed `dc_sum` and real-column
//!   `rdft16`/`irdft16` symmetry on `kx = 0, 8`.
//! - Pure-SIMD `4x4`-transpose stride-4 gather & ascending-order register
//!   overlap-add for the default `sosize=12` (`block_step=4`), making `.avx2`
//!   and `.zn4` byte-identical across all geometries and options.
//! - Pure-SIMD deterministic `powPosV` for `ftype=0, f0beta` not in `{0.5, 1.0}`
//!   (zero libc `powf` calls).

const std = @import("std");
const math = std.math;
const common = @import("../common.zig");
const simd = @import("simd.zig");
pub const tables = @import("dfttest_tables.zig");

pub const allocator = common.kernel_allocator;
pub const io = common.io;
pub const Tables = tables.Tables;
pub const Args = tables.Args;
pub const InitError = tables.InitError;
pub const BS: usize = 16;

/// Primary SIMD lane width per AOT target (16 on AVX-512F, 8 on AVX2, 4 on SSE2/NEON).
pub const V: comptime_int = if (simd.use_avx512f) 16 else if (simd.use_avx2) 8 else 4;
const FV = @Vector(V, f32);

inline fn fma(comptime T: type, a: T, b: T, c: T) T {
    return simd.madd(T, a, b, c);
}

inline fn fms(comptime T: type, a: T, b: T, c: T) T {
    return simd.madd(T, a, b, -c);
}

inline fn fnms(comptime T: type, a: T, b: T, c: T) T {
    return simd.madd(T, -a, b, c);
}

inline fn splatT(comptime T: type, comptime val: f64) T {
    return switch (@typeInfo(T)) {
        .vector => |vi| @splat(@as(vi.child, @floatCast(val))),
        .float => @floatCast(val),
        else => @compileError("unsupported type"),
    };
}

pub fn PlaneIn(comptime T: type) type {
    return struct {
        ptr: [*]const T,
        stride: usize,
    };
}

// ---------------------------------------------------------------------------
// 16-point 1D FFTW-derived codelets (real forward/inverse + complex)
// ---------------------------------------------------------------------------

inline fn rdft16(comptime T: type, in: *const [16]T, out_re: *[9]T, out_im: *[9]T) void {
    const KP923 = splatT(T, 0.923879532511286756128183189396788286822416626);
    const KP707 = splatT(T, 0.707106781186547524400844362104849039284835938);
    const KP414 = splatT(T, 0.414213562373095048801688724209698078569671875);

    const T1 = in[0];
    const T2 = in[8];
    const T3 = T1 + T2;
    const T4 = in[4];
    const T5 = in[12];
    const T6 = T4 + T5;
    const T7 = T3 + T6;
    const T49 = T4 - T5;
    const T37 = T1 - T2;

    const T8 = in[2];
    const T9 = in[10];
    const T10 = T8 + T9;
    const T38 = T8 - T9;
    const T11 = in[14];
    const T12 = in[6];
    const T13 = T11 + T12;
    const T39 = T11 - T12;

    const T14 = T10 + T13;
    const T50 = T39 - T38;
    const T40 = T38 + T39;

    const T16 = in[1];
    const T17 = in[9];
    const T18 = T16 + T17;
    const T42 = T16 - T17;
    const T19 = in[5];
    const T20 = in[13];
    const T21 = T19 + T20;
    const T43 = T19 - T20;
    const T22 = T18 - T21;
    const T55 = fma(T, KP414, T42, T43);
    const T34 = T18 + T21;
    const T44 = fnms(T, KP414, T43, T42);

    const T23 = in[15];
    const T24 = in[7];
    const T25 = T23 + T24;
    const T45 = T23 - T24;
    const T26 = in[3];
    const T27 = in[11];
    const T28 = T26 + T27;
    const T46 = T27 - T26;
    const T29 = T25 - T28;
    const T54 = fma(T, KP414, T45, T46);
    const T35 = T25 + T28;
    const T47 = fnms(T, KP414, T46, T45);

    out_re[4] = T7 - T14;
    out_im[4] = T35 - T34;

    const T15 = T3 - T6;
    const T30 = T22 + T29;
    out_re[6] = fnms(T, KP707, T30, T15);
    out_re[2] = fma(T, KP707, T30, T15);
    const T31 = T13 - T10;
    const T32 = T29 - T22;
    out_im[2] = fma(T, KP707, T32, T31);
    out_im[6] = fms(T, KP707, T32, T31);

    const T33 = T7 + T14;
    const T36 = T34 + T35;
    out_re[8] = T33 - T36;
    out_re[0] = T33 + T36;
    const T41 = fma(T, KP707, T40, T37);
    const T48 = T44 + T47;
    out_re[7] = fnms(T, KP923, T48, T41);
    out_re[1] = fma(T, KP923, T48, T41);

    const T53 = fnms(T, KP707, T50, T49);
    const T56 = T54 - T55;
    out_im[1] = fms(T, KP923, T56, T53);
    out_im[7] = fma(T, KP923, T56, T53);

    const T57 = fnms(T, KP707, T40, T37);
    const T58 = T55 + T54;
    out_re[5] = fnms(T, KP923, T58, T57);
    out_re[3] = fma(T, KP923, T58, T57);
    const T51 = fma(T, KP707, T50, T49);
    const T52 = T47 - T44;
    out_im[3] = fma(T, KP923, T52, T51);
    out_im[5] = fms(T, KP923, T52, T51);

    out_im[0] = splatT(T, 0.0);
    out_im[8] = splatT(T, 0.0);
}

/// Inverse 16-point real DFT (`hc2r_16`), writing directly in natural spatial order `out[0..15]`.
inline fn irdft16(comptime T: type, in_re: *const [9]T, in_im: *const [9]T, out: *[16]T) void {
    const KP1_847 = splatT(T, 1.847759065022573512256366378793576573644833252);
    const KP414 = splatT(T, 0.414213562373095048801688724209698078569671875);
    const KP1_414 = splatT(T, 1.414213562373095048801688724209698078569671875);
    const KP2 = splatT(T, 2.0);

    const T4 = in_re[4];
    const T18 = in_im[4];
    const T1 = in_re[0];
    const T2 = in_re[8];
    const T3 = T1 + T2;
    const T17 = T1 - T2;
    const T5 = fma(T, KP2, T4, T3);
    const T47 = fnms(T, KP2, T4, T3);
    const T19 = fma(T, KP2, T18, T17);
    const T39 = fnms(T, KP2, T18, T17);

    const T6 = in_re[2];
    const T7 = in_re[6];
    const T20 = T6 - T7;
    const T21 = in_im[2];
    const T22 = in_im[6];
    const T23 = T21 + T22;
    const T8 = T6 + T7;
    const T48 = T21 - T22;
    const T24 = T20 + T23;
    const T40 = T23 - T20;

    const T10 = in_re[1];
    const T11 = in_re[7];
    const T12 = T10 + T11;
    const T26 = T10 - T11;
    const T31 = in_im[1];
    const T32 = in_im[7];
    const T33 = T31 + T32;
    const T51 = T31 - T32;
    const T13 = in_re[5];
    const T14 = in_re[3];
    const T15 = T13 + T14;
    const T34 = T13 - T14;
    const T27 = in_im[5];
    const T28 = in_im[3];
    const T29 = T27 + T28;
    const T52 = T27 - T28;
    const T30 = T26 + T29;
    const T35 = T33 - T34;
    const T53 = T51 - T52;
    const T50 = T12 - T15;
    const T43 = T34 + T33;
    const T42 = T26 - T29;

    {
        const T9 = fma(T, KP2, T8, T5);
        const T16 = T12 + T15;
        out[8] = fnms(T, KP2, T16, T9);
        out[0] = fma(T, KP2, T16, T9);
        const T55 = fnms(T, KP2, T48, T47);
        const T56 = T53 - T50;
        out[2] = fnms(T, KP1_414, T56, T55);
        out[10] = fma(T, KP1_414, T56, T55);
    }
    {
        const T57 = fnms(T, KP2, T8, T5);
        const T58 = T52 + T51;
        out[4] = fnms(T, KP2, T58, T57);
        out[12] = fma(T, KP2, T58, T57);
        const T25 = fma(T, KP1_414, T24, T19);
        const T36 = fma(T, KP414, T35, T30);
        out[7] = fnms(T, KP1_847, T36, T25);
        out[15] = fma(T, KP1_847, T36, T25);
    }
    {
        const T37 = fnms(T, KP1_414, T24, T19);
        const T38 = fnms(T, KP414, T30, T35);
        out[3] = fnms(T, KP1_847, T38, T37);
        out[11] = fma(T, KP1_847, T38, T37);
        const T45 = fma(T, KP1_414, T40, T39);
        const T46 = fma(T, KP414, T42, T43);
        out[5] = fnms(T, KP1_847, T46, T45);
        out[13] = fma(T, KP1_847, T46, T45);
    }
    {
        const T49 = fma(T, KP2, T48, T47);
        const T54 = T50 + T53;
        out[6] = fnms(T, KP1_414, T54, T49);
        out[14] = fma(T, KP1_414, T54, T49);
        const T41 = fnms(T, KP1_414, T40, T39);
        const T44 = fnms(T, KP414, T43, T42);
        out[9] = fnms(T, KP1_847, T44, T41);
        out[1] = fma(T, KP1_847, T44, T41);
    }
}

inline fn dft16(comptime T: type, re: *[16]T, im: *[16]T) void {
    const KP923 = splatT(T, 0.923879532511286756128183189396788286822416626);
    const KP414 = splatT(T, 0.414213562373095048801688724209698078569671875);
    const KP707 = splatT(T, 0.707106781186547524400844362104849039284835938);

    const T1 = re[0];
    const T2 = re[8];
    const T3 = T1 + T2;
    const T47 = T1 - T2;
    const T32 = im[0];
    const T33 = im[8];
    const T34 = T32 + T33;
    const T82 = T32 - T33;
    const T4 = re[4];
    const T5 = re[12];
    const T6 = T4 + T5;
    const T81 = T4 - T5;
    const T35 = im[4];
    const T36 = im[12];
    const T37 = T35 + T36;
    const T48 = T35 - T36;
    const T7 = T3 + T6;
    const T115 = T3 - T6;
    const T129 = T34 - T37;
    const T38 = T34 + T37;
    const T49 = T47 - T48;
    const T95 = T47 + T48;
    const T105 = T82 - T81;
    const T83 = T81 + T82;

    const T23 = re[15];
    const T24 = re[7];
    const T25 = T23 + T24;
    const T74 = T23 - T24;
    const T70 = im[15];
    const T71 = im[7];
    const T72 = T70 - T71;
    const T124 = T70 + T71;
    const T26 = re[3];
    const T27 = re[11];
    const T28 = T26 + T27;
    const T69 = T26 - T27;
    const T75 = im[3];
    const T76 = im[11];
    const T77 = T75 - T76;
    const T125 = T75 + T76;
    const T29 = T25 + T28;
    const T126 = T124 - T125;
    const T141 = T124 + T125;
    const T73 = T69 + T72;
    const T78 = T74 - T77;
    const T102 = T72 - T69;
    const T123 = T25 - T28;
    const T101 = T74 + T77;

    const T8 = re[2];
    const T9 = re[10];
    const T10 = T8 + T9;
    const T51 = T8 - T9;
    const T39 = im[2];
    const T40 = im[10];
    const T41 = T39 + T40;
    const T50 = T39 - T40;
    const T11 = re[14];
    const T12 = re[6];
    const T13 = T11 + T12;
    const T53 = T11 - T12;
    const T42 = im[14];
    const T43 = im[6];
    const T44 = T42 + T43;
    const T54 = T42 - T43;
    const T14 = T10 + T13;
    const T116 = T41 - T44;
    const T130 = T13 - T10;
    const T45 = T41 + T44;
    const T52 = T50 - T51;
    const T84 = T53 - T54;
    const T85 = T51 + T50;
    const T55 = T53 + T54;

    const T16 = re[1];
    const T17 = re[9];
    const T18 = T16 + T17;
    const T63 = T16 - T17;
    const T59 = im[1];
    const T60 = im[9];
    const T61 = T59 - T60;
    const T119 = T59 + T60;
    const T19 = re[5];
    const T20 = re[13];
    const T21 = T19 + T20;
    const T58 = T19 - T20;
    const T64 = im[5];
    const T65 = im[13];
    const T66 = T64 - T65;
    const T120 = T64 + T65;
    const T22 = T18 + T21;
    const T121 = T119 - T120;
    const T140 = T119 + T120;
    const T62 = T58 + T61;
    const T67 = T63 - T66;
    const T99 = T61 - T58;
    const T118 = T18 - T21;
    const T98 = T63 + T66;

    {
        const T15 = T7 + T14;
        const T30 = T22 + T29;
        re[8] = T15 - T30;
        re[0] = T15 + T30;
        const T143 = T38 + T45;
        const T144 = T140 + T141;
        im[8] = T143 - T144;
        im[0] = T143 + T144;
    }
    {
        const T31 = T29 - T22;
        const T46 = T38 - T45;
        im[4] = T31 + T46;
        im[12] = T46 - T31;
        const T139 = T7 - T14;
        const T142 = T140 - T141;
        re[12] = T139 - T142;
        re[4] = T139 + T142;
    }
    {
        const T117 = T115 + T116;
        const T131 = T129 - T130;
        const T122 = T118 + T121;
        const T127 = T123 - T126;
        const T128 = T122 + T127;
        const T132 = T127 - T122;
        re[10] = fnms(T, KP707, T128, T117);
        im[6] = fma(T, KP707, T132, T131);
        re[2] = fma(T, KP707, T128, T117);
        im[14] = fnms(T, KP707, T132, T131);
    }
    {
        const T133 = T115 - T116;
        const T137 = T130 + T129;
        const T134 = T121 - T118;
        const T135 = T123 + T126;
        const T136 = T134 - T135;
        const T138 = T134 + T135;
        re[14] = fnms(T, KP707, T136, T133);
        im[2] = fma(T, KP707, T138, T137);
        re[6] = fma(T, KP707, T136, T133);
        im[10] = fnms(T, KP707, T138, T137);
    }
    {
        const T56 = T52 - T55;
        const T57 = fma(T, KP707, T56, T49);
        const T93 = fnms(T, KP707, T56, T49);
        const T86 = T84 - T85;
        const T87 = fnms(T, KP707, T86, T83);
        const T89 = fma(T, KP707, T86, T83);
        const T68 = fma(T, KP414, T67, T62);
        const T79 = fnms(T, KP414, T78, T73);
        const T80 = T68 - T79;
        const T88 = T68 + T79;
        const T90 = fma(T, KP414, T73, T78);
        const T91 = fnms(T, KP414, T62, T67);
        const T92 = T90 - T91;
        const T94 = T91 + T90;
        re[11] = fnms(T, KP923, T80, T57);
        im[11] = fnms(T, KP923, T92, T89);
        re[3] = fma(T, KP923, T80, T57);
        im[3] = fma(T, KP923, T92, T89);
        im[7] = fnms(T, KP923, T88, T87);
        re[7] = fnms(T, KP923, T94, T93);
        im[15] = fma(T, KP923, T88, T87);
        re[15] = fma(T, KP923, T94, T93);
    }
    {
        const T96 = T85 + T84;
        const T97 = fma(T, KP707, T96, T95);
        const T109 = fnms(T, KP707, T96, T95);
        const T106 = T52 + T55;
        const T107 = fnms(T, KP707, T106, T105);
        const T113 = fma(T, KP707, T106, T105);
        const T100 = fma(T, KP414, T99, T98);
        const T103 = fnms(T, KP414, T102, T101);
        const T104 = T100 + T103;
        const T108 = T103 - T100;
        const T110 = fnms(T, KP414, T98, T99);
        const T111 = fma(T, KP414, T101, T102);
        const T112 = T110 - T111;
        const T114 = T110 + T111;
        re[9] = fnms(T, KP923, T104, T97);
        im[9] = fnms(T, KP923, T114, T113);
        re[1] = fma(T, KP923, T104, T97);
        im[1] = fma(T, KP923, T114, T113);
        im[13] = fnms(T, KP923, T108, T107);
        re[13] = fnms(T, KP923, T112, T109);
        im[5] = fma(T, KP923, T108, T107);
        re[5] = fma(T, KP923, T112, T109);
    }
}

inline fn idft16(comptime T: type, re: *[16]T, im: *[16]T) void {
    const KP923 = splatT(T, 0.923879532511286756128183189396788286822416626);
    const KP414 = splatT(T, 0.414213562373095048801688724209698078569671875);
    const KP707 = splatT(T, 0.707106781186547524400844362104849039284835938);

    const T1 = re[0];
    const T2 = re[8];
    const T3 = T1 + T2;
    const T81 = T1 - T2;
    const T32 = im[0];
    const T33 = im[8];
    const T34 = T32 + T33;
    const T48 = T32 - T33;
    const T4 = re[4];
    const T5 = re[12];
    const T6 = T4 + T5;
    const T47 = T4 - T5;
    const T35 = im[4];
    const T36 = im[12];
    const T37 = T35 + T36;
    const T82 = T35 - T36;
    const T7 = T3 + T6;
    const T115 = T34 - T37;
    const T129 = T3 - T6;
    const T38 = T34 + T37;
    const T49 = T47 + T48;
    const T95 = T81 + T82;
    const T105 = T48 - T47;
    const T83 = T81 - T82;

    const T23 = re[15];
    const T24 = re[7];
    const T25 = T23 + T24;
    const T74 = T23 - T24;
    const T70 = im[15];
    const T71 = im[7];
    const T72 = T70 - T71;
    const T124 = T70 + T71;
    const T26 = re[3];
    const T27 = re[11];
    const T28 = T26 + T27;
    const T69 = T26 - T27;
    const T75 = im[3];
    const T76 = im[11];
    const T77 = T75 - T76;
    const T125 = T75 + T76;
    const T29 = T25 + T28;
    const T126 = T124 - T125;
    const T141 = T124 + T125;
    const T73 = T69 + T72;
    const T78 = T74 - T77;
    const T99 = T74 + T77;
    const T123 = T25 - T28;
    const T98 = T72 - T69;

    const T8 = re[2];
    const T9 = re[10];
    const T10 = T8 + T9;
    const T50 = T8 - T9;
    const T39 = im[2];
    const T40 = im[10];
    const T41 = T39 + T40;
    const T51 = T39 - T40;
    const T11 = re[14];
    const T12 = re[6];
    const T13 = T11 + T12;
    const T54 = T11 - T12;
    const T42 = im[14];
    const T43 = im[6];
    const T44 = T42 + T43;
    const T53 = T42 - T43;
    const T14 = T10 + T13;
    const T116 = T10 - T13;
    const T130 = T44 - T41;
    const T45 = T41 + T44;
    const T52 = T50 + T51;
    const T84 = T50 - T51;
    const T85 = T54 + T53;
    const T55 = T53 - T54;

    const T16 = re[1];
    const T17 = re[9];
    const T18 = T16 + T17;
    const T63 = T16 - T17;
    const T59 = im[1];
    const T60 = im[9];
    const T61 = T59 - T60;
    const T119 = T59 + T60;
    const T19 = re[5];
    const T20 = re[13];
    const T21 = T19 + T20;
    const T58 = T19 - T20;
    const T64 = im[5];
    const T65 = im[13];
    const T66 = T64 - T65;
    const T120 = T64 + T65;
    const T22 = T18 + T21;
    const T121 = T119 - T120;
    const T140 = T119 + T120;
    const T62 = T58 + T61;
    const T67 = T63 - T66;
    const T102 = T63 + T66;
    const T118 = T18 - T21;
    const T101 = T61 - T58;

    {
        const T15 = T7 + T14;
        const T30 = T22 + T29;
        re[8] = T15 - T30;
        re[0] = T15 + T30;
        const T139 = T38 + T45;
        const T142 = T140 + T141;
        im[8] = T139 - T142;
        im[0] = T139 + T142;
    }
    {
        const T31 = T22 - T29;
        const T46 = T38 - T45;
        im[4] = T31 + T46;
        im[12] = T46 - T31;
        const T143 = T7 - T14;
        const T144 = T141 - T140;
        re[12] = T143 - T144;
        re[4] = T143 + T144;
    }
    {
        const T117 = T115 - T116;
        const T131 = T129 + T130;
        const T122 = T118 - T121;
        const T127 = T123 + T126;
        const T128 = T122 - T127;
        const T132 = T122 + T127;
        im[14] = fnms(T, KP707, T128, T117);
        re[2] = fma(T, KP707, T132, T131);
        im[6] = fma(T, KP707, T128, T117);
        re[10] = fnms(T, KP707, T132, T131);
    }
    {
        const T133 = T116 + T115;
        const T137 = T129 - T130;
        const T134 = T118 + T121;
        const T135 = T126 - T123;
        const T136 = T134 + T135;
        const T138 = T135 - T134;
        im[10] = fnms(T, KP707, T136, T133);
        re[6] = fma(T, KP707, T138, T137);
        im[2] = fma(T, KP707, T136, T133);
        re[14] = fnms(T, KP707, T138, T137);
    }
    {
        const T56 = T52 + T55;
        const T57 = fma(T, KP707, T56, T49);
        const T89 = fnms(T, KP707, T56, T49);
        const T86 = T84 + T85;
        const T87 = fnms(T, KP707, T86, T83);
        const T93 = fma(T, KP707, T86, T83);
        const T68 = fma(T, KP414, T67, T62);
        const T79 = fnms(T, KP414, T78, T73);
        const T80 = T68 + T79;
        const T88 = T79 - T68;
        const T90 = fnms(T, KP414, T62, T67);
        const T91 = fma(T, KP414, T73, T78);
        const T92 = T90 - T91;
        const T94 = T90 + T91;
        im[9] = fnms(T, KP923, T80, T57);
        re[9] = fnms(T, KP923, T94, T93);
        im[1] = fma(T, KP923, T80, T57);
        re[1] = fma(T, KP923, T94, T93);
        re[13] = fnms(T, KP923, T88, T87);
        im[13] = fnms(T, KP923, T92, T89);
        re[5] = fma(T, KP923, T88, T87);
        im[5] = fma(T, KP923, T92, T89);
    }
    {
        const T96 = T55 - T52;
        const T97 = fma(T, KP707, T96, T95);
        const T113 = fnms(T, KP707, T96, T95);
        const T106 = T84 - T85;
        const T107 = fnms(T, KP707, T106, T105);
        const T109 = fma(T, KP707, T106, T105);
        const T100 = fma(T, KP414, T99, T98);
        const T103 = fnms(T, KP414, T102, T101);
        const T104 = T100 - T103;
        const T108 = T103 + T100;
        const T110 = fma(T, KP414, T101, T102);
        const T111 = fnms(T, KP414, T98, T99);
        const T112 = T110 - T111;
        const T114 = T110 + T111;
        re[11] = fnms(T, KP923, T104, T97);
        im[11] = fnms(T, KP923, T112, T109);
        re[3] = fma(T, KP923, T104, T97);
        im[3] = fma(T, KP923, T112, T109);
        im[7] = fnms(T, KP923, T108, T107);
        re[7] = fnms(T, KP923, T114, T113);
        im[15] = fma(T, KP923, T108, T107);
        re[15] = fma(T, KP923, T114, T113);
    }
}

// ---------------------------------------------------------------------------
// Temporal 1D complex DFT (tw = 3, 5, 7) and center-slice inverse DFT
// ---------------------------------------------------------------------------

inline fn dftTemporal(comptime T: type, comptime radius: comptime_int, re: *[2 * radius + 1]T, im: *[2 * radius + 1]T) void {
    if (comptime radius == 0) return;
    if (comptime radius == 1) {
        const C1 = splatT(T, -0.5);
        const S1 = splatT(T, 0.866025403784438646763723170752936183471402627);
        const r0 = re[0];
        const im0 = im[0];
        const sr = re[1] + re[2];
        const si = im[1] + im[2];
        const dr = re[1] - re[2];
        const di = im[1] - im[2];
        const tr = fma(T, C1, sr, r0);
        const ti = fma(T, C1, si, im0);
        re[0] = r0 + sr;
        im[0] = im0 + si;
        re[1] = fma(T, S1, di, tr);
        im[1] = fnms(T, S1, dr, ti);
        re[2] = fnms(T, S1, di, tr);
        im[2] = fma(T, S1, dr, ti);
    } else if (comptime radius == 2) {
        const C1 = splatT(T, 0.309016994374947424102293417182819058860154590);
        const C2 = splatT(T, -0.809016994374947424102293417182819058860154590);
        const S1 = splatT(T, 0.951056516295153572116439333379382143405698634);
        const S2 = splatT(T, 0.587785252292473129168705954639072768597652438);
        const r0 = re[0];
        const im0 = im[0];
        const s1r = re[1] + re[4];
        const s1i = im[1] + im[4];
        const d1r = re[1] - re[4];
        const d1i = im[1] - im[4];
        const s2r = re[2] + re[3];
        const s2i = im[2] + im[3];
        const d2r = re[2] - re[3];
        const d2i = im[2] - im[3];
        re[0] = r0 + s1r + s2r;
        im[0] = im0 + s1i + s2i;
        const t1r = fma(T, C2, s2r, fma(T, C1, s1r, r0));
        const t1i = fma(T, C2, s2i, fma(T, C1, s1i, im0));
        const u1r = fma(T, S2, d2r, S1 * d1r);
        const u1i = fma(T, S2, d2i, S1 * d1i);
        re[1] = t1r + u1i;
        im[1] = t1i - u1r;
        re[4] = t1r - u1i;
        im[4] = t1i + u1r;
        const t2r = fma(T, C1, s2r, fma(T, C2, s1r, r0));
        const t2i = fma(T, C1, s2i, fma(T, C2, s1i, im0));
        const u2r = fnms(T, S1, d2r, S2 * d1r);
        const u2i = fnms(T, S1, d2i, S2 * d1i);
        re[2] = t2r + u2i;
        im[2] = t2i - u2r;
        re[3] = t2r - u2i;
        im[3] = t2i + u2r;
    } else if (comptime radius == 3) {
        const C1 = splatT(T, 0.623489801858733530525004884004239810632274731);
        const C2 = splatT(T, -0.222520933956314404288902564496794759466355569);
        const C3 = splatT(T, -0.900968867902419126236102319507445051165919162);
        const S1 = splatT(T, 0.781831482468029808708444526674057750232334519);
        const S2 = splatT(T, 0.974927912181823607018131682993931217232785801);
        const S3 = splatT(T, 0.433883739117558120475768332848358754609990728);
        const r0 = re[0];
        const im0 = im[0];
        const s1r = re[1] + re[6];
        const s1i = im[1] + im[6];
        const d1r = re[1] - re[6];
        const d1i = im[1] - im[6];
        const s2r = re[2] + re[5];
        const s2i = im[2] + im[5];
        const d2r = re[2] - re[5];
        const d2i = im[2] - im[5];
        const s3r = re[3] + re[4];
        const s3i = im[3] + im[4];
        const d3r = re[3] - re[4];
        const d3i = im[3] - im[4];
        re[0] = r0 + s1r + s2r + s3r;
        im[0] = im0 + s1i + s2i + s3i;

        const t1r = fma(T, C3, s3r, fma(T, C2, s2r, fma(T, C1, s1r, r0)));
        const t1i = fma(T, C3, s3i, fma(T, C2, s2i, fma(T, C1, s1i, im0)));
        const u1r = fma(T, S3, d3r, fma(T, S2, d2r, S1 * d1r));
        const u1i = fma(T, S3, d3i, fma(T, S2, d2i, S1 * d1i));
        re[1] = t1r + u1i;
        im[1] = t1i - u1r;
        re[6] = t1r - u1i;
        im[6] = t1i + u1r;

        const t2r = fma(T, C1, s3r, fma(T, C3, s2r, fma(T, C2, s1r, r0)));
        const t2i = fma(T, C1, s3i, fma(T, C3, s2i, fma(T, C2, s1i, im0)));
        const u2r = fnms(T, S1, d3r, fnms(T, S3, d2r, S2 * d1r));
        const u2i = fnms(T, S1, d3i, fnms(T, S3, d2i, S2 * d1i));
        re[2] = t2r + u2i;
        im[2] = t2i - u2r;
        re[5] = t2r - u2i;
        im[5] = t2i + u2r;

        const t3r = fma(T, C2, s3r, fma(T, C1, s2r, fma(T, C3, s1r, r0)));
        const t3i = fma(T, C2, s3i, fma(T, C1, s2i, fma(T, C3, s1i, im0)));
        const u3r = fma(T, S2, d3r, fnms(T, S1, d2r, S3 * d1r));
        const u3i = fma(T, S2, d3i, fnms(T, S1, d2i, S3 * d1i));
        re[3] = t3r + u3i;
        im[3] = t3i - u3r;
        re[4] = t3r - u3i;
        im[4] = t3i + u3r;
    } else @compileError("unsupported radius");
}

/// Center-slice IDFT (`t = radius`) returning `(out_re, out_im)`.
inline fn idftTemporalCenter(
    comptime T: type,
    comptime radius: comptime_int,
    re: *const [2 * radius + 1]T,
    im: *const [2 * radius + 1]T,
) struct { re: T, im: T } {
    if (comptime radius == 0) return .{ .re = re[0], .im = im[0] };
    if (comptime radius == 1) {
        const WR = splatT(T, -0.5);
        const WI = splatT(T, 0.866025403784438646763723170752936183471402627);
        const sr = re[1] + re[2];
        const si = im[1] + im[2];
        const dr = re[1] - re[2];
        const di = im[1] - im[2];
        return .{
            .re = fnms(T, WI, di, fma(T, WR, sr, re[0])),
            .im = fma(T, WI, dr, fma(T, WR, si, im[0])),
        };
    } else if (comptime radius == 2) {
        const W1R = splatT(T, -0.809016994374947424102293417182819058860154590);
        const W1I = splatT(T, 0.587785252292473129168705954639072768597652438);
        const W2R = splatT(T, 0.309016994374947424102293417182819058860154590);
        const W2I = splatT(T, -0.951056516295153572116439333379382143405698634);
        const s1r = re[1] + re[4];
        const s1i = im[1] + im[4];
        const d1r = re[1] - re[4];
        const d1i = im[1] - im[4];
        const s2r = re[2] + re[3];
        const s2i = im[2] + im[3];
        const d2r = re[2] - re[3];
        const d2i = im[2] - im[3];
        return .{
            .re = fnms(T, W2I, d2i, fma(T, W2R, s2r, fnms(T, W1I, d1i, fma(T, W1R, s1r, re[0])))),
            .im = fma(T, W2I, d2r, fma(T, W2R, s2i, fma(T, W1I, d1r, fma(T, W1R, s1i, im[0])))),
        };
    } else if (comptime radius == 3) {
        const W1R = splatT(T, -0.900968867902419126236102319507445051165919162);
        const W1I = splatT(T, 0.433883739117558120475768332848358754609990728);
        const W2R = splatT(T, 0.623489801858733530525004884004239810632274731);
        const W2I = splatT(T, -0.781831482468029808708444526674057750232334519);
        const W3R = splatT(T, -0.222520933956314404288902564496794759466355569);
        const W3I = splatT(T, 0.974927912181823607018131682993931217232785801);
        const s1r = re[1] + re[6];
        const s1i = im[1] + im[6];
        const d1r = re[1] - re[6];
        const d1i = im[1] - im[6];
        const s2r = re[2] + re[5];
        const s2i = im[2] + im[5];
        const d2r = re[2] - re[5];
        const d2i = im[2] - im[5];
        const s3r = re[3] + re[4];
        const s3i = im[3] + im[4];
        const d3r = re[3] - re[4];
        const d3i = im[3] - im[4];
        var rr = fma(T, W1R, s1r, re[0]);
        var ri = fma(T, W1R, s1i, im[0]);
        rr = fnms(T, W1I, d1i, rr);
        ri = fma(T, W1I, d1r, ri);
        rr = fnms(T, W2I, d2i, fma(T, W2R, s2r, rr));
        ri = fma(T, W2I, d2r, fma(T, W2R, s2i, ri));
        rr = fnms(T, W3I, d3i, fma(T, W3R, s3r, rr));
        ri = fma(T, W3I, d3r, fma(T, W3R, s3i, ri));
        return .{ .re = rr, .im = ri };
    } else @compileError("unsupported radius");
}

// ---------------------------------------------------------------------------
// Deterministic pure-SIMD pow(x, beta) & spectral filter
// ---------------------------------------------------------------------------

/// Deterministic pure-SIMD `x^beta` for `x in (0, 1]` and `beta > 0`.
/// Uses IEEE-754 range reduction + odd-power `log2` (`z=(m-1)/(m+1)`) +
/// degree-6 minimax `exp2`. Zero libc `powf` calls; byte-identical across OSes
/// and across `V in {4, 8, 16}` (AVX2 == AVX-512).
pub inline fn powPosV(comptime n: comptime_int, x: @Vector(n, f32), beta: f32) @Vector(n, f32) {
    const F = @Vector(n, f32);
    const U = @Vector(n, u32);
    const I = @Vector(n, i32);
    const S5 = @Vector(n, u5);

    const xc = @max(x, @as(F, @splat(math.floatMin(f32))));
    const bits: U = @bitCast(xc);
    var ef: F = @floatFromInt(@as(I, @bitCast(bits >> @as(S5, @splat(23)))) - @as(I, @splat(127)));
    var m: F = @bitCast((bits & @as(U, @splat(0x007F_FFFF))) | @as(U, @splat(0x3F80_0000)));
    const gt = m > @as(F, @splat(1.4142135623730951));
    m = @select(f32, gt, m * @as(F, @splat(0.5)), m);
    ef = @select(f32, gt, ef + @as(F, @splat(1.0)), ef);

    const one: F = @splat(1.0);
    const z = (m - one) / (m + one);
    const z2 = z * z;
    var lp: F = @splat(2.8853900817779268 / 7.0);
    lp = fma(F, lp, z2, @splat(2.8853900817779268 / 5.0));
    lp = fma(F, lp, z2, @splat(2.8853900817779268 / 3.0));
    lp = fma(F, lp, z2, @splat(2.8853900817779268));
    const log2_x = fma(F, z, lp, ef);

    const y = log2_x * @as(F, @splat(beta));
    const yc = @max(y, @as(F, @splat(-127.0)));
    const magic: F = @splat(12582912.0);
    const t = yc + magic;
    const r = t - magic;
    const f = yc - r;

    var ep: F = @splat(0.0001534580806037411);
    ep = fma(F, ep, f, @splat(0.0013399932067841291));
    ep = fma(F, ep, f, @splat(0.009618489071726799));
    ep = fma(F, ep, f, @splat(0.05550328642129898));
    ep = fma(F, ep, f, @splat(0.24022646248340607));
    ep = fma(F, ep, f, @splat(0.6931471824645996));
    ep = fma(F, ep, f, one);

    const scale: F = @bitCast((@as(U, @bitCast(t)) << @as(S5, @splat(23))) +% @as(U, @splat(0x3F80_0000)));
    return @select(f32, y >= @as(F, @splat(-126.0)), ep * scale, @as(F, @splat(0.0)));
}

inline fn applyFilterVec(
    comptime ftype_ct: ?u32,
    ftype_rt: u32,
    re: *FV,
    im: *FV,
    sigma: FV,
    sigma2: FV,
    pmin: FV,
    pmax: FV,
    beta: f32,
) void {
    const ftype = if (ftype_ct) |c| c else ftype_rt;
    const zero: FV = @splat(0.0);
    const eps: FV = @splat(1e-15);
    if (ftype == 2) {
        re.* *= sigma;
        im.* *= sigma;
        return;
    }
    const psd = fma(FV, re.*, re.*, im.* * im.*);
    if (ftype == 0) {
        const mult = @max(psd - sigma, zero) / (psd + eps);
        re.* *= mult;
        im.* *= mult;
    } else if (ftype == 1) {
        const keep = psd >= sigma;
        re.* = @select(f32, keep, re.*, zero);
        im.* = @select(f32, keep, im.*, zero);
    } else if (ftype == 6) {
        const mult = @sqrt(@max(psd - sigma, zero) / (psd + eps));
        re.* *= mult;
        im.* *= mult;
    } else if (ftype == 5) {
        const base = @max(psd - sigma, zero) / (psd + eps);
        const mult = @select(f32, psd > sigma, powPosV(V, base, beta), zero);
        re.* *= mult;
        im.* *= mult;
    } else if (ftype == 3) {
        const in_range = (psd >= pmin) & (psd <= pmax);
        const mult = @select(f32, in_range, sigma, sigma2);
        re.* *= mult;
        im.* *= mult;
    } else {
        const mult = sigma * @sqrt(psd * (pmax / fma(FV, psd + pmin, psd + pmax, eps)));
        re.* *= mult;
        im.* *= mult;
    }
}

// ---------------------------------------------------------------------------
// Mirror-padded row loaders & output finalizers (u8, u16, f16, f32)
// ---------------------------------------------------------------------------

inline fn mirrorCoord(g: usize, offset: usize, dim: usize) usize {
    if (g < offset) return offset - g;
    if (g >= offset + dim) return offset + 2 * dim - 2 - g;
    return g - offset;
}

inline fn sampleToF32(comptime T: type, v: T) f32 {
    return switch (T) {
        u8, u16 => @floatFromInt(v),
        f16 => @floatCast(v),
        f32 => v,
        else => @compileError("unsupported sample type"),
    };
}

/// Fill one mirror-padded f32 row of length `pad_w` (pre-multiplied by `t_scale`).
fn fillPaddedRow(
    comptime T: type,
    dst: []f32,
    src_row: [*]const T,
    w: usize,
    ox: usize,
    pad_w: usize,
    t_scale: f32,
) void {
    for (0..ox) |gx| {
        dst[gx] = sampleToF32(T, src_row[ox - gx]) * t_scale;
    }
    const tv: FV = @splat(t_scale);
    var x: usize = 0;
    while (x + V <= w) : (x += V) {
        const vf: FV = switch (T) {
            u8, u16 => @floatFromInt(@as(@Vector(V, T), src_row[x..][0..V].*)),
            f16 => @floatCast(@as(@Vector(V, f16), src_row[x..][0..V].*)),
            f32 => src_row[x..][0..V].*,
            else => @compileError("unsupported sample type"),
        };
        dst[ox + x ..][0..V].* = vf * tv;
    }
    while (x < w) : (x += 1) {
        dst[ox + x] = sampleToF32(T, src_row[x]) * t_scale;
    }
    var gx: usize = ox + w;
    while (gx < pad_w) : (gx += 1) {
        dst[gx] = sampleToF32(T, src_row[ox + 2 * w - 2 - gx]) * t_scale;
    }
}

/// Finalize one completed f32 accumulator row `[ox .. ox + w]` into output plane.
fn finalizeRow(
    comptime T: type,
    dst_row: [*]T,
    acc_row: []const f32,
    ox: usize,
    w: usize,
    peak_f: f32,
) void {
    const src = acc_row[ox..][0..w];
    if (comptime T == f32) {
        @memcpy(dst_row[0..w], src);
    } else if (comptime T == f16) {
        var x: usize = 0;
        while (x + V <= w) : (x += V) {
            const v: FV = src[x..][0..V].*;
            const h: @Vector(V, f16) = @floatCast(v);
            dst_row[x..][0..V].* = h;
        }
        while (x < w) : (x += 1) {
            dst_row[x] = @floatCast(src[x]);
        }
    } else {
        const zero: FV = @splat(0.0);
        const half: FV = @splat(0.5);
        const peak: FV = @splat(peak_f);
        var x: usize = 0;
        while (x + V <= w) : (x += V) {
            const v: FV = src[x..][0..V].*;
            const cl = @max(zero, @min(v + half, peak));
            const qi: @Vector(V, u32) = @intFromFloat(cl);
            const out_v: @Vector(V, T) = @truncate(qi);
            dst_row[x..][0..V].* = out_v;
        }
        while (x < w) : (x += 1) {
            const cl = @max(0.0, @min(src[x] + 0.5, peak_f));
            const q: u32 = @intFromFloat(cl);
            dst_row[x] = @truncate(q);
        }
    }
}

// ---------------------------------------------------------------------------
// Cross-block V-wide gather / scatter helpers
// ---------------------------------------------------------------------------

inline fn gatherRowGeneral(row_ptr: [*]const f32, gx0: usize, step: usize, count: usize, out: *[16]FV) void {
    var arr: [16][V]f32 = undefined;
    if (count == V) {
        inline for (0..V) |b| {
            const p = row_ptr + gx0 + b * step;
            inline for (0..16) |x| arr[x][b] = p[x];
        }
    } else {
        for (0..V) |b| {
            const p = row_ptr + gx0 + @min(b, count - 1) * step;
            inline for (0..16) |x| arr[x][b] = p[x];
        }
    }
    inline for (0..16) |x| out[x] = arr[x];
}

inline fn transpose4x4(r0: @Vector(4, f32), r1: @Vector(4, f32), r2: @Vector(4, f32), r3: @Vector(4, f32)) [4]@Vector(4, f32) {
    const t0 = @shuffle(f32, r0, r1, [4]i32{ 0, ~@as(i32, 0), 1, ~@as(i32, 1) });
    const t1 = @shuffle(f32, r0, r1, [4]i32{ 2, ~@as(i32, 2), 3, ~@as(i32, 3) });
    const t2 = @shuffle(f32, r2, r3, [4]i32{ 0, ~@as(i32, 0), 1, ~@as(i32, 1) });
    const t3 = @shuffle(f32, r2, r3, [4]i32{ 2, ~@as(i32, 2), 3, ~@as(i32, 3) });
    return .{
        @shuffle(f32, t0, t2, [4]i32{ 0, 1, ~@as(i32, 0), ~@as(i32, 1) }),
        @shuffle(f32, t0, t2, [4]i32{ 2, 3, ~@as(i32, 2), ~@as(i32, 3) }),
        @shuffle(f32, t1, t3, [4]i32{ 0, 1, ~@as(i32, 0), ~@as(i32, 1) }),
        @shuffle(f32, t1, t3, [4]i32{ 2, 3, ~@as(i32, 2), ~@as(i32, 3) }),
    };
}

inline fn joinV4Groups(comptime G: comptime_int, grp: [G]@Vector(4, f32)) @Vector(G * 4, f32) {
    if (comptime G == 1) return grp[0];
    if (comptime G == 2) return std.simd.join(grp[0], grp[1]);
    if (comptime G == 4) return std.simd.join(std.simd.join(grp[0], grp[1]), std.simd.join(grp[2], grp[3]));
    @compileError("unsupported V/4");
}

inline fn slideStep4(lo: FV, tail: @Vector(4, f32), comptime shift: comptime_int) FV {
    if (comptime shift == 0) return lo;
    const tail_v: FV = if (comptime V == 4)
        tail
    else if (comptime V == 8)
        std.simd.join(tail, tail)
    else
        std.simd.join(std.simd.join(tail, tail), std.simd.join(tail, tail));
    const mask = comptime blk: {
        var m: [V]i32 = undefined;
        for (0..V) |i| {
            m[i] = if (i + shift < V) @intCast(i + shift) else ~@as(i32, @intCast(i + shift - V));
        }
        break :blk m;
    };
    return @shuffle(f32, lo, tail_v, mask);
}

/// Pure-SIMD stride-4 gather for `sosize == 12` (`step == 4`) and full batch `count == V`.
inline fn gatherRowStep4(row_ptr: [*]const f32, gx0: usize, out: *[16]FV) void {
    const V4 = @Vector(4, f32);
    const G: comptime_int = V / 4;
    const base = row_ptr + gx0;

    var ch_lo: [4][G]V4 = undefined;
    inline for (0..G) |g| {
        const p = base + g * 16;
        const tr = transpose4x4(p[0..4].*, p[4..8].*, p[8..12].*, p[12..16].*);
        inline for (0..4) |c| ch_lo[c][g] = tr[c];
    }
    const pt = base + G * 16;
    const ch_tail = transpose4x4(pt[0..4].*, pt[4..8].*, pt[8..12].*, @splat(0.0));

    inline for (0..4) |c| {
        const lo_v = joinV4Groups(G, ch_lo[c]);
        inline for (0..4) |k| {
            out[k * 4 + c] = slideStep4(lo_v, ch_tail[c], k);
        }
    }
}

inline fn scatterRowGeneral(acc_row: [*]f32, gx0: usize, step: usize, count: usize, vals: *const [16]FV, synth_row: *const [16]f32) void {
    var arr: [16][V]f32 = undefined;
    inline for (0..16) |x| {
        const wv: FV = @splat(synth_row[x]);
        arr[x] = vals[x] * wv;
    }
    if (count == V) {
        inline for (0..V) |b| {
            const p = acc_row + gx0 + b * step;
            inline for (0..16) |x| p[x] += arr[x][b];
        }
    } else {
        for (0..count) |b| {
            const p = acc_row + gx0 + b * step;
            inline for (0..16) |x| p[x] += arr[x][b];
        }
    }
}

/// Pure-SIMD register-level overlap-add scatter for `step == 4` (`sosize == 12`) and `count == V`.
/// Accumulates in exact ascending block order (`k = 3, 2, 1, 0`) via 4x4 transposes so
/// output is byte-identical across `V = 4`, `V = 8`, and `V = 16`.
inline fn scatterRowStep4(acc_row: [*]f32, gx0: usize, vals: *const [16]FV, synth_row: *const [16]f32) void {
    const V4 = @Vector(4, f32);
    const G: comptime_int = V / 4;
    const base = acc_row + gx0;
    const zero_v: FV = @splat(0.0);

    var w: [4][4]FV = undefined;
    inline for (0..4) |k| {
        inline for (0..4) |c| {
            w[k][c] = vals[k * 4 + c] * @as(FV, @splat(synth_row[k * 4 + c]));
        }
    }

    inline for (0..G + 1) |g| {
        const p = base + g * 16;
        const a0: V4 = p[0..4].*;
        const a1: V4 = p[4..8].*;
        const a2: V4 = p[8..12].*;
        const a3: V4 = if (comptime g < G) p[12..16].* else @splat(0.0);
        var acc_c = transpose4x4(a0, a1, a2, a3);

        inline for (0..4) |rk| {
            const k: comptime_int = 3 - rk;
            const idx0: comptime_int = g * 4;
            const any_valid = comptime blk: {
                var ok = false;
                for (0..4) |lane| {
                    const bi = @as(i32, idx0 + lane) - @as(i32, k);
                    if (bi >= 0 and bi < V) ok = true;
                }
                break :blk ok;
            };
            if (comptime any_valid) {
                const mask = comptime blk: {
                    var m: [4]i32 = undefined;
                    for (0..4) |lane| {
                        const bi = @as(i32, idx0 + lane) - @as(i32, k);
                        m[lane] = if (bi >= 0 and bi < V) bi else ~@as(i32, 0);
                    }
                    break :blk m;
                };
                inline for (0..4) |c| {
                    const addv: V4 = @shuffle(f32, w[k][c], zero_v, mask);
                    acc_c[c] += addv;
                }
            }
        }

        const out_r = transpose4x4(acc_c[0], acc_c[1], acc_c[2], acc_c[3]);
        p[0..4].* = out_r[0];
        p[4..8].* = out_r[1];
        p[8..12].* = out_r[2];
        if (comptime g < G) p[12..16].* = out_r[3];
    }
}

// ---------------------------------------------------------------------------
// Heap-allocated batch workspace & kx-fused L1-hot kernel (8 shipped instances)
// ---------------------------------------------------------------------------

const BatchBuf = struct {
    buf_re: [9][7][16]FV align(64) = undefined,
    buf_im: [7][7][16]FV align(64) = undefined,
    center_re: [16][9]FV align(64) = undefined,
    center_im: [16][9]FV align(64) = undefined,
};

noinline fn processBatchKxFused(
    comptime radius: comptime_int,
    comptime fast_default: bool,
    tab: *const Tables,
    ws: *BatchBuf,
    pad_rows: [2 * radius + 1][16][*]const f32,
    acc_rows: [16][*]f32,
    gx0: usize,
    step: usize,
    count: usize,
) void {
    @setEvalBranchQuota(100000);
    const tw: comptime_int = 2 * radius + 1;
    const is_step4 = step == 4 and count == V;
    const ftype: u32 = if (fast_default) 0 else tab.filter_type;
    const zmean_mode: u32 = if (fast_default) 1 else tab.zmean_mode;
    const sigma_scalar: bool = if (fast_default) true else tab.sigma_is_scalar;

    var dc_sum: FV = @splat(0.0);

    // 1. Load + window + X-RDFT16 (+ exact DC sum for zmean)
    for (0..tw) |t| {
        for (0..16) |y| {
            var row_in: [16]FV = undefined;
            if (is_step4) {
                gatherRowStep4(pad_rows[t][y], gx0, &row_in);
            } else {
                gatherRowGeneral(pad_rows[t][y], gx0, step, count, &row_in);
            }
            const wrow = tab.spatial2d_f32[y * 16 ..][0..16];
            inline for (0..16) |x| row_in[x] *= @as(FV, @splat(wrow[x]));

            var rx: [9]FV = undefined;
            var ix: [9]FV = undefined;
            rdft16(FV, &row_in, &rx, &ix);
            if (zmean_mode != 0) {
                dc_sum += rx[0];
            }
            ws.buf_re[0][t][y] = rx[0];
            ws.buf_re[8][t][y] = rx[8];
            inline for (1..8) |kx| {
                ws.buf_re[kx][t][y] = rx[kx];
                ws.buf_im[kx - 1][t][y] = ix[kx];
            }
        }
    }

    const gf: FV = if (zmean_mode != 0) dc_sum * @as(FV, @splat(tab.inv_wfreq0_f32)) else @splat(0.0);
    const sig_sc: FV = @splat(tab.sigma_scalar_f32);
    const sig2: FV = @splat(tab.sigma2_f32);
    const pmin: FV = @splat(tab.pmin_f32);
    const pmax: FV = @splat(tab.pmax_f32);

    // 2a. Real columns kx = 0 and kx = 8 (exact real-symmetry Y-RDFT16 -> 9 rows -> Y-IRDFT16)
    for ([_]usize{ 0, 8 }) |kx| {
        var col_re: [tw][9]FV = undefined;
        var col_im: [tw][9]FV = undefined;
        for (0..tw) |t| {
            rdft16(FV, &ws.buf_re[kx][t], &col_re[t], &col_im[t]);
        }
        var out_re: [9]FV = undefined;
        var out_im: [9]FV = undefined;
        for (0..9) |ky| {
            var tre: [tw]FV = undefined;
            var tim: [tw]FV = undefined;
            inline for (0..tw) |t| {
                tre[t] = col_re[t][ky];
                tim[t] = col_im[t][ky];
            }
            dftTemporal(FV, radius, &tre, &tim);
            const kxm_base = (kx * 16 + ky) * tw;
            inline for (0..tw) |t| {
                var re = tre[t];
                var im = tim[t];
                const use_zm = (zmean_mode == 2) or (zmean_mode == 1 and t == 0);
                var v1: FV = @splat(0.0);
                var v2: FV = @splat(0.0);
                if (use_zm) {
                    v1 = gf * @as(FV, @splat(tab.wfreq_kxm_re[kxm_base + t]));
                    v2 = gf * @as(FV, @splat(tab.wfreq_kxm_im[kxm_base + t]));
                    re -= v1;
                    im -= v2;
                }
                const sig: FV = if (sigma_scalar) sig_sc else @splat(tab.sigma_kxm[kxm_base + t]);
                applyFilterVec(if (fast_default) @as(?u32, 0) else null, ftype, &re, &im, sig, sig2, pmin, pmax, tab.beta_f32);
                if (use_zm) {
                    re += v1;
                    im += v2;
                }
                tre[t] = re;
                tim[t] = im;
            }
            const c = idftTemporalCenter(FV, radius, &tre, &tim);
            out_re[ky] = c.re;
            out_im[ky] = c.im;
        }
        var y_real: [16]FV = undefined;
        irdft16(FV, &out_re, &out_im, &y_real);
        inline for (0..16) |y| {
            ws.center_re[y][kx] = y_real[y];
            ws.center_im[y][kx] = @splat(0.0);
        }
    }

    // 2b. Complex columns kx = 1..7 (in-place Y-DFT on ws.buf_re/buf_im -> zero memcpy)
    for (1..8) |kx| {
        for (0..tw) |t| {
            dft16(FV, &ws.buf_re[kx][t], &ws.buf_im[kx - 1][t]);
        }
        var out_re: [16]FV = undefined;
        var out_im: [16]FV = undefined;
        for (0..16) |ky| {
            var tre: [tw]FV = undefined;
            var tim: [tw]FV = undefined;
            inline for (0..tw) |t| {
                tre[t] = ws.buf_re[kx][t][ky];
                tim[t] = ws.buf_im[kx - 1][t][ky];
            }
            dftTemporal(FV, radius, &tre, &tim);
            const kxm_base = (kx * 16 + ky) * tw;
            inline for (0..tw) |t| {
                var re = tre[t];
                var im = tim[t];
                const use_zm = (zmean_mode == 2) or (zmean_mode == 1 and t == 0);
                var v1: FV = @splat(0.0);
                var v2: FV = @splat(0.0);
                if (use_zm) {
                    v1 = gf * @as(FV, @splat(tab.wfreq_kxm_re[kxm_base + t]));
                    v2 = gf * @as(FV, @splat(tab.wfreq_kxm_im[kxm_base + t]));
                    re -= v1;
                    im -= v2;
                }
                const sig: FV = if (sigma_scalar) sig_sc else @splat(tab.sigma_kxm[kxm_base + t]);
                applyFilterVec(if (fast_default) @as(?u32, 0) else null, ftype, &re, &im, sig, sig2, pmin, pmax, tab.beta_f32);
                if (use_zm) {
                    re += v1;
                    im += v2;
                }
                tre[t] = re;
                tim[t] = im;
            }
            const c = idftTemporalCenter(FV, radius, &tre, &tim);
            out_re[ky] = c.re;
            out_im[ky] = c.im;
        }
        idft16(FV, &out_re, &out_im);
        inline for (0..16) |y| {
            ws.center_re[y][kx] = out_re[y];
            ws.center_im[y][kx] = out_im[y];
        }
    }

    // 3. X-IRDFT16 + windowed scatter
    for (0..16) |y| {
        var row_out: [16]FV = undefined;
        irdft16(FV, &ws.center_re[y], &ws.center_im[y], &row_out);
        if (is_step4) {
            scatterRowStep4(acc_rows[y], gx0, &row_out, tab.synth2d_f32[y * 16 ..][0..16]);
        } else {
            scatterRowGeneral(acc_rows[y], gx0, step, count, &row_out, tab.synth2d_f32[y * 16 ..][0..16]);
        }
    }
}

// ---------------------------------------------------------------------------
// Per-thread Scratch & rolling 16-row strip driver
// ---------------------------------------------------------------------------

pub const Scratch = struct {
    pad_strip: []align(64) f32,
    acc_strip: []align(64) f32,
    ws: *BatchBuf,
    pad_stride: usize,
};

pub fn allocScratch(max_w: usize, tw: usize, block_step: usize) error{OutOfMemory}!*Scratch {
    if (max_w > math.maxInt(u32) - 64) return error.OutOfMemory;
    const pad_w: usize = tables.calcPadSize(@intCast(max_w), @intCast(block_step));
    const pad_stride = std.mem.alignForward(usize, pad_w + 16, 16);
    const acc_len = math.mul(usize, 16, pad_stride) catch return error.OutOfMemory;
    const pad_len = math.mul(usize, tw, acc_len) catch return error.OutOfMemory;

    const s = try allocator.create(Scratch);
    errdefer allocator.destroy(s);
    const pad_strip = try allocator.alignedAlloc(f32, .@"64", pad_len);
    errdefer allocator.free(pad_strip);
    const acc_strip = try allocator.alignedAlloc(f32, .@"64", acc_len);
    errdefer allocator.free(acc_strip);
    const ws = try allocator.create(BatchBuf);

    s.* = .{
        .pad_strip = pad_strip,
        .acc_strip = acc_strip,
        .ws = ws,
        .pad_stride = pad_stride,
    };
    return s;
}

pub fn freeScratch(s: *Scratch) void {
    allocator.destroy(s.ws);
    allocator.free(s.acc_strip);
    allocator.free(s.pad_strip);
    allocator.destroy(s);
}

fn processPlaneRadius(
    comptime T: type,
    comptime radius: comptime_int,
    tab: *const Tables,
    scratch: *Scratch,
    src_planes: []const PlaneIn(T),
    dst_ptr: [*]T,
    dst_stride: usize,
    w: usize,
    h: usize,
) void {
    const tw: comptime_int = 2 * radius + 1;
    const step: usize = tab.block_step;
    const pad_w: usize = tables.calcPadSize(@intCast(w), @intCast(step));
    const pad_h: usize = tables.calcPadSize(@intCast(h), @intCast(step));
    const hn: usize = tables.calcPadNum(@intCast(w), @intCast(step));
    const vn: usize = tables.calcPadNum(@intCast(h), @intCast(step));
    const ox: usize = (pad_w - w) / 2;
    const oy: usize = (pad_h - h) / 2;
    const ps = scratch.pad_stride;
    const is_fast = tab.filter_type == 0 and tab.zmean_mode == 1 and tab.sigma_is_scalar;

    @memset(scratch.acc_strip, 0.0);

    var next_fill_gy: usize = 0;
    const init_rows = 16 - step;
    while (next_fill_gy < init_rows) : (next_fill_gy += 1) {
        const sy = mirrorCoord(next_fill_gy, oy, h);
        const slot = next_fill_gy & 15;
        inline for (0..tw) |t| {
            const dst = scratch.pad_strip[(t * 16 + slot) * ps ..][0..pad_w];
            fillPaddedRow(T, dst, src_planes[t].ptr + sy * src_planes[t].stride, w, ox, pad_w, tab.temporal_analysis_f32[t]);
        }
    }

    var finalized_gy: usize = 0;

    for (0..vn) |iy| {
        const gy0 = iy * step;
        const need_end = gy0 + 16;

        while (next_fill_gy < need_end) : (next_fill_gy += 1) {
            const sy = mirrorCoord(next_fill_gy, oy, h);
            const slot = next_fill_gy & 15;
            inline for (0..tw) |t| {
                const dst = scratch.pad_strip[(t * 16 + slot) * ps ..][0..pad_w];
                fillPaddedRow(T, dst, src_planes[t].ptr + sy * src_planes[t].stride, w, ox, pad_w, tab.temporal_analysis_f32[t]);
            }
        }

        var pad_rows: [tw][16][*]const f32 = undefined;
        var acc_rows: [16][*]f32 = undefined;
        inline for (0..16) |r| {
            const slot = (gy0 + r) & 15;
            acc_rows[r] = scratch.acc_strip[slot * ps ..].ptr;
            inline for (0..tw) |t| {
                pad_rows[t][r] = scratch.pad_strip[(t * 16 + slot) * ps ..].ptr;
            }
        }

        var ix: usize = 0;
        if (is_fast) {
            while (ix < hn) : (ix += V) {
                const count = @min(V, hn - ix);
                processBatchKxFused(radius, true, tab, scratch.ws, pad_rows, acc_rows, ix * step, step, count);
            }
        } else {
            while (ix < hn) : (ix += V) {
                const count = @min(V, hn - ix);
                processBatchKxFused(radius, false, tab, scratch.ws, pad_rows, acc_rows, ix * step, step, count);
            }
        }

        const done_end = if (iy + 1 < vn) (iy + 1) * step else need_end;
        while (finalized_gy < done_end) : (finalized_gy += 1) {
            const slot = finalized_gy & 15;
            const acc_row = scratch.acc_strip[slot * ps ..][0..pad_w];
            if (finalized_gy >= oy and finalized_gy < oy + h) {
                const dy = finalized_gy - oy;
                finalizeRow(T, dst_ptr + dy * dst_stride, acc_row, ox, w, tab.peak_f);
            }
            @memset(acc_row, 0.0);
        }
    }
}

pub fn processPlane(
    comptime T: type,
    tab: *const Tables,
    scratch: *Scratch,
    src_planes: []const PlaneIn(T),
    dst_ptr: [*]T,
    dst_stride: usize,
    w: usize,
    h: usize,
) void {
    switch (tab.radius) {
        inline 0...3 => |r| processPlaneRadius(T, r, tab, scratch, src_planes, dst_ptr, dst_stride, w, h),
        else => unreachable,
    }
}
