//! 8-point 1D forward/inverse transforms for `BM3D` (`dct`, `haar`, `wht`, `bior1.5`),
//! standard transform implementation.

const sh = @import("shared").bm3d;

inline fn fma(a: f32, b: f32, c: f32) f32 {
    return a * b + c;
}

inline fn fms(a: f32, b: f32, c: f32) f32 {
    return a * b - c;
}

inline fn fnms(a: f32, b: f32, c: f32) f32 {
    return c - a * b;
}

pub inline fn dctFwd(v: *[8]f32) void {
    const KP414213562: f32 = 0.414213562373095048801688724209698078569671875;
    const KP1_847759065: f32 = 1.847759065022573512256366378793576573644833252;
    const KP198912367: f32 = 0.198912367379658006911597622644676228597850501;
    const KP1_961570560: f32 = 1.961570560806460898252364472268478073947867462;
    const KP1_414213562: f32 = 1.414213562373095048801688724209698078569671875;
    const KP668178637: f32 = 0.668178637919298919997757686523080761552472251;
    const KP1_662939224: f32 = 1.662939224605090474157576755235811513477121624;
    const KP707106781: f32 = 0.707106781186547524400844362104849039284835938;

    const T1 = v[0];
    const T2 = v[7];
    const T3 = T1 - T2;
    const Tj = T1 + T2;
    const Tc = v[4];
    const Td = v[3];
    const Te = Tc - Td;
    const Tk = Tc + Td;
    const T4 = v[2];
    const T5 = v[5];
    const T6 = T4 - T5;
    const T7 = v[1];
    const T8 = v[6];
    const T9 = T7 - T8;
    const Ta = T6 + T9;
    const Tn = T7 + T8;
    const Tf = T6 - T9;
    const Tm = T4 + T5;
    const Tb = fnms(KP707106781, Ta, T3);
    const Tg = fnms(KP707106781, Tf, Te);
    v[3] = KP1_662939224 * fma(KP668178637, Tg, Tb);
    v[5] = -(KP1_662939224 * fnms(KP668178637, Tb, Tg));
    const Tp = Tj + Tk;
    const Tq = Tm + Tn;
    v[4] = KP1_414213562 * (Tp - Tq);
    v[0] = KP1_414213562 * (Tp + Tq);
    const Th = fma(KP707106781, Ta, T3);
    const Ti = fma(KP707106781, Tf, Te);
    v[1] = KP1_961570560 * fnms(KP198912367, Ti, Th);
    v[7] = KP1_961570560 * fma(KP198912367, Th, Ti);
    const Tl = Tj - Tk;
    const To = Tm - Tn;
    v[2] = KP1_847759065 * fnms(KP414213562, To, Tl);
    v[6] = KP1_847759065 * fma(KP414213562, Tl, To);
}

pub inline fn dctInv(v: *[8]f32) void {
    const KP1_662939224: f32 = 1.662939224605090474157576755235811513477121624;
    const KP668178637: f32 = 0.668178637919298919997757686523080761552472251;
    const KP1_961570560: f32 = 1.961570560806460898252364472268478073947867462;
    const KP198912367: f32 = 0.198912367379658006911597622644676228597850501;
    const KP1_847759065: f32 = 1.847759065022573512256366378793576573644833252;
    const KP707106781: f32 = 0.707106781186547524400844362104849039284835938;
    const KP414213562: f32 = 0.414213562373095048801688724209698078569671875;
    const KP1_414213562: f32 = 1.414213562373095048801688724209698078569671875;

    const T1 = v[0] * KP1_414213562;
    const T2 = v[4];
    const T3 = fma(KP1_414213562, T2, T1);
    const Tj = fnms(KP1_414213562, T2, T1);
    const T4 = v[2];
    const T5 = v[6];
    const T6 = fma(KP414213562, T5, T4);
    const Tk = fms(KP414213562, T4, T5);
    const T8 = v[1];
    const Td = v[7];
    const T9 = v[5];
    const Ta = v[3];
    const Tb = T9 + Ta;
    const Te = Ta - T9;
    const Tc = fma(KP707106781, Tb, T8);
    const Tn = fnms(KP707106781, Te, Td);
    const Tf = fma(KP707106781, Te, Td);
    const Tm = fnms(KP707106781, Tb, T8);
    const T7 = fma(KP1_847759065, T6, T3);
    const Tg = fma(KP198912367, Tf, Tc);
    v[7] = fnms(KP1_961570560, Tg, T7);
    v[0] = fma(KP1_961570560, Tg, T7);
    const Tp = fnms(KP1_847759065, Tk, Tj);
    const Tq = fma(KP668178637, Tm, Tn);
    v[5] = fnms(KP1_662939224, Tq, Tp);
    v[2] = fma(KP1_662939224, Tq, Tp);
    const Th = fnms(KP1_847759065, T6, T3);
    const Ti = fnms(KP198912367, Tc, Tf);
    v[3] = fnms(KP1_961570560, Ti, Th);
    v[4] = fma(KP1_961570560, Ti, Th);
    const Tl = fma(KP1_847759065, Tk, Tj);
    const To = fnms(KP668178637, Tn, Tm);
    v[6] = fnms(KP1_662939224, To, Tl);
    v[1] = fma(KP1_662939224, To, Tl);
}

pub inline fn haarFwd(v: *[8]f32) void {
    const KP1_414213562: f32 = 1.414213562373095048801688724209698078569671875;
    const KP2_000000000: f32 = 2.0;

    const T1 = v[0] + v[1];
    const T2 = v[0] - v[1];
    const T3 = v[2] + v[3];
    const T4 = v[2] - v[3];
    const T5 = v[4] + v[5];
    const T6 = v[4] - v[5];
    const T7 = v[6] + v[7];
    const T8 = v[6] - v[7];

    const T9 = T1 + T3;
    const T10 = KP1_414213562 * (T1 - T3);
    const T11 = T5 + T7;
    const T12 = KP1_414213562 * (T5 - T7);

    const scale = KP1_414213562;
    v[0] = scale * (T9 + T11);
    v[1] = scale * (T9 - T11);
    v[2] = scale * T10;
    v[3] = scale * T12;
    v[4] = scale * KP2_000000000 * T2;
    v[5] = scale * KP2_000000000 * T4;
    v[6] = scale * KP2_000000000 * T6;
    v[7] = scale * KP2_000000000 * T8;
}

pub inline fn haarInv(v: *[8]f32) void {
    // Matches upstream BM3DCUDA verbatim.
    const KP1_414213562: f32 = 1.414213562373095048801688724209698078569671875;
    const KP2_000000000: f32 = 2.0;

    const T1 = v[0] + v[1];
    const T2 = v[0] - v[1];
    const T3 = KP1_414213562 * v[2] + KP2_000000000 * v[4];
    const T4 = KP1_414213562 * v[2] - KP2_000000000 * v[4];
    const T5 = -KP1_414213562 * v[2] + KP2_000000000 * v[4];
    const T6 = -KP1_414213562 * v[2] - KP2_000000000 * v[4];
    const T7 = KP1_414213562 * v[2] + KP2_000000000 * v[4];
    const T8 = KP1_414213562 * v[2] - KP2_000000000 * v[4];
    const T9 = -KP1_414213562 * v[2] + KP2_000000000 * v[4];
    const T10 = -KP1_414213562 * v[2] - KP2_000000000 * v[4];

    const scale = KP1_414213562;
    v[0] = scale * (T1 + T3);
    v[1] = scale * (T1 + T4);
    v[2] = scale * (T1 + T5);
    v[3] = scale * (T1 + T6);
    v[4] = scale * (T2 + T7);
    v[5] = scale * (T2 + T8);
    v[6] = scale * (T2 + T9);
    v[7] = scale * (T2 + T10);
}

pub inline fn wht(v: *[8]f32) void {
    const KP1_414213562: f32 = 1.414213562373095048801688724209698078569671875;

    const T1 = v[0] + v[1];
    const T2 = v[0] - v[1];
    const T3 = v[2] + v[3];
    const T4 = v[2] - v[3];
    const T5 = v[4] + v[5];
    const T6 = v[4] - v[5];
    const T7 = v[6] + v[7];
    const T8 = v[6] - v[7];

    const T9 = T1 + T3;
    const T10 = T1 - T3;
    const T11 = T2 + T4;
    const T12 = T2 - T4;
    const T13 = T5 + T7;
    const T14 = T5 - T7;
    const T15 = T6 + T8;
    const T16 = T6 - T8;

    const scale = KP1_414213562;
    v[0] = scale * (T9 + T13);
    v[1] = scale * (T9 - T13);
    v[2] = scale * (T10 - T14);
    v[3] = scale * (T10 + T14);
    v[4] = scale * (T12 + T16);
    v[5] = scale * (T12 - T16);
    v[6] = scale * (T11 - T15);
    v[7] = scale * (T11 + T15);
}

pub inline fn bior15Fwd(v: *[8]f32) void {
    const KP1_414213562: f32 = 1.414213562373095048801688724209698078569671875;
    const KP877670597: f32 = 0.877670597010003062405456290501163901200537360;
    const KP1_797135031: f32 = 1.797135031972863413496886690073811797696338403;
    const KP2_277437593: f32 = 2.277437593371384746027611934034934695963515886;
    const KP1_609389232: f32 = 1.609389232649111887192845766718020518480884560;
    const KP334024180: f32 = 0.334024180361136429417383083658457088741315663;
    const KP2_828427124: f32 = 2.828427124746190097603377448419396157139343751;

    const T1 = v[0] + v[3];
    const T2 = v[0] - v[3];
    const T3 = v[1] + v[2];
    const T4 = v[1] - v[2];
    const T5 = v[4] + v[7];
    const T6 = v[4] - v[7];
    const T7 = v[5] + v[6];
    const T8 = v[5] - v[6];
    const T9 = v[0] - v[1];
    const T10 = v[2] - v[3];
    const T11 = v[4] - v[5];
    const T12 = v[6] - v[7];

    v[0] = KP1_414213562 * (T1 + T5 + T3 + T7);
    v[1] = KP877670597 * (T1 - T5) + KP1_797135031 * (T3 - T7);
    v[2] = KP2_277437593 * T2 + KP1_609389232 * T4 + KP334024180 * (T8 - T6);
    v[3] = KP2_277437593 * T6 + KP1_609389232 * T8 + KP334024180 * (T4 - T2);
    v[4] = KP2_828427124 * T9;
    v[5] = KP2_828427124 * T10;
    v[6] = KP2_828427124 * T11;
    v[7] = KP2_828427124 * T12;
}

pub inline fn bior15Inv(v: *[8]f32) void {
    const KP1_414213562: f32 = 1.414213562373095048801688724209698078569671875;
    const KP1_495435764: f32 = 1.495435764250674860795011090214036706658653686;
    const KP2_058234225: f32 = 2.058234225009388964222454285384072231477027482;
    const KP486135912: f32 = 0.486135912065751423025580498947083714508324707;
    const KP2_828427124: f32 = 2.828427124746190097603377448419396157139343751;

    const T1 = KP1_414213562 * v[0];
    const T2 = KP1_495435764 * v[1];
    const T3 = KP2_058234225 * v[2];
    const T4 = KP2_058234225 * v[3];
    const T5 = KP2_828427124 * v[4];
    const T6 = KP486135912 * v[4];
    const T7 = KP2_828427124 * v[5];
    const T8 = KP486135912 * v[5];
    const T9 = KP2_828427124 * v[6];
    const T10 = KP486135912 * v[6];
    const T11 = KP2_828427124 * v[7];
    const T12 = KP486135912 * v[7];

    const T13 = T1 + T2;
    const T14 = T1 - T2;
    const T15 = T8 - T12;
    const T16 = T6 - T10;

    v[0] = (T13 + T3) + (T5 - T15);
    v[1] = (T13 + T3) - (T5 + T15);
    v[2] = (T13 - T3) + (T16 + T7);
    v[3] = (T13 - T3) + (T16 - T7);
    v[4] = (T14 + T4) + (T15 + T9);
    v[5] = (T14 + T4) + (T15 - T9);
    v[6] = (T14 - T4) - (T16 - T11);
    v[7] = (T14 - T4) - (T16 + T11);
}

pub inline fn apply(kind: u32, comptime forward: bool, v: *[8]f32) void {
    if (kind == sh.xform_dct) {
        if (forward) dctFwd(v) else dctInv(v);
    } else if (kind == sh.xform_haar) {
        if (forward) haarFwd(v) else haarInv(v);
    } else if (kind == sh.xform_wht) {
        wht(v);
    } else {
        if (forward) bior15Fwd(v) else bior15Inv(v);
    }
}
