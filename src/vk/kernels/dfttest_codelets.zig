//! FFTW-generated small-size 1D real/complex DFT codelets for `DFTTest` (Vulkan),
//! standard codelet implementation (`rdft<16>`, `dft<16>`,
//! `idft<16>`, `irdft<16>`).
//!
//! All indices (`base`, `stride`) are comptime-known so the caller's `thread_data` array
//! stays 100% in SSA registers with zero local-memory spills on SPIR-V.

inline fn fma(a: f32, b: f32, c: f32) f32 {
    return a * b + c;
}

inline fn fms(a: f32, b: f32, c: f32) f32 {
    return a * b - c;
}

inline fn fnms(a: f32, b: f32, c: f32) f32 {
    return c - a * b;
}

pub inline fn rdft16(data: anytype, comptime base: usize) void {
    const KP923879532: f32 = 0.923879532511286756128183189396788286822416626;
    const KP707106781: f32 = 0.707106781186547524400844362104849039284835938;
    const KP414213562: f32 = 0.414213562373095048801688724209698078569671875;

    const T1 = data[base + 0];
    const T2 = data[base + 8];
    const T3 = T1 + T2;
    const T4 = data[base + 4];
    const T5 = data[base + 12];
    const T6 = T4 + T5;
    const T7 = T3 + T6;
    const T49 = T4 - T5;
    const T37 = T1 - T2;

    const T8 = data[base + 2];
    const T9 = data[base + 10];
    const T10 = T8 + T9;
    const T38 = T8 - T9;
    const T11 = data[base + 14];
    const T12 = data[base + 6];
    const T13 = T11 + T12;
    const T39 = T11 - T12;

    const T14 = T10 + T13;
    const T50 = T39 - T38;
    const T40 = T38 + T39;

    const T16 = data[base + 1 + 0];
    const T17 = data[base + 1 + 8];
    const T18 = T16 + T17;
    const T42 = T16 - T17;
    const T19 = data[base + 1 + 4];
    const T20 = data[base + 1 + 12];
    const T21 = T19 + T20;
    const T43 = T19 - T20;
    const T22 = T18 - T21;
    const T55 = fma(KP414213562, T42, T43);
    const T34 = T18 + T21;
    const T44 = fnms(KP414213562, T43, T42);

    const T23 = data[base + 1 + 14];
    const T24 = data[base + 1 + 6];
    const T25 = T23 + T24;
    const T45 = T23 - T24;
    const T26 = data[base + 1 + 2];
    const T27 = data[base + 1 + 10];
    const T28 = T26 + T27;
    const T46 = T27 - T26;
    const T29 = T25 - T28;
    const T54 = fma(KP414213562, T45, T46);
    const T35 = T25 + T28;
    const T47 = fnms(KP414213562, T46, T45);

    data[base + 8] = T7 - T14;
    data[base + 1 + 8] = T35 - T34;

    const T15 = T3 - T6;
    const T30 = T22 + T29;
    data[base + 12] = fnms(KP707106781, T30, T15);
    data[base + 4] = fma(KP707106781, T30, T15);
    const T31 = T13 - T10;
    const T32 = T29 - T22;
    data[base + 1 + 4] = fma(KP707106781, T32, T31);
    data[base + 1 + 12] = fms(KP707106781, T32, T31);

    const T33 = T7 + T14;
    const T36 = T34 + T35;
    data[base + 16] = T33 - T36;
    data[base + 0] = T33 + T36;
    const T41 = fma(KP707106781, T40, T37);
    const T48 = T44 + T47;
    data[base + 14] = fnms(KP923879532, T48, T41);
    data[base + 2] = fma(KP923879532, T48, T41);

    const T53 = fnms(KP707106781, T50, T49);
    const T56 = T54 - T55;
    data[base + 1 + 2] = fms(KP923879532, T56, T53);
    data[base + 1 + 14] = fma(KP923879532, T56, T53);

    const T57 = fnms(KP707106781, T40, T37);
    const T58 = T55 + T54;
    data[base + 10] = fnms(KP923879532, T58, T57);
    data[base + 6] = fma(KP923879532, T58, T57);
    const T51 = fma(KP707106781, T50, T49);
    const T52 = T47 - T44;
    data[base + 1 + 6] = fma(KP923879532, T52, T51);
    data[base + 1 + 10] = fms(KP923879532, T52, T51);

    data[base + 1 + 0] = 0.0;
    data[base + 1 + 16] = 0.0;
}

pub inline fn dft16(data: anytype, comptime base: usize) void {
    const KP923879532: f32 = 0.923879532511286756128183189396788286822416626;
    const KP414213562: f32 = 0.414213562373095048801688724209698078569671875;
    const KP707106781: f32 = 0.707106781186547524400844362104849039284835938;

    const T1 = data[base + 0];
    const T2 = data[base + 16];
    const T3 = T1 + T2;
    const T47 = T1 - T2;
    const T32 = data[base + 1 + 0];
    const T33 = data[base + 1 + 16];
    const T34 = T32 + T33;
    const T82 = T32 - T33;
    const T4 = data[base + 8];
    const T5 = data[base + 24];
    const T6 = T4 + T5;
    const T81 = T4 - T5;
    const T35 = data[base + 1 + 8];
    const T36 = data[base + 1 + 24];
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

    const T23 = data[base + 30];
    const T24 = data[base + 14];
    const T25 = T23 + T24;
    const T74 = T23 - T24;
    const T70 = data[base + 1 + 30];
    const T71 = data[base + 1 + 14];
    const T72 = T70 - T71;
    const T124 = T70 + T71;
    const T26 = data[base + 6];
    const T27 = data[base + 22];
    const T28 = T26 + T27;
    const T69 = T26 - T27;
    const T75 = data[base + 1 + 6];
    const T76 = data[base + 1 + 22];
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

    const T8 = data[base + 4];
    const T9 = data[base + 20];
    const T10 = T8 + T9;
    const T51 = T8 - T9;
    const T39 = data[base + 1 + 4];
    const T40 = data[base + 1 + 20];
    const T41 = T39 + T40;
    const T50 = T39 - T40;
    const T11 = data[base + 28];
    const T12 = data[base + 12];
    const T13 = T11 + T12;
    const T53 = T11 - T12;
    const T42 = data[base + 1 + 28];
    const T43 = data[base + 1 + 12];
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

    const T16 = data[base + 2];
    const T17 = data[base + 18];
    const T18 = T16 + T17;
    const T63 = T16 - T17;
    const T59 = data[base + 1 + 2];
    const T60 = data[base + 1 + 18];
    const T61 = T59 - T60;
    const T119 = T59 + T60;
    const T19 = data[base + 10];
    const T20 = data[base + 26];
    const T21 = T19 + T20;
    const T58 = T19 - T20;
    const T64 = data[base + 1 + 10];
    const T65 = data[base + 1 + 26];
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
        data[base + 16] = T15 - T30;
        data[base + 0] = T15 + T30;
        const T143 = T38 + T45;
        const T144 = T140 + T141;
        data[base + 1 + 16] = T143 - T144;
        data[base + 1 + 0] = T143 + T144;
    }
    {
        const T31 = T29 - T22;
        const T46 = T38 - T45;
        data[base + 1 + 8] = T31 + T46;
        data[base + 1 + 24] = T46 - T31;
        const T139 = T7 - T14;
        const T142 = T140 - T141;
        data[base + 24] = T139 - T142;
        data[base + 8] = T139 + T142;
    }
    {
        const T117 = T115 + T116;
        const T131 = T129 - T130;
        const T122 = T118 + T121;
        const T127 = T123 - T126;
        const T128 = T122 + T127;
        const T132 = T127 - T122;
        data[base + 20] = fnms(KP707106781, T128, T117);
        data[base + 1 + 12] = fma(KP707106781, T132, T131);
        data[base + 4] = fma(KP707106781, T128, T117);
        data[base + 1 + 28] = fnms(KP707106781, T132, T131);
    }
    {
        const T133 = T115 - T116;
        const T137 = T130 + T129;
        const T134 = T121 - T118;
        const T135 = T123 + T126;
        const T136 = T134 - T135;
        const T138 = T134 + T135;
        data[base + 28] = fnms(KP707106781, T136, T133);
        data[base + 1 + 4] = fma(KP707106781, T138, T137);
        data[base + 12] = fma(KP707106781, T136, T133);
        data[base + 1 + 20] = fnms(KP707106781, T138, T137);
    }
    {
        const T56 = T52 - T55;
        const T57 = fma(KP707106781, T56, T49);
        const T93 = fnms(KP707106781, T56, T49);
        const T86 = T84 - T85;
        const T87 = fnms(KP707106781, T86, T83);
        const T89 = fma(KP707106781, T86, T83);
        const T68 = fma(KP414213562, T67, T62);
        const T79 = fnms(KP414213562, T78, T73);
        const T80 = T68 - T79;
        const T88 = T68 + T79;
        const T90 = fma(KP414213562, T73, T78);
        const T91 = fnms(KP414213562, T62, T67);
        const T92 = T90 - T91;
        const T94 = T91 + T90;
        data[base + 22] = fnms(KP923879532, T80, T57);
        data[base + 1 + 22] = fnms(KP923879532, T92, T89);
        data[base + 6] = fma(KP923879532, T80, T57);
        data[base + 1 + 6] = fma(KP923879532, T92, T89);
        data[base + 1 + 14] = fnms(KP923879532, T88, T87);
        data[base + 14] = fnms(KP923879532, T94, T93);
        data[base + 1 + 30] = fma(KP923879532, T88, T87);
        data[base + 30] = fma(KP923879532, T94, T93);
    }
    {
        const T96 = T85 + T84;
        const T97 = fma(KP707106781, T96, T95);
        const T109 = fnms(KP707106781, T96, T95);
        const T106 = T52 + T55;
        const T107 = fnms(KP707106781, T106, T105);
        const T113 = fma(KP707106781, T106, T105);
        const T100 = fma(KP414213562, T99, T98);
        const T103 = fnms(KP414213562, T102, T101);
        const T104 = T100 + T103;
        const T108 = T103 - T100;
        const T110 = fnms(KP414213562, T98, T99);
        const T111 = fma(KP414213562, T101, T102);
        const T112 = T110 - T111;
        const T114 = T110 + T111;
        data[base + 18] = fnms(KP923879532, T104, T97);
        data[base + 1 + 18] = fnms(KP923879532, T114, T113);
        data[base + 2] = fma(KP923879532, T104, T97);
        data[base + 1 + 2] = fma(KP923879532, T114, T113);
        data[base + 1 + 26] = fnms(KP923879532, T108, T107);
        data[base + 26] = fnms(KP923879532, T112, T109);
        data[base + 1 + 10] = fma(KP923879532, T108, T107);
        data[base + 10] = fma(KP923879532, T112, T109);
    }
}

pub inline fn idft16(data: anytype, comptime base: usize) void {
    const KP923879532: f32 = 0.923879532511286756128183189396788286822416626;
    const KP414213562: f32 = 0.414213562373095048801688724209698078569671875;
    const KP707106781: f32 = 0.707106781186547524400844362104849039284835938;

    const T1 = data[base + 0];
    const T2 = data[base + 16];
    const T3 = T1 + T2;
    const T81 = T1 - T2;
    const T32 = data[base + 1 + 0];
    const T33 = data[base + 1 + 16];
    const T34 = T32 + T33;
    const T48 = T32 - T33;
    const T4 = data[base + 8];
    const T5 = data[base + 24];
    const T6 = T4 + T5;
    const T47 = T4 - T5;
    const T35 = data[base + 1 + 8];
    const T36 = data[base + 1 + 24];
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

    const T23 = data[base + 30];
    const T24 = data[base + 14];
    const T25 = T23 + T24;
    const T74 = T23 - T24;
    const T70 = data[base + 1 + 30];
    const T71 = data[base + 1 + 14];
    const T72 = T70 - T71;
    const T124 = T70 + T71;
    const T26 = data[base + 6];
    const T27 = data[base + 22];
    const T28 = T26 + T27;
    const T69 = T26 - T27;
    const T75 = data[base + 1 + 6];
    const T76 = data[base + 1 + 22];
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

    const T8 = data[base + 4];
    const T9 = data[base + 20];
    const T10 = T8 + T9;
    const T50 = T8 - T9;
    const T39 = data[base + 1 + 4];
    const T40 = data[base + 1 + 20];
    const T41 = T39 + T40;
    const T51 = T39 - T40;
    const T11 = data[base + 28];
    const T12 = data[base + 12];
    const T13 = T11 + T12;
    const T54 = T11 - T12;
    const T42 = data[base + 1 + 28];
    const T43 = data[base + 1 + 12];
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

    const T16 = data[base + 2];
    const T17 = data[base + 18];
    const T18 = T16 + T17;
    const T63 = T16 - T17;
    const T59 = data[base + 1 + 2];
    const T60 = data[base + 1 + 18];
    const T61 = T59 - T60;
    const T119 = T59 + T60;
    const T19 = data[base + 10];
    const T20 = data[base + 26];
    const T21 = T19 + T20;
    const T58 = T19 - T20;
    const T64 = data[base + 1 + 10];
    const T65 = data[base + 1 + 26];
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
        data[base + 16] = T15 - T30;
        data[base + 0] = T15 + T30;
        const T139 = T38 + T45;
        const T142 = T140 + T141;
        data[base + 1 + 16] = T139 - T142;
        data[base + 1 + 0] = T139 + T142;
    }
    {
        const T31 = T22 - T29;
        const T46 = T38 - T45;
        data[base + 1 + 8] = T31 + T46;
        data[base + 1 + 24] = T46 - T31;
        const T143 = T7 - T14;
        const T144 = T141 - T140;
        data[base + 24] = T143 - T144;
        data[base + 8] = T143 + T144;
    }
    {
        const T117 = T115 - T116;
        const T131 = T129 + T130;
        const T122 = T118 - T121;
        const T127 = T123 + T126;
        const T128 = T122 - T127;
        const T132 = T122 + T127;
        data[base + 1 + 28] = fnms(KP707106781, T128, T117);
        data[base + 4] = fma(KP707106781, T132, T131);
        data[base + 1 + 12] = fma(KP707106781, T128, T117);
        data[base + 20] = fnms(KP707106781, T132, T131);
    }
    {
        const T133 = T116 + T115;
        const T137 = T129 - T130;
        const T134 = T118 + T121;
        const T135 = T126 - T123;
        const T136 = T134 + T135;
        const T138 = T135 - T134;
        data[base + 1 + 20] = fnms(KP707106781, T136, T133);
        data[base + 12] = fma(KP707106781, T138, T137);
        data[base + 1 + 4] = fma(KP707106781, T136, T133);
        data[base + 28] = fnms(KP707106781, T138, T137);
    }
    {
        const T56 = T52 + T55;
        const T57 = fma(KP707106781, T56, T49);
        const T89 = fnms(KP707106781, T56, T49);
        const T86 = T84 + T85;
        const T87 = fnms(KP707106781, T86, T83);
        const T93 = fma(KP707106781, T86, T83);
        const T68 = fma(KP414213562, T67, T62);
        const T79 = fnms(KP414213562, T78, T73);
        const T80 = T68 + T79;
        const T88 = T79 - T68;
        const T90 = fnms(KP414213562, T62, T67);
        const T91 = fma(KP414213562, T73, T78);
        const T92 = T90 - T91;
        const T94 = T90 + T91;
        data[base + 1 + 18] = fnms(KP923879532, T80, T57);
        data[base + 18] = fnms(KP923879532, T94, T93);
        data[base + 1 + 2] = fma(KP923879532, T80, T57);
        data[base + 2] = fma(KP923879532, T94, T93);
        data[base + 26] = fnms(KP923879532, T88, T87);
        data[base + 1 + 26] = fnms(KP923879532, T92, T89);
        data[base + 10] = fma(KP923879532, T88, T87);
        data[base + 1 + 10] = fma(KP923879532, T92, T89);
    }
    {
        const T96 = T55 - T52;
        const T97 = fma(KP707106781, T96, T95);
        const T113 = fnms(KP707106781, T96, T95);
        const T106 = T84 - T85;
        const T107 = fnms(KP707106781, T106, T105);
        const T109 = fma(KP707106781, T106, T105);
        const T100 = fma(KP414213562, T99, T98);
        const T103 = fnms(KP414213562, T102, T101);
        const T104 = T100 - T103;
        const T108 = T103 + T100;
        const T110 = fma(KP414213562, T101, T102);
        const T111 = fnms(KP414213562, T98, T99);
        const T112 = T110 - T111;
        const T114 = T110 + T111;
        data[base + 22] = fnms(KP923879532, T104, T97);
        data[base + 1 + 22] = fnms(KP923879532, T112, T109);
        data[base + 6] = fma(KP923879532, T104, T97);
        data[base + 1 + 6] = fma(KP923879532, T112, T109);
        data[base + 1 + 14] = fnms(KP923879532, T108, T107);
        data[base + 14] = fnms(KP923879532, T114, T113);
        data[base + 1 + 30] = fma(KP923879532, T108, T107);
        data[base + 30] = fma(KP923879532, T114, T113);
    }
}

pub inline fn irdft16(data: anytype, comptime base: usize) void {
    const KP1_847759065: f32 = 1.847759065022573512256366378793576573644833252;
    const KP414213562: f32 = 0.414213562373095048801688724209698078569671875;
    const KP1_414213562: f32 = 1.414213562373095048801688724209698078569671875;
    const KP2_000000000: f32 = 2.000000000000000000000000000000000000000000000;

    const T4 = data[base + 8];
    const T18 = data[base + 1 + 8];
    const T1 = data[base + 0];
    const T2 = data[base + 16];
    const T3 = T1 + T2;
    const T17 = T1 - T2;
    const T5 = fma(KP2_000000000, T4, T3);
    const T47 = fnms(KP2_000000000, T4, T3);
    const T19 = fma(KP2_000000000, T18, T17);
    const T39 = fnms(KP2_000000000, T18, T17);

    const T6 = data[base + 4];
    const T7 = data[base + 12];
    const T20 = T6 - T7;
    const T21 = data[base + 1 + 4];
    const T22 = data[base + 1 + 12];
    const T23 = T21 + T22;
    const T8 = T6 + T7;
    const T48 = T21 - T22;
    const T24 = T20 + T23;
    const T40 = T23 - T20;

    const T10 = data[base + 2];
    const T11 = data[base + 14];
    const T12 = T10 + T11;
    const T26 = T10 - T11;
    const T31 = data[base + 1 + 2];
    const T32 = data[base + 1 + 14];
    const T33 = T31 + T32;
    const T51 = T31 - T32;
    const T13 = data[base + 10];
    const T14 = data[base + 6];
    const T15 = T13 + T14;
    const T34 = T13 - T14;
    const T27 = data[base + 1 + 10];
    const T28 = data[base + 1 + 6];
    const T29 = T27 + T28;
    const T52 = T27 - T28;
    const T30 = T26 + T29;
    const T35 = T33 - T34;
    const T53 = T51 - T52;
    const T50 = T12 - T15;
    const T43 = T34 + T33;
    const T42 = T26 - T29;

    {
        const T9 = fma(KP2_000000000, T8, T5);
        const T16 = T12 + T15;
        data[base + 8] = fnms(KP2_000000000, T16, T9);
        data[base + 0] = fma(KP2_000000000, T16, T9);
        const T55 = fnms(KP2_000000000, T48, T47);
        const T56 = T53 - T50;
        data[base + 14] = fnms(KP1_414213562, T56, T55);
        data[base + 6] = fma(KP1_414213562, T56, T55);
    }
    {
        const T57 = fnms(KP2_000000000, T8, T5);
        const T58 = T52 + T51;
        data[base + 12] = fnms(KP2_000000000, T58, T57);
        data[base + 4] = fma(KP2_000000000, T58, T57);
        const T25 = fma(KP1_414213562, T24, T19);
        const T36 = fma(KP414213562, T35, T30);
        data[base + 1 + 8] = fnms(KP1_847759065, T36, T25);
        data[base + 1 + 0] = fma(KP1_847759065, T36, T25);
    }
    {
        const T37 = fnms(KP1_414213562, T24, T19);
        const T38 = fnms(KP414213562, T30, T35);
        data[base + 1 + 12] = fnms(KP1_847759065, T38, T37);
        data[base + 1 + 4] = fma(KP1_847759065, T38, T37);
        const T45 = fma(KP1_414213562, T40, T39);
        const T46 = fma(KP414213562, T42, T43);
        data[base + 1 + 10] = fnms(KP1_847759065, T46, T45);
        data[base + 1 + 2] = fma(KP1_847759065, T46, T45);
    }
    {
        const T49 = fma(KP2_000000000, T48, T47);
        const T54 = T50 + T53;
        data[base + 10] = fnms(KP1_414213562, T54, T49);
        data[base + 2] = fma(KP1_414213562, T54, T49);
        const T41 = fnms(KP1_414213562, T40, T39);
        const T44 = fnms(KP414213562, T43, T42);
        data[base + 1 + 6] = fnms(KP1_847759065, T44, T41);
        data[base + 1 + 14] = fma(KP1_847759065, T44, T41);
    }
}
