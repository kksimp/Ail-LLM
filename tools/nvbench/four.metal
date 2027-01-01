#define NV_COOP 1
#ifndef NV_HALF
#define NV_HALF 0
#endif
    #include <metal_stdlib>
    using namespace metal;
    static inline float nv_h(ushort u) { return float(as_type<half>(u)); }
    #define NV4(a, r) (r == 0 ? a.x : (r == 1 ? a.y : (r == 2 ? a.z : a.w)))
    static inline void nv_st4(threadgroup half *p, half4 y) {
        p[0] = y.x;
        p[1] = y.y;
        p[2] = y.z;
        p[3] = y.w;
    }
    #if NV_COOP
    #define NV_ACCS(c, n) coop_float16x16_acc c[n]; for (int z = 0; z < n; z++) c[z] = coop_float16x16_acc(0.0f);
    #define NV_ZERO(c, n) for (int z = 0; z < n; z++) c[z] = coop_float16x16_acc(0.0f);
    #define NV_LDA(m, n) coop_half16x16_a m[n];
    #define NV_LDB(m, n) coop_half16x16_b m[n];
    #define NV_GETA(m, p, o, s) coop_load(m, p + (o), s, 0);
    #define NV_GETB(m, p, o, s, t) coop_load(m, p + (o), s, t);
    #define NV_MUL(c, i, a, pa, sa, b, pb, sb, t) coop_multiply_accumulate(c[i], a, b, c[i]);
    #define NV_PUT(c, i, p, o, s) coop_store(c[i], p + (o), s, 0);
    #define NV_GETC(c, i, p, o, s) coop_load(c[i], p + (o), s, 0);
    #else
    #define NV_ACCS(c, n) float c[(n) * 8]; for (int z = 0; z < (n) * 8; z++) c[z] = 0.0f;
    #define NV_ZERO(c, n) for (int z = 0; z < (n) * 8; z++) c[z] = 0.0f;
    #define NV_LDA(m, n) int m[n];
    #define NV_LDB(m, n) int m[n];
    #define NV_GETA(m, p, o, s) m = o;
    #define NV_GETB(m, p, o, s, t) m = o;
    #define NV_MUL(c, i, a, pa, sa, b, pb, sb, t) \
        for (int z = 0; z < 8; z++) { \
            int zr = (int(lane) + 32 * z) / 16; \
            int zc = (int(lane) + 32 * z) % 16; \
            for (int zk = 0; zk < 16; zk++) \
                c[(i) * 8 + z] += float(pa[a + zr * sa + zk]) * float(pb[b + (t ? zc * sb + zk : zk * sb + zc)]); \
        }
    #define NV_PUT(c, i, p, o, s) \
        for (int z = 0; z < 8; z++) p[(o) + (int(lane) + 32 * z) / 16 * s + (int(lane) + 32 * z) % 16] = c[(i) * 8 + z];
    #define NV_GETC(c, i, p, o, s) \
        for (int z = 0; z < 8; z++) c[(i) * 8 + z] = p[(o) + (int(lane) + 32 * z) / 16 * s + (int(lane) + 32 * z) % 16];
    #endif
    // A tile in threadgroup memory: written 16 bytes at a time, read as halves by the cores.
    #if NV_COOP
    #define NV_TILE uint4
    #define NV_TN 8
    #define NV_ST8(a, i, v) a[(i) / 8] = v;
    #define NV_TGETA(m, a, o, s) coop_load(m, a + (o) / 8, (s) / 8, 0);
    #define NV_TGETB(m, a, o, s) coop_load(m, a + (o) / 8, (s) / 8, 1);
    #define NV_TGETBV(m, a, o, s) coop_load(m, a + (o) / 8, (s) / 8, 0);
    #else
    #define NV_TILE half
    #define NV_TN 1
    #define NV_ST8(a, i, v) { \
            uint4 t8 = v; \
            for (int z8 = 0; z8 < 4; z8++) { \
                half2 h8 = as_type<half2>(t8[z8]); \
                a[(i) + 2 * z8] = h8.x; \
                a[(i) + 2 * z8 + 1] = h8.y; \
            } \
        }
    #define NV_TGETA(m, a, o, s) m = o;
    #define NV_TGETB(m, a, o, s) m = o;
    #define NV_TGETBV(m, a, o, s) m = o;
    #endif
    #ifndef NV_K
    #define NV_K 32
    #endif
    #ifndef NV_SH
    #define NV_SH 2
    #endif
    #ifndef NV_GLU
    #define NV_GLU 0
    #endif
    // with NV_GLU a tile is 64 rows of the gate and the same 64 of the up matrix (w2 words on), and the result act(gate) up / 16 in
    // halves: `add` holds the activation, `mulb` w2
    #if NV_GLU
    #undef NV_GR
    #define NV_GR 128
    #define NV_RR 64
    #define NV_OT half
    #else
    #define NV_RR NV_GR
    #define NV_OT float
    #endif
    // a step of a row pair is a thread's: 16 columns
    #define NV_TH (NV_GR * NV_K / 32)
    #define NV_XC (NV_K / 8)
    // a SIMD group makes NV_NI strips of 16 tokens by NV_SH of 16 rows; NV_RW SIMD groups across the rows, NV_TW across the tokens
    #define NV_RW (NV_GR / 16 / NV_SH)
    #define NV_TW (NV_TH / 32 / NV_RW)
    #define NV_NI (NV_GT / 16 / NV_TW)
    #define NV_GL (NV_K + 8)
    #define NV_GP 8
    // x's numbers of a step: eight at a time, NV_Q times a thread
    #define NV_Q (NV_GT * NV_K / 8 / NV_TH)
    #define NV_U(v, sh, m) half(fma(as_type<float>(((v sh) & m) | one), fa, fb))
    #define NV_U2(v, s0, s1, m) as_type<uint>(half2(NV_U(v, s0, m), NV_U(v, s1, m)))

    kernel void nv_gemm(device const uint *w [[buffer(0)]], device const half *x [[buffer(1)]], device NV_OT *out [[buffer(2)]],
        device const float *bias [[buffer(3)]], constant int &cols [[buffer(4)]], constant int &rows0 [[buffer(5)]], constant int &ntok [[buffer(6)]],
        constant uint &one [[buffer(7)]], constant int &add [[buffer(8)]], constant int &stride [[buffer(9)]], constant int &at0 [[buffer(10)]],
        constant int &hasb [[buffer(11)]], constant int &mulb [[buffer(12)]],
        constant int &pc [[buffer(13)]], constant int &rows1 [[buffer(14)]], constant uint &w1 [[buffer(15)]],
        constant int &rows2 [[buffer(16)]], constant uint &w2 [[buffer(17)]],
        uint tgi [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
        threadgroup NV_TILE xs[2 * NV_GT * NV_GL / NV_TN];
        threadgroup NV_TILE ws[2 * NV_GR * NV_GL / NV_TN];
        threadgroup float cs[8 * NV_TH];
        uint nh = uint(cols) / 16u;
        int rt0 = (rows0 + NV_RR - 1) / NV_RR;
        int rt1 = (rows1 + NV_RR - 1) / NV_RR;
        uint nrt = uint(rt0 + rt1 + (rows2 + NV_RR - 1) / NV_RR);
        uint ntt = uint(ntok + NV_GT - 1) / uint(NV_GT);
        uint tg = tgi % (nrt * ntt);
        // a piece of `pc` of the columns (256s), its sums apart from the others' in `out`
        int piece = int(tgi / (nrt * ntt));
        int cb = piece * pc;
        int ce = min(cols, cb + pc);
        uint pan = tg / (uint(NV_GP) * ntt);
        uint pw = min(nrt - pan * uint(NV_GP), uint(NV_GP));
        uint inp = tg - pan * uint(NV_GP) * ntt;
        int ri = int(pan * uint(NV_GP) + inp % pw);
        int rows = rows0;
        int at = at0;
        if (ri >= rt0) {
            ri -= rt0;
            w += w1;
            at += (rows0 + 3) / 4 * 4;
            rows = rows1;
            if (ri >= rt1) {
                ri -= rt1;
                w += w2;
                at += (rows1 + 3) / 4 * 4;
                rows = rows2;
            }
        }
        uint ng = uint(rows + 3) / 4u;
        int r0 = ri * NV_RR;
        int t0 = int(inp / pw) * NV_GT;
        int st = int(sg) / NV_RW * 16;
        int sr = int(sg) % NV_RW * 16;
        NV_ACCS(acc, NV_NI * NV_SH)
    #if NV_HALF
        coop_half16x16_acc hac[NV_NI * NV_SH];
        for (int i = 0; i < NV_NI * NV_SH; i++) hac[i] = coop_half16x16_acc(half(0.0f));
    #endif
    #if NV_GLU
        if (tid >= uint(NV_TH / 2)) w += uint(mulb);
    #endif
        // a thread unpacks 16 columns of two rows a step: unit `un` of the step, rows `rp` and the next of a group of four
        uint rp = tid % 2u * 2u;
        uint un = tid % uint(NV_XC) / 2u;
        uint gw = uint(r0) / 4u + tid / uint(NV_XC) % uint(NV_RR / 4);
        if (gw >= ng) gw = 0u;
        uint all = ng * nh;
        // the thread's place: in x (rows past the last token are read too, and their results dropped), in the two tiles
        uint xo = (uint(t0) + tid / uint(NV_XC)) * uint(cols) + tid % uint(NV_XC) * 8u;
        uint xq = uint(NV_TH / NV_XC) * uint(cols);
        int xt = int(tid / uint(NV_XC)) * NV_GL + int(tid % uint(NV_XC)) * 8;
        int wo = int(tid / uint(NV_XC) * 4u + rp) * NV_GL + 16 * int(un);
    #if NV_F == 4
        uint nb = uint(cols) / 256u;
        device const uint4 *wp = (device const uint4 *)(w + (gw * nh + un) * 8u) + rp / 2u;
        device const ushort *dp = (device const ushort *)(w + all * 8u) + gw * (nb * 8u) + rp;
        device const uint *sp = w + all * 8u + ng * nb * 4u + gw * (nb * 8u) + un / 2u;
        device const ushort *tp = (device const ushort *)(w + all * 8u + ng * nb * 12u) + gw * (nb * 8u) + un / 2u;
        uint4 v;
        uint sw;
        ushort tw;
        ushort2 dd;
        ushort2 dm;
    #elif NV_F == 6
        device const uint *wp = w + (gw * nh + un) * 12u;
        device const uint *sp = w + all * 12u + gw * nh + un;
        device const ushort *dp = (device const ushort *)(w + all * 13u) + gw * (nh / 4u) + rp;
        uint4 v;
        uint2 v2;
        uint sw;
        ushort2 dd;
    #else
        device const uint4 *wp = (device const uint4 *)(w + (gw * nh + un) * 16u) + rp;
        device const ushort *dp = (device const ushort *)(w + all * 16u) + gw * (nh * 2u) + un / 2u * 4u + rp;
        uint4 v;
        uint4 v2;
        ushort2 dd;
    #endif
        uint4 u[NV_Q];
        // While columns k0 on are multiplied in one half of the tiles, the next NV_K are unpacked into the other half and those
        // after them are on their way from memory: one barrier a step.
        for (int k0 = cb - 2 * NV_K; k0 < ce; k0 += NV_K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int odd = (k0 / NV_K) & 1;
            int ka = k0 + NV_K;
            if (ka >= cb && ka < ce) {
                int xb = (1 - odd) * NV_GT * NV_GL + xt;
                int wb = (1 - odd) * NV_GR * NV_GL + wo;
                for (int q = 0; q < NV_Q; q++) NV_ST8(xs, xb + q * (NV_TH / NV_XC) * NV_GL, u[q])
                for (int e = 0; e < 2; e++) {
                    int o = wb + e * NV_GL;
                    uint sh = 6u * (rp + uint(e));
    #if NV_F == 4
                    float fa = nv_h(e == 0 ? dd.x : dd.y) * float((sw >> sh) & 63u) * 16.0f;
                    float fb = -fa - nv_h(e == 0 ? dm.x : dm.y) * float((((sw >> 24) | (uint(tw) << 8)) >> sh) & 63u);
                    uint v0 = e == 0 ? v.x : v.z;
                    uint v1 = e == 0 ? v.y : v.w;
                    NV_ST8(ws, o, uint4(NV_U2(v0, << 19, << 15, 0x780000u), NV_U2(v0, << 11, << 7, 0x780000u), NV_U2(v0, << 3, >> 1, 0x780000u),
                        NV_U2(v0, >> 5, >> 9, 0x780000u)))
                    NV_ST8(ws, o + 8, uint4(NV_U2(v1, << 19, << 15, 0x780000u), NV_U2(v1, << 11, << 7, 0x780000u), NV_U2(v1, << 3, >> 1, 0x780000u),
                        NV_U2(v1, >> 5, >> 9, 0x780000u)))
    #elif NV_F == 6
                    int si = int(sw << (24u - 8u * (rp + uint(e)))) >> 24;
                    float fa = nv_h(e == 0 ? dd.x : dd.y) * float(si) * 64.0f;
                    float fb = fa * -1.5f;
                    // the six words of the two rows are v and v2 (rows 0 and 1) or v2 and v (rows 2 and 3)
                    uint v0 = e == 0 ? (rp == 0u ? v.x : v2.x) : (rp == 0u ? v.w : v.y);
                    uint v1 = e == 0 ? (rp == 0u ? v.y : v2.y) : (rp == 0u ? v2.x : v.z);
                    uint v3 = e == 0 ? (rp == 0u ? v.z : v.x) : (rp == 0u ? v2.y : v.w);
                    uint vl = ((v0 >> 13) & 0x60000u) | ((v1 >> 11) & 0x180000u) | ((v3 >> 9) & 0x600000u);
                    NV_ST8(ws, o, uint4(NV_U2(v0, << 17, << 11, 0x7E0000u), NV_U2(v0, << 5, >> 1, 0x7E0000u),
                        as_type<uint>(half2(NV_U(v0, >> 7, 0x7E0000u), NV_U(v1, << 17, 0x7E0000u))), NV_U2(v1, << 11, << 5, 0x7E0000u)))
                    NV_ST8(ws, o + 8, uint4(NV_U2(v1, >> 1, >> 7, 0x7E0000u), NV_U2(v3, << 17, << 11, 0x7E0000u), NV_U2(v3, << 5, >> 1, 0x7E0000u),
                        as_type<uint>(half2(NV_U(v3, >> 7, 0x7E0000u), half(fma(as_type<float>(vl | one), fa, fb))))))
    #else
                    float fa = nv_h(e == 0 ? dd.x : dd.y) * 256.0f;
                    float fb = fa * -1.5f;
                    uint4 y = e == 0 ? v : v2;
                    NV_ST8(ws, o, uint4(NV_U2(y.x, << 15, << 7, 0x7F8000u), NV_U2(y.x, >> 1, >> 9, 0x7F8000u), NV_U2(y.y, << 15, << 7, 0x7F8000u),
                        NV_U2(y.y, >> 1, >> 9, 0x7F8000u)))
                    NV_ST8(ws, o + 8, uint4(NV_U2(y.z, << 15, << 7, 0x7F8000u), NV_U2(y.z, >> 1, >> 9, 0x7F8000u), NV_U2(y.w, << 15, << 7, 0x7F8000u),
                        NV_U2(y.w, >> 1, >> 9, 0x7F8000u)))
    #endif
                }
            }
            int k1 = k0 + 2 * NV_K;
            if (k1 < ce) {
                // what the loads bring is not looked at before the next step
                for (int q = 0; q < NV_Q; q++) u[q] = *(device const uint4 *)(x + (xo + uint(q) * xq + uint(k1)));
                uint c = uint(k1) / 16u;
    #if NV_F == 4
                v = wp[c * 2u];
                sw = sp[c >> 1];
                tw = tp[c >> 1];
                if (k1 % 256 == 0) {
                    dd = *(device const ushort2 *)(dp + (c >> 4) * 8u);
                    dm = *(device const ushort2 *)(dp + (c >> 4) * 8u + 4u);
                }
    #elif NV_F == 6
                v = *(device const uint4 *)(wp + c * 12u + 4u * rp);
                v2 = *(device const uint2 *)(wp + c * 12u + 4u + rp);
                sw = sp[c];
                if (k1 % 256 == 0) dd = *(device const ushort2 *)(dp + (c >> 4) * 4u);
    #else
                v = wp[c * 4u];
                v2 = wp[c * 4u + 1u];
                dd = *(device const ushort2 *)(dp + (c >> 1) * 4u);
    #endif
            }
            if (k0 < cb) continue;
            int xo0 = odd * NV_GT * NV_GL;
            int wo0 = odd * NV_GR * NV_GL;
            for (int kk = 0; kk < NV_K; kk += 16) {
                NV_LDB(bm, NV_SH)
                for (int j = 0; j < NV_SH; j++) NV_TGETB(bm[j], ws, wo0 + (sr + 16 * NV_RW * j) * NV_GL + kk, NV_GL)
                for (int i = 0; i < NV_NI; i++) {
                    NV_LDA(am, 1)
                    NV_TGETA(am[0], xs, xo0 + (st + 16 * NV_TW * i) * NV_GL + kk, NV_GL)
    #if NV_HALF
                    for (int j = 0; j < NV_SH; j++) coop_multiply_accumulate(hac[i * NV_SH + j], am[0], bm[j], hac[i * NV_SH + j]);
    #else
                    for (int j = 0; j < NV_SH; j++) NV_MUL(acc, i * NV_SH + j, am[0], xs, NV_GL, bm[j], ws, NV_GL, 1)
    #endif
                }
            }
    #if NV_HALF
            if ((uint(k0) + uint(NV_K)) % uint(NV_HALF) == 0u || k0 + NV_K >= ce) {
                for (int i = 0; i < NV_NI * NV_SH; i++) {
                    coop_add(acc[i], hac[i]);
                    hac[i] = coop_half16x16_acc(half(0.0f));
                }
            }
    #endif
        }
        // the results, each SIMD group's own 16 x 16 at a time
    #if NV_GLU
        uint up = uint(rows + 3) / 4u * 4u;
        for (int i = 0; i < NV_NI; i++)
            for (int j = 0; j < NV_SH / 2; j++) {
                float v[8];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                NV_PUT(acc, i * NV_SH + j, cs, int(sg) * 256, 16)
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int q = 0; q < 8; q++) v[q] = cs[int(sg) * 256 + int(lane) + 32 * q];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                NV_PUT(acc, i * NV_SH + j + NV_SH / 2, cs, int(sg) * 256, 16)
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int q = 0; q < 8; q++) {
                    int z = int(lane) + 32 * q;
                    int t = t0 + st + 16 * NV_TW * i + z / 16;
                    int r = r0 + sr + 16 * NV_RW * j + z % 16;
                    if (t < ntok && r < rows) {
                        float g = v[q];
                        float e = cs[int(sg) * 256 + z];
                        if (hasb != 0) {
                            g += bias[r];
                            e += bias[up + uint(r)];
                        }
                        float a = add == 0 ? g / (1.0f + exp(-g)) : 0.5f * g * (1.0f + tanh(0.79788456f * g * (1.0f + 0.044715f * g * g)));
                        out[uint(t) * uint(rows) + uint(r)] = half(a * e * 0.0625f);
                    }
                }
            }
    #else
        float mul = as_type<float>(mulb);
        for (int i = 0; i < NV_NI; i++)
            for (int j = 0; j < NV_SH; j++) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                NV_PUT(acc, i * NV_SH + j, cs, int(sg) * 256, 16)
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int q = 0; q < 8; q++) {
                    int z = int(lane) + 32 * q;
                    int t = t0 + st + 16 * NV_TW * i + z / 16;
                    int r = r0 + sr + 16 * NV_RW * j + z % 16;
                    if (t < ntok && r < rows) {
                        uint o = (uint(piece) * uint(ntok) + uint(t)) * uint(stride) + uint(at + r);
                        float y = cs[int(sg) * 256 + z] * mul;
                        if (hasb != 0 && piece == 0) y += bias[at + r];
                        out[o] = add != 0 ? out[o] + y : y;
                    }
                }
            }
    #endif
    }
