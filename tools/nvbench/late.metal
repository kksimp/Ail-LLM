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
    #define NV_TH (2 * NV_GR)
    // a SIMD group makes NV_NI strips of 16 tokens by NV_SH of 16 rows; NV_RW SIMD groups across the rows, NV_TW across the tokens
    #define NV_RW (NV_GR / 16 / NV_SH)
    #define NV_TW (NV_TH / 32 / NV_RW)
    #define NV_NI (NV_GT / 16 / NV_TW)
    #define NV_GL (NV_K + 8)
    #define NV_GP 8
    #define NV_Q (NV_GT * 8 / NV_TH)
    #define NV_J (NV_K / 32)
    #define NV_U(v, sh, m) fma(as_type<float>(((v sh) & m) | one), fa, fb)
    #define NV_U4(v, s0, s1, s2, s3, m) half4(half(NV_U(v, s0, m)), half(NV_U(v, s1, m)), half(NV_U(v, s2, m)), half(NV_U(v, s3, m)))

    kernel void nv_gemm(device const uint *w [[buffer(0)]], device const half *x [[buffer(1)]], device NV_OT *out [[buffer(2)]],
        device const float *bias [[buffer(3)]], constant int &cols [[buffer(4)]], constant int &rows [[buffer(5)]], constant int &ntok [[buffer(6)]],
        constant uint &one [[buffer(7)]], constant int &add [[buffer(8)]], constant int &stride [[buffer(9)]], constant int &at [[buffer(10)]],
        constant int &hasb [[buffer(11)]], constant int &mulb [[buffer(12)]],
        uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
        threadgroup half xs[2 * NV_GT * NV_GL];
        threadgroup half ws[2 * NV_GR * NV_GL];
        threadgroup float cs[8 * NV_TH];
        uint nh = uint(cols) / 16u;
        uint ng = uint(rows + 3) / 4u;
        uint nrt = uint(rows + NV_RR - 1) / uint(NV_RR);
        uint ntt = uint(ntok + NV_GT - 1) / uint(NV_GT);
        uint pan = tg / (uint(NV_GP) * ntt);
        uint pw = min(nrt - pan * uint(NV_GP), uint(NV_GP));
        uint inp = tg - pan * uint(NV_GP) * ntt;
        int r0 = int((pan * uint(NV_GP) + inp % pw) * uint(NV_RR));
        int t0 = int(inp / pw) * NV_GT;
        int st = int(sg) / NV_RW * 16;
        int sr = int(sg) % NV_RW * 16;
        NV_ACCS(acc, NV_NI * NV_SH)
    #if NV_HALF
        coop_half16x16_acc hac[NV_NI * NV_SH];
        for (int i = 0; i < NV_NI * NV_SH; i++) hac[i] = coop_half16x16_acc(half(0.0f));
    #endif
        uint lr = tid / 2u % uint(NV_RR);
    #if NV_GLU
        if (tid >= 128u) w += uint(mulb);
    #endif
        uint h = tid % 2u;
        uint row = r0 + int(lr) < rows ? uint(r0) + lr : 0u;
        uint e = row % 4u;
        uint gb = (row / 4u) * nh;
        uint all = ng * nh;
        // the thread's place: in x (rows past the last token are read too, and their results dropped), in the two tiles
        uint xo = (uint(t0) + tid / 8u) * uint(cols) + tid % 8u * 4u;
        uint xq = uint(NV_TH / 8) * uint(cols);
        uint xt = tid / 8u * uint(NV_GL) + tid % 8u * 4u;
        uint wo = tid / 2u * uint(NV_GL) + 16u * h;
    #if NV_F == 4
        uint nb = uint(cols) / 256u;
        device const uint2 *wp = (device const uint2 *)(w + gb * 8u + 2u * e);
        device const ushort *dp = (device const ushort *)(w + all * 8u) + (row / 4u) * (nb * 8u) + e;
        device const uint *sp = w + all * 8u + ng * nb * 4u + (row / 4u) * (nb * 8u);
        device const ushort *tp = (device const ushort *)(w + all * 8u + ng * nb * 12u) + (row / 4u) * (nb * 8u);
        uint2 v[NV_J];
    #elif NV_F == 6
        device const uint *wp = w + gb * 12u + 3u * e;
        device const uint *sp = w + all * 12u + gb;
        device const ushort *dp = (device const ushort *)(w + all * 13u) + (row / 4u) * (nh / 4u) + e;
        uint3 v[NV_J];
    #else
        device const uint4 *wp = (device const uint4 *)(w + gb * 16u + 4u * e);
        device const ushort *dp = (device const ushort *)(w + all * 16u) + (row / 4u) * (nh * 2u) + e;
        uint4 v[NV_J];
    #endif
        half4 u[NV_Q * NV_J];
        uint rs[NV_J];
        ushort rt[NV_J];
        ushort rd[NV_J];
        ushort rm[NV_J];
        // While columns k0 on are multiplied in one half of the tiles, the next NV_K are unpacked into the other half and those
        // after them are on their way from memory: one barrier a step.
        for (int k0 = -2 * NV_K; k0 < cols; k0 += NV_K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int odd = (k0 / NV_K) & 1;
            int ka = k0 + NV_K;
            if (ka >= 0 && ka < cols) {
                int xb = (1 - odd) * NV_GT * NV_GL;
                int wb = (1 - odd) * NV_GR * NV_GL;
                for (int j = 0; j < NV_J; j++) {
                    for (int q = 0; q < NV_Q; q++) nv_st4(xs + (xb + int(xt) + 32 * j + q * (NV_TH / 8) * NV_GL), u[q * NV_J + j]);
    #if NV_F == 4
                    float fa = nv_h(rd[j]) * float((rs[j] >> (6u * e)) & 63u) * 16.0f;
                    float fb = -fa - nv_h(rm[j]) * float((((rs[j] >> 24) | (uint(rt[j]) << 8)) >> (6u * e)) & 63u);
    #elif NV_F == 6
                    float fa = nv_h(rd[j]) * float(int(rs[j] << (24u - 8u * e)) >> 24) * 64.0f;
                    float fb = fa * -1.5f;
    #else
                    float fa = nv_h(rd[j]) * 256.0f;
                    float fb = fa * -1.5f;
    #endif
                    int o = wb + int(wo) + 32 * j;
    #if NV_F == 4
                    nv_st4(ws + (o + 0), NV_U4(v[j].x, << 19, << 15, << 11, << 7, 0x780000u));
                    nv_st4(ws + (o + 4), NV_U4(v[j].x, << 3, >> 1, >> 5, >> 9, 0x780000u));
                    nv_st4(ws + (o + 8), NV_U4(v[j].y, << 19, << 15, << 11, << 7, 0x780000u));
                    nv_st4(ws + (o + 12), NV_U4(v[j].y, << 3, >> 1, >> 5, >> 9, 0x780000u));
    #elif NV_F == 6
                    float f = as_type<float>((((v[j].x >> 13) & 0x60000u) | one) | ((v[j].y >> 11) & 0x180000u) | ((v[j].z >> 9) & 0x600000u));
                    nv_st4(ws + (o + 0), NV_U4(v[j].x, << 17, << 11, << 5, >> 1, 0x7E0000u));
                    nv_st4(ws + (o + 4), half4(half(NV_U(v[j].x, >> 7, 0x7E0000u)), half(NV_U(v[j].y, << 17, 0x7E0000u)), half(NV_U(v[j].y, << 11, 0x7E0000u)),
                        half(NV_U(v[j].y, << 5, 0x7E0000u))));
                    nv_st4(ws + (o + 8), half4(half(NV_U(v[j].y, >> 1, 0x7E0000u)), half(NV_U(v[j].y, >> 7, 0x7E0000u)), half(NV_U(v[j].z, << 17, 0x7E0000u)),
                        half(NV_U(v[j].z, << 11, 0x7E0000u))));
                    nv_st4(ws + (o + 12), half4(half(NV_U(v[j].z, << 5, 0x7E0000u)), half(NV_U(v[j].z, >> 1, 0x7E0000u)), half(NV_U(v[j].z, >> 7, 0x7E0000u)),
                        half(fma(f, fa, fb))));
    #else
                    nv_st4(ws + (o + 0), NV_U4(v[j].x, << 15, << 7, >> 1, >> 9, 0x7F8000u));
                    nv_st4(ws + (o + 4), NV_U4(v[j].y, << 15, << 7, >> 1, >> 9, 0x7F8000u));
                    nv_st4(ws + (o + 8), NV_U4(v[j].z, << 15, << 7, >> 1, >> 9, 0x7F8000u));
                    nv_st4(ws + (o + 12), NV_U4(v[j].w, << 15, << 7, >> 1, >> 9, 0x7F8000u));
    #endif
                }
            }
            int k1 = k0 + 2 * NV_K;
            if (k1 < cols) {
                for (int q = 0; q < NV_Q; q++) {
                    device const half4 *xp = (device const half4 *)(x + (xo + uint(q) * xq + uint(k1)));
                    for (int j = 0; j < NV_J; j++) u[q * NV_J + j] = xp[8 * j];
                }
                for (int j = 0; j < NV_J; j++) {
                    uint c = uint(k1) / 16u + uint(2 * j) + h;
    #if NV_F == 4
                    v[j] = wp[c * 4u];
                    rs[j] = sp[c >> 1];
                    rt[j] = tp[c >> 1];
                    rd[j] = dp[(c >> 4) * 8u];
                    rm[j] = dp[(c >> 4) * 8u + 4u];
    #elif NV_F == 6
                    v[j] = uint3(wp[c * 12u], wp[c * 12u + 1u], wp[c * 12u + 2u]);
                    rs[j] = sp[c];
                    rd[j] = dp[(c >> 4) * 4u];
    #else
                    v[j] = wp[c * 4u];
                    rd[j] = dp[(c >> 1) * 4u];
    #endif
                }
            }
            if (k0 < 0) continue;
            int xo0 = odd * NV_GT * NV_GL;
            int wo0 = odd * NV_GR * NV_GL;
            for (int kk = 0; kk < NV_K; kk += 16) {
                NV_LDB(bm, NV_SH)
                for (int j = 0; j < NV_SH; j++) NV_GETB(bm[j], ws, wo0 + (sr + 16 * NV_RW * j) * NV_GL + kk, NV_GL, 1)
                for (int i = 0; i < NV_NI; i++) {
                    NV_LDA(am, 1)
                    NV_GETA(am[0], xs, xo0 + (st + 16 * NV_TW * i) * NV_GL + kk, NV_GL)
    #if NV_HALF
                    for (int j = 0; j < NV_SH; j++) coop_multiply_accumulate(hac[i * NV_SH + j], am[0], bm[j], hac[i * NV_SH + j]);
    #else
                    for (int j = 0; j < NV_SH; j++) NV_MUL(acc, i * NV_SH + j, am[0], xs, NV_GL, bm[j], ws, NV_GL, 1)
    #endif
                }
            }
    #if NV_HALF
            if ((uint(k0) + uint(NV_K)) % uint(NV_HALF) == 0u || k0 + NV_K >= cols) {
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
                        uint o = uint(t) * uint(stride) + uint(at + r);
                        float y = cs[int(sg) * 256 + z] * mul;
                        if (hasb != 0) y += bias[at + r];
                        out[o] = add != 0 ? out[o] + y : y;
                    }
                }
            }
    #endif
    }
