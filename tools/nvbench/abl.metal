#ifndef AB_X
#define AB_X 0
#endif
#ifndef AB_W
#define AB_W 0
#endif
#ifndef AB_M
#define AB_M 0
#endif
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
    #define NV_LDA(m, n) coop_half16x16_a m[n];
    #define NV_LDB(m, n) coop_half16x16_b m[n];
    #define NV_GETA(m, p, o, s) coop_load(m, p + (o), s, 0);
    #define NV_GETB(m, p, o, s, t) coop_load(m, p + (o), s, t);
    #define NV_MUL(c, i, a, pa, sa, b, pb, sb, t) coop_multiply_accumulate(c[i], a, b, c[i]);
    #define NV_PUT(c, i, p, o, s) coop_store(c[i], p + (o), s, 0);
    #else
    #define NV_ACCS(c, n) float c[(n) * 8]; for (int z = 0; z < (n) * 8; z++) c[z] = 0.0f;
    #define NV_LDA(m, n) int m[n];
    #define NV_LDB(m, n) int m[n];
    #define NV_GETA(m, p, o, s) m = o;
    #define NV_GETB(m, p, o, s, t) m = o;
    #define NV_MUL(c, i, a, pa, sa, b, pb, sb, t) \
        for (int z = 0; z < 8; z++) { \
            int zr = (int(lane) + 32 * z) / 16; \
            int zc = (int(lane) + 32 * z) % 16; \
            for (int k = 0; k < 16; k++) \
                c[(i) * 8 + z] += float(pa[a + zr * sa + k]) * float(pb[b + (t ? zc * sb + k : k * sb + zc)]); \
        }
    #define NV_PUT(c, i, p, o, s) \
        for (int z = 0; z < 8; z++) p[(o) + (int(lane) + 32 * z) / 16 * s + (int(lane) + 32 * z) % 16] = c[(i) * 8 + z];
    #endif
    #define NV_TH (2 * NV_GR)
    #define NV_SH (NV_GR / 64)
    #define NV_NI (NV_GT / 16 / NV_SH)
    #define NV_GL 40
    #define NV_GP 8
    #define NV_Q (NV_GT * 8 / NV_TH)
    #define NV_U(v, sh, m) fma(as_type<float>(((v sh) & m) | one), fa, fb)
    #define NV_U4(v, s0, s1, s2, s3, m) half4(half(NV_U(v, s0, m)), half(NV_U(v, s1, m)), half(NV_U(v, s2, m)), half(NV_U(v, s3, m)))

    kernel void nv_gemm(device const uint *w [[buffer(0)]], device const half *x [[buffer(1)]], device float *out [[buffer(2)]],
        device const float *bias [[buffer(3)]], constant int &cols [[buffer(4)]], constant int &rows [[buffer(5)]], constant int &ntok [[buffer(6)]],
        constant uint &one [[buffer(7)]], constant int &add [[buffer(8)]], constant int &stride [[buffer(9)]], constant int &at [[buffer(10)]],
        constant int &hasb [[buffer(11)]], constant int &mulb [[buffer(12)]],
        uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
        threadgroup half xs[NV_GT * NV_GL];
        threadgroup half ws[NV_GR * NV_GL];
        threadgroup float cs[1024];
        int nh = cols / 16;
        int ng = (rows + 3) / 4;
        int nrt = (rows + NV_GR - 1) / NV_GR;
        int ntt = (ntok + NV_GT - 1) / NV_GT;
        // tiles that run at the same time share their weights in the card's cache
        int pan = int(tg) / (NV_GP * ntt);
        int pw = min(nrt - pan * NV_GP, NV_GP);
        int inp = int(tg) - pan * NV_GP * ntt;
        int r0 = (pan * NV_GP + inp % pw) * NV_GR;
        int t0 = (inp / pw) * NV_GT;
        int st = int(sg) / 4 * 16;
        int sr = int(sg) % 4 * 16;
        NV_ACCS(acc, NV_NI * NV_SH)
    #if NV_HALF
        // the tensor cores sum halves at twice the rate: NV_HALF columns at a time, then into the float sums
        coop_half16x16_acc hac[NV_NI * NV_SH];
        for (int i = 0; i < NV_NI * NV_SH; i++) hac[i] = coop_half16x16_acc(half(0.0f));
    #endif
        int lr = int(tid) / 2;
        int h = int(tid) % 2;
        bool rin = r0 + lr < rows;
        int row = rin ? r0 + lr : 0;
        int e = row % 4;
        long gb = long(row / 4) * long(nh);
        long all = long(ng) * long(nh);
    #if NV_F == 4
        int nb = cols / 256;
        device const uint2 *wp = (device const uint2 *)(w + gb * 8 + long(2 * e));
        device const ushort *dp = (device const ushort *)(w + all * 8) + long(row / 4) * long(nb * 8) + long(e);
        device const uint *sp = w + all * 8 + long(ng * nb) * 4 + long(row / 4) * long(nb * 8);
        device const ushort *tp = (device const ushort *)(w + all * 8 + long(ng * nb) * 12) + long(row / 4) * long(nb * 8);
    #elif NV_F == 6
        device const uint *wp = w + gb * 12 + long(3 * e);
        device const uint *sp = w + all * 12 + gb;
        device const ushort *dp = (device const ushort *)(w + all * 13) + long(row / 4) * long(nh / 4) + long(e);
    #else
        device const uint4 *wp = (device const uint4 *)(w + gb * 16 + long(4 * e));
        device const ushort *dp = (device const ushort *)(w + all * 16) + long(row / 4) * long(nh * 2) + long(e);
    #endif
        half4 u[NV_Q];
    #if NV_F == 4
        uint2 v;
    #elif NV_F == 6
        uint3 v;
    #else
        uint4 v;
    #endif
        float fa = 0.0f;
        float fb = 0.0f;
        for (int k0 = -32; k0 < cols; k0 += 32) {
            if (k0 >= 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int q = 0; q < NV_Q; q++) {
                    int i = int(tid) + NV_TH * q;
                    nv_st4(xs + (i / 8 * NV_GL + i % 8 * 4), u[q]);
                }
                int wo = lr * NV_GL + 16 * h;
    #if NV_F == 4
                nv_st4(ws + (wo + 0), NV_U4(v.x, << 19, << 15, << 11, << 7, 0x780000u));
                nv_st4(ws + (wo + 4), NV_U4(v.x, << 3, >> 1, >> 5, >> 9, 0x780000u));
                nv_st4(ws + (wo + 8), NV_U4(v.y, << 19, << 15, << 11, << 7, 0x780000u));
                nv_st4(ws + (wo + 12), NV_U4(v.y, << 3, >> 1, >> 5, >> 9, 0x780000u));
    #elif NV_F == 6
                float f = as_type<float>((((v.x >> 13) & 0x60000u) | one) | ((v.y >> 11) & 0x180000u) | ((v.z >> 9) & 0x600000u));
                nv_st4(ws + (wo + 0), NV_U4(v.x, << 17, << 11, << 5, >> 1, 0x7E0000u));
                nv_st4(ws + (wo + 4), half4(half(NV_U(v.x, >> 7, 0x7E0000u)), half(NV_U(v.y, << 17, 0x7E0000u)), half(NV_U(v.y, << 11, 0x7E0000u)),
                    half(NV_U(v.y, << 5, 0x7E0000u))));
                nv_st4(ws + (wo + 8), half4(half(NV_U(v.y, >> 1, 0x7E0000u)), half(NV_U(v.y, >> 7, 0x7E0000u)), half(NV_U(v.z, << 17, 0x7E0000u)),
                    half(NV_U(v.z, << 11, 0x7E0000u))));
                nv_st4(ws + (wo + 12), half4(half(NV_U(v.z, << 5, 0x7E0000u)), half(NV_U(v.z, >> 1, 0x7E0000u)), half(NV_U(v.z, >> 7, 0x7E0000u)),
                    half(fma(f, fa, fb))));
    #else
                nv_st4(ws + (wo + 0), NV_U4(v.x, << 15, << 7, >> 1, >> 9, 0x7F8000u));
                nv_st4(ws + (wo + 4), NV_U4(v.y, << 15, << 7, >> 1, >> 9, 0x7F8000u));
                nv_st4(ws + (wo + 8), NV_U4(v.z, << 15, << 7, >> 1, >> 9, 0x7F8000u));
                nv_st4(ws + (wo + 12), NV_U4(v.w, << 15, << 7, >> 1, >> 9, 0x7F8000u));
    #endif
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            int k1 = k0 + 32;
            if (k1 < cols) {
                for (int q = 0; q < NV_Q; q++) {
                    int i = int(tid) + NV_TH * q;
                    int t = t0 + i / 8;
                    u[q] = half4(float4(0.0f));
                    if (AB_X == 0 && t < ntok) u[q] = *(device const half4 *)(x + (long(t) * long(cols) + long(k1 + i % 8 * 4)));
                }
                int c = k1 / 16 + h;
    #if NV_F == 4
                v = uint2(uint(c), one); uint s = uint(c); uint m = one;
 if (AB_W == 0) { v = wp[c * 4]; s = sp[c >> 1]; m = (s >> 24) | (uint(tp[c >> 1]) << 8); }
                fa = rin ? nv_h(dp[(c >> 4) * 8]) * float((s >> uint(6 * e)) & 63u) * 16.0f : 0.0f;
                fb = rin ? -fa - nv_h(dp[(c >> 4) * 8 + 4]) * float((m >> uint(6 * e)) & 63u) : 0.0f;
    #elif NV_F == 6
                v = uint3(wp[c * 12], wp[c * 12 + 1], wp[c * 12 + 2]);
                int si = int(sp[c] << uint(24 - 8 * e)) >> 24;
                fa = rin ? nv_h(dp[(c >> 4) * 4]) * float(si) * 64.0f : 0.0f;
                fb = fa * -1.5f;
    #else
                v = wp[c * 4];
                fa = rin ? nv_h(dp[(c >> 1) * 4]) * 256.0f : 0.0f;
                fb = fa * -1.5f;
    #endif
            }
            if (k0 < 0 || AB_M != 0) continue;
            for (int kk = 0; kk < 32; kk += 16) {
                NV_LDA(am, NV_NI)
                NV_LDB(bm, NV_SH)
                for (int i = 0; i < NV_NI; i++) NV_GETA(am[i], xs, (st + 16 * NV_SH * i) * NV_GL + kk, NV_GL)
                // a row of the weights' tile is a column of the product's B: column-major
                for (int j = 0; j < NV_SH; j++) NV_GETB(bm[j], ws, (sr + 64 * j) * NV_GL + kk, NV_GL, 1)
                for (int i = 0; i < NV_NI; i++)
    #if NV_HALF
                    for (int j = 0; j < NV_SH; j++) coop_multiply_accumulate(hac[i * NV_SH + j], am[i], bm[j], hac[i * NV_SH + j]);
    #else
                    for (int j = 0; j < NV_SH; j++) NV_MUL(acc, i * NV_SH + j, am[i], xs, NV_GL, bm[j], ws, NV_GL, 1)
    #endif
            }
    #if NV_HALF
            if ((k0 + 32) % NV_HALF == 0 || k0 + 32 >= cols) {
                for (int i = 0; i < NV_NI * NV_SH; i++) {
                    coop_add(acc[i], hac[i]);
                    hac[i] = coop_half16x16_acc(half(0.0f));
                }
            }
    #endif
        }
        float mul = as_type<float>(mulb);
        for (int i = 0; i < NV_NI; i++)
            for (int j = 0; j < NV_SH; j++)
                for (int s = 0; s < NV_SH; s++) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (int(sg) / 4 == s) {
                        NV_PUT(acc, i * NV_SH + j, cs, sr, 64)
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (int z = int(tid); z < 1024; z += NV_TH) {
                        int t = t0 + 16 * NV_SH * i + 16 * s + z / 64;
                        int r = r0 + 64 * j + z % 64;
                        if (t < ntok && r < rows) {
                            long o = long(t) * long(stride) + long(at + r);
                            float y = cs[z] * mul;
                            if (hasb != 0) y += bias[at + r];
                            out[o] = add != 0 ? out[o] + y : y;
                        }
                    }
                }
    }
