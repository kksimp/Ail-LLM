#define NV_COOP 1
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
#ifndef PK_H
#define PK_H 1
#endif
#ifndef PK_L
#define PK_L 1
#endif
#ifndef PK_W
#define PK_W 0
#endif
#if PK_H
#define PK_ACC coop_half16x16_acc
#define PK_0 PK_ACC(half(0.0f))
#else
#define PK_ACC coop_float16x16_acc
#define PK_0 PK_ACC(0.0f)
#endif
kernel void peak(device const half *w [[buffer(0)]], device const half *x [[buffer(1)]], device float *out [[buffer(2)]],
    device const float *bias [[buffer(3)]], constant int &cols [[buffer(4)]], constant int &rows [[buffer(5)]], constant int &ntok [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half xs[128 * 40];
    threadgroup half ws[128 * 40];
    threadgroup float cs[1024];
    for (int i = 0; i < 40; i++) { xs[int(tid) * 40 + i] = x[int(tid) * 40 + i]; ws[int(tid) * 40 + i] = w[int(tid) * 40 + i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    PK_ACC c[PK_NA * PK_NB];
    for (int z = 0; z < PK_NA * PK_NB; z++) c[z] = PK_0;
    coop_half16x16_a a[PK_NA];
    coop_half16x16_b b[PK_NB];
    int s0 = int(sg) * 8;
    for (int z = 0; z < PK_NA; z++) coop_load(a[z], xs + ((s0 + 16 * z) * 40), 40, 0);
    for (int z = 0; z < PK_NB; z++) coop_load(b[z], ws + ((s0 + 16 * z) * 40), 40, 1);
    half4 v = half4(half(lane));
    for (int k = 0; k < cols; k += 16) {
#if PK_L
        int q = (k / 16) & 1;
        for (int z = 0; z < PK_NA; z++) coop_load(a[z], xs + ((s0 + 16 * z) * 40 + 16 * q), 40, 0);
        for (int z = 0; z < PK_NB; z++) coop_load(b[z], ws + ((s0 + 16 * z) * 40 + 16 * q), 40, 1);
#endif
#if PK_W
        // 16 numbers of each of a step's (NA + NB) 16 strips of 16, a part of four of them each of the 4 SIMD groups
        for (int z = 0; z < PK_NA + PK_NB; z++) nv_st4(xs + (int(tid) * 32 + 4 * (z & 7) + 1024), v);
#endif
        for (int i = 0; i < PK_NA; i++)
            for (int j = 0; j < PK_NB; j++) coop_multiply_accumulate(c[i * PK_NB + j], a[i], b[j], c[i * PK_NB + j]);
    }
    for (int z = 0; z < PK_NA * PK_NB; z++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if PK_H
        coop_float16x16_acc f = coop_float16x16_acc(0.0f);
        coop_add(f, c[z]);
        coop_store(f, cs + int(sg) * 256, 16, 0);
#else
        coop_store(c[z], cs + int(sg) * 256, 16, 0);
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float t = 0.0f;
        for (int i = 0; i < 8; i++) t += cs[int(tid) + 128 * i];
        if (lane == 0u) out[int(tg) * 4 + int(sg)] = t;
    }
}
