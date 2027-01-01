#define NV_PP 0
#define NV_IN 1
#define NV_OUT 0
#define NV_F4 1
#define NV_F6 0
#define NV_F8 0
    #include <metal_stdlib>
    using namespace metal;
    static inline float nv_h(ushort u) { return float(as_type<half>(u)); }
    #define NV4(a, r) (r == 0 ? a.x : (r == 1 ? a.y : (r == 2 ? a.z : a.w)))
    // A weight's bits at the top of the mantissa under the exponent of 1 (`one`, a constant of the job: a literal would be
    // moved to a register again for every weight) are 1 + q / 16 (Q4_K), 1 + q / 64 (Q6_K) or 1 + q / 256 (Q8_0).
    #define NV_W(v, sh, mask, x) t = fma(as_type<float>(((v sh) & mask) | one), x, t);

    #define NV_LANE device const uchar *wb, uint gr, uint ng, uint nh, device const float4 *x4, device const float4 *g4, uint one, uint lane, \
        thread float *p, thread float &ss
    #if NV_IN
    #define NV_NORM(i) \
            ss += (dot(x0, x0) + dot(x1, x1)) + (dot(x2, x2) + dot(x3, x3)); \
            x0 = x0 * g4[i]; \
            x1 = x1 * g4[i + 1u]; \
            x2 = x2 * g4[i + 2u]; \
            x3 = x3 * g4[i + 3u];
    #else
    #define NV_NORM(i)
    #endif
    #if NV_PP
    // x is the attention's NV_PP parts of each head of NV_PU units: sums by exp(score - m), then each part's m and weights' sum
    #define NV_READ(u) \
            device const float2 *mt = (device const float2 *)(x4 + uint(NV_PP) * nh * 4u) + u / uint(NV_PU); \
            uint hs = nh / uint(NV_PU); \
            float2 pm[NV_PP]; \
            float top = -1e30f; \
            for (int z = 0; z < NV_PP; z++) { \
                pm[z] = mt[uint(z) * hs]; \
                top = max(top, pm[z].x); \
            } \
            float all = 0.0f; \
            float4 x0 = float4(0.0f); \
            float4 x1 = float4(0.0f); \
            float4 x2 = float4(0.0f); \
            float4 x3 = float4(0.0f); \
            for (int z = 0; z < NV_PP; z++) { \
                float f = exp(pm[z].x - top); \
                uint at = uint(z) * nh * 4u + u * 4u; \
                all += pm[z].y * f; \
                x0 += x4[at] * f; \
                x1 += x4[at + 1u] * f; \
                x2 += x4[at + 2u] * f; \
                x3 += x4[at + 3u] * f; \
            } \
            all = 1.0f / all; \
            x0 = x0 * all; \
            x1 = x1 * all; \
            x2 = x2 * all; \
            x3 = x3 * all;
    #else
    #define NV_READ(u) \
            float4 x0 = x4[u * 4u]; \
            float4 x1 = x4[u * 4u + 1u]; \
            float4 x2 = x4[u * 4u + 2u]; \
            float4 x3 = x4[u * 4u + 3u];
    #endif
    #define NV_X(u) \
            NV_READ(u) \
            NV_NORM(u * 4u) \
            float4 c4 = (x0 + x1) + (x2 + x3); \
            float c = (c4.x + c4.y) + (c4.z + c4.w);

    // A lane's part of the sums of the four rows of group gr: every 32nd unit from `lane` on.
    #if NV_F4
    static inline void nv_lane4(NV_LANE) {
        device const uint *w = (device const uint *)wb;
        uint nb = nh >> 4;
        device const uint4 *wg = (device const uint4 *)w + long(gr * nh) * 2;
        device const ushort4 *dg = (device const ushort4 *)(w + long(ng * nh) * 8) + long(gr * nb) * 2;
        device const uint *sg = w + long(ng * nh) * 8 + long(ng * nb) * 4 + long(gr * nb) * 8;
        device const ushort *tg = (device const ushort *)(w + long(ng * nh) * 8 + long(ng * nb) * 12) + long(gr * nb) * 8;
        for (uint u = lane; u < nh; u += 32u) {
            uint4 a = wg[u * 2u];
            uint4 b = wg[u * 2u + 1u];
            ushort4 dh = dg[(u >> 4) * 2u];
            ushort4 mh = dg[(u >> 4) * 2u + 1u];
            uint s = sg[u >> 1];
            uint m = (s >> 24) | (uint(tg[u >> 1]) << 8);
            NV_X(u)
            float c16 = c * -0.0625f;
            for (int r = 0; r < 4; r++) {
                uint v0 = r == 0 ? a.x : (r == 1 ? a.z : (r == 2 ? b.x : b.z));
                uint v1 = r == 0 ? a.y : (r == 1 ? a.w : (r == 2 ? b.y : b.w));
                float t = -c;
                NV_W(v0, << 19, 0x780000u, x0.x)
                NV_W(v0, << 15, 0x780000u, x0.y)
                NV_W(v0, << 11, 0x780000u, x0.z)
                NV_W(v0, << 7, 0x780000u, x0.w)
                NV_W(v0, << 3, 0x780000u, x1.x)
                NV_W(v0, >> 1, 0x780000u, x1.y)
                NV_W(v0, >> 5, 0x780000u, x1.z)
                NV_W(v0, >> 9, 0x780000u, x1.w)
                NV_W(v1, << 19, 0x780000u, x2.x)
                NV_W(v1, << 15, 0x780000u, x2.y)
                NV_W(v1, << 11, 0x780000u, x2.z)
                NV_W(v1, << 7, 0x780000u, x2.w)
                NV_W(v1, << 3, 0x780000u, x3.x)
                NV_W(v1, >> 1, 0x780000u, x3.y)
                NV_W(v1, >> 5, 0x780000u, x3.z)
                NV_W(v1, >> 9, 0x780000u, x3.w)
                float ds = nv_h(NV4(dh, r)) * float((s >> uint(6 * r)) & 63u) * 16.0f;
                float ms = nv_h(NV4(mh, r)) * float((m >> uint(6 * r)) & 63u) * 16.0f;
                p[r] = fma(ds, t, fma(ms, c16, p[r]));
            }
        }
    }
    #endif

    #if NV_F6
    static inline void nv_lane6(NV_LANE) {
        device const uint *w = (device const uint *)wb;
        device const uint4 *wg = (device const uint4 *)w + long(gr * nh) * 3;
        device const uint *sg = w + long(ng * nh) * 12 + long(gr * nh);
        device const ushort4 *dg = (device const ushort4 *)(w + long(ng * nh) * 13) + long(gr * (nh >> 4));
        for (uint u = lane; u < nh; u += 32u) {
            uint4 a = wg[u * 3u];
            uint4 b = wg[u * 3u + 1u];
            uint4 d = wg[u * 3u + 2u];
            uint s = sg[u];
            ushort4 dh = dg[u >> 4];
            NV_X(u)
            c = c * -1.5f;
            for (int r = 0; r < 4; r++) {
                uint v0 = r == 0 ? a.x : (r == 1 ? a.w : (r == 2 ? b.z : d.y));
                uint v1 = r == 0 ? a.y : (r == 1 ? b.x : (r == 2 ? b.w : d.z));
                uint v2 = r == 0 ? a.z : (r == 1 ? b.y : (r == 2 ? d.x : d.w));
                float t = c;
                NV_W(v0, << 17, 0x7E0000u, x0.x)
                NV_W(v0, << 11, 0x7E0000u, x0.y)
                NV_W(v0, << 5, 0x7E0000u, x0.z)
                NV_W(v0, >> 1, 0x7E0000u, x0.w)
                NV_W(v0, >> 7, 0x7E0000u, x1.x)
                NV_W(v1, << 17, 0x7E0000u, x1.y)
                NV_W(v1, << 11, 0x7E0000u, x1.z)
                NV_W(v1, << 5, 0x7E0000u, x1.w)
                NV_W(v1, >> 1, 0x7E0000u, x2.x)
                NV_W(v1, >> 7, 0x7E0000u, x2.y)
                NV_W(v2, << 17, 0x7E0000u, x2.z)
                NV_W(v2, << 11, 0x7E0000u, x2.w)
                NV_W(v2, << 5, 0x7E0000u, x3.x)
                NV_W(v2, >> 1, 0x7E0000u, x3.y)
                NV_W(v2, >> 7, 0x7E0000u, x3.z)
                float f = as_type<float>((((v0 >> 13) & 0x60000u) | one) | ((v1 >> 11) & 0x180000u) | ((v2 >> 9) & 0x600000u));
                t = fma(f, x3.w, t);
                int si = int(s << (24u - 8u * uint(r))) >> 24;
                p[r] = fma(nv_h(NV4(dh, r)) * float(si) * 64.0f, t, p[r]);
            }
        }
    }
    #endif

    #if NV_F8
    static inline void nv_lane8(NV_LANE) {
        device const uint *w = (device const uint *)wb;
        device const uint4 *wg = (device const uint4 *)w + long(gr * nh) * 4;
        device const ushort4 *dg = (device const ushort4 *)(w + long(ng * nh) * 16) + long(gr * (nh >> 1));
        for (uint u = lane; u < nh; u += 32u) {
            ushort4 dh = dg[u >> 1];
            NV_X(u)
            c = c * -1.5f;
            for (int r = 0; r < 4; r++) {
                uint4 v = wg[u * 4u + uint(r)];
                float t = c;
                NV_W(v.x, << 15, 0x7F8000u, x0.x)
                NV_W(v.x, << 7, 0x7F8000u, x0.y)
                NV_W(v.x, >> 1, 0x7F8000u, x0.z)
                NV_W(v.x, >> 9, 0x7F8000u, x0.w)
                NV_W(v.y, << 15, 0x7F8000u, x1.x)
                NV_W(v.y, << 7, 0x7F8000u, x1.y)
                NV_W(v.y, >> 1, 0x7F8000u, x1.z)
                NV_W(v.y, >> 9, 0x7F8000u, x1.w)
                NV_W(v.z, << 15, 0x7F8000u, x2.x)
                NV_W(v.z, << 7, 0x7F8000u, x2.y)
                NV_W(v.z, >> 1, 0x7F8000u, x2.z)
                NV_W(v.z, >> 9, 0x7F8000u, x2.w)
                NV_W(v.w, << 15, 0x7F8000u, x3.x)
                NV_W(v.w, << 7, 0x7F8000u, x3.y)
                NV_W(v.w, >> 1, 0x7F8000u, x3.z)
                NV_W(v.w, >> 9, 0x7F8000u, x3.w)
                p[r] = fma(nv_h(NV4(dh, r)) * 256.0f, t, p[r]);
            }
        }
    }
    #endif

    static inline void nv_lanes(int fmt, NV_LANE) {
        for (int r = 0; r < 4; r++) p[r] = 0.0f;
        ss = 0.0f;
    #if NV_F4
        if (fmt == 4) nv_lane4(wb, gr, ng, nh, x4, g4, one, lane, p, ss);
    #endif
    #if NV_F6
        if (fmt == 6) nv_lane6(wb, gr, ng, nh, x4, g4, one, lane, p, ss);
    #endif
    #if NV_F8
        if (fmt == 8) nv_lane8(wb, gr, ng, nh, x4, g4, one, lane, p, ss);
    #endif
    }

    // Up to three matrices stacked in w, each at byte `off` with `ng` groups of rows, its numbers from `at` of out on; a SIMD
    // group a group of four rows. `bias` is added where hasb is not 0. With NV_OUT 2 part 1 has as many groups as part 0.
    kernel void nv_mv(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device const float *gw [[buffer(2)]],
        device const float *bias [[buffer(3)]], device float *out [[buffer(4)]], constant uint &cols [[buffer(5)]], constant uint &one [[buffer(6)]],
        constant int &epsb [[buffer(7)]], constant int &hasb [[buffer(8)]], constant int &act [[buffer(9)]],
        constant int &f0 [[buffer(10)]], constant uint &o0 [[buffer(11)]], constant uint &n0 [[buffer(12)]],
        constant int &f1 [[buffer(13)]], constant uint &o1 [[buffer(14)]], constant uint &n1 [[buffer(15)]],
        constant int &f2 [[buffer(16)]], constant uint &o2 [[buffer(17)]], constant uint &n2 [[buffer(18)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        uint gi = g * 4u + sg;
        device const float4 *x4 = (device const float4 *)x;
        device const float4 *g4 = (device const float4 *)gw;
        uint nh = cols / 16u;
        float p[4];
        float ss;
    #if NV_OUT == 2
        if (gi >= n0) return;
        nv_lanes(f0, w + long(o0), gi, n0, nh, x4, g4, one, lane, p, ss);
        float q[4];
        float s2;
        nv_lanes(f1, w + long(o1), gi, n1, nh, x4, g4, one, lane, q, s2);
    #else
        if (gi >= n0 + n1 + n2) return;
        int m = gi < n0 ? 0 : (gi < n0 + n1 ? 1 : 2);
        uint gr = m == 0 ? gi : (m == 1 ? gi - n0 : gi - n0 - n1);
        nv_lanes(m == 0 ? f0 : (m == 1 ? f1 : f2), w + long(m == 0 ? o0 : (m == 1 ? o1 : o2)), gr, m == 0 ? n0 : (m == 1 ? n1 : n2), nh, x4, g4,
            one, lane, p, ss);
    #endif
        float k = 1.0f;
    #if NV_IN
        k = rsqrt(simd_sum(ss) / float(cols) + as_type<float>(epsb));
    #endif
        for (int r = 0; r < 4; r++) {
            float v = simd_sum(p[r]) * k;
            uint at = gi * 4u + uint(r);
    #if NV_OUT == 2
            float e = simd_sum(q[r]) * k;
            if (lane == 0u) {
                if (hasb != 0) {
                    v += bias[at];
                    e += bias[n0 * 4u + at];
                }
                float a = act == 0 ? v / (1.0f + exp(-v)) : 0.5f * v * (1.0f + tanh(0.79788456f * v * (1.0f + 0.044715f * v * v)));
                out[at] = a * e;
            }
    #else
            if (lane == 0u) {
                if (hasb != 0) v += bias[at];
    #if NV_OUT == 1
                out[at] = out[at] + v;
    #else
                out[at] = v;
    #endif
            }
    #endif
        }
    }
