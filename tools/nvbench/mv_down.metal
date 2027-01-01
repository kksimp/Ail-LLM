#define NV_PP 0
#define NV_IN 0
#define NV_OUT 1
#define NV_F4 0
#define NV_F6 1
#define NV_F8 0
    #include <metal_stdlib>
    using namespace metal;
    static inline float nv_h(ushort u) { return float(as_type<half>(u)); }
    #define NV4(a, r) (r == 0 ? a.x : (r == 1 ? a.y : (r == 2 ? a.z : a.w)))
    // A weight's bits at the top of the mantissa under the exponent of 1 (`one`, a constant of the job: a literal would be
    // moved to a register again for every weight) are 1 + q / 16 (Q4_K), 1 + q / 64 (Q6_K) or 1 + q / 256 (Q8_0).
    #define NV_W(v, sh, mask, x) t = fma(as_type<float>(((v sh) & mask) | one), x, t);

    // A walk sums NV_NP groups of four rows, so that they share its reads of x: with NV_OUT 2 (NV_PAIR) one of each part, `po`
    // bytes apart; with NV_R8 two of one matrix, the second one `po` (0 or 1) groups on.
    #ifndef NV_PAIR
    #define NV_PAIR 0
    #endif
    #ifndef NV_R8
    #define NV_R8 0
    #endif
    #if NV_PAIR || NV_R8
    #define NV_NP 2
    #else
    #define NV_NP 1
    #endif
    #if NV_PAIR
    #define NV_PO(size, group) (uint(k) * (po / uint(size)))
    #else
    #define NV_PO(size, group) (uint(k) * po * (group))
    #endif
    #define NV_LANE uint po, device const uchar *wb, uint gr, uint ng, uint nh, device const float4 *x4, device const float4 *g4, uint one, uint lane, \
        thread float *p, thread float &ss
    #if NV_IN
    #define NV_NEXT(u) \
            if (u < nh) { \
                y0 = x4[u * 4u]; \
                y1 = x4[u * 4u + 1u]; \
                y2 = x4[u * 4u + 2u]; \
                y3 = x4[u * 4u + 3u]; \
                h0 = g4[u * 4u]; \
                h1 = g4[u * 4u + 1u]; \
                h2 = g4[u * 4u + 2u]; \
                h3 = g4[u * 4u + 3u]; \
            }
    #define NV_NORM \
            ss += (dot(x0, x0) + dot(x1, x1)) + (dot(x2, x2) + dot(x3, x3)); \
            x0 = x0 * h0; \
            x1 = x1 * h1; \
            x2 = x2 * h2; \
            x3 = x3 * h3;
    #elif NV_PP
    #define NV_NEXT(u)
    #define NV_NORM
    #else
    #define NV_NEXT(u) \
            if (u < nh) { \
                y0 = x4[u * 4u]; \
                y1 = x4[u * 4u + 1u]; \
                y2 = x4[u * 4u + 2u]; \
                y3 = x4[u * 4u + 3u]; \
            }
    #define NV_NORM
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
            float4 x0 = y0; \
            float4 x1 = y1; \
            float4 x2 = y2; \
            float4 x3 = y3;
    #endif
    // A unit's numbers, normed, and their sum. With NV_PRE those of the lane's next unit are on their way from memory
    // meanwhile (NV_NEXT, as its weights are), so that a walk of few units waits for memory once; NV_NORM is before it, since
    // it reads the norm's weights of this unit.
    #ifndef NV_PRE
    #define NV_PRE 1
    #endif
    #if NV_PRE
    #define NV_LATER(x) x
    #define NV_HERE(x)
    #else
    #define NV_LATER(x)
    #define NV_HERE(x) x
    #endif
    #define NV_Y \
        float4 y0; \
        float4 y1; \
        float4 y2; \
        float4 y3; \
        float4 h0; \
        float4 h1; \
        float4 h2; \
        float4 h3;
    #define NV_X(u) \
            NV_READ(u) \
            NV_NORM \
            NV_LATER(NV_NEXT((u + 32u))) \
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
        uint4 na[NV_NP];
        uint4 nb4[NV_NP];
        ushort4 nd[NV_NP];
        ushort4 nm[NV_NP];
        uint ns[NV_NP];
        uint nt[NV_NP];
        NV_Y
    #define NV_LOAD4(u) \
            if (u < nh) { \
                for (int k = 0; k < NV_NP; k++) { \
                    na[k] = wg[NV_PO(16, nh * 2u) + u * 2u]; \
                    nb4[k] = wg[NV_PO(16, nh * 2u) + u * 2u + 1u]; \
                    nd[k] = dg[NV_PO(8, nb * 2u) + (u >> 4) * 2u]; \
                    nm[k] = dg[NV_PO(8, nb * 2u) + (u >> 4) * 2u + 1u]; \
                    ns[k] = sg[NV_PO(4, nb * 8u) + (u >> 1)]; \
                    nt[k] = uint(tg[NV_PO(2, nb * 8u) + (u >> 1)]); \
                } \
            }
        NV_LATER(NV_LOAD4(lane))
        NV_LATER(NV_NEXT(lane))
        for (uint u = lane; u < nh; u += 32u) {
            NV_HERE(NV_LOAD4(u))
            NV_HERE(NV_NEXT(u))
            uint4 ca[NV_NP];
            uint4 cb[NV_NP];
            ushort4 cd[NV_NP];
            ushort4 cm[NV_NP];
            uint cs[NV_NP];
            uint ct[NV_NP];
            for (int k = 0; k < NV_NP; k++) {
                ca[k] = na[k];
                cb[k] = nb4[k];
                cd[k] = nd[k];
                cm[k] = nm[k];
                cs[k] = ns[k];
                ct[k] = nt[k];
            }
            NV_LATER(NV_LOAD4((u + 32u)))
            NV_X(u)
            float c16 = c * -0.0625f;
            for (int z = 0; z < 4 * NV_NP; z++) {
                int r = z % 4;
                uint4 a = ca[z / 4];
                uint4 b = cb[z / 4];
                ushort4 dh = cd[z / 4];
                ushort4 mh = cm[z / 4];
                uint s = cs[z / 4];
                uint m = (s >> 24) | (ct[z / 4] << 8);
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
                p[z] = fma(ds, t, fma(ms, c16, p[z]));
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
        uint4 na[NV_NP];
        uint4 nb[NV_NP];
        uint4 nc[NV_NP];
        uint ns[NV_NP];
        ushort4 nd[NV_NP];
        NV_Y
    #define NV_LOAD6(u) \
            if (u < nh) { \
                for (int k = 0; k < NV_NP; k++) { \
                    na[k] = wg[NV_PO(16, nh * 3u) + u * 3u]; \
                    nb[k] = wg[NV_PO(16, nh * 3u) + u * 3u + 1u]; \
                    nc[k] = wg[NV_PO(16, nh * 3u) + u * 3u + 2u]; \
                    ns[k] = sg[NV_PO(4, nh) + u]; \
                    nd[k] = dg[NV_PO(8, nh >> 4) + (u >> 4)]; \
                } \
            }
        NV_LATER(NV_LOAD6(lane))
        NV_LATER(NV_NEXT(lane))
        for (uint u = lane; u < nh; u += 32u) {
            NV_HERE(NV_LOAD6(u))
            NV_HERE(NV_NEXT(u))
            uint4 ca[NV_NP];
            uint4 cb[NV_NP];
            uint4 cc[NV_NP];
            uint cs[NV_NP];
            ushort4 cd[NV_NP];
            for (int k = 0; k < NV_NP; k++) {
                ca[k] = na[k];
                cb[k] = nb[k];
                cc[k] = nc[k];
                cs[k] = ns[k];
                cd[k] = nd[k];
            }
            NV_LATER(NV_LOAD6((u + 32u)))
            NV_X(u)
            c = c * -1.5f;
            for (int z = 0; z < 4 * NV_NP; z++) {
                int r = z % 4;
                uint4 a = ca[z / 4];
                uint4 b = cb[z / 4];
                uint4 d = cc[z / 4];
                uint s = cs[z / 4];
                ushort4 dh = cd[z / 4];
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
                p[z] = fma(nv_h(NV4(dh, r)) * float(si) * 64.0f, t, p[z]);
            }
        }
    }
    #endif

    #if NV_F8
    static inline void nv_lane8(NV_LANE) {
        device const uint *w = (device const uint *)wb;
        device const uint4 *wg = (device const uint4 *)w + long(gr * nh) * 4;
        device const ushort4 *dg = (device const ushort4 *)(w + long(ng * nh) * 16) + long(gr * (nh >> 1));
        uint4 nv[4 * NV_NP];
        ushort4 nd[NV_NP];
        NV_Y
    #define NV_LOAD8(u) \
            if (u < nh) { \
                for (int k = 0; k < NV_NP; k++) { \
                    for (int r = 0; r < 4; r++) nv[4 * k + r] = wg[NV_PO(16, nh * 4u) + u * 4u + uint(r)]; \
                    nd[k] = dg[NV_PO(8, nh >> 1) + (u >> 1)]; \
                } \
            }
        NV_LATER(NV_LOAD8(lane))
        NV_LATER(NV_NEXT(lane))
        for (uint u = lane; u < nh; u += 32u) {
            NV_HERE(NV_LOAD8(u))
            NV_HERE(NV_NEXT(u))
            ushort4 cd[NV_NP];
            uint4 cv[4 * NV_NP];
            for (int k = 0; k < NV_NP; k++) cd[k] = nd[k];
            for (int r = 0; r < 4 * NV_NP; r++) cv[r] = nv[r];
            NV_LATER(NV_LOAD8((u + 32u)))
            NV_X(u)
            c = c * -1.5f;
            for (int z = 0; z < 4 * NV_NP; z++) {
                int r = z % 4;
                ushort4 dh = cd[z / 4];
                uint4 v = cv[z];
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
                p[z] = fma(nv_h(NV4(dh, r)) * 256.0f, t, p[z]);
            }
        }
    }
    #endif

    static inline void nv_lanes(int fmt, NV_LANE) {
        for (int r = 0; r < 4 * NV_NP; r++) p[r] = 0.0f;
        ss = 0.0f;
    #if NV_F4
        if (fmt == 4) nv_lane4(po, wb, gr, ng, nh, x4, g4, one, lane, p, ss);
    #endif
    #if NV_F6
        if (fmt == 6) nv_lane6(po, wb, gr, ng, nh, x4, g4, one, lane, p, ss);
    #endif
    #if NV_F8
        if (fmt == 8) nv_lane8(po, wb, gr, ng, nh, x4, g4, one, lane, p, ss);
    #endif
    }

    #ifndef NV_MG
    #define NV_MG 4
    #endif
    // NV_MG SIMD groups a threadgroup. Up to three matrices stacked in w, each at byte `off` with `ng` groups of rows, its
    // numbers from `at` of out on; a SIMD group a group of four rows, or two of them (NV_R8). `bias` is added where hasb is not 0. With NV_OUT 2 part 1 has as many groups as part 0.
    kernel void nv_mv(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device const float *gw [[buffer(2)]],
        device const float *bias [[buffer(3)]], device float *out [[buffer(4)]], constant uint &cols [[buffer(5)]], constant uint &one [[buffer(6)]],
        constant int &epsb [[buffer(7)]], constant int &hasb [[buffer(8)]], constant int &act [[buffer(9)]],
        constant int &f0 [[buffer(10)]], constant uint &o0 [[buffer(11)]], constant uint &n0 [[buffer(12)]],
        constant int &f1 [[buffer(13)]], constant uint &o1 [[buffer(14)]], constant uint &n1 [[buffer(15)]],
        constant int &f2 [[buffer(16)]], constant uint &o2 [[buffer(17)]], constant uint &n2 [[buffer(18)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        uint gi = g * uint(NV_MG) + sg;
        device const float4 *x4 = (device const float4 *)x;
        device const float4 *g4 = (device const float4 *)gw;
        uint nh = cols / 16u;
        float p[4 * NV_NP];
        float ss;
    #if NV_PAIR
        if (gi >= n0) return;
        nv_lanes(f0, o1 - o0, w + long(o0), gi, n0, nh, x4, g4, one, lane, p, ss);
        thread float *q = p + 4;
    #elif NV_OUT == 2
        if (gi >= n0) return;
        nv_lanes(f0, 0u, w + long(o0), gi, n0, nh, x4, g4, one, lane, p, ss);
        float q[4];
        float s2;
        nv_lanes(f1, 0u, w + long(o1), gi, n1, nh, x4, g4, one, lane, q, s2);
    #else
        uint h0 = (n0 + uint(NV_NP - 1)) / uint(NV_NP);
        uint h1 = (n1 + uint(NV_NP - 1)) / uint(NV_NP);
        uint h2 = (n2 + uint(NV_NP - 1)) / uint(NV_NP);
        if (gi >= h0 + h1 + h2) return;
        int m = gi < h0 ? 0 : (gi < h0 + h1 ? 1 : 2);
        uint gr = (m == 0 ? gi : (m == 1 ? gi - h0 : gi - h0 - h1)) * uint(NV_NP);
        uint nm = m == 0 ? n0 : (m == 1 ? n1 : n2);
        uint two = gr + 1u < nm ? 1u : 0u;
        // the matrices' numbers are one after the other, each from a group of its own on
        gi = (m == 0 ? 0u : (m == 1 ? n0 : n0 + n1)) + gr;
        nv_lanes(m == 0 ? f0 : (m == 1 ? f1 : f2), two, w + long(m == 0 ? o0 : (m == 1 ? o1 : o2)), gr, nm, nh, x4, g4,
            one, lane, p, ss);
    #endif
        float k = 1.0f;
    #if NV_IN
        k = rsqrt(simd_sum(ss) / float(cols) + as_type<float>(epsb));
    #endif
        for (int r = 0; r < (NV_OUT == 2 ? 4 : 4 * NV_NP); r++) {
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
            if (lane == 0u && (r < 4 || two != 0u)) {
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
