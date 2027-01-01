#define NV_COOP 1
#define NV_HD 128
#define NV_QKN 0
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
    // y = the RMS norm of each token's x by w: a threadgroup of 128 a token.
    kernel void nv_rms(device const float4 *x [[buffer(0)]], device const float4 *w [[buffer(1)]], device half4 *y [[buffer(2)]],
        constant int &n [[buffer(3)]], constant int &epsb [[buffer(4)]], uint tid [[thread_position_in_threadgroup]],
        uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        threadgroup float sh[4];
        int n4 = n / 4;
        long o = long(g) * long(n4);
        float s = 0.0f;
        for (int i = int(tid); i < n4; i += 128) s += dot(x[o + i], x[o + i]);
        s = simd_sum(s);
        if (lane == 0u) sh[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k = rsqrt(((sh[0] + sh[1]) + (sh[2] + sh[3])) / float(n) + as_type<float>(epsb));
        for (int i = int(tid); i < n4; i += 128) y[o + i] = half4(x[o + i] * w[i] * k);
    }

    // mid = act(gate) up / 16 of each token, `n` numbers each: a thread four.
    kernel void nv_act(device const float4 *gu [[buffer(0)]], device half4 *mid [[buffer(1)]], constant int &n [[buffer(2)]],
        constant int &act [[buffer(3)]], uint i [[thread_position_in_grid]]) {
        int n4 = n / 4;
        long t = long(int(i) / n4);
        long c = long(int(i) % n4);
        float4 v = gu[t * long(2 * n4) + c];
        float4 e = gu[t * long(2 * n4) + c + long(n4)];
        float4 a = act == 0 ? v / (1.0f + exp(-v)) : 0.5f * v * (1.0f + tanh(0.79788456f * v * (1.0f + 0.044715f * v * v)));
        mid[i] = half4(a * e * 0.0625f);
    }

    // Each token's queries, normed, rotated and scaled, to qb, its keys and values to the caches: a SIMD group a head.
    kernel void nv_put(device const float *raw [[buffer(0)]], device half *qb [[buffer(1)]], device half *kc [[buffer(2)]],
        device half *vc [[buffer(3)]], device const float *rope [[buffer(4)]], device const float *qkn [[buffer(5)]],
        constant int &nh [[buffer(6)]], constant int &nkv [[buffer(7)]], constant int &pos0 [[buffer(8)]], constant int &scaleb [[buffer(9)]],
        constant int &epsb [[buffer(10)]], uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
        int t = int(g) / (nh + nkv);
        int h = int(g) % (nh + nkv);
        bool isk = h >= nh;
        int hf = NV_HD / 2;
        device const float *r = raw + long(t) * long((nh + 2 * nkv) * NV_HD) + long(h * NV_HD);
        float k = 1.0f;
    #if NV_QKN
        float s = 0.0f;
        for (int j = int(lane); j < NV_HD; j += 32) s = fma(r[j], r[j], s);
        k = rsqrt(simd_sum(s) / float(NV_HD) + as_type<float>(epsb));
    #endif
        device const float *cs = rope + long(pos0 + t) * NV_HD;
        float m = isk ? 1.0f : as_type<float>(scaleb);
        device half *o = isk ? kc + long(pos0 + t) * long(nkv * NV_HD) + long((h - nh) * NV_HD) : qb + long(t) * long(nh * NV_HD) + long(h * NV_HD);
        device half *v = vc + long(pos0 + t) * long(nkv * NV_HD) + long((h - nh) * NV_HD);
        for (int j = int(lane); j < hf; j += 32) {
            float a = r[j] * k;
            float b = r[j + hf] * k;
    #if NV_QKN
            a = a * qkn[isk ? j + NV_HD : j];
            b = b * qkn[isk ? j + NV_HD + hf : j + hf];
    #endif
            float c = cs[j];
            float z = cs[j + hf];
            o[j] = half((a * c - b * z) * m);
            o[j + hf] = half((b * c + a * z) * m);
            if (isk) {
                v[j] = half(r[j + nkv * NV_HD]);
                v[j + hf] = half(r[j + nkv * NV_HD + hf]);
            }
        }
    }

    // Attention of a strip of 32 tokens in a query head, a threadgroup of 128: one walk of the caches, 32 positions a step, the
    // next step's keys and values on their way while a step is made. The values are summed by exp(score - m), m a token's
    // largest score when it was last looked at: once a score is NV_RISE above, the sums so far are scaled down to the new m.
    #define NV_HS (NV_HD / 16)
    #define NV_NO (2 * NV_HS / 4)
    #define NV_RISE 6.0f
    #if NV_COOP
    #define NV_QS ks
    #else
    #define NV_QS qs
    #endif
    kernel void nv_att(device const half *qb [[buffer(0)]], device const half *kc [[buffer(1)]], device const half *vc [[buffer(2)]],
        device half *out [[buffer(3)]], constant int &nh [[buffer(4)]], constant int &nkv [[buffer(5)]], constant int &pos0 [[buffer(6)]],
        constant int &ntok [[buffer(7)]], uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    #if !NV_COOP
        threadgroup half qs[32 * NV_HD];
    #endif
        threadgroup half ks[32 * NV_HD];
        threadgroup half vs[32 * NV_HD];
        threadgroup half es[32 * 32];
        threadgroup float ss[32 * 32];
        threadgroup float tm[128];
        int h = int(g) % nh;
        int t0 = int(g) / nh * 32;
        int kh = h / (nh / nkv);
        uint w = uint(nkv * NV_HD);
        int nt = min(ntok - t0, 32);
        int last = pos0 + t0 + nt;
        int ti = int(tid);
        int tok = int(lane);
        int mine = pos0 + t0 + tok;
        // a thread's numbers of a step's positions: NV_HS times four, from NV_CO of position NV_RO on
    #if 128 % (NV_HD / 4) == 0
        int row = ti / (NV_HD / 4);
        int col = ti % (NV_HD / 4) * 4;
    #define NV_RO(i) (row + (i) * (512 / NV_HD))
    #define NV_CO(i) col
    #else
    #define NV_RO(i) ((ti + 128 * (i)) / (NV_HD / 4))
    #define NV_CO(i) ((ti + 128 * (i)) % (NV_HD / 4) * 4)
    #endif
        device const half *kb = kc + uint(kh * NV_HD);
        device const half *vb = vc + uint(kh * NV_HD);
        for (int i = 0; i < NV_HS; i++) {
            int t = NV_RO(i);
            half4 y = half4(float4(0.0f));
            if (t < nt) y = *(device const half4 *)(qb + (uint(t0 + t) * uint(nh * NV_HD) + uint(h * NV_HD + NV_CO(i))));
            nv_st4(NV_QS + (t * NV_HD + NV_CO(i)), y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int st = int(sg) / 2 * 16;
        int sp = int(sg) % 2 * 16;
        NV_LDA(qm, NV_HS)
        for (int k = 0; k < NV_HS; k++) NV_GETA(qm[k], NV_QS, st * NV_HD + 16 * k, NV_HD)
        float m = -1e30f;
        float sum = 0.0f;
        NV_ACCS(o, NV_NO)
        float fl[NV_NO * 8];
        for (int i = 0; i < NV_NO * 8; i++) fl[i] = 0.0f;
        half4 kn[NV_HS];
        half4 vn[NV_HS];
        for (int p0 = -32; p0 < last; p0 += 32) {
            if (p0 >= 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = 0; i < NV_HS; i++) {
                    nv_st4(ks + (NV_RO(i) * NV_HD + NV_CO(i)), kn[i]);
                    nv_st4(vs + (NV_RO(i) * NV_HD + NV_CO(i)), vn[i]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (p0 + 32 < last) {
                for (int i = 0; i < NV_HS; i++) {
                    uint a = uint(min(p0 + 32 + NV_RO(i), last - 1)) * w + uint(NV_CO(i));
                    kn[i] = *(device const half4 *)(kb + a);
                    vn[i] = *(device const half4 *)(vb + a);
                }
            }
            if (p0 < 0) continue;
            NV_ACCS(s, 1)
            for (int k = 0; k < NV_HS; k++) {
                NV_LDB(bm, 1)
                NV_GETB(bm[0], ks, sp * NV_HD + 16 * k, NV_HD, 1)
                NV_MUL(s, 0, qm[k], NV_QS, NV_HD, bm[0], ks, NV_HD, 1)
            }
            NV_PUT(s, 0, ss, st * 32 + sp, 32)
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // a thread has eight positions of the token of its lane
            float y[8];
            float n = -1e30f;
            for (int j = 0; j < 8; j++) {
                int p = int(sg) * 8 + j;
                y[j] = p0 + p <= mine && p0 + p < last ? ss[tok * 32 + p] : -1e30f;
                n = max(n, y[j]);
            }
            tm[ti] = n;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            n = max(max(tm[tok], tm[32 + tok]), max(tm[64 + tok], tm[96 + tok]));
            if (simd_max(n - m) > NV_RISE) {
                n = max(n, m);
                float f = exp(m - n);
                m = n;
                sum *= f;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) tm[tok] = f;
                for (int j = 0; j < NV_NO; j++) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    NV_PUT(o, j, ss, int(sg) * 256, 16)
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (int i = 0; i < 8; i++) {
                        int z = int(lane) + 32 * i;
                        fl[j * 8 + i] = (fl[j * 8 + i] + ss[int(sg) * 256 + z]) * tm[(int(sg) + 4 * j) / NV_HS * 16 + z / 16];
                    }
                }
                NV_ZERO(o, NV_NO)
            }
            for (int j = 0; j < 8; j++) {
                float e = exp(y[j] - m);
                sum += e;
                es[tok * 32 + int(sg) * 8 + j] = half(e);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int k = 0; k < 32; k += 16) {
                NV_LDA(am, 2)
                NV_LDB(bm, NV_NO)
                for (int i = 0; i < 2; i++) NV_GETA(am[i], es, 16 * i * 32 + k, 32)
                // sum n of the 2 NV_HS: tokens 16 (n / NV_HS) on by numbers 16 (n % NV_HS) on of the head
                for (int j = 0; j < NV_NO; j++) NV_GETB(bm[j], vs, k * NV_HD + (int(sg) + 4 * j) % NV_HS * 16, NV_HD, 0)
                for (int j = 0; j < NV_NO; j++) {
                    if ((int(sg) + 4 * j) / NV_HS == 0) {
                        NV_MUL(o, j, am[0], es, 32, bm[j], vs, NV_HD, 0)
                    } else {
                        NV_MUL(o, j, am[1], es, 32, bm[j], vs, NV_HD, 0)
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tm[ti] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = 1.0f / ((tm[tok] + tm[32 + tok]) + (tm[64 + tok] + tm[96 + tok]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) tm[tok] = sum;
        for (int j = 0; j < NV_NO; j++) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            NV_PUT(o, j, ss, int(sg) * 256, 16)
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int n = int(sg) + 4 * j;
            for (int i = 0; i < 8; i++) {
                int z = int(lane) + 32 * i;
                int t = n / NV_HS * 16 + z / 16;
                if (t < nt) out[uint(t0 + t) * uint(nh * NV_HD) + uint(h * NV_HD + n % NV_HS * 16 + z % 16)] = half((fl[j * 8 + i] + ss[int(sg) * 256 + z]) * tm[t]);
            }
        }
    }
