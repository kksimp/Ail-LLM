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
            for (int k = 0; k < 16; k++) \
                c[(i) * 8 + z] += float(pa[a + zr * sa + k]) * float(pb[b + (t ? zc * sb + k : k * sb + zc)]); \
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

    // Attention of the tokens in a query head, a strip of 16 a SIMD group and NV_ASG groups of those a threadgroup: one walk of
    // the caches, NV_AK positions a step. While a step is made the next one's keys and values go to the other half of the
    // threadgroup's copy and those after them are on their way from memory: one barrier a step, and all else is a SIMD
    // group's own. The values are summed by exp(score - m), m a token's largest score when it was last looked at: once a
    // score is NV_RISE above, the sums so far are scaled down to the new m.
    #ifndef NV_ASG
    #define NV_ASG 2
    #endif
    #ifndef NV_AK
    #define NV_AK 16
    #endif
    #define NV_HS (NV_HD / 16)
    #define NV_AY (NV_AK / 2)
    #define NV_AR (NV_AK * NV_HD / 128 / NV_ASG)
    #define NV_AB (NV_AK * NV_HD)
    #define NV_RISE 6.0f
    #ifndef NV_AQ
    #define NV_AQ NV_COOP
    #endif
    kernel void nv_att(device const half *qb [[buffer(0)]], device const half *kc [[buffer(1)]], device const half *vc [[buffer(2)]],
        device half *out [[buffer(3)]], constant int &nh [[buffer(4)]], constant int &nkv [[buffer(5)]], constant int &pos0 [[buffer(6)]],
        constant int &ntok [[buffer(7)]], uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        // two halves of keys, then two of values
        threadgroup half kv[4 * NV_AB];
    #if NV_AQ
    #define NV_QS kv
    #else
        threadgroup half qs[16 * NV_ASG * NV_HD];
    #define NV_QS qs
    #endif
        threadgroup float ss[NV_ASG * 16 * NV_AK];
        threadgroup half es[NV_ASG * 16 * NV_AK];
        threadgroup float os[NV_ASG * 256];
        threadgroup float tf[NV_ASG * 16];
        int h = int(g) % nh;
        int t0 = int(g) / nh * (16 * NV_ASG);
        int kh = h / (nh / nkv);
        uint w = uint(nkv * NV_HD);
        int nt = min(ntok - t0, 16 * NV_ASG);
        int last = pos0 + t0 + nt;
        int ti = int(tid);
        int s0 = int(sg);
        int ln = int(lane);
        int tok = ln % 16;
        int mine = pos0 + t0 + s0 * 16 + tok;
        // a thread's numbers of a position: four from `col` on, of NV_AR rows, `rows` apart
        int row = ti / (NV_HD / 4);
        int col = ti % (NV_HD / 4) * 4;
        int rows = 32 * NV_ASG / (NV_HD / 4);
        device const half *kb = kc + uint(kh * NV_HD + col);
        device const half *vb = vc + uint(kh * NV_HD + col);
        for (int i = 0; i < NV_HD / 8; i++) {
            int t = row + i * rows;
            half4 y = half4(float4(0.0f));
            if (t < nt) y = *(device const half4 *)(qb + (uint(t0 + t) * uint(nh * NV_HD) + uint(h * NV_HD + col)));
            nv_st4(NV_QS + (t * NV_HD + col), y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int st = s0 * 16;
    #if NV_AQ
        NV_LDA(qm, NV_HS)
        for (int k = 0; k < NV_HS; k++) NV_GETA(qm[k], NV_QS, st * NV_HD + 16 * k, NV_HD)
    #endif
        threadgroup float *mo = os + s0 * 256;
        float m = -1e30f;
        float sum = 0.0f;
        bool fresh = true;
        NV_ACCS(o, NV_HS)
        half4 kn[NV_AR];
        half4 vn[NV_AR];
        for (int p0 = -2 * NV_AK; p0 < last; p0 += NV_AK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int odd = (p0 / NV_AK) & 1;
            int pa = p0 + NV_AK;
            if (pa >= 0 && pa < last) {
                int z = (1 - odd) * NV_AB + row * NV_HD + col;
                for (int i = 0; i < NV_AR; i++) {
                    nv_st4(kv + (z + i * rows * NV_HD), kn[i]);
                    nv_st4(kv + (2 * NV_AB + z + i * rows * NV_HD), vn[i]);
                }
            }
            int pb = pa + NV_AK;
            if (pb < last) {
                for (int i = 0; i < NV_AR; i++) {
                    uint a = uint(min(pb + row + i * rows, last - 1)) * w;
                    kn[i] = *(device const half4 *)(kb + a);
                    vn[i] = *(device const half4 *)(vb + a);
                }
            }
            if (p0 < 0) continue;
            int kz = odd * NV_AB;
            int vz = (2 + odd) * NV_AB;
            for (int c = 0; c < NV_AK; c += 16) {
                NV_ACCS(s, 1)
                for (int k = 0; k < NV_HS; k++) {
                    NV_LDB(bm, 1)
                    NV_GETB(bm[0], kv, kz + c * NV_HD + 16 * k, NV_HD, 1)
    #if NV_AQ
                    NV_MUL(s, 0, qm[k], NV_QS, NV_HD, bm[0], kv, NV_HD, 1)
    #else
                    NV_LDA(am, 1)
                    NV_GETA(am[0], NV_QS, st * NV_HD + 16 * k, NV_HD)
                    NV_MUL(s, 0, am[0], NV_QS, NV_HD, bm[0], kv, NV_HD, 1)
    #endif
                }
                NV_PUT(s, 0, ss, st * NV_AK + c, NV_AK)
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            // a lane has half a step's positions of one token, and its partner the others
            float y[NV_AY];
            float n = -1e30f;
            int yo = (st + tok) * NV_AK + ln / 16 * NV_AY;
            int yp = p0 + ln / 16 * NV_AY;
            for (int j = 0; j < NV_AY; j++) {
                y[j] = yp + j <= mine && yp + j < last ? ss[yo + j] : -1e30f;
                n = max(n, y[j]);
            }
            n = max(n, simd_shuffle_xor(n, 16u));
            if (simd_max(n - m) > NV_RISE) {
                n = max(n, m);
                float f = exp(m - n);
                m = n;
                sum *= f;
                if (!fresh) {
                    if (ln < 16) tf[st + tok] = f;
                    for (int j = 0; j < NV_HS; j++) {
                        NV_PUT(o, j, mo, 0, 16)
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        for (int i = 0; i < 8; i++) mo[ln + 32 * i] *= tf[st + (ln + 32 * i) / 16];
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        NV_GETC(o, j, mo, 0, 16)
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                fresh = false;
            }
            for (int j = 0; j < NV_AY; j++) {
                float e = exp(y[j] - m);
                sum += e;
                es[yo + j] = half(e);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int c = 0; c < NV_AK; c += 16) {
                NV_LDA(am, 1)
                NV_GETA(am[0], es, st * NV_AK + c, NV_AK)
                for (int j = 0; j < NV_HS; j++) {
                    NV_LDB(bm, 1)
                    NV_GETB(bm[0], kv, vz + c * NV_HD + 16 * j, NV_HD, 0)
                    NV_MUL(o, j, am[0], es, NV_AK, bm[0], kv, NV_HD, 0)
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        sum = 1.0f / (sum + simd_shuffle_xor(sum, 16u));
        if (ln < 16) tf[st + tok] = sum;
        for (int j = 0; j < NV_HS; j++) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            NV_PUT(o, j, mo, 0, 16)
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = 0; i < 8; i++) {
                int z = ln + 32 * i;
                int t = st + z / 16;
                if (t < nt) out[uint(t0 + t) * uint(nh * NV_HD) + uint(h * NV_HD + 16 * j + z % 16)] = half(mo[z] * tf[t]);
            }
        }
    }
