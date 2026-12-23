// Four Q6_K rows a group into planes: 24 words, 8 scales a chunk of 32 weights; 4 block scales a block.
kernel void nq6_pack(device const uchar *q [[buffer(0)]], device uint *w [[buffer(1)]], constant uint &nb [[buffer(2)]],
    constant uint &grows [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    uint nc = nb * 8u;
    uint gr = i / nc; uint u = i % nc;
    uint b = u >> 3; uint n = (u >> 2) & 1u; uint k = u & 3u;
    device uint *W = w + long(gr * nc + u) * 24;
    device uint *S = w + long(grows * nc) * 24 + long(gr * nc + u) * 2;
    device uint *D = w + long(grows * nc) * 26 + long(gr * nb + b) * 2;
    uint sc[2]; sc[0] = 0u; sc[1] = 0u;
    uint dd[2]; dd[0] = 0u; dd[1] = 0u;
    for (uint r = 0; r < 4u; r++) {
        device const uchar *bp = q + long(gr * 4u + r) * long(nb * 210u) + long(b) * 210;
        uint v[6]; for (int t = 0; t < 6; t++) v[t] = 0u;
        for (uint l = 0; l < 32u; l++) {
            uint lo = (uint(bp[64u * n + 32u * (k & 1u) + l]) >> (4u * (k >> 1))) & 15u;
            uint hi = (uint(bp[128u + 32u * n + l]) >> (2u * k)) & 3u;
            uint z = lo | (hi << 4);
            uint h = l >> 4; uint m = l & 15u;
            if (m < 15u) v[3u * h + m / 5u] |= z << (6u * (m % 5u));
            else { v[3u * h] |= (z & 3u) << 30; v[3u * h + 1u] |= ((z >> 2) & 3u) << 30; v[3u * h + 2u] |= (z >> 4) << 30; }
        }
        for (uint t = 0; t < 4u; t++) W[4u * r + t] = v[t];
        W[16u + 2u * r] = v[4]; W[17u + 2u * r] = v[5];
        for (uint h = 0; h < 2u; h++) sc[r >> 1] |= uint(bp[192u + 8u * n + 2u * k + h]) << (8u * (2u * (r & 1u) + h));
        dd[r >> 1] |= (uint(bp[208]) | (uint(bp[209]) << 8)) << (16u * (r & 1u));
    }
    S[0] = sc[0]; S[1] = sc[1];
    if ((u & 7u) == 0u) { D[0] = dd[0]; D[1] = dd[1]; }
}
// reads every word: the card's read speed
kernel void nq6_read(device const uint4 *w [[buffer(0)]], device uint *out [[buffer(1)]], constant uint &n [[buffer(2)]],
    uint t [[thread_position_in_grid]]) {
    uint4 s = uint4(0u); for (uint i = t; i < n; i += 65536u) s += w[i];
    out[t] = s.x + s.y + s.z + s.w;
}

#define M6 0x7E0000u
static inline float nv_h(ushort u) { return float(as_type<half>(u)); }
// Four rows of repacked Q6_K (see nq_pack) by two interleaved streams, a SIMD group the four rows
kernel void nq6_p(device const uchar *w [[buffer(0)]], device const float4 *x [[buffer(1)]], device float *out [[buffer(2)]],
    constant uint &nb [[buffer(3)]], constant uint &g0 [[buffer(4)]], constant uint &ng [[buffer(5)]], constant uint &grows [[buffer(6)]], constant uint &one [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    uint gi = g * 4u + sg;
    if (gi >= ng) return;
    uint nc = nb * 8u;
    uint gr = g0 + gi;
    device const uint4 *W = (device const uint4 *)w + long(gr * nc) * 6;
    device const uint2 *S = (device const uint2 *)w + long(grows * nc) * 12 + long(gr * nc);
    device const ushort4 *D = (device const ushort4 *)w + long(grows * nc) * 13 + long(gr * nb);
    float pa[4]; float pb[4];
    for (int r = 0; r < 4; r++) { pa[r] = 0.0f; pb[r] = 0.0f; }
    for (uint u = lane; u < nc; u += 32u) {
        device const uint4 *Wu = W + u * 6u;
        uint4 a0 = Wu[0]; uint4 a1 = Wu[1]; uint4 a2 = Wu[2]; uint4 a3 = Wu[3]; uint4 b0 = Wu[4]; uint4 b1 = Wu[5];
        uint2 s = S[u];
        ushort4 dh = D[u >> 3];
        float d[4]; d[0] = nv_h(dh.x); d[1] = nv_h(dh.y); d[2] = nv_h(dh.z); d[3] = nv_h(dh.w);
        device const float4 *xu = x + u * 16u;
        for (int h = 0; h < 2; h++) {
            float4 x0 = xu[8 * h]; float4 x1 = xu[8 * h + 1]; float4 x2 = xu[8 * h + 2]; float4 x3 = xu[8 * h + 3];
            float4 x4 = xu[8 * h + 4]; float4 x5 = xu[8 * h + 5]; float4 x6 = xu[8 * h + 6]; float4 x7 = xu[8 * h + 7];
            float4 c4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            float ca = (c4.x + c4.z) * -1.5f; float cb = (c4.y + c4.w) * -1.5f;
            for (int r = 0; r < 4; r++) {
                uint4 a = r == 0 ? a0 : (r == 1 ? a1 : (r == 2 ? a2 : a3));
                uint bx = r == 0 ? b0.x : (r == 1 ? b0.z : (r == 2 ? b1.x : b1.z)); uint by = r == 0 ? b0.y : (r == 1 ? b0.w : (r == 2 ? b1.y : b1.w));
                uint v0 = h == 0 ? a.x : a.w; uint v1 = h == 0 ? a.y : bx; uint v2 = h == 0 ? a.z : by;
                float ta = ca; float tb = cb;
                #define T(v, sh, xa, xb) { float f = as_type<float>(((v sh) & M6) | one); ta = fma(f, xa, ta); tb = fma(f, xb, tb); }
                T(v0, << 17, x0.x, x0.y) T(v0, << 11, x0.z, x0.w) T(v0, << 5, x1.x, x1.y) T(v0, >> 1, x1.z, x1.w) T(v0, >> 7, x2.x, x2.y)
                T(v1, << 17, x2.z, x2.w) T(v1, << 11, x3.x, x3.y) T(v1, << 5, x3.z, x3.w) T(v1, >> 1, x4.x, x4.y) T(v1, >> 7, x4.z, x4.w)
                T(v2, << 17, x5.x, x5.y) T(v2, << 11, x5.z, x5.w) T(v2, << 5, x6.x, x6.y) T(v2, >> 1, x6.z, x6.w) T(v2, >> 7, x7.x, x7.y)
                float f = as_type<float>((((v0 >> 13) & 0x60000u) | one) | ((v1 >> 11) & 0x180000u) | ((v2 >> 9) & 0x600000u));
                ta = fma(f, x7.z, ta); tb = fma(f, x7.w, tb);
                uint sw = r < 2 ? s.x : s.y;
                int si = int(sw << uint(24 - 8 * (2 * (r & 1) + h))) >> 24;
                float ds = d[r] * float(si);
                pa[r] = fma(ds, ta, pa[r]); pb[r] = fma(ds, tb, pb[r]);
            }
        }
    }
    for (int r = 0; r < 4; r++) {
        float va = simd_sum(pa[r]) * 64.0f; float vb = simd_sum(pb[r]) * 64.0f;
        if (lane == 0u) { out[gi * 4u + uint(r)] = va; out[ng * 4u + gi * 4u + uint(r)] = vb; }
    }
}
    #ifdef __METAL_VERSION__
    #include <metal_stdlib>
    using namespace metal;
    #endif

    static inline float g3_h(ushort u) { return float(as_type<half>(u)); }

    // Byte `i` of `w` as unsigned and as signed.
    static inline uint g3_u8(device const uchar *w, long i) { return uint(w[i]); }
    static inline int g3_i8(device const uchar *w, long i) { int v = int(w[i]); return v >= 128 ? v - 256 : v; }
    static inline ushort g3_u16(device const uchar *w, long i) { return ushort(uint(w[i]) | (uint(w[i + 1]) << 8)); }

    kernel void g3_rms(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]], device float *out [[buffer(2)]],
        constant int &n [[buffer(3)]], constant int &epsb [[buffer(4)]],
        uint t [[thread_position_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        threadgroup float sh[256];
        x += long(g) * long(n);
        out += long(g) * long(n);
        float s = 0.0f;
        for (int i = int(t); i < n; i += 256) { float v = x[i]; s += v * v; }
        sh[t] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 128; k > 0; k >>= 1) {
            if (t < k) sh[t] += sh[t + k];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float r = rsqrt(sh[0] / float(n) + as_type<float>(epsb));
        for (int i = int(t); i < n; i += 256) out[i] = x[i] * r * w[i];
    }

    // The 8 weights of piece c (8 consecutive columns) of a row starting at byte `rb` of `w`, in format `fmt`
    // (2 Q8_0, 3 Q6_K, 4 Q4_K, 8 F16, 9 F32; ggml's block layouts), into `o`. Blocks are read two bytes at a time
    // (every block starts on an even byte).
    static inline void g3_piece(device const uchar *w, long rb, int fmt, int c, thread float *o) {
        if (fmt == 2) {
            long b = rb + long(c / 4) * 34;
            device const ushort *u = (device const ushort *)(w + b);
            float d = float(as_type<half>(u[0]));
            int q = c % 4;
            for (int i = 0; i < 4; i++) {
                uint v = uint(u[1 + 4 * q + i]);
                o[2 * i] = d * float(int(v & 255u) >= 128 ? int(v & 255u) - 256 : int(v & 255u));
                o[2 * i + 1] = d * float(int(v >> 8) >= 128 ? int(v >> 8) - 256 : int(v >> 8));
            }
        } else if (fmt == 3) {
            long b = rb + long(c / 32) * 210;
            int cc = (c / 4) % 8;
            int n = cc / 4;
            int k = cc % 4;
            int l0 = 8 * (c % 4);
            float d = g3_h(g3_u16(w, b + 208));
            float sc = float(g3_i8(w, b + 192 + 8 * n + l0 / 16 + 2 * k));
            float ds = d * sc;
            device const ushort *ql = (device const ushort *)(w + b + 64 * n + l0 + ((k & 1) != 0 ? 32 : 0));
            device const ushort *qh = (device const ushort *)(w + b + 128 + 32 * n + l0);
            for (int i = 0; i < 4; i++) {
                uint a = uint(ql[i]);
                uint h = uint(qh[i]);
                for (int e = 0; e < 2; e++) {
                    uint qlb = (a >> (8 * e)) & 255u;
                    uint lo = (k < 2) ? (qlb & 15u) : (qlb >> 4);
                    uint hi = (((h >> (8 * e)) & 255u) >> uint(2 * k)) & 3u;
                    o[2 * i + e] = ds * float(int(lo | (hi << 4)) - 32);
                }
            }
        } else if (fmt == 4) {
            long b = rb + long(c / 32) * 144;
            int j = (c / 4) % 8;
            int l0 = 8 * (c % 4);
            float d = g3_h(g3_u16(w, b));
            float dm = g3_h(g3_u16(w, b + 2));
            long s = b + 4;
            uint sc;
            uint mn;
            if (j < 4) {
                sc = g3_u8(w, s + j) & 63u;
                mn = g3_u8(w, s + j + 4) & 63u;
            } else {
                sc = (g3_u8(w, s + j + 4) & 15u) | ((g3_u8(w, s + j - 4) >> 6) << 4);
                mn = (g3_u8(w, s + j + 4) >> 4) | ((g3_u8(w, s + j) >> 6) << 4);
            }
            float a = d * float(sc);
            float m = dm * float(mn);
            device const ushort *qs = (device const ushort *)(w + b + 16 + long(j / 2) * 32 + l0);
            for (int i = 0; i < 4; i++) {
                uint v = uint(qs[i]);
                for (int e = 0; e < 2; e++) {
                    uint by = (v >> (8 * e)) & 255u;
                    uint nib = (j % 2 == 0) ? (by & 15u) : (by >> 4);
                    o[2 * i + e] = a * float(nib) - m;
                }
            }
        } else if (fmt == 8) {
            device const ushort *u = (device const ushort *)(w + rb + long(c) * 16);
            for (int i = 0; i < 8; i++) o[i] = float(as_type<half>(u[i]));
        } else {
            device const ushort *u = (device const ushort *)(w + rb + long(c) * 32);
            for (int i = 0; i < 8; i++) o[i] = as_type<float>(uint(u[2 * i]) | (uint(u[2 * i + 1]) << 16));
        }
    }

    // Q6_K item i of a row (16 items a block of 256): the four bytes l0..l0+3 of one half's low quants at l and l + 32
    // and its high bits give 16 weights, 4 at each of the columns 128 n + 32 k + l (k = 0..3), scales applied, into
    // `o[k]` (a float4 each); the first column of `o[0]` comes back. ggml's layout, as `g3_piece` reads it.
    static inline int g3_q6_item(device const uchar *w, long rb, int i, thread float4 *o) {
        long b = rb + long(i / 16) * 210;
        int n = (i % 16) / 8;
        int l0 = 4 * (i % 8);
        float d = g3_h(g3_u16(w, b + 208));
        long ql = b + 64 * n + l0;
        long qh = b + 128 + 32 * n + l0;
        long sc = b + 192 + 8 * n + l0 / 16;
        float s0 = d * float(g3_i8(w, sc));
        float s1 = d * float(g3_i8(w, sc + 2));
        float s2 = d * float(g3_i8(w, sc + 4));
        float s3 = d * float(g3_i8(w, sc + 6));
        float a[4];
        float bq[4];
        float c[4];
        float e[4];
        for (int j = 0; j < 4; j++) {
            uint lo = g3_u8(w, ql + j);
            uint hi = g3_u8(w, ql + 32 + j);
            uint h = g3_u8(w, qh + j);
            a[j] = float(int((lo & 15u) | ((h & 3u) << 4)) - 32);
            bq[j] = float(int((hi & 15u) | (((h >> 2) & 3u) << 4)) - 32);
            c[j] = float(int((lo >> 4) | (((h >> 4) & 3u) << 4)) - 32);
            e[j] = float(int((hi >> 4) | ((h >> 6) << 4)) - 32);
        }
        o[0] = s0 * float4(a[0], a[1], a[2], a[3]);
        o[1] = s1 * float4(bq[0], bq[1], bq[2], bq[3]);
        o[2] = s2 * float4(c[0], c[1], c[2], c[3]);
        o[3] = s3 * float4(e[0], e[1], e[2], e[3]);
        return (i / 16) * 256 + 128 * n + l0;
    }

    // Each query and key head RMS-normed (qn, kn) and rotated (NeoX halves, the whole head), the key and value written to
    // the token's stream's caches at its position (tp: stream, position a token). A threadgroup of hd a head.
    kernel void g3_prep(device const float *qb [[buffer(0)]], device const float *kb [[buffer(1)]], device const float *vb [[buffer(2)]],
        device const float *qn [[buffer(3)]], device const float *kn [[buffer(4)]], device const float *inv [[buffer(5)]],
        device const int *tp [[buffer(6)]], device float *kc [[buffer(7)]], device float *vc [[buffer(8)]], device float *qo [[buffer(9)]],
        constant int &nh [[buffer(10)]], constant int &nkv [[buffer(11)]], constant int &hd [[buffer(12)]], constant int &maxn [[buffer(13)]],
        constant int &epsb [[buffer(14)]], constant int &tab [[buffer(15)]],
        uint t [[thread_position_in_threadgroup]], uint gid [[threadgroup_position_in_grid]]) {
        threadgroup float sh[256];
        threadgroup float xv[256];
        int tt = int(gid) / (nh + nkv);
        int g = int(gid) % (nh + nkv);
        int st = tp[2 * tt];
        int pos = tp[2 * tt + 1];
        bool isq = g < nh;
        int hh = isq ? g : g - nh;
        float v = isq ? qb[long(tt) * long(nh * hd) + long(hh * hd) + long(t)] : kb[long(tt) * long(nkv * hd) + long(hh * hd) + long(t)];
        sh[t] = v * v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = uint(hd) / 2; k > 0; k >>= 1) {
            if (t < k) sh[t] += sh[t + k];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float r = rsqrt(sh[0] / float(hd) + as_type<float>(epsb));
        xv[t] = v * r * (isq ? qn[t] : kn[t]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int half_ = hd / 2;
        int i = int(t) < half_ ? int(t) : int(t) - half_;
        float cs;
        float sn;
        if (tab != 0) {
            cs = inv[long(pos) * long(hd) + long(i)];
            sn = inv[long(pos) * long(hd) + long(half_ + i)];
        } else {
            float a = float(pos) * inv[i];
            cs = cos(a);
            sn = sin(a);
        }
        float y = int(t) < half_ ? xv[t] * cs - xv[t + uint(half_)] * sn : xv[t] * cs + xv[t - uint(half_)] * sn;
        if (isq) {
            qo[long(tt) * long(nh * hd) + long(hh * hd) + long(t)] = y;
        } else {
            long at = (long(st) * long(maxn) + long(pos)) * long(nkv * hd) + long(hh * hd) + long(t);
            kc[at] = y;
            vc[at] = vb[long(tt) * long(nkv * hd) + long(hh * hd) + long(t)];
        }
    }

    // One query head's attention over its stream's positions 0..pos: a threadgroup of 256 a (token, head).
    // One query head's attention over its stream's positions 0..pos: a threadgroup of 256 a (token, head). The query
    // is kept in threadgroup memory; the scores a position a thread (float4 loads); the values in 256 / (hd / 4) parts of
    // the positions at once, each thread four features, the parts summed at the end.
    kernel void g3_attn(device const float *q [[buffer(0)]], device const float *kc [[buffer(1)]], device const float *vc [[buffer(2)]],
        device const int *tp [[buffer(3)]], device float *sc [[buffer(4)]], device float *out [[buffer(5)]],
        constant int &nh [[buffer(6)]], constant int &nkv [[buffer(7)]], constant int &hd [[buffer(8)]], constant int &maxn [[buffer(9)]],
        constant int &scaleb [[buffer(10)]],
        uint t [[thread_position_in_threadgroup]], uint gid [[threadgroup_position_in_grid]]) {
        threadgroup float sh[256];
        threadgroup float4 qs[64];
        threadgroup float4 pt[256];
        int tt = int(gid) / nh;
        int h = int(gid) % nh;
        int st = tp[2 * tt];
        int pos = tp[2 * tt + 1];
        int kh = h / (nh / nkv);
        int w4 = nkv * hd / 4;
        int hd4 = hd / 4;
        float scale = as_type<float>(scaleb);
        device const float4 *qh = (device const float4 *)(q + long(tt) * long(nh * hd) + long(h * hd));
        device const float4 *kbase = (device const float4 *)(kc + long(st) * long(maxn) * long(nkv * hd) + long(kh * hd));
        device const float4 *vbase = (device const float4 *)(vc + long(st) * long(maxn) * long(nkv * hd) + long(kh * hd));
        device float *s = sc + long(gid) * long(maxn);
        if (int(t) < hd4) qs[t] = qh[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mx = -INFINITY;
        for (int p = int(t); p <= pos; p += 256) {
            device const float4 *k = kbase + long(p) * long(w4);
            float d = 0.0f;
            for (int c = 0; c < hd4; c++) d += dot(qs[c], k[c]);
            d = d * scale;
            s[p] = d;
            mx = max(mx, d);
        }
        sh[t] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 128; k > 0; k >>= 1) {
            if (t < k) sh[t] = max(sh[t], sh[t + k]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float m = sh[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum = 0.0f;
        for (int p = int(t); p <= pos; p += 256) { float e = exp(s[p] - m); s[p] = e; sum += e; }
        sh[t] = sum;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        for (uint k = 128; k > 0; k >>= 1) {
            if (t < k) sh[t] += sh[t + k];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float tot = sh[0];
        int np = 256 / hd4;
        int c4 = int(t) % hd4;
        int part = int(t) / hd4;
        float4 acc = float4(0.0f);
        if (part < np) {
            for (int p = part; p <= pos; p += np) acc += s[p] * vbase[long(p) * long(w4) + long(c4)];
        }
        pt[t] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(t) < hd4) {
            float4 a = float4(0.0f);
            for (int i = 0; i < np; i++) a += pt[i * hd4 + int(t)];
            device float4 *o4 = (device float4 *)(out + long(tt) * long(nh * hd) + long(h * hd));
            o4[t] = a / tot;
        }
    }

    // `g3_prep` and `g3_attn` in one dispatch for a step (each token its own stream; 2 hd <= 256, the rotation from the
    // table `rope`): a threadgroup of 256 a (token, query head) norms and rotates its query head and its key head's new
    // key, uses the new key and value from threadgroup memory at its own position, and the first query head of each key
    // head writes them to the caches (the others read only earlier positions there).
    kernel void g3_attn_f(device const float *qb [[buffer(0)]], device const float *kb [[buffer(1)]], device const float *vb [[buffer(2)]],
        device const float *qn [[buffer(3)]], device const float *kn [[buffer(4)]], device const float *rope [[buffer(5)]],
        device const int *tp [[buffer(6)]], device float *kc [[buffer(7)]], device float *vc [[buffer(8)]],
        device float *sc [[buffer(9)]], device float *out [[buffer(10)]],
        constant int &nh [[buffer(11)]], constant int &nkv [[buffer(12)]], constant int &hd [[buffer(13)]], constant int &maxn [[buffer(14)]],
        constant int &scaleb [[buffer(15)]], constant int &epsb [[buffer(16)]],
        uint t [[thread_position_in_threadgroup]], uint gid [[threadgroup_position_in_grid]]) {
        threadgroup float sh[256];
        threadgroup float xq[128];
        threadgroup float xk[128];
        threadgroup float4 qs[64];
        threadgroup float4 kn4[32];
        threadgroup float4 vn4[32];
        threadgroup float4 pt[256];
        int tt = int(gid) / nh;
        int h = int(gid) % nh;
        int st = tp[2 * tt];
        int pos = tp[2 * tt + 1];
        int rep = nh / nkv;
        int kh = h / rep;
        int w4 = nkv * hd / 4;
        int hd4 = hd / 4;
        int half_ = hd / 2;
        float scale = as_type<float>(scaleb);
        bool isk = int(t) >= hd;
        bool live = int(t) < 2 * hd;
        int e = isk ? int(t) - hd : int(t);
        float v = 0.0f;
        if (live) v = isk ? kb[long(tt) * long(nkv * hd) + long(kh * hd + e)] : qb[long(tt) * long(nh * hd) + long(h * hd + e)];
        sh[t] = v * v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = uint(hd) / 2; k > 0; k >>= 1) {
            if (live && uint(e) < k) sh[t] += sh[t + k];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float r = rsqrt(sh[isk ? hd : 0] / float(hd) + as_type<float>(epsb));
        if (live) {
            if (isk) {
                xk[e] = v * r * kn[e];
            } else {
                xq[e] = v * r * qn[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float y = 0.0f;
        if (live) {
            int i = e < half_ ? e : e - half_;
            float cs = rope[long(pos) * long(hd) + long(i)];
            float sn = rope[long(pos) * long(hd) + long(half_ + i)];
            if (isk) {
                y = e < half_ ? xk[e] * cs - xk[e + half_] * sn : xk[e] * cs + xk[e - half_] * sn;
            } else {
                y = e < half_ ? xq[e] * cs - xq[e + half_] * sn : xq[e] * cs + xq[e - half_] * sn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sh[t] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const float4 *kbase = (device const float4 *)(kc + long(st) * long(maxn) * long(nkv * hd) + long(kh * hd));
        device const float4 *vbase = (device const float4 *)(vc + long(st) * long(maxn) * long(nkv * hd) + long(kh * hd));
        device float *s = sc + long(gid) * long(maxn);
        if (int(t) < hd4) {
            int b = 4 * int(t);
            qs[t] = float4(sh[b], sh[b + 1], sh[b + 2], sh[b + 3]);
            float4 kk = float4(sh[hd + b], sh[hd + b + 1], sh[hd + b + 2], sh[hd + b + 3]);
            device const float4 *vp = (device const float4 *)(vb + long(tt) * long(nkv * hd) + long(kh * hd));
            float4 vv = vp[t];
            kn4[t] = kk;
            vn4[t] = vv;
            if (h % rep == 0) {
                long at = (long(st) * long(maxn) + long(pos)) * long(nkv * hd) + long(kh * hd);
                device float4 *kw = (device float4 *)(kc + at);
                device float4 *vw = (device float4 *)(vc + at);
                kw[t] = kk;
                vw[t] = vv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mx = -INFINITY;
        for (int p = int(t); p <= pos; p += 256) {
            float d = 0.0f;
            if (p == pos) {
                for (int c = 0; c < hd4; c++) d += dot(qs[c], kn4[c]);
            } else {
                device const float4 *k = kbase + long(p) * long(w4);
                for (int c = 0; c < hd4; c++) d += dot(qs[c], k[c]);
            }
            d = d * scale;
            s[p] = d;
            mx = max(mx, d);
        }
        sh[t] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 128; k > 0; k >>= 1) {
            if (t < k) sh[t] = max(sh[t], sh[t + k]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float m = sh[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum = 0.0f;
        for (int p = int(t); p <= pos; p += 256) { float e = exp(s[p] - m); s[p] = e; sum += e; }
        sh[t] = sum;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        for (uint k = 128; k > 0; k >>= 1) {
            if (t < k) sh[t] += sh[t + k];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float tot = sh[0];
        int np = 256 / hd4;
        int c4 = int(t) % hd4;
        int part = int(t) / hd4;
        float4 acc = float4(0.0f);
        if (part < np) {
            for (int p = part; p <= pos; p += np) acc += s[p] * (p == pos ? vn4[c4] : vbase[long(p) * long(w4) + long(c4)]);
        }
        pt[t] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(t) < hd4) {
            float4 a = float4(0.0f);
            for (int i = 0; i < np; i++) a += pt[i * hd4 + int(t)];
            device float4 *o4 = (device float4 *)(out + long(tt) * long(nh * hd) + long(h * hd));
            o4[t] = a / tot;
        }
    }

    // Split attention for a step (flash decoding): a threadgroup of 256 a (token, key head, chunk of ch positions) takes
    // the rep = nh / nkv query heads of key head kh over the chunk's positions (each key and value row read once for
    // them) and writes each head's largest score, its sum of exponentials and its unnormalised output to pa at
    // ((tt nh + h) nch + c) (hd + 2); `g3_attn_c` combines the chunks. rep hd / 4 <= 256, rep <= 8, ch <= 64.
    kernel void g3_attn_p(device const float *q [[buffer(0)]], device const float *kc [[buffer(1)]], device const float *vc [[buffer(2)]],
        device const int *tp [[buffer(3)]], device float *pa [[buffer(4)]],
        constant int &nh [[buffer(5)]], constant int &nkv [[buffer(6)]], constant int &hd [[buffer(7)]], constant int &maxn [[buffer(8)]],
        constant int &scaleb [[buffer(9)]], constant int &ch [[buffer(10)]], constant int &nch [[buffer(11)]],
        uint t [[thread_position_in_threadgroup]], uint gid [[threadgroup_position_in_grid]]) {
        threadgroup float4 qs[256];
        threadgroup float ss[512];
        threadgroup float hm[8];
        threadgroup float hl[8];
        int c = int(gid) % nch;
        int kh = (int(gid) / nch) % nkv;
        int tt = int(gid) / (nch * nkv);
        int rep = nh / nkv;
        int hd4 = hd / 4;
        int w4 = nkv * hd4;
        int st = tp[2 * tt];
        int pos = tp[2 * tt + 1];
        int p0 = c * ch;
        int np = min(ch, pos + 1 - p0);
        float scale = as_type<float>(scaleb);
        if (np <= 0) {
            if (int(t) < rep) {
                long o = ((long(tt) * long(nh) + long(kh * rep + int(t))) * long(nch) + long(c)) * long(hd + 2);
                pa[o + long(hd)] = -INFINITY;
                pa[o + long(hd) + 1] = 0.0f;
            }
            return;
        }
        device const float4 *q4 = (device const float4 *)(q + long(tt) * long(nh * hd) + long(kh * rep * hd));
        device const float4 *kbase = (device const float4 *)(kc + long(st) * long(maxn) * long(nkv * hd) + long(kh * hd));
        device const float4 *vbase = (device const float4 *)(vc + long(st) * long(maxn) * long(nkv * hd) + long(kh * hd));
        for (int e = int(t); e < rep * hd4; e += 256) qs[e] = q4[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = int(t); e < rep * ch; e += 256) {
            int h = e / ch;
            int j = e % ch;
            float d = -INFINITY;
            if (j < np) {
                device const float4 *k = kbase + long(p0 + j) * long(w4);
                float a = 0.0f;
                for (int c4 = 0; c4 < hd4; c4++) a += dot(qs[h * hd4 + c4], k[c4]);
                d = a * scale;
            }
            ss[h * 64 + j] = d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(t) < rep) {
            int h = int(t);
            float m = -INFINITY;
            for (int j = 0; j < np; j++) m = max(m, ss[h * 64 + j]);
            float l = 0.0f;
            for (int j = 0; j < np; j++) {
                float e = exp(ss[h * 64 + j] - m);
                ss[h * 64 + j] = e;
                l += e;
            }
            hm[h] = m;
            hl[h] = l;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = int(t); e < rep * hd4; e += 256) {
            int h = e / hd4;
            int c4 = e % hd4;
            float4 acc = float4(0.0f);
            for (int j = 0; j < np; j++) acc += ss[h * 64 + j] * vbase[long(p0 + j) * long(w4) + long(c4)];
            long o = ((long(tt) * long(nh) + long(kh * rep + h)) * long(nch) + long(c)) * long(hd + 2);
            pa[o + long(4 * c4)] = acc.x;
            pa[o + long(4 * c4 + 1)] = acc.y;
            pa[o + long(4 * c4 + 2)] = acc.z;
            pa[o + long(4 * c4 + 3)] = acc.w;
            if (c4 == 0) {
                pa[o + long(hd)] = hm[h];
                pa[o + long(hd) + 1] = hl[h];
            }
        }
    }

    // The chunks of `g3_attn_p` combined: a threadgroup of 128 a (token, query head), out at (tt nh + h) hd.
    kernel void g3_attn_c(device const float *pa [[buffer(0)]], device float *out [[buffer(1)]], constant int &hd [[buffer(2)]],
        constant int &nch [[buffer(3)]],
        uint t [[thread_position_in_threadgroup]], uint gid [[threadgroup_position_in_grid]]) {
        long b = long(gid) * long(nch) * long(hd + 2);
        float mx = -INFINITY;
        for (int c = 0; c < nch; c++) mx = max(mx, pa[b + long(c) * long(hd + 2) + long(hd)]);
        for (int d = int(t); d < hd; d += 128) {
            float acc = 0.0f;
            float l = 0.0f;
            for (int c = 0; c < nch; c++) {
                long o = b + long(c) * long(hd + 2);
                float w = exp(pa[o + long(hd)] - mx);
                acc += w * pa[o + long(d)];
                l += w * pa[o + long(hd) + 1];
            }
            out[long(gid) * long(hd) + long(d)] = acc / l;
        }
    }

    kernel void g3_add(device float *x [[buffer(0)]], device const float *y [[buffer(1)]], constant int &n [[buffer(2)]],
        uint i [[thread_position_in_grid]]) {
        if (int(i) >= n) return;
        x[i] += y[i];
    }

    // `g3_attn` for the rep = nh / nkv query heads that share key head kh, a threadgroup of 256 a (token, kh) (rep <= 8,
    // hd <= 256): each key and value row is read once for the rep heads, not once a head.
    kernel void g3_attn_g(device const float *q [[buffer(0)]], device const float *kc [[buffer(1)]], device const float *vc [[buffer(2)]],
        device const int *tp [[buffer(3)]], device float *sc [[buffer(4)]], device float *out [[buffer(5)]],
        constant int &nh [[buffer(6)]], constant int &nkv [[buffer(7)]], constant int &hd [[buffer(8)]], constant int &maxn [[buffer(9)]],
        constant int &scaleb [[buffer(10)]],
        uint t [[thread_position_in_threadgroup]], uint gid [[threadgroup_position_in_grid]]) {
        threadgroup float sh[256];
        threadgroup float4 qs[512];
        threadgroup float4 pt[256];
        threadgroup float hs[16];
        int tt = int(gid) / nkv;
        int kh = int(gid) % nkv;
        int rep = nh / nkv;
        int st = tp[2 * tt];
        int pos = tp[2 * tt + 1];
        int w4 = nkv * hd / 4;
        int hd4 = hd / 4;
        float scale = as_type<float>(scaleb);
        device const float4 *qh = (device const float4 *)(q + long(tt) * long(nh * hd) + long(kh * rep * hd));
        device const float4 *kbase = (device const float4 *)(kc + long(st) * long(maxn) * long(nkv * hd) + long(kh * hd));
        device const float4 *vbase = (device const float4 *)(vc + long(st) * long(maxn) * long(nkv * hd) + long(kh * hd));
        device float *s = sc + (long(tt) * long(nh) + long(kh * rep)) * long(maxn);
        for (int i = int(t); i < rep * hd4; i += 256) qs[i] = qh[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mx[8];
        for (int h = 0; h < 8; h++) mx[h] = -INFINITY;
        for (int p = int(t); p <= pos; p += 256) {
            device const float4 *k = kbase + long(p) * long(w4);
            float d[8];
            for (int h = 0; h < 8; h++) d[h] = 0.0f;
            for (int c = 0; c < hd4; c++) {
                float4 kv = k[c];
                for (int h = 0; h < rep; h++) d[h] += dot(qs[h * hd4 + c], kv);
            }
            for (int h = 0; h < rep; h++) {
                float v = d[h] * scale;
                s[long(h) * long(maxn) + long(p)] = v;
                mx[h] = max(mx[h], v);
            }
        }
        for (int h = 0; h < rep; h++) {
            sh[t] = mx[h];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 128; k > 0; k >>= 1) {
                if (t < k) sh[t] = max(sh[t], sh[t + k]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (t == 0) hs[h] = sh[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float sm[8];
        for (int h = 0; h < 8; h++) sm[h] = 0.0f;
        for (int p = int(t); p <= pos; p += 256) {
            for (int h = 0; h < rep; h++) {
                long at = long(h) * long(maxn) + long(p);
                float e = exp(s[at] - hs[h]);
                s[at] = e;
                sm[h] += e;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        for (int h = 0; h < rep; h++) {
            sh[t] = sm[h];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 128; k > 0; k >>= 1) {
                if (t < k) sh[t] += sh[t + k];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (t == 0) hs[8 + h] = sh[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        int np = 256 / hd4;
        int c4 = int(t) % hd4;
        int part = int(t) / hd4;
        float4 acc[8];
        for (int h = 0; h < 8; h++) acc[h] = float4(0.0f);
        if (part < np) {
            for (int p = part; p <= pos; p += np) {
                float4 v = vbase[long(p) * long(w4) + long(c4)];
                for (int h = 0; h < rep; h++) acc[h] += s[long(h) * long(maxn) + long(p)] * v;
            }
        }
        device float4 *o4 = (device float4 *)(out + long(tt) * long(nh * hd) + long(kh * rep * hd));
        for (int h = 0; h < rep; h++) {
            pt[t] = acc[h];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (int(t) < hd4) {
                float4 a = float4(0.0f);
                for (int i = 0; i < np; i++) a += pt[i * hd4 + int(t)];
                o4[h * hd4 + int(t)] = a / hs[8 + h];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }


    // `g3_prep` and `g3_attn_g` with the caches in half precision (`AIL_LLM_G3_KV=f16`: half the cache's reads).
    kernel void g3_prep_h(device const float *qb [[buffer(0)]], device const float *kb [[buffer(1)]], device const float *vb [[buffer(2)]],
        device const float *qn [[buffer(3)]], device const float *kn [[buffer(4)]], device const float *inv [[buffer(5)]],
        device const int *tp [[buffer(6)]], device half *kc [[buffer(7)]], device half *vc [[buffer(8)]], device float *qo [[buffer(9)]],
        constant int &nh [[buffer(10)]], constant int &nkv [[buffer(11)]], constant int &hd [[buffer(12)]], constant int &maxn [[buffer(13)]],
        constant int &epsb [[buffer(14)]], constant int &tab [[buffer(15)]],
        uint t [[thread_position_in_threadgroup]], uint gid [[threadgroup_position_in_grid]]) {
        threadgroup float sh[256];
        threadgroup float xv[256];
        int tt = int(gid) / (nh + nkv);
        int g = int(gid) % (nh + nkv);
        int st = tp[2 * tt];
        int pos = tp[2 * tt + 1];
        bool isq = g < nh;
        int hh = isq ? g : g - nh;
        float v = isq ? qb[long(tt) * long(nh * hd) + long(hh * hd) + long(t)] : kb[long(tt) * long(nkv * hd) + long(hh * hd) + long(t)];
        sh[t] = v * v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = uint(hd) / 2; k > 0; k >>= 1) {
            if (t < k) sh[t] += sh[t + k];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float r = rsqrt(sh[0] / float(hd) + as_type<float>(epsb));
        xv[t] = v * r * (isq ? qn[t] : kn[t]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int half_ = hd / 2;
        int i = int(t) < half_ ? int(t) : int(t) - half_;
        float cs;
        float sn;
        if (tab != 0) {
            cs = inv[long(pos) * long(hd) + long(i)];
            sn = inv[long(pos) * long(hd) + long(half_ + i)];
        } else {
            float a = float(pos) * inv[i];
            cs = cos(a);
            sn = sin(a);
        }
        float y = int(t) < half_ ? xv[t] * cs - xv[t + uint(half_)] * sn : xv[t] * cs + xv[t - uint(half_)] * sn;
        if (isq) {
            qo[long(tt) * long(nh * hd) + long(hh * hd) + long(t)] = y;
        } else {
            long at = (long(st) * long(maxn) + long(pos)) * long(nkv * hd) + long(hh * hd) + long(t);
            kc[at] = half(y);
            vc[at] = half(vb[long(tt) * long(nkv * hd) + long(hh * hd) + long(t)]);
        }
    }

    kernel void g3_attn_gh(device const float *q [[buffer(0)]], device const half *kc [[buffer(1)]], device const half *vc [[buffer(2)]],
        device const int *tp [[buffer(3)]], device float *sc [[buffer(4)]], device float *out [[buffer(5)]],
        constant int &nh [[buffer(6)]], constant int &nkv [[buffer(7)]], constant int &hd [[buffer(8)]], constant int &maxn [[buffer(9)]],
        constant int &scaleb [[buffer(10)]],
        uint t [[thread_position_in_threadgroup]], uint gid [[threadgroup_position_in_grid]]) {
        threadgroup float sh[256];
        threadgroup float4 qs[512];
        threadgroup float4 pt[256];
        threadgroup float hs[16];
        int tt = int(gid) / nkv;
        int kh = int(gid) % nkv;
        int rep = nh / nkv;
        int st = tp[2 * tt];
        int pos = tp[2 * tt + 1];
        int w4 = nkv * hd / 4;
        int hd4 = hd / 4;
        float scale = as_type<float>(scaleb);
        device const float4 *qh = (device const float4 *)(q + long(tt) * long(nh * hd) + long(kh * rep * hd));
        device const half4 *kbase = (device const half4 *)(kc + long(st) * long(maxn) * long(nkv * hd) + long(kh * hd));
        device const half4 *vbase = (device const half4 *)(vc + long(st) * long(maxn) * long(nkv * hd) + long(kh * hd));
        device float *s = sc + (long(tt) * long(nh) + long(kh * rep)) * long(maxn);
        for (int i = int(t); i < rep * hd4; i += 256) qs[i] = qh[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mx[8];
        for (int h = 0; h < 8; h++) mx[h] = -INFINITY;
        for (int p = int(t); p <= pos; p += 256) {
            device const half4 *k = kbase + long(p) * long(w4);
            float d[8];
            for (int h = 0; h < 8; h++) d[h] = 0.0f;
            for (int c = 0; c < hd4; c++) {
                float4 kv = float4(k[c]);
                for (int h = 0; h < rep; h++) d[h] += dot(qs[h * hd4 + c], kv);
            }
            for (int h = 0; h < rep; h++) {
                float v = d[h] * scale;
                s[long(h) * long(maxn) + long(p)] = v;
                mx[h] = max(mx[h], v);
            }
        }
        for (int h = 0; h < rep; h++) {
            sh[t] = mx[h];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 128; k > 0; k >>= 1) {
                if (t < k) sh[t] = max(sh[t], sh[t + k]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (t == 0) hs[h] = sh[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float sm[8];
        for (int h = 0; h < 8; h++) sm[h] = 0.0f;
        for (int p = int(t); p <= pos; p += 256) {
            for (int h = 0; h < rep; h++) {
                long at = long(h) * long(maxn) + long(p);
                float e = exp(s[at] - hs[h]);
                s[at] = e;
                sm[h] += e;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        for (int h = 0; h < rep; h++) {
            sh[t] = sm[h];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 128; k > 0; k >>= 1) {
                if (t < k) sh[t] += sh[t + k];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (t == 0) hs[8 + h] = sh[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        int np = 256 / hd4;
        int c4 = int(t) % hd4;
        int part = int(t) / hd4;
        float4 acc[8];
        for (int h = 0; h < 8; h++) acc[h] = float4(0.0f);
        if (part < np) {
            for (int p = part; p <= pos; p += np) {
                float4 v = float4(vbase[long(p) * long(w4) + long(c4)]);
                for (int h = 0; h < rep; h++) acc[h] += s[long(h) * long(maxn) + long(p)] * v;
            }
        }
        device float4 *o4 = (device float4 *)(out + long(tt) * long(nh * hd) + long(kh * rep * hd));
        for (int h = 0; h < rep; h++) {
            pt[t] = acc[h];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (int(t) < hd4) {
                float4 a = float4(0.0f);
                for (int i = 0; i < np; i++) a += pt[i * hd4 + int(t)];
                o4[h * hd4 + int(t)] = a / hs[8 + h];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    kernel void g3_swiglu(device float *g [[buffer(0)]], device const float *u [[buffer(1)]], constant int &n [[buffer(2)]],
        uint i [[thread_position_in_grid]]) {
        if (int(i) >= n) return;
        float z = g[i];
        g[i] = z / (1.0f + exp(-z)) * u[i];
    }
    kernel void g3_gemv_simd_16(device const uchar *w [[buffer(0)]], device const float4 *x [[buffer(1)]], device float *out [[buffer(2)]],
        constant int &fmt [[buffer(3)]], constant int &cols [[buffer(4)]], constant int &rbytes [[buffer(5)]], constant int &r0 [[buffer(6)]],
        constant int &nt [[buffer(7)]], constant int &ostride [[buffer(8)]], constant int &has_res [[buffer(9)]], constant int &rows [[buffer(10)]],
        constant int &q6i [[buffer(11)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        int r = int(g) * 4 + int(sg);
        if (r >= rows) return;
        long rb = long(r0 + r) * long(rbytes);
        float acc[16];
        for (int k = 0; k < 16; k++) acc[k] = 0.0f;
        float wv[8];
        int np = cols / 8;
        int c4 = cols / 4;
        if (fmt == 3 && q6i != 0) {
            float4 q[4];
            int ni = cols / 16;
            for (int i = int(lane); i < ni; i += 32) {
                int col = g3_q6_item(w, rb, i, q);
                for (int k = 0; k < 16; k++) {
                    device const float4 *xk = x + long(k) * long(c4) + long(col / 4);
                    acc[k] += dot(q[0], xk[0]) + dot(q[1], xk[8]) + dot(q[2], xk[16]) + dot(q[3], xk[24]);
                }
            }
        } else {
        for (int c = int(lane); c < np; c += 32) {
            g3_piece(w, rb, fmt, c, wv);
            float4 w0 = float4(wv[0], wv[1], wv[2], wv[3]);
            float4 w1 = float4(wv[4], wv[5], wv[6], wv[7]);
            for (int k = 0; k < 16; k++) {
                device const float4 *xk = x + long(k) * long(c4) + long(2 * c);
                acc[k] += dot(w0, xk[0]) + dot(w1, xk[1]);
            }
        }
        }
        for (int k = 0; k < 16; k++) {
            float v = simd_sum(acc[k]);
            if (lane == 0 && k < nt) {
                long o = long(k) * long(ostride) + long(r);
                out[o] = (has_res != 0 ? out[o] : 0.0f) + v;
            }
        }
    }

    // A masked word's value as a float: its bits under the exponent of 2^23, less 2^23 (exact below 2^23; an or and a subtract
    // where a converting instruction is slow, as on CUDA).
    static inline float g3_u2f_16(uint v) {
        return as_type<float>(v | 0x4B000000u) - 8388608.0f;
    }

    // A lane's sums for rows row0, row0 + 1 (of rows r0 + ..) and the 16 tokens of x: part 2 t + r. A lane takes part
    // p = u % 8 of block u / 8 (the 8 values of l from l0 = 8 (p % 4) in half n = p / 4: 32 weights, 4 scales), reads each
    // row's 24 quant bytes once as 16-bit words, makes each weight's 6-bit value (an integer, exact) once from the masked
    // words, and multiplies it by every token's activations.
    static inline void g3_q6b_lane_s_16(device const uchar *w, device const float *x, int cols, int r0, int rows, int row0,
        int lane, int step, thread float *part) {
        int nb = cols / 256;
        for (int i = 0; i < 2 * 16; i++) part[i] = 0.0f;
        for (int u = lane; u < nb * 8; u += step) {
            int blk = u / 8;
            int p = u % 8;
            int n = p / 4;
            int l0 = 8 * (p % 4);
            ushort qa[2][4];
            ushort qb[2][4];
            ushort qh[2][4];
            float ds[2][4];
            for (int r = 0; r < 2; r++) {
                int row = row0 + r < rows ? row0 + r : rows - 1;
                device const uchar *bp = w + long(r0 + row) * long(nb * 210) + long(blk) * 210;
                device const ushort *ql = (device const ushort *)(bp + 64 * n + l0);
                device const ushort *hh = (device const ushort *)(bp + 128 + 32 * n + l0);
                float d = g3_h(((device const ushort *)(bp + 208))[0]);
                for (int i = 0; i < 4; i++) {
                    qa[r][i] = ql[i];
                    qb[r][i] = ql[16 + i];
                    qh[r][i] = hh[i];
                }
                for (int k = 0; k < 4; k++) ds[r][k] = d * float(g3_i8(bp, 192 + 8 * n + l0 / 16 + 2 * k));
            }
            for (int k = 0; k < 4; k++) {
                uint me = k < 2 ? 15u : 240u;
                uint hm = 3u << uint(2 * k);
                float nf = k < 2 ? 1.0f : 0.0625f;
                float qf = k == 0 ? 16.0f : (k == 1 ? 4.0f : (k == 2 ? 1.0f : 0.25f));
                float we[2][4];
                float wo[2][4];
                for (int r = 0; r < 2; r++) {
                    for (int i = 0; i < 4; i++) {
                        uint a = uint(k % 2 == 0 ? qa[r][i] : qb[r][i]);
                        uint h = uint(qh[r][i]);
                        we[r][i] = fma(g3_u2f_16(a & me), nf, g3_u2f_16(h & hm) * qf) - 32.0f;
                        wo[r][i] = fma(g3_u2f_16(a & (me << 8u)), nf * 0.00390625f, g3_u2f_16(h & (hm << 8u)) * (qf * 0.00390625f)) - 32.0f;
                    }
                }
                for (int t = 0; t < 16; t++) {
                    device const float4 *xp = (device const float4 *)(x + long(t) * long(cols) + long(blk * 256 + 128 * n + l0));
                    float4 x0 = xp[8 * k];
                    float4 x1 = xp[8 * k + 1];
                    for (int r = 0; r < 2; r++) {
                        float s = we[r][0] * x0.x;
                        s = fma(wo[r][0], x0.y, s);
                        s = fma(we[r][1], x0.z, s);
                        s = fma(wo[r][1], x0.w, s);
                        s = fma(we[r][2], x1.x, s);
                        s = fma(wo[r][2], x1.y, s);
                        s = fma(we[r][3], x1.z, s);
                        s = fma(wo[r][3], x1.w, s);
                        part[2 * t + r] = fma(ds[r][k], s, part[2 * t + r]);
                    }
                }
            }
        }
    }

    // `g3_q6b_lane_s` with the activations RMS-normed on the way in: x[t] times rn[t] and the norm's weights gw.
    static inline void g3_q6b_lane_n_16(device const uchar *w, device const float *x,
        device const float *gw, thread const float *rn, int cols, int r0, int rows, int row0,
        int lane, int step, thread float *part) {
        int nb = cols / 256;
        for (int i = 0; i < 2 * 16; i++) part[i] = 0.0f;
        for (int u = lane; u < nb * 8; u += step) {
            int blk = u / 8;
            int p = u % 8;
            int n = p / 4;
            int l0 = 8 * (p % 4);
            ushort qa[2][4];
            ushort qb[2][4];
            ushort qh[2][4];
            float ds[2][4];
            for (int r = 0; r < 2; r++) {
                int row = row0 + r < rows ? row0 + r : rows - 1;
                device const uchar *bp = w + long(r0 + row) * long(nb * 210) + long(blk) * 210;
                device const ushort *ql = (device const ushort *)(bp + 64 * n + l0);
                device const ushort *hh = (device const ushort *)(bp + 128 + 32 * n + l0);
                float d = g3_h(((device const ushort *)(bp + 208))[0]);
                for (int i = 0; i < 4; i++) {
                    qa[r][i] = ql[i];
                    qb[r][i] = ql[16 + i];
                    qh[r][i] = hh[i];
                }
                for (int k = 0; k < 4; k++) ds[r][k] = d * float(g3_i8(bp, 192 + 8 * n + l0 / 16 + 2 * k));
            }
            for (int k = 0; k < 4; k++) {
                uint me = k < 2 ? 15u : 240u;
                uint hm = 3u << uint(2 * k);
                float nf = k < 2 ? 1.0f : 0.0625f;
                float qf = k == 0 ? 16.0f : (k == 1 ? 4.0f : (k == 2 ? 1.0f : 0.25f));
                float we[2][4];
                float wo[2][4];
                for (int r = 0; r < 2; r++) {
                    for (int i = 0; i < 4; i++) {
                        uint a = uint(k % 2 == 0 ? qa[r][i] : qb[r][i]);
                        uint h = uint(qh[r][i]);
                        we[r][i] = fma(g3_u2f_16(a & me), nf, g3_u2f_16(h & hm) * qf) - 32.0f;
                        wo[r][i] = fma(g3_u2f_16(a & (me << 8u)), nf * 0.00390625f, g3_u2f_16(h & (hm << 8u)) * (qf * 0.00390625f)) - 32.0f;
                    }
                }
                for (int t = 0; t < 16; t++) {
                    device const float4 *xp = (device const float4 *)(x + long(t) * long(cols) + long(blk * 256 + 128 * n + l0));
                    float4 x0 = xp[8 * k];
                    float4 x1 = xp[8 * k + 1];
                    device const float4 *gp = (device const float4 *)(gw + long(blk * 256 + 128 * n + l0));
                    x0 = x0 * (gp[8 * k] * rn[t]);
                    x1 = x1 * (gp[8 * k + 1] * rn[t]);
                    for (int r = 0; r < 2; r++) {
                        float s = we[r][0] * x0.x;
                        s = fma(wo[r][0], x0.y, s);
                        s = fma(we[r][1], x0.z, s);
                        s = fma(wo[r][1], x0.w, s);
                        s = fma(we[r][2], x1.x, s);
                        s = fma(wo[r][2], x1.y, s);
                        s = fma(we[r][3], x1.z, s);
                        s = fma(wo[r][3], x1.w, s);
                        part[2 * t + r] = fma(ds[r][k], s, part[2 * t + r]);
                    }
                }
            }
        }
    }

    static inline void g3_q6b_lane_16(device const uchar *w, device const float *x, int cols, int r0, int rows, int row0,
        int lane, thread float *part) {
        g3_q6b_lane_s_16(w, x, cols, r0, rows, row0, lane, 32, part);
    }

    // out[t * ostride + r] (+)= row r0 + r . x[t]: a threadgroup of 32 the two rows 2 g, 2 g + 1.
    kernel void g3_q6b_tg_16(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *out [[buffer(2)]],
        constant int &cols [[buffer(3)]], constant int &r0 [[buffer(4)]], constant int &nt [[buffer(5)]], constant int &ostride [[buffer(6)]],
        constant int &has_res [[buffer(7)]], constant int &rows [[buffer(8)]],
        uint t [[thread_position_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        threadgroup float sh[2 * 16 * 32];
        int row0 = int(g) * 2;
        float part[2 * 16];
        g3_q6b_lane_16(w, x, cols, r0, rows, row0, int(t), part);
        for (int i = 0; i < 2 * 16; i++) sh[i * 32 + int(t)] = part[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 16; s > 0; s >>= 1) {
            if (t < s) {
                for (int i = 0; i < 2 * 16; i++) sh[i * 32 + int(t)] += sh[i * 32 + int(t + s)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (int(t) < 2 * 16) {
            int tk = int(t) / 2;
            int r = row0 + int(t) % 2;
            if (tk < nt && r < rows) {
                long o = long(tk) * long(ostride) + long(r);
                out[o] = (has_res != 0 ? out[o] : 0.0f) + sh[int(t) * 32];
            }
        }
    }
    // q, k and v of the 16 tokens in one dispatch (rows 0 .. nq of wq, then nk of wk, then nk of wv; nq and nk even):
    // a threadgroup of 32 two rows.
    kernel void g3_q6b_qkv_tg_16(device const uchar *wq [[buffer(0)]], device const uchar *wk [[buffer(1)]],
        device const uchar *wv [[buffer(2)]], device const float *x [[buffer(3)]], device float *oq [[buffer(4)]],
        device float *ok [[buffer(5)]], device float *ov [[buffer(6)]], constant int &cols [[buffer(7)]], constant int &nt [[buffer(8)]],
        constant int &nq [[buffer(9)]], constant int &nk [[buffer(10)]],
        uint t [[thread_position_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        threadgroup float sh[2 * 16 * 32];
        int rr = int(g) * 2;
        float part[2 * 16];
        int rows = nk;
        int row0 = rr - nq;
        if (rr < nq) {
            rows = nq;
            row0 = rr;
            g3_q6b_lane_16(wq, x, cols, 0, nq, rr, int(t), part);
        } else if (rr < nq + nk) {
            g3_q6b_lane_16(wk, x, cols, 0, nk, rr - nq, int(t), part);
        } else {
            row0 = rr - nq - nk;
            g3_q6b_lane_16(wv, x, cols, 0, nk, rr - nq - nk, int(t), part);
        }
        for (int i = 0; i < 2 * 16; i++) sh[i * 32 + int(t)] = part[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 16; s > 0; s >>= 1) {
            if (t < s) {
                for (int i = 0; i < 2 * 16; i++) sh[i * 32 + int(t)] += sh[i * 32 + int(t + s)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (int(t) < 2 * 16) {
            int tk = int(t) / 2;
            long o = long(tk) * long(rows) + long(row0 + int(t) % 2);
            if (tk < nt) {
                if (rr < nq) {
                    oq[o] = sh[int(t) * 32];
                } else if (rr < nq + nk) {
                    ok[o] = sh[int(t) * 32];
                } else {
                    ov[o] = sh[int(t) * 32];
                }
            }
        }
    }

    // The gate and up products of the 16 tokens and their SwiGLU, out[t * rows + r] = silu(gate[r] . x[t]) up[r] . x[t]:
    // a threadgroup of 32 two rows of each.
    kernel void g3_q6b_gu_tg_16(device const uchar *wg [[buffer(0)]], device const uchar *wu [[buffer(1)]],
        device const float *x [[buffer(2)]], device float *out [[buffer(3)]], constant int &cols [[buffer(4)]],
        constant int &nt [[buffer(5)]], constant int &rows [[buffer(6)]],
        uint t [[thread_position_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        threadgroup float sg_[2 * 16 * 32];
        threadgroup float su[2 * 16 * 32];
        int row0 = int(g) * 2;
        float pg[2 * 16];
        float pu[2 * 16];
        g3_q6b_lane_16(wg, x, cols, 0, rows, row0, int(t), pg);
        g3_q6b_lane_16(wu, x, cols, 0, rows, row0, int(t), pu);
        for (int i = 0; i < 2 * 16; i++) {
            sg_[i * 32 + int(t)] = pg[i];
            su[i * 32 + int(t)] = pu[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 16; s > 0; s >>= 1) {
            if (t < s) {
                for (int i = 0; i < 2 * 16; i++) {
                    sg_[i * 32 + int(t)] += sg_[i * 32 + int(t + s)];
                    su[i * 32 + int(t)] += su[i * 32 + int(t + s)];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (int(t) < 2 * 16) {
            int tk = int(t) / 2;
            int r = row0 + int(t) % 2;
            if (tk < nt && r < rows) {
                float a = sg_[int(t) * 32];
                out[long(tk) * long(rows) + long(r)] = a / (1.0f + exp(-a)) * su[int(t) * 32];
            }
        }
    }

    // `g3_q6b_qkv_tg` with the RMS norm (weights gw) of x made inside: no norm dispatch before it.
    kernel void g3_q6b_qkvn_tg_16(device const uchar *wq [[buffer(0)]], device const uchar *wk [[buffer(1)]],
        device const uchar *wv [[buffer(2)]], device const float *x [[buffer(3)]], device float *oq [[buffer(4)]],
        device float *ok [[buffer(5)]], device float *ov [[buffer(6)]], device const float *gw [[buffer(7)]], constant int &cols [[buffer(8)]], constant int &nt [[buffer(9)]],
        constant int &nq [[buffer(10)]], constant int &nk [[buffer(11)]],
        constant int &epsb [[buffer(12)]],
        uint t [[thread_position_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        threadgroup float rs[32 * 16];
        float rn[16];
        for (int tk = 0; tk < 16; tk++) {
            float s = 0.0f;
            if (tk < nt) {
                for (int i = int(t); i < cols; i += 32) { float v = x[long(tk) * long(cols) + long(i)]; s = fma(v, v, s); }
            }
            rs[tk * 32 + int(t)] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int tk = 0; tk < 16; tk++) {
            float s = 0.0f;
            for (int i = 0; i < 32; i++) s += rs[tk * 32 + i];
            rn[tk] = rsqrt(s / float(cols) + as_type<float>(epsb));
        }
        threadgroup float sh[2 * 16 * 32];
        int rr = int(g) * 2;
        float part[2 * 16];
        int rows = nk;
        int row0 = rr - nq;
        if (rr < nq) {
            rows = nq;
            row0 = rr;
            g3_q6b_lane_n_16(wq, x, gw, rn, cols, 0, nq, rr, int(t), 32, part);
        } else if (rr < nq + nk) {
            g3_q6b_lane_n_16(wk, x, gw, rn, cols, 0, nk, rr - nq, int(t), 32, part);
        } else {
            row0 = rr - nq - nk;
            g3_q6b_lane_n_16(wv, x, gw, rn, cols, 0, nk, rr - nq - nk, int(t), 32, part);
        }
        for (int i = 0; i < 2 * 16; i++) sh[i * 32 + int(t)] = part[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 16; s > 0; s >>= 1) {
            if (t < s) {
                for (int i = 0; i < 2 * 16; i++) sh[i * 32 + int(t)] += sh[i * 32 + int(t + s)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (int(t) < 2 * 16) {
            int tk = int(t) / 2;
            long o = long(tk) * long(rows) + long(row0 + int(t) % 2);
            if (tk < nt) {
                if (rr < nq) {
                    oq[o] = sh[int(t) * 32];
                } else if (rr < nq + nk) {
                    ok[o] = sh[int(t) * 32];
                } else {
                    ov[o] = sh[int(t) * 32];
                }
            }
        }
    }

    // `g3_q6b_gu_tg` with the RMS norm (weights gw) of x made inside: no norm dispatch before it.
    kernel void g3_q6b_gun_tg_16(device const uchar *wg [[buffer(0)]], device const uchar *wu [[buffer(1)]],
        device const float *x [[buffer(2)]], device float *out [[buffer(3)]], device const float *gw [[buffer(4)]], constant int &cols [[buffer(5)]],
        constant int &nt [[buffer(6)]], constant int &rows [[buffer(7)]],
        constant int &epsb [[buffer(8)]],
        uint t [[thread_position_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
          threadgroup float rs[32 * 16];
        float rn[16];
        for (int tk = 0; tk < 16; tk++) {
            float s = 0.0f;
            if (tk < nt) {
                for (int i = int(t); i < cols; i += 32) { float v = x[long(tk) * long(cols) + long(i)]; s = fma(v, v, s); }
            }
            rs[tk * 32 + int(t)] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int tk = 0; tk < 16; tk++) {
            float s = 0.0f;
            for (int i = 0; i < 32; i++) s += rs[tk * 32 + i];
            rn[tk] = rsqrt(s / float(cols) + as_type<float>(epsb));
        }
      threadgroup float sg_[2 * 16 * 32];
        threadgroup float su[2 * 16 * 32];
        int row0 = int(g) * 2;
        float pg[2 * 16];
        float pu[2 * 16];
        g3_q6b_lane_n_16(wg, x, gw, rn, cols, 0, rows, row0, int(t), 32, pg);
        g3_q6b_lane_n_16(wu, x, gw, rn, cols, 0, rows, row0, int(t), 32, pu);
        for (int i = 0; i < 2 * 16; i++) {
            sg_[i * 32 + int(t)] = pg[i];
            su[i * 32 + int(t)] = pu[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 16; s > 0; s >>= 1) {
            if (t < s) {
                for (int i = 0; i < 2 * 16; i++) {
                    sg_[i * 32 + int(t)] += sg_[i * 32 + int(t + s)];
                    su[i * 32 + int(t)] += su[i * 32 + int(t + s)];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (int(t) < 2 * 16) {
            int tk = int(t) / 2;
            int r = row0 + int(t) % 2;
            if (tk < nt && r < rows) {
                float a = sg_[int(t) * 32];
                out[long(tk) * long(rows) + long(r)] = a / (1.0f + exp(-a)) * su[int(t) * 32];
            }
        }
    }
    // The same with a SIMD group of 32 lanes the two rows (four groups a threadgroup of 128), the sums by `simd_sum`.
    kernel void g3_q6b_simd_16(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *out [[buffer(2)]],
        constant int &cols [[buffer(3)]], constant int &r0 [[buffer(4)]], constant int &nt [[buffer(5)]], constant int &ostride [[buffer(6)]],
        constant int &has_res [[buffer(7)]], constant int &rows [[buffer(8)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        int row0 = (int(g) * 4 + int(sg)) * 2;
        if (row0 >= rows) return;
        float part[2 * 16];
        g3_q6b_lane_16(w, x, cols, r0, rows, row0, int(lane), part);
        for (int i = 0; i < 2 * 16; i++) {
            float v = simd_sum(part[i]);
            int tk = i / 2;
            int r = row0 + i % 2;
            if (lane == 0u && tk < nt && r < rows) {
                long o = long(tk) * long(ostride) + long(r);
                out[o] = (has_res != 0 ? out[o] : 0.0f) + v;
            }
        }
    }

    // `g3_q6b_simd` with the four SIMD groups of a threadgroup of 128 on the same two rows, each a fourth of the blocks
    // (split columns: four times the groups in flight where rows are few and rows long, as o and down), the four sums
    // added in threadgroup memory.
    kernel void g3_q6b_sk_16(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *out [[buffer(2)]],
        constant int &cols [[buffer(3)]], constant int &r0 [[buffer(4)]], constant int &nt [[buffer(5)]], constant int &ostride [[buffer(6)]],
        constant int &has_res [[buffer(7)]], constant int &rows [[buffer(8)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        threadgroup float sh[4 * 2 * 16];
        int row0 = int(g) * 2;
        float part[2 * 16];
        g3_q6b_lane_s_16(w, x, cols, r0, rows, row0, int(sg) * 32 + int(lane), 128, part);
        for (int i = 0; i < 2 * 16; i++) {
            float v = simd_sum(part[i]);
            if (lane == 0u) sh[int(sg) * 2 * 16 + i] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int i = int(sg) * 32 + int(lane);
        if (i < 2 * 16) {
            float v = (sh[i] + sh[2 * 16 + i]) + (sh[4 * 16 + i] + sh[6 * 16 + i]);
            int tk = i / 2;
            int r = row0 + i % 2;
            if (tk < nt && r < rows) {
                long o = long(tk) * long(ostride) + long(r);
                out[o] = (has_res != 0 ? out[o] : 0.0f) + v;
            }
        }
    }

    // `g3_q6b_qkv_tg` with sp (1, 2 or 4) SIMD groups the two rows, each every sp-th piece of the row (four groups a
    // threadgroup of 128: 4 / sp row pairs), the groups' sums added in threadgroup memory when sp > 1.
    kernel void g3_q6b_qkv_simd_16(device const uchar *wq [[buffer(0)]], device const uchar *wk [[buffer(1)]],
        device const uchar *wv [[buffer(2)]], device const float *x [[buffer(3)]], device float *oq [[buffer(4)]],
        device float *ok [[buffer(5)]], device float *ov [[buffer(6)]], constant int &cols [[buffer(7)]], constant int &nt [[buffer(8)]],
        constant int &nq [[buffer(9)]], constant int &nk [[buffer(10)]], constant int &sp [[buffer(11)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        threadgroup float sh[4 * 2 * 16];
        int rr = (int(g) * (4 / sp) + int(sg) / sp) * 2;
        int sl = (int(sg) % sp) * 32 + int(lane);
        float part[2 * 16];
        for (int i = 0; i < 2 * 16; i++) part[i] = 0.0f;
        int rows = nk;
        int row0 = rr - nq;
        if (rr < nq) {
            rows = nq;
            row0 = rr;
            g3_q6b_lane_s_16(wq, x, cols, 0, nq, rr, sl, 32 * sp, part);
        } else if (rr < nq + nk) {
            g3_q6b_lane_s_16(wk, x, cols, 0, nk, rr - nq, sl, 32 * sp, part);
        } else if (rr < nq + 2 * nk) {
            row0 = rr - nq - nk;
            g3_q6b_lane_s_16(wv, x, cols, 0, nk, rr - nq - nk, sl, 32 * sp, part);
        }
        bool lead = int(sg) % sp == 0 && lane == 0u;
        for (int i = 0; i < 2 * 16; i++) {
            float v = simd_sum(part[i]);
            if (sp > 1) {
                if (lane == 0u) sh[int(sg) * 2 * 16 + i] = v;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lead) {
                    v = 0.0f;
                    for (int k = 0; k < sp; k++) v += sh[(int(sg) + k) * 2 * 16 + i];
                }
            }
            int tk = i / 2;
            long o = long(tk) * long(rows) + long(row0 + i % 2);
            if (lead && tk < nt && rr < nq + 2 * nk) {
                if (rr < nq) {
                    oq[o] = v;
                } else if (rr < nq + nk) {
                    ok[o] = v;
                } else {
                    ov[o] = v;
                }
            }
        }
    }

    // `g3_q6b_gu_tg` with sp SIMD groups the two rows of each (as `g3_q6b_qkv_simd`).
    kernel void g3_q6b_gu_simd_16(device const uchar *wg [[buffer(0)]], device const uchar *wu [[buffer(1)]],
        device const float *x [[buffer(2)]], device float *out [[buffer(3)]], constant int &cols [[buffer(4)]],
        constant int &nt [[buffer(5)]], constant int &rows [[buffer(6)]], constant int &sp [[buffer(7)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        threadgroup float shg[4 * 2 * 16];
        threadgroup float shu[4 * 2 * 16];
        int row0 = (int(g) * (4 / sp) + int(sg) / sp) * 2;
        int sl = (int(sg) % sp) * 32 + int(lane);
        float pg[2 * 16];
        float pu[2 * 16];
        for (int i = 0; i < 2 * 16; i++) { pg[i] = 0.0f; pu[i] = 0.0f; }
        if (row0 < rows) {
            g3_q6b_lane_s_16(wg, x, cols, 0, rows, row0, sl, 32 * sp, pg);
            g3_q6b_lane_s_16(wu, x, cols, 0, rows, row0, sl, 32 * sp, pu);
        }
        bool lead = int(sg) % sp == 0 && lane == 0u;
        for (int i = 0; i < 2 * 16; i++) {
            float a = simd_sum(pg[i]);
            float b = simd_sum(pu[i]);
            if (sp > 1) {
                if (lane == 0u) {
                    shg[int(sg) * 2 * 16 + i] = a;
                    shu[int(sg) * 2 * 16 + i] = b;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lead) {
                    a = 0.0f;
                    b = 0.0f;
                    for (int k = 0; k < sp; k++) {
                        a += shg[(int(sg) + k) * 2 * 16 + i];
                        b += shu[(int(sg) + k) * 2 * 16 + i];
                    }
                }
            }
            int tk = i / 2;
            int r = row0 + i % 2;
            if (lead && tk < nt && r < rows) out[long(tk) * long(rows) + long(r)] = a / (1.0f + exp(-a)) * b;
        }
    }

    // `g3_q6b_qkv_simd` with the RMS norm (weights gw) of x made inside: no norm dispatch before it.
    kernel void g3_q6b_qkvn_simd_16(device const uchar *wq [[buffer(0)]], device const uchar *wk [[buffer(1)]],
        device const uchar *wv [[buffer(2)]], device const float *x [[buffer(3)]], device float *oq [[buffer(4)]],
        device float *ok [[buffer(5)]], device float *ov [[buffer(6)]], device const float *gw [[buffer(7)]], constant int &cols [[buffer(8)]], constant int &nt [[buffer(9)]],
        constant int &nq [[buffer(10)]], constant int &nk [[buffer(11)]], constant int &sp [[buffer(12)]],
        constant int &epsb [[buffer(13)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        threadgroup float rs[4 * 16];
        float rn[16];
        for (int tk = 0; tk < 16; tk++) {
            float s = 0.0f;
            if (tk < nt) {
                for (int i = int(sg) * 32 + int(lane); i < cols; i += 128) { float v = x[long(tk) * long(cols) + long(i)]; s = fma(v, v, s); }
            }
            s = simd_sum(s);
            if (lane == 0u) rs[int(sg) * 16 + tk] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int tk = 0; tk < 16; tk++) rn[tk] = rsqrt(((rs[tk] + rs[16 + tk]) + (rs[2 * 16 + tk] + rs[3 * 16 + tk])) / float(cols) + as_type<float>(epsb));
        threadgroup float sh[4 * 2 * 16];
        int rr = (int(g) * (4 / sp) + int(sg) / sp) * 2;
        int sl = (int(sg) % sp) * 32 + int(lane);
        float part[2 * 16];
        for (int i = 0; i < 2 * 16; i++) part[i] = 0.0f;
        int rows = nk;
        int row0 = rr - nq;
        if (rr < nq) {
            rows = nq;
            row0 = rr;
            g3_q6b_lane_n_16(wq, x, gw, rn, cols, 0, nq, rr, sl, 32 * sp, part);
        } else if (rr < nq + nk) {
            g3_q6b_lane_n_16(wk, x, gw, rn, cols, 0, nk, rr - nq, sl, 32 * sp, part);
        } else if (rr < nq + 2 * nk) {
            row0 = rr - nq - nk;
            g3_q6b_lane_n_16(wv, x, gw, rn, cols, 0, nk, rr - nq - nk, sl, 32 * sp, part);
        }
        bool lead = int(sg) % sp == 0 && lane == 0u;
        for (int i = 0; i < 2 * 16; i++) {
            float v = simd_sum(part[i]);
            if (sp > 1) {
                if (lane == 0u) sh[int(sg) * 2 * 16 + i] = v;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lead) {
                    v = 0.0f;
                    for (int k = 0; k < sp; k++) v += sh[(int(sg) + k) * 2 * 16 + i];
                }
            }
            int tk = i / 2;
            long o = long(tk) * long(rows) + long(row0 + i % 2);
            if (lead && tk < nt && rr < nq + 2 * nk) {
                if (rr < nq) {
                    oq[o] = v;
                } else if (rr < nq + nk) {
                    ok[o] = v;
                } else {
                    ov[o] = v;
                }
            }
        }
    }

    // `g3_q6b_gu_simd` with the RMS norm (weights gw) of x made inside: no norm dispatch before it.
    kernel void g3_q6b_gun_simd_16(device const uchar *wg [[buffer(0)]], device const uchar *wu [[buffer(1)]],
        device const float *x [[buffer(2)]], device float *out [[buffer(3)]], device const float *gw [[buffer(4)]], constant int &cols [[buffer(5)]],
        constant int &nt [[buffer(6)]], constant int &rows [[buffer(7)]], constant int &sp [[buffer(8)]],
        constant int &epsb [[buffer(9)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
          threadgroup float rs[4 * 16];
        float rn[16];
        for (int tk = 0; tk < 16; tk++) {
            float s = 0.0f;
            if (tk < nt) {
                for (int i = int(sg) * 32 + int(lane); i < cols; i += 128) { float v = x[long(tk) * long(cols) + long(i)]; s = fma(v, v, s); }
            }
            s = simd_sum(s);
            if (lane == 0u) rs[int(sg) * 16 + tk] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int tk = 0; tk < 16; tk++) rn[tk] = rsqrt(((rs[tk] + rs[16 + tk]) + (rs[2 * 16 + tk] + rs[3 * 16 + tk])) / float(cols) + as_type<float>(epsb));
      threadgroup float shg[4 * 2 * 16];
        threadgroup float shu[4 * 2 * 16];
        int row0 = (int(g) * (4 / sp) + int(sg) / sp) * 2;
        int sl = (int(sg) % sp) * 32 + int(lane);
        float pg[2 * 16];
        float pu[2 * 16];
        for (int i = 0; i < 2 * 16; i++) { pg[i] = 0.0f; pu[i] = 0.0f; }
        if (row0 < rows) {
            g3_q6b_lane_n_16(wg, x, gw, rn, cols, 0, rows, row0, sl, 32 * sp, pg);
            g3_q6b_lane_n_16(wu, x, gw, rn, cols, 0, rows, row0, sl, 32 * sp, pu);
        }
        bool lead = int(sg) % sp == 0 && lane == 0u;
        for (int i = 0; i < 2 * 16; i++) {
            float a = simd_sum(pg[i]);
            float b = simd_sum(pu[i]);
            if (sp > 1) {
                if (lane == 0u) {
                    shg[int(sg) * 2 * 16 + i] = a;
                    shu[int(sg) * 2 * 16 + i] = b;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lead) {
                    a = 0.0f;
                    b = 0.0f;
                    for (int k = 0; k < sp; k++) {
                        a += shg[(int(sg) + k) * 2 * 16 + i];
                        b += shu[(int(sg) + k) * 2 * 16 + i];
                    }
                }
            }
            int tk = i / 2;
            int r = row0 + i % 2;
            if (lead && tk < nt && r < rows) out[long(tk) * long(rows) + long(r)] = a / (1.0f + exp(-a)) * b;
        }
    }
    kernel void g3_gemv_simd_2(device const uchar *w [[buffer(0)]], device const float4 *x [[buffer(1)]], device float *out [[buffer(2)]],
        constant int &fmt [[buffer(3)]], constant int &cols [[buffer(4)]], constant int &rbytes [[buffer(5)]], constant int &r0 [[buffer(6)]],
        constant int &nt [[buffer(7)]], constant int &ostride [[buffer(8)]], constant int &has_res [[buffer(9)]], constant int &rows [[buffer(10)]],
        constant int &q6i [[buffer(11)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        int r = int(g) * 4 + int(sg);
        if (r >= rows) return;
        long rb = long(r0 + r) * long(rbytes);
        float acc[2];
        for (int k = 0; k < 2; k++) acc[k] = 0.0f;
        float wv[8];
        int np = cols / 8;
        int c4 = cols / 4;
        if (fmt == 3 && q6i != 0) {
            float4 q[4];
            int ni = cols / 16;
            for (int i = int(lane); i < ni; i += 32) {
                int col = g3_q6_item(w, rb, i, q);
                for (int k = 0; k < 2; k++) {
                    device const float4 *xk = x + long(k) * long(c4) + long(col / 4);
                    acc[k] += dot(q[0], xk[0]) + dot(q[1], xk[8]) + dot(q[2], xk[16]) + dot(q[3], xk[24]);
                }
            }
        } else {
        for (int c = int(lane); c < np; c += 32) {
            g3_piece(w, rb, fmt, c, wv);
            float4 w0 = float4(wv[0], wv[1], wv[2], wv[3]);
            float4 w1 = float4(wv[4], wv[5], wv[6], wv[7]);
            for (int k = 0; k < 2; k++) {
                device const float4 *xk = x + long(k) * long(c4) + long(2 * c);
                acc[k] += dot(w0, xk[0]) + dot(w1, xk[1]);
            }
        }
        }
        for (int k = 0; k < 2; k++) {
            float v = simd_sum(acc[k]);
            if (lane == 0 && k < nt) {
                long o = long(k) * long(ostride) + long(r);
                out[o] = (has_res != 0 ? out[o] : 0.0f) + v;
            }
        }
    }

    // A masked word's value as a float: its bits under the exponent of 2^23, less 2^23 (exact below 2^23; an or and a subtract
    // where a converting instruction is slow, as on CUDA).
    static inline float g3_u2f_2(uint v) {
        return as_type<float>(v | 0x4B000000u) - 8388608.0f;
    }

    // A lane's sums for rows row0, row0 + 1 (of rows r0 + ..) and the 2 tokens of x: part 2 t + r. A lane takes part
    // p = u % 8 of block u / 8 (the 8 values of l from l0 = 8 (p % 4) in half n = p / 4: 32 weights, 4 scales), reads each
    // row's 24 quant bytes once as 16-bit words, makes each weight's 6-bit value (an integer, exact) once from the masked
    // words, and multiplies it by every token's activations.
    static inline void g3_q6b_lane_s_2(device const uchar *w, device const float *x, int cols, int r0, int rows, int row0,
        int lane, int step, thread float *part) {
        int nb = cols / 256;
        for (int i = 0; i < 2 * 2; i++) part[i] = 0.0f;
        for (int u = lane; u < nb * 8; u += step) {
            int blk = u / 8;
            int p = u % 8;
            int n = p / 4;
            int l0 = 8 * (p % 4);
            ushort qa[2][4];
            ushort qb[2][4];
            ushort qh[2][4];
            float ds[2][4];
            for (int r = 0; r < 2; r++) {
                int row = row0 + r < rows ? row0 + r : rows - 1;
                device const uchar *bp = w + long(r0 + row) * long(nb * 210) + long(blk) * 210;
                device const ushort *ql = (device const ushort *)(bp + 64 * n + l0);
                device const ushort *hh = (device const ushort *)(bp + 128 + 32 * n + l0);
                float d = g3_h(((device const ushort *)(bp + 208))[0]);
                for (int i = 0; i < 4; i++) {
                    qa[r][i] = ql[i];
                    qb[r][i] = ql[16 + i];
                    qh[r][i] = hh[i];
                }
                for (int k = 0; k < 4; k++) ds[r][k] = d * float(g3_i8(bp, 192 + 8 * n + l0 / 16 + 2 * k));
            }
            for (int k = 0; k < 4; k++) {
                uint me = k < 2 ? 15u : 240u;
                uint hm = 3u << uint(2 * k);
                float nf = k < 2 ? 1.0f : 0.0625f;
                float qf = k == 0 ? 16.0f : (k == 1 ? 4.0f : (k == 2 ? 1.0f : 0.25f));
                float we[2][4];
                float wo[2][4];
                for (int r = 0; r < 2; r++) {
                    for (int i = 0; i < 4; i++) {
                        uint a = uint(k % 2 == 0 ? qa[r][i] : qb[r][i]);
                        uint h = uint(qh[r][i]);
                        we[r][i] = fma(g3_u2f_2(a & me), nf, g3_u2f_2(h & hm) * qf) - 32.0f;
                        wo[r][i] = fma(g3_u2f_2(a & (me << 8u)), nf * 0.00390625f, g3_u2f_2(h & (hm << 8u)) * (qf * 0.00390625f)) - 32.0f;
                    }
                }
                for (int t = 0; t < 2; t++) {
                    device const float4 *xp = (device const float4 *)(x + long(t) * long(cols) + long(blk * 256 + 128 * n + l0));
                    float4 x0 = xp[8 * k];
                    float4 x1 = xp[8 * k + 1];
                    for (int r = 0; r < 2; r++) {
                        float s = we[r][0] * x0.x;
                        s = fma(wo[r][0], x0.y, s);
                        s = fma(we[r][1], x0.z, s);
                        s = fma(wo[r][1], x0.w, s);
                        s = fma(we[r][2], x1.x, s);
                        s = fma(wo[r][2], x1.y, s);
                        s = fma(we[r][3], x1.z, s);
                        s = fma(wo[r][3], x1.w, s);
                        part[2 * t + r] = fma(ds[r][k], s, part[2 * t + r]);
                    }
                }
            }
        }
    }

    // `g3_q6b_lane_s` with the activations RMS-normed on the way in: x[t] times rn[t] and the norm's weights gw.
    static inline void g3_q6b_lane_n_2(device const uchar *w, device const float *x,
        device const float *gw, thread const float *rn, int cols, int r0, int rows, int row0,
        int lane, int step, thread float *part) {
        int nb = cols / 256;
        for (int i = 0; i < 2 * 2; i++) part[i] = 0.0f;
        for (int u = lane; u < nb * 8; u += step) {
            int blk = u / 8;
            int p = u % 8;
            int n = p / 4;
            int l0 = 8 * (p % 4);
            ushort qa[2][4];
            ushort qb[2][4];
            ushort qh[2][4];
            float ds[2][4];
            for (int r = 0; r < 2; r++) {
                int row = row0 + r < rows ? row0 + r : rows - 1;
                device const uchar *bp = w + long(r0 + row) * long(nb * 210) + long(blk) * 210;
                device const ushort *ql = (device const ushort *)(bp + 64 * n + l0);
                device const ushort *hh = (device const ushort *)(bp + 128 + 32 * n + l0);
                float d = g3_h(((device const ushort *)(bp + 208))[0]);
                for (int i = 0; i < 4; i++) {
                    qa[r][i] = ql[i];
                    qb[r][i] = ql[16 + i];
                    qh[r][i] = hh[i];
                }
                for (int k = 0; k < 4; k++) ds[r][k] = d * float(g3_i8(bp, 192 + 8 * n + l0 / 16 + 2 * k));
            }
            for (int k = 0; k < 4; k++) {
                uint me = k < 2 ? 15u : 240u;
                uint hm = 3u << uint(2 * k);
                float nf = k < 2 ? 1.0f : 0.0625f;
                float qf = k == 0 ? 16.0f : (k == 1 ? 4.0f : (k == 2 ? 1.0f : 0.25f));
                float we[2][4];
                float wo[2][4];
                for (int r = 0; r < 2; r++) {
                    for (int i = 0; i < 4; i++) {
                        uint a = uint(k % 2 == 0 ? qa[r][i] : qb[r][i]);
                        uint h = uint(qh[r][i]);
                        we[r][i] = fma(g3_u2f_2(a & me), nf, g3_u2f_2(h & hm) * qf) - 32.0f;
                        wo[r][i] = fma(g3_u2f_2(a & (me << 8u)), nf * 0.00390625f, g3_u2f_2(h & (hm << 8u)) * (qf * 0.00390625f)) - 32.0f;
                    }
                }
                for (int t = 0; t < 2; t++) {
                    device const float4 *xp = (device const float4 *)(x + long(t) * long(cols) + long(blk * 256 + 128 * n + l0));
                    float4 x0 = xp[8 * k];
                    float4 x1 = xp[8 * k + 1];
                    device const float4 *gp = (device const float4 *)(gw + long(blk * 256 + 128 * n + l0));
                    x0 = x0 * (gp[8 * k] * rn[t]);
                    x1 = x1 * (gp[8 * k + 1] * rn[t]);
                    for (int r = 0; r < 2; r++) {
                        float s = we[r][0] * x0.x;
                        s = fma(wo[r][0], x0.y, s);
                        s = fma(we[r][1], x0.z, s);
                        s = fma(wo[r][1], x0.w, s);
                        s = fma(we[r][2], x1.x, s);
                        s = fma(wo[r][2], x1.y, s);
                        s = fma(we[r][3], x1.z, s);
                        s = fma(wo[r][3], x1.w, s);
                        part[2 * t + r] = fma(ds[r][k], s, part[2 * t + r]);
                    }
                }
            }
        }
    }

    static inline void g3_q6b_lane_2(device const uchar *w, device const float *x, int cols, int r0, int rows, int row0,
        int lane, thread float *part) {
        g3_q6b_lane_s_2(w, x, cols, r0, rows, row0, lane, 32, part);
    }

    // out[t * ostride + r] (+)= row r0 + r . x[t]: a threadgroup of 32 the two rows 2 g, 2 g + 1.
    kernel void g3_q6b_tg_2(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *out [[buffer(2)]],
        constant int &cols [[buffer(3)]], constant int &r0 [[buffer(4)]], constant int &nt [[buffer(5)]], constant int &ostride [[buffer(6)]],
        constant int &has_res [[buffer(7)]], constant int &rows [[buffer(8)]],
        uint t [[thread_position_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        threadgroup float sh[2 * 2 * 32];
        int row0 = int(g) * 2;
        float part[2 * 2];
        g3_q6b_lane_2(w, x, cols, r0, rows, row0, int(t), part);
        for (int i = 0; i < 2 * 2; i++) sh[i * 32 + int(t)] = part[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 16; s > 0; s >>= 1) {
            if (t < s) {
                for (int i = 0; i < 2 * 2; i++) sh[i * 32 + int(t)] += sh[i * 32 + int(t + s)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (int(t) < 2 * 2) {
            int tk = int(t) / 2;
            int r = row0 + int(t) % 2;
            if (tk < nt && r < rows) {
                long o = long(tk) * long(ostride) + long(r);
                out[o] = (has_res != 0 ? out[o] : 0.0f) + sh[int(t) * 32];
            }
        }
    }
    // q, k and v of the 2 tokens in one dispatch (rows 0 .. nq of wq, then nk of wk, then nk of wv; nq and nk even):
    // a threadgroup of 32 two rows.
    kernel void g3_q6b_qkv_tg_2(device const uchar *wq [[buffer(0)]], device const uchar *wk [[buffer(1)]],
        device const uchar *wv [[buffer(2)]], device const float *x [[buffer(3)]], device float *oq [[buffer(4)]],
        device float *ok [[buffer(5)]], device float *ov [[buffer(6)]], constant int &cols [[buffer(7)]], constant int &nt [[buffer(8)]],
        constant int &nq [[buffer(9)]], constant int &nk [[buffer(10)]],
        uint t [[thread_position_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        threadgroup float sh[2 * 2 * 32];
        int rr = int(g) * 2;
        float part[2 * 2];
        int rows = nk;
        int row0 = rr - nq;
        if (rr < nq) {
            rows = nq;
            row0 = rr;
            g3_q6b_lane_2(wq, x, cols, 0, nq, rr, int(t), part);
        } else if (rr < nq + nk) {
            g3_q6b_lane_2(wk, x, cols, 0, nk, rr - nq, int(t), part);
        } else {
            row0 = rr - nq - nk;
            g3_q6b_lane_2(wv, x, cols, 0, nk, rr - nq - nk, int(t), part);
        }
        for (int i = 0; i < 2 * 2; i++) sh[i * 32 + int(t)] = part[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 16; s > 0; s >>= 1) {
            if (t < s) {
                for (int i = 0; i < 2 * 2; i++) sh[i * 32 + int(t)] += sh[i * 32 + int(t + s)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (int(t) < 2 * 2) {
            int tk = int(t) / 2;
            long o = long(tk) * long(rows) + long(row0 + int(t) % 2);
            if (tk < nt) {
                if (rr < nq) {
                    oq[o] = sh[int(t) * 32];
                } else if (rr < nq + nk) {
                    ok[o] = sh[int(t) * 32];
                } else {
                    ov[o] = sh[int(t) * 32];
                }
            }
        }
    }

    // The gate and up products of the 2 tokens and their SwiGLU, out[t * rows + r] = silu(gate[r] . x[t]) up[r] . x[t]:
    // a threadgroup of 32 two rows of each.
    kernel void g3_q6b_gu_tg_2(device const uchar *wg [[buffer(0)]], device const uchar *wu [[buffer(1)]],
        device const float *x [[buffer(2)]], device float *out [[buffer(3)]], constant int &cols [[buffer(4)]],
        constant int &nt [[buffer(5)]], constant int &rows [[buffer(6)]],
        uint t [[thread_position_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        threadgroup float sg_[2 * 2 * 32];
        threadgroup float su[2 * 2 * 32];
        int row0 = int(g) * 2;
        float pg[2 * 2];
        float pu[2 * 2];
        g3_q6b_lane_2(wg, x, cols, 0, rows, row0, int(t), pg);
        g3_q6b_lane_2(wu, x, cols, 0, rows, row0, int(t), pu);
        for (int i = 0; i < 2 * 2; i++) {
            sg_[i * 32 + int(t)] = pg[i];
            su[i * 32 + int(t)] = pu[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 16; s > 0; s >>= 1) {
            if (t < s) {
                for (int i = 0; i < 2 * 2; i++) {
                    sg_[i * 32 + int(t)] += sg_[i * 32 + int(t + s)];
                    su[i * 32 + int(t)] += su[i * 32 + int(t + s)];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (int(t) < 2 * 2) {
            int tk = int(t) / 2;
            int r = row0 + int(t) % 2;
            if (tk < nt && r < rows) {
                float a = sg_[int(t) * 32];
                out[long(tk) * long(rows) + long(r)] = a / (1.0f + exp(-a)) * su[int(t) * 32];
            }
        }
    }

    // `g3_q6b_qkv_tg` with the RMS norm (weights gw) of x made inside: no norm dispatch before it.
    kernel void g3_q6b_qkvn_tg_2(device const uchar *wq [[buffer(0)]], device const uchar *wk [[buffer(1)]],
        device const uchar *wv [[buffer(2)]], device const float *x [[buffer(3)]], device float *oq [[buffer(4)]],
        device float *ok [[buffer(5)]], device float *ov [[buffer(6)]], device const float *gw [[buffer(7)]], constant int &cols [[buffer(8)]], constant int &nt [[buffer(9)]],
        constant int &nq [[buffer(10)]], constant int &nk [[buffer(11)]],
        constant int &epsb [[buffer(12)]],
        uint t [[thread_position_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        threadgroup float rs[32 * 2];
        float rn[2];
        for (int tk = 0; tk < 2; tk++) {
            float s = 0.0f;
            if (tk < nt) {
                for (int i = int(t); i < cols; i += 32) { float v = x[long(tk) * long(cols) + long(i)]; s = fma(v, v, s); }
            }
            rs[tk * 32 + int(t)] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int tk = 0; tk < 2; tk++) {
            float s = 0.0f;
            for (int i = 0; i < 32; i++) s += rs[tk * 32 + i];
            rn[tk] = rsqrt(s / float(cols) + as_type<float>(epsb));
        }
        threadgroup float sh[2 * 2 * 32];
        int rr = int(g) * 2;
        float part[2 * 2];
        int rows = nk;
        int row0 = rr - nq;
        if (rr < nq) {
            rows = nq;
            row0 = rr;
            g3_q6b_lane_n_2(wq, x, gw, rn, cols, 0, nq, rr, int(t), 32, part);
        } else if (rr < nq + nk) {
            g3_q6b_lane_n_2(wk, x, gw, rn, cols, 0, nk, rr - nq, int(t), 32, part);
        } else {
            row0 = rr - nq - nk;
            g3_q6b_lane_n_2(wv, x, gw, rn, cols, 0, nk, rr - nq - nk, int(t), 32, part);
        }
        for (int i = 0; i < 2 * 2; i++) sh[i * 32 + int(t)] = part[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 16; s > 0; s >>= 1) {
            if (t < s) {
                for (int i = 0; i < 2 * 2; i++) sh[i * 32 + int(t)] += sh[i * 32 + int(t + s)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (int(t) < 2 * 2) {
            int tk = int(t) / 2;
            long o = long(tk) * long(rows) + long(row0 + int(t) % 2);
            if (tk < nt) {
                if (rr < nq) {
                    oq[o] = sh[int(t) * 32];
                } else if (rr < nq + nk) {
                    ok[o] = sh[int(t) * 32];
                } else {
                    ov[o] = sh[int(t) * 32];
                }
            }
        }
    }

    // `g3_q6b_gu_tg` with the RMS norm (weights gw) of x made inside: no norm dispatch before it.
    kernel void g3_q6b_gun_tg_2(device const uchar *wg [[buffer(0)]], device const uchar *wu [[buffer(1)]],
        device const float *x [[buffer(2)]], device float *out [[buffer(3)]], device const float *gw [[buffer(4)]], constant int &cols [[buffer(5)]],
        constant int &nt [[buffer(6)]], constant int &rows [[buffer(7)]],
        constant int &epsb [[buffer(8)]],
        uint t [[thread_position_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
          threadgroup float rs[32 * 2];
        float rn[2];
        for (int tk = 0; tk < 2; tk++) {
            float s = 0.0f;
            if (tk < nt) {
                for (int i = int(t); i < cols; i += 32) { float v = x[long(tk) * long(cols) + long(i)]; s = fma(v, v, s); }
            }
            rs[tk * 32 + int(t)] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int tk = 0; tk < 2; tk++) {
            float s = 0.0f;
            for (int i = 0; i < 32; i++) s += rs[tk * 32 + i];
            rn[tk] = rsqrt(s / float(cols) + as_type<float>(epsb));
        }
      threadgroup float sg_[2 * 2 * 32];
        threadgroup float su[2 * 2 * 32];
        int row0 = int(g) * 2;
        float pg[2 * 2];
        float pu[2 * 2];
        g3_q6b_lane_n_2(wg, x, gw, rn, cols, 0, rows, row0, int(t), 32, pg);
        g3_q6b_lane_n_2(wu, x, gw, rn, cols, 0, rows, row0, int(t), 32, pu);
        for (int i = 0; i < 2 * 2; i++) {
            sg_[i * 32 + int(t)] = pg[i];
            su[i * 32 + int(t)] = pu[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 16; s > 0; s >>= 1) {
            if (t < s) {
                for (int i = 0; i < 2 * 2; i++) {
                    sg_[i * 32 + int(t)] += sg_[i * 32 + int(t + s)];
                    su[i * 32 + int(t)] += su[i * 32 + int(t + s)];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (int(t) < 2 * 2) {
            int tk = int(t) / 2;
            int r = row0 + int(t) % 2;
            if (tk < nt && r < rows) {
                float a = sg_[int(t) * 32];
                out[long(tk) * long(rows) + long(r)] = a / (1.0f + exp(-a)) * su[int(t) * 32];
            }
        }
    }
    // The same with a SIMD group of 32 lanes the two rows (four groups a threadgroup of 128), the sums by `simd_sum`.
    kernel void g3_q6b_simd_2(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *out [[buffer(2)]],
        constant int &cols [[buffer(3)]], constant int &r0 [[buffer(4)]], constant int &nt [[buffer(5)]], constant int &ostride [[buffer(6)]],
        constant int &has_res [[buffer(7)]], constant int &rows [[buffer(8)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        int row0 = (int(g) * 4 + int(sg)) * 2;
        if (row0 >= rows) return;
        float part[2 * 2];
        g3_q6b_lane_2(w, x, cols, r0, rows, row0, int(lane), part);
        for (int i = 0; i < 2 * 2; i++) {
            float v = simd_sum(part[i]);
            int tk = i / 2;
            int r = row0 + i % 2;
            if (lane == 0u && tk < nt && r < rows) {
                long o = long(tk) * long(ostride) + long(r);
                out[o] = (has_res != 0 ? out[o] : 0.0f) + v;
            }
        }
    }

    // `g3_q6b_simd` with the four SIMD groups of a threadgroup of 128 on the same two rows, each a fourth of the blocks
    // (split columns: four times the groups in flight where rows are few and rows long, as o and down), the four sums
    // added in threadgroup memory.
    kernel void g3_q6b_sk_2(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *out [[buffer(2)]],
        constant int &cols [[buffer(3)]], constant int &r0 [[buffer(4)]], constant int &nt [[buffer(5)]], constant int &ostride [[buffer(6)]],
        constant int &has_res [[buffer(7)]], constant int &rows [[buffer(8)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        threadgroup float sh[4 * 2 * 2];
        int row0 = int(g) * 2;
        float part[2 * 2];
        g3_q6b_lane_s_2(w, x, cols, r0, rows, row0, int(sg) * 32 + int(lane), 128, part);
        for (int i = 0; i < 2 * 2; i++) {
            float v = simd_sum(part[i]);
            if (lane == 0u) sh[int(sg) * 2 * 2 + i] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int i = int(sg) * 32 + int(lane);
        if (i < 2 * 2) {
            float v = (sh[i] + sh[2 * 2 + i]) + (sh[4 * 2 + i] + sh[6 * 2 + i]);
            int tk = i / 2;
            int r = row0 + i % 2;
            if (tk < nt && r < rows) {
                long o = long(tk) * long(ostride) + long(r);
                out[o] = (has_res != 0 ? out[o] : 0.0f) + v;
            }
        }
    }

    // `g3_q6b_qkv_tg` with sp (1, 2 or 4) SIMD groups the two rows, each every sp-th piece of the row (four groups a
    // threadgroup of 128: 4 / sp row pairs), the groups' sums added in threadgroup memory when sp > 1.
    kernel void g3_q6b_qkv_simd_2(device const uchar *wq [[buffer(0)]], device const uchar *wk [[buffer(1)]],
        device const uchar *wv [[buffer(2)]], device const float *x [[buffer(3)]], device float *oq [[buffer(4)]],
        device float *ok [[buffer(5)]], device float *ov [[buffer(6)]], constant int &cols [[buffer(7)]], constant int &nt [[buffer(8)]],
        constant int &nq [[buffer(9)]], constant int &nk [[buffer(10)]], constant int &sp [[buffer(11)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        threadgroup float sh[4 * 2 * 2];
        int rr = (int(g) * (4 / sp) + int(sg) / sp) * 2;
        int sl = (int(sg) % sp) * 32 + int(lane);
        float part[2 * 2];
        for (int i = 0; i < 2 * 2; i++) part[i] = 0.0f;
        int rows = nk;
        int row0 = rr - nq;
        if (rr < nq) {
            rows = nq;
            row0 = rr;
            g3_q6b_lane_s_2(wq, x, cols, 0, nq, rr, sl, 32 * sp, part);
        } else if (rr < nq + nk) {
            g3_q6b_lane_s_2(wk, x, cols, 0, nk, rr - nq, sl, 32 * sp, part);
        } else if (rr < nq + 2 * nk) {
            row0 = rr - nq - nk;
            g3_q6b_lane_s_2(wv, x, cols, 0, nk, rr - nq - nk, sl, 32 * sp, part);
        }
        bool lead = int(sg) % sp == 0 && lane == 0u;
        for (int i = 0; i < 2 * 2; i++) {
            float v = simd_sum(part[i]);
            if (sp > 1) {
                if (lane == 0u) sh[int(sg) * 2 * 2 + i] = v;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lead) {
                    v = 0.0f;
                    for (int k = 0; k < sp; k++) v += sh[(int(sg) + k) * 2 * 2 + i];
                }
            }
            int tk = i / 2;
            long o = long(tk) * long(rows) + long(row0 + i % 2);
            if (lead && tk < nt && rr < nq + 2 * nk) {
                if (rr < nq) {
                    oq[o] = v;
                } else if (rr < nq + nk) {
                    ok[o] = v;
                } else {
                    ov[o] = v;
                }
            }
        }
    }

    // `g3_q6b_gu_tg` with sp SIMD groups the two rows of each (as `g3_q6b_qkv_simd`).
    kernel void g3_q6b_gu_simd_2(device const uchar *wg [[buffer(0)]], device const uchar *wu [[buffer(1)]],
        device const float *x [[buffer(2)]], device float *out [[buffer(3)]], constant int &cols [[buffer(4)]],
        constant int &nt [[buffer(5)]], constant int &rows [[buffer(6)]], constant int &sp [[buffer(7)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        threadgroup float shg[4 * 2 * 2];
        threadgroup float shu[4 * 2 * 2];
        int row0 = (int(g) * (4 / sp) + int(sg) / sp) * 2;
        int sl = (int(sg) % sp) * 32 + int(lane);
        float pg[2 * 2];
        float pu[2 * 2];
        for (int i = 0; i < 2 * 2; i++) { pg[i] = 0.0f; pu[i] = 0.0f; }
        if (row0 < rows) {
            g3_q6b_lane_s_2(wg, x, cols, 0, rows, row0, sl, 32 * sp, pg);
            g3_q6b_lane_s_2(wu, x, cols, 0, rows, row0, sl, 32 * sp, pu);
        }
        bool lead = int(sg) % sp == 0 && lane == 0u;
        for (int i = 0; i < 2 * 2; i++) {
            float a = simd_sum(pg[i]);
            float b = simd_sum(pu[i]);
            if (sp > 1) {
                if (lane == 0u) {
                    shg[int(sg) * 2 * 2 + i] = a;
                    shu[int(sg) * 2 * 2 + i] = b;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lead) {
                    a = 0.0f;
                    b = 0.0f;
                    for (int k = 0; k < sp; k++) {
                        a += shg[(int(sg) + k) * 2 * 2 + i];
                        b += shu[(int(sg) + k) * 2 * 2 + i];
                    }
                }
            }
            int tk = i / 2;
            int r = row0 + i % 2;
            if (lead && tk < nt && r < rows) out[long(tk) * long(rows) + long(r)] = a / (1.0f + exp(-a)) * b;
        }
    }

    // `g3_q6b_qkv_simd` with the RMS norm (weights gw) of x made inside: no norm dispatch before it.
    kernel void g3_q6b_qkvn_simd_2(device const uchar *wq [[buffer(0)]], device const uchar *wk [[buffer(1)]],
        device const uchar *wv [[buffer(2)]], device const float *x [[buffer(3)]], device float *oq [[buffer(4)]],
        device float *ok [[buffer(5)]], device float *ov [[buffer(6)]], device const float *gw [[buffer(7)]], constant int &cols [[buffer(8)]], constant int &nt [[buffer(9)]],
        constant int &nq [[buffer(10)]], constant int &nk [[buffer(11)]], constant int &sp [[buffer(12)]],
        constant int &epsb [[buffer(13)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
        threadgroup float rs[4 * 2];
        float rn[2];
        for (int tk = 0; tk < 2; tk++) {
            float s = 0.0f;
            if (tk < nt) {
                for (int i = int(sg) * 32 + int(lane); i < cols; i += 128) { float v = x[long(tk) * long(cols) + long(i)]; s = fma(v, v, s); }
            }
            s = simd_sum(s);
            if (lane == 0u) rs[int(sg) * 2 + tk] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int tk = 0; tk < 2; tk++) rn[tk] = rsqrt(((rs[tk] + rs[2 + tk]) + (rs[2 * 2 + tk] + rs[3 * 2 + tk])) / float(cols) + as_type<float>(epsb));
        threadgroup float sh[4 * 2 * 2];
        int rr = (int(g) * (4 / sp) + int(sg) / sp) * 2;
        int sl = (int(sg) % sp) * 32 + int(lane);
        float part[2 * 2];
        for (int i = 0; i < 2 * 2; i++) part[i] = 0.0f;
        int rows = nk;
        int row0 = rr - nq;
        if (rr < nq) {
            rows = nq;
            row0 = rr;
            g3_q6b_lane_n_2(wq, x, gw, rn, cols, 0, nq, rr, sl, 32 * sp, part);
        } else if (rr < nq + nk) {
            g3_q6b_lane_n_2(wk, x, gw, rn, cols, 0, nk, rr - nq, sl, 32 * sp, part);
        } else if (rr < nq + 2 * nk) {
            row0 = rr - nq - nk;
            g3_q6b_lane_n_2(wv, x, gw, rn, cols, 0, nk, rr - nq - nk, sl, 32 * sp, part);
        }
        bool lead = int(sg) % sp == 0 && lane == 0u;
        for (int i = 0; i < 2 * 2; i++) {
            float v = simd_sum(part[i]);
            if (sp > 1) {
                if (lane == 0u) sh[int(sg) * 2 * 2 + i] = v;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lead) {
                    v = 0.0f;
                    for (int k = 0; k < sp; k++) v += sh[(int(sg) + k) * 2 * 2 + i];
                }
            }
            int tk = i / 2;
            long o = long(tk) * long(rows) + long(row0 + i % 2);
            if (lead && tk < nt && rr < nq + 2 * nk) {
                if (rr < nq) {
                    oq[o] = v;
                } else if (rr < nq + nk) {
                    ok[o] = v;
                } else {
                    ov[o] = v;
                }
            }
        }
    }

    // `g3_q6b_gu_simd` with the RMS norm (weights gw) of x made inside: no norm dispatch before it.
    kernel void g3_q6b_gun_simd_2(device const uchar *wg [[buffer(0)]], device const uchar *wu [[buffer(1)]],
        device const float *x [[buffer(2)]], device float *out [[buffer(3)]], device const float *gw [[buffer(4)]], constant int &cols [[buffer(5)]],
        constant int &nt [[buffer(6)]], constant int &rows [[buffer(7)]], constant int &sp [[buffer(8)]],
        constant int &epsb [[buffer(9)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
          threadgroup float rs[4 * 2];
        float rn[2];
        for (int tk = 0; tk < 2; tk++) {
            float s = 0.0f;
            if (tk < nt) {
                for (int i = int(sg) * 32 + int(lane); i < cols; i += 128) { float v = x[long(tk) * long(cols) + long(i)]; s = fma(v, v, s); }
            }
            s = simd_sum(s);
            if (lane == 0u) rs[int(sg) * 2 + tk] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int tk = 0; tk < 2; tk++) rn[tk] = rsqrt(((rs[tk] + rs[2 + tk]) + (rs[2 * 2 + tk] + rs[3 * 2 + tk])) / float(cols) + as_type<float>(epsb));
      threadgroup float shg[4 * 2 * 2];
        threadgroup float shu[4 * 2 * 2];
        int row0 = (int(g) * (4 / sp) + int(sg) / sp) * 2;
        int sl = (int(sg) % sp) * 32 + int(lane);
        float pg[2 * 2];
        float pu[2 * 2];
        for (int i = 0; i < 2 * 2; i++) { pg[i] = 0.0f; pu[i] = 0.0f; }
        if (row0 < rows) {
            g3_q6b_lane_n_2(wg, x, gw, rn, cols, 0, rows, row0, sl, 32 * sp, pg);
            g3_q6b_lane_n_2(wu, x, gw, rn, cols, 0, rows, row0, sl, 32 * sp, pu);
        }
        bool lead = int(sg) % sp == 0 && lane == 0u;
        for (int i = 0; i < 2 * 2; i++) {
            float a = simd_sum(pg[i]);
            float b = simd_sum(pu[i]);
            if (sp > 1) {
                if (lane == 0u) {
                    shg[int(sg) * 2 * 2 + i] = a;
                    shu[int(sg) * 2 * 2 + i] = b;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lead) {
                    a = 0.0f;
                    b = 0.0f;
                    for (int k = 0; k < sp; k++) {
                        a += shg[(int(sg) + k) * 2 * 2 + i];
                        b += shu[(int(sg) + k) * 2 * 2 + i];
                    }
                }
            }
            int tk = i / 2;
            int r = row0 + i % 2;
            if (lead && tk < nt && r < rows) out[long(tk) * long(rows) + long(r)] = a / (1.0f + exp(-a)) * b;
        }
    }
    kernel void g3_rms_s(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]], device float *out [[buffer(2)]],
        constant int &n [[buffer(3)]], constant int &epsb [[buffer(4)]],
        uint t [[thread_position_in_threadgroup]], uint g [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
        threadgroup float sh[32];
        x += long(g) * long(n);
        out += long(g) * long(n);
        float s = 0.0f;
        for (int i = int(t); i < n; i += 1024) { float v = x[i]; s = fma(v, v, s); }
        s = simd_sum(s);
        if (lane == 0u) sh[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (int k = 0; k < 32; k++) tot += sh[k];
        float r = rsqrt(tot / float(n) + as_type<float>(epsb));
        for (int i = int(t); i < n; i += 1024) out[i] = x[i] * r * w[i];
    }

    kernel void g3_prep_s(device const float *qb [[buffer(0)]], device const float *kb [[buffer(1)]], device const float *vb [[buffer(2)]],
        device const float *qn [[buffer(3)]], device const float *kn [[buffer(4)]], device const float *inv [[buffer(5)]],
        device const int *tp [[buffer(6)]], device float *kc [[buffer(7)]], device float *vc [[buffer(8)]], device float *qo [[buffer(9)]],
        constant int &nh [[buffer(10)]], constant int &nkv [[buffer(11)]], constant int &hd [[buffer(12)]], constant int &maxn [[buffer(13)]],
        constant int &epsb [[buffer(14)]], constant int &tab [[buffer(15)]],
        uint t [[thread_position_in_threadgroup]], uint gid [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
        threadgroup float sh[256];
        threadgroup float xv[256];
        int tt = int(gid) / (nh + nkv);
        int g = int(gid) % (nh + nkv);
        int st = tp[2 * tt];
        int pos = tp[2 * tt + 1];
        bool isq = g < nh;
        int hh = isq ? g : g - nh;
        float v = isq ? qb[long(tt) * long(nh * hd) + long(hh * hd) + long(t)] : kb[long(tt) * long(nkv * hd) + long(hh * hd) + long(t)];
        float ss = simd_sum(v * v);
        if (lane == 0u) sh[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (int k = 0; k < hd / 32; k++) tot += sh[k];
        float r = rsqrt(tot / float(hd) + as_type<float>(epsb));
        xv[t] = v * r * (isq ? qn[t] : kn[t]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int half_ = hd / 2;
        int i = int(t) < half_ ? int(t) : int(t) - half_;
        float cs;
        float sn;
        if (tab != 0) {
            cs = inv[long(pos) * long(hd) + long(i)];
            sn = inv[long(pos) * long(hd) + long(half_ + i)];
        } else {
            float a = float(pos) * inv[i];
            cs = cos(a);
            sn = sin(a);
        }
        float y = int(t) < half_ ? xv[t] * cs - xv[t + uint(half_)] * sn : xv[t] * cs + xv[t - uint(half_)] * sn;
        if (isq) {
            qo[long(tt) * long(nh * hd) + long(hh * hd) + long(t)] = y;
        } else {
            long at = (long(st) * long(maxn) + long(pos)) * long(nkv * hd) + long(hh * hd) + long(t);
            kc[at] = y;
            vc[at] = vb[long(tt) * long(nkv * hd) + long(hh * hd) + long(t)];
        }
    }
kernel void nq6_fix(device uchar *q [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    device uchar *b = q + long(i) * 210; b[208] = uchar(i & 255u); b[209] = uchar(0x14);
}
