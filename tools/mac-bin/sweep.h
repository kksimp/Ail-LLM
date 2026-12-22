#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
// Candidate dense products (f16 weights, f32 activations and sums). Buffers and constants as std.gpu.dense's dense_gemm.
// ST tokens x SR rows of 8 x 8 fragments a SIMD group; WM x WN SIMD groups a threadgroup; BK columns a step.
//   PK 1: weights packed by `svp_pack`: a strip of 8 SR rows after another, 8 columns a step, its SR fragments in lane order,
//         read by each SIMD group straight from the device. 0: rows as in the file, through threadgroup memory.
//   DX 1: activations straight from the device; 0: through threadgroup memory
//   PF 1: a step's loads before the last step's products (DX 1 only)
#define NT (32 * WM * WN)
#define BM (8 * ST * WM)
#define BN (8 * SR * WN)
#define LD (BK + 8)
#define BV (BK / 4)
#define NX ((BM * BV + NT - 1) / NT)
#define NW ((BN * BV + NT - 1) / NT)
#define UN _Pragma("clang loop unroll(full)")

kernel void svp_pack(device const half *w [[buffer(0)]], device half *o [[buffer(1)]], constant int &rows [[buffer(2)]],
    constant int &cols [[buffer(3)]], constant int &wat [[buffer(4)]], constant int &at [[buffer(5)]], constant int &n [[buffer(6)]],
    uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    int e = int(i) % 2;
    int lane = int(i) / 2 % 32;
    int f = int(i) / 64;
    int c = f / SR % (cols / 8);
    int r = f / SR / (cols / 8) * 8 * SR + f % SR * 8 + (lane / 4 & 2) * 2 + lane % 2 * 2 + e;
    int k = c * 8 + (lane / 4 & 4) + lane / 2 % 4;
    half v = half(0.0f);
    if (r < rows) v = w[long(wat) + long(r) * long(cols) + long(k)];
    o[long(at) + long(i)] = v;
}

kernel void svp_gemm(
    device const half *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant int &rows [[buffer(4)]],
    constant int &cols [[buffer(5)]],
    constant int &ntok [[buffer(6)]],
    constant int &wat [[buffer(7)]],
    constant int &hasb [[buffer(8)]],
    constant int &ostride [[buffer(9)]],
    constant int &obase [[buffer(10)]],
    constant int &add [[buffer(11)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int fm = (int(lane) / 4 & 4) + int(lane) / 2 % 4;
    int fn = (int(lane) / 4 & 2) * 2 + int(lane) % 2 * 2;
    int nrt = (rows + BN - 1) / BN;
    int r0 = int(tg) % nrt * BN;
    int t0 = int(tg) / nrt * BM;
    int ts = 8 * ST * (int(sg) / WN);
    int rs = 8 * SR * (int(sg) % WN);
    simdgroup_float8x8 acc[ST][SR];
    UN
    for (int i = 0; i < ST; i++) {
        UN
        for (int j = 0; j < SR; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    }
#if PK
    device const packed_half2 *wp = (device const packed_half2 *)(w + long(wat)) + long((r0 + rs) / (8 * SR)) * long(cols / 8) * long(32 * SR) + long(lane);
    // a strip past the last row: nothing to read, nothing to write
    if (r0 + rs >= rows) wp = (device const packed_half2 *)(w + long(wat)) + long(lane);
#else
    threadgroup half ws[BN * LD];
#endif
#if DX
    device const packed_float2 *xp = (device const packed_float2 *)(x + long(t0 + ts + fm) * long(cols) + long(fn));
    simdgroup_float8x8 a[ST];
    simdgroup_float8x8 b[SR];
#if PF
    simdgroup_float8x8 na[ST];
    simdgroup_float8x8 nb[SR];
#define A na
#define B nb
#else
#define A a
#define B b
#endif
    int left = ntok - (t0 + ts + fm);
    for (int k = 0; k < cols; k += 8) {
        UN
        for (int i = 0; i < ST; i++) {
            float2 v = float2(0.0f, 0.0f);
            if (8 * i < left) v = float2(xp[long(i) * long(4 * cols) + long(k / 2)]);
            reinterpret_cast<thread float2 &>(A[i].thread_elements()) = v;
        }
        UN
        for (int j = 0; j < SR; j++) reinterpret_cast<thread float2 &>(B[j].thread_elements()) = float2(half2(wp[(k / 8 * SR + j) * 32]));
#if PF
        if (k > 0) {
            UN
            for (int i = 0; i < ST; i++) {
                UN
                for (int j = 0; j < SR; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
        }
        UN
        for (int i = 0; i < ST; i++) a[i] = na[i];
        UN
        for (int j = 0; j < SR; j++) b[j] = nb[j];
    }
    {
#endif
        UN
        for (int i = 0; i < ST; i++) {
            UN
            for (int j = 0; j < SR; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
    }
#else
    threadgroup float xs[BM * LD];
    for (int k0 = 0; k0 < cols; k0 += BK) {
        float4 u[NX];
        UN
        for (int q = 0; q < NX; q++) {
            int e = int(tid) + NT * q;
            int t = t0 + e / BV;
            int k = k0 + e % BV * 4;
            u[q] = float4(0.0f);
            if (e < BM * BV && t < ntok && k < cols) u[q] = float4(*(device const packed_float4 *)(x + long(t) * long(cols) + long(k)));
        }
#if !PK
        half4 v[NW];
        UN
        for (int q = 0; q < NW; q++) {
            int e = int(tid) * NW + q;
            int r = r0 + e / BV;
            int k = k0 + e % BV * 4;
            v[q] = half4(half(0.0f));
            if (e < BN * BV && r < rows && k < cols) v[q] = half4(*(device const packed_half4 *)(w + long(wat) + long(r) * long(cols) + long(k)));
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UN
        for (int q = 0; q < NX; q++) {
            int e = int(tid) + NT * q;
            if (e < BM * BV) *(threadgroup float4 *)(xs + e / BV * LD + e % BV * 4) = u[q];
        }
#if !PK
        UN
        for (int q = 0; q < NW; q++) {
            int e = int(tid) * NW + q;
            if (e < BN * BV) *(threadgroup half4 *)(ws + e / BV * LD + e % BV * 4) = v[q];
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UN
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a[ST];
            simdgroup_float8x8 b[SR];
            simdgroup_barrier(mem_flags::mem_none);
            UN
            for (int i = 0; i < ST; i++) {
                threadgroup const float *p = xs + (ts + 8 * i + fm) * LD + kk + fn;
                reinterpret_cast<thread float2 &>(a[i].thread_elements()) = float2(p[0], p[1]);
            }
            simdgroup_barrier(mem_flags::mem_none);
            UN
            for (int j = 0; j < SR; j++) {
#if PK
                float2 v = float2(0.0f, 0.0f);
                if (k0 + kk < cols) v = float2(half2(wp[((k0 + kk) / 8 * SR + j) * 32]));
                reinterpret_cast<thread float2 &>(b[j].thread_elements()) = v;
#else
                threadgroup const half *p = ws + (rs + 8 * j + fn) * LD + kk + fm;
                reinterpret_cast<thread float2 &>(b[j].thread_elements()) = float2(float(p[0]), float(p[LD]));
#endif
            }
            simdgroup_barrier(mem_flags::mem_none);
            UN
            for (int i = 0; i < ST; i++) {
                UN
                for (int j = 0; j < SR; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
        }
    }
#endif
    UN
    for (int i = 0; i < ST; i++) {
        int t = t0 + ts + 8 * i + fm;
        if (t >= ntok) continue;
        UN
        for (int j = 0; j < SR; j++) {
            int r = r0 + rs + 8 * j + fn;
            float2 s = reinterpret_cast<thread float2 &>(acc[i][j].thread_elements());
            device float *o = out + (long(t) * long(ostride) + long(obase + r));
            if (r < rows) o[0] = s.x + (hasb != 0 ? bias[r] : 0.0f) + (add != 0 ? o[0] : 0.0f);
            if (r + 1 < rows) o[1] = s.y + (hasb != 0 ? bias[r + 1] : 0.0f) + (add != 0 ? o[1] : 0.0f);
        }
    }
}
