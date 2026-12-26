// The parts of Metal that ail-llm's SIMD-group kernels use, as C++, for the simulators that check them without a GPU
// (demucs_gpu_sim.cpp, q35_gpu_sim.cpp, avae_gpu_sim.cpp, ace_dit_attn_sim.cpp): the threads of a threadgroup, the barriers and Apple's fragment layout are those
// of AIL's tools/gpu/test_flashmx.cpp. Before it, `THREADS` may set the most threads a threadgroup has (128).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <ucontext.h>
#include <vector>
#include <array>
typedef unsigned int uint;
typedef unsigned long ulong;
typedef unsigned short ushort;
typedef _Float16 half;
using std::max;
using std::min;
using std::clamp;
#define kernel
#define device
#define constant const
#define threadgroup
template <class T, class U> static T as_type(U u) { T t; static_assert(sizeof(T) == sizeof(U), "size"); memcpy(&t, &u, sizeof t); return t; }
template <class T> struct V2 {
    T x, y;
    V2() {}
    explicit V2(T a) : x(a), y(a) {}
    V2(T a, T b) : x(a), y(b) {}
    template <class U> explicit V2(V2<U> o) : x(T(o.x)), y(T(o.y)) {}
    T &operator[](int i) { return (&x)[i]; }
    V2 operator*(T s) const { return V2(x * s, y * s); }
    V2 operator*(V2 o) const { return V2(x * o.x, y * o.y); }
    V2 &operator+=(V2 o) { x += o.x; y += o.y; return *this; }
};
typedef V2<float> float2;
typedef V2<half> half2;
struct alignas(16) uint4 {
    uint x, y, z, w;
    uint4() {}
    explicit uint4(uint a) : x(a), y(a), z(a), w(a) {}
    template <class V> explicit uint4(V o) : x(o[0]), y(o[1]), z(o[2]), w(o[3]) {}
    uint operator[](int i) const { return (&x)[i]; }
    uint4 operator&(uint4 o) const { uint4 r; r.x = x & o.x; r.y = y & o.y; r.z = z & o.z; r.w = w & o.w; return r; }
    uint4 operator<<(uint s) const { uint4 r; r.x = x << s; r.y = y << s; r.z = z << s; r.w = w << s; return r; }
};
template <class T> struct alignas(4 * sizeof(T)) V4 {
    union {
        T v[4];
        struct { T x, y, z, w; };
    };
    V4() {}
    explicit V4(T a) { for (T &e : v) e = a; }
    V4(T a, T b, T c, T d) : v{a, b, c, d} {}
    template <class U> explicit V4(const V4<U> &o) { for (int i = 0; i < 4; i++) v[i] = T(o.v[i]); }
    T &operator[](int i) { return v[i]; }
    V4 operator+(V4 o) const { V4 r; for (int i = 0; i < 4; i++) r.v[i] = v[i] + o.v[i]; return r; }
    V4 operator-(V4 o) const { V4 r; for (int i = 0; i < 4; i++) r.v[i] = v[i] - o.v[i]; return r; }
    V4 operator*(V4 o) const { V4 r; for (int i = 0; i < 4; i++) r.v[i] = v[i] * o.v[i]; return r; }
};
typedef V4<float> float4;
typedef V4<half> half4;
typedef V4<ushort> ushort4;
using std::sin;
static inline float4 sin(float4 a) { for (float &e : a.v) e = std::sin(e); return a; }
struct ulong2 {
    ulong x, y;
    ulong2(ulong a, ulong b) : x(a), y(b) {}
};
using std::exp2;
using std::exp;
using std::fabs;
#ifndef THREADS
#define THREADS 128
#endif
#define SGS (THREADS / 32 > 8 ? THREADS / 32 : 8)
namespace mem_flags { enum { mem_none, mem_threadgroup }; }

// The threads of a threadgroup are fibers on one OS thread (ucontext), switched round-robin at each barrier: a barrier holds a
// fiber until all of its group have arrived. A pass of the fibers with no barrier opened and none finished is a deadlock.
struct Bar { int size = 0, count = 0, gen = 0; };
static Bar tgbar, sgbar[SGS];
static ucontext_t sched_ctx, fib_ctx[THREADS > 256 ? THREADS : 256];
static int cur_fiber, progress;
static float xa[SGS][64], xb[SGS][64], xc[SGS][64], xs[SGS][32];
static int my_sg, my_lane;
static void wait(Bar &b) {
    int g = b.gen;
    if (++b.count == b.size) {
        b.count = 0;
        b.gen++;
        progress++;
        return;
    }
    while (b.gen == g) {
        int me = cur_fiber;
        swapcontext(&fib_ctx[me], &sched_ctx);
        my_sg = me / 32;
        my_lane = me % 32;
    }
}
static void threadgroup_barrier(int) { wait(tgbar); }
static void simdgroup_barrier(int) { wait(sgbar[my_sg]); }
static int coord_m() { int l = my_lane, q = l / 4; return (q & 4) + (l / 2) % 4; }
static int coord_n() { int l = my_lane, q = l / 4; return (q & 2) * 2 + (l % 2) * 2; }
static float simd_shuffle_xor(float v, ushort mask) {
    xs[my_sg][my_lane] = v;
    simdgroup_barrier(0);
    float r = xs[my_sg][my_lane ^ mask];
    simdgroup_barrier(0);
    return r;
}
static float simd_sum(float v) {
    xs[my_sg][my_lane] = v;
    simdgroup_barrier(0);
    float r = 0.0f;
    for (float e : xs[my_sg]) r += e;
    simdgroup_barrier(0);
    return r;
}
static float rsqrt(float v) { return 1.0f / std::sqrt(v); }
using std::log;

template <class T> struct SgMat {
    V2<T> e;
    SgMat() {}
    explicit SgMat(T d) {
        int m = coord_m(), n = coord_n();
        e.x = m == n ? d : T(0);
        e.y = m == n + 1 ? d : T(0);
    }
    V2<T> &thread_elements() { return e; }
};
typedef SgMat<float> simdgroup_float8x8;
typedef SgMat<half> simdgroup_half8x8;

template <class T, class P> static void simdgroup_load(SgMat<T> &m, const P *src, long ld, ulong2 o = ulong2(0, 0), bool tr = false) {
    int r = coord_m(), c = coord_n();
    for (int j = 0; j < 2; j++) m.e[j] = tr ? T(src[(o.y + c + j) * ld + o.x + r]) : T(src[(o.y + r) * ld + o.x + c + j]);
}
template <class A, class B, class C> static void simdgroup_multiply_accumulate(SgMat<float> &d, const A &a, const B &b, const C &c) {
    int s = my_sg, m = coord_m(), n = coord_n();
    for (int j = 0; j < 2; j++) {
        xa[s][m * 8 + n + j] = float(j ? a.e.y : a.e.x);
        xb[s][m * 8 + n + j] = float(j ? b.e.y : b.e.x);
        xc[s][m * 8 + n + j] = float(j ? c.e.y : c.e.x);
    }
    simdgroup_barrier(0);
    float r[2];
    for (int j = 0; j < 2; j++) {
        float acc = xc[s][m * 8 + n + j];
        for (int k = 0; k < 8; k++) acc = std::fma(xa[s][m * 8 + k], xb[s][k * 8 + n + j], acc);
        r[j] = acc;
    }
    simdgroup_barrier(0);
    d.e.x = r[0];
    d.e.y = r[1];
}

// 16 x 16 cooperative matrices (AIL's std.gpu.61): every lane holds the whole matrix, and makes and
// stores its 32nd of a sum.
template <class T> struct Coop {
    T e[16][16];
    Coop() {}
    explicit Coop(T v) {
        for (auto &r : e)
            for (T &x : r) x = v;
    }
};
typedef Coop<half> coop_half16x16_a;
typedef Coop<half> coop_half16x16_b;
typedef Coop<float> coop_float16x16_acc;
template <class T> static void coop_load(Coop<T> &m, const T *p, int ld, int cm) {
    for (int r = 0; r < 16; r++)
        for (int c = 0; c < 16; c++) m.e[r][c] = cm ? p[c * ld + r] : p[r * ld + c];
}
template <class T> static void coop_store(const Coop<T> &m, T *p, int ld, int cm) {
    for (int i = my_lane; i < 256; i += 32) p[cm ? i % 16 * ld + i / 16 : i / 16 * ld + i % 16] = m.e[i / 16][i % 16];
}
static void coop_multiply_accumulate(Coop<float> &d, const Coop<half> &a, const Coop<half> &b, const Coop<float> &c) {
    for (int e = my_lane; e < 256; e += 32) {
        float s = c.e[e / 16][e % 16];
        for (int k = 0; k < 16; k++) s = std::fma(float(a.e[e / 16][k]), float(b.e[k][e % 16]), s);
        d.e[e / 16][e % 16] = s;
    }
}
#ifndef THREADS
#define THREADS 128
#endif
static std::function<void(uint, uint)> body;
static bool done[THREADS];

// Runs `body(gid, tid)` for the 128 threads of every threadgroup.
static bool dispatch(int groups) {
    static std::vector<char> stacks(size_t(THREADS) << 18);
    for (int g = 0; g < groups; g++) {
        static int group;
        group = g;
        tgbar = Bar{THREADS};
        for (int s = 0; s < THREADS / 32; s++) sgbar[s] = Bar{32};
        for (int tid = 0; tid < THREADS; tid++) {
            done[tid] = false;
            getcontext(&fib_ctx[tid]);
            fib_ctx[tid].uc_stack.ss_sp = stacks.data() + (size_t(tid) << 18);
            fib_ctx[tid].uc_stack.ss_size = size_t(1) << 18;
            fib_ctx[tid].uc_link = &sched_ctx;
            makecontext(&fib_ctx[tid], (void (*)())+[] {
                int tid = cur_fiber;
                my_sg = tid / 32;
                my_lane = tid % 32;
                body(uint(group), uint(tid));
                done[tid] = true;
                progress++;
            }, 0);
        }
        int left = THREADS, idle = 0;
        while (left > 0) {
            int before = progress;
            for (int tid = 0; tid < THREADS; tid++) {
                if (done[tid]) continue;
                cur_fiber = tid;
                swapcontext(&sched_ctx, &fib_ctx[tid]);
                if (done[tid]) left--;
            }
            idle = progress == before ? idle + 1 : 0;
            if (idle > 2) {
                printf("deadlock in threadgroup %d\n", g);
                return false;
            }
        }
    }
    return true;
}
