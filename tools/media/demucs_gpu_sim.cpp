// Runs the kernels of src/media/demucs_gpu_simd.ail as C++ and compares them with double-precision references written from
// their definitions: `dmg_mm` with the product over the taps of a zero-padded channels-last map, `dmg_fl` with softmax
// attention. The threads of a threadgroup, the barriers and Apple's fragment layout are those of AIL's
// tools/gpu/test_flashmx.cpp. Inputs have exactly the numbers the kernels may read, so the address sanitizer catches a read
// past them, and outputs start as NaN, so a number not written fails. Exit status 1 above the bounds.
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
};
typedef V2<float> float2;
typedef V2<half> half2;
struct alignas(16) uint4 {
    uint x, y, z, w;
    uint4() {}
    explicit uint4(uint a) : x(a), y(a), z(a), w(a) {}
};
template <class T> struct alignas(4 * sizeof(T)) V4 {
    T v[4];
    V4() {}
    explicit V4(T a) { for (T &e : v) e = a; }
    template <class U> explicit V4(const V4<U> &o) { for (int i = 0; i < 4; i++) v[i] = T(o.v[i]); }
    T &operator[](int i) { return v[i]; }
};
typedef V4<float> float4;
typedef V4<half> half4;
struct ulong2 {
    ulong x, y;
    ulong2(ulong a, ulong b) : x(a), y(b) {}
};
using std::exp2;
using std::exp;
using std::fabs;
namespace mem_flags { enum { mem_none, mem_threadgroup }; }

// The threads of a threadgroup are fibers on one OS thread (ucontext), switched round-robin at each barrier: a barrier holds a
// fiber until all of its group have arrived. A pass of the fibers with no barrier opened and none finished is a deadlock.
struct Bar { int size = 0, count = 0, gen = 0; };
static Bar tgbar, sgbar[8];
static ucontext_t sched_ctx, fib_ctx[256];
static int cur_fiber, progress;
static float xa[8][64], xb[8][64], xc[8][64], xs[8][32];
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
#include "kernels.h"

static const int THREADS = 128;
static std::function<void(uint, uint)> body;
static bool done[THREADS];

// Runs `body(gid, tid)` for the 128 threads of every threadgroup.
static bool dispatch(int groups) {
    static std::vector<char> stacks(size_t(THREADS) << 18);
    for (int g = 0; g < groups; g++) {
        static int group;
        group = g;
        tgbar = Bar{THREADS};
        for (int s = 0; s < 4; s++) sgbar[s] = Bar{32};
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

struct Prod {
    const char *name;
    int heads, cin, kh, kw, hin, win, ho, wo;
    int sh = 1, sw = 1, ph = 0, pw = 0, dh = 1, dw = 1, pwid = 0, omy = 1, oay = 0, omx = 1, oax = 0, oh = 0, ow = 0, flags = 1, xs = 0;
};

static std::mt19937 rng(2026);
static float rnd() { return std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng); }

static int product(Prod p, double &worst) {
    if (!p.pwid) p.pwid = p.heads, p.oh = p.ho, p.ow = p.wo;
    if (!p.xs) p.xs = p.cin;
    int kk = p.kh * p.kw * p.cin, wst = (kk + 15) / 16 * 16, n = p.ho * p.wo;
    std::vector<DM_WT4> wa(size_t(p.heads) * wst / 4, DM_WT4(DM_WT(0)));
    std::vector<float4> xa4((size_t(p.hin) * p.win * p.xs + 3) / 4);
    DM_WT *w = (DM_WT *)wa.data();
    float *x = (float *)xa4.data();
    std::vector<float> bias(p.heads), out(size_t(p.oh) * p.ow * p.pwid, NAN);
    for (int h = 0; h < p.heads; h++) {
        bias[h] = rnd();
        for (int k = 0; k < kk; k++) w[size_t(h) * wst + k] = DM_WT(rnd());
    }
    // short of a multiple of four, the numbers past the input are NaN: read, they spoil the output
    for (size_t e = 0; e < xa4.size() * 4; e++) x[e] = e < size_t(p.hin) * p.win * p.xs && int(e % p.xs) < p.cin ? rnd() : NAN;
    // a sum onto what the output holds
    std::vector<float> was(out.size());
    if (p.flags & 32) for (size_t e = 0; e < out.size(); e++) was[e] = out[e] = rnd();
    int gr = ((n + 63) / 64) * ((p.heads + DM_BN - 1) / DM_BN);
    int xs = p.xs, ost = p.pwid;
    body = [&](uint g, uint t) {
        dmg_mm(w, x, bias.data(), out.data(), n, p.heads, kk, p.cin, p.kw, p.wo, p.hin, p.win, p.sh, p.sw, p.ph, p.pw, p.dh, p.dw,
               xs, wst, ost, p.pwid, p.omy, p.oay, p.omx, p.oax, p.oh, p.ow, p.flags, g, t, t / 32, t % 32);
    };
    if (!dispatch(gr)) return 1 << 20;
    std::vector<double> want(out.size(), NAN), mag(out.size(), 0.0);
    for (int r = 0; r < p.ho; r++) for (int c = 0; c < p.wo; c++) for (int h = 0; h < p.heads; h++) {
        int phase = h / p.pwid;
        int y = r * p.omy + p.oay + (p.flags & 8 ? phase : 0), xo = c * p.omx + p.oax + (p.flags & 8 ? 0 : phase);
        if (y < 0 || y >= p.oh || xo < 0 || xo >= p.ow) continue;
        double s = p.flags & 1 ? bias[h] : 0.0, a = std::fabs(s);
        for (int i = 0; i < p.kh; i++) for (int j = 0; j < p.kw; j++) {
            int hi = r * p.sh - p.ph + i * p.dh, wi = c * p.sw - p.pw + j * p.dw;
            if (hi < 0 || hi >= p.hin || wi < 0 || wi >= p.win) continue;
            for (int k = 0; k < p.cin; k++) {
                float xv = x[(size_t(hi) * p.win + wi) * p.xs + k];
                double pr = double(w[size_t(h) * wst + size_t(i * p.kw + j) * p.cin + k]) * double(DM_XH ? float(half(xv)) : xv);
                s += pr;
                a += std::fabs(pr);
            }
        }
        if (p.flags & 4) s = 0.5 * s * (1.0 + std::erf(s * 0.70710678118654752));
        size_t at = (size_t(y) * p.ow + xo) * p.pwid + h % p.pwid;
        if (p.flags & 32) s += was[at];
        want[at] = s;
        mag[at] = a;
    }
    int bad = 0;
    for (size_t e = 0; e < out.size(); e++) {
        // a place no key goes to stays as it was
        if (std::isnan(want[e]) && std::isnan(out[e])) continue;
        double err = std::fabs(out[e] - want[e]);
        if (!(err <= 1e-6 + 4e-7 * mag[e])) bad++;
        if (!(err <= worst)) worst = std::isnan(err) ? INFINITY : err;
    }
    if (bad) printf("%s: %d of %zu wrong\n", p.name, bad, out.size());
    return bad;
}

static int attention(int nq, int nk, int heads, double &worst) {
    int c = heads * 64;
    std::vector<float4> qa(size_t(nq) * c / 4), ka(size_t(nk) * c / 4), va(size_t(nk) * c / 4);
    float *q = (float *)qa.data(), *k = (float *)ka.data(), *v = (float *)va.data();
    for (int e = 0; e < nq * c; e++) q[e] = 3.0f * rnd();
    for (int e = 0; e < nk * c; e++) k[e] = 3.0f * rnd(), v[e] = rnd();
    std::vector<float> out(size_t(nq) * c, NAN);
    int sb = as_type<int>(0.125f);
    body = [&](uint g, uint t) { dmg_fl(q, k, v, out.data(), nq, nk, heads, sb, g, t, t / 32, t % 32); };
    if (!dispatch((nq + DM_FRPT - 1) / DM_FRPT * heads)) return 1 << 20;
    int bad = 0;
    for (int t = 0; t < nq; t++) for (int h = 0; h < heads; h++) {
        std::vector<double> s(nk);
        double mx = -INFINITY, tot = 0.0;
        for (int p = 0; p < nk; p++) {
            for (int e = 0; e < 64; e++) s[p] += 0.125 * q[t * c + h * 64 + e] * double(k[p * c + h * 64 + e]);
            mx = max(mx, s[p]);
        }
        for (double &e : s) tot += e = std::exp(e - mx);
        for (int e = 0; e < 64; e++) {
            double o = 0.0;
            for (int p = 0; p < nk; p++) o += s[p] * v[p * c + h * 64 + e];
            double err = std::fabs(out[t * c + h * 64 + e] - o / tot);
            if (!(err <= 2e-5)) bad++;
            if (!(err <= worst)) worst = std::isnan(err) ? INFINITY : err;
        }
    }
    if (bad) printf("attention nq %d nk %d heads %d: %d wrong\n", nq, nk, heads, bad);
    return bad;
}

int main() {
    Prod ps[] = {
        {.name = "encoder, frequency", .heads = 48, .cin = 4, .kh = 8, .kw = 1, .hin = 64, .win = 7, .ho = 16, .wo = 7, .sh = 4, .sw = 1, .ph = 2, .pw = 0, .flags = 5},
        {.name = "encoder 2, frequency", .heads = 96, .cin = 48, .kh = 8, .kw = 1, .hin = 32, .win = 5, .ho = 8, .wo = 5, .sh = 4, .sw = 1, .ph = 2, .pw = 0, .flags = 5},
        {.name = "encoder, time", .heads = 48, .cin = 2, .kh = 1, .kw = 8, .hin = 1, .win = 402, .ho = 1, .wo = 101, .sh = 1, .sw = 4, .ph = 0, .pw = 2, .flags = 5},
        {.name = "encoder 2, time", .heads = 96, .cin = 48, .kh = 1, .kw = 8, .hin = 1, .win = 101, .ho = 1, .wo = 26, .sh = 1, .sw = 4, .ph = 0, .pw = 2, .flags = 5},
        {.name = "branch, dilation 1", .heads = 6, .cin = 48, .kh = 1, .kw = 3, .hin = 3, .win = 40, .ho = 3, .wo = 40, .pw = 1},
        {.name = "branch, dilation 2", .heads = 24, .cin = 192, .kh = 1, .kw = 3, .hin = 2, .win = 50, .ho = 2, .wo = 50, .pw = 2, .dw = 2},
        {.name = "branch, 1 x 1 of 6", .heads = 96, .cin = 6, .kh = 1, .kw = 1, .hin = 3, .win = 41, .ho = 3, .wo = 41},
        {.name = "branch, 1 x 1 of 12", .heads = 192, .cin = 12, .kh = 1, .kw = 1, .hin = 2, .win = 41, .ho = 2, .wo = 41},
        {.name = "branch, 1 x 1 of 24", .heads = 384, .cin = 24, .kh = 1, .kw = 1, .hin = 1, .win = 41, .ho = 1, .wo = 41},
        {.name = "rewrite 3 x 3", .heads = 192, .cin = 96, .kh = 3, .kw = 3, .hin = 6, .win = 21, .ho = 6, .wo = 21, .ph = 1, .pw = 1},
        {.name = "rewrite 1 x 3", .heads = 96, .cin = 48, .kh = 1, .kw = 3, .hin = 1, .win = 130, .ho = 1, .wo = 130, .pw = 1},
        {.name = "transposed, frequency", .heads = 4 * 48, .cin = 96, .kh = 2, .kw = 1, .hin = 8, .win = 9, .ho = 9, .wo = 9, .ph = 1, .pwid = 48, .omy = 4, .oay = -2, .oh = 32, .ow = 9, .flags = 13},
        {.name = "transposed, time", .heads = 4 * 8, .cin = 48, .kh = 1, .kw = 2, .hin = 1, .win = 65, .ho = 1, .wo = 66, .pw = 1, .pwid = 8, .omx = 4, .oax = -2, .oh = 1, .ow = 259, .flags = 1},
        {.name = "linear", .heads = 512, .cin = 512, .kh = 1, .kw = 1, .hin = 1, .win = 70, .ho = 1, .wo = 70, .flags = 5},
        {.name = "aligner, sum", .heads = 768, .cin = 768, .kh = 1, .kw = 1, .hin = 1, .win = 65, .ho = 1, .wo = 65, .flags = 33},
        {.name = "aligner, conv by 2", .heads = 512, .cin = 512, .kh = 1, .kw = 3, .hin = 1, .win = 81, .ho = 1, .wo = 40, .sw = 2, .flags = 4},
        {.name = "aligner, conv into later rows", .heads = 128, .cin = 64, .kh = 1, .kw = 2, .hin = 1, .win = 80, .ho = 1, .wo = 40, .sw = 2, .pwid = 128, .oax = 7, .oh = 1, .ow = 47, .flags = 0},
        {.name = "aligner, positions", .heads = 48, .cin = 48, .kh = 1, .kw = 128, .hin = 1, .win = 167, .ho = 1, .wo = 40, .xs = 768},
        {.name = "linear, no bias", .heads = 384, .cin = 512, .kh = 1, .kw = 1, .hin = 1, .win = 65, .ho = 1, .wo = 65, .flags = 0},
    };
    int bad = 0;
    double wp = 0.0, wa = 0.0;
    for (const Prod &p : ps) bad += product(p, wp);
    for (auto [q, k, h] : {std::array<int, 3>{70, 131, 8}, {33, 64, 2}, {1, 1, 1}, {64, 16, 3}, {9, 200, 8}}) bad += attention(q, k, h, wa);
    printf("BN %d WM %d XH %d PF %d FBK %d FTR %d WF %d: %s, largest error %.3g (products) %.3g (attention)\n", DM_BN, DM_WM, DM_XH, DM_PF,
           DM_FBK, DM_FTR, DM_WF, bad ? "FAIL" : "ok", wp, wa);
    return bad ? 1 : 0;
}
