// Runs the SIMD-group kernels of the song planner's steps (src/llm/gq3_step.ail) as C++ and compares them with
// double-precision references written from the block layouts and from attention's definition. Outputs start as NaN, so a
// number not written fails. Exit status 1 above the bounds.
#include "metal_sim.h"
typedef unsigned char uchar;
#define thread
template <class T> struct Q4 {
    T v[4];
    Q4() {}
    explicit Q4(T a) { for (T &e : v) e = a; }
    template <class U> explicit Q4(const Q4<U> &o) { for (int i = 0; i < 4; i++) v[i] = T(o.v[i]); }
    template <class U> explicit Q4(const V4<U> &o) { for (int i = 0; i < 4; i++) v[i] = T(o.v[i]); }
};
typedef Q4<uchar> uchar4;
typedef Q4<uchar> packed_uchar4;
typedef Q4<signed char> char4;
typedef Q4<signed char> packed_char4;
typedef Q4<ushort> q4_ushort4;
#define ushort4 q4_ushort4  // not metal_sim.h's, which has no conversion from uchar4
#define OP(o)                                                                                                              \
    static ushort4 operator o(ushort4 a, ushort b) { for (ushort &e : a.v) e = ushort(e o b); return a; }                  \
    static ushort4 operator o(ushort4 a, ushort4 b) { for (int i = 0; i < 4; i++) a.v[i] = ushort(a.v[i] o b.v[i]); return a; }
OP(&) OP(|) OP(<<) OP(>>)
struct F4 : V4<float> {
    using V4<float>::V4;
    template <class U> explicit F4(const Q4<U> &o) { for (int i = 0; i < 4; i++) v[i] = float(o.v[i]); }
};
static F4 operator-(F4 a, float b) { for (float &e : a.v) e -= b; return a; }
static float dot(const F4 &a, const F4 &b) { return a.v[0] * b.v[0] + a.v[1] * b.v[1] + a.v[2] * b.v[2] + a.v[3] * b.v[3]; }
using std::fma;
template <class T, int N> struct vec {
    T v[N];
    vec() {}
    explicit vec(T a) { for (T &e : v) e = a; }
    T &operator[](int i) { return v[i]; }
};
#define VOP(o)                                                                                                             \
    template <int N> static vec<float, N> operator o(vec<float, N> a, const vec<float, N> &b) { for (int i = 0; i < N; i++) a.v[i] = a.v[i] o b.v[i]; return a; } \
    template <int N> static vec<float, N> operator o(vec<float, N> a, float b) { for (int i = 0; i < N; i++) a.v[i] = a.v[i] o b; return a; }
VOP(+) VOP(-) VOP(*) VOP(/)
template <int N> static vec<float, N> &operator+=(vec<float, N> &a, const vec<float, N> &b) { return a = a + b; }
template <int N> static vec<float, N> exp(vec<float, N> a) { for (float &e : a.v) e = std::exp(e); return a; }
template <int N> static vec<float, N> max(vec<float, N> a, const vec<float, N> &b) { for (int i = 0; i < N; i++) a.v[i] = std::max(a.v[i], b.v[i]); return a; }
template <int N> static vec<float, N> simd_sum(vec<float, N> a) { for (float &e : a.v) e = simd_sum(e); return a; }

static std::mt19937 rng(2027);
static float rnd() { return std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng); }
struct Far {
    double top = 0.0, far = 0.0;
    void add(double want, double got) {
        top = std::max(top, std::fabs(want));
        double e = std::fabs(want - got);
        far = std::isnan(e) ? INFINITY : std::max(far, e);
    }
    double value() const { return far / top; }
};
static bool say(const char *what, double e, double bound) {
    printf("%s: %.2g\n", what, e);
    return e < bound;
}

#ifdef MV
#define char signed char
#define float4 F4
#include "mv.h"
#undef float4
#undef char
// A matrix of random blocks and its weights.
struct Mat {
    int rows, cols, rb;
    std::vector<uchar> b;
    std::vector<double> w;
    Mat(int r, int c) : rows(r), cols(c), rb(G3M_FMT == 3 ? c / 256 * 210 : c / 32 * 34), b(size_t(r) * rb), w(size_t(r) * c) {
        for (uchar &e : b) e = uchar(rng());
        for (int i = 0; i < r; i++) {
            uchar *p = &b[size_t(i) * rb];
            double *o = &w[size_t(i) * c];
            if (G3M_FMT == 3) for (int k = 0; k < c / 256; k++, p += 210, o += 256) {
                half d = half(0.01f * rnd());
                memcpy(p + 208, &d, 2);
                for (int e = 0; e < 256; e++) {
                    int n = e / 128, l = e % 32, s = e % 128 / 32;
                    int by = p[64 * n + l + (s % 2) * 32], lo = s < 2 ? by & 15 : by >> 4;
                    int hi = (p[128 + 32 * n + l] >> (2 * s)) & 3;
                    o[e] = double(d) * double((signed char)p[192 + e / 16]) * ((lo | hi << 4) - 32);
                }
            } else for (int k = 0; k < c / 32; k++, p += 34, o += 32) {
                half d = half(0.01f * rnd());
                memcpy(p, &d, 2);
                for (int e = 0; e < 32; e++) o[e] = double(d) * double((signed char)p[2 + e]);
            }
        }
    }
    double dot(int r, const G3M_XT *x) const {
        double s = 0.0;
        for (int c = 0; c < cols; c++) s += w[size_t(r) * cols + c] * double(x[c]);
        return s;
    }
};
int main() {
    bool ok = true;
    const int cols = G3M_FMT == 3 ? 1280 : 1056, nq = 24, nk = 8, ff = 26;
    std::vector<float4> store(size_t(cols) * G3M_NT / 4 + 1);
    G3M_XT *x = (G3M_XT *)store.data();
    for (int i = 0; i < cols * G3M_NT; i++) x[i] = G3M_XT(3.0f * rnd());
    Mat q(nq, cols), k(nk, cols), v(nk, cols), g(ff, cols), u(ff, cols), hd(37, cols);
    auto grid = [](int rows, int per) { return (rows + 4 * per - 1) / (4 * per); };
    for (int res = 0; res < 2; res++) {
        const int r0 = 5, rows = 30, stride = 32;
        std::vector<float> out(stride * G3M_NT, res ? 2.0f : NAN);
        body = [&](uint gid, uint t) { g3m_mv(hd.b.data(), x, out.data(), cols, hd.rb, r0, stride, res, rows, t % 32, t / 32, gid); };
        if (!dispatch(grid(rows, G3M_NR))) return 1;
        Far f;
        for (int t = 0; t < G3M_NT; t++) for (int r = 0; r < rows; r++) f.add(hd.dot(r0 + r, x + t * cols) + (res ? 2.0 : 0.0), out[t * stride + r]);
        ok &= say(res ? "rows added" : "rows", f.value(), 2e-6);
    }
    std::vector<float> oq(nq * G3M_NT, NAN), okk(nk * G3M_NT, NAN), ov(nk * G3M_NT, NAN), gu(ff * G3M_NT, NAN);
    body = [&](uint gid, uint t) {
        g3m_qkv(q.b.data(), k.b.data(), v.b.data(), x, oq.data(), okk.data(), ov.data(), cols, q.rb, nq, nk, t % 32, t / 32, gid);
    };
    if (!dispatch(grid(nq + 2 * nk, G3M_NR))) return 1;
    Far f;
    for (int t = 0; t < G3M_NT; t++) {
        for (int r = 0; r < nq; r++) f.add(q.dot(r, x + t * cols), oq[t * nq + r]);
        for (int r = 0; r < nk; r++) f.add(k.dot(r, x + t * cols), okk[t * nk + r]), f.add(v.dot(r, x + t * cols), ov[t * nk + r]);
    }
    ok &= say("q, k, v", f.value(), 2e-6);
#if G3M_NR % 2 == 0
    body = [&](uint gid, uint t) { g3m_gu(g.b.data(), u.b.data(), x, gu.data(), cols, g.rb, ff, t % 32, t / 32, gid); };
    if (!dispatch(grid(ff, G3M_NR / 2))) return 1;
    Far h;
    for (int t = 0; t < G3M_NT; t++) for (int r = 0; r < ff; r++) {
        double a = g.dot(r, x + t * cols);
        h.add(a / (1.0 + std::exp(-a)) * u.dot(r, x + t * cols), gu[t * ff + r]);
    }
    ok &= say("gate, up", h.value(), 5e-6);
#endif
    return ok ? 0 : 1;
}
#else
#include "walk.h"
static double walk(int nkv, std::vector<int> at) {
    const int hd = 32 * G3W_HP, nh = nkv * G3W_NQ, nt = int(at.size()), w = nkv * hd;
    const int maxn = *std::max_element(at.begin(), at.end()) + 2;
    auto noise = [](size_t n, float f) { std::vector<float> r(n); for (float &e : r) e = f * rnd(); return r; };
    auto qb = noise(nt * nh * hd, 3.0f), kb = noise(nt * w, 3.0f), vb = noise(nt * w, 1.0f), qn = noise(hd, 2.0f), kn = noise(hd, 2.0f);
    std::vector<float> rope(size_t(maxn) * hd), out(qb.size(), NAN);
    for (int p = 0; p < maxn; p++) for (int i = 0; i < hd / 2; i++) {
        double a = p * std::pow(1e6, -2.0 * i / hd);
        rope[p * hd + i] = float(std::cos(a)), rope[p * hd + hd / 2 + i] = float(std::sin(a));
    }
    std::vector<G3W_KT> kc(size_t(nt) * maxn * w, G3W_KT(NAN)), vc(kc);
    std::vector<int> tp;
    // Stream t of token t is nt - 1 - t; its cache holds numbers before the token's position and NaN from there on.
    for (int t = 0; t < nt; t++) {
        tp.push_back(nt - 1 - t), tp.push_back(at[t]);
        for (int i = 0; i < at[t] * w; i++) kc[size_t(nt - 1 - t) * maxn * w + i] = G3W_KT(2.0f * rnd()), vc[size_t(nt - 1 - t) * maxn * w + i] = G3W_KT(rnd());
    }
    float eps = 1e-6f, scale = 1.0f / std::sqrt(float(hd));
    body = [&](uint gid, uint t) {
        g3w_attn(qb.data(), kb.data(), vb.data(), qn.data(), kn.data(), rope.data(), tp.data(), kc.data(), vc.data(), out.data(), nkv,
            maxn, as_type<int>(scale), as_type<int>(eps), gid, t / 32, t % 32);
    };
    if (!dispatch(nt * nkv)) return INFINITY;
    auto turn = [&](const float *x, const float *n, int pos) {
        std::vector<double> y(hd), r(hd);
        double s = 0.0;
        for (int i = 0; i < hd; i++) s += double(x[i]) * x[i];
        for (int i = 0; i < hd; i++) y[i] = x[i] / std::sqrt(s / hd + eps) * n[i];
        for (int i = 0; i < hd / 2; i++) {
            double c = rope[pos * hd + i], z = rope[pos * hd + hd / 2 + i];
            r[i] = y[i] * c - y[i + hd / 2] * z, r[i + hd / 2] = y[i + hd / 2] * c + y[i] * z;
        }
        return r;
    };
    Far f, fc;
    for (int t = 0; t < nt; t++) for (int kh = 0; kh < nkv; kh++) {
        size_t base = size_t(nt - 1 - t) * maxn * w + kh * hd;
        auto kk = turn(&kb[t * w + kh * hd], kn.data(), at[t]);
        for (int i = 0; i < hd; i++) fc.add(kk[i], kc[base + size_t(at[t]) * w + i]), fc.add(vb[t * w + kh * hd + i], vc[base + size_t(at[t]) * w + i]);
        for (int e = 0; e < G3W_NQ; e++) {
            size_t o = (size_t(t) * nh + kh * G3W_NQ + e) * hd;
            auto q = turn(&qb[o], qn.data(), at[t]);
            std::vector<double> s(at[t] + 1);
            double mx = -INFINITY, tot = 0.0;
            for (int p = 0; p <= at[t]; p++) {
                for (int i = 0; i < hd; i++) s[p] += scale * q[i] * (p == at[t] ? kk[i] : double(kc[base + size_t(p) * w + i]));
                mx = std::max(mx, s[p]);
            }
            for (double &x : s) tot += x = std::exp(x - mx);
            for (int i = 0; i < hd; i++) {
                double a = 0.0;
                for (int p = 0; p <= at[t]; p++) a += s[p] * (p == at[t] ? double(vb[t * w + kh * hd + i]) : double(vc[base + size_t(p) * w + i]));
                f.add(a / tot, out[o + i]);
            }
        }
    }
    return std::max(f.value(), sizeof(G3W_KT) == 2 ? fc.value() * 0.01 : fc.value());
}
int main() {
    bool ok = true;
    for (auto &at : std::vector<std::vector<int>>{{0}, {0, 7}, {15, 16}, {33, 5}, {200, 131}}) {
        char what[64];
        snprintf(what, sizeof what, "attention at %d and %d", at[0], at.back());
        ok &= say(what, walk(2, at), 1e-5);
    }
    return ok ? 0 : 1;
}
#endif
