// Runs the tensor-core kernels of src/media/flux_coop.ail as C++ and compares them with double-precision references. Every
// lane holds a whole 16 x 16 matrix and loads it from threadgroup memory by itself; a store writes it once a SIMD group.
// Inputs have exactly the numbers a kernel may read (the address sanitizer catches the rest), outputs start as NaN.
#include "metal_sim.h"
static float4 operator+(float4 a, float4 b) { for (int i = 0; i < 4; i++) a[i] += b[i]; return a; }
static float4 operator-(float4 a, float4 b) { for (int i = 0; i < 4; i++) a[i] -= b[i]; return a; }
static float4 operator*(float4 a, float s) { for (int i = 0; i < 4; i++) a[i] *= s; return a; }
static float4 operator/(float4 a, float s) { for (int i = 0; i < 4; i++) a[i] /= s; return a; }
static uint4 operator&(uint4 a, uint4 b) { a.x &= b.x; a.y &= b.y; a.z &= b.z; a.w &= b.w; return a; }
template <class T> struct Coop {
    std::array<T, 256> e;
    Coop() { e.fill(T(NAN)); }
    explicit Coop(T v) { e.fill(v); }
};
typedef Coop<half> coop_half16x16_a;
typedef Coop<half> coop_half16x16_b;
typedef Coop<float> coop_float16x16_acc;
template <class T> static void coop_load(Coop<T> &m, const T *p, int ld, int col) {
    for (int r = 0; r < 16; r++) for (int c = 0; c < 16; c++) m.e[r * 16 + c] = col ? p[c * ld + r] : p[r * ld + c];
}
static void coop_store(const coop_float16x16_acc &m, float *p, int ld, int) {
    if (my_lane == 0) for (int r = 0; r < 16; r++) for (int c = 0; c < 16; c++) p[r * ld + c] = m.e[r * 16 + c];
}
static void coop_multiply_accumulate(coop_float16x16_acc &d, const Coop<half> &a, const Coop<half> &b, const coop_float16x16_acc &c) {
    coop_float16x16_acc o = c;
    for (int i = 0; i < 16; i++) for (int k = 0; k < 16; k++) for (int j = 0; j < 16; j++)
        o.e[i * 16 + j] += float(a.e[i * 16 + k]) * float(b.e[k * 16 + j]);
    d = o;
}
#include "kernels.h"

static std::mt19937 rng(2026);
static float rnd() { return std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng); }
template <class V> struct Arr {
    std::vector<V> d;
    explicit Arr(size_t n) : d(n / 4) {}
    auto *p() { return &d[0][0]; }
};

static int product(int points, int nb, int ic, int oc, int vs) {
    Arr<half4> v(size_t(points) * nb * vs), w(size_t(points) * ic * oc);
    for (size_t e = 0; e < v.d.size() * 4; e++) v.p()[e] = int(e % vs) < ic ? half(rnd()) : half(NAN);
    for (size_t e = 0; e < w.d.size() * 4; e++) w.p()[e] = half(rnd());
    Arr<float4> m(size_t(points) * nb * oc);
    for (size_t e = 0; e < m.d.size() * 4; e++) m.p()[e] = NAN;
    body = [&](uint g, uint t) { wn_coop(v.d.data(), w.d.data(), m.d.data(), nb, ic, oc / 4, vs / 4, g, t, t / 32); };
    if (!dispatch(points * ((nb + 63) / 64) * ((oc + WC_BN - 1) / WC_BN))) return 1 << 20;
    int bad = 0;
    for (int f = 0; f < points; f++) for (int t = 0; t < nb; t++) for (int o = 0; o < oc; o++) {
        double s = 0.0, a = 0.0;
        for (int c = 0; c < ic; c++) {
            double x = double(v.p()[(size_t(f) * nb + t) * vs + c]) * double(w.p()[(size_t(f) * ic + c) * oc + o]);
            s += x;
            a += std::fabs(x);
        }
        if (!(std::fabs(m.p()[(size_t(f) * nb + t) * oc + o] - s) <= 1e-6 + 4e-6 * a)) bad++;
    }
    printf("product tile 64 x %d: %d points of %d blocks, %d of %d channels to %d: %d wrong\n", WC_BN, points, nb, ic, vs, oc, bad);
    return bad;
}

static int matrix(int rows, int cols, int nt, int os, int ob) {
    int wr = FP_GLU ? 2 * rows : rows;
    Arr<half4> w(size_t(wr) * cols), x(size_t(nt) * cols);
    for (size_t e = 0; e < w.d.size() * 4; e++) w.p()[e] = half(0.2f * rnd());
    for (size_t e = 0; e < x.d.size() * 4; e++) x.p()[e] = half(rnd());
#if FP_GLU
    Arr<half4> out(size_t(nt) * os);
#else
    Arr<float4> out(size_t(nt) * os);
#endif
    for (size_t e = 0; e < out.d.size() * 4; e++) out.p()[e] = NAN;
    body = [&](uint g, uint t) { flux_coop_prod(w.d.data(), x.d.data(), out.d.data(), rows, cols, nt, os, ob, g, t, t / 32); };
    if (!dispatch(((nt + 127) / 128) * ((wr + 63) / 64))) return 1 << 20;
    int bad = 0;
    auto dot = [&](int t, int r, double &a) {
        double s = 0.0;
        for (int c = 0; c < cols; c++) {
            double y = double(w.p()[size_t(r) * cols + c]) * double(x.p()[size_t(t) * cols + c]);
            s += y;
            a += std::fabs(y);
        }
        return s;
    };
    for (int t = 0; t < nt; t++) for (int r = 0; r < os; r++) {
        double got = out.p()[size_t(t) * os + r], a = 0.0;
        if (r < ob || r >= ob + rows) {
            if (!std::isnan(got)) bad++;
            continue;
        }
        double s = dot(t, r - ob, a);
        double lim = 1e-6 + 4e-6 * a;
        if (FP_GLU) {
            double b = 0.0, f = dot(t, rows + r - ob, b);
            s = s / (1.0 + std::exp(-s)) * f;
            lim = 1e-3 * std::fabs(s) + 1e-5 * (a + 1.0) * (b + 1.0);
        }
        if (!(std::fabs(got - s) <= lim)) bad++;
    }
    printf("matrix glu %d: %d x %d by %d tokens at %d of %d: %d wrong\n", FP_GLU, rows, cols, nt, ob, os, bad);
    return bad;
}

static int attention(int nkv, int rep, int nq, int pos, int span) {
    int nh = nkv * rep, keys = min(span, pos + nq);
    Arr<float4> q(size_t(nq) * nh * 128), out(size_t(nq) * nh * 128);
    Arr<half4> k(size_t(keys) * nkv * 128), v(size_t(keys) * nkv * 128);
    for (size_t e = 0; e < q.d.size() * 4; e++) q.p()[e] = 3.0f * rnd(), out.p()[e] = NAN;
    for (size_t e = 0; e < k.d.size() * 4; e++) k.p()[e] = half(3.0f * rnd()), v.p()[e] = half(rnd());
    float sc = 1.0f / std::sqrt(128.0f);
    int sb = as_type<int>(sc);
    body = [&](uint g, uint t) { flux_coop_attn(q.p(), k.p(), v.p(), out.p(), nkv, rep, nq, pos, span, sb, g, t, t / 32); };
    if (!dispatch(nh * ((nq + 31) / 32))) return 1 << 20;
    int bad = 0;
    double worst = 0.0;
    for (int t = 0; t < nq; t++) for (int h = 0; h < nh; h++) {
        int seen = min(span, pos + t + 1), kg = h / rep;
        std::vector<double> s(seen);
        double big = -1e300, tot = 0.0;
        for (int p = 0; p < seen; p++) {
            for (int i = 0; i < 128; i++) s[p] += double(q.p()[(size_t(t) * nh + h) * 128 + i]) * double(k.p()[(size_t(p) * nkv + kg) * 128 + i]);
            s[p] *= sc;
            big = max(big, s[p]);
        }
        for (double &x : s) tot += x = std::exp(x - big);
        for (int i = 0; i < 128; i++) {
            double r = 0.0;
            for (int p = 0; p < seen; p++) r += s[p] * double(v.p()[(size_t(p) * nkv + kg) * 128 + i]);
            double err = std::fabs(out.p()[(size_t(t) * nh + h) * 128 + i] - r / tot);
            if (!(err <= (FC_SPLIT ? 3e-6 : 2e-3))) bad++;
            if (!(err <= worst)) worst = std::isnan(err) ? INFINITY : err;
        }
    }
    printf("attention split %d: %d x %d heads, %d queries from %d over %d: %d wrong, largest error %.2g\n", FC_SPLIT, nkv, rep, nq, pos, span, bad, worst);
    return bad;
}

int main() {
    int bad = 0;
    // the upscaler's dense block, its ends, and the image decoder's convolutions (a 1x1 one is a single point)
    int prods[][5] = {{2, 130, 64, 32, 192}, {1, 65, 192, 64, 192}, {2, 9, 4, 64, 4}, {1, 70, 64, 4, 64}, {1, 129, 160, 32, 192}, {1, 64, 32, 256, 32}, {1, 1, 32, 32, 32}};
    for (auto &c : prods) bad += product(c[0], c[1], c[2], c[3], c[4]);
    // rows and tokens that fill their tiles or not, more than one panel, and outputs beside others
    int mats[][5] = {{64, 32, 128, 64, 0}, {100, 96, 130, 228, 64}, {4, 64, 1, 4, 0}, {544, 32, 257, 548, 4}, {32, 64, 65, 40, 8}};
    for (auto &c : mats) bad += matrix(c[0], c[1], c[2], c[3], c[4]);
    // every query sees every key (the transformer), a causal prompt, and padding that sees the prompt only
    int atts[][5] = {{2, 1, 37, 149, 150}, {1, 4, 21, 0, 21}, {2, 2, 5, 69, 70}, {1, 1, 1, 0, 1}, {1, 2, 80, 0, 80}, {1, 1, 16, 63, 64}};
    for (auto &c : atts) bad += attention(c[0], c[1], c[2], c[3], c[4]);
    return bad ? 1 : 0;
}
