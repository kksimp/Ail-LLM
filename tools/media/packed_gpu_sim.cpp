// Runs the kernels of src/media/packed_gpu.ail as C++: a matrix through `pk_pack`, then `pk_gemm` against the sums in double
// precision. Inputs have exactly the numbers the kernels may read, so the address sanitizer catches a read past them, and
// outputs start as NaN, so a number not written, or written outside its place, fails. Exit status 1 on any.
#define THREADS 32
#include "metal_sim.h"
struct packed_half2 {
    half x, y;
    operator half2() const { return half2(x, y); }
};
typedef float2 packed_float2;
#define simdgroup_half8x8 SgMat<half>
namespace plain {
#include "PK_MSL.h"
}
#undef PK_OUT
#define PK_OUT 1
namespace qkv {
#include "PK_MSL.h"
}
#undef PK_OUT
#define PK_OUT 2
namespace glu {
#include "PK_MSL.h"
}
#include "PK_PACK_MSL.h"
typedef PK_X X;
typedef PK_Q Q;

struct Case { int rows, cols, ntok, wat, ostride, obase; bool bias, add; };

static std::mt19937 rng(5);
static double worst;
static int bad, n;
static void check(double got, double want, double scale, double tol) {
    double e = fabs(got - want) / scale;
    if (!(e < tol)) bad++;
    worst = std::max(worst, e);
    n++;
}
template <class T> static std::vector<T> rnd(size_t n, float s = 1.0f) {
    std::uniform_real_distribution<float> un(-s, s);
    std::vector<T> v(n);
    for (T &e : v) e = T(un(rng));
    return v;
}

// The gated unit: silu(a) * b of a matrix packed in pairs of strips.
static bool gated(int half_, int cols, int ntok) {
    auto w = rnd<half>(2 * size_t(half_) * cols, 0.3f);
    auto x = rnd<X>(size_t(ntok) * cols);
    int len = (half_ + 15) / 16 * 32 * cols;
    std::vector<half> pk(len, half(NAN));
    for (int i = 0; i < len + 5; i++) pk_pack(w.data(), pk.data(), 2 * half_, cols, 0, 0, len, half_, i);
    std::vector<X> out(size_t(ntok) * half_, X(NAN));
    body = [&](uint g, uint t) { glu::pk_gemm(pk.data(), x.data(), out.data(), half_, cols, ntok, g, t); };
    if (!dispatch(((half_ + 15) / 16) * ((ntok + 31) / 32))) return false;
    for (int t = 0; t < ntok; t++)
        for (int r = 0; r < half_; r++) {
            double a = 0, b = 0;
            for (int k = 0; k < cols; k++) {
                a += double(w[size_t(r) * cols + k]) * double(x[size_t(t) * cols + k]);
                b += double(w[size_t(r + half_) * cols + k]) * double(x[size_t(t) * cols + k]);
            }
            check(out[size_t(t) * half_ + r], a / (1 + std::exp(-a)) * b, 1 + fabs(a * b), PK_XH ? 1e-3 : 2e-6);
        }
    return true;
}

// Queries, keys and values of `nt` tokens turned and packed, then their attention, against the sums in double precision.
static bool attention(int nh, int nt, bool bias) {
    const int hd = PK_D, hid = nh * hd, pt = (nt + 31) / 32 * 32;
    auto w = rnd<half>(3 * size_t(hid) * hid, 0.4f);
    auto x = rnd<X>(size_t(nt) * hid);
    auto b = rnd<float>(bias ? 3 * hid : 1);
    std::vector<float> cs(nt * hd / 2), sn(cs.size());
    for (size_t i = 0; i < cs.size(); i++) cs[i] = cosf(0.37f * i), sn[i] = sinf(0.37f * i);
    std::vector<half> pk(w.size(), half(NAN)), k(size_t(pt) * hid, half(NAN)), v(k);
    for (size_t i = 0; i < w.size(); i++) pk_pack(w.data(), pk.data(), 3 * hid, hid, 0, 0, int(w.size()), 0, uint(i));
    std::vector<Q> q(size_t(nt) * hid, Q(NAN));
    body = [&](uint g, uint t) {
        qkv::pk_gemm(pk.data(), x.data(), b.data(), q.data(), k.data(), v.data(), cs.data(), sn.data(), 3 * hid, hid, nt, bias, hid, hd, g, t);
    };
    if (!dispatch(3 * hid / 32 * (pt / 32))) return false;
    std::vector<double> want(3 * size_t(nt) * hid);
    for (int t = 0; t < nt; t++)
        for (int r = 0; r < 3 * hid; r++) {
            double s = bias ? b[r] : 0.0f;
            for (int c = 0; c < hid; c++) s += double(w[size_t(r) * hid + c]) * double(x[size_t(t) * hid + c]);
            want[size_t(t) * 3 * hid + r] = s;
        }
    for (int t = 0; t < nt; t++)
        for (int r = 0; r < 2 * hid; r += 2) {
            int a = t * (hd / 2) + r % hd / 2;
            double &p = want[size_t(t) * 3 * hid + r], &s = want[size_t(t) * 3 * hid + r + 1], u = p * cs[a] - s * sn[a];
            s = s * cs[a] + p * sn[a];
            p = u;
        }
    for (int t = 0; t < nt; t++)
        for (int r = 0; r < hid; r++) check(q[size_t(t) * hid + r], want[size_t(t) * 3 * hid + r], 4, PK_QH ? 2e-3 : 1e-6);
    // past the last token the packed keys and values are zeros, and every number is written
    for (half e : k) bad += std::isnan(float(e));
    for (half e : v) bad += std::isnan(float(e));
    std::vector<X> out(size_t(nt) * hid, X(NAN));
    float scale = 1.0f / sqrtf(hd);
    int rows = 8 * PK_TR;
    body = [&](uint g, uint t) { plain::pk_attn(q.data(), k.data(), v.data(), out.data(), nt, nh, as_type<int>(scale), hid, g, t); };
    if (!dispatch(nh * ((nt + rows - 1) / rows))) return false;
    for (int t = 0; t < nt; t++)
        for (int h = 0; h < nh; h++) {
            std::vector<double> s(nt), o(hd);
            double mx = -1e300, l = 0;
            auto at = [&](int p, int part, int d) { return want[size_t(p) * 3 * hid + part * hid + h * hd + d]; };
            for (int p = 0; p < nt; p++) {
                for (int d = 0; d < hd; d++) s[p] += at(t, 0, d) * at(p, 1, d);
                mx = std::max(mx, s[p] *= scale);
            }
            for (int p = 0; p < nt; p++) {
                double e = std::exp(s[p] - mx);
                l += e;
                for (int d = 0; d < hd; d++) o[d] += e * at(p, 2, d);
            }
            for (int d = 0; d < hd; d++) check(out[size_t(t) * hid + h * hd + d], o[d] / l, 4, PK_QH || PK_XH ? 1e-2 : 5e-3);
        }
    return true;
}

int main() {
    std::uniform_real_distribution<float> un(-1.0f, 1.0f);
    for (Case c : {Case{70, 128, 37, 0, 70, 0, true, false}, Case{64, 96, 32, 16, 64, 0, false, true}, Case{130, 40, 5, 0, 200, 40, true, true},
                   Case{33, 72, 130, 0, 40, 3, true, false}, Case{200, 64, 65, 0, 200, 0, true, true}, Case{1, 8, 1, 0, 1, 0, false, false}}) {
        std::vector<half> w(c.wat + size_t(c.rows) * c.cols);
        for (half &v : w) v = half(un(rng));
        std::vector<X> x(size_t(c.ntok) * c.cols);
        std::vector<float> b(c.bias ? c.rows : 1), out(size_t(c.ntok) * c.ostride, NAN), was(out.size(), 0.0f);
        for (X &v : x) v = X(un(rng));
        for (float &v : b) v = un(rng);
        if (c.add)
            for (size_t i = 0; i < out.size(); i++) {
                int r = int(i % c.ostride) - c.obase;
                if (r >= 0 && r < c.rows) was[i] = out[i] = un(rng);
            }
        int at = 16, len = (c.rows + 31) / 32 * 32 * c.cols;
        std::vector<half> pk(at + len, half(NAN));
        for (int i = 0; i < len + 5; i++) pk_pack(w.data(), pk.data(), c.rows, c.cols, c.wat, at, len, 0, i);
        body = [&](uint g, uint t) {
            plain::pk_gemm(pk.data(), x.data(), b.data(), out.data(), c.rows, c.cols, c.ntok, at, c.bias, c.ostride, c.obase, c.add, g, t);
        };
        if (!dispatch(((c.rows + 31) / 32) * ((c.ntok + 31) / 32))) return 1;
        for (int t = 0; t < c.ntok; t++)
            for (int k = 0; k < c.ostride; k++, n++) {
                int r = k - c.obase;
                float got = out[size_t(t) * c.ostride + k];
                if (r < 0 || r >= c.rows) {
                    bad += !std::isnan(got);
                    continue;
                }
                double s = was[size_t(t) * c.ostride + k] + (c.bias ? b[r] : 0.0f), m = fabs(s) + 1;
                for (int j = 0; j < c.cols; j++) {
                    double q = double(w[c.wat + size_t(r) * c.cols + j]) * double(x[size_t(t) * c.cols + j]);
                    s += q;
                    m += fabs(q);
                }
                double e = fabs(got - s) / m;
                if (!(e < 1e-6)) bad++;
                worst = std::max(worst, e);
            }
    }
    double products = worst;
    if (!gated(48, 40, 37) || !gated(40, 64, 5)) return 1;
    double pairs = worst;
    if (!attention(2, 50, false) || !attention(PK_D == 16 ? 4 : 1, 64, true) || !attention(2, 3, false)) return 1;
    printf("%d numbers, %d bad, largest error %.1e products, %.1e with the gated unit, %.1e with the attention\n", n, bad, products, pairs, worst);
    return bad != 0;
}
