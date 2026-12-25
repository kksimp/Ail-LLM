// Runs the kernels of src/media/demucs_gpu_pack.ail as C++ and compares them with double-precision references: weights packed by
// packed_gpu.ail's `pk_pack`, products with every ending (`dmp_mm`), convolutions (`dmp_cv`), the ends of
// the residual branches (`dmp_zs`, `dmp_zr`), and keys and values packed by them through `dmp_attn`.
// Inputs have exactly the numbers the kernels may read, so the address sanitizer catches a read past them, and outputs start as
// NaN, so a number not written, or written outside its place, fails. Exit status 1 on any.
#define THREADS 32
#include "metal_sim.h"
#include "pack.h"
#define DP_IN 0
#define DP_OUT 0
namespace rows_ {
#include "dmp.h"
}
#undef DP_OUT
#undef DP_X
#undef DP_O
#undef DP_UN
#undef DP_EL
#undef DP_NEG
#undef DP_THIN
#undef DP_AT
#define DP_OUT 1
namespace kv_ {
#include "dmp.h"
}
#undef DP_OUT
#undef DP_X
#undef DP_O
#undef DP_UN
#undef DP_EL
#undef DP_NEG
#undef DP_THIN
#undef DP_AT
#define DP_OUT 2
namespace hid_ {
#include "dmp.h"
}
#undef DP_OUT
#undef DP_IN
#undef DP_X
#undef DP_O
#undef DP_UN
#undef DP_EL
#undef DP_NEG
#undef DP_THIN
#undef DP_AT
#define DP_OUT 0
#define DP_IN 1
namespace back_ {
#include "dmp.h"
}

static std::mt19937 rng(7);
static double worst;
static long bad, n;
static void check(double got, double want, double scale, double tol) {
    double e = std::fabs(got - want) / scale;
    if (!(e < tol)) bad++;
    worst = std::max(worst, e);
    n++;
}
template <class T> static std::vector<T> rnd(size_t n, float s) {
    std::uniform_real_distribution<float> un(-s, s);
    std::vector<T> v(n);
    for (T &e : v) e = T(un(rng));
    return v;
}
static std::vector<half> packed(const std::vector<half> &w, int rows, int cols) {
    int len = (rows + 31) / 32 * 32 * cols;
    std::vector<half> p(len, half(NAN));
    for (int i = 0; i < len + 3; i++) pk_pack(w.data(), p.data(), rows, cols, 0, 0, len, 0, i);
    return p;
}

// `mm` over random numbers of its types with `flags`, against the reference.
template <class X, class O, class F> static bool product(F mm, int rows, int cols, int ntok, int flags, double tol) {
    auto w = rnd<half>(size_t(rows) * cols, 0.3f);
    auto pw = packed(w, rows, cols);
    auto x = rnd<X>(size_t(ntok) * cols, 1.0f);
    auto b = rnd<float>(flags & 1 ? rows : 1, 1.0f), sc = rnd<float>(flags & 2 ? rows : 1, 0.5f);
    std::vector<O> out(size_t(ntok) * rows, O(NAN));
    if (flags & 2) out = rnd<O>(out.size(), 1.0f);
    auto was = out;
    body = [&](uint g, uint t) { mm(pw.data(), x.data(), b.data(), out.data(), sc.data(), rows, cols, ntok, flags, g, t); };
    if (!dispatch(((rows + 31) / 32) * ((ntok + 31) / 32))) return false;
    for (int t = 0; t < ntok; t++)
        for (int r = 0; r < rows; r++) {
            double s = flags & 1 ? b[r] : 0.0f, m = 1;
            for (int k = 0; k < cols; k++) {
                double q = double(w[size_t(r) * cols + k]) * double(x[size_t(t) * cols + k]);
                s += q;
                m += std::fabs(q);
            }
            if (flags & 8) s = 0.5 * s * (1 + std::erf(s * 0.70710678118654752));
            size_t at = size_t(t) * rows + r;
            if (flags & 2) s = double(was[at]) + sc[r] * s;
            check(double(out[at]), s, m, tol);
        }
    return true;
}

static bool attention(int nh, int nq, int nk) {
    const int hid = nh * 64, cols = 40, pk = (nk + 31) / 32 * 32;
    auto wk = rnd<half>(size_t(hid) * cols, 0.4f), wv = rnd<half>(wk.size(), 0.4f);
    auto pwk = packed(wk, hid, cols), pwv = packed(wv, hid, cols);
    auto x = rnd<float>(size_t(nk) * cols, 1.0f), q = rnd<float>(size_t(nq) * hid, 2.0f), bk = rnd<float>(hid, 1.0f), bv = rnd<float>(hid, 1.0f);
    std::vector<DP_KT> k(size_t(pk) * hid, DP_KT(NAN)), v(k);
    float none = 0;
    body = [&](uint g, uint t) { kv_::dmp_mm(pwk.data(), x.data(), bk.data(), k.data(), &none, hid, cols, nk, 5, g, t); };
    if (!dispatch(hid / 32 * (pk / 32))) return false;
    body = [&](uint g, uint t) { kv_::dmp_mm(pwv.data(), x.data(), bv.data(), v.data(), &none, hid, cols, nk, 1, g, t); };
    if (!dispatch(hid / 32 * (pk / 32))) return false;
    for (DP_KT e : k) bad += std::isnan(float(e));
    for (DP_KT e : v) bad += std::isnan(float(e));
    std::vector<double> dk(size_t(nk) * hid), dv(dk);
    for (int t = 0; t < nk; t++)
        for (int r = 0; r < hid; r++) {
            double a = bk[r], b = bv[r];
            for (int c = 0; c < cols; c++) {
                a += double(wk[size_t(r) * cols + c]) * x[size_t(t) * cols + c];
                b += double(wv[size_t(r) * cols + c]) * x[size_t(t) * cols + c];
            }
            dk[size_t(t) * hid + r] = a;
            dv[size_t(t) * hid + r] = b;
        }
    std::vector<float> out(size_t(nq) * hid, NAN);
    int rows = 8 * DP_TR;
    body = [&](uint g, uint t) { rows_::dmp_attn(q.data(), k.data(), v.data(), out.data(), nq, nk, nh, as_type<int>(0.125f), g, t); };
    if (!dispatch(nh * ((nq + rows - 1) / rows))) return false;
    for (int t = 0; t < nq; t++)
        for (int h = 0; h < nh; h++) {
            std::vector<double> s(nk);
            double mx = -1e300, l = 0;
            for (int p = 0; p < nk; p++) {
                for (int d = 0; d < 64; d++) s[p] += 0.125 * q[size_t(t) * hid + h * 64 + d] * dk[size_t(p) * hid + h * 64 + d];
                mx = std::max(mx, s[p]);
            }
            for (double &e : s) l += e = std::exp(e - mx);
            for (int d = 0; d < 64; d++) {
                double o = 0;
                for (int p = 0; p < nk; p++) o += s[p] * dv[size_t(p) * hid + h * 64 + d];
                check(out[size_t(t) * hid + h * 64 + d], o / l, 4, KT_HALF ? 2e-3 : 5e-6);
            }
        }
    return true;
}

struct Conv {
    int rows, cin, kh, kw, hin, win, ho, wo, sh, sw, ph, pw, dw = 1, flags = 1, pwid = 0, omy = 1, oay = 0, omx = 1, oax = 0, oh = 0, ow = 0;
};
// The product over the taps of a zero-padded channels-last map; a gated unit's rows are in pairs of strips, as demucs_gpu.ail's
// `dmg_paired` puts them.
static bool conv(Conv c) {
    if (!c.pwid) c.pwid = c.rows, c.oh = c.ho, c.ow = c.wo;
    bool glu = c.flags & 64;
    int cols = c.kh * c.kw * c.cin, nk = c.ho * c.wo, oc = glu ? c.rows / 2 : c.pwid;
    auto w = rnd<half>(size_t(c.rows) * cols, 0.3f);
    auto x = rnd<float>(size_t(c.hin) * c.win * c.cin, 1.0f), b = rnd<float>(c.rows, 1.0f);
    std::vector<half> pw(w);
    std::vector<float> pb(b);
    for (int r = 0; r < c.rows && glu; r++) {
        int from = r / 32 * 16 + r % 16 + r % 32 / 16 * (c.rows / 2);
        std::copy_n(&w[size_t(from) * cols], cols, &pw[size_t(r) * cols]);
        pb[r] = b[from];
    }
    auto pk = packed(pw, c.rows, cols);
    std::vector<float> out(size_t(c.oh) * c.ow * oc, NAN);
    std::vector<double> want(out.size(), NAN), mag(out.size(), 1);
    if (c.flags & 32) out = rnd<float>(out.size(), 1.0f);
    auto was = out;
    body = [&](uint g, uint t) {
        rows_::dmp_cv(pk.data(), x.data(), pb.data(), out.data(), nk, c.rows, c.cin, c.kh, c.kw, c.wo, c.hin, c.win, c.sh, c.sw, c.ph, c.pw, 1, c.dw,
                      c.pwid, c.omy, c.oay, c.omx, c.oax, c.oh, c.ow, c.flags, g, t);
    };
    if (!dispatch(((c.rows + 31) / 32) * ((nk + 31) / 32))) return false;
    for (int t = 0; t < nk; t++) {
        std::vector<double> v(c.rows), m(c.rows, 1);
        for (int r = 0; r < c.rows; r++) {
            v[r] = c.flags & 1 ? b[r] : 0;
            for (int i = 0; i < c.kh; i++)
                for (int j = 0; j < c.kw; j++) {
                    int hi = t / c.wo * c.sh - c.ph + i, wi = t % c.wo * c.sw - c.pw + j * c.dw;
                    if (hi < 0 || hi >= c.hin || wi < 0 || wi >= c.win) continue;
                    for (int k = 0; k < c.cin; k++) {
                        double q = double(w[size_t(r) * cols + (i * c.kw + j) * c.cin + k]) * x[(size_t(hi) * c.win + wi) * c.cin + k];
                        v[r] += q;
                        m[r] += std::fabs(q);
                    }
                }
            if (c.flags & 4) v[r] = 0.5 * v[r] * (1 + std::erf(v[r] * 0.70710678118654752));
        }
        for (int r = 0; r < (glu ? oc : c.rows); r++) {
            int ph = r / c.pwid, y = t / c.wo * c.omy + c.oay + (c.flags & 8 ? ph : 0), xo = t % c.wo * c.omx + c.oax + (c.flags & 8 ? 0 : ph);
            if (y < 0 || y >= c.oh || xo < 0 || xo >= c.ow) continue;
            size_t at = (size_t(y) * c.ow + xo) * oc + r % c.pwid;
            want[at] = (glu ? v[r] / (1 + std::exp(-v[r + oc])) : v[r]) + (c.flags & 32 ? was[at] : 0);
            mag[at] = glu ? m[r] * m[r + oc] : m[r];
        }
    }
    for (size_t e = 0; e < out.size(); e++)
        // a place no key goes to stays as it was
        if (std::isnan(want[e])) bad += !std::isnan(out[e]);
        else check(out[e], want[e], mag[e], 1e-6);
    return true;
}

// The end of a residual branch: a line's statistics out of the parts, then the gated sum onto `y`.
static bool thin(int h, int w, int hid, int c) {
    int rows = 2 * c, wst = (hid + 15) / 16 * 16, np = (w + 31) / 32, nk = h * w;
    auto wt = rnd<half>(size_t(rows) * hid, 0.8f);
    auto x = rnd<float>(size_t(nk) * hid, 1.0f), b = rnd<float>(rows, 2.0f), g = rnd<float>(rows, 1.5f), b2 = rnd<float>(rows, 1.0f), sc = rnd<float>(c, 0.5f);
    auto y = rnd<float>(size_t(nk) * c, 1.0f), was = y;
    std::vector<half> pw(size_t(rows) * wst, half(0.0f));
    for (int r = 0; r < rows; r++) std::copy_n(&wt[size_t(r / 32 * 16 + r % 16 + r % 32 / 16 * c) * hid], hid, &pw[size_t(r) * wst]);
    auto pk = packed(pw, rows, wst);
    std::vector<float> part(2 * h * np, NAN), st(2 * h);
    body = [&](uint a, uint t) { rows_::dmp_zs(pk.data(), x.data(), b.data(), part.data(), w, hid, rows, a, t); };
    if (!dispatch(h * np)) return false;
    std::vector<double> z(size_t(nk) * rows), mean(h), dev(h);
    for (int t = 0; t < nk; t++)
        for (int r = 0; r < rows; r++) {
            double s = b[r];
            for (int k = 0; k < hid; k++) s += double(wt[size_t(r) * hid + k]) * x[size_t(t) * hid + k];
            z[size_t(t) * rows + r] = s;
        }
    for (int l = 0; l < h; l++) {
        size_t len = size_t(w) * rows;
        double m = 0, q = 0, pm = 0, pq = 0;
        for (size_t e = 0; e < len; e++) m += z[l * len + e] / len;
        for (size_t e = 0; e < len; e++) q += (z[l * len + e] - m) * (z[l * len + e] - m) / len;
        for (int k = 0; k < np; k++) pm += part[2 * (l * np + k)] * double(min(32, w - k * 32)) / w;
        for (int k = 0; k < np; k++) {
            double f = double(min(32, w - k * 32)) * rows, d = part[2 * (l * np + k)] - pm;
            pq += (part[2 * (l * np + k) + 1] + f * d * d) / len;
        }
        check(pm, m, 1, 1e-6);
        check(pq, q, q, 1e-6);
        mean[l] = m;
        dev[l] = 1 / std::sqrt(q + 0.00001);
        st[2 * l] = float(mean[l]);
        st[2 * l + 1] = float(dev[l]);
    }
    body = [&](uint a, uint t) {
        rows_::dmp_zr(pk.data(), x.data(), b.data(), y.data(), st.data(), g.data(), b2.data(), sc.data(), w, hid, rows, nk, a, t);
    };
    if (!dispatch((nk + 31) / 32)) return false;
    for (int t = 0; t < nk; t++)
        for (int r = 0; r < c; r++) {
            auto v = [&](int e) { return (z[size_t(t) * rows + e] - mean[t / w]) * dev[t / w] * g[e] + b2[e]; };
            size_t at = size_t(t) * c + r;
            check(y[at], was[at] + sc[r] * v(r) / (1 + std::exp(-v(r + c))), 4, 1e-6);
        }
    return true;
}

int main() {
    for (int f : {0, 1, 3, 9})
        for (auto [r, c, t] : {std::array<int, 3>{70, 48, 37}, {64, 128, 32}, {33, 8, 65}, {1, 16, 1}, {512, 64, 40}})
            if (!product<float, float>(rows_::dmp_mm, r, c, t, f, 1e-6)) return 1;
    double products = worst;
    worst = 0;
    // the encoders' strided convolutions, a branch's dilated one, the rewrites with their gated units, the transposed ones
    for (Conv c : {Conv{96, 48, 8, 1, 32, 5, 8, 5, 4, 1, 2, 0, 1, 5}, Conv{96, 48, 1, 8, 1, 101, 1, 26, 1, 4, 0, 2, 1, 5}, Conv{48, 384, 1, 3, 2, 50, 2, 50, 1, 1, 0, 2, 2},
                   Conv{192, 96, 3, 3, 6, 21, 6, 21, 1, 1, 1, 1, 1, 65}, Conv{96, 48, 1, 3, 1, 130, 1, 130, 1, 1, 0, 1, 1, 65}, Conv{96, 48, 1, 1, 1, 77, 1, 77, 1, 1, 0, 0, 1, 65},
                   Conv{192, 96, 2, 1, 8, 9, 9, 9, 1, 1, 1, 0, 1, 45, 48, 4, -2, 1, 0, 32, 9}, Conv{32, 48, 1, 2, 1, 65, 1, 66, 1, 1, 0, 1, 1, 1, 8, 1, 0, 4, -2, 1, 259}})
        if (!conv(c)) return 1;
    double convs = worst;
    worst = 0;
    if (!thin(3, 40, 6, 48) || !thin(1, 101, 12, 96) || !thin(2, 32, 24, 192) || !thin(2, 7, 48, 384)) return 1;
    double thins = worst;
    worst = 0;
    if (!product<float, DP_HT>(hid_::dmp_mm, 96, 64, 45, 9, HT_HALF ? 1e-3 : 1e-6)) return 1;
    if (!product<DP_HT, float>(back_::dmp_mm, 64, 96, 45, 3, 1e-6)) return 1;
    double hidden = worst;
    worst = 0;
    for (auto [h, q, k] : {std::array<int, 3>{2, 50, 70}, {1, 3, 64}, {3, 33, 5}, {8, 9, 129}})
        if (!attention(h, q, k)) return 1;
    printf("%ld numbers, %ld bad, largest error %.1e products, %.1e convolutions, %.1e branches, %.1e hidden, %.1e attention", n, bad, products, convs, thins, hidden, worst);
    return bad != 0;
}
