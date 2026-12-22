// Runs the SIMD-group kernels of a prompt's pass of `--gpu-token q35` (src/llm/gq35.ail, gq35_pass.ail) as C++ and compares
// them with double-precision references written from their definitions: `q35_attn_fl` with gated softmax attention,
// `q35_conv_pre` and `q35_gdn_simd` after it with the convolution and the delta rule a token at a time. Outputs start as
// NaN, so a number not written fails. Exit status 1 above the bounds.
#include "metal_sim.h"
#define Q35_XT half
#define Q35_XT4 half4
#define Q35_NQ 4
#define Q35_T8 64
#define Q35_PER 4
#define Q35_GR 4
#define Q35_PRE 1
#include "kernels.h"

static std::mt19937 rng(2026);
static float rnd() { return std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng); }
template <class T> static std::vector<T> noise(size_t n, float f = 1.0f) {
    std::vector<T> v(n);
    for (T &e : v) e = T(f * rnd());
    return v;
}
static double gate(double z) { return 1.0 / (1.0 + std::exp(-z)); }

// The largest difference over the reference's largest number.
struct Far {
    double top = 0.0, far = 0.0;
    void add(double want, double got) {
        top = max(top, std::fabs(want));
        double e = std::fabs(want - got);
        far = std::isnan(e) ? INFINITY : max(far, e);
    }
    double value() const { return far / top; }
};

static double attention(int pos0, int nt, int nkv) {
    const int hd = FL_D, nh = 4 * nkv, maxn = pos0 + nt;
    auto q = noise<float>(size_t(nt) * nh * hd, 3.0f), g = noise<float>(size_t(nt) * nh * hd, 3.0f);
    std::vector<half4> ka(size_t(maxn) * nkv * hd / 4), va(ka.size());
    half *k = (half *)ka.data(), *v = (half *)va.data();
    for (size_t e = 0; e < ka.size() * 4; e++) k[e] = half(3.0f * rnd()), v[e] = half(rnd());
    std::vector<half> out(q.size(), half(NAN));
    float scale = 1.0f / std::sqrt(float(hd));
    int sb = as_type<int>(scale);
    body = [&](uint gid, uint t) {
        q35_attn_fl(q.data(), k, v, g.data(), nullptr, out.data(), pos0, nh, nkv, hd, maxn, sb, nt, gid, t, t / 32, t % 32);
    };
    if (!dispatch((nt * 4 + 31) / 32 * nkv)) return INFINITY;
    Far f;
    for (int t = 0; t < nt; t++) for (int h = 0; h < nh; h++) {
        const float *qr = &q[(size_t(t) * nh + h) * hd];
        std::vector<double> s(pos0 + t + 1);
        double mx = -INFINITY, tot = 0.0;
        for (size_t p = 0; p < s.size(); p++) {
            for (int e = 0; e < hd; e++) s[p] += double(scale) * qr[e] * double(k[(p * nkv + h / 4) * hd + e]);
            mx = max(mx, s[p]);
        }
        for (double &e : s) tot += e = std::exp(e - mx);
        for (int e = 0; e < hd; e++) {
            double o = 0.0;
            for (size_t p = 0; p < s.size(); p++) o += s[p] * double(v[(p * nkv + h / 4) * hd + e]);
            size_t at = (size_t(t) * nh + h) * hd + e;
            f.add(o / tot * gate(g[at]), double(out[at]));
        }
    }
    return f.value();
}

static double delta(int nt, int nk, int nv) {
    const int hk = 32 * Q35_PER, hv = 128, conv = 2 * nk * hk + nv * hv, rs = conv + nv * hv + 2 * nv, bo = conv + nv * hv;
    auto raw = noise<float>(size_t(nt) * rs, 3.0f), hist = noise<float>(3 * conv), cw = noise<float>(4 * conv);
    auto dt = noise<float>(nv), A = noise<float>(nv);
    for (float &e : dt) e -= 3.0f;
    for (float &e : A) e -= 1.5f;
    auto S = noise<half>(size_t(nv) * hv * hk);
    std::vector<double> s(S.begin(), S.end());
    auto was = raw, h0 = hist;
    std::vector<float> cv(size_t(nt) * conv, NAN), o(size_t(nt) * nv * hv, NAN);
    body = [&](uint gid, uint t) {
        q35_conv_pre(raw.data(), hist.data(), cw.data(), cv.data(), dt.data(), A.data(), conv, nt, rs, nk, nv, hk, bo, gid * hk + t, t / 32);
    };
    if (hk != THREADS || !dispatch((conv + nt * nv + hk - 1) / hk)) return INFINITY;
    body = [&](uint gid, uint t) {
        q35_gdn_simd(cv.data(), raw.data(), dt.data(), A.data(), S.data(), o.data(), nk, nv, hk, hv, nt, conv, rs, bo, gid * 128 + t, t % 32);
    };
    if (!dispatch(nv * hv / Q35_GR * 32 / 128)) return INFINITY;
    Far fo, fs, fh;
    std::vector<double> x(conv), y(hv);
    auto in = [&](int t, int c) { return double(t < 0 ? h0[(t + 3) * conv + c] : was[size_t(t) * rs + c]); };
    for (int t = 0; t < nt; t++) {
        for (int c = 0; c < conv; c++) {
            double z = 0.0;
            for (int i = 0; i < 4; i++) z += cw[4 * c + i] * in(t - 3 + i, c);
            x[c] = z * gate(z);
        }
        for (int h = 0; h < nv; h++) {
            const double *q = &x[h / (nv / nk) * hk], *k = q + nk * hk;
            double qq = 1e-6, kk = 1e-6;
            for (int e = 0; e < hk; e++) qq += q[e] * q[e], kk += k[e] * k[e];
            double qf = 1.0 / std::sqrt(qq * hk), kf = 1.0 / std::sqrt(kk);
            double g = std::exp(A[h] * std::log1p(std::exp(double(was[size_t(t) * rs + bo + nv + h]) + dt[h])));
            double beta = gate(was[size_t(t) * rs + bo + h]);
            for (int j = 0; j < hv; j++) {
                double *r = &s[(size_t(h) * hv + j) * hk], kv = 0.0, sum = 0.0;
                for (int e = 0; e < hk; e++) kv += (r[e] *= g) * k[e] * kf;
                double d = (x[2 * nk * hk + h * hv + j] - kv) * beta;
                for (int e = 0; e < hk; e++) sum += (r[e] += d * k[e] * kf) * q[e] * qf;
                fo.add(sum, o[(size_t(t) * nv + h) * hv + j]);
            }
        }
    }
    for (size_t e = 0; e < s.size(); e++) fs.add(s[e], double(S[e]));
    for (int i = 0; i < 3; i++) for (int c = 0; c < conv; c++) fh.add(in(nt - 3 + i, c), hist[i * conv + c]);
    return max(fo.value() * 1e3, max(fs.value(), fh.value() * 1e3));
}

int main() {
    bool ok = true;
    for (auto [p, n, kv] : {std::array<int, 3>{0, 64, 2}, {64, 64, 1}, {192, 6, 4}, {0, 1, 1}, {300, 19, 2}, {15, 2, 1}}) {
        double e = attention(p, n, kv);
        printf("attention, %d tokens at %d, heads of %d: %.2g\n", n, p, FL_D, e);
        ok = ok && e < 2e-3;
    }
    for (auto [n, k, v] : {std::array<int, 3>{64, 2, 4}, {6, 1, 2}, {19, 2, 2}, {1, 1, 1}}) {
        double e = delta(n, k, v);
        printf("delta rule, %d tokens, %d and %d heads: %.2g\n", n, k, v, e);
        ok = ok && e < 1e-3;
    }
    printf("%s\n", ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}
