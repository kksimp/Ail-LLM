// Runs `av_mm` of src/media/acevae_gpu_simd.ail, or with AC_BM defined `av_coop` of acevae_gpu_coop.ail, as C++ and compares it with a double-precision reference written from the
// definition of the job (std.gpu.67 with the weight norm's scales apart), on the shapes of the music VAE's layers. Inputs
// have exactly the numbers the kernel may read, so the address sanitizer catches a read past them, and outputs start as
// NaN, so a number not written fails. Exit status 1 above the bound.
#ifdef AC_BM
#define THREADS 256
#define AV_BM AC_BM
#define AV_BN AC_BN
#define AV_WF AC_WF
#endif
#include "metal_sim.h"
#include "kernels.h"
#ifdef AC_BM
typedef ushort AV_W;
#endif

// the error allowed, of the sum of a number's terms' magnitudes
#if defined(AC_BM) && !AC_SPLIT
#define BOUND 3e-4
#else
#define BOUND 6e-7
#endif
static std::mt19937 rng(2026);
static float rnd() { return std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng); }

// A conv of `taps` taps by `stride`, or with `up` a transposed conv by `up` of two input rows a key.
struct Case { const char *name; int ic, oc, taps, stride, dil, rows, up, flags; };

static int one(const Case &c, double &worst) {
    int ch = c.ic, kk = (c.up ? 2 : c.taps) * ch, wst = (kk + 15) / 16 * 16, heads = c.up ? c.up * c.oc : c.oc;
    int pad = c.up ? 1 : (c.taps - 1) / 2 * c.dil + (c.stride > 1 ? 1 : 0);
    int n = c.up ? c.rows + 1 : (c.rows + 2 * pad - c.dil * (c.taps - 1) - 1) / c.stride + 1;
    int om = c.up ? c.up : 1, oa = c.up ? -c.up / 2 : 0, orows = c.up ? c.rows * c.up : n, pw = c.oc, ost = c.oc;
    int step = c.stride * ch, rj = c.dil * ch, xbase = 0, flags = c.flags;
    std::vector<float4> xa((size_t(c.rows + 2 * pad) * ch + 3) / 4), wa(size_t(heads) * wst / 4), sna(ch / 4 + 1), snb(ch / 4 + 1), sca(max(heads, ch) / 4 + 1);
    float *x = (float *)xa.data(), *sa = (float *)sna.data(), *sib = (float *)snb.data(), *sc = (float *)sca.data();
    AV_W *w = (AV_W *)wa.data();
    for (size_t e = 0; e < xa.size() * 4; e++) x[e] = e < size_t(c.rows + 2 * pad) * ch ? 0.0f : NAN;
    for (int e = 0; e < c.rows * ch; e++) x[pad * ch + e] = 2.0f * rnd();
    for (size_t e = 0; e < size_t(heads) * wst; e++) {
        float v = int(e % wst) < kk ? rnd() : 0.0f;
#if AV_WF == 2
        w[e] = as_type<AV_W>(half(v));
#elif AV_WF
        w[e] = AV_W(v);
#else
        w[e] = ushort(as_type<uint>(v) >> 16);
#endif
    }
    auto wv = [&](size_t e) {
#if AV_WF == 2
        return double(as_type<half>(w[e]));
#elif AV_WF
        return double(w[e]);
#else
        return double(as_type<float>(uint(w[e]) << 16));
#endif
    };
    for (int e = 0; e < ch; e++) sa[e] = 1.0f + rnd(), sib[e] = 1.5f + rnd();
    for (int e = 0; e < max(heads, ch); e++) sc[e] = 1.0f + 0.5f * rnd();
    std::vector<float> bias(heads), out(size_t(orows) * ost, NAN);
    for (float &b : bias) b = rnd();
    std::vector<float> was(out.size(), 0.0f);
    std::vector<float4> resa(flags & 32 ? out.size() / 4 + 1 : 0);
    if (flags & 32) {
        sc = (float *)resa.data();
        for (size_t e = 0; e < out.size(); e++) was[e] = sc[e] = rnd();
    }
    if (flags & 2) for (size_t e = 0; e < out.size(); e++) was[e] = out[e] = rnd();
    body = [&](uint g, uint t) {
#ifdef AC_BM
        av_coop(w, x, bias.data(), sa, sib, sc, out.data(), n, heads, kk, step, xbase, ch, rj, ost, om, oa, orows, flags, pw, wst, g, t, t / 32);
#else
        av_mm(w, x, bias.data(), sa, sib, sc, out.data(), n, heads, kk, step, xbase, ch, rj, ost, om, oa, orows, flags, pw, wst, g, t, t / 32, t % 32);
#endif
    };
    if (!dispatch(((n + AV_BM - 1) / AV_BM) * ((heads + AV_BN - 1) / AV_BN))) return 1 << 20;
    std::vector<double> want(out.size(), NAN), mag(out.size(), 0.0);
    std::vector<double> key(kk);
    for (int t = 0; t < n; t++) {
        for (int k = 0; k < kk; k++) {
            int i = k % ch;
            double v = x[xbase + t * step + k / ch * rj + i];
            if (flags & 1) { double s = std::sin(double(sa[i]) * v); v += double(sib[i]) * s * s; }
            key[k] = flags & 16 ? v * double(sc[i]) : v;
        }
        for (int h = 0; h < heads; h++) {
            int row = t * om + oa + h / pw;
            if (row < 0 || row >= orows) continue;
            double s = 0.0, a = 0.0;
            for (int k = 0; k < kk; k++) { double p = wv(size_t(h) * wst + k) * key[k]; s += p; a += std::fabs(p); }
            if (flags & 8) s *= double(sc[h]), a *= double(sc[h]);
            if (flags & 4) s += bias[h], a += std::fabs(bias[h]);
            size_t at = size_t(row) * ost + h % pw;
            want[at] = s + was[at];
            mag[at] = a;
        }
    }
    int bad = 0;
    for (size_t e = 0; e < out.size(); e++) {
        double err = std::fabs(out[e] - want[e]);
        if (!(err <= 1e-6 + BOUND * mag[e])) bad++;
        if (!(err <= worst)) worst = std::isnan(err) ? INFINITY : err;
    }
    if (bad) printf("%s: %d of %zu wrong\n", c.name, bad, out.size());
    return bad;
}

int main() {
    Case cs[] = {
        {"latents in", 64, 200, 7, 1, 1, 70, 0, 4 + 8},
        {"residual, dilation 1", 128, 128, 7, 1, 1, 130, 0, 1 + 4 + 8},
        {"residual, dilation 3", 128, 128, 7, 1, 3, 65, 0, 1 + 4 + 8},
        {"residual, dilation 9", 64, 64, 7, 1, 9, 90, 0, 1 + 4 + 8},
        {"residual, one tap", 256, 256, 1, 1, 1, 65, 0, 1 + 2 + 4 + 8},
        {"up by 10", 128, 24, 0, 1, 1, 20, 10, 1 + 4 + 16},
        {"up by 6", 64, 32, 0, 1, 1, 64, 6, 1 + 4 + 16},
        {"up by 2", 128, 128, 0, 1, 1, 66, 2, 1 + 4 + 16},
        {"audio out", 128, 2, 7, 1, 1, 200, 0, 1 + 8},
        {"audio in", 2, 128, 7, 1, 1, 200, 0, 4 + 8},
        {"down by 2", 128, 128, 4, 2, 1, 131, 0, 1 + 4 + 8},
        {"down by 10", 64, 130, 20, 10, 1, 700, 0, 1 + 4 + 8},
        {"latents out", 256, 64, 3, 1, 1, 70, 0, 1 + 4 + 8},
        {"no scales", 64, 64, 3, 1, 1, 70, 0, 1 + 4},
        {"vocoder, 24 wide", 24, 24, 11, 1, 5, 90, 0, 4 + 32},
        {"vocoder, 96 wide", 96, 96, 7, 1, 3, 70, 0, 4 + 32},
        {"vocoder, up by 2", 96, 48, 0, 1, 1, 66, 2, 4},
    };
    int bad = 0;
    double worst = 0.0;
    for (const Case &c : cs) bad += one(c, worst);
#ifdef AC_BM
    printf("tensor cores: BM %d BN %d WN %d CK %d WF %d SPLIT %d: %s, largest error %.3g\n", AC_BM, AC_BN, AC_WN, AC_CK, AC_WF, AC_SPLIT, bad ? "FAIL" : "ok", worst);
#else
    printf("BM %d BN %d WM %d WF %d PF %d: %s, largest error %.3g\n", AV_BM, AV_BN, AV_WM, AV_WF, AV_PF, bad ? "FAIL" : "ok", worst);
#endif
    return bad ? 1 : 0;
}
