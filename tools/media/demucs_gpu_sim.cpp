// Runs the kernels of src/media/demucs_gpu_simd.ail as C++ and compares them with double-precision references written from
// their definitions: `dmg_mm` with the product over the taps of a zero-padded channels-last map, `dmg_fl` with softmax
// attention. The threads of a threadgroup, the barriers and Apple's fragment layout are those of AIL's
// tools/gpu/test_flashmx.cpp. Inputs have exactly the numbers the kernels may read, so the address sanitizer catches a read
// past them, and outputs start as NaN, so a number not written fails. Exit status 1 above the bounds.
#include "metal_sim.h"
#include "kernels.h"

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
    for (const Prod &p : ps)
        if (DM_BK == 16 || p.kh * p.kw * p.cin % DM_BK == 0) bad += product(p, wp);  // 32 columns a step: rows that long
    for (auto [q, k, h] : {std::array<int, 3>{70, 131, 8}, {33, 64, 2}, {1, 1, 1}, {64, 16, 3}, {9, 200, 8}}) bad += attention(q, k, h, wa);
    printf("BK %d BN %d WM %d XH %d PF %d FBK %d FTR %d WF %d: %s, largest error %.3g (products) %.3g (attention)\n", DM_BK, DM_BN, DM_WM, DM_XH, DM_PF,
           DM_FBK, DM_FTR, DM_WF, bad ? "FAIL" : "ok", wp, wa);
    return bad ? 1 : 0;
}
