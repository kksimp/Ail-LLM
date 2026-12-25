// Runs the kernels of src/media/pconv_gpu.ail as C++: weights through `av_pack`, then `av_pk` against sums in double precision,
// on the shapes of the music VAE's decoder and the voice converter's vocoder. Inputs have exactly the numbers the kernels may
// read, so the address sanitizer catches a read past them, and outputs start as NaN, so a number not written, or written
// where it should not be, fails. Exit status 1 on any.
#define THREADS 32
#include "metal_sim.h"
typedef float2 packed_float2;
struct packed_half2 { half x, y; operator half2() const { return half2(x, y); } };
typedef V2<ushort> ushort2; typedef ushort2 packed_ushort2;
struct uint2 { uint x, y; explicit uint2(ushort2 o) : x(o.x), y(o.y) {} uint2 operator<<(uint s) const { uint2 r = *this; r.x <<= s; r.y <<= s; return r; } };
static float2 operator*(float2 a, float2 b) { return float2(a.x * b.x, a.y * b.y); }
static float2 operator*(float a, float2 b) { return float2(a * b.x, a * b.y); } static float2 operator+(float2 a, float2 b) { return float2(a.x + b.x, a.y + b.y); }
static float4 operator-(float4 a, float4 b) { for (int i = 0; i < 4; i++) a.v[i] -= b.v[i]; return a; }
static float4 operator*(float4 a, float b) { for (float &e : a.v) e *= b; return a; }
static float4 fma(float4 a, float4 b, float4 c) { for (int i = 0; i < 4; i++) a.v[i] = std::fma(a.v[i], b.v[i], c.v[i]); return a; }
static float4 rint(float4 a) { for (float &e : a.v) e = std::rint(e); return a; }
using std::fma; using std::rint; using std::clamp;
#include "kernels.h"
static std::mt19937 rng(7);
static float rnd() { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); }
#if PK_W == 0
static double wv(ushort w) { return as_type<float>(uint(w) << 16); }
static ushort mk(float v) { return as_type<uint>(v) >> 16; }
#else
static double wv(PK_T w) { return double(w); }
static PK_T mk(float v) { return PK_T(v); }
#endif
struct Case { const char *name; int ic, oc, taps, stride, dil, rows, up, flags, pan; };
static int bad = 0; static double worst = 0;
static void chk(const char *nm, double got, double want, double mag, double tol = 6e-7) {
    double e = std::fabs(got - want);
    if (!(e <= 2e-6 + tol * mag)) { if (bad++ < 5) printf("%s: %g want %g\n", nm, got, want); }
    if (!(e <= worst)) worst = e;
}
static std::vector<PK_T> packed(const std::vector<PK_T> &w, int heads, int kk, int wst) {
    std::vector<PK_T> o(size_t(heads + 8 * PK_N - 1) / (8 * PK_N) * 8 * PK_N * kk);
    for (size_t i = 0; i < o.size(); i++) av_pack(w.data(), o.data(), heads, kk, wst, i);
    return o;
}
static void one(const Case &c) {
    int ch = c.ic, taps = c.up ? 2 : c.taps, kk = taps * ch, wst = (kk + 15) / 16 * 16, heads = c.up ? c.up * c.oc : c.oc;
    int pad = c.up ? 1 : (c.taps - 1) / 2 * c.dil + (c.stride > 1 ? 1 : 0);
    int n = c.up ? c.rows + 1 : (c.rows + 2 * pad - c.dil * (c.taps - 1) - 1) / c.stride + 1;
    int om = c.up ? c.up : 1, oa = c.up ? -c.up / 2 : 0, orows = c.up ? c.rows * c.up : n, pw = c.oc, ost = c.oc;
    std::vector<float> x(size_t(c.rows + 2 * pad) * ch), sa(c.oc), sib(c.oc), sc(max(heads, ch)), bias(heads), res(size_t(orows) * ost), out(res.size(), NAN), act(res.size(), NAN);
    for (int e = 0; e < c.rows * ch; e++) x[pad * ch + e] = 2 * rnd();
    std::vector<PK_T> w(size_t(heads) * wst, mk(0));
    for (int h = 0; h < heads; h++) for (int k = 0; k < kk; k++) w[h * wst + k] = mk(rnd());
    for (float &v : sa) v = 1 + rnd();
    for (float &v : sib) v = 1.5f + rnd();
    for (float &v : sc) v = 1 + .5f * rnd();
    for (float &v : bias) v = rnd();
    for (float &v : res) v = rnd();
    auto pk = packed(w, heads, kk, wst);
    int nt = (n + 8 * PK_M - 1) / (8 * PK_M), ns = (heads + 8 * PK_N - 1) / (8 * PK_N), xb = 0;
    body = [&](uint g, uint t) { av_pk(pk.data(), x.data(), bias.data(), sa.data(), sib.data(), sc.data(), res.data(), out.data(), act.data(), n, heads, taps, c.stride * ch, xb, ch, c.dil * ch, ost, om, oa, orows, c.flags, pw, c.pan, g, t); };
    dispatch(nt * ns);
    std::vector<char> hit(out.size());
    for (int t = 0; t < n; t++) for (int h = 0; h < heads; h++) {
        int row = t * om + oa + h / pw; if (row < 0 || row >= orows) continue;
        double s = 0, m = 0;
        for (int k = 0; k < kk; k++) { double p = wv(w[h * wst + k]) * x[t * c.stride * ch + k / ch * c.dil * ch + k % ch];
#if PK_KS
            p *= sc[k % ch];
#endif
            s += p; m += fabs(p); }
        if (c.flags & 8) s *= sc[h], m *= sc[h];
        if (c.flags & 4) s += bias[h];
        size_t o = size_t(row) * ost + h % pw; int cc = h % pw; hit[o] = 1;
        if (c.flags & 2) s += res[o];
        if (c.flags & 64) chk(c.name, out[o], s, m); else if (!std::isnan(out[o])) bad++;
        if (c.flags & 128) { double q = std::sin(double(sa[cc]) * s); chk("snake", act[o], s + sib[cc] * q * q, m * (1 + 2 * sib[cc] * sa[cc]) , 1.2e-6); } else if (!std::isnan(act[o])) bad++;
    }
    for (size_t o = 0; o < out.size(); o++) if (!hit[o]) bad++;
}
int main() {
    int F = 64;
#if PK_KS
    Case cs[] = {{"up by 10", 128, 24, 0, 1, 1, 20, 10, 4 + F + 128, 2}, {"up by 6", 64, 32, 0, 1, 1, 64, 6, 4 + 128, 3}, {"up by 2", 128, 64, 0, 1, 1, 66, 2, 4 + F, 1}};
#else
    Case cs[] = {{"in", 64, 200, 7, 1, 1, 70, 0, 4 + 8 + 128, 2}, {"d3", 128, 128, 7, 1, 3, 65, 0, 4 + 8 + 128, 1}, {"one tap", 256, 256, 1, 1, 1, 65, 0, 2 + 4 + 8 + F + 128, 9},
        {"audio out", 128, 2, 7, 1, 1, 200, 0, 8 + F, 1}, {"down 2", 128, 128, 4, 2, 1, 131, 0, 4 + 8 + F, 2}, {"down 10", 64, 130, 20, 10, 1, 700, 0, 4 + 8 + F, 2},
        {"voc 24", 24, 24, 11, 1, 5, 90, 0, 4 + F, 1}, {"voc 96", 96, 96, 7, 1, 3, 70, 0, 2 + 4 + F, 2}, {"voc up 2", 96, 48, 0, 1, 1, 66, 2, 4 + F, 2}};
#endif
    for (auto &c : cs) one(c);
    printf("W %d, %d x %d fragments, scaled %d, plain %d: %s, largest error %.3g %d bad\n", PK_W, PK_M, PK_N, PK_KS, PK_PLAIN, bad ? "FAIL" : "ok", worst, bad); return bad != 0;
}
