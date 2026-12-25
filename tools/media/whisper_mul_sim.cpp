// Runs the products of src/media/whisper_gpu_mul.ail as C++ against the sums in double precision. Inputs have exactly the numbers
// the kernels may read, so the address sanitizer catches a read past them, and outputs start as NaN, so a number not written,
// or written outside its place, fails. Exit status 1 on any.
#include "metal_sim.h"
#undef threadgroup
#define threadgroup static
struct packed_half2 {
    half x, y;
    operator half2() const { return half2(x, y); }
};
template <class T> struct Packed4 {
    T v[4];
    operator V4<T>() const { V4<T> r; for (int i = 0; i < 4; i++) r[i] = v[i]; return r; }
};
typedef Packed4<half> packed_half4;
typedef Packed4<float> packed_float4;
static float dot(float4 a, float4 b) { float s = 0; for (int i = 0; i < 4; i++) s += a[i] * b[i]; return s; }
#include "kernels.h"

struct Case { int rows, cols, ntok, wat, ostride, obase; bool bias, add; };

int main() {
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> un(-1.0f, 1.0f);
    double worst = 0;
    int bad = 0, n = 0;
#if WM_WIDE
    int tokens = 1000;
#else
    int tokens = WM_NT;
#endif
    for (Case c : {Case{70, 128, 37, 6, 70, 0, true, false}, Case{64, 96, 32, 16, 64, 0, false, true}, Case{130, 40, 5, 0, 200, 40, true, true},
                   Case{33, 2056, 13, 0, 40, 3, true, false}, Case{1, 8, 1, 0, 1, 0, false, false}, Case{35, 320, 2, 2, 35, 0, true, false}}) {
        c.ntok = min(c.ntok, tokens);
        std::vector<half> w(c.wat + size_t(c.rows) * c.cols);
        for (half &v : w) v = half(un(rng));
        std::vector<float> x(size_t(c.ntok) * c.cols), b(c.bias ? c.rows : 1), out(size_t(c.ntok) * c.ostride, NAN), was(out.size(), 0.0f);
        for (float &v : x) v = un(rng);
        for (float &v : b) v = un(rng);
        if (c.add)
            for (size_t i = 0; i < out.size(); i++) {
                int r = int(i % c.ostride) - c.obase;
                if (r >= 0 && r < c.rows) was[i] = out[i] = un(rng);
            }
#if WM_WIDE
        const half *wd = w.data();
        int at = c.wat;
#if WM_PACK
        std::vector<half> pk((c.rows + 8 * WM_TN - 1) / (8 * WM_TN) * (8 * WM_TN) * size_t(c.cols), half(NAN));
        for (size_t i = 0; i < pk.size(); i++) wm_pack(w.data(), pk.data(), c.rows, c.cols, c.wat, int(pk.size()), uint(i));
        wd = pk.data();
        at = 0;
#endif
        body = [&](uint g, uint t) {
            wm_wide(wd, x.data(), b.data(), out.data(), c.rows, c.cols, c.ntok, at, c.bias, c.ostride, c.obase, c.add, g, t);
        };
        int groups = ((c.rows + 8 * WM_TN - 1) / (8 * WM_TN)) * ((c.ntok + 8 * WM_TM - 1) / (8 * WM_TM));
#else
        body = [&](uint g, uint t) {
            wm_few(w.data(), x.data(), b.data(), out.data(), c.rows, c.cols, c.ntok, c.wat, c.bias, c.ostride, c.obase, c.add, g, t / 32, t % 32);
        };
        int groups = (c.rows + WM_R - 1) / WM_R;
#endif
        if (!dispatch(groups)) return 1;
        for (int t = 0; t < c.ntok; t++)
            for (int k = 0; k < c.ostride; k++, n++) {
                int r = k - c.obase;
                float got = out[size_t(t) * c.ostride + k];
                if (r < 0 || r >= c.rows) {
                    bad += !std::isnan(got);
                    continue;
                }
                double s = c.bias ? b[r] : 0.0f, m = 1;
                for (int j = 0; j < c.cols; j++) {
                    double q = double(w[c.wat + size_t(r) * c.cols + j]) * x[size_t(t) * c.cols + j];
                    s += q;
                    m += fabs(q);
                }
                if (WM_GELU) s = 0.5 * s * erfc(-s / sqrt(2.0));
                s += was[size_t(t) * c.ostride + k];
                double e = fabs(got - s) / (m + fabs(s));
                if (!(e < 1e-6)) bad++;
                worst = std::max(worst, e);
            }
    }
    printf("%d numbers, largest relative error %.1e, %d bad\n", n, worst, bad);
    return bad != 0;
}
