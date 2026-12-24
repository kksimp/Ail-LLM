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
#include "kernels.h"

#ifdef PK_WIN
// `PkWin`: `rows` outputs of windows of `cols` numbers, `ch` a row, `rj` apart, strip g `xgap` and `ogap` further on.
struct Case { int rows, cols, n, step, xbase, ch, rj, xgap, ostride, obase, ogap; bool bias, add, gelu; };

int main() {
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> un(-1.0f, 1.0f);
    const int R = PK_R;
    double worst = 0;
    int bad = 0, n = 0;
    for (Case c : {Case{70, 128, 37, 128, 0, 128, 128, 0, 70, 0, R, true, false, true}, Case{96, 48, 45, 32, 7, 16, 16, 0, 96, 192, R, false, false, true},
                   Case{3 * R, 80, 41, 3 * R + 4, 0, 16, 3 * R + 4, R, R, 5, 41 * R, true, false, false}, Case{33, 72, 5, 72, 0, 72, 72, 0, 40, 3, R, true, true, false}}) {
        std::vector<half> w(size_t(c.rows) * c.cols);
        for (half &v : w) v = half(un(rng));
        int strips = (c.rows + R - 1) / R, taps = c.cols / c.ch;
        std::vector<float> x(c.xbase + size_t(c.n - 1) * c.step + size_t(strips - 1) * c.xgap + size_t(taps - 1) * c.rj + c.ch), b(c.bias ? c.rows : 1);
        for (float &v : x) v = un(rng);
        for (float &v : b) v = un(rng);
        auto at = [&](int t, int r) { return size_t(t) * c.ostride + c.obase + size_t(r / R) * c.ogap + r % R; };
        std::vector<float> out(at(c.n - 1, c.rows - 1) + 9, NAN), was(out.size(), 0.0f);
        std::vector<char> mine(out.size(), 0);
        int len = strips * R * c.cols;
        std::vector<half> pk(len, half(NAN));
        for (int i = 0; i < len + 5; i++) pk_pack(w.data(), pk.data(), c.rows, c.cols, 0, 0, len, i);
        for (int t = 0; t < c.n; t++)
            for (int r = 0; r < c.rows; r++) {
                bad += mine[at(t, r)]++ != 0;
                if (c.add) was[at(t, r)] = out[at(t, r)] = un(rng);
            }
        body = [&](uint g, uint t) {
            pk_gemm(pk.data(), x.data(), b.data(), out.data(), c.rows, c.cols, c.n, 0, c.bias, c.ostride, c.obase, c.add, c.step, c.xbase, c.ch, c.rj,
                    c.xgap, c.ogap, c.gelu, g, t);
        };
        if (!dispatch(strips * ((c.n + PK_T - 1) / PK_T))) return 1;
        for (size_t i = 0; i < out.size(); i++) bad += !mine[i] && !std::isnan(out[i]);
        for (int t = 0; t < c.n; t++)
            for (int r = 0; r < c.rows; r++, n++) {
                double s = c.bias ? b[r] : 0.0f, m = fabs(s) + 1;
                for (int j = 0; j < c.cols; j++) {
                    double q = double(w[size_t(r) * c.cols + j]) * x[c.xbase + size_t(t) * c.step + size_t(r / R) * c.xgap + size_t(j / c.ch) * c.rj + j % c.ch];
                    s += q;
                    m += fabs(q);
                }
                if (c.gelu) s = 0.5 * s * (1 + erf(s * M_SQRT1_2));
                s += was[at(t, r)];
                double e = fabs(out[at(t, r)] - s) / m;
                if (!(e < 1e-6)) bad++;
                worst = std::max(worst, e);
            }
    }
    printf("packed windows, %d x %d a group: %d numbers, largest relative error %.1e, %d bad\n", PK_T, PK_R, n, worst, bad);
    return bad != 0;
}
#else
struct Case { int rows, cols, ntok, wat, ostride, obase; bool bias, add; };

int main() {
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> un(-1.0f, 1.0f);
    double worst = 0;
    int bad = 0, n = 0;
    for (Case c : {Case{70, 128, 37, 0, 70, 0, true, false}, Case{64, 96, 32, 16, 64, 0, false, true}, Case{130, 40, 5, 0, 200, 40, true, true},
                   Case{33, 72, 130, 0, 40, 3, true, false}, Case{200, 64, 65, 0, 200, 0, true, true}, Case{1, 8, 1, 0, 1, 0, false, false}}) {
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
        int at = 16, len = (c.rows + 31) / 32 * 32 * c.cols;
        std::vector<half> pk(at + len, half(NAN));
        for (int i = 0; i < len + 5; i++) pk_pack(w.data(), pk.data(), c.rows, c.cols, c.wat, at, len, i);
        body = [&](uint g, uint t) {
            pk_gemm(pk.data(), x.data(), b.data(), out.data(), c.rows, c.cols, c.ntok, at, c.bias, c.ostride, c.obase, c.add, g, t);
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
                    double q = double(w[c.wat + size_t(r) * c.cols + j]) * x[size_t(t) * c.cols + j];
                    s += q;
                    m += fabs(q);
                }
                double e = fabs(got - s) / m;
                if (!(e < 1e-6)) bad++;
                worst = std::max(worst, e);
            }
    }
    printf("packed products: %d numbers, largest relative error %.1e, %d bad\n", n, worst, bad);
    return bad != 0;
}
#endif
