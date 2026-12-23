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
