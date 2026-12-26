// Runs the kernels of src/media/flux_packed.ail as C++: a 4-bit matrix through `flux_pk_open`, then `flux_pk_prod`, plain,
// gated and added onto numbers, against the sums in double precision. Inputs have exactly the numbers the kernels may read, so the address sanitizer
// catches a read past them, and outputs start as NaN, so a number not written, or written outside its place, fails. Exit
// status 1 on any.
#define THREADS 32
#include "metal_sim.h"
using std::fma;
namespace plain {
#define FK_FORM 0
#include "kernels.h"
#undef FK_FORM
#undef FK_UN
#undef FK_MAT
#undef FK_PAIR
#undef FK_C3
#undef FK_C4
#undef FK_C5
#undef FK_C6
#undef FK_C7
#undef FK_C8
}
namespace gated {
#define FK_FORM 1
#include "kernels.h"
#undef FK_FORM
#undef FK_UN
#undef FK_MAT
#undef FK_PAIR
#undef FK_C3
#undef FK_C4
#undef FK_C5
#undef FK_C6
#undef FK_C7
#undef FK_C8
}
namespace summed {
#define FK_FORM 2
#include "kernels.h"
}

struct Case { int rows, cols, nt, os, ob, pan; bool glu, sum = false; };

static ushort bf(float v) { return ushort(as_type<uint>(v) >> 16); }

int main() {
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> un(-1.0f, 1.0f);
    double worst = 0;
    int bad = 0, n = 0;
    for (Case c : {Case{64, 128, 37, 64, 0, 1, false}, Case{96, 64, 100, 128, 32, 3, false}, Case{32, 192, 5, 40, 6, 1, false},
                   Case{128, 64, 161, 128, 0, 2, false}, Case{64, 64, 70, 32, 0, 2, true}, Case{128, 128, 33, 96, 24, 1, true},
                   Case{32, 64, 129, 16, 0, 5, true}, Case{96, 128, 69, 96, 0, 2, false, true}}) {
        size_t nw = size_t(c.rows) * c.cols;
        std::vector<uint> w(nw / 8);
        for (uint &v : w) v = rng();
        std::vector<ushort> sc(nw / 64), bi(nw / 64);
        for (ushort &v : sc) v = bf(un(rng) * 0.1f);
        for (ushort &v : bi) v = bf(un(rng));
        std::vector<half> pk(nw, half(NAN)), x(size_t(c.nt) * c.cols);
        for (half &v : x) v = half(un(rng));
        int jobs = c.rows / 2 * (c.cols / 8);
        for (int i = 0; i < (jobs + 63) / 64 * 64; i++)
            plain::flux_pk_open(w.data(), sc.data(), bi.data(), (half2 *)pk.data(), c.rows, c.cols, c.glu, jobs, i);
        size_t no = size_t(c.nt) * c.os;
        std::vector<float> out(no, NAN), was(no, 0.0f), gate(c.sum ? c.rows : 0);
        for (float &v : gate) v = un(rng);
        if (c.sum)
            for (size_t i = 0; i < no; i++) was[i] = out[i] = un(rng);
        std::vector<half> outh(no, half(NAN));
        body = [&](uint g, uint t) {
            if (c.glu)
                gated::flux_pk_prod((half2 *)pk.data(), (half2 *)x.data(), (half2 *)outh.data(), c.rows, c.cols, c.nt, c.os, c.ob, c.pan, g, t);
            else if (c.sum)
                summed::flux_pk_prod((half2 *)pk.data(), (half2 *)x.data(), (float2 *)out.data(), (float2 *)gate.data(), c.rows, c.cols, c.nt, c.os, c.ob, c.pan, g, t);
            else
                plain::flux_pk_prod((half2 *)pk.data(), (half2 *)x.data(), (float2 *)out.data(), c.rows, c.cols, c.nt, c.os, c.ob, c.pan, g, t);
        };
        if (!dispatch(c.rows / 32 * ((c.nt + 31) / 32))) return 1;
        int wide = c.glu ? c.rows / 2 : c.rows;
        auto dot = [&](int t, int r, double &m) {
            double s = 0;
            m = 1;
            for (int j = 0; j < c.cols; j++) {
                size_t e = size_t(r) * c.cols + j;
                float a = as_type<float>(uint(sc[e / 64]) << 16), b = as_type<float>(uint(bi[e / 64]) << 16);
                double q = double(half(std::fma(a, float((w[e / 8] >> (4 * (e % 8))) & 15), b))) * x[size_t(t) * c.cols + j];
                s += q;
                m += fabs(q);
            }
            return s;
        };
        for (int t = 0; t < c.nt; t++)
            for (int k = 0; k < c.os; k++, n++) {
                int r = k - c.ob;
                double got = c.glu ? double(outh[size_t(t) * c.os + k]) : double(out[size_t(t) * c.os + k]);
                if (r < 0 || r >= wide) {
                    bad += !std::isnan(got);
                    continue;
                }
                double m, s = dot(t, r, m), lim = 1e-6;
                if (c.glu) {
                    double m2, v = dot(t, wide + r, m2);
                    s = s / (1 + std::exp(-s)) * v;
                    m = fabs(s) + 1;
                    lim = 2e-3;
                }
                if (c.sum) s = was[size_t(t) * c.os + k] + s * gate[r];
                double e = fabs(got - s) / m;
                if (!(e < lim)) bad++;
                if (!c.glu) worst = std::max(worst, e);
            }
    }
    printf("flux's packed products, %s fragments: %d numbers, largest relative error of the plain ones %.1e, %d bad\n", FK_HALF ? "half" : "single", n, worst, bad);
    return bad != 0;
}
