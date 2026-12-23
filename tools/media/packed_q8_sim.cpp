// Runs the kernels of src/media/packed_q8_gpu.ail as C++ for one shape (the PQ_ defines): a Q8_0 matrix (through `pq_pack` for a
// packed shape), then `pq_gemm` against the sums in double precision. Inputs have exactly the numbers the kernels may read, so
// the address sanitizer catches a read past them, and outputs start as NaN, so a number not written, or written outside its
// place, fails. Exit status 1 on any.
#define THREADS 32
#include "metal_sim.h"
typedef unsigned char uchar;
typedef V2<signed char> char2;
struct packed_char2 {
    signed char x, y;
    operator char2() const { return char2(x, y); }
};
struct packed_half2 {
    half x, y;
    operator half2() const { return half2(x, y); }
};
typedef float2 packed_float2;
static float2 operator*(float2 a, float2 b) { return float2(a.x * b.x, a.y * b.y); }
#include "kernels.h"

struct Case { int rows, cols, ntok, ostride, obase; bool bias; int end; };

static std::mt19937 rng(5);
static float un() { return std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng); }

// `rows` x `cols` of Q8_0 blocks and the weights they stand for
static std::vector<uchar> blocks(int rows, int cols, std::vector<double> &v) {
    std::vector<uchar> b(size_t(rows) * cols / 32 * 34);
    v.resize(size_t(rows) * cols);
    for (size_t i = 0; i < v.size(); i++) {
        uchar *p = &b[i / 32 * 34];
        if (i % 32 == 0) {
            half d = half(un() / 100);
            memcpy(p, &d, 2);
        }
        half d;
        memcpy(&d, p, 2);
        signed char q = (signed char)(int(rng() % 256) - 128);
        p[2 + i % 32] = uchar(q);
        v[i] = double(d) * q;
    }
    return b;
}

int main() {
    double worst = 0;
    int bad = 0, n = 0;
    for (Case c : {Case{70, 128, 37, 70, 0, true, 0}, Case{64, 96, 32, 64, 0, false, 1}, Case{130, 32, 5, 200, 40, true, 1},
                   Case{33, 64, 130, 40, 3, true, 2}, Case{200, 64, 65, 200, 0, false, 0}, Case{1, 32, 1, 1, 0, false, 0}}) {
        if (PQ_GLU) c.ostride = c.rows, c.obase = 0, c.bias = false, c.end = 0;
        std::vector<double> vw, vu;
        std::vector<uchar> w = blocks(c.rows, c.cols, vw), u = blocks(c.rows, c.cols, vu);
        size_t cells = size_t(c.ntok) * c.ostride;
        std::vector<float> x(size_t(c.ntok) * c.cols), b(c.bias ? c.rows : 1), md(c.end == 1 ? 7 + c.rows : 1), was(cells, 0.0f);
        std::vector<float> out(c.end == 2 ? (cells + 1) / 2 : cells, NAN);
        half *oh = (half *)out.data();
        if (c.end == 2)
            for (size_t i = 0; i < cells; i++) oh[i] = half(NAN);
        for (float &v : x) v = un();
        for (float &v : b) v = un();
        for (float &v : md) v = un();
        if (c.end == 1)
            for (size_t i = 0; i < cells; i++) {
                int r = int(i % c.ostride) - c.obase;
                if (r >= 0 && r < c.rows) was[i] = out[i] = un();
            }
        std::vector<uchar> pk;
        int strips = (c.rows + PQ_OWN - 1) / PQ_OWN;
        if (PQ_PACKED) {
            pk.resize(size_t(strips) * PQ_BLK * (c.cols / 32));
            int len = int(pk.size() / 2);
            for (int i = 0; i < len + 5; i++) pq_pack(w.data(), u.data(), (ushort *)pk.data(), c.rows, c.cols, PQ_GLU, len, i);
        }
        body = [&](uint g, uint t) {
            pq_gemm(PQ_PACKED ? pk.data() : w.data(), u.data(), x.data(), b.data(), out.data(), md.data(), c.rows, c.cols, c.ntok, c.bias,
                    c.ostride, c.obase, c.end, c.end == 1 ? 7 : 0, g, t);
        };
        if (!dispatch(strips * ((c.ntok + 8 * PQ_ST - 1) / (8 * PQ_ST)))) return 1;
        for (int t = 0; t < c.ntok; t++)
            for (int k = 0; k < c.ostride; k++, n++) {
                int r = k - c.obase;
                size_t o = size_t(t) * c.ostride + k;
                double got = c.end == 2 ? double(oh[o]) : double(out[o]);
                if (r < 0 || r >= c.rows) {
                    bad += !std::isnan(got);
                    continue;
                }
                double s = c.bias ? b[r] : 0.0, m = fabs(s) + 1, z = 0;
                for (int j = 0; j < c.cols; j++) {
                    double q = vw[size_t(r) * c.cols + j] * x[size_t(t) * c.cols + j];
                    s += q;
                    m += fabs(q);
                    double q2 = vu[size_t(r) * c.cols + j] * x[size_t(t) * c.cols + j];
                    z += q2;
                    if (PQ_GLU) m += fabs(q2);
                }
                if (PQ_GLU) s = s / (1 + std::exp(-s)) * z, m *= 1 + fabs(z);
                if (c.end == 1) s = was[o] + double(md[7 + r]) * s;
                double e = fabs(got - s) / m;
                if (!(e < (PQ_HF || c.end == 2 ? 1e-3 : 2e-6))) bad++;
                if (c.end != 2) worst = std::max(worst, e);
            }
    }
    printf("%d x %d%s%s%s: %d numbers, largest relative error %.1e, %d bad\n", PQ_ST, PQ_SR, PQ_PACKED ? " packed" : "", PQ_HF ? " hf" : "",
           PQ_GLU ? " glu" : "", n, worst, bad);
    return bad != 0;
}
