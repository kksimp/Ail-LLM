// Checks `adit_coop` (src/media/ace_dit_gpu_attn.ail) without a GPU: it runs as C++, thread by thread, with 16 x 16 cooperative
// matrices that every thread of a SIMD group holds whole, against sums in double precision. ace_dit_attn_sim.sh runs it.
#define THREADS 256
#include "metal_sim.h"

static float4 operator+(float4 a, float4 b) { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
static float4 operator-(float4 a, float b) { return {a.x - b, a.y - b, a.z - b, a.w - b}; }
static float4 operator*(float4 a, float b) { return {a.x * b, a.y * b, a.z * b, a.w * b}; }
static float4 operator/(float4 a, float b) { return {a.x / b, a.y / b, a.z / b, a.w / b}; }
static float4 exp(float4 a) { return {std::exp(a.x), std::exp(a.y), std::exp(a.z), std::exp(a.w)}; }
static float4 max(float4 a, float4 b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z), std::max(a.w, b.w)}; }

template <class T> struct Coop {
    T e[16][16];
    Coop() {}
    explicit Coop(T v) { for (auto &r : e) for (T &x : r) x = v; }
};
typedef Coop<half> coop_half16x16_a;
typedef Coop<half> coop_half16x16_b;
typedef Coop<float> coop_float16x16_acc;
static void coop_load(Coop<half> &m, const half *p, int ld, int by_columns) {
    for (int r = 0; r < 16; r++)
        for (int c = 0; c < 16; c++) m.e[r][c] = by_columns ? p[c * ld + r] : p[r * ld + c];
}
static void coop_store(const Coop<float> &m, float *p, int ld, int) {
    for (int i = my_lane; i < 256; i += 32) p[i / 16 * ld + i % 16] = m.e[i / 16][i % 16];
}
static void coop_multiply_accumulate(Coop<float> &d, const Coop<half> &a, const Coop<half> &b, const Coop<float> &c) {
    for (int i = 0; i < 16; i++)
        for (int j = 0; j < 16; j++) {
            float s = c.e[i][j];
            for (int k = 0; k < 16; k++) s = std::fma(float(a.e[i][k]), float(b.e[k][j]), s);
            d.e[i][j] = s;
        }
}
#include "kernels.h"

struct Case { int nh, rep, nq, nk, win; };

int main() {
    std::mt19937 rng(3);
    std::normal_distribution<float> normal;
    int bad = 0;
    for (const Case &c : {Case{4, 2, 37, 150, 0}, {2, 1, 33, 64, 0}, {2, 2, 70, 70, 20}, {2, 2, 200, 200, 128}, {2, 1, 10, 1, 0}, {2, 2, 97, 97, 1}}) {
        int w = c.nh * 128, kw = w / c.rep;
        // The arrays end with their last number: a read or write past it fails under `asan`.
        std::vector<float> q(size_t(c.nq) * w), out(q.size(), NAN);
        std::vector<half> k(size_t(c.nk) * kw), v(k.size());
        for (float &x : q) x = 2.0f * normal(rng);
        for (half &x : k) x = half(normal(rng));
        for (half &x : v) x = half(normal(rng));
        float scale = 1.0f / std::sqrt(128.0f);
        body = [&](uint tg, uint tid) {
            adit_coop(q.data(), k.data(), v.data(), out.data(), c.nh, c.rep, c.nq, c.nk, as_type<int>(scale), c.win, tg, tid, tid / 32);
        };
        if (!dispatch(c.nh * ((c.nq + 31) / 32))) return 1;
        double worst = 0.0;
        for (int t = 0; t < c.nq; t++)
            for (int h = 0; h < c.nh; h++) {
                std::vector<double> s(c.nk, -INFINITY);
                double top = -INFINITY, sum = 0.0;
                for (int r = 0; r < c.nk; r++) {
                    if (c.win > 0 && std::abs(r - t) > c.win) continue;
                    double a = 0.0;
                    for (int j = 0; j < 128; j++) a += double(q[size_t(t) * w + h * 128 + j]) * double(k[size_t(r) * kw + h / c.rep * 128 + j]);
                    s[r] = a * scale;
                    top = std::max(top, s[r]);
                }
                for (double &x : s) sum += x = std::exp(x - top);
                for (int j = 0; j < 128; j++) {
                    double want = 0.0;
                    for (int r = 0; r < c.nk; r++) want += s[r] * double(v[size_t(r) * kw + h / c.rep * 128 + j]);
                    double err = std::fabs(want / sum - out[size_t(t) * w + h * 128 + j]);
                    if (!(err <= 3.0e-3)) bad++;
                    if (!(err <= worst)) worst = std::isnan(err) ? INFINITY : err;
                }
            }
        printf("%d heads, %d a key head, %d queries, %d keys, window %d: worst %.2e, %d bad\n", c.nh, c.rep, c.nq, c.nk, c.win, worst, bad);
    }
    return bad ? 1 : 0;
}
