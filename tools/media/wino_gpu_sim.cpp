// Runs `wn_mul` of src/media/wino_simd.ail as C++ and compares it with the double-precision product of its definition:
// m[f][t][o] = sum over the channels of v[f][t][c] w[f][c][o]. Inputs have exactly the numbers the kernel may read, so the
// address sanitizer catches a read past them; outputs start as NaN, so a number not written fails.
#include "metal_sim.h"
#include "kernels.h"

static std::mt19937 rng(2026);
static float rnd() { return std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng); }

static int product(int points, int nb, int ic, int oc, int vs, double &worst) {
    std::vector<WN_T4> va(size_t(points) * nb * vs / 4), wa(size_t(points) * ic * oc / 4);
    WN_T *v = (WN_T *)va.data(), *w = (WN_T *)wa.data();
    // channels past the first `ic` are NaN: read, they spoil the output
    for (size_t e = 0; e < va.size() * 4; e++) v[e] = int(e % vs) < ic ? WN_T(rnd()) : WN_T(NAN);
    for (size_t e = 0; e < wa.size() * 4; e++) w[e] = WN_T(rnd());
    std::vector<float> m(size_t(points) * nb * oc, NAN);
    body = [&](uint g, uint t) { wn_mul(va.data(), wa.data(), m.data(), nb, ic, oc / 4, vs / 4, g, t, t / 32, t % 32); };
    if (!dispatch(points * ((nb + WN_BM - 1) / WN_BM) * ((oc + WN_BN - 1) / WN_BN))) return 1 << 20;
    int bad = 0;
    for (int f = 0; f < points; f++) for (int t = 0; t < nb; t++) for (int o = 0; o < oc; o++) {
        double s = 0.0, a = 0.0;
        for (int c = 0; c < ic; c++) {
            double p = double(v[(size_t(f) * nb + t) * vs + c]) * double(w[(size_t(f) * ic + c) * oc + o]);
            s += p;
            a += std::fabs(p);
        }
        double err = std::fabs(m[(size_t(f) * nb + t) * oc + o] - s);
        if (!(err <= 1e-6 + 4e-7 * a)) bad++;
        if (!(err <= worst)) worst = std::isnan(err) ? INFINITY : err;
    }
    if (bad) printf("%d points of %d blocks, %d of %d channels to %d: %d wrong\n", points, nb, ic, vs, oc, bad);
    return bad;
}

int main() {
    int bad = 0;
    double worst = 0.0;
    // the upscaler's dense block, its ends, and the image decoder's convolutions (a 1x1 one is a single point)
    int cases[][5] = {{2, 130, 64, 32, 192}, {2, 65, 192, 64, 192}, {3, 9, 4, 64, 4}, {1, 70, 64, 4, 64}, {1, 129, 160, 32, 192},
                      {1, 64, 32, 512, 32}, {1, 33, 512, 256, 512}, {2, 100, 128, 128, 128}, {1, 1, 32, 32, 32}};
    for (auto &c : cases) bad += product(c[0], c[1], c[2], c[3], c[4], worst);
    printf("tile %d x %d x %d, %d SIMD groups along the blocks, float %d, ahead %d: %s, largest error %.3g\n", WN_BM, WN_BN, WN_BK, WN_WM,
           WN_F, WN_PF, bad ? "FAIL" : "ok", worst);
    return bad ? 1 : 0;
}
