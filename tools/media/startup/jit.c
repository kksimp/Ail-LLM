// Compiles the PTX files of DIR with the NVIDIA driver: one after another, then by 2, 4, 8 threads in one context, its disk
// cache off. What a first start costs, and what compiling side by side would save. Build: cc -O2 -o jit jit.c -ldl -lpthread
// Run: CUDA_CACHE_DISABLE=1 ./jit DIR/*.ptx   (CUSHIM_REAL names the driver, as cushim.c)
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
typedef int64_t I;
static int (*load)(I *, char *, unsigned, int *, void **), (*set)(I), (*unload)(I);
static I ctx;
static char **text;
static double *ms;
static int n, next, bad;
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}
static void *work(void *x) {
    set(ctx);
    for (int i; (i = __sync_fetch_and_add(&next, 1)) < n;) {
        I m = 0;
        double a = now();
        if (load(&m, text[i], 0, 0, 0)) __sync_fetch_and_add(&bad, 1);
        else unload(m);
        ms[i] = now() - a;
    }
    return x;
}
int main(int c, char **v) {
    const char *r = getenv("CUSHIM_REAL");
    void *d = dlopen(r ? r : "/usr/lib/wsl/lib/libcuda.so.1", RTLD_NOW);
    if (!d) return fprintf(stderr, "%s\n", dlerror()), 1;
    int (*init)(unsigned) = dlsym(d, "cuInit"), (*dev)(int *, int) = dlsym(d, "cuDeviceGet"), (*ret)(I *, int) = dlsym(d, "cuDevicePrimaryCtxRetain"), g = 0;
    load = dlsym(d, "cuModuleLoadDataEx"), set = dlsym(d, "cuCtxSetCurrent"), unload = dlsym(d, "cuModuleUnload");
    double t = now();
    if (init(0) || dev(&g, 0) || ret(&ctx, g)) return fprintf(stderr, "no device\n"), 1;
    printf("open %.0f ms\n", now() - t);
    n = c - 1, text = calloc(n + 1, sizeof *text), ms = calloc(n + 1, sizeof *ms);
    for (int i = 0; i < n; i++) {
        FILE *f = fopen(v[i + 1], "rb");
        if (!f) return perror(v[i + 1]), 1;
        fseek(f, 0, SEEK_END);
        long k = ftell(f);
        rewind(f);
        text[i] = calloc(1, k + 1);
        if (fread(text[i], 1, k, f) != (size_t)k) return 1;
        fclose(f);
    }
    for (int th = 1; th <= 8; th *= 2) {
        pthread_t p[8];
        next = 0, t = now();
        for (int i = 0; i < th; i++) pthread_create(&p[i], 0, work, 0);
        for (int i = 0; i < th; i++) pthread_join(p[i], 0);
        double big = 0;
        for (int i = 0; i < n; i++) big = ms[i] > big ? ms[i] : big;
        printf("%d kernels, %d thread%s: %.0f ms, the longest %.0f ms%s\n", n, th, th > 1 ? "s" : "", now() - t, big, bad ? ", SOME FAILED" : "");
    }
    return 0;
}
