// A libcuda.so.1 that passes every call std.gpu makes on to the real driver and writes what each took, so a program's
// start on an NVIDIA GPU splits into opening the device, compiling kernels, making buffers and copying, with no change
// to the program. Linux only. Build: cc -O2 -shared -fPIC -Wl,-soname,libcuda.so.1 -o DIR/libcuda.so.1 cushim.c -ldl -lpthread
// Run: LD_LIBRARY_PATH=DIR CUSHIM_REAL=/usr/lib/wsl/lib/libcuda.so.1 CUSHIM_OUT=trace.txt ail-llm ...
// A line of the trace: ms since the process started, the kind of call, how many in a row, ms in them, MB.
// CUSHIM_PTX=DIR also writes each kernel's PTX there (startup.py compiles them again alone and side by side).
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
typedef int64_t I;
static void *real;
static FILE *out;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static double start;  // CLOCK_MONOTONIC ms when the process began
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}
__attribute__((constructor)) static void begin(void) {
    const char *r = getenv("CUSHIM_REAL"), *o = getenv("CUSHIM_OUT");
    real = dlopen(r ? r : "/usr/lib/wsl/lib/libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!real) {
        fprintf(stderr, "cushim: %s\n", dlerror());
        _exit(97);
    }
    out = o ? fopen(o, "w") : stderr;
    if (!out) _exit(98);
    char b[4096] = {0};
    FILE *f = fopen("/proc/self/stat", "r");
    double age = 0;
    if (f && fread(b, 1, sizeof b - 1, f) > 0) {
        char *p = strrchr(b, ')') + 2;  // field 3; the start time is field 22, in ticks since boot
        for (int i = 0; i < 19; i++) p = strchr(p, ' ') + 1;
        struct timespec t;
        clock_gettime(CLOCK_BOOTTIME, &t);
        age = t.tv_sec * 1e3 + t.tv_nsec / 1e6 - atof(p) * 1e3 / sysconf(_SC_CLK_TCK);
    }
    if (f) fclose(f);
    start = now() - age;
}
static void *sym(const char *n) {
    void *p = dlsym(real, n);
    if (!p) {
        fprintf(stderr, "cushim: the driver has no %s\n", n);
        _exit(99);
    }
    return p;
}
// The run of calls of one kind that is still open.
static const char *kind = "";
static double from, spent, bytes, longest;
static long count;
static void flush(void) {
    if (count) fprintf(out, "%.0f %s %ld %.1f %.1f %.1f\n", from - start, kind, count, spent, bytes / 1e6, longest), fflush(out);
    count = 0;
}
static void note(const char *k, double a, double n) {
    double b = now();
    pthread_mutex_lock(&mu);
    // The copies of a run's arguments and its launches come in turn: one stretch of "run".
    if (strcmp(k, kind) || a - from > 1000) flush();
    if (!count) kind = k, from = a, spent = bytes = longest = 0;
    count++, spent += b - a, bytes += n;
    if (b - a > longest) longest = b - a;
    pthread_mutex_unlock(&mu);
}
static volatile int launched;  // a launch since the last kernel, buffer or large copy
#define F(name, K, params, args, n)                          \
    int name params {                                        \
        static int(*f) params;                               \
        if (!f) f = (int(*) params)sym(#name);               \
        double t = now();                                    \
        int r = f args;                                      \
        note(K, t, n);                                       \
        return r;                                            \
    }
#define P(name, params, args)                                \
    int name params {                                        \
        static int(*f) params;                               \
        if (!f) f = (int(*) params)sym(#name);               \
        return f args;                                       \
    }
F(cuInit, "open", (unsigned a), (a), 0)
P(cuDeviceGetCount, (I o), (o))
P(cuDeviceGet, (I o, int i), (o, i))
P(cuDeviceGetAttribute, (I o, int a, int d), (o, a, d))
P(cuDeviceGetName, (I n, int l, int d), (n, l, d))
F(cuDevicePrimaryCtxRetain, "open", (I o, int d), (o, d), 0)
P(cuCtxSetCurrent, (I c), (c))
F(cuCtxSynchronize, "wait", (void), (), 0)
F(cuMemHostAlloc, "buffers", (I o, I n, int f_), (o, n, f_), n)
P(cuMemHostGetDevicePointer_v2, (I o, I p, int f_), (o, p, f_))
F(cuMemFreeHost, "free", (I p), (p), 0)
F(cuMemAlloc_v2, "buffers", (I o, I n), (o, n), n)
F(cuMemFree_v2, "free", (I p), (p), 0)
F(cuMemsetD8_v2, "buffers", (I p, unsigned char v, I n), (p, v, n), 0)
F(cuMemcpyHtoD_v2, n < 65536 && launched ? "run" : "copies-in", (I d, I s, I n), (d, s, n), n)
F(cuMemcpyDtoH_v2, "copies-out", (I d, I s, I n), (d, s, n), n)
P(cuModuleGetFunction, (I o, I m, I n), (o, m, n))
P(cuModuleUnload, (I m), (m))
P(cuGetErrorName, (int e, I o), (e, o))
P(cuEventCreate, (I o, int f_), (o, f_))
P(cuEventRecord, (I e, I s), (e, s))
P(cuEventElapsedTime, (I m, I a, I b), (m, a, b))
P(cuEventDestroy_v2, (I e), (e))
F(cuStreamCreate, "open", (I o, int f_), (o, f_), 0)
F(cuStreamSynchronize, "wait", (I s), (s), 0)
P(cuStreamWaitEvent, (I s, I e, int f_), (s, e, f_))
P(cuStreamBeginCapture_v2, (I s, int m), (s, m))
P(cuStreamEndCapture, (I s, I o), (s, o))
F(cuGraphInstantiateWithFlags, "graph", (I o, I g, int f_), (o, g, f_), 0)
F(cuGraphLaunch, "run", (I e, I s), (e, s), (launched = 1, 0))
P(cuGraphExecDestroy, (I e), (e))
P(cuGraphDestroy, (I g), (g))
F(cuLaunchKernel, "run",
  (I f_, unsigned a, unsigned b, unsigned c, unsigned d, unsigned e, unsigned g, unsigned h, I s, I p, I x),
  (f_, a, b, c, d, e, g, h, s, p, x), (launched = 1, 0))
int cuModuleLoadDataEx(I o, char *ptx, int n, I a, I b) {
    static int (*f)(I, char *, int, I, I);
    static int k;
    if (!f) f = sym("cuModuleLoadDataEx");
    const char *dir = getenv("CUSHIM_PTX");
    if (dir) {
        char name[4096];
        snprintf(name, sizeof name, "%s/%03d.ptx", dir, __sync_add_and_fetch(&k, 1));
        FILE *h = fopen(name, "w");
        if (h) fputs(ptx, h), fclose(h);
    }
    double t = now();
    int r = f(o, ptx, n, a, b);
    launched = 0;
    note("kernels", t, strlen(ptx));
    return r;
}
