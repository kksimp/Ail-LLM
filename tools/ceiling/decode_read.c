// Measurement only, never part of ail-llm: the memory ceiling of one decode token of a GGUF model on this
// machine. It maps the file and reads, every "token", every byte a decode step reads (all tensors but
// token_embd, which is read whole only when the file has no output.weight), with T threads three ways:
//   stream  one region a token: each thread reads a contiguous 1/T of the bytes (the bandwidth wall)
//   spin    the decode shape: one region per product group of a layer (q/k/v, out, gate/up, down, other)
//           and the head, each thread a contiguous 1/T of each tensor's rows, a spinning barrier between
//   park    the same regions, a mutex+condvar barrier between (what a parking pool pays a region)
// and prints bytes a token, GB/s and the tok/s each allows. No compute: a token's time here is the least
// any runner with this row split can take. Build: cc -O3 -pthread decode_read.c (NEON on arm64).
//   decode_read MODEL.gguf [threads, e.g. 1,4] [seconds per cell, default 2]
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

// ---- GGUF ---------------------------------------------------------------------------------------------
typedef struct { char name[96]; uint64_t off, size, rows; } Tensor;
static const uint8_t *P; static size_t PN, POS;
static uint64_t rd(int n) { uint64_t v = 0; memcpy(&v, P + POS, n); POS += n; return v; }
static void skip_str(void) { uint64_t n = rd(8); POS += n; }
static void skip_val(uint32_t t) {
  static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
  if (t == 8) { skip_str(); return; }
  if (t == 9) { uint32_t et = (uint32_t)rd(4); uint64_t n = rd(8); for (uint64_t i = 0; i < n; i++) skip_val(et); return; }
  POS += sz[t];
}
static int by_off(const void *a, const void *b) { const Tensor *x = a, *y = b; return x->off < y->off ? -1 : x->off > y->off; }

// ---- reading ------------------------------------------------------------------------------------------
static uint64_t read_bytes(const uint8_t *p, size_t n) {
#if defined(__aarch64__)
  uint8x16_t a0 = vdupq_n_u8(0), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
  size_t i = 0;
  for (; i + 128 <= n; i += 128) {
    uint8x16x4_t x = vld1q_u8_x4(p + i), y = vld1q_u8_x4(p + i + 64);
    a0 = veorq_u8(a0, x.val[0]); a1 = veorq_u8(a1, x.val[1]); a2 = veorq_u8(a2, x.val[2]); a3 = veorq_u8(a3, x.val[3]);
    a4 = veorq_u8(a4, y.val[0]); a5 = veorq_u8(a5, y.val[1]); a6 = veorq_u8(a6, y.val[2]); a7 = veorq_u8(a7, y.val[3]);
  }
  a0 = veorq_u8(veorq_u8(veorq_u8(a0, a1), veorq_u8(a2, a3)), veorq_u8(veorq_u8(a4, a5), veorq_u8(a6, a7)));
  uint64_t r = vgetq_lane_u64(vreinterpretq_u64_u8(a0), 0) ^ vgetq_lane_u64(vreinterpretq_u64_u8(a0), 1);
  for (; i < n; i++) r ^= p[i];
  return r;
#else
  uint64_t a[8] = {0}; size_t i = 0;
  for (; i + 64 <= n; i += 64) for (int k = 0; k < 8; k++) { uint64_t v; memcpy(&v, p + i + 8 * k, 8); a[k] ^= v; }
  uint64_t r = a[0] ^ a[1] ^ a[2] ^ a[3] ^ a[4] ^ a[5] ^ a[6] ^ a[7];
  for (; i < n; i++) r ^= p[i];
  return r;
#endif
}

// ---- regions ------------------------------------------------------------------------------------------
typedef struct { int t0, t1; } Region;   // tensors t0..t1-1 of the read list
static Tensor *TS; static int NT;          // the tensors a token reads, in decode order
static Region *RS; static int NR;
static uint64_t TOKEN_BYTES, HEAD_BYTES;

enum { STREAM, SPIN, PARK };
static int MODE, THREADS;
static atomic_int stop_flag;
static atomic_uint_fast64_t sink;
// spin barrier: generation counter
static atomic_int arrived; static atomic_int gen;
static void spin_barrier(void) {
  int g = atomic_load_explicit(&gen, memory_order_acquire);
  if (atomic_fetch_add_explicit(&arrived, 1, memory_order_acq_rel) == THREADS - 1) {
    atomic_store_explicit(&arrived, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&gen, 1, memory_order_release);
  } else {
    for (long spins = 0; atomic_load_explicit(&gen, memory_order_acquire) == g; spins++) {
#if defined(__aarch64__)
      __asm__ volatile("yield");
#endif
      if (spins > 200000) sched_yield();   // more threads than free cores: let the others run
    }
  }
}
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
static int p_arrived, p_gen;
static void park_barrier(void) {
  pthread_mutex_lock(&mu);
  int g = p_gen;
  if (++p_arrived == THREADS) { p_arrived = 0; p_gen++; pthread_cond_broadcast(&cv); }
  else while (p_gen == g) pthread_cond_wait(&cv, &mu);
  pthread_mutex_unlock(&mu);
}
static void barrier(void) { if (MODE == PARK) park_barrier(); else spin_barrier(); }

static uint64_t token(int w) {
  uint64_t x = 0;
  if (MODE == STREAM) {
    // contiguous 1/T of each tensor's bytes, all in one region (tensors are not contiguous in every file)
    for (int i = 0; i < NT; i++) {
      uint64_t a = TS[i].size * w / THREADS, b = TS[i].size * (w + 1) / THREADS;
      x ^= read_bytes(P + TS[i].off + a, b - a);
    }
    barrier();
    return x;
  }
  for (int r = 0; r < NR; r++) {
    for (int i = RS[r].t0; i < RS[r].t1; i++) {
      uint64_t rows = TS[i].rows, rb = TS[i].size / rows;
      uint64_t a = rows * w / THREADS, b = rows * (w + 1) / THREADS;
      x ^= read_bytes(P + TS[i].off + a * rb, (b - a) * rb);
    }
    barrier();
  }
  return x;
}
static void *worker(void *arg) {
  int w = (int)(intptr_t)arg; uint64_t x = 0;
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
  for (;;) {
    barrier();                                   // start of a token: worker 0 decides whether to go on
    if (atomic_load(&stop_flag)) break;
    x ^= token(w);
  }
  atomic_fetch_xor(&sink, x);
  return NULL;
}
// tok/s over `secs` seconds (best of three windows), threads in a pool for the whole cell
static double run_cell(int mode, int threads, double secs) {
  MODE = mode; THREADS = threads; atomic_store(&stop_flag, 0);
  atomic_store(&arrived, 0); p_arrived = 0;
  pthread_t th[64];
  for (int w = 1; w < threads; w++) pthread_create(&th[w], NULL, worker, (void *)(intptr_t)w);
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
  uint64_t x = 0; double best = 0;
  for (int k = 0; k < 2; k++) { barrier(); x ^= token(0); }   // warm-up
  for (int win = 0; win < 3; win++) {
    double t0 = now(); long n = 0;
    while (now() - t0 < secs / 3) { barrier(); x ^= token(0); n++; }
    double tps = n / (now() - t0); if (tps > best) best = tps;
  }
  atomic_store(&stop_flag, 1); barrier();
  for (int w = 1; w < threads; w++) pthread_join(th[w], NULL);
  atomic_fetch_xor(&sink, x);
  return best;
}

static int group_of(const char *n) {   // product group within a layer, in decode order
  if (strstr(n, "attn_q") || strstr(n, "attn_k") || strstr(n, "attn_v") || strstr(n, "attn_qkv")) return 1;
  if (strstr(n, "attn_output")) return 2;
  if (strstr(n, "ffn_gate") || strstr(n, "ffn_up")) return 3;
  if (strstr(n, "ffn_down")) return 4;
  return 0;
}
static int layer_of(const char *n) { return strncmp(n, "blk.", 4) == 0 ? atoi(n + 4) : -1; }
static int cmp_decode(const void *a, const void *b) {
  const Tensor *x = a, *y = b;
  int lx = layer_of(x->name), ly = layer_of(y->name);
  if (lx < 0) lx = 1 << 20;   // head and final norm last
  if (ly < 0) ly = 1 << 20;
  if (lx != ly) return lx < ly ? -1 : 1;
  int gx = group_of(x->name), gy = group_of(y->name);
  if (gx != gy) return gx < gy ? -1 : 1;
  return x->off < y->off ? -1 : x->off > y->off;
}

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: decode_read MODEL.gguf [threads,..] [seconds]\n"); return 2; }
  int fd = open(argv[1], O_RDONLY); if (fd < 0) { perror(argv[1]); return 1; }
  struct stat st; fstat(fd, &st); PN = st.st_size;
  P = mmap(NULL, PN, PROT_READ, MAP_SHARED, fd, 0); if (P == MAP_FAILED) { perror("mmap"); return 1; }
  if (memcmp(P, "GGUF", 4) != 0) { fprintf(stderr, "not a GGUF file\n"); return 1; }
  POS = 4; uint32_t ver = (uint32_t)rd(4); (void)ver;
  uint64_t nt = rd(8), nkv = rd(8); uint64_t align = 32;
  for (uint64_t i = 0; i < nkv; i++) {
    uint64_t kn = rd(8); const char *k = (const char *)P + POS; POS += kn;
    uint32_t t = (uint32_t)rd(4);
    if (kn == 17 && memcmp(k, "general.alignment", 17) == 0 && t == 4) { align = rd(4); continue; }
    skip_val(t);
  }
  Tensor *all = calloc(nt, sizeof(Tensor));
  for (uint64_t i = 0; i < nt; i++) {
    uint64_t n = rd(8); size_t c = n < 95 ? n : 95; memcpy(all[i].name, P + POS, c); all[i].name[c] = 0; POS += n;
    uint32_t nd = (uint32_t)rd(4); uint64_t d[4] = {1, 1, 1, 1};
    for (uint32_t k = 0; k < nd; k++) { uint64_t v = rd(8); if (k < 4) d[k] = v; }
    rd(4); all[i].off = rd(8); all[i].rows = d[1] * d[2] * d[3];
  }
  uint64_t base = (POS + align - 1) / align * align;
  for (uint64_t i = 0; i < nt; i++) all[i].off += base;
  qsort(all, nt, sizeof(Tensor), by_off);
  for (uint64_t i = 0; i < nt; i++) all[i].size = (i + 1 < nt ? all[i + 1].off : PN) - all[i].off;
  int has_out = 0; for (uint64_t i = 0; i < nt; i++) if (strcmp(all[i].name, "output.weight") == 0) has_out = 1;
  TS = calloc(nt, sizeof(Tensor)); NT = 0; TOKEN_BYTES = 0; HEAD_BYTES = 0;
  for (uint64_t i = 0; i < nt; i++) {
    int head = strcmp(all[i].name, "output.weight") == 0 || (!has_out && strcmp(all[i].name, "token_embd.weight") == 0);
    if (strcmp(all[i].name, "token_embd.weight") == 0 && has_out) continue;   // one row a token
    if (strstr(all[i].name, "rope_freqs")) continue;
    TS[NT++] = all[i]; TOKEN_BYTES += all[i].size; if (head) HEAD_BYTES += all[i].size;
  }
  qsort(TS, NT, sizeof(Tensor), cmp_decode);
  RS = calloc(NT, sizeof(Region)); NR = 0;
  for (int i = 0; i < NT; i++) {
    int key = layer_of(TS[i].name) * 8 + group_of(TS[i].name);
    if (i == 0 || key != layer_of(TS[i - 1].name) * 8 + group_of(TS[i - 1].name)) { RS[NR].t0 = i; NR++; }
    RS[NR - 1].t1 = i + 1;
  }
  // fault every page in once (the file stays mapped, as in both runners)
  atomic_fetch_xor(&sink, read_bytes(P, PN));
  int ths[16], nth = 0; const char *ts = argc > 2 ? argv[2] : "1,4";
  for (const char *s = ts; *s && nth < 16;) { ths[nth++] = atoi(s); while (*s && *s != ',') s++; if (*s == ',') s++; }
  double secs = argc > 3 ? atof(argv[3]) : 2.0;
  printf("file %.3f GB, read a token %.3f GB (head %.3f GB, %.1f%%), %d tensors in %d regions\n", PN / 1e9,
         TOKEN_BYTES / 1e9, HEAD_BYTES / 1e9, 100.0 * HEAD_BYTES / TOKEN_BYTES, NT, NR);
  printf("| threads | stream tok/s | GB/s | spin tok/s | GB/s | park tok/s | GB/s | no-head stream tok/s |\n|---|---|---|---|---|---|---|---|\n");
  for (int k = 0; k < nth; k++) {
    int t = ths[k]; if (t < 1 || t > 64) continue;
    double a = run_cell(STREAM, t, secs), b = run_cell(SPIN, t, secs), c = run_cell(PARK, t, secs);
    double g = TOKEN_BYTES / 1e9;
    printf("| %d | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f |\n", t, a, a * g, b, b * g, c, c * g,
           a * g / ((TOKEN_BYTES - HEAD_BYTES) / 1e9));
    fflush(stdout);
  }
  return (int)(atomic_load(&sink) == 42);   // keeps the reads
}
