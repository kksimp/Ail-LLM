// A stand-in for <metal_stdlib> for tools/checkmsl.py: what our kernels use of it, as C++ types and declarations that clang checks.
// Halves are 16-bit floats, vectors don't turn into one another, and the address spaces are real ones, so that what Apple's compiler
// refuses fails here too: `max` of a float and a half, half4 for float4, a threadgroup pointer for a device's.
#pragma once
typedef __SIZE_TYPE__ size_t;
typedef _Float16 half;
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long ulong;
#define device __attribute__((address_space(1)))
#define constant const __attribute__((address_space(2)))
#define threadgroup __attribute__((address_space(3)))
#define thread
#define kernel
#define VECTOR(T) typedef T T##2 __attribute__((ext_vector_type(2))); typedef T T##3 __attribute__((ext_vector_type(3))); typedef T T##4 __attribute__((ext_vector_type(4)));
#define FLOATS(X) X(half) X(float)
#define INTS(X) X(char) X(uchar) X(short) X(ushort) X(int) X(uint) X(long) X(ulong)
#define WIDE(X, T) X(T) X(T##2) X(T##3) X(T##4)
FLOATS(VECTOR) INTS(VECTOR)
typedef bool bool2 __attribute__((ext_vector_type(2)));
typedef bool bool3 __attribute__((ext_vector_type(3)));
typedef bool bool4 __attribute__((ext_vector_type(4)));
template <class T, int N> using vec = T __attribute__((ext_vector_type(N)));
#define PACKED(T) typedef T##2 packed_##T##2 __attribute__((aligned(sizeof(T)))); typedef T##3 packed_##T##3 __attribute__((aligned(sizeof(T)))); \
    typedef T##4 packed_##T##4 __attribute__((aligned(sizeof(T))));
FLOATS(PACKED) INTS(PACKED)
constexpr half operator""h(long double v) { return half(v); }
constexpr half operator""h(unsigned long long v) { return half(v); }

// make<float4>(a, b): a vector of one scalar, of one vector as long, or of parts that fill it, all of its numbers' type or scalars.
template <class T> struct Parts { typedef T num; static constexpr int n = 1; static constexpr bool vec = false; };
#define PARTS(T, N) template <> struct Parts<T##N> { typedef T num; static constexpr int n = N; static constexpr bool vec = true; };
#define PARTS3(T) PARTS(T, 2) PARTS(T, 3) PARTS(T, 4)
FLOATS(PARTS3) INTS(PARTS3) PARTS3(bool)
template <class T> struct Plain { typedef T t; };
template <class T> struct Plain<T &> { typedef T t; };
template <class T> struct Plain<const T> { typedef T t; };
template <class A, class B> constexpr bool same = false;
template <class A> constexpr bool same<A, A> = true;
template <class V, class A> constexpr bool fits = !Parts<A>::vec || same<typename Parts<A>::num, typename Parts<V>::num>;
template <class V, class A> V make(A) {
    static_assert(!Parts<A>::vec || Parts<A>::n == Parts<V>::n, "a vector of another length");
    return V{};
}
template <class V, class A, class B, class... C> V make(A, B, C...) {
    static_assert(Parts<A>::n + Parts<B>::n + (0 + ... + Parts<C>::n) == Parts<V>::n, "the parts do not fill the vector");
    static_assert(fits<V, A> && fits<V, B> && (true && ... && fits<V, C>), "a part is a vector of another type");
    return V{};
}
template <class T, class A> T as_type(A) {
    static_assert(sizeof(T) == sizeof(A), "as_type: another size");
    return T{};
}

// Mathematics, of halves and of floats: a mix of both is ambiguous, as on a Mac.
#define F1(T) T abs(T); T fabs(T); T exp(T); T exp2(T); T log(T); T log2(T); T sqrt(T); T rsqrt(T); T sin(T); T cos(T); T tan(T); T tanh(T); T sinh(T); T cosh(T); \
    T atan(T); T floor(T); T ceil(T); T round(T); T rint(T); T trunc(T); T fract(T); T sign(T); T saturate(T); \
    T pow(T, T); T powr(T, T); T atan2(T, T); T fmod(T, T); T fmin(T, T); T fmax(T, T); T step(T, T); \
    T fma(T, T, T); T mix(T, T, T); T smoothstep(T, T, T);
#define N1(T) T min(T, T); T max(T, T); T clamp(T, T, T); T simd_sum(T); T simd_max(T); T simd_min(T); T simd_product(T); T simd_shuffle(T, ushort); \
    T simd_broadcast(T, ushort); T simd_broadcast_first(T); T simd_shuffle_down(T, ushort); T simd_shuffle_up(T, ushort); T simd_shuffle_xor(T, ushort); \
    T simd_prefix_exclusive_sum(T); T simd_prefix_inclusive_sum(T);
#define I1(T) T abs(T); T popcount(T); T clz(T); T ctz(T); T simd_or(T); T simd_and(T); T rotate(T, T); T mulhi(T, T); T extract_bits(T, uint, uint);
#define FW(T) WIDE(F1, T) WIDE(N1, T)
#define IW(T) WIDE(I1, T) WIDE(N1, T)
FLOATS(FW) INTS(IW)
namespace precise { FLOATS(FW) }
namespace fast { FLOATS(FW) }
#define DOT(T) T dot(T##2, T##2); T dot(T##3, T##3); T dot(T##4, T##4); T length(T##2); T length(T##3); T length(T##4);
FLOATS(DOT)
template <class T> bool isnan(T); template <class T> bool isinf(T); template <class T> bool isfinite(T);
template <class T> bool any(T); template <class T> bool all(T);
bool simd_any(bool); bool simd_all(bool); bool simd_is_first();
// select(a, b, c): the condition is a bool or a vector as long as the others.
template <class T, class C> T select(T, T, C) {
    static_assert(Parts<C>::n == Parts<T>::n, "select: a condition of another length");
    return T{};
}

enum class mem_flags { mem_none, mem_device, mem_threadgroup, mem_texture };
inline constexpr mem_flags operator|(mem_flags a, mem_flags) { return a; }
void threadgroup_barrier(mem_flags); void simdgroup_barrier(mem_flags);

struct atomic_uint { uint n; };
struct atomic_int { int n; };
struct atomic_float { float n; };
enum memory_order { memory_order_relaxed };
#define ATOMIC(S, A, T) T atomic_load_explicit(const S volatile A *, memory_order); void atomic_store_explicit(S volatile A *, T, memory_order); \
    T atomic_fetch_add_explicit(S volatile A *, T, memory_order); T atomic_fetch_max_explicit(S volatile A *, T, memory_order); \
    T atomic_fetch_min_explicit(S volatile A *, T, memory_order); T atomic_fetch_or_explicit(S volatile A *, T, memory_order);
ATOMIC(device, atomic_uint, uint) ATOMIC(device, atomic_int, int) ATOMIC(device, atomic_float, float)
ATOMIC(threadgroup, atomic_uint, uint) ATOMIC(threadgroup, atomic_int, int)

// A SIMD group's 8 x 8 matrices.
template <class T, int C, int R> struct simdgroup_matrix {
    // A thread's two of the 64 numbers.
    vec<T, 2> mine;
    vec<T, 2> &thread_elements();
    simdgroup_matrix() = default;
    explicit simdgroup_matrix(T);
};
typedef simdgroup_matrix<half, 8, 8> simdgroup_half8x8;
typedef simdgroup_matrix<float, 8, 8> simdgroup_float8x8;
#define LOAD(S) template <class T> void simdgroup_load(simdgroup_matrix<T, 8, 8> &, const S T *, ulong = 8, ulong2 = 0, bool = false); \
    template <class T> void simdgroup_store(simdgroup_matrix<T, 8, 8>, S T *, ulong = 8, ulong2 = 0, bool = false);
LOAD(device) LOAD(threadgroup)
template <class T, class A, class B> void simdgroup_multiply(simdgroup_matrix<T, 8, 8> &, simdgroup_matrix<A, 8, 8>, simdgroup_matrix<B, 8, 8>);
template <class T, class A, class B, class D> void simdgroup_multiply_accumulate(simdgroup_matrix<T, 8, 8> &, simdgroup_matrix<A, 8, 8>, simdgroup_matrix<B, 8, 8>, simdgroup_matrix<D, 8, 8>);
template <class T> simdgroup_matrix<T, 8, 8> make_filled_simdgroup_matrix(T);
#define INFINITY __builtin_inff()
#define NAN __builtin_nanf("")
#define M_PI_F 3.14159265358979323846f
#define FLT_MAX 3.402823466e+38f
#define HALF_MAX 65504.0h
#define MAXHALF HALF_MAX
#define MAXFLOAT FLT_MAX
