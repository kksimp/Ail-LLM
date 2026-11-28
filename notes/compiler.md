# Native compiler weaknesses met in the 4-bit matvec kernel

Lane C, 2026-11-28. AIL at the pin in `.ail-version`, x86-64 Linux (the cloud
container, 4 cores, shared with other lanes, so timings are the best of several
runs). Micro-benchmark: one 8960 x 1536 4-bit matrix (group 64), one row at a
time on one thread, `time.mono_ns`. Nothing here is filed upstream.

## Results that motivate the notes

| Kernel form | ms per matvec | GMAC/s |
|---|---|---|
| float, as before (`(v >> s & 15).to_float() * x[c + k]`, u32 words) | 9.3 | 1.49 |
| float, nibble through a 16-entry `List[float]` table | 9.0 | 1.53 |
| int two-lane multiply, packed x in a struct field (`q.pk[c + k]`) | 5.2 | 2.6 |
| the same, packed x passed as a `List[int]` parameter (kept) | 4.8 | 2.9 |
| the same, inner `for k in 0..8` instead of unrolled | 6.6 | 2.1 |
| the same, two rows per call (unrolled) | 5.9 | 2.3 |
| the same, eight lists indexed by the loop counter (no bounds checks) | 8.2 | 1.7 |
| the same, four rows, inner `for k in 0..8` | 7.4 | 1.9 |

The kept form is in `src/llm/quant.ail` (`row4`, `pack_x`). The forms that
should have been faster (more rows per call to share each x load, or no bounds
checks) lose because of weaknesses 1 and 2.

## 1. Loop-carried accumulators spilled, one stack slot per SSA version

`codegen/alloc.ail` is a linear scan where each value keeps one location for
its whole life. In an unrolled loop body each `s = s.wrapping_add(...)` is a
new value with one definition and one use. Once the body has more live values
than free registers, these short values lose to longer-lived ones and are
spilled, each to its own slot, so the accumulator chain goes through memory:
a store and a reload (store forwarding, about 5 cycles) on every add.

Reproducer (two rows of the 4-bit kernel; `row4g` in the lane's benchmark):

```ail
fn two_rows(d bytes, m QLin, bf List[float], r int, pk List[int], sx List[float], xs List[float]) List[float]
    gpr := m.cols / m.group
    wpg := m.group / 16
    rb := m.cols / 2
    mut at := m.woff + r * rb
    mut sat := m.soff + r * gpr * 2
    mut bat := m.boff + r * gpr * 2
    so := gpr * 2
    mut c := 0
    mut a0 := 0.0
    mut a1 := 0.0
    for g in 0..gpr
        mut s0 := 0
        mut s1 := 0
        for _w in 0..wpg
            v0 := d.i64_le(at)
            v1 := d.i64_le(at + rb)
            p0 := pk[c]
            s0 = s0.wrapping_add((v0 & 64424509455).wrapping_mul(p0))
            s1 = s1.wrapping_add((v1 & 64424509455).wrapping_mul(p0))
            p1 := pk[c + 1]
            s0 = s0.wrapping_add(((v0 >> 4) & 64424509455).wrapping_mul(p1))
            s1 = s1.wrapping_add(((v1 >> 4) & 64424509455).wrapping_mul(p1))
            # ... the same for c + 2 to c + 7, shifts 8 to 28
            at += 8
            c += 8
        a0 += bf[d.u16_le(sat)] * sx[g] * high_lane(s0) + bf[d.u16_le(bat)] * xs[g]
        a1 += bf[d.u16_le(sat + so)] * sx[g] * high_lane(s1) + bf[d.u16_le(bat + so)] * xs[g]
        sat += 2
        bat += 2
    [a0, a1]
```

Inner loop as generated (one step of each row):

```text
mov    0x8(%r9,%r15,8),%rcx      # pk[c + 1]
mov    %r14,%rbx
sar    $0x4,%rbx
movabs $0xf0000000f,%r10
and    %r10,%rbx
imul   %rcx,%rbx
mov    -0x118(%rbp),%rax         # s0, previous version, from its slot
add    %rbx,%rax
mov    %rax,-0x130(%rbp)         # s0, new version, to a new slot
mov    %r8,%rbx
sar    $0x4,%rbx
movabs $0xf0000000f,%r10
and    %r10,%rbx
imul   %rbx,%rcx
mov    -0x128(%rbp),%rax         # s1, the same
add    %rcx,%rax
mov    %rax,-0x138(%rbp)
```

The values that hold registers instead are the outer loop's (`gpr`, `sat`,
`bat`, `so`, `a0`, `a1`, `sx`, `xs`, `bf`), live through the inner loop but
not used in it. ADR 0848's holes cover only loops that never touch a value;
here the group loop touches them, so they keep their registers through the
`_w` loop. The single-row kernel has just few enough live values to stay in
registers; one more row costs 20 to 50 percent instead of saving the shared
`pk` loads and checks.

What would fix it: live-range splitting at inner-loop boundaries (spill outer
values around an inner loop that does not use them, as the holes do for loops
that never touch them), and coalescing the versions of an accumulator chain
into one location, so a spilled accumulator is at worst one slot updated in
place (`add %rcx,-0x118(%rbp)`).

## 2. No unrolling of constant-trip inner loops

`for k in 0..8` with `pk[c + k]` and `v >> (4 * k)` keeps its loop (counter,
`shl`, `sarx`, compare, branch per step) and costs 6.6 ms against 4.8 ms
written out by hand. The written-out form then hits weakness 3.

```ail
for k in 0..8
    s = s.wrapping_add(((v >> (4 * k)) & 64424509455).wrapping_mul(pk[c + k]))
```

```text
mov    %r14,%r13
shl    $0x2,%r13
sarx   %r13,%r8,%r13
movabs $0xf0000000f,%r10
and    %r10,%r13
lea    (%rbx,%r14,1),%r11
mov    (%r12,%r11,8),%r11
imul   %r13,%r11
add    %r11,%r15
add    $0x1,%r14
cmp    $0x8,%r14
jl     ...
```

Here native.bce.10 does remove the check on `pk[c + k]` (`c` is fixed in the
`k` loop): only unrolling is missing. Unrolling a counted loop with a constant
trip count of at most 8 or 16 would give the hand-written body with no checks.

## 3. Bounds checks stay on `xs[c + k]` when `c` steps by a constant

The unrolled kernel reads `pk[c]` to `pk[c + 7]` with `c += 8` per pass of the
`_w` loop. native.bce.10 needs `c` fixed in the loop and native.bce.1/8 a
plain counter, so all eight checks stay (a `cmp`/`jae` pair each):

```ail
for _w in 0..wpg
    v := d.i64_le(at)
    s = s.wrapping_add((v & 64424509455).wrapping_mul(pk[c]))
    s = s.wrapping_add(((v >> 4) & 64424509455).wrapping_mul(pk[c + 1]))
    # ... pk[c + 7]
    at += 8
    c += 8
```

```text
lea    0x1(%r13),%rbx
cmp    %rcx,%rbx
jae    <trap>
mov    0x8(%r9,%r13,8),%rbx
```

A guard of the native.bce.16 kind would cover it: with `c = c0 + 8 * i` for the
loop's counter `i < n`, test `0 <= c0` and `c0 + 8 * n <= pk.len()` once
before the loop. The form with no checks (eight lists, each indexed by the
counter) shows what the checks cost only through weakness 1: it spills.

## 4. A list in a struct field reloads its length and data pointer

`q.pk[c + k]` with `q` a struct parameter reloads `q.pk`'s length and element
pointer from memory at every access (`cmp (%r15),%r13`, `mov 0x10(%r15),%r10`).
native.fwd.4 hoists such reads only out of loops with no store; this loop has
none, but they stay. Passing the list itself as a parameter (native.bce.11)
gave 5.2 -> 4.8 ms.

## 5. Constants rematerialised at every use

`64424509455` (`0xf0000000f`) is rebuilt by a `movabs` before each `and`, 16
times per u64 word, though a register is free in the single-row kernel. One
uop each, about 6 percent of the loop's instructions.

## 6. Float kernel: what the old loop spent its time on

The old `row4` (u32 words, f64) did per nibble: `sar`, `and`, `vxorpd`,
`vcvtsi2sd`, `lea`, `cmp`/`jae` (the check on `x[c + k]`, weakness 3),
`vmovsd`, `vmulsd`, `vaddsd`, about 10 instructions per multiply-add, with
every add on the one accumulator. That is about 2.5 cycles per multiply-add,
issue-bound, which is why four accumulators did not help. The 16-entry table
for nibble-to-float trades `vxorpd`+`vcvtsi2sd` for a checked load and gains 3
percent. native.vec.4-6 cannot help: the dot product carries a float sum, and
int vectorisation has no multiply or shift.

## 7. `par` dispatch on small loops

Measured on the shared container (best of five): a `par` comprehension over 256
rows of this kernel (0.4 M multiply-adds, 150 us on one core) took as long as
the sequential loop; 1536 rows reached 1.8 to 2.4 times, 8960 rows about 2.1
times on 4 workers. The 12-head attention `par` loses to the sequential loop
below about 128 positions (8 positions: 20 us sequential, 80 to 120 us par).
The runtime's estimate of "about 65536 operations" per iteration is the same
for every loop here (conc.par.17), so it never chooses fewer workers for a
small loop. ail-llm now stacks q, k and v (and gate and up) into one `par`,
and runs attention in parallel only from 128 positions.

## 8. The 8-bit kernel

`row8` uses row4's two-lane multiply with bytes: one u64 word holds eight
weights, masked as bytes `k` and `k + 4` (`0xff000000ff`) times the packed pair,
so four multiplies per word. Same micro-benchmark (8960 x 1536, group 64, 8-bit,
best of 50), in two runs: the container at load 8 and at load 3 (other lanes):

| Kernel form | 1 thread | `par` |
|---|---|---|
| float, as before (u32 words) | 11.6 / 9.9 ms | 4.7 / 3.4 ms |
| int two-lane, one u64 word per pass (kept) | 8.3 / 5.6 ms | 3.6 / 1.8 ms |
| the same, two words per pass | 8.4 / 6.0 ms | 3.4 / 1.8 ms |
| 4-bit row4 on the same machine, for scale | 5.0 / 4.3 ms | 3.0 / 1.4 ms |

Two words per pass gains nothing: the extra live word and the second load's
bounds check cost what the shorter loop saves (weaknesses 1 and 3). The 8-bit
kernel does half as many weights per load and per check as row4, so its
time per weight stays above row4's.

Precision: with q up to 255, scaling x by the group's largest `|x|` leaves 17
bits (`|xi| <= 2^31 / (255 * 64)`). pack_x instead scales the group's sum of
`|x|` to `2^31 / 255`, the bound the lane sums need; on the benchmark's input
(uniform values with one outlier of 20x in 97) the largest output error fell
from 2.3e-5 to 1.4e-6 of the largest output. Both kernels use it.
