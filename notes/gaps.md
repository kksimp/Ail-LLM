# What ail-llm needs from AIL: profile and gap list

2026-11-28. AIL main 90cd3c86 (after seed-2026.11.28b: `bytes.dot_i8`, f16 reads), ail-llm
main c486a66. Machine: the cloud container, Xeon 2.1 GHz, 4 cores with one thread each, AVX2
and AVX-VNNI, nothing else running. The real model cannot be downloaded there, so the model
is `tools/synth_model.py`: random 4-bit weights with the 1.5B coder model's shapes. Timings
do not depend on the weights; nothing here says anything about output quality. Nothing was
measured on the Mac or on ARM64.

Every item is filed on kksimp/ail. [notes/compiler.md](compiler.md) holds the earlier findings
(#1598, #1623, #1628); this file does not repeat them.

## Where a run stands

| | Today | Reference on the same 4 cores | Gap |
|---|---|---|---|
| Decode (10 positions cached) | 4.75 tok/s | 20 to 30 tok/s with the C kernel below | 4 to 6x |
| Prefill (300 tokens) | 16 tok/s | 50 to 80 tok/s with the C kernel below | 3 to 5x |
| Load | 5 ms | | |
| Peak memory (316 positions) | 1,034 MB, 868 MB of it the mapped weights | | |

The references are estimates from kernel speeds, not runs of another runner: the C kernels
in `tools/ceiling/` (measurement only) do the same products on the same machine.

## Decode: one token, by section

`step` with a clock around each section, mean of 24 tokens:

| Section | 1 thread | 4 threads | Share at 4 | Speedup |
|---|---|---|---|---|
| q, k, v products | 40.5 ms | 17.1 ms | 7.0% | 2.37x |
| o product | 30.6 | 14.3 | 5.8% | 2.14x |
| gate and up products | 348.0 | 115.7 | 47.0% | 3.01x |
| down product | 159.8 | 59.5 | 24.2% | 2.69x |
| output head | 104.5 | 31.9 | 13.0% | 3.27x |
| SwiGLU (`exp`) | 4.1 | 4.0 | 1.6% | |
| attention, 10 positions | 1.0 | 1.8 | 0.7% | |
| norms, residuals, rope, cache push | 1.1 | 1.5 | 0.6% | |
| whole token | 690 | 246 | | 2.8x |

With 600 positions cached, attention is 24.7 ms (9.8%) and everything else is unchanged.

So 97% of a token is five weight products, and the four cores give 2.8x.

## The decode kernel against the hardware

One 8960 x 1536 4-bit product, group 64 (GMAC/s is 10^9 multiply-adds a second):

| Kernel | 1 core | 4 cores |
|---|---|---|
| `row4`, the two-lane integer multiply (scalar) | 3.1 GMAC/s | 10.0 |
| `dot_u8i8` on a 64-byte slice per group, one byte per weight | 5.4 | 16.8 |
| `dot_u8i8` on a whole row (not usable: no groups) | 14.0 | |
| C, AVX2, packed nibbles times `i8`, one horizontal sum per group | 20.6 | 57.8 |
| C, the same with group sums kept in vector lanes | 25.8 | 90.8 |
| C, nibbles times `i16` (`vpmaddwd`) | 11.1 | 31.7 |
| C, nibbles to `f32`, FMA | 10.5 | 25.1 |

`row4` was 2.9 before the #1598 fixes. A short `dot_u8i8` costs 13.5 ns a call for 32 bytes
and 16.1 ns for 64 (ADR 1324 gives 1.5 ns for 32), so per group it is barely faster than
`row4`, and it needs twice the memory. The C kernel quantizes the activations to `i8` per
group, as llama.cpp does; ail-llm's `pack_x` keeps about 21 bits. Moving to 8 or 16 bits
changes the numbers, and the reference with them.

## Prefill

A 1536 x 1536 by 1536 x 128 product (one layer's o for a block of 128 tokens):

| Kernel | 1 core | 4 cores |
|---|---|---|
| ail-llm `group4` (f64, two tokens a lane) | 10.8 GMAC/s | |
| `Tensor[f32].matmul` | 6.5 to 7.3 | 18.5 to 20.9 |
| `Tensor[float].matmul` | 2.8 | 8.5 |
| C, f32, plain triple-loop order, AVX2 multiply then add | 17.6 | 59.4 |
| C, the same order, 4 x 16 block of the result held in registers | 30.0 | 115.6 |

The last two give the triple loop's bits (compared): the order std.tensor.7 defines costs
nothing when many elements' sums run side by side.

Stack samples of a 300-token prefill (gdb, all 5 threads, 225 samples): 32% in `group4`,
49% of thread time asleep (the caller waiting for its region, workers waiting for the next),
8.4% waiting for the allocator's lock, 3.6% in `block_x` on the main thread. Prefill scales
2.47x on 4 cores (7.0 to 17.4 tok/s at 128 tokens).

## Parallel regions

A token starts 113 regions (4 a layer and the head), each as 16 chunks: 1,808 task records.
Over 4 s of decoding each worker is on a core 74% of the time. The main thread sleeps
through every region and is woken as chunks finish: 3,800 voluntary and 7,500 involuntary
context switches a second.

| Region | In order | On the pool | Speedup |
|---|---|---|---|
| 8960 rows x 1536 | 4,423 us | 1,376 us | 3.21x |
| 1536 rows x 8960 | 4,212 us | 1,576 us | 2.67x |
| 1536 rows x 1536 | 761 us | 355 us | 2.14x |
| 256 rows x 1536 | 221 us | 116 us | 1.91x |

The C kernel with OpenMP gets 3.3x on a 1536 x 1536 region of 87 us.

## The list, in priority order

| # | Gap | Evidence | Expected on these 4 cores | Issue |
|---|---|---|---|---|
| 1 | A byte dot over packed nibbles (MLX and GGUF orders), and short byte dots without the 13 ns fixed cost (inlined, or one call per row giving block sums); `vpmaddubsw`, VNNI and `sdot` levels | kernel table above | decode 4.75 to 20 to 30 tok/s | [kksimp/ail#1629](https://github.com/kksimp/ail/issues/1629) (new) |
| 2 | `Tensor[f32].matmul` register-blocked; a `Tensor[f32]` from `bytes` | prefill table above | prefill 16 to 50 to 80 tok/s | [#1630](https://github.com/kksimp/ail/issues/1630) (new) |
| 3 | `par`: one wake per region, the caller runs chunks, workers stay hot between back-to-back regions, no allocation per chunk, allocator lock | region table above | 1.25x now; turns #1629's 4x into 6x | [#1631](https://github.com/kksimp/ail/issues/1631) (new) |
| 4 | The Metal path: integer buffers, 32-bit integer math, batched dispatches, no second copy of the weights | compiler.md section 9; not measured here | the only route to MLX speed on the Mac | [#1623](https://github.com/kksimp/ail/issues/1623) (open; comment added) |
| 5 | Vectoriser: integer loops over `bytes` (multiply, shift, exact sums), all 16 vector registers, vector `exp`; offset accesses for attention | 0.6 ns per element scalar; two multipliers spilled in `group4`; `exp` 10.4 ns; attention 9.8% at 600 positions | new formats as plain AIL; 10 to 20% of prefill; 10% of a token after #1629 | [#1632](https://github.com/kksimp/ail/issues/1632) (new), [#1628](https://github.com/kksimp/ail/issues/1628) (open; numbers added) |
| 6 | Half-precision store and dot for the KV cache; `fs.map` page-in hints | 115 KB a position in f64: 470 MB at 4,096 | memory on the 8 GB Mac, cold first token | [#1633](https://github.com/kksimp/ail/issues/1633) (new) |

Already done or planned, not filed again: #1598's items (ADRs 1316 to 1323; status comment
added there), #1596, #1616, `f16_le`/`bf16_le` reads (ADR 1325), packed `List[f32]`.

What ail-llm does when they land: 1, replace `row4`/`row8` and `pack_x` (the activations go
to 8 or 16 bits, and `tools/ref/ref.py` with them); 2, dequantize a row block to `f32` and
call `matmul`, dropping `group4`/`fold2`/`block_x`; 3, nothing; 5, delete the copies and
thresholds that work around the vectoriser.

## Filed later the same day

From the research round ([docs/RESEARCH.md](../docs/RESEARCH.md)), all on kksimp/ail:

| Issue | What |
|---|---|
| #1637 | the checker as a library |
| #1638 | integer-result GPU kernels equal to the CPU's without `--accel` |
| #1639 | value ranges choose lane widths and instructions |
| #1640 | the runtime picks between forms known to give the same bits |
| #1641 | back-to-back parallel regions fused |
| #1642 | rectangular nested lists as one block; comprehension results reuse the destination |
| #1644 | the collector scans and fully counts `List[float]`: 258 MB live costs 870 MB resident |
| #1645 | `fs.map`: unmap, lock / advise / drop ranges, a writable shared mapping |
| #1647 | byte-lane operations or a declarative block dot: one kernel for every quantized format |
| #1648 | `par`: core classes, worker count per site, chunks claimed from a counter |
| #1649 | GPU results that stay on the device; one command buffer a pass |
| #1650 | GPU float semantics (fast math is on today), a device probe, calls in kernels |
| #1651 | GPU SIMD-group reductions, tile matmul, no-copy slices, warm pipelines, f16 storage |
| #1652 | `hash.sha256` at 119 MB/s |
| #1663 | file I/O under disk speed: `file.Reader` 4x, `fs.read_bytes` over 1 GiB 2.8x, writes 2x, bytes to floats under 1 GB/s |
| #1653 | integer block product with tokens in the lanes: 8 tokens in one pass cost 2.5 passes |

## How to repeat

```sh
python3 tools/synth_model.py /tmp/m4            # 0.87 GB, a few seconds
./run.sh /tmp/m4 x --ids "1 2 3 4 5 6 7 8" -n 48 --quiet
AIL_THREADS=1 ./run.sh /tmp/m4 x --ids "1 2 3 4 5 6 7 8" -n 16 --quiet
AIL_PAR_LOG=1 ./run.sh /tmp/m4 x --ids "1 2" -n 2 --quiet 2>&1 | grep -c '^par:'
tools/ceiling/run.sh                            # the C reference kernels
```

The per-section clock and the micro-benchmarks were scratch programs over a copy of
`src/llm`; their bodies are in the issues.
