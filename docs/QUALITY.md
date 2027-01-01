# Quality of the formats and modes

What a quantized file loses against its full-precision model, and what each CPU mode of ail-llm adds, beside llama.cpp on
the same files. Each cell is the mean KL divergence from the full-precision model's predictions (lower is better, 0 is
the same model) and how often the likeliest token is the same one, in percent (higher is better).

In short: on GGUF files `--act 8`, how they run on the CPU unless you say otherwise, loses what llama.cpp loses, at most 3% more on every file here, and the exact
mode less than both: a third of it on some Q8_0 files. `--q6 fast` gives `--act 8`'s numbers. Two places lose more than they need to: the 8-bit
cache on files of 5 bits and up, and `--act 8` on 8-bit MLX files (last section).

## GGUF files

The files without a model name are Qwen2.5 1.5B. 8 chunks, 2,040 predictions a cell.

| file | llama.cpp | `--act 8` | `--act 8 --kv i8` |
|---|---|---|---|
| Q8_0 | 0.0010 / 98.2 | 0.0009 / 98.5 | 0.0046 / 96.9 |
| Q6_K | 0.0067 / 95.3 | 0.0068 / 94.8 | 0.0111 / 94.3 |
| Q5_K_M | 0.0119 / 93.5 | 0.0122 / 94.0 | 0.0150 / 93.5 |
| Q4_K_M | 0.0355 / 89.3 | 0.0354 / 90.1 | 0.0385 / 88.5 |
| IQ4_XS | 0.0332 / 89.7 | 0.0326 / 90.2 | 0.0337 / 89.5 |
| Q4_0 | 0.0640 / 86.4 | 0.0640 / 86.7 | 0.0672 / 86.0 |
| IQ3_M | 0.0905 / 84.3 | 0.0902 / 84.1 | 0.0936 / 84.6 |
| Q3_K_M | 0.1174 / 81.9 | 0.1176 / 82.0 | 0.1215 / 81.6 |
| IQ2_M | 0.3543 / 69.9 | 0.3540 / 69.8 | 0.3539 / 69.9 |
| Q2_K | 0.5525 / 62.5 | 0.5511 / 63.0 | 0.5605 / 63.5 |
| Llama 3.2 1B Q8_0 | 0.0009 / 98.4 | 0.0009 / 98.4 | 0.0012 / 97.9 |
| Llama 3.2 1B Q4_K_M | 0.0383 / 89.4 | 0.0382 / 89.2 | 0.0391 / 88.4 |
| Gemma 3 1B Q8_0 | 0.0037 / 97.9 | 0.0034 / 97.8 | 0.0048 / 97.0 |
| Gemma 3 1B Q4_K_M | 0.0671 / 88.1 | 0.0677 / 88.2 | 0.0686 / 87.9 |
| LFM2 1.2B Q8_0 | 0.0015 / 97.0 | 0.0014 / 97.3 | 0.0016 / 97.4 |
| LFM2 1.2B Q4_K_M | 0.0762 / 82.9 | 0.0765 / 83.2 | 0.0765 / 82.7 |
| Granite 4.0 H 350M Q8_0 | 0.0060 / 95.0 | 0.0060 / 94.8 | 0.0060 / 95.2 |
| Granite 4.0 H 350M Q4_K_M | 0.1864 / 75.9 | 0.1879 / 75.3 | 0.1875 / 74.8 |

`--act 8 --q6 fast` equals the `--act 8` column in every digit shown on the files that have it (the K-quants).

The exact mode is slower to score, so it was run on the first 4 chunks, and the other two columns are cut to the same:

| file | llama.cpp | exact | `--act 8` |
|---|---|---|---|
| Q8_0 | 0.0010 / 97.9 | 0.0003 / 98.9 | 0.0009 / 98.5 |
| Q6_K | 0.0065 / 95.2 | 0.0032 / 96.6 | 0.0067 / 95.3 |
| Q5_K_M | 0.0116 / 94.6 | 0.0084 / 95.7 | 0.0120 / 94.9 |
| Q4_K_M | 0.0336 / 89.9 | 0.0309 / 90.8 | 0.0332 / 91.4 |
| IQ4_XS | 0.0334 / 91.5 | 0.0298 / 92.4 | 0.0327 / 92.0 |
| Q4_0 | 0.0652 / 86.1 | 0.0638 / 86.5 | 0.0655 / 86.6 |
| IQ3_M | 0.0951 / 85.1 | 0.0910 / 85.6 | 0.0943 / 85.4 |
| Q3_K_M | 0.1113 / 83.9 | 0.1074 / 83.5 | 0.1117 / 83.8 |
| IQ2_M | 0.3638 / 71.2 | 0.3604 / 71.3 | 0.3619 / 71.1 |
| Q2_K | 0.5586 / 64.9 | 0.5525 / 65.3 | 0.5597 / 65.7 |
| Llama 3.2 1B Q8_0 | 0.0010 / 98.5 | 0.0005 / 99.4 | 0.0010 / 98.8 |
| Llama 3.2 1B Q4_K_M | 0.0382 / 90.5 | 0.0359 / 90.0 | 0.0376 / 90.3 |
| Gemma 3 1B Q8_0 | 0.0045 / 98.1 | 0.0021 / 98.5 | 0.0038 / 98.2 |
| Gemma 3 1B Q4_K_M | 0.0752 / 88.5 | 0.0742 / 88.7 | 0.0753 / 88.5 |
| LFM2 1.2B Q8_0 | 0.0015 / 97.3 | 0.0006 / 98.1 | 0.0015 / 97.1 |
| LFM2 1.2B Q4_K_M | 0.0835 / 82.6 | 0.0788 / 83.0 | 0.0841 / 82.6 |
| Granite 4.0 H 350M Q8_0 | 0.0059 / 95.8 | 0.0017 / 97.6 | 0.0058 / 95.8 |
| Granite 4.0 H 350M Q4_K_M | 0.1909 / 77.4 | 0.1665 / 78.3 | 0.1917 / 76.6 |

## MLX files

Qwen2.5 1.5B again, groups of 64, converted from the full-precision weights by mlx-lm. llama.cpp doesn't read them.

| file | `--act 8` | `--act 8 --kv i8` |
|---|---|---|
| MLX 8-bit | 0.0037 / 96.2 | 0.0067 / 95.6 |
| MLX 6-bit | 0.0070 / 95.3 | 0.0109 / 93.9 |
| MLX 5-bit | 0.0223 / 91.6 | 0.0249 / 90.9 |
| MLX 4-bit | 0.0861 / 84.7 | 0.0865 / 84.4 |
| MLX 3-bit | 0.4462 / 65.4 | 0.4622 / 64.7 |
| MLX 2-bit | 5.0242 / 12.1 | 5.0562 / 11.4 |

On the first 4 chunks:

| file | exact | `--act 8` |
|---|---|---|
| MLX 8-bit | 0.0005 / 98.5 | 0.0036 / 95.8 |
| MLX 6-bit | 0.0050 / 95.4 | 0.0068 / 95.6 |
| MLX 5-bit | 0.0186 / 92.8 | 0.0213 / 92.5 |
| MLX 4-bit | 0.0815 / 87.2 | 0.0828 / 87.2 |
| MLX 3-bit | 0.4203 / 68.9 | 0.4232 / 69.0 |
| MLX 2-bit | 4.9854 / 14.5 | 4.9820 / 14.2 |

Until this page was measured, `--act 8` lost more on the widths that ail-llm widens as it loads: 5.36 at 2 bits, 0.457 at 3,
0.0285 at 5 and 0.0113 at 6. The mode gives back what its rounding takes at the middle of a 4-bit weight's range, and those
codes sat far from it; they now load nearer to it, with the same weights (`src/llm/mlx_wide.ail`).

## The 8-bit cache

| file | llama.cpp, f16 cache | llama.cpp, `q8_0` cache | `--act 8` | `--act 8 --kv i8` |
|---|---|---|---|---|
| Q8_0 | 0.0010 / 98.2 | 0.0022 / 97.8 | 0.0009 / 98.5 | 0.0046 / 96.9 |
| Q4_K_M | 0.0355 / 89.3 | 0.0366 / 89.1 | 0.0354 / 90.1 | 0.0385 / 88.5 |
| Llama 3.2 1B Q8_0 | 0.0009 / 98.4 | 0.0010 / 97.9 | 0.0009 / 98.4 | 0.0012 / 97.9 |
| Llama 3.2 1B Q4_K_M | 0.0383 / 89.4 | 0.0386 / 88.7 | 0.0382 / 89.2 | 0.0391 / 88.4 |
| Gemma 3 1B Q8_0 | 0.0037 / 97.9 | 0.0041 / 97.3 | 0.0034 / 97.8 | 0.0048 / 97.0 |
| LFM2 1.2B Q8_0 | 0.0015 / 97.0 | 0.0015 / 97.1 | 0.0014 / 97.3 | 0.0016 / 97.4 |
| Granite 4.0 H 350M Q8_0 | 0.0060 / 95.0 | 0.0062 / 94.6 | 0.0060 / 94.8 | 0.0060 / 95.2 |

## Where a mode loses more than it needs to

- **`--kv i8` on files of 5 bits and up.** The rounding of the keys costs about 0.003 on Qwen2.5 1.5B, which only shows where the
  file itself loses little. llama.cpp's `q8_0` cache loses less there because it multiplies queries and keys by a
  Hadamard matrix first, which spreads a head's few large numbers over all of them and leaves every product as it was.
  With half-precision keys and 8-bit values (`AIL_LLM_KV8=kf16`) the loss was 0.0001. Below 5 bits the file's own loss hides it.
- **`--act 8` on 8-bit MLX files.** A weight is read as two 4-bit halves, whose inputs `x` and `16x` share one 8-bit scale, so the
  low half's input keeps 4 bits. The result is still better than Q6_K's. The exact mode, or a Q8_0 GGUF file, has no such loss.

## How to repeat it

The text is the test part of WikiText-2 (raw), 512 tokens a chunk; the reference is each model's F16 file through
llama.cpp (d5a0235). The two programs agree there: F16 through ail-llm is within 0.0001 of it on all five models, and each
reads the file the other writes.

```sh
llama-perplexity -m f16.gguf -f wiki.test.raw -c 512 --chunks 8 --kl-divergence-base ref.kl
llama-perplexity -m FILE.gguf --kl-divergence-base ref.kl --kl-divergence
ail-llm perplexity FILE.gguf --kl-divergence-base ref.kl --kl-divergence --act 8
```

Measured on Linux x86-64. The modes' numbers don't depend on the machine or the thread count
([USAGE.md](USAGE.md), "Same bits on every machine"). 8 chunks are a small sample: the standard error of the divergence is
about 3% of it, and differences under that say nothing.
