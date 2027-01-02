# Benchmarks

ail-llm against [mlx-lm](https://github.com/ml-explore/mlx-lm) and
[llama.cpp](https://github.com/ggml-org/llama.cpp) on one Apple M2 with 8 GB. Each engine
runs the same model file as ail-llm: mlx-lm the MLX 4-bit directory, llama.cpp the Q4_K_M
GGUF file. All numbers are tokens per second unless a unit is given; higher is better for
speed, lower for load time and memory.

- [At a glance](#at-a-glance)
- [1.5B model](#15b-model): [against mlx-lm](#15b-against-mlx-lm-mlx-4-bit-file),
  [against llama.cpp](#15b-against-llamacpp-q4_k_m-gguf-file), [0.5B in Q8_0](#05b-against-llamacpp-q8_0-gguf-file), [ail-llm's CPU modes](#15b-ail-llms-cpu-modes),
  [long prompts, KV cache forms (cloud)](#15b-long-prompts-kv-cache-forms-cloud)
- [7B model](#7b-model): [against mlx-lm](#7b-against-mlx-lm-mlx-4-bit-file),
  [against llama.cpp](#7b-against-llamacpp-q4_k_m-gguf-file)
- [Music, speech and voice models](#music-speech-and-voice-models)
- [Dory 2.0](#dory-20-against-llamacpp)
- [Where it is behind](#where-it-is-behind)
- [Windows](#windows)
- [How it was measured](#how-it-was-measured) and [how to reproduce](#reproduce)

## At a glance

GPU, generating text (decode):

| model | file | ail-llm | other engine |
|---|---|---|---|
| 1.5B | MLX 4-bit | 76.6 to 96.1 | mlx-lm 76.9 to 87.4 |
| 0.5B | Q8_0 GGUF | **125 to 154** | llama.cpp 93 to 123 |
| 1.5B | Q4_K_M GGUF | 66.4 to 79.2 | llama.cpp 68.8 to 74.5 |
| 7B | MLX 4-bit | **21.7 to 22.4** | mlx-lm 18.5 to 21.5 |
| 7B | Q4_K_M GGUF | 19.9 to 20.1 | llama.cpp 19.8 to 19.9 |

GPU, reading the prompt:

| model | file | ail-llm | other engine |
|---|---|---|---|
| 1.5B | MLX 4-bit | **595 to 807** | mlx-lm 457 to 710 |
| 0.5B | Q8_0 GGUF | 1,442 to 2,729 | **llama.cpp 2,270 to 3,191** |
| 1.5B | Q4_K_M GGUF | 449 to 755 | **llama.cpp 643 to 880** |
| 7B | MLX 4-bit | 77 to 82 | **mlx-lm 88 to 90** |
| 7B | Q4_K_M GGUF | 82 to 85 | llama.cpp 52 to 117 |

The 1.5B ranges go over prompts of 75, 200, 800 and 2,350 tokens. ail-llm generates faster than mlx-lm on both MLX files (level after
2,350 tokens on the 1.5B) and than llama.cpp on the 0.5B Q8_0 file. On the 1.5B Q4_K_M file it is 5% ahead of
llama.cpp after a short prompt and 3.5% behind after 2,350 tokens; the 7B is level. It reads prompts faster than mlx-lm on the 1.5B MLX
file; the other engines are ahead on the GGUF files of the 0.5B and 1.5B and on the 7B MLX file, and on the 7B GGUF file the two ranges overlap.

## 1.5B model

Qwen2.5-Coder-1.5B-Instruct. ail-llm's GPU rows use `--gpu-token stdh`.

### 1.5B against mlx-lm (MLX 4-bit file)

| GPU | ail-llm | mlx-lm |
|---|---|---|
| prompt, 75 tokens | **595** | 457 |
| prompt, 200 tokens | **722** | 594 |
| prompt, 800 tokens | **807** | 710 |
| prompt, 2,350 tokens | **795** | 687 |
| prompt, about 4,000 tokens | **691 to 693** | 660 to 664 |
| decode after 75 tokens | **96.1** | 85.6 |
| decode after 200 tokens | **94.1** | 87.4 |
| decode after 800 tokens | **89.8** | 81.7 |
| decode after 2,350 tokens | 76.6 | 76.9 |
| decode after about 4,000 tokens | 68.3 | 68.5 to 68.6 |
| loading the model | **0.27 to 0.32 s** | 0.6 s |
| whole command, prompt of 307 tokens, 32 generated | **1.04 s** | 3.02 s |
| first token after that, prompt of 800 tokens | **998 ms** | 1,129 ms |
| peak memory footprint, prompt of 75 tokens | **1,109 MB** | 1,306 MB |
| peak memory footprint, prompt of 800 tokens | **1,103 MB** | 1,733 MB |
| peak resident memory | 1.92 to 1.94 GB | **1.20 to 1.21 GB** |

Measured 2027-01-01, medians of five rounds in turn, mlx-lm 0.32.2; mlx-lm's rows are its second, warm pass. The decode
rows after 75 and 800 tokens are from the night after, both engines without a repetition penalty; in those after 200 and 2,350 ail-llm alone
had the penalty of 1.1 that the model's own settings ask for, which costs it 2 to 3%. The 4,000-token rows are from 2026-12-10, two runs each. Footprint is the memory a process owns.
The load (but mlx-lm's) and the whole command are from the evening of that day, five runs each in turn; mlx-lm's command includes Python's start. In those runs
ail-llm owned 1,106 MB with the directory as MLX wrote it and 226 MB with one that `align` laid out, mlx-lm 1,625 MB. The laid-out
directory was not faster: 0.56 s to load and 1.52 s in all, at 501 tok/s for the prompt, always run after the other two.

### 1.5B against llama.cpp (Q4_K_M GGUF file)

| GPU | ail-llm | llama.cpp |
|---|---|---|
| prompt, 75 tokens | 449 | **643** |
| prompt, 200 tokens | 619 | **791** |
| prompt, 800 tokens | 750 | **880** |
| prompt, 2,350 tokens | 755 | **817** |
| decode after 75 tokens | **77.5** | 74.5 |
| decode after 200 tokens | **79.2** | 74.4 |
| decode after 800 tokens | 71.4 | 72.4 |
| decode after 2,350 tokens | 66.4 | **68.8** |
| memory owned, prompt of 75 tokens | 153 MB | **116 MB** |
| memory owned, prompt of 2,350 tokens | 254 MB | 253 MB |

Measured 2027-01-01 with the changes up to #855, medians of five rounds in turn; llama.cpp build 12359 with flash attention.
A start with the file in memory loads in 0.10 s, llama.cpp's in 0.16 (five rounds, the same day). Version 0.1.0 took 0.41 s
and owned 0.41 GB.

| CPU only | ail-llm, `--act 8` | llama.cpp |
|---|---|---|
| prompt, 425 tokens | **218** | 96 |
| decode, 128 tokens | 44.2 to 51.1 | 47.0 to 48.5 |
| memory owned | **140 MB** | 1,099 MB |

The CPU rows are from 2026-12-26, medians or ranges of three rounds in turn with 4 threads each. The two are level at decode: the
difference is within the spread between rounds.

### 0.5B against llama.cpp (Q8_0 GGUF file)

Qwen2.5-Coder-0.5B-Instruct, measured the same way.

| GPU | ail-llm | llama.cpp |
|---|---|---|
| prompt, 75 tokens | 1,442 | **2,270** |
| prompt, 800 tokens | 2,685 | **3,191** |
| prompt, 2,350 tokens | 2,729 | **2,809** |
| decode after 75 tokens | **149.5** | 122.8 |
| decode after 800 tokens | **129.6** | 115.1 |
| decode after 2,350 tokens | **125.0** | 92.7 |
| memory owned, prompt of 75 tokens | 125 MB | **111 MB** |

llama.cpp's last decode row scattered from 87 to 118 between rounds. Just before these changes ail-llm wrote at 59 to 65 tok/s on this file.

### 1.5B, ail-llm's CPU modes

No other engine in this table: these are ail-llm's two CPU modes on both files.

| file | mode | decode | prompt, 74 tokens | prompt, 792 tokens |
|---|---|---|---|---|
| MLX 4-bit | exact | 45.4 to 46.1 | 61.5 to 73.6 | 66.2 to 67.4 |
| MLX 4-bit | `--act 8` | 51.6 to 51.9 | 152.6 | 129.5 to 133.2 |
| Q4_K_M GGUF | exact | 26.3 to 28.2 | 43.0 to 44.5 | 36.8 to 38.7 |
| Q4_K_M GGUF | `--act 8` | 43.0 to 44.0 | 97.9 | 87.8 to 94.9 |

Measured in early December; the Q4_K_M file with `--act 8` is about twice as fast at prompts since (the table above).

On the CPU ail-llm reads the weights in place from the mapped file, so with short prompts the memory it owns
stays under 100 MB on this model. With a prompt of 8,000 tokens and an 8-bit cache (`--act 8 --kv i8`, Q4_K_M):

| memory owned | prompt | decode |
|---|---|---|
| 231 MB | 140.8 tok/s | 22.6 tok/s |

Measured 2026-12-26 with 6 threads, medians of three runs. It was 295 MB before
[#780](https://github.com/kksimp/Ail-LLM/pull/780) and the newer AIL.

### 1.5B, long prompts, KV cache forms (cloud)

Not the M2: a cloud box with 4 x86-64 cores shared with other jobs (load average 3.5 to
7.5), 2026-12-12, AIL 418e40c5, ail-llm's CPU exact mode, a prompt of this repository's
sources then 32 tokens. Prompt / decode tok/s, then peak resident memory with the mapped
weights. `--kv i8` is the `q8_0` form (its default for this model).

| file, prompt | `--kv f16` (default) | `--kv i8` |
|---|---|---|
| MLX 4-bit, 3,920 tokens | 16.5 / 6.1, 1,296 MB | 15.8 / 5.3, 1,152 MB |
| Q4_K_M GGUF, 3,920 tokens | 22.6 / 9.9, 1,420 MB | 16.8 / 4.3, 1,281 MB |
| MLX 4-bit, 17,356 tokens | 16.4 / 4.7, 2,259 MB | 11.6 / 3.8, 1,699 MB |

The cache itself: 113 MB against 60 MB at 3,920 positions, 499 MB against 265 MB at 17,356.
Quality and the other forms: [USAGE.md](USAGE.md#an-8-bit-kv-cache-an-opt-in-mode---kv-i8).

## 7B model

Qwen2.5-Coder-7B-Instruct at 4 bits, which fills most of this 8 GB machine: 5 to 6.5 GB of
swap is already in use before each run. ail-llm's GPU rows use `--gpu-token stdh`.

### 7B against mlx-lm (MLX 4-bit file)

| GPU | ail-llm | mlx-lm |
|---|---|---|
| decode | **21.7 to 22.4** | 18.5 to 21.5 |
| prompt, 74 tokens | 77 to 82 | **88 to 90** |
| load | 42 to 47 s | **under 10 s** (10 to 12 s for the whole run) |
| peak memory footprint | **3.05 GB** | 4.77 GB |

These rows are with the directory passed once through `./run.sh align` (its header padded
so the GPU can map the weights; without it ail-llm copies them all: load 101 to 122 s, 4.63
GB). ail-llm's start is still slow: 11 to 16 s copying the matrices AIL stores in one buffer
(q, k and v; gate and up), the rest compiling its GPU plan and checking the device against
the CPU while the machine swaps.

A memory mode, `AIL_LLM_GPU_PARTS=1`, maps those stacked matrices too: footprint 0.64 GB,
load 16 to 17 s, decode 2 to 4% slower (19.9 to 22.2).

### 7B against llama.cpp (Q4_K_M GGUF file)

| GPU | ail-llm | llama.cpp |
|---|---|---|
| decode | 19.9 to 20.1 (19.2 at 1,222 tokens) | 19.8 to 19.9 |
| prompt | 82 to 85 (74 tokens), 102 (1,222 tokens) | 52 to 117 (53 tokens, its own chat template) |
| whole run, start to last token | 26 to 28 s | **4.5 to 17 s** |
| peak memory footprint | **0.27 GB** | 0.33 GB |

Both engines map the file, so neither owns a copy of the weights. Before ail-llm mapped
them (`AIL_LLM_GPU_MAP=0`) the same run took 111 s and owned 4.89 GB.

A 7B model on the CPU alone (ail-llm exact, MLX file, measured 2026-12-02): decode 10.2,
prompt 5.0, 166 MB owned. `--act 8` does not fit in 8 GB at this size.

## Music, speech and voice models

The models a music app needs, each against the program people usually run it with, on the
same M2 (8 GB) with nothing else running, 2026-12-22. Seconds for the whole command unless a
row says otherwise, start and loading included; lower is better. ail-llm's rows use the GPU, with the weights and
settings of the other engine.

| task | ail-llm | other engine |
|---|---|---|
| song of 30 s, draft (`ace-synth`, turbo model, 8 steps) | **15.0 to 15.6** (2 runs) | acestep.cpp 48.2 to 48.8 (2 runs) |
| song of 180 s, draft | **44.9 to 47.6** (2 runs) | acestep.cpp 170.9 to 171.2 (2 runs) |
| song of 30 s, final (SFT model, 50 steps) | **69.5 to 70.0** (2 runs) | acestep.cpp 121.4 (the faster of 2 runs) |
| song of 180 s, final | **301.2 to 301.6** (2 runs) | acestep.cpp 484.9 to 497.8 (2 runs) |
| plan a 180 s song, 0.6B planner, loading left out (`ace-lm`) | **14.1 to 14.4** | acestep.cpp 17.8 |
| plan a 30 s song, the same | **4.2 to 4.3** | acestep.cpp 7.3 to 7.4 |
| split 180 s into stems (`demucs`) | **6.7 to 7.1** (3 runs) | demucs-mlx 10.9 to 11.4 (3 runs) |
| transcribe a 10.4 s clip, word times (`whisper`) | **2.8 to 3.9** | mlx-whisper 8.2 to 8.3 |
| transcribe a 90 s song, with fallback, no previous text | **10.2 to 11.3** (3 runs) | mlx-whisper 28.1 to 28.6 (3 runs) |
| the same, loading left out | **9.9 to 11.0** | mlx-whisper 23.5 to 24.1 |
| align words, 180 s of speech (`fa-serve`) | **2.2 to 2.3** (3 runs) | PyTorch on the CPU 4.9 to 5.2 (3 runs) |
| align words, 139 s of singing | **1.8** | PyTorch on the CPU 4.1 |
| voice conversion, 10 s clip, 30 steps (`seedvc`) | **19.0 to 19.3** | PyTorch on the GPU, loading left out 70.7 to 75.2 |
| voice converter's vocoder, 10 s in pieces | **1.6** | PyTorch on the GPU 10.0 |
| echo removal, 20 s of voice (`dereverb --gpu`) | **9.8 to 9.9** (3 runs) | onnxruntime on the CPU 32.8 to 33.7 (3 runs) |
| picture upscaling, 1024 to 4096 pixels a side (`esrgan --gpu`) | **15.9 to 17.0** (3 runs) | Real-ESRGAN's ncnn tool 29.7 to 30.6 (3 runs) |

A cover picture has no comparison yet: `flux --gpu` paints 1024 by 1024 pixels in 4 steps in **58.9 to 59.0 s** (3 runs,
2026-12-26) and owns 2.64 GB. In the same session mflux grew swap by more than our 1 GB limit for a test and was stopped in
its second step.

Peak memory of the same runs:

| task | ail-llm | other engine |
|---|---|---|
| draft song of 30 s (memory footprint) | **0.83 to 0.85 GB** | acestep.cpp 1.72 GB |
| draft song of 180 s (memory footprint) | **1.0 GB** | acestep.cpp 1.75 GB |
| final song of 180 s (memory footprint) | **1.14 to 1.16 GB** | acestep.cpp 1.81 to 1.82 GB |
| final song of 30 s (memory footprint) | **0.97 to 1.0 GB** | acestep.cpp 1.75 GB |
| song plan, 0.6B planner (memory footprint) | **0.85 GB** | acestep.cpp 1.8 GB |
| split into stems (memory footprint) | **1.5 GB** | demucs-mlx 5.3 GB |
| transcribe the song (memory footprint) | **0.62 GB** | mlx-whisper 3.1 to 3.2 GB |
| align 180 s of speech (memory footprint) | **0.48 GB** | PyTorch 1.3 GB |
| voice conversion (memory footprint) | **1.3 GB** | PyTorch 6.1 GB |
| voice converter's vocoder | **0.82 to 0.89 GB** | PyTorch 2.8 GB |
| echo removal (memory footprint) | **0.90 GB** | onnxruntime 2.24 GB |
| picture upscaling (memory footprint) | **0.77 GB** | Real-ESRGAN's ncnn tool 1.51 GB |

mlx-whisper loaded its Python from an external drive in the song's runs, so the row without loading is the fairer one; its times are from 2026-12-22, ours from 2026-12-23. Our stem times are from 2026-12-23 too, demucs-mlx's from an earlier session. demucs-mlx pushed this 8 GB Mac into swap in every run, which may cost it time; with more memory the two may be
closer. The draft songs are from 2026-12-24, both programs in turn; most of that lead is the audio decoder (11.0 against 126.8 s for 180 s), the music model alone is 6 to 10% faster. The planner's rows are from 2026-12-23, three rounds in turn; the two programs draw
different plans of nearly the same length (898 codes each for 180 s, 151 and 149 for 30 s). The final songs are from 2026-12-24 too, both programs in turn. At 180 s the audio
decoder takes 11.3 against 127 s and the music model 280 against 341 to 355 s. acestep.cpp's two runs of the 30 s song were
16 s apart (121.4 and 137.6 s), so the table has the faster one. The outputs are the other engine's where they can be compared: the same
words and word times from the aligner (in the song one word of 265 ends 0.4 s later), and the transcripts
and stems of ail-llm's own CPU path (stems within one 16-bit step).

A 180 s vocal in 19 pieces took 345 s to convert, 1.64 GB, before the vocoder's last speedup (2.6 to 1.6 s). The voice converter's times are from 2026-12-23, PyTorch's from the day before. Part of that speed comes from not converting the silence each piece is padded with, and PyTorch has not been timed on it yet. A 10 s conversion on ail-llm's CPU path takes 157 to 165 s. PyTorch's 6 GB may have swapped on this 8 GB Mac, so on one
with more memory the gap may be smaller. Our result is as close to PyTorch's as a second PyTorch run with other noise is.

**Lyric assistant.** Qwen3.5 4B, MLX 4-bit, `--gpu-token q35`, medians of 3, ail-llm and mlx-lm in turn:

| GPU | ail-llm | mlx-lm |
|---|---|---|
| prompt of 198 tokens | **0.83 s** | 1.02 s |
| prompt of 1,043 tokens | **4.03 s** | 4.24 s |
| loading and a prompt of 198 tokens | **3.2 s** | 3.5 s |
| loading and a prompt of 1,043 tokens | **6.4 s** | 6.6 s |
| decode after 198 tokens, tok/s | **35.0** | 33.0 |
| decode after 1,043 tokens, tok/s | **33.7** | 32.1 |
| peak memory footprint | **2.6 to 2.7 GB** | 3.5 to 4.1 GB |
| peak resident memory | 2.0 to 2.4 GB | **1.7 to 2.0 GB** |

Measured on 2026-12-23, resident memory on 2026-12-22 with an earlier build. The two write the same 256 tokens after the short prompt. After the long one they agree for 102 tokens, up to a near tie.

Commits, run counts and settings: [REFERENCE.md](REFERENCE.md#music-speech-and-voice-models-m2-2026-12-22).

## Dory 2.0 against llama.cpp

Nemotron Labs Dory 2.0 4B, a Q6_K GGUF file, `--gpu-token dory`, a prompt of 467 tokens and 64 generated:

| GPU, tok/s | ail-llm | llama.cpp |
|---|---|---|
| prompt, 1 loop | 242 | **252** |
| prompt, 2 loops | 167 | **173** |
| prompt, 4 loops | 106 | 107 |
| decode, 1 loop | **25.8** | 24.7 |
| decode, 2 loops | **17.7** | 17.2 |
| decode, 4 loops | **11.0** | 10.7 |

Measured 2026-12-31 on the same day, medians of three runs with the file already in memory; llama.cpp is the branch of its
pull request 32766 (98738892). ail-llm owns 0.35 to 0.53 GB; the 3.4 GB file is mapped. More in
[USAGE.md](USAGE.md#loop-counts-dory-20).

## Where it is behind

- **GGUF prompts on the GPU.** ail-llm reads a 1.5B prompt at 449 to 755 tok/s on the Q4_K_M file, where llama.cpp
  reads 643 to 880. Short prompts are furthest behind: 30% at 75 tokens, 7.5% at 2,350.
- **GGUF decode on the GPU after long prompts.** On the 1.5B Q4_K_M file 1% behind llama.cpp after 800 tokens and 3.5% after 2,350.
- **An 8B model on 8 GB.** Llama 3.1 8B Q4_K_M generates 17.75 tok/s on the GPU, llama.cpp 17.7. Loading takes 21.6 s, so a
  prompt of 300 tokens and 32 generated take 27.0 s against 8.4 s, and ail-llm owns 1.54 GB against 0.27 GB. One run each, 2026-12-31, before #840 shortened the start; not timed again.
- **Starting a 7B model.** 26 to 28 s on the GGUF file and 42 to 47 s to load the aligned MLX file,
  against 5 to 17 s for the other engines. The MLX file's stacked matrices are still copied to the
  device ([kksimp/ail#2145](https://github.com/kksimp/ail/issues/2145)).
- **The exact CPU mode on GGUF files.** At 55 to 58% of llama.cpp's decode speed in early December, and slower at
  prompts; not timed again since. `--act 8` is level at decode and more than twice as fast at prompts.
- **Memory on the MLX file on the GPU.** More resident memory than mlx-lm (1.9 against 1.2 GB), though it owns less: an MLX matrix
  is stored in several parts, which ail-llm copies once into one device buffer.
- **Speech recognition on an NVIDIA card.** Once loaded, a 90 s song takes 3.8 to 4.1 s on an RTX 3070, where
  openai-whisper takes 2.8 s in a process that has already transcribed ([Windows](#windows)).
- **The 4B song planner.** 85.1 to 85.8 s for the plan of a 3 min Final song against 79.4 to 80.6 s in acestep.cpp
  (2026-12-20). Its prompts are faster since; the whole plan is not timed again yet.
- **A song's text side.** Encoding a draft song's text takes 1.7 to 3.1 s, 0.21 s in acestep.cpp, and the detokenizer 3.1 to 3.3 s
  for 180 s, against 1.7 to 1.8. Ours run on the CPU, because on the GPU they pushed 0.4 to 1.1 GB of other programs'
  memory to swap on this 8 GB Mac.
- **Word alignment without the GPU.** The table sets our GPU against PyTorch on the CPU, where the music app's Python engine runs it. On
  the M2's CPU alone ours takes about twice as long as PyTorch: 9.2 to 10.6 s for 180 s of speech against 4.9 to 5.2 s, and
  6.6 to 7.2 s for 139 s of singing against 4.1 s.
- **Breadth on the GPU.** Most of llama.cpp's architectures run from GGUF files on the CPU
  ([ARCHITECTURES.md](ARCHITECTURES.md)); the fast whole-token GPU path covers fewer. Windows: see [Windows](#windows).

## Windows

Kaleb's desktop PC: Ryzen 9 5900X (12 cores, 24 threads), RTX 3070, Windows. Everything is greedy.

GPU, Qwen2.5-Coder-1.5B Q4_K_M, tok/s (2027-01-01, `--gpu-token stdh` on the plan of `src/llm/gnv.ail`, driver 621.47,
llama.cpp b13880 in the same minutes; ours the mean of two runs, llama.cpp's the median of three):

| | ail-llm CUDA | llama.cpp CUDA | ail-llm Vulkan | llama.cpp Vulkan |
|---|---|---|---|---|
| read 820 tokens | 11,972 | **12,014** | **10,250** | 9,475 |
| read 2,952 tokens | 10,619 | **12,139** | 9,556 | **10,305** |
| write 128 after 21 | **297** | 287 | 278 | **293** |
| write 128 after 820 | **291** | 282 | 275 | **283** |
| write 128 after 2,952 | **278** | 269 | 263 | **266** |

Shorter prompts take ail-llm 6.9 ms for 21 tokens, 12.4 ms for 74 and 17.2 ms for 162 on CUDA (llama.cpp: 6.6 ms for 21). The
tokens are the processor's (`--act exact`) for the first 32 of five prompts on both.

Other models with CUDA on the same card and day, tok/s (OLMoE: one run, a prompt of 639 tokens; the others a prompt of 820):

| | read, ail-llm | read, llama.cpp | write, ail-llm | write, llama.cpp |
|---|---|---|---|---|
| OLMoE 1B-7B Q4_K_M | 9,000 | **9,012** | 321 | **359** |
| Llama 3.2 1B Q5_K_M | 15,204 | **16,943** | 342 | **347** |
| Gemma 3 1B Q4_K_M | **18,145** | 16,023 | 272 | **294** |

CPU, reading the prompt with `--act 8` (tok/s, medians of 5 runs taken in turn, 2026-12-20 and 22):

| model (Q4_K_M) | prompt | threads | ail-llm | llama.cpp |
|---|---|---|---|---|
| Qwen2.5 1.5B | 548 tokens | 8 | **492** | 415 |
| Qwen2.5 1.5B | 548 tokens | 12 | **663** | 542 |
| Gemma 4 E2B | ~450 tokens | 1 | **159** | 119 |
| Gemma 4 E2B | ~450 tokens | 8 | **861** | 781 |
| Gemma 4 E2B | ~450 tokens | 12 | **1,063** | 996 |
| BLOOM 560M | ~430 tokens | 12 | 1,739 | **1,891** |
| GPT-2 | ~430 tokens | 12 | 5,107 | **6,269** |

CPU, generating 128 tokens with `--act 8` after a ~430-token prompt (tok/s, medians of 3 runs taken in turn, 2026-12-23):

| model (Q4_K_M) | ail-llm, 4 threads | llama.cpp, 4 threads | ail-llm, 12 threads | llama.cpp, 12 threads |
|---|---|---|---|---|
| GPT-2 | **373** | 295 | 363 | **444** |
| BLOOM 560M | **77.9** | 70.1 | 78.7 | **85.5** |
| Llama 3.2 1B | **50.7** | 46.6 | 49.2 | **49.8** |
| Qwen2.5 1.5B | 39.1 | **40.1** | 38.8 | **40.0** |
| Gemma 2 2B | **22.4** | 22.3 | 22.2 | **22.9** |
| Gemma 4 E2B | 23.4 | **25.4** | 23.0 | **26.1** |
| OLMoE 1B-7B | 43.7 | **48.8** | 43.5 | **49.6** |
| Granite 4.0 H 350M | 119 | **130** | 110 | **140** |

On this machine llama.cpp generates faster at 12 threads on all eight. Small downloads ran beside these runs, so read
differences of 1 to 2% as level. With one thread, timed the day before, ail-llm leads on BLOOM (33.3 against 29.1) and GPT-2
(155.8 against 111.8).

The commits are in [REFERENCE.md](REFERENCE.md). These runs compared speed only.

Every GPU run gives the same tokens as the CPU run here, and `.\run.ps1 samebits` gives the
same bits as macOS and Linux. An MLX 4-bit directory still runs on `std.gpu.token`'s plan, which is several times slower on
this card (87 tok/s on CUDA on 2026-12-05).

Songs and voices on the RTX 3070 (CUDA under WSL2, quiet card, 2027-01-01), seconds, medians:

| task | ail-llm | other engine |
|---|---|---|
| plan a 3 min song | **13.2** | acestep.cpp 14.2 |
| music VAE, decode 180 s | **3.6** | acestep.cpp 6.0 |
| music VAE, encode 180 s | **3.3** | acestep.cpp 5.5 |
| vocoder, 10 s clip | **0.30** | PyTorch 0.74 |

Speech recognition on the RTX 3070 (`whisper`, large-v3-turbo, no fallback, 2026-12-22), seconds, against openai-whisper
on CUDA:

| clip | ail-llm Vulkan | ail-llm CUDA | openai-whisper |
|---|---|---|---|
| 60 s of speech, whole command | 5.2 | **4.9** | 13.4 |
| 90 s song, whole command | 6.2 | **6.0** | 14.0 |
| 90 s song, loading left out | 3.8 | 4.1 | **2.8** |
| GPU memory | **1.9 GB** | 2.0 GB | 5.4 GB |

One run each. The row without loading is from 2026-12-23, with the encoder's attention on the tensor cores (#626); the
whole commands were timed before it. That row's openai-whisper time is of a process that had already transcribed; its first
transcription took 5.9 s. The whole command is shorter because openai-whisper spends 8 s on loading. Once both are warm it
is still 1.3 to 1.5 times as fast: its encoder takes 1.0 s where ail-llm's takes 3.1 to 3.4 s. ail-llm's own CPU path takes 20.3 s for the song.

## How it was measured

**Machine.** Apple M2, 8 GB unified memory, macOS. Nothing else running: readings from a
busy machine are never reported. Models on the internal disk.

**Runs.** The 1.5B GPU tables say how they were measured. The rest: greedy decoding, a 74-token chat prompt
([tools/bench/chat-prompt.txt](../tools/bench/chat-prompt.txt)), 96 new tokens for the
1.5B and 48 for the 7B, two runs each; a range gives both. The 792-token rows use a long
prompt of the same kind. Memory is from `/usr/bin/time -l`: "maximum resident set size"
counts the mapped model file, "peak memory footprint" is what the process owns.

**ail-llm.** Commit 288ddae, built with AIL eae20bf9b (the code of seed
`seed-2026.12.03a`, pinned in [.ail-version](../.ail-version)), measured 2026-12-03.

**The other engines.** mlx-lm 0.32.2 and llama.cpp 1.0.0 (Homebrew, build 12359, commit
b1b770d90; `-ngl 99` for the GPU, `-ngl 0` for the CPU). Their 7B rows were timed beside
ail-llm's on 2026-12-03, two runs each, in fresh processes.

**Models.**

| name | model | file |
|---|---|---|
| 1.5B MLX 4-bit | [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) with the AIL LoRA of [ail-train](https://github.com/kksimp/ail-train) (PC run 1) merged, converted with `mlx_lm.convert` to 4 bits, group size 64, bf16 scales | an MLX model directory (not published) |
| 1.5B Q4_K_M | [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF), the public base model, no training | `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` from Qwen's GGUF repository, 1,117,320,768 bytes |
| 0.5B Q8_0 | [Qwen2.5-Coder-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF), the public base model | `qwen2.5-coder-0.5b-instruct-q8_0.gguf`, 675,710,848 bytes |
| 7B MLX 4-bit | [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) with ail-train's AIL LoRA (PC run 1, final) merged, 4 bits, group size 64 | MLX directory, 4,284,346,792 bytes (not published) |
| 7B Q4_K_M | Qwen2.5-Coder-7B-Instruct with ail-train's AIL LoRA (PC run 3, final) merged | `model-Q4_K_M.gguf`, 4,683,073,536 bytes (not published) |

**The modes.**

- `--gpu-token stdh` keeps the weights quantized on the device, dequantizes them in
  registers and multiplies with half-precision activations. It is not bit exact: its
  logits differ from the CPU exact path's by at most 0.021 (MLX) and 0.011 (GGUF). It chose
  the same token as the exact path at 58 of 58 measured positions and gave the same tokens
  on every timed prompt. A decode token takes 10.4 ms at position 64, 10.7 at 255 and 11.6
  at 1023 (1.5B MLX).
- **Exact** (`--gpu-token off --act exact`) is the CPU path with the NumPy reference's tokens. It was the default when these
  rows were timed; MLX directories still start in it on the CPU.
- `--act 8` is the CPU mode with 8-bit activations, the default for GGUF files on the CPU since 0.1.0. A rounding correction keeps the
  logits within about 0.3 to 0.6 of the exact ones; not the same tokens on every prompt.

## Reproduce

```sh
./run.sh build
P="$(cat tools/bench/chat-prompt.txt)"   # 224 bytes, no final newline; 74 tokens with --chat
./build/ail-llm MODEL_DIR "$P" -n 96 --chat --no-lookup --gpu-token stdh   # GPU, MLX directory
./build/ail-llm MODEL.gguf "$P" -n 96 --chat --no-lookup --gpu-token stdh  # GPU, GGUF file
./build/ail-llm MODEL_DIR "$P" -n 96 --chat --no-lookup --gpu-token off --act exact  # CPU, exact
./build/ail-llm MODEL_DIR "$P" -n 96 --chat --no-lookup --gpu-token off --act 8      # CPU, 8-bit activations
mlx_lm.generate --model MODEL_DIR --prompt "$P" --max-tokens 96 --temp 0   # mlx-lm 0.32.2
llama-completion -m MODEL.gguf -p "$P" -n 96 --temp 0 -ngl 99 --no-warmup  # llama.cpp 1.0.0 (-ngl 0: CPU)
./run.sh kernels MODEL_DIR --gpu-token stdh   # ms a token at positions 64, 255, 1023
```

Wrap a run in `/usr/bin/time -l` for the memory rows. Timings go to standard error (load,
prompt tok/s, first token, generated tok/s). `./run.sh bench MODEL_DIR 96` is the script
that timed the other engines' 1.5B rows (its own 161-token prompt); set `MLX_PY=...`,
`LLAMA_CLI=.../llama-completion` and `GGUF=...` for those engines.

Every timed run, with its commit, AIL commit, prompt and the machine's state, is logged in
[REFERENCE.md](REFERENCE.md), next to the frozen reference column of 2026-11-29.
