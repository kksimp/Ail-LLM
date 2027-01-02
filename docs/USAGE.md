# Using ail-llm

The full reference: every command and option, with what was measured for each. To get started, read
[INSTALL.md](INSTALL.md) for the downloads or the [README](../README.md) for a checkout; the chat window has its own page,
[CHAT.md](CHAT.md). In a download, `./ail-llm` (`.\ail-llm.exe` on Windows) takes the arguments shown here after `./run.sh`,
but for the scripts of a checkout (`chat`, `check`, `trace`, `samebits` and the other checks and benchmarks).

## Contents

- **Start here:** [Run](#run),
  [What runs when you name no mode](#what-runs-when-you-name-no-mode),
  [GGUF files](#gguf-files),
  [Serve](#serve),
  [What a build can do (`features`)](#what-a-build-can-do-features)
- **Speed, memory and exactness:** [8-bit activations (`--act 8`)](#8-bit-activations---act-8),
  [16-bit activations (`--act 16`)](#16-bit-activations-an-opt-in-mode---act-16),
  [llama.cpp's rounding (`--act llama`)](#llamacpps-rounding-an-opt-in-mode---act-llama),
  [Fast Q6_K products (`--q6 fast`)](#fast-q6_k-products-an-opt-in-mode---q6-fast),
  [The KV cache is half precision](#the-kv-cache-is-half-precision),
  [An 8-bit KV cache (`--kv i8`)](#an-8-bit-kv-cache-an-opt-in-mode---kv-i8),
  [Same bits on every machine](#same-bits-on-every-machine),
  [Scoring a text (`perplexity`)](#scoring-a-text-perplexity),
  [Task shape knobs (timing only, same bits)](#task-shape-knobs-timing-only-same-bits)
- **Reusing and guessing work:** [Prefix caches in files](#prefix-caches-in-files),
  [Memo files](#memo-files),
  [Drafts](#drafts),
  [A helper model drafts (`--helper MODEL_DIR`)](#a-helper-model-drafts-an-opt-in-mode---helper-model_dir)
- **Kinds of models:** [Mixtures of experts on the CPU](#mixtures-of-experts-on-the-cpu),
  [State-space models (Mamba and its hybrids)](#state-space-models-mamba-and-its-hybrids),
  [Encoder-decoder models (T5)](#encoder-decoder-models-t5),
  [Embeddings](#embeddings),
  [Reranking](#reranking-rerank),
  [Decision models (`decide`)](#decision-models-decide),
  [Diffusion models (`diffuse`)](#diffusion-models-diffuse),
  [Loop counts (Dory 2.0)](#loop-counts-dory-20)
- **Writing AIL code:** [The checker gate (`--gate`)](#the-checker-gate-an-opt-in-mode---gate),
  [Checker-guided decoding (`--check-guided`)](#checker-guided-decoding-an-opt-in-mode---check-guided)
- **Speech, music, voice and pictures (experimental):** [Speech recognition (`whisper`)](#speech-recognition-whisper),
  [Word alignment (`fa-serve`)](#word-alignment-fa-serve),
  [The music renderer (`ace-synth`)](#the-music-renderer-ace-synth),
  [The music DiT (`ace-dit`)](#the-music-dit-ace-dit),
  [The music VAE (`ace vae`)](#the-music-vae-ace-vae),
  [Source separation (`demucs`)](#source-separation-demucs),
  [Dereverberation (`dereverb`)](#dereverberation-dereverb),
  [Voice conversion (`seedvc`)](#voice-conversion-seedvc),
  [Sound tags (`clap`)](#sound-tags-clap),
  [Text to image (`flux`)](#text-to-image-flux),
  [Picture upscaling (`esrgan`)](#picture-upscaling-esrgan),
  [PyTorch checkpoints (`pt2st`)](#pytorch-checkpoints-pt2st)
- **Working on ail-llm:** [Checking the audio and picture commands (`tools/media/accept/accept.sh`)](#checking-the-audio-and-picture-commands-toolsmediaacceptacceptsh),
  [Making a release](#making-a-release),
  [Layout](#layout)

## Run

On Windows, use `.\run.ps1` from PowerShell with the same arguments (`powershell -ExecutionPolicy
Bypass -File .\run.ps1 ...` if scripts are blocked). It needs Git and, for `samebits`, `trace`,
`draftbench`, `check` and `bench`, Python 3. `.\run.ps1 bench-setup` fetches llama.cpp's Windows
builds (CPU, Vulkan, CUDA) and the public 1.5B Q4_K_M file, and `.\run.ps1 bench` races them
(llama.cpp's builds need the Visual C++ runtime: `winget install --source winget Microsoft.VCRedist.2015+.x64`).
The GPU forms (`--gpu-token`, `--gpu-head`, `--gpu-layers`, `.\run.ps1 --accel`) run on CUDA (the
default on NVIDIA) or Vulkan (`$env:AIL_GPU='vulkan'`); `--gpu-token stdh` is the fastest. `align` and
`replay` go through `./run.sh`.

```sh
./run.sh MODEL_DIR "fn fib(n int) int" -n 64     # complete a prompt
./run.sh MODEL_DIR "Write hello world in AIL" --chat
./run.sh MODEL_DIR "Write hello world in AIL" --chat --sample --seed 7
./run.sh check MODEL_DIR                         # compare with the NumPy reference
./run.sh serve MODEL_DIR                         # resident engine: JSON lines on stdin/stdout
./run.sh serve MODEL_DIR --http 127.0.0.1:8080   # POST /v1/completions, /v1/chat/completions
./run.sh info MODEL_DIR                          # one JSON line: arch, name, quant, layers, params, ok
./run.sh MODEL_DIR "$(cat system.txt)" --save-cache sys.kv   # keep the prompt's KV cache in a file
./run.sh MODEL_DIR "$(cat system.txt) fn main" --load-cache sys.kv   # feed only what follows it
./run.sh trace MODEL_DIR                         # keystroke trace: prefix reuse against fresh runs
./run.sh samebits                                # same-bits test: this machine against the recorded hashes
./run.sh --accel MODEL_DIR "fn fib(n int) int"   # the GPU build (macOS, experimental)
./run.sh MODEL_DIR "fn fib(n int) int" --gpu-head greedy  # the output head on the GPU (Metal or Vulkan, experimental)
./run.sh MODEL_DIR "fn fib(n int) int" --gpu-token f32-fused  # a whole token on the GPU, AIL's f32 profile (Metal, experimental)
./run.sh MODEL_DIR --prompt-file long.txt --gpu-token stdh --gpu-ctx 16384  # a device cache of 16384 positions
./run.sh replay                                  # the f32 token's and prompt blocks' plans through AIL's kernels as C++ (any host)
```

### What runs when you name no mode

A prompt on the command line and `serve` start each model with the fastest settings measured whose answers are as good
(`src/llm/auto.ail`):

| Machine | Model | Runs as |
|---|---|---|
| Mac | Qwen 3.5, an MLX directory | `--gpu-token q35` |
| Mac | Dory 2.0 | `--gpu-token dory` |
| Mac | LFM2 without experts, GGUF files of Qwen 3.5 without experts | `--gpu-token hyb` |
| Mac | RWKV 6 and 7, Mamba, Mamba-2, Granite 4.0 H, Falcon-H1, LFM2 with experts, Nemotron-H, MiniCPM3, LFM3, Spark-X 2.5, Nanbeige 4, K2-Horizon without gates, GGUF files of Qwen 3.5 with experts and of Qwen3-Next, and the decoders named [there](#recurrent-and-hybrid-models-on-the-gpu) | the CPU until the GPU's times are in; `--gpu-token hyb` or `AIL_LLM_AUTO_HYB=1` runs them on the GPU |
| Mac | Gemma 4 without experts (E2B, E4B), Gemma 3n | the same, with `--gpu-token gem` |
| Mac | other models without experts | `--gpu-token stdh`; the CPU where the GPU does not take the model yet, as standard error says |
| Mac | mixtures of experts | the CPU, which generates more than twice as fast as the GPU forms ([#820](https://github.com/kksimp/Ail-LLM/issues/820)) |
| Mac | weights over 60% of the machine's memory | the CPU, which also runs files larger than memory; the GPU forms were never tried there |
| Windows, Linux with an NVIDIA driver | GGUF files of the families the plan of `src/llm/gnv.ail` takes: Llama, Mistral, Qwen 2 and 3, Gemma 3, Granite, MiniCPM, SmolLM2 and others with RMSNorm and a gated feed-forward | `--gpu-token stdh`, on CUDA; the CPU where the card has no memory for the model |
| Windows, Linux | all others | the CPU |

On the CPU a GGUF file runs with `--act 8`, which loses what llama.cpp loses ([QUALITY.md](QUALITY.md)); an MLX directory
runs in the exact mode. On Windows and Linux the other GPU forms are experimental and have to be asked for.

- The GPU's cache grows with the text, up to the trained context and an eighth of the machine's memory (at least 4,096 positions); a longer
  request, or one past a size set with `--gpu-ctx`, runs on the CPU as in the last row.
- `--act exact` and `--gpu-token off` give the exact CPU mode, whose numbers are the reference's. The rest of this page and
  the measurements call that one the default mode, which it was until 2026-12-31. `AIL_LLM_AUTO=0` turns the picking off;
  the checks under `tools/` set it.
- A flag that belongs to the CPU's path (`--gate`, `--check-guided`, `--kv`, `--act`, `--q6`, `--helper`, drafts, cache and
  memo files, `--logits`, `--stepwise`, `--full-head`, `--bf16-fold`) keeps the run there. `--gpu-token auto` picks the GPU
  form all the same.
- Cache and memo files, `--logits`, `--stepwise`, `--full-head`, `--q6` and `--bf16-fold` keep the exact activations too
  unless `--act 8` is given.
- `kernels`, `batch`, `perplexity`, `picks`, the embedding models and the music commands keep their own defaults.

`run.sh` leaves `AIL_THREADS` alone: on macOS AIL's pool stays on the performance cores by itself.
With neither `AIL_THREADS` nor `--threads` set, ail-llm caps the pool at the physical cores
(`task.cores_physical()`) when a core runs two threads: a token is bound by memory bandwidth, and
on a 5900X (12 cores, 24 threads, `--act 8`) 6 to 12 threads decoded 28 tok/s and 24 threads 21.
`AIL_LLM_PHYSICAL=0` keeps every logical core.

ail-llm runs AIL's pool in its `step` mode (`AIL_POOL=step`) unless `AIL_POOL` is set: workers and
the main thread look for the next region for 3 ms before they sleep, so they stay awake through the
serial gaps between a token's regions. Decode on a 5900X (`--act 8`, same tokens): 8 threads
+2.6-4.1%, 12 threads +0-2%; a 4-core x86-64 box +5%. It costs a little more CPU time while
running. `AIL_POOL=spin` (any other value) keeps AIL's default pool.

`run.sh` sets `AIL_HUGE_PAGES=1` unless it is already set: AIL then asks Linux for transparent huge
pages over its heap, which cuts the page faults of a growing heap (prompts of 400 tokens 4-8% faster
on a 4-core x86-64 box, peak resident size ~3% higher, the same bits). It does nothing on macOS
or Windows. `AIL_HUGE_PAGES=0 ./run.sh ...` turns it off; running `build/ail-llm` directly leaves
it off unless the variable is set.

`--gpu-head exact` (also `serve ... --gpu-head exact`) runs the output head's 4-bit product
on the GPU through AIL's own kernels only (`std.gpu`: the `block_u4i8` integer kernel and the
binary64 `fold` of `std.gpu.decode`), so it runs on Metal (macOS) and on Vulkan (Linux) alike:
the weights are uploaded once at load, and each token's logits are folded on the GPU with the
CPU's expression in the CPU's order, so they are the CPU's bit for bit
(`SAMEBITS_EXTRA="--gpu-head exact" ./run.sh samebits` checks it). `--gpu-head greedy` adds
AIL's `argmax` on the device and reads back one row number; the CPU then makes that row's logit
itself: the greedy token and its logit are the CPU's, the other logits are not computed, so it
is taken only for greedy decoding with no repeat penalty and no `--logits`.

`--gpu-layers exact` (also for `serve`) puts every layer's products on the GPU the same way,
with the bias, the residuals, both RMSNorms and SwiGLU as AIL's decode ops: four chained
`run_all`s a layer (q, k, v; o; gate and up; down), each reading back only the vector the CPU
packs for the next one. Attention stays on the CPU over the CPU's cache. The hidden states are
the CPU's bit for bit (`SAMEBITS_EXTRA="--gpu-layers exact --gpu-head exact" ./run.sh samebits`).

Any other model, every architecture of [ARCHITECTURES.md](ARCHITECTURES.md) and GGUF files,
takes `--gpu-layers exact` in its generic form (`src/llm/gprod.ail`): each matrix product of a
token runs on the GPU and everything else of the layer (norms of any kind, attention, rotation,
activations, mixers, residuals) stays the CPU's code. A matrix uploaded at load carries its
device copy, and every product of a one-token step that goes through `matvec` or `matvecs` runs
there: AIL's integer kernel of the weights' format (`block_u4i8` for 4-bit MLX; Q4_0, Q8_0,
Q4_K, Q5_K, Q6_K, Q3_K and Q2_K of `std.gpu.quant`) over the inputs packed as the CPU packs them,
then the fold of each row in binary64 with the CPU's expression: on the device (`fold` of
`std.gpu.decode`) for 4-bit MLX, Q4_0 and Q8_0, and Q4_K, Q5_K and Q2_K with `--act 8`; on the
CPU from the integer sums read back for the K formats in the exact mode and Q6_K and Q3_K. So
the hidden states and logits are the CPU's bit for bit, in both activation modes. The ternary
TQ formats run there too with `AIL_LLM_TQ2=widen`, as the Q4_0 they are widened to at load, IQ3_XXS, IQ3_S, IQ1_S and
IQ1_M as the Q6_K they are widened to with `AIL_LLM_WIDEN=1` (the CPU runs them in place on AIL's I-quant kernels otherwise), and Q5_0 and IQ4_NL as Q8_0 when they are widened at load
(exact mode, or `AIL_LLM_WIDEN=1`; else they stay on the CPU, which runs them as they are). F32, F16 and BF16 matrices run there as the file holds them, through a float kernel of
this program's own (`FL_MSL`): each row is AIL's `dot` (and `dot_f16_le`), the CPU's product of
those formats, in software binary64 on the device, its 16 partial sums, their halvings and the
last columns in the CPU's order, each weight widened exactly from its bits. Q4_1, Q5_1 and MXFP4
matrices, 8-bit MLX matrices and a mixture's experts (`--gpu-moe exact` below puts those on the
GPU) stay on the CPU. At load each matrix is checked on a made-up input (every
number) and the model over two tokens; the load line says how many matrices run on the GPU
and why the others do not. The prompt is fed by the CPU's passes as before; drafts and
`--kv i8` work as on the CPU. One device wait a product, so it is a floor under the faster
whole-token paths, not a race. `--gpu-head exact` (and `greedy`) takes the same generic
product for a head that is not a 4-bit MLX matrix (a GGUF file's Q6_K or Q8_0 head): every
logit, the CPU's bits. `CHECK_EXTRA="--gpu-layers exact --gpu-head exact" ./run.sh check FILE`
runs the check against the NumPy reference with those options on every run of ail-llm.

`--gpu-moe exact` (also for `serve` and `kernels`) puts a mixture of experts' experts on the GPU
(`src/llm/gmoe.ail`), on AIL's own kernels only, so on Metal, CUDA and Vulkan alike. Every
expert tensor of every mixture layer (the routed experts' gate, up and down, a shared expert's,
GroveMoE's chunk experts') goes to the device once as the file's own blocks (the file's pages on
Metal, one copy elsewhere). The router and the gating (softmax, sigmoid, gpt-oss, selection
bias, group-limited routing, weights before the experts) stay on the CPU; then the picked
experts' and the shared expert's gate and up products are one `run_all` of std.gpu.quant's block
kernels over just those experts' rows, the activation is the CPU's, and the down products a
second `run_all`. A prompt pass or a draft batches its tokens: four tokens' products a
`run_all`. The kernels give the integer block sums, the CPU's own; Q4_0 and Q8_0 sums, and with
`--act 8` those of Q4_K, Q5_K and Q2_K, are folded on the device by std.gpu.decode's `fold`
(only the finished rows are read back), the others (Q6_K, Q3_K, and the K-quants in the exact
mode's three planes) are read back and folded on the CPU in its own order. So every product is
the CPU's bit for bit, which the option checks on a made-up input through the first mixture
layer before it turns on; the tokens are those of the CPU (`CHECK_EXTRA="--gpu-moe exact"
python3 tools/check.py FILE.gguf`). Expert tensors in formats without block kernels on the GPU
(Q5_0, MXFP4, IQ4_NL, IQ4_XS, F16, BF16, F32, Q4_1, Q5_1) stay on the CPU, as do Q6_K tensors
under `--q6 fast`; the line printed at start says how many. The attention and the dense layers
stay on the CPU. `AIL_LLM_XFOLD=cpu` folds every product on the CPU (to compare);
`AIL_LLM_SOFT_F64=1` runs the device's fold in software binary64, the arithmetic of Metal, on a
Vulkan device that has doubles. `./run.sh kernels FILE.gguf --gpu-moe exact [REPS]` prints only
the first mixture layer's MLP for one token and for a pass of four, on the CPU and with the
experts on the device, and whether the bits agree.

On a model with recurrent layers (Mamba and Mamba 2, Granite 4.0 H, Falcon-H1, Jamba, RWKV 6
and 7, ARWKV 7, RWKV6Qwen2, LFM2, Qwen3-Next, Qwen 3.5, Kimi Linear) `--gpu-layers exact` puts those layers' recurrent
part on the GPU instead (`src/llm/grec.ail`): the convolutions, the selective scan, the delta
rule (Kimi Linear's with a decay a key feature), RWKV's wkv (RWKV6Qwen2's gated linear
attention), their gates and norms, with every layer's state kept on the device from one
token to the next. The kernels do binary64 in software as AIL's decode ops do (`exp` and `ln`
are fdlibm's, as AIL's), so the hidden states are the CPU's bit for bit; at load three made-up
tokens are fed both ways and the device is kept only if every number is equal. The products
(projections, attention layers' and MLPs') then take the generic form above, on the GPU. RWKV's
too (`src/llm/grwkv.ail`): the time mix's receptance, key, value, gate and output, its LoRAs
(the token shift's, the decay's, the value residual's, the in-context rate's and the gate's,
F32 or F16 in most files, through the float kernel) and the channel mix's (ARWKV 7's MLP's)
products, a one-token step running each stage's products in one `run_all` (the receptance, key,
value and the LoRAs' first matrices together, then their second matrices, then the output, then
the channel mix's two), the activations between them on the CPU; a prompt's or a draft's pass
of several tokens keeps the CPU's batched products, as the generic form does. A layer writes its input projection to the device and reads back
what goes into its output projection, never the state.
The states live in a pool of slots on the device (at most 512 MB, 4 to 48 slots); prompt reuse,
drafts and rewinding work as on the CPU (`ssm_reach`, `rwkv_reach`), and a state whose slot was
taken for a newer one is not cut back to: the engine feeds those tokens again instead. The
states a cache may go back to over many tokens (Mamba's marks, RWKV's checkpoints every 256
positions) are read back to the CPU before their slot is reused. `python3 tools/trace.py
build/ail-llm MODEL --serve-arg --gpu-layers --serve-arg exact` checks the engine's reuse with it
against fresh CPU runs.

`--gpu-token f32` (also for `serve`) runs a whole decode token on the GPU as one plan: every
layer, the final norm, the head and the argmax in one `run_all` on AIL's f32 profile (AIL's
fastest token plan of seed 30a: 12 dispatches a layer), the KV cache on the device in half
precision, only the token (or, when sampling, the logits) read back. The prompt goes in blocks
of up to 128 tokens (64 with three digits on a 1.5B model), each block one `run_all` of every
layer for all its tokens (AIL's `Prefill32`). Its numbers are AIL's f32 profile, **not** the
exact path's: `f32` packs each product's inputs to one digit with AIL's rounding correction
(the fastest form, and coarse: on the 1.5B model its logits differ from the exact path's by up
to a thirteenth of the largest),
`f32-fused` and `f32-plain` to three digits (within 4e-4 of the largest logit; `plain` is the
slower form of separate ops, for bfloat16 scales that are not all halves). It checks
two prompt blocks and two tokens at load against the same profile written in AIL on the CPU,
every layer and logit bit for bit, and stays on the CPU's exact path otherwise. bfloat16 scales
go up as halves of the same values for the fused forms when every one is exactly a half (else
those forms run as `f32-plain`, and the load line says which). Drafts, memos and prefix files
are not used. Metal only at this AIL (on Vulkan it says so and stays on the CPU);
`AIL_LLM_TOKEN_CPU=1` runs the CPU reference in the device's place, and `./run.sh replay`
runs the plans (a token and a prompt block of each form) through AIL's kernels compiled as C++
on any host. `./run.sh kernels MODEL_DIR --gpu-token f32` prints only its lines: the quality
against the exact path on a prompt, ms a token at positions 64, 255 and 1023 (upload, GPU,
read back) beside the CPU's exact token, then a prompt of 16, 64 and 128 tokens in blocks (ms
and prompt tokens a second). See [notes/gpu-token.md](../notes/gpu-token.md).

`--gpu-token std` and `--gpu-token std1` run the same kind of token through AIL's standard
module `std.gpu.token` instead of
ail-llm's own plan: `std` three digits, `std1` one digit with the rounding correction of AIL's
std.gpu.44. Their numbers are those of `f32-fused` and `f32` (the same CPU reference); bfloat16
scales are read as they are. The load check compares six positions' logits bit for bit and
each token with that reference. A prompt goes through the module's batched pass
(`Prefiller`, std.gpu.51) in batches of up to 64 tokens.
Greedy decoding in these two forms drafts repeats of the prompt and output, as the CPU path
does, and checks a draft in one batch behind the chosen token (the batched pass with a pick
after every token): the output is that of a step a token, in fewer weight reads where the
text repeats. How long a draft may be is decided from the measured times of a step and of a
pass and from how often drafts held; `--no-lookup` turns drafts off and
`AIL_LLM_GPU_DRAFT=N` fixes their length (0: none). A size not yet timed is priced by the
straight line through the sizes timed (passes barely grow with their size: M2, 1.5B, 33.1,
33.6 and 34.5 ms for 2, 4 and 8 tokens against 10.4 for a step); while only one size is timed
a draft of 8 is tried, and the first pass of each size is not timed (it builds that batch
shape's pipelines). stderr's `pass sizes:` and `pass costs:` lines (each size timed, its time
in 1/100ths of a step, a tree's marked `t`) feed `draftbench`'s columns.

`--gpu-token stdf` and `stdh` are std.gpu.token's float modes (AIL's std.gpu.52): the weights
dequantised in registers and multiplied with `f32` (`stdf`) or half-precision (`stdh`, groups
of 64 only) activations, no packing. They are the fast forms and are not bit exact: the load
check asks for logits near the three-digit CPU twin's and for each token to be the argmax of
the device's own logits. No drafts in these two. Their prompts go in batches through the
float batched product (AIL's std.gpu.55: the steps' tokens within the float mode's error), with
the last prompt token a step; `AIL_LLM_GPU_PREFILL=0` feeds the prompt a step a token instead. A batch
holds up to 512 prompt tokens (AIL's std.gpu.51: the products take the whole batch, the attention runs
in sub-batches of 64); `AIL_LLM_PREFILL_BATCH=N` (1 to 1024) sets it, 64 being the old size. Draft
passes stay at most 64 tokens. On a Vulkan device with `VK_KHR_cooperative_matrix` (NVIDIA by default;
AIL's std.gpu.61) the batched products of more than 16 tokens run on the tensor cores in `stdh`, the
weights and activations of each tile rounded to half precision; `AIL_GPU_VK_COOP=0` keeps the old
products, `AIL_GPU_VK_COOP=1` tries any device with the extension. The `std` forms give the device the
model file's own pages where they can (AIL's std.gpu.54: on Metal every matrix of one part and
every K-quant block, no copy; a stacked MLX matrix, q, k and v or gate and up, too in a directory
that `align` laid out, else it is copied once into one buffer, so it runs as one product).
`AIL_LLM_GPU_PARTS=1` is the memory mode for a directory that is not laid out: a
stacked MLX matrix stays in its mapped parts and runs a product a part. On an M2 with the 7B
(aligned) that owns 0.64 GB instead of 3.05 GB and loads in 16 s instead of 25 to 30 s, for
2 to 4% slower decoding. `AIL_LLM_GPU_MAP=0` copies every matrix as before. A GGUF file's prompt goes through the same batched pass, over the K-quant
blocks (std.gpu.55). A GGUF file in llama.cpp's rotation order (Llama and its kin) maps whole too:
the device turns its q and k rows in the file's order.
A GGUF file in the K-quants, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, MXFP4, F16, BF16 or F32 runs in these
two forms as well (AIL's std.gpu.53): the file's blocks go to the device as they are, and the load check
compares the logits with the CPU exact path's. Running is not always faster: with Pythia 1.4B Q8_0 on an
M2 the GPU reads prompts about 8 times as fast as the CPU but generates slower, 25 against 32 tok/s,
and Granite 3.1 1B A400M, a mixture of experts, generates 41 against 92 tok/s ([speeds](ARCHITECTURES.md#on-the-gpu)).

The dense families run there through std.gpu.token's model options (AIL's std.gpu.62;
`src/llm/gstd_dense.ail`, the list in [ARCHITECTURES.md](ARCHITECTURES.md#on-the-gpu)): q and k
norms, post norms, GeGLU, soft caps, windows with their own frequencies, query widths unlike
the hidden size, scaled frequencies (`rope_freqs`, YaRN, LongRoPE, M-RoPE's text positions), a
partial rotation (the still features at frequency 0; a file in Hugging Face's row order has its q
and k rows copied so the rotated pairs are the device's, one in llama.cpp's is used as it is), layers without positions (a table of zeros) and a rotation magnitude on every
feature (joined to the attention's scale). A file whose graph needs more says why and stays on
the CPU. A residual scale and layers without a norm before the attention or the MLP run through
AIL's std.gpu.63, LayerNorm (with biases), parallel blocks and plain MLPs (both forms of GELU,
ReLU, ReLU squared, SiLU) through std.gpu.64, ALiBi through std.gpu.65, and a mixture's experts
through `TokenLayer.moe`. Learned positions are added to the embedding row
before it goes to the device.
`AIL_LLM_TOKEN_CPU=1` with such a file runs the device's plan on the CPU in double precision
(the rows in the device's order, its tables, scale and window, the caches in half precision):
its greedy tokens against the CPU's exact path check the mapping on any machine.
In these two forms the load check stops once its CPU side has taken 5 seconds (one position
at least; the load line says how many it compared), so a file larger than free memory does
not page in for minutes; `AIL_LLM_GPU_CHECK=0` leaves the check out, for any form. In these forms the model is
checked for two positions through one layer of each kind (matrix formats, rotation, norms) and the
head, which are all the kernels a token runs, so the CPU reads a few layers and not the whole file;
`AIL_LLM_GPU_CHECK=all` checks every layer, for six positions. A file already in the system's page cache
is not read through before a GPU run (`AIL_LLM_PREFAULT=1` reads it).

`AIL_LLM_LOAD_LOG=1` prints how long each part of a model's start took: the file, the matrices, the
kernels and caches, the load check, the tokenizer.

`AIL_LLM_GPU_FLOAT_DRAFT=1` lets the float forms draft too (MLX files, greedy decoding): a
draft is checked by one batched pass, as in the exact forms. A pass's numbers are a step's
within the float mode's error, so a near tie can choose another token than steps would; that
is why it is opt-in. On an M2 a checked pass of 2 to 8 tokens costs about 33 ms against 10 ms
for a step, so the policy drafts only where four or more drafted tokens are likely to hold
(repeats and edits).

**Draft trees on the GPU** (opt-in, `AIL_LLM_GPU_TREE=1`, `stdh` only; it turns the float
drafts on as `AIL_LLM_GPU_FLOAT_DRAFT=1` does). Where the repeats give a second candidate (another
token after the same recent tokens, `lookup_top`), its first tokens go beside the draft as one
token tree (shared prefixes once, `tree_of`), checked in one pass with AIL's
`Prefiller.run_tree` (std.gpu.51): each node at its depth's position, attending to the cache and
its ancestors. The model's picks are walked from the chosen token (`tree_walk`: the child holding
the pick, while there is one), so the tokens are those of stepping the chosen branch, and
`Prefiller.keep` moves that branch's keys and values into place (nothing moves when the draft's
branch wins). The tree is used where `Prefiller.tree_ok` holds (half-precision activations, no
model options, inside the cache), so not in `stdf` or the exact forms. Its size comes from the
draft-length chooser (`DraftPol`): the draft's length as before, then the branch tokens that
raise the expected tokens a second, the branch's chance from its own record (prior 1 in 5; a
second candidate's first token is checked against the model's pick on every pass, fed or not)
and each size's measured time (a tree's own once timed, else a chain pass's). No draft, no tree.
stderr's `draft tree:` line gives tree passes and branch tokens fed and chosen;
`AIL_LLM_GPU_TREE=force` (testing only) adds a branch as long as the draft wherever there is
one. `./run.sh draftbench MODEL_DIR 120 --tree -- --gpu-token stdh` (with
`AIL_LLM_GPU_FLOAT_DRAFT=1` set) times chains and trees against plain decoding in one session.

When it pays: a branch of j tokens beside a draft of k adds `q (1 + p + .. + p^(j-1))` tokens
a pass (`q` the branch's chance, `p` a drafted token's), for the difference between a pass of
k + j and one of k drafted tokens. Today's passes are nearly flat in their size (M2, 1.5B:
33.1, 33.6 and 34.5 ms for 2, 4 and 8 tokens), so beside a draft that pays a branch nearly
always pays too; but a draft pays only where the pass costs less than its expected tokens in
steps (`1 + p + .. + p^k`): 3.3 steps on the M2 (10.4 ms a step) and about 4 on the 3070
(CUDA, 42 to 49 ms against 11.4), so trees fire only on edits and repeats. On new-code-like
text (p about 0.5, q about 0.3, k = j = 4: 2.5 tokens a pass) a tree pays once a pass of 9
tokens costs below 2.5 steps (26 ms on the M2), which is what kksimp/ail#2144 item 1 aims at
(12 to 16 ms).

Checked in the cloud (x86-64, no GPU): Mesa's lavapipe runs the tree pass and `keep` without an
error (`LP_NATIVE_VECTOR_WIDTH=1024` for 32-lane subgroups), but its `stdh` numbers are not the
model's (the load check fails, also for `std`), so the tokens were checked with the CPU twin
standing in (`AIL_LLM_TOKEN_CPU=1`, where `sdev_tree` steps each branch and `sdev_keep` steps
the chosen one again): plain decoding's ids with `force` and with the policy on 36 runs of
small random models (about 280 tree passes, a branch chosen in about 100), and the unit tests
`tree_walk_is_stepping_the_branch` and `branch_sizes` (gstd.ail).

**`--gpu-ctx N`** (with any `--gpu-token` form, also for `serve`; `AIL_LLM_GPU_CTX=N` when the
flag is not given, which `kernels` reads too) sets the positions the device cache holds. Without
either the `f32` forms take 4096, and the `std` forms start with 1024 and make the cache longer when
a text passes it, by 1024 positions or half its size, up to the trained context and an eighth of the
machine's memory (4096 at least). A prompt plus its output (`-n`) longer than the cache runs on the CPU,
and a line says so. N is rounded up to a multiple of 64 (std.gpu.token's 128-bit attention sum
takes only such a cache) and refused, before anything goes to the device, below 1 or past the
context the model was trained for when its file gives one (config.json
`max_position_embeddings`, GGUF `{arch}.context_length`). The load line names the size. AIL's
batched pass takes any position up to the cache's quickly (kksimp/ail#2468).
With `--gpu-token q35` and neither the flag nor the variable, the cache grows by 4096 positions at a time when a prompt
and its `-n` need more, up to the trained context and an eighth of the machine's memory; what it holds stays, and a
line names the new size. A 4B model's takes 32 KiB a position.

The device memory grows with N. The cache is N x layers x 2 x n_kv x hd x 2 bytes (keys and
values as halves). The `std` forms' batched pass (`Prefiller`) adds an attention scratch of
64 x 4 x n_heads x (N + hd x N / 16) bytes, whatever its batch (its attention runs in sub-batches of
64); a step's own scratch is a 64th of that. `stdh` without model options needs only
64 x 4 x n_heads x (hd + 4) x max(16, N / 256) bytes: 6 MiB on the 1.5B model up to 4096 positions. Its activations (q = n_heads x hd, kv = n_kv x hd) take B x 4 x (6 dim + 2 q + 2 kv +
3 ffn + 2 hd) bytes more for a batch of B tokens (`AIL_LLM_PREFILL_BATCH`, default 512): on the 1.5B model
156 KiB a token, 39 MiB at 256, 78 MiB at 512, 10 MiB at 64. The integer forms (`std`, `std1`) also
keep the sums of their products for 64 tokens (105 MiB on the 1.5B with one digit, 315 MiB with three);
the float forms make none.
`AIL_LLM_GPU_PREFILL=0` in the float forms has no batched pass, and the `f32` forms cap their
prompt block's scratch at 64 MiB, so there only the cache grows. On the 1.5B model (28 layers,
n_kv 2, hd 128, 12 query heads) the cache takes 28 KiB a position and the scratch of `stdf` and the integer forms 27 KiB:

| `--gpu-ctx` | KV cache | batched pass scratch | together |
|---|---|---|---|
| 4096 | 112 MiB | 108 MiB | 220 MiB |
| 8192 | 224 MiB | 216 MiB | 440 MiB |
| 16384 | 448 MiB | 432 MiB | 880 MiB |
| 32768 | 896 MiB | 864 MiB | 1.7 GiB |

A buffer the device will not make leaves the form not run, on the CPU's exact path, as the load
line says.

**`align`.** The GPU forms map a range of the model file with no copy only when it starts on
a multiple of 16 bytes (std.gpu.54). A GGUF file is laid out that way. A safetensors file
written by MLX usually is not: its data starts wherever the JSON header ends, and then every
matrix is copied to the device. Its order also puts other tensors between the matrices that the
device multiplies as one (q, k and v; gate and up). `./run.sh align MODEL_DIR` rewrites
`model.safetensors` once with the data on a multiple of 64 bytes and those matrices side by
side: the same tensors, which other readers find by the header, and the GPU then maps all of
them with no copy. On the 1.5B on an M2 that took the memory ail-llm owns from 1,106 to 226 MB; the start was not faster. A directory that an earlier version aligned gains from a second `align`.
It writes the new file beside the old one (so it needs the file's
size in free disk space for a moment) and renames it over the old one. Saved prompt caches
of the model stop matching, because they are keyed by the file's hash. `./run.sh align MODEL_DIR OUT_DIR` writes the
aligned model to a new directory instead (the small files copied beside it) and leaves
MODEL_DIR as it is.

`--gpu-head exact-msl`, `greedy-msl` and `f32` are the earlier Metal-only kernels of
`src/llm/ghead.ail` (`f32` is not the CPU's bits). Each mode compares made-up tokens with the
CPU at load; if they differ, or there is no GPU, it stays on the CPU and standard error says
why. Only 4-bit MLX matrices run there. `ail-llm kernels MODEL_DIR` adds lines timing the head,
layer 0 and a whole token on the GPU against the CPU, each split as total = GPU + read back +
CPU with a same-bits verdict (see [notes/gpu-head.md](../notes/gpu-head.md)).

`--accel` before any command uses `build/ail-llm-accel`: the matrix kernels in the float
shape that AIL's `accel` offload runs as Metal kernels on macOS (on the CPU elsewhere), see
[notes/compiler.md](../notes/compiler.md) section 9. Its results differ from the CPU build by
`f32` rounding, so `./run.sh --accel check MODEL_DIR` allows a different token where the
reference's top two logits are within `ACCEL_MARGIN` (0.25).

Generation is greedy unless `--sample` or any sampling flag is given (`--temp T`, `--top-k K`,
`--top-p P`, `--min-p P`, `--repeat-penalty R`, `--seed S`). Then the values not given come
from the model's `generation_config.json`, else Hugging Face's defaults (temperature 1, top-k
50, top-p 1, no penalty), and `--temp 0` is greedy after the penalty. The chain runs in
Hugging Face's order: repetition penalty (over the prompt and the output), temperature,
top-k, top-p, min-p. `--sample-order mlx` takes mlx-lm's order instead (top-p and min-p on the
probabilities at temperature 1, then top-k, then the draw at the temperature), and
`--presence-penalty P` is mlx-lm's: `P` comes off the logit of each token among the last 20 of
the prompt and the output, once a token (`serve`: `presence_penalty`, `sample_order`). Random numbers are xoshiro256** seeded through splitmix64, so a seed
gives the same tokens everywhere; with no `--seed` the clock picks one and it is printed.

Greedy decoding with no repeat penalty needs only the largest logit, so the generation loop
asks for the pick alone (`head_pick`, `heads_pick` in `src/llm/pick.ail`) and the exact head
computes only the rows that can hold it. Each group's exact 22-bit inputs are cut to one
`i8` lane, which gives every row a sound interval around its exact value (integer
arithmetic on the planes, plus a float-rounding margin); only rows whose upper bound reaches
the best lower bound are computed exactly, by the head's own kernel, and the first largest
of them is `argmax(head_logits)`, ties included. More than an eighth of the rows left, a
bound that is not ordered or an exact value that is a NaN runs the full head. It covers
4-bit MLX heads (half-precision scales, or a bf16 file's half-precision copies, on
`rows_u4i8`; bf16 scales without copies on `block_u4i8`) and Q4_0,
Q8_0 and Q6_K GGUF heads for one token; with `--act 8` (whose head input is already one
lane), `--gpu-head`, `--gpu-layers`, `--gpu-token`, a head bias, sampling, a penalty, or
GGUF passes of several tokens the full head runs. In `serve --http` a shared pass takes the
picks when every request in it is greedy with no penalty, else every token's logits. `--full-head` turns it off for comparison (the same tokens).
`./run.sh picks MODEL_DIR PROMPT [-n N] [--chat] [--act 8] [--reps R]` checks the picks
against the full head on the head inputs of a real generation and times both, with the
stages of a pick and a pass's picks together against one state at a time.
On real text a pick computes about one row exactly; nearly all its cost is the one-lane pass,
whose lanes are the tokens of the pass. A pass of two tokens picks its states one at a time
and stops at a refused draft (`heads_pick_draft`): two one-lane passes cost what one pass of
two lanes costs, and a refused draft costs half. Undecided tokens of a pass run the full head
together, and many surviving rows are computed in runs over tasks. Measured and rejected: a
first bound that reads fewer bytes (per-row or per-group norms, the scales alone, or the top
2 bits of each weight) leaves 83 to 100 % of the rows even against the exact top logit, as its
worst-case term is two to three times the top logit.

`--chat` renders the prompt with the model's chat template (`chat_template.jinja`, or
`chat_template` in `tokenizer_config.json`), with `--system TEXT` as the system message.
A Jinja engine in AIL (`src/llm/jinja.ail`) runs the template, whatever the model. The prompt
is the one llama.cpp's chat endpoint makes (checked against its tag b13638 on 247 templates and
13 conversations each): a template that shows no system message gets its text in the next one;
contents go as text or as lists of parts, and a call's arguments as an object or as JSON text, as
the template takes them. Where Hugging Face's Jinja and llama.cpp's differ by a defect of the
latter (a dict printed as nothing, a macro's keyword argument lost), it is Hugging Face's. A model
with no template whose tokenizer has `<|im_start|>` and `<|im_end|>` is taken as ChatML.

`--messages FILE.json` (with `--chat`) is the whole conversation instead, a list of
OpenAI messages (`role`, `content` as text or text parts, `tool_calls`, `tool_call_id`, `name`,
`reasoning_content`), or an object with `messages` and maybe `tools` (the functions the model may
call) and `chat_template_kwargs` (more template variables). `--no-think` sets the template's
`enable_thinking` to false, as Hugging Face's `apply_chat_template(..., enable_thinking=False)`
does (Qwen 3 and 3.5 then open the answer with an empty `<think>` block). `--prefill TEXT` is
the start of the answer: it goes after the rendered prompt, and the output is what follows it.
The music engine's lyric assistant runs this way: `ail-llm Qwen3.5-4B-MLX-4bit --chat --messages
m.json --no-think -n 900 --temp 0.7 --top-p 0.8 --top-k 20 --presence-penalty 1.2 --sample-order
mlx`. `ail-llm template MODEL --messages FILE.json --no-think` prints the prompt.

Generation ends at an end-of-sequence id (`config.json` and `generation_config.json`), at
`-n` tokens, or at a stop rule; the text that fires a rule is not output.
`AIL_LLM_IGNORE_EOS=1` (for timing) drops the end-of-sequence ids, so a run decodes all `-n`
tokens.
A model with learned positions (GPT-2's `position_embd`, 1024 rows) takes no prompt longer than
its table: the run (and a `serve` request) is refused with an error. Output stops where the table ends,
and the run says how far it cut `-n`.
`serve` also refuses a prompt that fills the context the model was made for, and one whose `ids` name a
token the model doesn't have; its output stops where the context ends.
`--stop STR` (repeatable) stops before `STR`; `--stop-line` at the first newline after
non-whitespace output; `--stop-block` before the first line indented less than the first
generated line (the end of an AIL or Python block). Output is streamed as soon as no rule
can take it back.

`MODEL_DIR` holds `config.json`, `model.safetensors` and `tokenizer.json` (an MLX model
directory). `run.sh` builds with the AIL commit pinned in `.ail-version`. Timings go to
standard error: load time, prompt tokens per second, time to the first token, and
generated tokens per second. The prompt goes through the model in blocks of 128 tokens, so
each weight is decoded once per block; `--stepwise` feeds it one token at a time instead,
and `--logits FILE` writes the logits after the prompt, to compare the two. They are
identical bit for bit: the block kernel quantizes each token's inputs as the one-token
kernel does and gets the same exact integer sums per group. With 4-bit weights the inputs
are scaled so that a group's sum stays below 2^25, which lets the block kernel carry two
tokens in each float lane (one multiply-add does both) and still be exact.

**MLX directories of other architectures.** A directory whose `model_type` is Qwen 3.5's
(`qwen3_5`, as `mlx-community/Qwen3.5-4B-MLX-4bit`) runs through the GGUF loader
(`src/llm/mlxg.ail`): `config.json` becomes the metadata llama.cpp's converter writes, each
tensor gets its GGUF name, the 4- and 8-bit matrices stay in the mapped file (`FMT_MLX`) and
the small tensors are read once with the converter's changes (`ssm_a` is `-exp(A_log)`).
The gated delta net's value heads stay in Hugging Face's order (value head `h` reads key head
`h / (nv / nk)`, `Gdn.kdiv`), where llama.cpp's converter reorders them; the vision tower is
not read. Qwen3.5 4B MLX 4-bit against mlx-lm 0.32.2 (CPU, cloud x86-64, 2026-12-19): the
prompt ids and 100 greedy tokens after a 72-token chat prompt are the same.

Qwen 2 VL's, 2.5 VL's and 3 VL's files (`qwen2_vl`, `qwen2_5_vl`, `qwen3_vl`, `qwen3_vl_moe`) run
as text models: the vision tower is not read, and an image is not taken. Text turns every section
of their rotation by the same position, so their layers are Qwen 2's and Qwen 3's.

Qwen 3's (`qwen3`), Granite's (`granite`) and Gemma 3's (`gemma3`, its vision tower not read,
and `gemma3_text`) go the same way, and mixtures of experts: OLMoE's (`olmoe`), Qwen 3 MoE's
(`qwen3_moe`), Qwen 3.5 MoE's (`qwen3_5_moe`), Qwen3-Next's (`qwen3_next`) and Granite MoE's (`granitemoe`). Stacked (`switch_mlp`)
or one tensor an expert, their 4-bit experts run as a GGUF mixture's do (`src/llm/moemlx.ail`;
prompts in passes of 128 tokens or more, each expert once for its tokens). Qwen 2's, Llama's
and Mistral's (`qwen2`, `llama`, `mistral`) have the plain decoder's layout and its own loader
(`load_model`), with Llama 3's rotation scaling (`rope_scaling` of type `llama3`). Every other
`model_type`, another scaling (`linear`, `yarn`), a sliding window or an activation other than
`silu` is refused by name when the model loads, since its tensors may have the plain decoder's
names and need more than it does with them; a GGUF file of the model may still run.

Qwen 4 MoE's (`qwen4_moe`) and Qwen4-Exp's (`qwen4_exp`) files run as llama.cpp's `qwen4exp`
does (`src/llm/mlx_q4.ail`, `src/llm/q4x.ail`), in either layout they come in: the checkpoint's
own, as mlx-vlm writes it (norms stored less 1, the n-gram table in equal shards), and mlx-lm's
(a table a head). The n-gram table stays in the mapped file, a row read at a time. The predictor
(`mtp.*`) and the vision tower are not read; weights may have 1 to 6 or 8 bits (below). Checked against
mlx-vlm 0.8.6 on tiny random models only: no published file fits the machine it was checked on.

Gemma 2's files (`gemma2`) run with the window of every other layer (4,096 tokens), as in llama.cpp and
Hugging Face; mlx-lm leaves it out, so past the window its text may differ.

Gemma 4's files (`gemma4`, `gemma4_unified`, `gemma4_text`), with or without experts, run as
llama.cpp's `gemma4` does (`src/llm/mlx_gemma4.ail`); their vision and audio parts are not read.
The table of per-layer embeddings (E2B, E4B) stays in the mapped file, a row read at a time.

Gemma 3n's files (`gemma3n`) run as llama.cpp's `gemma3n` does (`src/llm/mlx_gemma3n.ail`,
`src/llm/gemma3n.ail`); their vision and audio parts are not read.

Mistral 3's files (`mistral3`, its vision tower not read, and `ministral3`) run as llama.cpp's
`mistral3` does (`src/llm/mlx_mistral3.ail`), with YaRN's rotation. Past the original context
(16,384 tokens for Ministral 3) the model scales its queries by a temperature of the position,
from MLX and GGUF files alike. Only the CPU does that, so `--gpu-ctx` may not pass it.

Muse Glimmer's files (`muse_glimmer`, 1 and 1.5, the vision tower not read) run as llama.cpp's
`muse-glimmer` does (`src/llm/mlx_glimmer.ail`, `src/llm/glimmer.ail`).

Flint's files (`flint`, its own int4 export too, whose codes are stored as bytes), Nanbeige 4's (`nanbeige`, its
layers run `num_loops` times over), Spark X2.5's and 2.6's (`spark2_5`), Mellum 2's (`mellum`) and Apertus'
(`apertus`) are described in `src/llm/mlx_next.ail`. Qwen 3's files may have a YaRN rotation (Bonsai's 1-bit ones do).

GLM 4's files (`glm4`), the text model of GLM 4.1V to 4.6V (`glm4v`, without its pictures), StarCoder 2's
(`starcoder2`), Command R's and Aya's (`cohere`, but not those with query and key norms), Command R7B's (`cohere2`)
and EXAONE 3's and 4's (`exaone`, `exaone4`) are described in `src/llm/mlx_older.ail`.

Qwen 3.5 files with Hadamard-folded 2-bit weights (`prism_hadamard_qwen35`: Ternary Bonsai 2 and 2.5) run as the
folded GGUF files do (`src/llm/mlx_fold.ail`), with one block size and one list of signs for each width.

Directories with no quantization load as well, with every matrix in BF16, F16 or F32, read in place and run
with the products of a GGUF file's F16 matrices: mlx-lm's `convert` without `-q`, and Hugging Face's original files
of the plain decoders above and of Qwen 3.5 (several files: `join` first). They are larger and slower than 4-bit
files. Refused by name: originals whose experts are stored one by one (mlx-lm's `convert` stacks them), files
quantized by another tool, and Qwen 4, Inkling 2 and Mistral Large 5 directories with no quantization.

Phi 3's, 3.5's and 4's files (`phi3`), Hunyuan's dense models' (`hunyuan_v1_dense`), LFM2's (`lfm2`,
its mixture `lfm2_moe`, and the text of `lfm2_vl`) and LFM3's (`lfm3`, and the text of `lfm3_vl`) are described in
`src/llm/mlx_small.ail`.
Seed-OSS's files (`seed_oss`), OLMo 2's and 3's (`olmo2`, `olmo3`), ERNIE 4.5's and its mixture's (`ernie4_5`,
`ernie4_5_moe`), SmolLM 3's (`smollm3`), GLM 4.5's to 4.7's (`glm4_moe`) and MiniMax M2's (`minimax`, `minimax_m2`)
are described in `src/llm/mlx_plain.ail`. A directory with no `tokenizer.json` and a BPE `tokenizer.model` (ERNIE's)
takes its tokens from that (`src/llm/tok_spm_file.ail`).
Files with LongRoPE (Phi 3's, 3.5's and 4's long-context ones, GGUF and MLX; `src/llm/longrope.ail`) have two sets
of rotation factors. A text of up to the original context (4,096 tokens) takes the short ones, a longer one the long
ones at every position, as in Hugging Face. When a chat or an output grows past that length its text is read
again once, so the next token waits for that; its numbers are then those of the whole text read at once, also for
`serve`'s kept prompts. llama.cpp chooses by the size of its context instead (`-c`): it gives the same numbers with
a context of 4,096 for short texts and a larger one for long texts. mlx-lm always takes the long ones, so its short texts
may differ. `--gpu-token` holds at most the original context for these files; past it the CPU goes on.

GLM 4.7 Flash's files (`glm4_moe_lite`) and DeepSeek 2's and 3's (`deepseek_v2`, `deepseek_v3`) run as
llama.cpp's `deepseek2` does, with the heads' matrices stacked (`embed_q`, `unembed_out`) or in one
(`kv_b_proj`); see `src/llm/mlx_mla.ail`. Unlike llama.cpp's graph, DeepSeek 3's picks its experts
from its best groups (`n_group`), as mlx-lm and Hugging Face do; DeepSeek 2's larger model, whose
groups are chosen otherwise, is refused. Laguna's files (`laguna`) with a gate a head are described in
`src/llm/mlx_laguna.ail`. Their full layers rotate with YaRN's own magnitude, as mlx-lm and llama.cpp
have it, whatever `attention_factor` says.

Nemotron-H's files (`nemotron_h`, dense and its mixtures) and Granite 4.0's (`granitemoehybrid`) are
described in `src/llm/mlx_ssm.ail`. mlx-lm limits the step of Granite's Mamba layers to at least 0.001
where the configuration gives no limit; Hugging Face, llama.cpp and this program do not, so its text
may differ.

Ling 3's files (`bailing_hybrid`, the ones with `short_conv_kernel_size`) run as llama.cpp's
`bailingmoe3` does (`src/llm/mlx_ling.ail`), in both layouts they come in: mlx-lm's names, and the older
ones with `kv_b_proj` whole. The limits of the SwiGLU (`expert_swiglu_limit_list`, which Ling 3.1 flash has) are applied
as llama.cpp does; mlx-lm 0.32.2 and the model's published code leave them out, so their text may differ. The draft layers (`mtp.*`)
are not read. Ling 2.5, which has the same type and another attention, is refused.

MiniMax M3's files (`minimax_m3_vl`, the text part) run as llama.cpp's `minimax-m3` does
(`src/llm/mlx_mm3.ail`, `src/llm/mm3.ail`), its sparse attention among it. The vision tower and the
projectors are not read. Join the published files' parts with `ail-llm join` first. Checked against
mlx-lm 0.32.2 on tiny random models, and the published files' layouts; no published file has been run.

Inkling 2's files (`inkling2`, `inkling2_loop`) run as llama.cpp's graphs of the same names do
(`src/llm/mlx_inkling.ail`, `src/llm/inkling.ail`), from a directory of one file or several (no
`ail-llm join` needed), in the three layouts they come in: mlx-vlm's, Hugging Face's names, and the
fused matrices of oMLX's quantizer. Their experts may be NVFP4 or MXFP8 as well as 4- or 8-bit. The
weights are written once more as the model loads, NVFP4 as Q6_K and MXFP8 as BF16, where the widened
files below go: with `AIL_LLM_WIDEN_CACHE` set only the first load does it. The copy is larger than
the file (NVFP4 by 1.46 times, MXFP8 by 1.94). The vision tower and the draft head (`mtp.*`) are not read.
Checked against mlx-vlm 0.8.6 on tiny random models only, and the published files' layouts against
the original checkpoint's numbers.

NemoChonk's files (`mistral_large5`) as oMLX's quantizer writes them run as llama.cpp's graph does
(`src/llm/mlx_nemo.ail`, `src/llm/nemo.ail`): a trunk of 4 or 8 bits and experts in MXFP4, whose
values are kept, or in 4 or 8 bits. They too are written once more as the model loads, in about the
file's size, and `AIL_LLM_WIDEN_CACHE` keeps that copy. The vision tower and the predictor (`mtp.*`)
are not read. Experts of 3 bits and other quantizers' tensor names are refused by name. Checked
against the GGUF path on tiny random models, and the published 4-bit file's layout against the
original release's numbers; no published file has been run.

MLX weights of 1, 2, 3, 5 and 6 bits, in any model type but those two and mixed freely in a file, are widened as the
model loads (`src/llm/mlx_wide.ail`): 1, 2 and 3 bits to 4, 5 and 6 to 8, every value kept. The widened
file takes the disk and the memory of a 4- or 8-bit one. It is a temporary file, or one kept for later loads
in the directory `AIL_LLM_WIDEN_CACHE` names, or in memory with `AIL_LLM_WIDEN_MEM=1` or where the
disk has no room. 5- and 6-bit weights keep their lowest 1 or 2 bits apart from the other 4, so
`--act 8` rounds them about as it does 8-bit ones.
Leave `--act 8` off for 1- and 2-bit weights (it is off unless given, in `serve` and the chat window too): their
scales are large, so rounding the inputs shows; on a 2-bit file it changed the first token of 3 of 4 prompts.

MLX's small floats (`quantization.mode` `mxfp4`, `mxfp8` or `nvfp4`) run in every model type whose
4-bit files do, but for Qwen 4 (`src/llm/mlx_fp.ail`). The weights are written once more as the model
loads, where the widened files above go and kept in the same way, every value the same: MXFP4 as
GGUF's MXFP4 (1.0 times the file), NVFP4 as Q6_K (1.46 times) and MXFP8 as BF16 (1.94 times). Q6_K
takes rows of whole blocks of 256; an NVFP4 matrix whose rows are not (Nemotron's 2,688) becomes BF16
too, 3.5 times the file. Experts have to be stacked, as mlx-lm writes them. A file may also hold
matrices of the usual kind, of 1 to 6 or 8 bits, widened as above; beside Q6_K their bf16 scales and
biases become F16, and those below 2^-17 are rounded to a multiple of 2^-24.

8-bit MLX matrices (whole files, or the ones mlx-lm keeps at 8 bits in a 4-bit mixture: the
router, Granite's `o_proj` and `down_proj`) are read in place by the 4-bit kernels
(`src/llm/wide8.ail`): a byte is a low and a high half, so the matrix is a 4-bit one of twice
the columns whose inputs are `x` and `16 * x`. They take the multi-token passes, the blocks and
`--act 8` as 4-bit matrices do (a router's inputs stay exact there). `AIL_LLM_W8=0` runs them on
the older scalar rows, for comparing; the two round the inputs differently, both far finer than
the weights.

**ACE-Step's planner.** `ail-llm ace-lm --models DIR --request JSON` is acestep.cpp's `ace-lm`
(`src/llm/aceplan.ail`, ported from its MIT sources): it reads the same request, fills the
metadata the request lacks under the same constraint machine (phase 1), writes the audio
codes with classifier-free guidance (phase 2), and writes `request0.json` beside the request
with the same progress lines on standard error. `--dump-tokens PATH` writes phase 2's prompt ids and
`--dump-logits PATH` the scores after that prompt (single precision), as acestep.cpp's options do, to compare the two. Its model files (`acestep-5Hz-lm-*.gguf`,
architecture `acestep-lm`) load as Qwen3 (`src/llm/acestep.ail` renames the header). Generate
mode only; `--device`, `--max-seq`, `--no-fa`, `--no-batch-cfg` and `--clamp-fp16` are taken
and ignored. Against ace-lm on the CPU (0.6B Q8_0, 2026-12-19): phase 2's prompt ids are the
same, phase 1's greedy text the same but one digit, and phase 2's first code distribution
within 0.013 nats (KL); the codes themselves differ, as any two backends' do. On the CPU it
takes the runner's defaults: products that round their inputs to 8 bits (`--act 8`, as ggml's CPU
products do) and a half-precision cache (as acestep.cpp's); `--exact` gives single precision
and a double-precision cache. A `--device` whose GPU cannot be used falls back to those same CPU defaults. Phase 2 reads only the head rows it samples from (the end token
and the audio codes, 65,560 of 217,204, as acestep.cpp's partial head), with the same bits as
the whole head. Any `--device` but `CPU` runs the GPU plan (`src/llm/gq3.ail`).
The sampler (`ace_sample`, acestep.cpp's `sample_top_k_p` in f32) skips the terms that cannot
change its sums (under `e^-105`, or under `e^-17` once the maximum is in), scales by the
temperature only the logits within reach of the maximum, and sorts only the probabilities above
a floor that it lowers until top-p is met inside them: the same draws as sorting every
candidate (`top_p_same_as_sorting_every_candidate`), at about half the host time a step (the
sampler's passes over 65,536 code rows and the 217,204-row phase 1 vocabulary are what a step
costs outside the model).

| 0.6B planner, CPU (cloud x86-64, 4 threads, 2026-12-20) | 30 s song | 3-min song |
|---|---|---|
| ail-llm before (now `--exact`, whole head) | 58.3 s | 176.8 s |
| ail-llm | 17.4 s | 52.2 s |
| acestep.cpp ace-lm, as built | 32.5 s | 95.5 s |
| acestep.cpp ace-lm, AVX2-only build | 28.1 s | 94.8 s |

Same request and seeds (tempo, key and metre left to the planner): every run plans 115 BPM in
C# major. acestep.cpp's planner takes half the logical cores (2 here: 172.3 s for the 3-min song); these
rows give it 4 (a one-line local patch of `backend_cpu_n_threads`).

`--device` other than `CPU` (the engine passes `MTL0`) runs the planner on the GPU
(`src/llm/gq3.ail`: std.gpu, Metal on macOS, CUDA or Vulkan elsewhere): the guided and the
unguided stream in one pass a step, the GGUF blocks (Q8_0, Q6_K, Q4_K, F16, F32) read in place,
phase 2's head over the end and code rows only. Its forms, each with a switch to the older one:

| Part | Default | Switch |
|---|---|---|
| Q6_K rows | CUDA and Vulkan: two rows a 32-lane group, the quants read once for every token of the pass (`g3_q6b`; the fused and split rows below build on it); Metal: a row a SIMD group (faster there) | `AIL_LLM_G3_Q6=item\|b` |
| steps of an all-Q6_K model on CUDA | weights repacked at load (same size), five dispatches a layer, a third of the instructions a weight (`gq3_nv.ail`); prompt passes read the same weights on the tensor cores (a tile of 64 tokens; `AIL_LLM_G3_NVT=128`), or unpack each matrix first where there are none | `AIL_LLM_G3_NV=0` for the rows below, `=1` wherever SIMD groups run |
| q, k, v and gate, up, SwiGLU | one dispatch each group (Q6_K) | `AIL_LLM_G3_FUSE=0` |
| o and down in steps | a row pair's columns over four SIMD groups, up to 4,096 rows | `AIL_LLM_G3_SPLIT=0` (`=N` rows) |
| fused products' SIMD groups a row pair | 1 | `AIL_LLM_G3_SPQKV=2\|4`, `AIL_LLM_G3_SPGU=2\|4` |
| prompt passes | tensor-core tiles (`gemm_c`) of 256 tokens where the device has them, else std.gpu.quant's tiled products of 64 | `AIL_LLM_G3_COOP=0\|nodown`, `AIL_LLM_G3_PT=N`, `AIL_LLM_G3_PREFILL=rows` |
| attention | a threadgroup a query head, in steps with the norms and rotation in the same dispatch (`g3_attn_f`) | `AIL_LLM_G3_ATTN=head\|kv\|split`, `AIL_LLM_G3_FATTN=0` |
| norms and rotation | SIMD sums, the rotation from a host table | `AIL_LLM_G3_SMALL=tree`, `AIL_LLM_G3_ROPE=trig` |
| caches | f32; half precision for the all-Q6_K steps on CUDA above | `AIL_LLM_G3_KV=f16\|f32` |

Metal's steps (`src/llm/gq3_step.ail`) replace the rows of that table for products, attention and norms; a model
in one format (Q8_0 or Q6_K) takes them:

| Part | Default | Switch |
|---|---|---|
| products | compiled for the format and for one or two streams; q, k, v in one dispatch, gate, up and SwiGLU in another | `AIL_LLM_G3_MV=0` |
| rows a SIMD group (q/k/v, o, gate with up, down, head) | `1,1,2,1,4` | `AIL_LLM_G3_ROWS=1,1,2,1,4` (each 1, 2 or 4) |
| normed activations | f32 | `AIL_LLM_G3_HALF=1` (half precision, where the norms' weights keep them in range) |
| attention | norms, rotation and one walk of the caches in one dispatch, 16 SIMD groups a key head | `AIL_LLM_G3_ATTN=walk8\|head` |
| command buffers | each step is encoded while the one before it runs | `AIL_LLM_G3_ENC=spin` (not ahead), `wait` (one buffer, a sleeping wait) |

`tools/media/g3_gpu_sim.sh` checks these kernels' numbers on any host. `AIL_LLM_G3_SKIP` does not apply to them.

The plan of a 3-minute song with the all-Q6_K planner on an RTX 3070 (CUDA under WSL2, 2027-01-01, quiet card, medians of 3):

| planner | whole plan | peak memory of the process |
|---|---|---|
| ail-llm | 13.17 s | 3,527 MB |
| `AIL_LLM_G3_KV=f32` | 13.47 s | not measured |
| acestep.cpp | 14.18 s | 3,494 MB |
| `AIL_LLM_G3_NV=0` (one run) | 20.72 s | not measured |

The top token was the CPU's in all five checks (logits within 0.031). Two streams take 9.9 ms a step at position 0 and 10.8 at 1,000.
acestep.cpp is still faster on the prompt both streams share (133 ms against 250).

`AIL_LLM_G3_SKIP=g3_rms_s,..` leaves those kernels out of every run, to time what each costs (the
logits are then wrong). `AIL_LLM_ACE_CHECK=N` prints the largest CPU/GPU logit difference over the
first `N` prompt tokens and over steps of one and two streams; `AIL_LLM_ACE_BENCH=N` times a
256-token prompt and `N` steps from positions 0 and 1000, of two streams (phase 2) and of one with the
whole head (phase 1).

**The music model's front end.** `ail-llm ace-front --models DIR --request JSON [--act 8] [--device MTL0]` runs
acestep.cpp's `ace-synth` text side (`src/media/ace_front.ail`, ported from its MIT sources):
its byte-level BPE with its own pre-tokenizer (`bpe.h`), the causal text encoder whose last
hidden states are kept (the file of architecture `acestep-text-enc` in `DIR`, `qwen3-enc.h`),
the lyric rows of that encoder's table, the condition encoder of the DiT file named by the
request's `synth_model` (lyric encoder with its 128-position window on alternate layers, timbre
encoder, text projection, `cond-enc.h`) packed as the DiT takes them, and the FSQ detokenizer of
the request's `audio_codes` (`fsq-detok.h`). The result is `AceCond`, what the DiT
(`src/media/ace_dit.ail`) takes; the tokenizer (`fsq-tok.h`, latents to codes for covers) is
`ace_fsq_tokenize`. The stacks are `enc_qwen3` stacks of `src/llm/enc.ail`. Each stage's
weights leave memory after it (`fs.drop`), as ace-synth unloads each model.

| option | |
|---|---|
| `--act 8` | the 8-bit activation mode: every product's inputs rounded to `i8` a block of 32, as ggml's CPU products round them for Q8_0 weights; without it the products run in single precision (below) |
| `--dit FILE`, `--text-encoder FILE` | the files, instead of those in `--models` |
| `--dump DIR` | `text_hidden.bin`, `lyric_embed.bin`, `enc_hidden.bin`, `detok_output.bin` in acestep.cpp's `--dump` format (`debug.h`), and the token ids in `ids.txt` |
| `--check DIR` | each stage against acestep.cpp's dumps there: max abs error, cosine, SNR |
| `--tokenize LATENTS.bin` | the FSQ tokenizer of a latent dump; with `--check`, against its `fsq_codes.bin` |
| `--reps N` | run the request N times (timing) |

Without `--act 8` the Q8_0 products run in single precision (`src/llm/enc_pan.ail`): each band of
weight rows is unpacked to `f32` by the task that uses it and multiplied by every token
(`mm32_panels`, type.bytes.100), so no second copy of the weights is kept. `AIL_LLM_ENC_PAN=0`
gives the integer products it replaces. A 30 s request (179 caption and 541 lyric tokens, 196
codes; cloud x86-64 with AVX-VNNI, 4 threads, 2026-12-22, two runs in turn), SNR against the f64 run:

| mode | total | text | condition | detokenizer |
|---|---|---|---|---|
| single precision | 5.8-8.2 s | 109.3 dB | 110.2 dB | 120.6 dB |
| integer products (`AIL_LLM_ENC_PAN=0`) | 12.1-14.0 s | 100.7 dB | 101.4 dB | |
| `--act 8` | 4.3 s | 29.4 dB | 30.4 dB | |

The 8-bit rounding is heard by the diffusion: with only the encoders' weights in `f32`,
acestep.cpp's own audio for this request moves to 11.2 dB of its Q8_0 render.

The table below is from before the single-precision products ("exact" is the integer ones).

Against acestep.cpp de858d8 on the CPU (cloud x86-64, 4 threads, the 2B turbo Q8_0 DiT file,
2026-12-19), a 3-minute request (82 caption tokens, 541 lyric tokens, 900 audio codes); errors
are SNR against an f64 NumPy run of the same dequantized weights:

| stage | ail-llm `--act 8` | ail-llm exact | acestep.cpp | acestep.cpp AVX2 only |
|---|---|---|---|---|
| text encoder | **0.48-0.60 s**, 28.0 dB | 1.4-1.9 s, 100.1 dB | 0.51-0.58 s, 28.1 dB | 0.58-0.64 s |
| condition encoder | **2.7-3.2 s**, 28.6 dB | 7.6-8.1 s, 100.8 dB | 3.0-4.0 s, 28.6 dB | 3.2-3.4 s |
| detokenizer | **4.6-5.5 s**, 55.3 dB | 15.8-16.0 s, 121.5 dB | 7.5-10.2 s, 46.7 dB | 8.2-9.0 s |
| peak memory | **1.16-1.39 GB** | 1.11-1.14 GB | 1.54 GB | 1.54 GB |

The token ids are acestep.cpp's and the lyric rows the same bits. The tokenizer of a 10-second
cover's latents gives the f64 run's 50 codes in the exact mode, 35 in the 8-bit mode and 34 in
acestep.cpp (a code is six rounded values, so small errors move some). The detokenizer is
faster because every code of a run shares each product (`ACE_DETOK_RUN` codes), where
acestep.cpp runs one graph a code.

`--gpu-token q35` runs such a directory's whole token on the GPU through ail-llm's own plan
(`src/llm/gq35.ail`; also `./run.sh q35 MODEL_DIR PROMPT [N]` and `./run.sh q35bench`): one
command buffer a token. Where the device has 32-lane SIMD groups the 4-bit products are
std.gpu.quant's stream form (`gemv_s`) for one token and its MLX-shaped tiles (`gemm_mx`) for
prompt passes of `AIL_LLM_Q35_PASS` (256) tokens and, for what is left, of up to 64, with the activations, the recurrent
states and the attention caches in half precision (`AIL_LLM_Q35_HALF=0`: single precision,
by `gemv_u4f` and `gemm_u4f`),
else a threadgroup product (`AIL_LLM_Q35_GEMV=tg` forces it). Its numbers are not the CPU's
bits; the greedy tokens were the CPU's and mlx-lm's on the checked prompts (lavapipe,
2026-12-19). The recurrent state cannot go back, so while a prompt is read up to six copies of it
are kept: every 1024 tokens, before the last pass, and where two requests part (`src/llm/gq35_keep.ail`).
A request to `serve` goes on from the last copy before the place where it differs from the one before,
so prompts that start alike (an app's instructions) are read from there on only: `reused_tokens` says how
many tokens were not read again. The starts of up to four other kinds of prompt are kept in memory beside it, so
requests of several kinds can take turns. `--prefix-file FILE` does the same for a program started anew for each prompt: the
first run writes the states and the attention's keys and values to `FILE`, a run whose prompt leaves it earlier
cuts it to what the two share, and one that starts with all of it only reads it. A Qwen 3.5 or a Dory model
reads that shared start once more in the run that cuts the file; the gain comes with the next run. Use one file for each kind of
prompt. A file of other weights, of another precision or cut short is not used, and written anew. A prompt
read from a copy goes in other passes than one read from the start, so a near tie between two tokens can fall the
other way. On an M2, a 4B model and prompts of about 3,076 tokens that share 3,057 (2026-12-22): in `serve` the first
token came after 12.4 s, 4.5 s for the second prompt and 0.11 to 0.16 s from the third on; started anew with
`--prefix-file` (174 MB) a whole reply took 4.1 to 4.5 s from the third on, 16.1 s without.
`serve --prefix-dir DIR` keeps such files for a server that is started again: once two prompts have parted after
512 tokens or more, what they share is written after the answer (`src/llm/gq35_dir.ail`), and a new `serve` reads it
from there at the first prompt that starts with it. Each kind of prompt has a file, six at most (the one used longest ago
goes); use one directory for each model, since files made with other weights or `--gpu-token` precision are removed. It only saves time: without the directory the answers are the same.
In greedy runs the device picks the next token's embedding row itself, so each step is
committed while the one before it runs (`AIL_LLM_Q35_PIPE=0`: one at a time, as `chat` does).
`AIL_LLM_Q35_STREAM="GU=8,4,4,1 HEAD=8,4,4,4"` sets `gemv_s`'s shape for some kinds of product
(QKV, O, GU, DOWN, HEAD: bytes a load, rows a SIMD group, SIMD groups a threadgroup, SIMD
groups splitting a row), and `AIL_LLM_Q35_SWEEP=1` with `ail-llm q35` times a list of shapes
of both kernels on the model's own matrices instead of generating.
`AIL_LLM_Q35_GEMV_SHAPE=RPS,NSG,UNROLL` (default 2,4,1) sets the shape of `gemv_u4f` (rows a
SIMD group, SIMD groups a threadgroup, chunks in flight). `AIL_LLM_Q35_TIME=1` prints the
host's time a step. On Metal the norms sum by SIMD group (`AIL_LLM_Q35_SUMS=tree`: threadgroup
trees) and a SIMD group moves four state rows on (`AIL_LLM_Q35_GDN_ROWS=1|2|4|8`).
The attention walks the caches once, with `AIL_LLM_Q35_ATT=8|16` SIMD groups a key head (16;
`tree`: the form that stores its scores), and a prompt's products take the smallest
tile of 8, 16, 32 or 64 tokens that holds the pass (`AIL_LLM_Q35_TILE=32,64` leaves the others out).
In a prompt's pass the attention runs on 8 x 8 SIMD-group fragments (`AIL_LLM_Q35_PATT=pass`: a thread
a query, what devices without them use; `none`: as for one token), and the convolution does the delta rule's
norms and exponentials once a head (`AIL_LLM_Q35_PRE=0`: every group of rows again). The products load a
step's numbers after the barrier (`AIL_LLM_Q35_MX=pf`: ahead of it). `tools/media/q35_gpu_sim.sh` checks the
two Metal kernels without a GPU.
Four tasks (`AIL_LLM_Q35_COPY=N`) read the weights from the model's file into the GPU's memory.
`AIL_LLM_Q35_READ=0` copies them from the mapped file instead, the system asked for the next four layers ahead of
the copy (`AIL_LLM_Q35_AHEAD=N`, 0 for none). The first pass goes to the GPU in 16 command buffers
(`AIL_LLM_Q35_SPLIT=N`), so its first layers run while the weights of the next are made ready.
`AIL_LLM_Q35_SKIP=NAMES` leaves kernels out, by the names `AIL_LLM_Q35_PROF` prints: for timing
only, the tokens are then wrong. On an M2 a 4B model of this kind decoded 27.8 tokens a second in single
precision, 25.7 before the overlap, 32.5 to 33.3 in mlx-lm, with the same 256 greedy tokens (2026-12-21).
In half precision with the norms and state above: 34.4, against 32.9 in mlx-lm (medians of three runs, 198-token
prompt, 2026-12-22), again with the same 256 tokens; the prompt took 1.29 s against 1.02 s. With the one-walk
attention: 35.2 after 198 tokens and 33.7 after 953, where mlx-lm wrote 32.9 and 32.3; the 953-token prompt took
4.6 s against 3.9 s. With the prompt's kernels above and kksimp/ail#2984's loops, medians
of three runs on 2026-12-22: 198 tokens 1.08 s (1.21 s before, mlx-lm 1.01 s) and 1043 tokens 4.31 s (5.08 s,
4.23 s), a pass of 64 tokens after the first 234 to 246 ms (272 to 301 ms). With the weights read by four tasks and
the first pass in 16 command buffers (same day, medians of three, the same loops): 198 tokens 0.96 s (mlx-lm 1.02 s),
1043 tokens 4.04 s (4.27 s), loading 2.5 to 2.6 s (4.2 to 4.6 s before, mlx-lm 2.2 to 2.5 s), peak memory 1.8 to
2.0 GB (3.1 GB before).

`./run.sh kernels MODEL_DIR [--act 8] [--q6 fast] [--kv f16|f64] [--at N] [--gpu-head exact|greedy|exact-msl|greedy-msl|f32] [--gpu-layers exact] [--gpu-moe exact] [--gpu-token f32|f32-fused|f32-plain|std|std1] [--dump-plan DIR] [REPS]` times each one-token product of the first
layer and the head alone, best of REPS (ns a row, and the total for one token), then a whole
token and one layer's parts outside the products, with attention over N positions (default
64; past 64 the keys and values are made up) on the cache of `--kv` (default f16, as
generation). It is steadier than a whole generation, so use it to compare kernel changes.
Its line `the fold of the sums` says where the layers' and the head's 4-bit products fold
their sums: in the kernel (`rows_u4i8`) or in AIL.

**bf16 scales.** `rows_u4i8` reads half-precision scales only. For an MLX file whose scales
and biases are bf16, `load` copies them to half precision, matrix by matrix, when every
value converts exactly (a bf16 number has 8 significant bits and a half 11, so only values
under 2^-24 with bits below it, over 65,504, or NaN do not; such a matrix keeps the fold in
AIL), and the layers and the head then fold in the kernel with the numbers of the file: the
same bits. The copies cost 1/9 of the 4-bit matrices' bytes, about 96 MB for a 1.5B model
(81 MB the layers, 15 MB the head), and about 80 ms of load. Passes of several tokens
always fold in the kernel. For one token the kernel is faster on some machines and matrix
shapes and slower on others, so `load` times each kind of matrix both ways (a few
milliseconds) and keeps the faster; `kernels` prints the choice. `--bf16-fold kernel`
puts every fold in the kernel, and `--bf16-fold ail` (run, `picks`, `kernels`, `blocks`)
drops the copies and folds in AIL, for comparing. With
`--gpu-token` the device holds its own halves and the CPU copies are dropped.

The first run with a `tokenizer.json` reads it and caches the tokenizer as a flat table in
`$XDG_CACHE_HOME/ail-llm` (else `~/.cache/ail-llm`, else `ail-llm` in the temporary
directory), named by the file's size and a hash of samples of it (its modification time is
checked too). Later runs map that table and start in a few milliseconds. The model
directory is never written to; delete the cache directory to rebuild.

### Tokenizer models

The tokenizer follows llama.cpp's rules for each model kind, from the metadata alone, and
gives llama.cpp's ids (checked against its tag b13638; Hugging Face's ids for a `tokenizer.json`):

| model | from | how |
|---|---|---|
| byte-level BPE | GGUF `gpt2`, `tokenizer.json` with ByteLevel | the pre-tokenizer of `tokenizer.ggml.pre`, then merges by rank |
| BPE over raw UTF-8 | GGUF `gemma4`, and `gpt2` with a raw pre-tokenizer (Sarvam MoE, Domyn Small, mmBERT, Granite Embedding, Soprano) | spaces as `▁`, merges by rank over characters, `<0xXX>` byte tokens for characters with none |
| white space | GGUF `whitespace` | white space dropped, the words (in lowercase with `tokenizer.ggml.normalizer.lowercase`) merged by rank |
| hybrid DNA | GGUF `hybriddna` (Carbon) | six bases a token between `<dna>` and `</dna>` (and in runs of bases outside them with `tokenizer.ggml.dna_auto_tags`), byte-level BPE elsewhere (`src/llm/tok_dna.ail`) |
| SentencePiece | GGUF `llama` (Llama 2, Mistral, Gemma 1-3, Phi-3, TinyLlama) | spaces as `▁`, adjacent pieces joined by the score of the token they make, `<0xXX>` byte tokens for the rest |
| unigram | GGUF `t5` | the charsmap normalizer, then the split whose scores add up highest |
| WordPiece | GGUF `bert` (BERT, BGE, MiniLM, Nomic, Jina v2) | lowercase and accents off (`tokenizer.ggml.normalizer.*`), words cut at white space and around punctuation and CJK, each matched longest first from the left; `[CLS]` first and `[SEP]` last (`src/llm/tok_wpm.ail`) |
| BPE over characters | `tokenizer.json` without ByteLevel (`Prepend`/`Replace` normalizer or `Metaspace`, byte fallback) | merges by rank over characters, `<0xXX>` byte tokens for the rest |
| PLaMo | GGUF `plamo2`, `plamo3` | (PLaMo 3: cut around `<\|plamo:...\|>` markers and runs of repeated characters and spaces first) the split whose scores, times 10,000 and rounded, add up highest, from the end; a character with no token as its UTF-8 byte tokens (`src/llm/tok_plamo.ail`) |
| RWKV world | GGUF `rwkv` (RWKV 6 and 7) | the texts unescaped into bytes (`\xNN`, `\n`), then again and again the longest token that starts the text (llama.cpp's trie walk) |

Special tokens (types control, user-defined and unknown, and the end-of-turn and
fill-in-the-middle texts llama.cpp takes as control) are cut out first, longest first;
`tokenizer.ggml.add_bos_token`, `add_eos_token`, `add_space_prefix`,
`remove_extra_whitespaces` and `metaspace.prepend_scheme` are honoured. A byte with no token
in byte-level BPE is dropped, as llama.cpp drops it, and a merge may make a text that is no
token: it merges on, or ends as its bytes. A unigram model with all 256 byte tokens uses them
for unknown characters. One difference is kept: a text that already starts with the BOS token
gets no second one (llama.cpp adds it and warns).

An answer ends at the tokens llama.cpp ends it at: the metadata's EOS, EOT and EOM, the
end-of-turn texts of its list, and the fill-in-the-middle padding, repository and file
separators; not at gpt-oss's `<|end|>`, which ends a message only.

`./run.sh tokcheck MODEL...` (`.\run.ps1 tokcheck` on Windows) checks the ids text by text
over `tools/tok-cases.txt` against llama.cpp's `llama-tokenize` (named by `LLAMA_TOKENIZE`)
for a GGUF file, or the `tokenizers` package for a model directory, and against llama.cpp's
`ggml-vocab-*.gguf.inp`/`.out` files when they sit next to the GGUF file.
`ail-llm tokenize MODEL FILE --cases` prints one line of ids a text of such a file.

Pre-tokenizers: every `tokenizer.ggml.pre` name llama.cpp knows (`src/llm/pre_data.ail`,
written by `python3 tools/unicode/gen_pre.py LLAMA_CPP_DIR` from llama.cpp's sources at the
tag it names) splits as llama.cpp does: six common shapes by hand-written splitters, the rest
by their patterns, as Unicode regexes, on a backtracking engine in AIL (`src/llm/rx.ail`) over
the Unicode 15.1 categories of `src/llm/ucat_data.ail` (`tools/unicode/gen_ucat.py`). The name
also sets llama.cpp's `ignore_merges`, BOS and Metaspace defaults. A `tokenizer.json`
pre-tokenizer runs its own normalizers, Split regexes, ByteLevel, Digits, Whitespace and
Punctuation steps. `python3 tools/pre_sweep.py MODEL.gguf` gives one vocabulary every name in
turn and compares each with `llama-tokenize`; `--raw GEMMA4.gguf` names a vocabulary of raw
UTF-8 texts for the names that need one.

## Same bits on every machine

`./run.sh samebits` builds a tiny model from SHAKE-256 output (no download), feeds 150 token
ids through the block path, the one-token path and a prefix file, with the exact cache (`--kv f64`) and the default one, and compares SHA-256 hashes of the logits
and of 24 greedy tokens with `tools/samebits.expect`, recorded on x86-64 Linux. "same bits"
on another machine means its numbers are those of every other machine that says so: scores
and KV caches can move between them. `./run.sh samebits MODEL_DIR` prints the hashes for a
real model, to compare by eye. The `--accel` build uses `f32` on the GPU and is not expected
to match.

## Prefix caches in files

`--save-cache FILE` writes the KV cache of the prompt to a file, and `--load-cache FILE`
(or `serve ... --prefix FILE`, any number of them) starts from it: only the tokens after
the longest common prefix with the file's ids are fed. The file names the weights by
their SHA-256 (computed once per weights file, then kept in the cache directory) and
carries a checksum per layer; a file for other weights is refused.

The recurrent and hybrid families (state-space models, RWKV, LFM2's short convolutions, the
gated delta nets of Qwen3-Next, Qwen 3.5 and Kimi Linear) write format 2 (`AILKV2`,
`src/llm/kvstate.ail`): each layer's keys and values with their length (none for a recurrent
layer), then the recurrent state as the cache holds it, in f64, bit for bit: the state-space
layers' states, RWKV's last states and checkpoints, the short
convolutions' and gated delta nets' histories, states and copies. The logits after a loaded
file are those of a fresh run, bit for bit.
Other models still write format 1, and files of format 1 still load. States on the GPU
(`--gpu-layers exact`) are refused both ways: make and use these files on the CPU. A whole
state is large in f64 (Granite 4.0 H 350M: about 44 MB), so beside the state at the end a
file keeps only the one a position before it (a prompt equal to the file's ids feeds its last
id again), RWKV's checkpoints and the gated delta nets' last copy; a prompt that leaves the
file's ids earlier is fed from the start (or the checkpoint or copy before). Files of 200
ids with the default cache: LFM2 350M 18.8 MB (16.4 MB of it the convolutions' histories), Granite 4.0 H 350M 91 MB, Mamba 130M 11 MB; of 466 ids: RWKV7 0.1B 14.6 MB, Qwen 3.5
0.8B 243 MB. The gated delta nets keep their convolution's inputs (0.9 MB a position on
Qwen 3.5 0.8B) only from the copy before the last one on, dropped 256 positions at a time,
with each copy's few inputs before it (`GdnState.h0`, `ckt`, `gdn_drop`): a cut before them
feeds from a copy (`gdn_reach`), a cut after them replays from the history; short rewinds
such as drafts always replay. A 2,000-token Qwen 3.5 0.8B prompt peaks at about 1.5 GB
instead of 3.5. A file of such a cache writes its gated delta nets as part 16 in place of 8
(the first position held, and the last copy's inputs); files with part 8 still load, and
builds before this one refuse part 16. LFM2's short convolutions do the same: a copy of
each layer's last few inputs every 32 positions (all of the last 2,048 positions' copies, then
one for each power-of-two span), and the inputs only from the second-newest copy on, dropped
256 at a time (`ConvHist.h0`, `conv_reach`); a 2,000-token LFM2 1.2B prompt peaks at about
1.0 GB instead of 1.5 and decodes after it at 33-34 tok/s instead of 23-26 (cloud x86, 4
threads, `--act 8`). Such a file writes the convolutions as part 32 in place of 4 (each
layer's first position held and its copies); files with part 4 still load.
`./run.sh prefixcheck MODEL...` checks a model's files against fresh runs (logits byte for
byte and 24 greedy tokens): the whole prompt from a file, the file's ids exactly, edits
37 and 9 positions back and at a third of the file, one token at a time, and
`serve --prefix` with a second request that shares part of the first (`--long`: a
700-token prompt and a file of 466 ids, past the gated delta nets' kept history). Both sides are the same binary, so a change that alters the
numbers everywhere still prints "all same": it checks prefix files and state reuse, not
that a change keeps main's output (compare `--logits` and ids against a main build for that).

`./run.sh parcheck` builds with an empty AIL cache and fails when AIL prints conc.par.13: a
`par for` over a nested list, or one whose body changes a captured list or assigns an outer
variable, runs in order on one thread. The warning shows only when every module is checked,
which a normal cached build skips. Loop over indices (`par for t in 0..n` with `xs[t]`) or move
the body into a helper.

The hybrids' state sits beside the KV cache and rewinds with it, so prompt reuse (`serve`),
and drafts work on them as on any model: LFM2 keeps each convolution's recent inputs and copies
(a cut drops the later ones, or goes back to a copy), Qwen3-Next the inputs of every position and a
few copies of each layer's state: at multiples of 32 positions, one for each power-of-two
span back (about log2(n / 32) copies, as the state-space marks); a cut goes back to the copy
at or before it and the next token replays the rest (at most about twice what was cut, plus
32), so the numbers are those of a run that never rewound. The history costs memory beside
the KV cache: 8 bytes a channel and position for each convolution layer (80 KiB a token on
LFM2-350M, against 12 KiB of half-precision keys and values), and for Qwen3-Next 8 bytes a
channel and position plus the copies of the state (Qwen3.5 0.8B: 2 MB a layer a copy; a
2000-token prompt peaked at 5.8 GB with a copy every 32 positions, 3.5 GB now; 64 tokens
after it with the default drafts, whose cuts each copied the list of copies, went past 13.6
GB and were killed on a 16 GB box, and now decode at 21 tok/s in the same 3.5 GB).

A fresh run and a run from a file give the same bits, and so does a file made on another
machine: `./run.sh samebits` checks the file's own hash and the logits after loading it.
So a long system prompt, a codebase preamble or a set of few-shot examples can be computed
once and handed out with the model. On the synthetic 1.5B-shaped model (4 cloud cores), a
220-token prompt whose first 200 tokens come from a file reaches its first token in 2.6 s
instead of 14.5 s. A file takes 16 bytes per float: 112 KiB per position for that shape
with `--kv f64`, and 4 bytes and 28 KiB with the default cache.

## The KV cache is half precision

The keys and values of the KV cache are kept in half precision, 2 bytes a number instead
of 8, in `bytes` the collector neither scans nor counts in full. Attention reads them in
place (`dot_f16_le`; the values are stored by feature so that a head's output is one such
dot per feature). `--kv f64` (also `serve ... --kv f64`) keeps them exact instead: that
mode is bit-equal to the block-free reference arithmetic and is what `tools/check.sh`
holds to "every token identical".

Rounding the cache moves the logits a little, so the two modes have their own numbers.
Inside each mode everything holds: the same bits on every machine, a token alone equals a
token in a block, and a prefix file (which records the mode, and is refused by the other
one) loads to the same bits. `./run.sh samebits` checks all three for both.

Measured on the real 1.5B 4-bit model (M2, 8 GB; 12 prompts of code and English, greedy,
up to 128 tokens, one prompt of 1,277 tokens): 12 of 12 outputs identical to `--kv f64`,
1,164 of 1,164 tokens. The logits after the prompt differ by 0.010 to 0.026 where the top
two tokens are 2.7 to 10.7 apart. For the 1,277-token prompt and 64 tokens:

| | `--kv f64` | default (f16) |
|---|---|---|
| peak resident memory | 1,594 MB | 1,134 MB |
| prefill | 24.2 tok/s | 24.6 tok/s |
| decode | 6.54 tok/s | 7.01 tok/s |

On the synthetic 1.5B-shaped model, a serve session of five requests with 600-token
prompts (4 cloud cores) ends with a heap of 205 MB instead of 824 MB. A position costs
29 KiB instead of 112 KiB, so a 4,096-token context is 117 MB instead of 470 MB.

## An 8-bit KV cache, an opt-in mode (`--kv i8`)

`--kv i8` (also `serve ... --kv i8` and `batch ... --kv i8`) keeps the KV cache in 8 bits. For
heads of a multiple of 32 numbers (Qwen2, Llama, Gemma and most others) the default form is
`q8_0`: keys and values in AIL's Q8_0 blocks, read by AIL's kernels, about half the memory of
the f16 cache and close to its speed (tables below). For other head sizes the default is
`kf16`: 8-bit values and half-precision keys, a quarter less memory, read by this
repository's own loops, which are 2.5 to 8 times slower than the f16 cache. `AIL_LLM_KV8`
picks another form; the others stay selectable for measurement. In the forms other than
`q8_0`, each number is rounded to half precision first, then a
run of them (see the forms) is scaled by its largest magnitude to -127..127 with one `f32`
scale (`s = max|x| / 127`). Attention reads them with integer dots: the query head rounded
to 16 bits by its largest magnitude, each score `(sq * sum of sk * dot(qi, ki) over the
key's groups) * scale`; the softmax weights times each value scale, rounded to 16 bits per
block of 16 positions, then one integer dot per output feature. Every rounding is stated in
`src/llm/kv8.ail`: those loops define the numbers.

Outside `q8_0` the values have one scale per position and KV head. The form is chosen by
`AIL_LLM_KV8` (read once at load; when unset `q8_0` for heads of a multiple of 32, else `kf16`):

| `AIL_LLM_KV8` | keys | bytes a position and layer | 1.5B shape (28 layers, 2 x 128) | 4,096 positions | 32,768 positions |
|---|---|---|---|---|---|
| (`--kv f64`) | f64 | `16 w` | 112 KiB | 470 MB | 3.76 GB |
| (default f16) | f16 | `4 w` | 28.0 KiB | 117 MB | 940 MB |
| `head` | i8, a scale per head (`hd` numbers) | `2 w + 8 n_kv` | 14.4 KiB | 61 MB | 484 MB |
| `g32` | i8, a scale per 32 numbers | `2 w + w / 8 + 4 n_kv` | 15.1 KiB | 63 MB | 506 MB |
| `g16` | i8, a scale per 16 numbers | `2 w + w / 4 + 4 n_kv` | 16.0 KiB | 67 MB | 536 MB |
| `g8` | i8, a scale per 8 numbers | `2 w + w / 2 + 4 n_kv` | 17.7 KiB | 74 MB | 595 MB |
| `kf16` (default for other heads) | f16 (the f16 cache's keys) | `3 w + 4 n_kv` | 21.2 KiB | 89 MB | 712 MB |
| `chan` | i8 after a fixed scale per channel | `2 w + 8 n_kv` | 14.4 KiB | 61 MB | 484 MB |
| `q8_0` (default for heads of a multiple of 32) | keys and values in AIL's Q8_0 blocks | `17 w / 4` | 14.9 KiB | 62 MB | 499 MB |

`q8_0` stores keys and values alike in AIL's own Q8_0 blocks (32 numbers, one half-precision
scale), and attention runs on AIL's kernels for them (`scores_q8_0`, `mix_q8_0`), not this
repository's loops, so it is the fast 8-bit form; its rounding is AIL's, stated in AIL's
`type.bytes.57` and `type.bytes.60`. It needs heads of a multiple of 32 numbers. Its attention
runs as the f16 cache's does: one kernel call scores all query heads of a KV head (each key read
once), and the softmax is `softmax_rows`, with the same bits as one head at a time. In the single-precision attention
mode (the default with `--act 8`, `AIL_LLM_CPU_ATT=f32`) it runs on AIL's `attend_q8_0` instead, the
`attend_f16` kernel widening each Q8_0 number exactly to `f32`, for one token and for a prompt
block's tiles alike (the same bits); in the exact mode a prompt block's tiles use `scores_q8_0` and
`mix_q8_0` with the same bits as one token at a time.

In memory each run of 31 full `q8_0` blocks (496 positions) of a layer lies in one piece for its keys and one for its
values (`q8_join`): a block alone leaves 22 to 30% of AIL's 16,960-byte heap pages empty at 256 and 512 numbers a
position, 31 of them under 1%. The file forms are unchanged.

A model with sliding-window layers (Gemma 2, 3 and 4, gpt-oss, EXAONE and others) keeps, on those layers,
only the prompt's first 1,024 positions (4,096 in `serve`) and its last ones: the window and 256 before it. A
query never reads the ones between, so the output is the same, in every form of the cache.
`AIL_LLM_WIN_HEAD=N` sets the first positions kept, for `serve` with texts that share a longer beginning, and
`AIL_LLM_WIN_HEAD=-1` keeps everything. In `serve`, a request that shares only a middle part of an earlier long text
reads again from the first positions on. `--save-cache`, `--prefix-dir` and the GPU forms `--gpu-token`,
`--gpu-layers` and `--gpu-moe` keep everything (`src/llm/winkv.ail`).

DeepSeek V4 and V4.1 keep a history of their own, which takes `--kv i8` too where the keys and the indexer's keys
are a multiple of 32 numbers (8 bits and one half-precision scale for each 32). On these the positions behind the
window leave after each part of a prompt, and of every compressed block only its keys stay, packed in the cache's form
(`src/llm/dshist.ail`). The output is the same. A request that goes back further than about 256 positions before the
window reads its text again from the start; `AIL_LLM_WIN_HEAD=-1` keeps everything here too.

Measured on the M2's CPU (1.5B MLX 4-bit, exact mode, prompt then decode tok/s, 2026-12-06):

| prompt | f16 cache | `kf16` | `q8_0` |
|---|---|---|---|
| 1,222 tokens | 62.4 / 33.6 | 20.5 / 7.4 | 54.8 / 29.6 |
| 4,643 tokens | 48.7 / 16.8 | 7.0 / 2.4 | 37.8 / 15.1 |

Peak memory at 4,643 tokens: f16 688 MB, `kf16` 432 MB, `q8_0` 402 MB. In exact mode `q8_0`
gave the f16 cache's tokens on 6 of 7 prompts (on one long prompt of another model, a
different token from output token 18); `kf16` differed on another (the 1,222-token one, from output token 88).

On the cloud box (4 x86-64 cores shared with other jobs, load average 3.5 to 7.5;
2026-12-12, AIL 418e40c5), the 1.5B on the CPU in exact mode, a prompt of this repository's
sources then 32 tokens (`kvcheck --long`): prompt / decode tok/s and peak resident memory
(the mapped weights included). The 16k prompt ran only f16 and `q8_0`: `kf16`'s loops would
take hours there.

| file, prompt | f16 cache | `kf16` | `q8_0` |
|---|---|---|---|
| MLX 4-bit, 3,920 tokens | 16.5 / 6.1, 1,296 MB | 2.5 / 1.8, 1,214 MB | 15.8 / 5.3, 1,152 MB |
| Q4_K_M GGUF, 3,920 tokens | 22.6 / 9.9, 1,420 MB | 2.8 / 2.1, 1,354 MB | 16.8 / 4.3, 1,281 MB |

| MLX 4-bit, 17,356 tokens | f16 cache | `q8_0` |
|---|---|---|
| prompt / decode tok/s | 16.4 / 4.7 | 11.6 / 3.8 |
| cache | 499 MB | 265 MB |
| peak memory | 2,259 MB | 1,699 MB |

At 17,356 tokens `q8_0` gave the f16 cache's first 27 output tokens of 32.

Quality against the f16 cache on the same box (`./run.sh kvcheck MODEL -n 48 --variants
q8_0,kf16`): the 3 check prompts and the 11 chat prompts, outputs identical, the chat set's
KL divergence after the prompt (mean / largest), and the 3,920-token prompt's output tokens
before the first difference (of 32):

| file | form | check set | chat set | chat KL | long prompt |
|---|---|---|---|---|---|
| MLX 4-bit | `q8_0` | 3 of 3 | 9 of 11 | 0.0016 / 0.0088 | 0 |
| MLX 4-bit | `kf16` | 3 of 3 | 11 of 11 | 0.00002 / 0.00004 | 0 |
| Q4_K_M GGUF | `q8_0` | 2 of 3 | 9 of 11 | 0.0022 / 0.0090 | 11 |
| Q4_K_M GGUF | `kf16` | 3 of 3 | 11 of 11 | 0.00004 / 0.00012 | all 32 |

`q8_0` moves the output more than `kf16` (its keys are 8-bit too), by KL between `g32` and
`g16` on the M2; `kf16` stays the closest 8-bit form but runs 3 to 8 times slower. On this
x86-64 box `q8_0` reads the prompt at 71 to 96% of the f16 cache's speed and decodes at 44
to 86% (the load moved between runs); on the M2 it was 78 to 90%. The default trades that
for half the cache; `AIL_LLM_KV8=kf16` keeps the closest tokens.

`w = n_kv * hd`. `chan` also keeps the first 16 positions' keys in half precision and `4 w`
bytes of channel scales per layer, a fixed cost of under 0.5 MB for that shape. Its channel
scales are fixed when the first block of 16 positions is full: per channel (feature of a KV
head), the largest magnitude over those positions, rounded down to a power of two. Every
later key is divided by its channel's scale (exact), which evens out the few outlier
channels, and then written as `head`; the query is multiplied by the same scales.

Every position is written once, when it is pushed, from its own numbers (and for `chan`
the first 16 positions, which exist before any later one), so in every form, as in the
other modes, a token alone equals a token in a block or a pass, a cache cut back (a
refused draft, the engine's prefix reuse) equals a fresh one (a first block cut short drops
its channel scales and fills again to the same ones), and caches share full blocks. A
window of recent positions kept in half precision was considered and left out: a cache can
be cut back by any number of positions (the engine reuses the longest common prefix), after
which old positions would be recent again and need half-precision bytes already dropped,
or the cache would keep both forms and lose the memory.

The mode changes the numbers, so it is a mode of its own, like the others: prefix files
and memo files record it and the keys' form (flag 8, the form in bits 4 to 7). A prefix
file made with `--kv i8` loads only with `--kv i8` and the same form, and one made without
is refused by it, with a message naming the flag or the form. Since the default became
`q8_0` (2026-12-12), a prefix or memo file made with `--kv i8` and no `AIL_LLM_KV8` before
then holds `kf16` and loads only with `AIL_LLM_KV8=kf16`.

The GPU forms have no 8-bit cache: `--gpu-layers` runs its generic form with `--kv i8` (the
cache stays the CPU's), and `--gpu-token` keeps its device cache in half precision (one line
says so; the 8-bit cache is used where decoding falls back to the CPU). AIL has the device
kernels for the `q8_0` form (`std.gpu.kv8`, std.gpu.56: a writer with `push_q8_0`'s bytes and
one token's attention), but they are not wired in yet, for three reasons: the `--gpu-token
std*` forms run `std.gpu.token`'s `Decoder` and `Prefiller`, which own their half-precision
caches and take no other; the `--gpu-token f32` plans check themselves bit for bit against a
CPU twin, and `std.gpu.kv8`'s attention is not the same bits as any CPU path (its sums are in
the GPU's order); and the kernels are Metal only, with no C++ replay, so nothing could check
them off a Mac. What it needs from AIL: a `q8_0` cache option in `std.gpu.token`'s decoder and
prompt pass, and the kernels in the C++ replay (a follow-up to kksimp/ail#2148). In the cloud
under lavapipe (`AIL_GPU=vulkan`), `--gpu-layers exact --gpu-head exact` with `--kv i8` (`q8_0`)
gives the CPU's logits byte for byte on the samebits model (2026-12-12). With `--kv`
given, a run ends with a line
`kv cache: --kv MODE, N positions, B bytes` (the cache's blocks as held).

`./run.sh kvcheck [MODEL_DIR|FILE.gguf] [-n N] [--variants q8_0,kf16,g16,head,g32,g8,chan] [--long 4096,16384]`
checks the forms (all by default, `q8_0` first); without a model it uses the tiny samebits
model. For each form it compares a prompt fed in blocks with one fed a token at a time, a
run from its prefix file, and a half-wrong draft with plain decoding (each must be the same
bits), and checks that an f16 run and a run of another form refuse its prefix file. Then
it decodes the check prompts (and, with a real model, the modecheck prompts with `--chat`)
with f16 once and with each form, and prints one line a form: outputs identical, tokens
before the first difference, each prompt's first differing output token, the largest
logit difference and the KL divergence after the prompt. `--long` adds prompts of about
that many tokens (this repository's sources, through `--prompt-file FILE`, which reads the
prompt text from a file) with each form's cache bytes, peak memory and speeds.

Quality against the f16 cache, 2026-12-03, M2, AIL eae20bf9b, the MLX 1.5B 4-bit model,
greedy, `-n 96` (`./run.sh kvcheck MODEL_DIR -n 96`): the 3 check prompts and the 11 chat
prompts of `tools/modecheck.py`; outputs identical, output tokens before the first
difference (chat set), the largest logit difference after the prompt, and the KL
divergence there (mean and largest). For comparison the f16 cache against the exact one
gave 12 of 12 identical. The read path is plain AIL loops until the kernels of
kksimp/ail#2148, so these runs measure quality and memory, not speed.

| form | check set: identical | logits max diff | KL mean | chat set: identical | tokens before first difference | logits max diff | KL mean / max |
|---|---|---|---|---|---|---|---|
| `head` | 1 of 3 | 1.310 | 0.0123 | 2 of 11 | 166 of 870 | 1.906 | 0.0144 / 0.0544 |
| `g32` | 3 of 3 | 1.069 | 0.0032 | 5 of 11 | 469 of 870 | 0.813 | 0.0024 / 0.0120 |
| `g16` | 3 of 3 | 0.649 | 0.0025 | 7 of 11 | 669 of 870 | 0.564 | 0.0012 / 0.0054 |
| `g8` | 2 of 3 | 0.613 | 0.0019 | 6 of 11 | 596 of 870 | 0.287 | 0.00031 / 0.0019 |
| `kf16` | 3 of 3 | 0.106 | 0.00005 | 10 of 11 (one differs at token 1) | 796 of 870 | 0.144 | 0.00002 / 0.00007 |
| `chan` | 3 of 3 | 0.106 | 0.00005 | 4 of 11 | 459 of 870 | 0.519 | 0.0009 / 0.0027 |

One scale over a head's 128 keys is too coarse for this model family, whose keys have a
few large outlier channels; smaller groups help, and keeping the keys in half precision
leaves only the values' rounding, which moves the logits about as much as the f16 cache
itself does. Hence `kf16` was the default until AIL's `q8_0` kernels made the half-memory
form fast (2026-12-12, tables above); it stays the default for heads that `q8_0` does not fit.
Its cost over a longer text, beside llama.cpp's own 8-bit cache: [QUALITY.md](QUALITY.md).

## 8-bit activations (`--act 8`)

GGUF files start in this mode on the CPU ([what runs when](#what-runs-when-you-name-no-mode)); an MLX directory takes it
when asked. In the exact mode (`--act exact`), called the default below, the inputs of every 4-bit layer (and 8-bit MLX one) are rounded to 22-bit integers, which keeps the
output on the reference's numbers. `--act 8` (also `serve ... --act 8`) rounds each group
of 64 inputs to `i8` by its largest magnitude instead. One token is then one lane of AIL's
`block_u4i8` kernel instead of three, in decode and in prefill. That covers every layer's
matrices, the state-space layers' (Mamba's input, x, time-step and output products) too.

In this mode a prompt block goes through the same integer kernel as a multi-token pass:
the block is cut into chunks of 16 tokens, each chunk packed once for the matrices that
share its input (q, k and v; gate and up), and AIL's `rows_u4i8` gives each row's finished
float for the chunk (src/llm/kblock.ail; blocks of up to 256 tokens). A token's numbers are
the same as alone. bf16 scales take it through their half-precision copies. The default
mode takes it for blocks of fewer than 128 tokens: with three digit planes a token a chunk
holds five tokens, and larger blocks are as fast or faster on the float block kernel.

What rounding takes from a group's inputs is known exactly (`sum(x) - sx * sum(xi)`), so
the mode gives it back at the middle weight, 7.5; only each input's rounding error times
its weight's distance from the middle is left. That cut the drift about 15 times.
What it costs on each format, beside llama.cpp: [QUALITY.md](QUALITY.md).

It is faster and it is not the reference any more: the logits move by about 0.4, so greedy
output can leave the default's where two tokens are close. Inside the mode everything
still holds (same bits on every machine, a token alone equals a token in a block, a prefix
file records the mode); `./run.sh samebits` checks it.

Q5_0, IQ4_NL and IQ4_XS files take the prompt blocks and the fused MLP in this mode too, as
the K-quants do (their products run on AIL's `rows_q8f` lanes). Cloud x86 (4 threads, 1.5B,
97-token prompt): IQ4_XS 51 to 83 tok/s, IQ4_NL 53 to 86, Q5_0 56 to 88 with AVX-VNNI (AVX2:
43 to 59, 44 to 63, 43 to 61). Output is unchanged.

For IQ4_XS the mode rounds each super-block of 256 inputs at one scale instead of groups of
32, as the K-quants and llama.cpp do, so a super-block is one call of AIL's `rows_iq4_xs_k`
(the eight blocks' 6-bit scales meet integer sums, one float fold). **This changes `--act 8`
output for IQ4_XS files**: on the 1.5B the logits sit 0.11 rms from the default mode's
instead of 0.08, and greedy text can part where two tokens are close. The default mode and
the other formats are unchanged. Cloud x86, as above: IQ4_XS prompt 86 to 119 tok/s with
AVX-VNNI (56 to 83 on AVX2), decode 36 to 42 (27 to 34).

Measured with `tools/modecheck.py MODEL_DIR 96 -- --act 8` on the real 1.5B 4-bit model
(M2, 8 GB; 12 prompts of code and English, greedy, one prompt of 750 tokens):

| | default | `--act 8` |
|---|---|---|
| decode, mean over the prompts | 10.6 tok/s | 18.3 tok/s |
| decode after the 750-token prompt | 9.8 tok/s | 15.9 tok/s |
| prefill, 750 tokens | 29.0 tok/s | 35.9 tok/s |

6 of 12 outputs are identical to the default's and 549 of 966 tokens come before the first
difference. After the prompt the top token is the same for 12 of 12, the logits differ by
0.31 to 0.57 where the top two are 0.7 to 9.8 apart, and the KL divergence of the next-token
distribution is at most 0.0018 (without the correction: 3 of 12, 1.0 to 1.8 and 0.033).
Whether the answers are as good has not been scored; `tools/check.sh` does not cover this
mode.

F16 and BF16 matrices keep their weights in this mode. A prompt's passes of more than 16
tokens take their products in single precision: AIL's `matmul_q` with the kinds `"f16"` and
`"bf16"` widens each weight exactly to `f32` and adds the `f32` products in order, unfused
(the same numbers on every machine), and such a model's prompt goes in passes of 32 tokens
(src/llm/half32.ail). That is not bit-exact. A token alone and a draft's pass (16 tokens at
most) keep the exact product, so the drafts tried never change the output, but a prompt's
tokens can differ in the last bits from the same tokens fed one by one (or in short pieces,
as `serve` may feed a prompt typed ahead). On the cloud x86 box (4 threads, 1.5B, a
396-token prompt) prefill went from 16-17 to 36 tok/s for F16 and BF16, and the greedy
output of 4 prompts (160 tokens each, both formats) was the same as with every product in
doubles.

Q6_K matrices of a GGUF file (a Q4_K_M file's `attn_v`, `ffn_down` and head; every matrix
of a Q6_K file) take their inputs at one `i8` scale a super-block of 256 in this mode, as
llama.cpp's CPU products do, with no correction: AIL's `rows_q6_k_sb` joins the sixteen
group scales in integers and folds once a super-block in double, so a token alone, in a
block and on every machine gives the same bits (in a 1.5B Q4_K_M, `attn_v` then shares the
packing of q and k). `AIL_LLM_Q6SB=0` keeps a scale and correction for each group of 16
(the numbers before 2026-12-13); a prefix file records which. Cloud x86-64, 4 threads,
`--act 8` (2026-12-13, AIL with `rows_q6_k_sb`), before and after:

| | prompt 128 | prompt 512 | prompt 4,096 | decode |
|---|---|---|---|---|
| Qwen2.5 1.5B Q4_K_M | 119 → 137 | 120 → 150 | 98 → 115 | 33.9 → 44.1 |
| Qwen2.5 1.5B Q6_K | 80 → 130 | 82 → 139 | 70 → 107 | 36.3 → 50.6 |
| Llama 3.2 1B Q4_K_M | 154 → 214 | 170 → 182 | 121 → 131 | 47.1 → 62.1 |
| Llama 3.2 1B Q6_K | 114 → 170 | 114 → 180 | 85 → 123 | 35.9 → 45.1 |

The next-token KL divergence from the default mode's distribution, after prompts of 131 to
2,042 tokens, goes from 0.0006-0.0068 to 0.0067-0.017; llama.cpp's own CPU logits for the
same tokens are 0.0053-0.016 from it.

Q3_K matrices take the same form (AIL's `rows_q3_k_sb`): one `i8` scale a super-block, the
group scales joined in integers, one fold a super-block in double, no correction;
`AIL_LLM_Q6SB=0` turns both off. On a 1.5B Q3_K_S file (cloud x86-64, 4 threads, `--act 8`,
450-token prompt, 2026-12-13) the prompt goes from 69 to 119 tok/s and decode from 24.8 to
32.3 (llama.cpp `--repack 0`: 214 and 21.7). The next-token KL from the exact mode over the
`tools/modecheck.py` prompts goes from 0.0010 (max 0.0018) to 0.0126 (max 0.0356); all 12
outputs stay identical for 8 tokens.

Q8_0, Q4_0, Q5_0, MXFP4, IQ4_NL, Q4_K, Q5_K and Q6_K products (dense and experts) fold in
single precision in this mode, as llama.cpp's CPU products do: AIL's `rows_q8_0_s` and its kin
(type.bytes.98) add `acc = fma(d, fma(sx, v, cx), acc)` a block (Q6_K a group of 16), Q4_K
and Q5_K `acc = fma(sx, fma(d, f32(sumi), -f32(dmin * summs)), acc)` a super-block, each
rounded once to `f32`, the integer sums unchanged (Q6_K at one scale a super-block and
`--q6 fast` keep their own kernels). Qwen2.5 0.5B Q4_K_M, 144 tokens: 130 → 152 tok/s on 1
thread, 413 → 460 on 4 (llama.cpp 81 and 303); mean KL to the exact mode 0.0046 → 0.0026. A token alone, in a block and on every machine still gives the
same bits. `AIL_LLM_Q8F=0` keeps the fold in doubles (the numbers before 2026-12-18); a prefix
file records which. Cloud x86-64, prompt of 72 tokens, double fold to single fold: Qwen2.5
0.5B Q8_0 110 → 134 tok/s on 1 thread and 317 → 345 on 4 (llama.cpp `--repack 0`: 92 and
328); its Q5_0 file 101 → 121 and 320 → 366 (llama.cpp 69 and 257). The logits stay as close
to the default mode's (mean distance 0.0496 → 0.0471 on the Q8_0 file).

Models with large activation outliers drift further from the exact mode on K-quant files; most
of it comes from rounding the inputs to 8 bits, not from the fold. GPT-2 124M, KL of `--act 8` to the
exact mode after six prompts (top-1 the same on all six; 2026-12-19, cloud x86-64): Q8_0 0.027 with
the double fold, 0.029 with the single fold, 0.028 with GELU in `f32` too (`AIL_LLM_ACT32`);
Q4_K_M 0.264, 0.282 and 0.293.

## 16-bit activations, an opt-in mode (`--act 16`)

`--act 16` rounds each group of 64 inputs of a 4-bit layer to a 16-bit integer by its
largest magnitude (at most 32,639), kept as two base-256 digit planes; the two planes'
sums are joined as `s0 + 256 * s1` and folded with the default's terms and order. A
product is two one-lane calls of `block_u4i8` and the fold in AIL; `AIL_LLM_ACT16=kernel`
runs it as `rows_u4i8`'s three-plane form with a zero third plane instead (the same
numbers, as fast as the default). Passes of several tokens use the default's
three-plane kernel with the zero plane, so drafts keep the same tokens; a prompt is fed
in passes (the block form has no 16-bit path), and the head is not the certified pick.
Inside the mode everything holds as for `--act 8` (same bits on every machine, a token
alone equals a token in a pass, a prefix or memo file records the mode).

`tools/modecheck.py MODEL_DIR 96 -- --act 16` on the real 1.5B 4-bit model (x86 cloud, 4
cores): 12 of 12 outputs identical to the default's (1,052 of 1,052 tokens), logits at
most 0.005 apart (`--act 8` in the same run: 6 of 12, 724 of 1,052, 0.26 to 0.40, KL up to
0.002), decode 7.87 to 8.75 tok/s (`--act 8` 8.01 to 11.82). Not measured on the Mac.

## llama.cpp's rounding, an opt-in mode (`--act llama`)

`--act llama` (GGUF files, on the CPU) gives each product the input llama.cpp's CPU product
sees: ggml rounds the activations to the weights' `vec_dot_type` before it multiplies,
Q8_K blocks of 256 (the largest magnitude to 127, a single-precision scale) for Q2_K to
Q6_K, IQ4_XS, TQ1_0 and TQ2_0, Q8_0 blocks of 32 (a half-precision scale) for Q4_0, Q4_1,
Q5_0, Q5_1, Q8_0, IQ4_NL and MXFP4, half or bfloat16 values for F16 and BF16 weights, F32
as it is (`llama_input`, src/llm/llround.ail, the rounding `embed` uses). The products on
those inputs stay exact. It is for comparing with llama.cpp where its tokens leave the
reference's because of that rounding: on Baichuan 2 and XVERSE 7B Q2_K it gives llama.cpp's
tokens up to llama.cpp's own near ties ([ARCHITECTURES.md](ARCHITECTURES.md), Decoders). It does not take llama.cpp's other
roundings (the half-precision query of its flash attention, single precision elsewhere) or
its order of sums, so where llama.cpp's own CPU paths part (repacked weights or not) this
mode may part too. MLX models and the GPU options keep their inputs as they are.
`tools/check.sh` does not cover this mode.

## Fast Q6_K products, an opt-in mode (`--q6 fast`)

`--act 8 --q6 fast` (also for `serve`, `batch` and `kernels`) runs one token's Q6_K
products of a GGUF file on the CPU on AIL's `rows_q6_k_fast` (its spec rule
type.bytes.55, its ADR 1463) instead of the exact `rows_q6_k`. In a Q4_K_M file those are
`ffn_down`, `attn_v` and the head, the largest share of a decode token. Every other
product is as `--act 8` has it. The kernel takes a token's inputs at one `i8` scale for
each super-block of 256: the largest magnitude over 127, each input rounded as `--act 8`
rounds, with no correction term. Each product's input is packed once and shared by the
Q6_K products that read it. Without `--act 8`, on an MLX model, on a file with no Q6_K
matrices, or with `--gpu-layers` or `--gpu-token`, the mode prints one line on standard
error and is ignored.

The mode has its own numbers. The kernel's order and precision of the sum are its own, so
results may differ between targets (ARM64, x86-64 with VNNI, the AIL definition elsewhere)
and from `--act 8`. A prefix or memo file records the mode. The kernel takes one token,
so a pass of several tokens (a draft, shared streams in `serve` and `batch`, work ahead,
a prompt's last few tokens) runs them one at a time, and each token gets the numbers of
a step alone. Drafts would then save nothing, so they are off: no lookup, no `--draft`,
no helper. This keeps "drafts never change output" true. Prompt blocks keep the `--act
8` path, so a prompt fed as a block and the same tokens fed one at a time (`--stepwise`)
may differ in the last bits.

The kernel alone, from ADR 1463 (M2, one token, `rows_q6_k` against `rows_q6_k_fast`;
"par" is jobs of 256 rows):

| Q6_K product | one thread | par | largest difference, of the largest output |
|---|---|---|---|
| down, 1,536 x 8,960 | 702 -> 430 us | 265 -> 176 us | 1.9e-7 |
| head, 151,936 x 1,536 | 12.6 -> 7.7 ms | 3,150 -> 2,940 us | 1.2e-7 |

The head in "par" is bound by memory bandwidth; down gains 1.5x.

Whole tokens (M2, 2026-12-04, AIL eae20bf9b, 1.5B Q4_K_M, `--act 8`): `kernels` gives a
token in 27.4 ms against 29.1 (down 276 to 183 us a layer, the head 3.8 to 3.2 ms,
packing 2 to 1 ms); `--chat -n 128` decodes at 36.1 to 36.2 tok/s against 34.3 with
`--no-lookup` (74-token prompt) and 31.8 against 30.1 (696 tokens), prompts level. The
greedy tokens follow `--act 8` for 115 of 192 and 549 of 665 tokens of the check and chat
prompts (7 of 14 prompts identical, the top token the same at every compared position).
Since drafts are off, `--act 8` with its drafts can still be faster on text that repeats.

`./run.sh q6check MODEL.gguf [-n N]` is the acceptance test. It checks that the mode is
on. It then decodes the check prompts and the modecheck prompts (`--chat`) greedily with
`--act 8` and with `--act 8 --q6 fast`, and for each prompt reports whether the tokens
are identical, the first differing position, the largest logit difference after the
prompt and whether top-1 agrees, then both modes' median prompt and decode speeds.
Finally, inside the mode, it checks that lookup and a half-wrong `--draft` give the
tokens of `--no-lookup`.

## Scoring a text (`perplexity`)

```sh
ail-llm perplexity MODEL_DIR|FILE.gguf TEXT_FILE [-c N] [--chunks N] [--act 8|16|exact] [--q6 fast]
    [--kv f16|f64|i8] [--stepwise] [--kl-divergence-base FILE [--kl-divergence]]
```

How well a model predicts a text, counted as llama.cpp's `llama-perplexity` counts it: the text is cut into chunks of
`-c` tokens (512), each read from an empty cache with its first token replaced by BOS where the model has one, and every
token of a chunk's second half is scored. `--chunks N` stops after N chunks. One line a chunk gives the running
perplexity. Lower is better, and numbers compare only between runs over the same text, `-c` and tokenizer.

`--kl-divergence-base FILE` also writes the log-probabilities of every scored position to FILE, and with
`--kl-divergence` the run is compared with such a file instead: the text comes from the file, and the report gives the mean
divergence from it, its largest values, and how often both runs' likeliest token is the same. FILE is in llama.cpp's
format, so either program reads the other's. It holds two bytes a vocabulary entry a scored position: about 77 MB a
chunk of 512 with 150,000 tokens of vocabulary.

To see what a file and a mode cost, write FILE once from the full-precision model, then compare each:

```sh
ail-llm perplexity f16.gguf wiki.txt --chunks 8 --kl-divergence-base f16.kl
ail-llm perplexity q4.gguf --kl-divergence-base f16.kl --kl-divergence --act 8
```

`--stepwise` reads the text a token at a time, as decoding does; `--q6 fast` always does, since only one-token steps use
that mode. The numbers of every mode, beside llama.cpp's: [QUALITY.md](QUALITY.md).

## Task shape knobs (timing only, same bits)

`AIL_LLM_TASKS=N` sets the rows a task of each product's parallel loop takes (`0`: 128),
`AIL_LLM_TASKS=w` one contiguous run of rows a worker of the pool (two a worker from 8
threads, where a late run would hold the rest: 12-thread decode +3-4%; `wN` exactly N runs), and `AIL_LLM_FUSE=1`
runs a one-token step's gate, up, SwiGLU and the packing of down's input as one parallel
region (needs `w` or 512: with 128-row tasks it is slower); passes of several tokens
always do (`mlp_k`, 128 rows of gate and of up a task). Where AIL's fused kernels run
(`bytes.rows_fused()`: every x86-64, AVX-VNNI or AVX2 (AIL #2370), ARM64 with `sdot`; `AIL_ROWS4=0` turns them
off) `w` and the fused region are the default (`AIL_LLM_TASKS=0`, `AIL_LLM_FUSE=0` turn
them off), else 128-row tasks and no fused region. `AIL_LLM_FUSE_PARTS=1` packs down's
input in the region's tasks (measured level). A mixture's token
keeps its experts' products in reused buffers (`AIL_LLM_MOE_STEP=0` makes lists of them, the
same numbers). A CPU run on a machine
whose cores are all alike keeps AIL's workers awake with its parallel loops
while it decodes (`task.hold`; the prompt is read without), with one run of rows a worker: BLOOM 560M and GPT-2 decode +2 to 6% from 4
threads, six larger models level (5900X, Windows). `AIL_LLM_HOLD=0` turns it off, `AIL_LLM_HOLD=1` on where some
cores are slower. With the workers held, one token's
attention goes to the pool from 24 positions, else from 128 (`AIL_LLM_ATT_PAR=N`). Gemma 4's token
runs its MLP as one region too (`AIL_LLM_G4_STEP=0` keeps the separate stages), and in the
8-bit mode its two small matrices a layer are read as bf16, the same numbers in half the
bytes (`AIL_LLM_G4_BF16=0` keeps the file's f32). `AIL_LLM_FEED=passes|blocks|N` and
`AIL_LLM_PASS=k` set how a prompt is fed (timing only: runs in passes of up to `k`
tokens, in blocks, or passes for runs of up to N tokens). Two or three tokens of IQ4_NL
and IQ4_XS (two of Q5_0) go one at a time (`AIL_LLM_FEW=N` for up to `N`, Q8_0 and Q4_0 too, 0 for one call; timing only). `AIL_LLM_REC_PASS=N` sets the
long runs of a recurrent model's prompt (State-space models below; default 256, 0 turns them
off). A dense model whose prompts do not go in blocks (q/k norms, post norms, GELU,
windows, LayerNorm, biases: Qwen3, Gemma 2 and 3, OLMo 2, Granite, EXAONE 4, Phi, StableLM,
StarCoder 2, GPT-2, BLOOM...) feeds them in passes of up to 256 tokens (`DENSE_PASS`,
128 for Q4_1 and Q5_1, whose passes hold more; `AIL_LLM_WIDE=N`, 0 for passes of `steps_max`), each pass's products reading every matrix
once for its tokens: the same bits, prompts 1.2 to 1.9 times faster with `--act 8` (cloud
x86, 4 threads, 425 tokens). `AIL_LLM_TIME_PROMPT=1`
prints where the time of a GGUF prompt's blocks went, by stage, and of its passes (`passes:`,
the stages of `PASS_STAGES`, `experts` a mixture's MLPs). A GGUF prompt block runs
the work between its products on the pool too (gathering each run of 16 tokens' inputs for
packing, norms, adds, the q/k/v biases, rotations, row and column swaps), and in the 8-bit mode its gate/up
tasks hand their SwiGLU to down's packing token-major, with no feature-major copy between
them; `AIL_LLM_PF_PAR=0` keeps the serial forms. Row tasks of a block's products shrink
from 128 rows down to 32 so that a 1536-row matrix gives every thread a task, and to a
count near whole rounds of the pool (16 tasks of 96 rows on 8 threads, not 12 of 128)
(`AIL_LLM_PF_ROWS=0` keeps 128). Where the pool's chunks of one-group gate/up tasks would
leave a thread more work than it needs (IQ4_XS on 8 threads: 35 tasks run as 18 chunks of
two), the tasks are at most 4 a thread, the larger first, each taking its rows a group of
down's inputs at a time; elsewhere a task is a group, as before. `AIL_LLM_FFN_SPLIT=apart`
packs down's input apart instead, for timing. BitNet (TQ2_0, and TQ1_0 as TQ2_0) takes this path too: its norm before `o` runs on each run's tokens as they are packed, and down's input, normed a token at a time, is packed apart. In the 8-bit mode a GGUF block keeps its activations token-major in
one list (`src/llm/pfglue.ail`): each norm packs as it scales, the products write their rows
straight into the block with the bias or the residual added, the gate/up tasks pack down's
input themselves, new half-precision KV blocks are built on the pool, and the collector may
allocate 128 MB between collections while the prompt's blocks run (`AIL_LLM_PF_GC_MB=N`, 0
leaves it automatic; peak memory about 110 MB higher). For recurrent models that take long prompt
runs (Qwen3.5) only a run of more than 32 tokens leaves the goal automatic; between prompts it is 64 MB
(`AIL_LLM_GC_GOAL_MB=N` sets one goal for both). `AIL_LLM_CPU_GLUE=0` keeps the
feature-major path and the collector as it is; `AIL_LLM_GLUE_PARTS=N` sets the parts a run of 16
tokens is packed in. The token-major passes of models that don't take the block (hybrids such as Granite 4.0 H,
Falcon-H1, Qwen3.5 and LFM2, and their dense layers) run a gated SiLU MLP on the same gate/up tasks:
SwiGLU packed for down in the tasks, no list a token for gate, up or SwiGLU (Granite 4.0 H 350M,
450 tokens, cloud x86: +4-7% at 1 and 4 threads); `AIL_LLM_GLU_RUNS=0` keeps the lists (same numbers). With 8 or more threads such a block takes 512 tokens instead of 128 (its per-run
regions and product tasks then have work for every thread; peak memory about 40 MB higher on a 1B-1.5B
file); `AIL_LLM_CHUNK=N` sets a block's tokens for timing. The numbers are the same either way (timing only). A block's attention on the
half-precision cache runs in tiles, a task being one KV head and 4 query tokens (all its query heads),
so each block of 16 keys and values is read once for the tile's rows and the blocks past a tile's
tokens are skipped; the numbers are the token tasks' bit for bit (`AIL_LLM_CPU_FLASH=0` keeps a task
a token, `AIL_LLM_CPU_FLASH_QB=N` sets the tokens of a tile). Measured on 4 cloud threads, a
4,573-token prompt's attention 56.7 s by tokens and 53.2 s in tiles; one layer of 256 tokens on one
thread 13 to 23% less. `build/ail-llm pfatt MODEL --att N [--at T] [REPS]` times one layer's attention
of a block of T tokens (default 256) ending at position N by tokens and in tiles of 1 to 32, and checks
the bits. The CPU attention on a half-precision cache runs in single precision in the 8-bit mode
(`--act 8`, whose numbers already part from the exact path's); otherwise exactly for a query that
attends to up to 2,048 positions and in single precision past that (`AIL_LLM_CPU_ATT_FROM=N` moves
the line, 0 keeps every query exact). Each token's mode follows its own position, so a token gets the
same bits alone, in a draft pass, in a prompt block or after a prefix file.
`AIL_LLM_CPU_ATT=f32` picks single precision and `AIL_LLM_CPU_ATT=exact` the exact path everywhere, in either mode.
`AIL_LLM_KV_T=1` (experimental, off by default) keeps a single-precision half cache in the layout of AIL's
`attend_f16_t` (type.bytes.99): keys by feature, values by position, so no call transposes keys. The bits
are the same, and so are the prefix files. It needs single precision with no window chunks, ALiBi, sinks,
8-bit cache or GPU forms, and it turns the chunked split of long attention (`AIL_LLM_ATT_SPLIT`) off.
Measured on cloud x86-64 it is level with the default (Qwen2.5 3B, 18,149 tokens, 4 threads).
The half cache keeps a layer's keys head by head inside each block of 16 positions when the model has four or more
key heads and runs on the CPU, so a head reads one run of memory instead of 16 short ones; `AIL_LLM_KV_HEAD=0` keeps
them position by position. Where a block's keys and values together fit AIL's heap better than apart (256 numbers a
position, as in Qwen 2.5 1.5B and Gemma 3 1B), they share one piece of memory, whatever the number of key heads:
16,960 bytes instead of 20,480. The numbers and the prefix files are the same.
Single precision is
(AIL's `attend_f16`, type.bytes.65: scores with fused multiply-adds, an online softmax with a fixed
`exp`, assembled for AVX2/FMA and NEON with the same bits): a prompt block's tiles (16 tokens) and one
token give the same bits as each other, inside the mode, but not the default path's (outputs within
about 5e-6 relative; greedy tokens may part where two are close). Attention sinks (gpt-oss) take their
share after each head: `attend_f16` also gives a row's largest score and sum. ALiBi keeps the default path. Measured on 4 cloud threads, `--act 8`: 993 tokens
71.6 to 88.8 tok/s, 4,452 tokens 49.2 to 80.3 tok/s (processor time 290 s to 181 s; attention 41.3 s to
9.2 s); 2026-12-13, 1.5B Q4_K_M `--act 8` on 4 cloud threads, single precision as the 8-bit default:
2,042 tokens 81 to 111 tok/s, 4,086 tokens 57 to 80 (decode at that length 14.6 to 18.8), the same greedy
tokens. `./run.sh attbench MODEL [ROUNDS]` (`.\run.ps1 attbench` on Windows) times both modes at about
1,000 and 4,500 tokens of this repository's sources, alternating, and compares the greedy tokens. `./run.sh shape MODEL_DIR
[--variants "t128 tw tw+fuse a8+tw+fuse a16l ..."] [ROUNDS] [REPS]` times whole tokens of
each variant alternated in one process, with processor time and context switches a token,
and checks the logits are the same. Measurements: docs/IDEAS-m2.md, section 10.

A decode step's attention from 128 positions runs as tasks of a few query heads of one KV
head (each key and value row read once for them all). The size is picked from the pool:
the fewest rounds of the most heads (`step_heads`), so 4 threads take 3 heads a task on a
1.5B (12 heads, 2 KV heads) and 12 threads one. `AIL_LLM_STEP_HEADS=N` sets it.
`./run.sh stages MODEL_DIR --att N` times one layer's attention over N positions with each
size on the pool and checks they give the same bits. 1.5B Q4_K_M, 4 cloud x86 threads, a
layer: 1,024 positions 221 us by one head a task, 171 by three; 32,768 positions 7,023 and
5,772 us. Decode `--act 8` after a 4,520-token prompt: 11.7-12.4 tok/s by one head, 13.0
by three; after 19,025 tokens 4.35-4.52 and 5.43-5.46; the same logits.

## GGUF files

A model can be one GGUF file in place of a model directory, in every command:

```sh
./run.sh FILE.gguf "Write hello world in AIL" --chat
./run.sh serve FILE.gguf
./run.sh join FIRST.gguf OUT.gguf  # one file from a model split into parts (NAME-00001-of-00005.gguf)
./run.sh join MLX_MODEL_DIR         # an MLX directory's model-0000N-of-0000M.safetensors as one model.safetensors in it
./run.sh gguf FILE.gguf            # print the metadata and the tensors by type
./run.sh align MODEL_DIR [OUT_DIR] # MLX directory: lay the weight file out so the GPU maps it with no copy (below)
tools/check.sh FILE.gguf           # greedy tokens against the NumPy reference (tools/ref/gguf_ref.py)
CHECK_EXTRA="--gpu-moe exact" python3 tools/check.py FILE.gguf   # the same with flags added to every generation
```

A file whose parts do not fit each other or its settings is refused as it loads, with the name of the part
(`layer 1's ffn_down: 512 rows of 384, expected 256 of 384`), before anything is computed (src/llm/fit.ail).
`python3 tools/fuzz/files.py BIN` damages small valid files at random and reports every load that ends in
anything but an answer or such a message (`--base FILE.gguf...` starts from files of your own, `--kept` runs
the smallest input of each thing it found); `python3 tools/fuzz/server.py BIN` sends a server malformed
requests, stalled connections, long answers left unread and requests written to hurt.

A model that comes in parts (llama.cpp's `gguf-split`) opens by the path of any of them: the others must
lie beside it under their own names. The parts are mapped as one view; on Windows they are read into memory
instead, so join them there. `join` takes the path of the first part and writes OUT.gguf, which must not exist;
it needs room on the disk for a second copy, and the parts can go afterwards.

`--shard FILE,...` (or `--ple FILE,...`, the same option as in llama.cpp, any number of times) adds files
from anywhere to the model, in every command: their tensors join the model's. A file whose only tensor is the table of
per-layer embeddings (`per_layer_token_embd.weight`: Gemma 4's and Gemma 3n's `-PLE` files) takes the place of the
model's own table, and the part of a split model that holds the table may then be missing. A tensor
that is in two files otherwise is an error.

The file is mapped, and its pages come in as the first prompt touches them. On Linux and Windows a file
that is not in memory yet is also read from start to end, by a task beside the load and the prompt, up to
three quarters of the free memory (Windows: 80% of the memory), so a first prompt waits less for the disk
(issue 347): not with a GPU option, nor on macOS, where the system reads the whole file when asked.
`AIL_LLM_AHEAD=0` never does it, `1` always; `AIL_LLM_AHEAD_LOG=1` prints how long it took. On Linux, a file on a
network or host-shared mount (9P, which includes a Windows drive such as `/mnt/e` under WSL2, NFS, SMB,
sshfs, rclone) is read into memory at load instead, with a line on stderr saying so: there each page
of a mapping is a round trip of its own and is not kept between runs, which made prompts 2 to 3
times slower (issue 424). The same numbers either way. A file over three quarters of the available
memory is still mapped. `AIL_LLM_READ=1` always reads, `AIL_LLM_READ=0` always maps.

A model file larger than the free memory (on Linux; `MemAvailable`, or less under a container's memory limit) still
runs, slower: each token reads part of it from the disk. As many layers as fit are held in memory (locked, or as a copy
where the system refuses that), the others are read ahead of their turn and leave memory after it, and held layers are
given back as a long text needs the room. The numbers are the same. A mixture of experts is left to the system, which
keeps the experts in use by itself. `AIL_LLM_KEEP=0` holds nothing, `AIL_LLM_KEEP=N` holds up to N MB whatever is free.
On macOS, which does not say how much was read from the disk, layers are held once two passes in a row found parts of the
model gone from memory. On Windows nothing can be held.

The config, the tokenizer and the chat template come from the file's metadata, and the
weights are read in place from the mapped file. What is there:

- **Q4_0 and Q8_0** matrices, on AIL's `sums_q4_0` and `sums_q8_0` kernels. The inputs
  are the same exact integers as for an MLX file (three planes of base-256 digits, one
  kernel call a plane and row), so the default path is exact and `--act 8` is one call.
- **Q4_K, Q5_K and Q2_K** matrices, on AIL's `sums_q4_k`, `sums_q5_k` and `sums_q2_k`:
  each gives two sums a super-block (the scaled dot and the scaled minimums), so the 256
  inputs of a super-block share one scale and one fold serves the three formats.
- **Q6_K and Q3_K** matrices, on AIL's `sums_q6_k` and `sums_q3_k`: 16 sums a super-block,
  one per group of 16 weights, so the inputs are packed in groups of 16 and each group's
  scale (an `i8`, or six bits of Q3_K's 12 packed scale bytes) is applied here. With these,
  the common `Q4_K_M`, `Q5_K_M`, `Q3_K_M` and `Q2_K` files run, read in place.
- One token's **Q4_K, Q5_K and Q6_K** rows go through AIL's fused `rows_q4_k`, `rows_q5_k`
  and `rows_q6_k` (the sums and the fold in one call, four rows a kernel; three raw digit
  planes or one `--act 8` plane) on every x86-64 (AVX-VNNI, else AVX2: AIL ADR 1542) and
  ARM64 (`sdot`); `AIL_ROWS4=0` turns them off. The terms and their order are the loop's, so
  the bits are the same either way. Prompt blocks and passes of several tokens go through the
  same calls with the tokens in lanes (the fold in token lanes): Q6_K in both modes, and
  Q4_K and Q5_K with `--act 8`. One token's Q8_0 and Q4_0 rows with `--act 8` go through
  `rows_q8_0` and `rows_q4_0` (the block sums and the fold in one call, four rows a kernel; same
  bits). Q4_0 on the cloud box (4 x86 cores), 1.5B: 11.3 -> 31-32 tok/s (llama.cpp 35.6), at one
  thread 4.4 -> 10.4-10.8 (10.5). Several tokens' Q8_0 and Q4_0 rows with `--act 8` (prompts,
  drafts) take the same calls with the tokens in lanes (AIL reads the blocks in place, the sums and
  the fold in one pass; same bits): Q4_0 128-token prompt on the cloud box 15 -> 69-77 tok/s with
  AVX-VNNI, 38 with AVX2 only (llama.cpp pp128 275); Q8_0 15 -> 71 (298).
  Exact-mode Q4_K blocks keep the block kernels.
  On ARM64 the Q4_K block sums of a prompt block use AIL's two-row `sdot` kernel;
  `AIL_Q4K_MM=1` takes the `smmla` form where the CPU has it (M2 and later), and
  `AIL_CPU_GEMM=0` the previous kernel. The integers are the same, so the bits are.
- **F32** norms and biases.
- The architecture `qwen2` (the decoder this program runs).

A prompt goes through the layers in blocks of tokens, as for an MLX directory: AIL's
`block_q4_0`, `block_q8_0`, `block_q4_k`, `block_q6_k`, `block_q5_k`, `block_q3_k` and
`block_q2_k` take 16 lanes, so one pass over a few rows carries five tokens of three digit
planes each, or 16 tokens with `--act 8`. A token gives the same bits in a block as alone
(`--stepwise`). Decoding stays on the one-row kernels: the block form measured slower there
on weights that are not in cache.

F16 and BF16 matrices run by dequantized rows (slower than the kernels); Q4_1 and Q5_1 matrices run on the Q4_0 and
Q5_0 kernels from a copy made at load, plus a table of each block's offset (`AIL_LLM_Q41=rows`: dequantized rows); with
`--act 8` they run in place on AIL's `rows_q4_1` and `rows_q5_1`, and a run that starts in that mode makes no copy (a 1.5B
Q4_1 file: load 2.4 s to 10 ms, peak memory 1.18-1.33 GB to 0.98-1.0; Q5_1 1.48-1.52 to 1.17). An exact-mode product on
such a run (a later `--act` change) takes the dequantized rows. Q5_0,
IQ4_NL, IQ4_XS and MXFP4 matrices and experts with `--act 8` (and IQ4_XS and MXFP4 in exact mode) run in place on AIL's row calls (`rows_q5_0`,
`rows_iq4_nl`, `rows_iq4_xs`, `rows_mxfp4`: `qmoe_rows`), one token alone or a pass's tokens
in the lanes of one call (kksimp/ail 2587: the rows rewritten as Q8_0 blocks in scratch and
summed by the Q8_0 lanes kernels), the same floats either way. In exact mode (and with `AIL_LLM_WIDEN=1`) Q5_0
and IQ4_NL matrices are widened to Q8_0 at load instead, value for value (an IQ4_NL nibble indexes
`kvalues_iq4nl`, whose values are whole numbers, so a Q8_0 block of the same scale holds it
exactly): AIL's three-plane Q8_0 one-token kernel decodes about twice as fast as the in-place
rows (cloud x86, 4 threads, 1.5B Q5_0: 16 against 7.4 tok/s), and the GPU options' kernels lack
those formats. `AIL_LLM_WIDEN=0` keeps them in place in exact mode too (less memory). Widening copies the whole
file into memory, so it is done only when the matrices to widen hold at least a sixteenth of
the tensor bytes. The other
I-quants (IQ1 to IQ3) and the ternary TQ1_0 and TQ2_0 run as they are stored. A type this build
doesn't know is refused at load with the tensor's name and type; `tokenize`, `template` and
`gguf` still read such a file.

On the 4-core x86 cloud box (2026-12-12, AIL 418e40c5, nothing else running), Qwen2.5 1.5B
Instruct quantized from its F16 file by `llama-quantize` (no importance matrix; the head is
the tied Q6_K embedding except in the Q8_0 file), a 60-token prompt and 64 tokens, two runs
each; llama.cpp CPU is `llama-bench -t 4 -p 128 -n 64` of the same file (build a48159c):

| file | decode, exact | decode, `--act 8` | llama.cpp decode | prompt, `--act 8` | llama.cpp prompt | peak memory (llama.cpp file size) |
|---|---|---|---|---|---|---|
| Q8_0 | 5.8-6.3 tok/s | 17.3-24.2 tok/s | 28.1 tok/s | 48-65 tok/s | 324 tok/s | 1.75-1.80 GB (1.89) |
| Q5_K_M | 12.5-13.0 tok/s | 22.9-24.0 tok/s | 17.1 tok/s | 37 tok/s | 232 tok/s | 1.18 GB (1.29) |
| Q5_0 | 6.6-7.5 tok/s | 22.6-25.2 tok/s | 17.5 tok/s | 41 tok/s | 78 tok/s | 1.17-1.24 GB (1.26) |
| Q4_K_M | 10.1-12.1 tok/s | 23.4-24.2 tok/s | 23.3 tok/s | 51-57 tok/s | 278 tok/s | 1.04 GB (1.12) |
| IQ4_NL | 6.1-6.9 tok/s | 22.5-29.2 tok/s | 21.9 tok/s | 39 tok/s | 147 tok/s | 1.02-1.09 GB (1.07) |
| IQ4_XS | 6.5-7.2 tok/s | 19.7-22.4 tok/s | 21.0 tok/s | 40-41 tok/s | 296 tok/s | 0.98-1.05 GB (1.03) |
| Q3_K_M | 9.4-10.0 tok/s | 16.7-24.8 tok/s | 24.0 tok/s | 35-40 tok/s | 258 tok/s | 0.96-0.97 GB (0.92) |
| Q2_K | 8.2-8.8 tok/s | 21.5-27.5 tok/s | 25.7 tok/s | 40-45 tok/s | 172 tok/s | 0.83-0.88 GB (0.75) |

The Q8_0, Q3_K_M and Q2_K rows were measured with AIL's fused Q3_K/Q2_K and Q8_0 changes
(kksimp/ail 2578 and 2582); the ranges are two quiet runs on a shared cloud host.

The Q5_0, IQ4_NL and IQ4_XS rows were measured with AIL's Q5_0/IQ4 changes (kksimp/ail
2587 on 2585, and 2591: one token fused in the Q8_0 kernel); IQ4_XS runs on its own rows,
not the Q8_0 copy of iq2q8.ail (as fast, 1.04 GB instead of 3.3); with `AIL_LLM_WIDEN=1` Q5_0 and IQ4_NL run as the widened Q8_0 at the old rows'
speed and memory.

`tools/check.sh` gives "all match" for the Q4_0, Q4_K_M, Q8_0, Q5_K_M, Q3_K_M, Q2_K and IQ4_XS files: every greedy token equals the NumPy
reference's, which dequantizes each tensor as its format defines it. The reference keeps
each matrix dequantized to float32 under `build/refcache`; `REF_CACHE=0` keeps them in
memory instead, and `REF_CACHE=lazy` keeps none and dequantizes the rows again at every
product (slow, little memory and disk, for files whose float32 copy fits neither).

### RWKV: a recurrent state in place of the KV cache

`rwkv6` (Finch), `rwkv7` (Goose), `arwkv7` (RWKV 7's time mix in a Qwen 2 model) and
`rwkv6qwen2` (QRWKV 6: RWKV 6's time mix in a Qwen 2 model, with ggml's gated linear attention
in place of the wkv, a sigmoid gate and grouped key and value heads) run from their GGUF files
(`src/llm/rwkv.ail`, llama.cpp's `rwkv6-base.cpp`, `rwkv7-base.cpp`, `rwkv6qwen2.cpp` and
ggml's `rwkv_wkv6`, `rwkv_wkv7` and `gated_linear_attn`). A layer keeps the last token's
normed inputs (the token shift) and a matrix of `head_size * head_size` numbers a head (the
wkv state), in `f64`, in place of keys and values: memory does not grow with the context.
The state after a token needs the state before it, so a prompt pass takes its tokens
through each layer together (each matrix read once for all of them) but runs the wkv
recurrence token by token, and drafts are off. `--kv` changes nothing for these files,
`--act 8` reaches the output head and RWKV's own matrices; `--gpu-layers exact` puts the wkv
on the GPU (above), the products stay on the CPU.

The cache keeps the state after each of its last 8 positions, and after every 256th
position (a checkpoint). Going back within the last 8 is exact (a request that repeats
the last prompt token); further back, as for a prefix `serve` reuses, it goes back to the
last checkpoint before that point and feeds the prompt again from there (from the first
token when there is none), which gives the same tokens. Prefix files hold these states and
checkpoints (format 2, above). Not yet for RWKV: `--gate` and `--helper`.
The reference is `tools/ref/rwkv_ref.py`, which `gguf_ref.py` runs for these architectures.

## Mixtures of experts on the CPU

A token's experts (`src/llm/moe.ail`) run as one parallel loop over the picked experts' gate and
up rows and one over their down rows. A pass of several tokens (a prompt, drafts) is grouped by
expert first: each expert that any token picked runs once for its tokens, in chunks of
`steps_max` (16 with `--act 8`, else 5), so its weights are read once a chunk rather than once
a token, and its gate, up, activation and down are one task of a parallel loop over the experts
(`moe_tokens`). Each token's rows are the numbers of its step alone and its experts' outputs are
summed in its own order, so the bits are those of feeding the tokens one at a time
(`AIL_LLM_MOE_BATCH=0` runs each token alone, for comparing). Where every layer is attention
and an MLP whose experts take this path (GGUF or dequantized-row experts, no `--accel`,
`--q6 fast`, `--gpu-moe` or recurrent layers), a prompt goes in passes of up to 128 tokens (256 with `--act 8`,
`AIL_LLM_MOE_PASS=N` for timing); the dense products still take `steps_max` tokens at a time.
`--act 8` applies to the experts too (before 2026-12-12 it reached only the dense matrices), so
it moves a mixture's output as it moves a dense model's: on the OLMoE Q4_K_M file below, two of
`tools/check.py`'s three prompts kept the reference's tokens with `--act 8` and one left them at
the fourth token. The default mode is unchanged (all match).

Q5_0 and MXFP4 experts are rows of 32-weight blocks, each a small integer times the block's
scale, so a row is AIL's exact block sums against the packed inputs (`sums_q5_0`,
`sums_mxfp4`: type.bytes.61, assembled for one token on x86-64 and ARM64) folded with the
scales (`qmoe_rows`): with one plane (`--act 8`) the fused `rows_q5_0` and `rows_mxfp4`, with
three planes the sums of each plane and the fold in AIL, the terms of the kernels' contract.
Their several-token form runs AIL's definitions, so a pass's tokens take these one at a time.

Ternary TQ2_0 matrices and experts (BitNet b1.58, Maple) run in place on AIL's `rows_tq2_0`
and `sums_tq2_0` (type.bytes.75): a block's sum is the exact `sum((q - 1) * x)` of its 2-bit
codes against the packed inputs, folded with its half `d` as `qmoe_rows` folds Q5_0's, 66 bytes
a 256 weights, nothing widened, the file mapped as it is. Several tokens, and the exact mode's
three planes, are lanes of one call (AIL's lanes kernel decodes a block's codes once for them all).
On the cloud box (4 x86 cores) against the widening, prompt and decode in tokens/s: BitNet b1.58
2B `--act 8` 7.3 -> 15.7 and 4.3 -> 9.4-11.0, exact 6.4-6.8 -> 6.8-7.5 and 3.2-4.3 -> 4.5-5.3,
load 10.7 s -> 0.02 s; OLMoE requantized to TQ2_0 `--act 8` 26.5 -> 37.4 and 11.4 -> 25.9, exact
14.7 -> 16.1-18.5 and 6.2 -> 8.9-10.4; Maple's preview decodes at 24 tokens/s. The logits differ
from the widened forms' by float rounding only (the same sums, scaled in another order).
`AIL_LLM_TQ2=widen` widens them at load as before (Q4_0, experts Q2_K), for the GPU options,
whose kernels take only the widened forms.

TQ1_0 matrices and experts (five base-3 digits a byte, 54 bytes a 256) are rewritten at load as
TQ2_0, value for value (`tq1_as_tq2`: each digit becomes its 2-bit code, the block's `d` kept), 66
bytes a 256 where the Q4_0 they used to widen to took 144, and then run in place as above. BitNet
b1.58 2B requantized to TQ1_0, on the cloud box (4 x86 cores), prompt and decode in tokens/s
against the Q4_0 widening: `--act 8` 9.1-9.8 -> 20.3-20.6 and 6.1-6.2 -> 18.0-19.2, exact 6.2-7.0
-> 8.2-8.6 and 3.5-3.9 -> 6.1, peak memory 3.85 -> 2.48 GB; llama.cpp on the same box: pp64 36,
tg48 20.5. `tools/check.sh` all match; the tokens equal llama.cpp's.

PTQ1_0 matrices (28 bytes for 128 weights, a scale each) are rewritten value for value as TQ2_H,
a form only for memory: 2-bit codes and the same scale, 34 bytes for the 28 (`src/llm/tq2h.ail`),
so that a 27B file of 6 GB takes about 7. So are PQ2_0 ones (34 bytes, also a 2-bit code a weight),
which only PrismML's fork of llama.cpp has (its Ternary Bonsai files). With `--act 8` they become
Q4_0 instead (`ptq1_as_q4_0`, `bits_q4_0`), 72 bytes, whose kernels read a prompt about twice as
fast, as long as the weights then fill no more than three quarters of the memory available
(8 GiB where the system doesn't say). `AIL_LLM_PTQ=small` or `AIL_LLM_PTQ=q4_0` picks one of the
two always; a run with weights on a GPU has Q4_0.

The 1- and 2-bit types Q1_0 (18 bytes for 128 weights) and Q2_0 (18 bytes for 64) become Q4_0,
value for value (`bits_q4_0`), 72 bytes for the 18 and 36 for the 18. NVFP4 matrices (36 bytes for 64
weights) become Q6_K, 210 bytes for the 144 of 256 weights, value for value, and F8_E4M3 ones
F16 (`src/llm/smallfp.ail`). The `.scale` tensor beside either (one number, one an expert or one a
row) is multiplied into each block's scale (or F8_E4M3's weights) as they are rewritten, rounded to
half precision. A matrix whose scales half precision can't hold becomes F32 instead, which takes
more memory at load.

The types of ROCmFPX and Super Roc files (`src/llm/rocmfp.ail`), which llama.cpp doesn't have, are
rewritten the same way, value for value, with their `.scale` tensors: ROCmFP4 (GGUF type 101, 17
bytes for 32 4-bit floats) as Q5_0, 22 bytes; its form with two scales (type 100, 18 bytes) as Q6_K,
26.25 bytes, or F16 where Q6_K can't hold the scales; and the 8-bit one (type 103, 33 bytes) as Q8_0,
34 bytes. So a 30B ROCmFP4 file of 15 GB takes about 20.

ATX files (`src/llm/atx.ail`), made for the llamAmpere fork, store 16 rows together with their
columns turned by a Hadamard matrix: GGUF types 116, 117 and 114 (3, 4 and 5 bits a weight), 129 and
130 (3 and 4 bits with fewer scales) and 155 (2.5 bits) are read from overlapping 16-bit states, type
131 (6.5 bits) from pairs of levels. The experts run from the file as they are, in both modes on the same
kernels. The other matrices become Q8_0 as the file loads, value for value, and what reads the same
inputs is turned with them, so a file with such matrices (Qwen 4's, not Inkling 2's) is written out
once at each load. `AIL_LLM_ATX=q8_0` makes the experts Q8_0 too: about twice as fast to decode, for
twice the memory or more.

The dense Qwen 3.8 files (`src/llm/atx_dense.ail`) use types of 640, 512 or 128 columns a block: 126
(1.75 bits a weight), 122 and 128 (2 bits), 118 and 125 (2.5 bits), 123 (3 bits) and 124 (4 bits), and
111 and 112 (3 and 4 bits, 32 rows of 1024 columns a block). Where a file's 2-D ATX matrices would take
over 4 GiB as Q8_0 they run from the file as they are, which needs only the file's own memory and is
about four times slower; under that they become Q8_0 as above. `AIL_LLM_ATX=file` or `q8_0` chooses
one for any size. Types 110 and 151 can't be read yet.

VTQ and FITQ files (`src/llm/vtq.ail`), also of a fork of llama.cpp, keep 128 weights of a row with a
half-precision scale, their columns turned by signs and a Hadamard matrix:

| Bits a weight | 2 | 2.5 | 3 | 3.5 | 4 | 5 |
|---|---|---|---|---|---|---|
| FITQ, GGUF type | 58 | 59 | 60 | 61 | 62 | 63 |
| VTQ, GGUF type | 64 | 65 | 66 | 67 | 68 | 69 |
| Bytes for 128 weights | 34 | 42 | 50 | 58 | 66 | 82 |

Each product turns its own input, so nothing else in the model changes. The experts run from the file;
the 2-D matrices are turned back and become Q8_0 as the file loads (rounded to 8 bits) unless they
would take over 4 GiB, when they run from the file too, several times slower. `AIL_LLM_VTQ=file` or
`q8_0` chooses for all of them. The layouts were worked out from the files against the models they
were made from, not from the fork's code. These files also name some things in their own way, which
`src/llm/vtq_names.ail` reads: Muse Glimmer's, Gemma 4's and Llama's settings, and NVFP4 scales called
`.weight.scale2`.

Under `AIL_LLM_TQ2=widen`, TQ1_0 and TQ2_0 experts are widened at load to Q2_K, value for
value: each block's 2-bit codes are Q2_K's (TQ1_0's base-3 digits repacked into that order), every scale
and minimum nibble is 1, and `d` and `dmin` are the block's own scale, so `d * q - dmin` is
the TQ weight `d * (q - 1)` exactly and the experts run on the Q2_K kernels, a pass's tokens
together. That costs 84 bytes a 256 weights (TQ2_0 is 66, TQ1_0 54), so it happens only while
the widened file stays within `AIL_LLM_WIDEN_MAX` MiB (by default half of the machine's memory, at most 8192);
past it the experts stay dequantized rows, about a hundred times slower. Maple's preview file
needs about 8000, which a machine of 16 GB or more allows by default, or the widening cache below. The TQ2_0 rows above are the OLMoE file requantized to TQ2_0, widened (`tools/check.py` all
match, in place too).

Widening and the load-time copies (Q4_1/Q5_1 as Q4_0/Q5_0, the I-quant Q8_0 copies) go through a
file in the system's temporary directory (`ail-llm-wide/PID`): written a batch at a time (at most
16 tensors and 32 MiB of source), mapped and removed at once, and the source pages each batch
read are let go, so a load never holds much more than the widened weights. A 1.5B on the cloud
box (400-token prompt, 64 tokens): IQ3_S peaks at 1.5 GB instead of 4.2, IQ1_M 1.5 instead of
3.7, Q5_0 1.8 instead of 5.6, TQ2_0 1.1 instead of 2.6, Q4_1 1.2 instead of 3.0, and the output
is the same. Where a mapped file cannot be removed (Windows) the next load removes it.
The file holds only the tensors that change; it is mapped behind the model's own file and the others
stay there. On Windows, and with `AIL_LLM_WIDEN_WHOLE=1`, it holds the whole model as rewritten.
So a load may write up to `AIL_LLM_WIDEN_MAX` MiB to that directory for a mixture's experts, and more
for a larger file whose matrices widen: `TMPDIR` (`TEMP` on Windows) moves it to another disk, and
`AIL_LLM_WIDEN=0` turns off the widening of IQ3_S, IQ4_NL and Q5_0. The file is written only when it
leaves 1 GiB of that disk free. Otherwise the load goes on in memory, with experts widened only up
to 4 GiB.
`AIL_LLM_WIDEN_MEM=1` widens and copies in memory instead (a peak of about twice the widened
file). IQ1_M runs in place under `--act 8` (0.5 GB; its kernel decodes as fast as the widened
Q6_K). IQ3_S still widens there on fewer than 8 threads, since its prompts run about twice as fast
unpacked, into Q4_K super-blocks (144 bytes for 256 weights against the file's 110 and Q6_K's 210, the
same output): an IQ3_M 1.5B peaks at 1.05 GB instead of 1.36. `AIL_LLM_IQ3S=q6_k` widens it to Q6_K as before;
`AIL_LLM_WIDEN=0` keeps it in place (decode about 20% and prompts about half as fast as Q6_K on the cloud box). From 8 threads it stays in place: decode is bound by memory
there and the widened copy is twice the bytes (Ryzen 9 5900X, 12 threads: 31.1 tok/s in place, 36.5 with AIL's
AMD kernel without the gather, 28.7 widened; prompts 3-8% slower in place). `AIL_LLM_WIDEN=iq3s` widens it at any thread count.

`AIL_LLM_WIDEN_CACHE=DIR` widens into a file in `DIR` that is kept, for any file that
widens: the tensors are written a batch at a time and the file is mapped, so the load never holds
more than a batch beside the mapping, and the experts widen whatever `AIL_LLM_WIDEN_MAX` says.
The file is named by the model's file name, size and modification time and the widened size,
and later loads of the same model map it at once (Maple's preview on the cloud box: the first
load 58 s and 7.3 GB on disk, then about 10 ms; `--act 8` decode 13.3 tokens/s, exact 6.6, where
its dequantized-row experts gave 0.27). The logits are the in-memory widening's bit for bit.
Old files in `DIR` are not removed.

OLMoE-1B-7B-0924-Instruct on the 4-core x86 cloud box (2026-12-12, 169 to 280 token prompts,
tokens per second, llama.cpp CPU `llama-bench -t 4` pp256 and tg32 on the same box; the Q5_0
and MXFP4 files are the Q4_K_M file requantized with `llama-quantize --allow-requantize`; the Q5_0
file's few 2-D Q5_0 matrices now also run on `qmoe_rows` rather than being widened at load, which
took 16 s before):

| file | mode | prompt before | prompt after | decode before | decode after | llama.cpp prompt / decode |
|---|---|---|---|---|---|---|
| Q4_K_M | exact | 20.1 | 24.4 | 20.4 | 20.4 | 140 / 28.1 |
| Q4_K_M | `--act 8` | 28.5 | 54.8 | 24.6 | 26-28 | 140 / 28.1 |
| MXFP4 experts | `--act 8` | 0.47 | 22.4 | 0.50 | 14.6 | 94 (pp64) / 22.9 |
| Q5_0 | `--act 8` | 0.52 | 17.9 | 0.51 | 12.7 | 39 (pp64) / 14.3 |
| TQ2_0 experts | exact | under 0.22 | 12.5 | under 0.22 | 7.0 | |
| TQ2_0 experts | `--act 8` | 0.22 | 21.8 | 0.22 | 10.4 | |

### Guessing experts a layer early (`AIL_LLM_PF_PROBE`, `AIL_LLM_MOE_PREFETCH`)

Layer T's own router, applied to an earlier layer's input through T's FFN norm, guesses T's
experts before T runs (src/llm/moepf.ail). Share of the experts T then picked that the guess one
layer ahead holds in its top `used` / top `2 * used`, decode on 16 varied prompts (cloud x86,
2026-12-19, 500 to 750 tokens a model; `--no-lookup`):

| model | top used | top 2 used | previous token's picks |
|---|---|---|---|
| OLMoE 1B-7B Q4_K_M (64 experts, 8 used) | 0.78 | 0.92 | 0.48 / 0.59 |
| Granite 3.1 1B-A400M Q4_K_M (32, 8) | 0.86 | 0.97 | 0.45 / 0.64 |
| gpt-oss-20b MXFP4 (32, 4) | 0.82 | 0.95 | 0.41 / 0.53 |
| Qwen3-30B-A3B Q4_K_M (128, 8) | 0.84 | 0.96 | 0.41 / 0.51 |

`AIL_LLM_PF_PROBE=1` prints the guesses and picks to stderr; `python3 tools/pf_score.py FILE`
scores them. `AIL_LLM_MOE_PREFETCH=N` asks the system to start reading the guessed experts of
the next N layers of a mapped file (`AIL_LLM_MOE_PF_N` experts a layer, default `used`). Neither
changes a number. On the cloud box with the 18.6 GB Qwen3-30B-A3B and about 6 GB of page cache,
decode is bound by the disk's bandwidth (about 1.3 GB/s) and the hint gains nothing (decode 2.4
to 2.7 tok/s either way with 8 experts, 1.8 with 16); with the model resident it costs the
router twice (OLMoE decode -22%). It stays opt-in. In that over-memory case llama.cpp
(`--repack 0`, mapped) gives prompt 4.4 / decode 2.2 tok/s against our 4.8 to 6.1 / 2.4 to 2.7.
Mapping a file larger than memory and swap on Linux needs kksimp/ail PR 2797.

### A mixture larger than memory

When the mapped file is larger than the memory there is for it (on Linux `MemAvailable`, or the
process's control group limit where that is lower), the CPU path changes three things
(src/llm/moeread.ail). None changes a number.

- Each layer asks the system for all its picked experts at once, as soon as the router has named
  them, in pieces of 512 KiB. Page faults alone keep a few reads in flight, and a solid-state disk
  gives several times more with many. `AIL_LLM_MOE_ASK=1` always asks, `0` never.
- The file is not read ahead at the start (`AIL_LLM_AHEAD`): that pushed out pages in use.
- A prompt goes in passes of 1,024 tokens where a third of the memory holds one, since each pass
  reads nearly every expert once. `AIL_LLM_MOE_PASS=N` sets the tokens of a pass.

Decode, with about half the file fitting (a control group limit and the rest of the memory held by
another process; `--act 8`, `--no-lookup`, 4 threads, a prompt of about 220 tokens, cold cache, cloud x86,
2026-12-23, medians of 3, llama.cpp 8e74468 with `--no-repack`, tok/s). The disk is shared, so these
are for comparison within a row only:

| model | file / memory | before | now | llama.cpp |
|---|---|---|---|---|
| OLMoE 1B-7B Q4_K_M | 4.2 / 2.2 GB | 4.1 | 5.9 | 2.4 |
| gpt-oss 20B MXFP4 | 12.1 / 6 GB | 2.4 | 2.8 | 1.0 |
| Qwen3 30B A3B Q4_K_M | 18.6 / 9.2 GB | 2.7 | 4.9 | 1.3 |

MLX mixtures ask for each picked matrix's weights, scales and biases. OLMoE 1B-7B in MLX 4-bit
(3.9 GB, the same limit of 2.2 GB, 32 tokens, medians of 3): decode 5.1 tok/s before, 8.0 now, a prompt of 223
tokens 54 and 65 tok/s.

OLMoE's prompt of 1,339 tokens took 41 and 24 s before, 22 and 17 s now (two pairs), and about
300 MB more memory of its own.

Tried and left out: asking for the next layer's guessed experts too (`AIL_LLM_MOE_PREFETCH=1`,
`AIL_LLM_MOE_PF_N=5`) was no faster beyond the noise, nor was asking for the whole next layer in a
prompt. Holding each layer's most picked experts in memory would read about a fifth less than Linux's own
choice of pages does (picks of 400 tokens of OLMoE replayed through both rules), but
means locking memory on a machine that is short of it. macOS and Windows keep the old behaviour:
the hint does nothing on Windows and is untimed on macOS.

## State-space models (Mamba and its hybrids)

GGUF files of `mamba`, `mamba2`, `jamba`, `granitehybrid` (Granite 4.0 H) and `falcon-h1` run
on the CPU (`src/llm/ssm.ail`, as llama.cpp's `build_mamba_layer` and `build_mamba2_layer`):
each state-space layer projects its input, runs a causal convolution over each channel's
last few inputs and the selective scan, and keeps a recurrent state (the convolution's last
inputs and the scan's state) in place of keys and values. Hybrids mix these layers with
attention layers (Jamba, Granite 4.0 H) or run both side by side in every layer (Falcon-H1);
Jamba's MLPs are experts on every other layer. Nothing to set: the file's metadata says which
layers are which.

A recurrent state cannot be cut back position by position as keys and values can, so the
cache keeps the states after each token of its last pass, and marks kept across passes at
about log2(n) earlier positions, further apart the further back: one `d` tokens back for
each `d` from 2^k to 2^(k+1) - 1. What that means:

- A prompt goes in long runs of up to 256 tokens (`steps_hidden_long`, src/llm/model.ail;
  `AIL_LLM_REC_PASS`; LFM2 too): the products of a run's 16-token passes go in one
  parallel loop, each task taking its rows through every pass while they are in cache
  (`gmatvecs_k_runs`, src/llm/gq.ail, and `krun`, src/llm/krun.ail, for MLX 4-bit files;
  the same kernel calls, so the same numbers), and
  the scan of each state-space layer, each gated delta net and RWKV's wkv run a run at a
  time, a part of the heads a task over every token, with the state changed in place and
  only the states the cache can go back to kept (the run's last few, and its marks or
  checkpoints). A prompt with a Mamba-2 layer goes so from 2 tokens, one with a Mamba-1
  layer from 5, the others past one pass (`rec_run_min`, src/llm/prefill.ail). The same numbers as token by token. RWKV's and the gated delta net's
  states (and LFM2's histories) are cells the cache hands on, not copied each pass: before,
  every pass copied every layer's history of every position, so Qwen3.5 0.8B decoded 2.4
  tok/s after a 400-token prompt (14.4 now). Cloud x86-64, 4 cores, `--act 8`, prompts of
  401 tokens, before and after (llama.cpp CPU, same box, prompt of 400): Falcon-H1 0.5B
  Q4_K_M 24 -> 44 (444), Granite 4.0 H 350M Q4_K_M 34 -> 67 (750), RWKV7 G1h 1.5B Q4_K_M
  12 -> 30, Qwen3.5 0.8B Q8_0 15 -> 31. The rest of the gap is mostly the products, as
  for the plain decoder of the same size (Qwen2.5 0.5B Q4_K_M: 69 against 330). Products of
  a run in one loop, and LFM2 in runs (another cloud box, 400 tokens, before -> after,
  llama.cpp built for AVX2 only in brackets): LFM2 1.2B Q4_K_M 98-100 -> 136-140 (192),
  Falcon-H1 0.5B 117-132 -> 144-147, Granite 4.0 H 350M 182-184 -> 207-208 (535), Qwen3.5
  0.8B Q4_K_M 87-96 -> 95-101 (283), Mamba 1.4B 49 -> 56-57, RWKV7 1.5B 52-55 -> 61-63;
  a run of LFM2 holds about 140 MB more at its peak.
  Mamba's (Mamba 1, Jamba, Falcon Mamba) run computes `ssm_x` and `ssm_dt` for the whole
  run at once, a dequantized-row matrix (Q5_0 `ssm_dt`, too few bytes to widen) dequantizing
  each row once for every token of the run (`dq_matvecs`, src/llm/gq.ail), and a row is
  dequantized into one list a task reuses (`dq_row_into`). Mamba 1.4B Q4_K_M, same box:
  prompt 4.4 -> 14.1 tok/s (llama.cpp 112), decode 5.3 -> 8.3-10.2 (23); Jamba 900M
  Q4_K_M prompt 56 -> 66 (449).
- Drafts (`--draft`, the default lookup, a helper) work as for other models: the tokens the
  model did not choose are cut back from those states, and the output is the same.
- A request whose prompt starts with everything the cache holds feeds only the rest. One
  that differs earlier (an edit, a retyped last word, or a chat template that renders the
  last answer otherwise) is fed again from the nearest kept state before the difference: at
  most about twice as many tokens as the difference is from the cache's end (`reused` in
  `serve`'s answer says how much was kept). The output is the same as a fresh run's.
- Prefix files (`--save-cache`, `--load-cache`, `serve --prefix`) hold the states at the
  end and a position before it (format 2, Prefix caches in files). The checker gate (`--gate`), whose
  repairs rewind to any earlier line, refuses these models.
- The GPU and Neural Engine options say these architectures run on the CPU only, as for
  other architectures beyond the plain decoder.

## Encoder-decoder models (T5)

A GGUF file of architecture `t5` (T5, Flan-T5) generates as llama.cpp's `llama-simple` does:

```sh
./run.sh flan-t5-small.Q8_0.gguf "translate English to German: How old are you?" -n 32
```

The prompt's ids (the unigram tokenizer, `</s>` last) go through the encoder once; the
decoder starts from `t5.decoder_start_token_id` (else the BOS token) and decodes greedily
until `</s>` or `-n` tokens, each step attending to its own tokens with T5's relative
position buckets and to the encoder's states. `ids` and `prompt ids` go to standard error
as for other models, so `./run.sh check FILE.gguf` compares them with the NumPy reference
(`tools/ref/t5_ref.py`, which `gguf_ref.py` runs for such a file). Greedy only: the sampling,
draft and cache options are not used for it (`src/llm/t5.ail`).

`--gpu-layers exact` puts T5's products on the GPU (Metal, Vulkan or CUDA; `src/llm/genc.ail`,
the same as `embed`'s below): the encoder's, every layer's cross-attention keys and values in
one pass, and each decoder step's (self- and cross-attention projections, MLP, head). The
numbers are the CPU's bit for bit, so the tokens are too (`CHECK_EXTRA="--gpu-layers exact"
./run.sh check FILE.gguf`). A matrix without an exact kernel (Flan-T5's F16 head) stays on the
CPU, and the load line counts it.

`--gpu-token auto` (any word but `off`) puts the whole model on the GPU in half precision (`src/llm/t5_card.ail`): the encoder in
one run, the cross-attention's keys and values once, then a run a token. It is compared with the CPU at load, as `embed
--gpu` is, and the CPU goes on where the device fails.

`serve` takes a `t5` file too (`src/serve/serve_t5.ail`): the same request lines and answers
as for the other models over standard input, and `POST /v1/completions` with `--http`, one
request at a time, each encoded and decoded greedily on its own (no cache between requests,
no chat template; sampling and draft members are ignored). `--gpu-token auto` and `--gpu-layers exact` apply.

## Embeddings

`embed` prints the embedding of a text as llama.cpp's `llama-embedding` does: the
encoder's token states pooled by the file's `{arch}.pooling_type`, through its dense
projections where it has them (`dense_2`, `dense_3`), then normalized.

```sh
./run.sh embed all-MiniLM-L6-v2-Q8_0.gguf "Hello world"           # embedding 0:  0.0123 -0.0456 ...
./run.sh embed nomic-embed-text-v1.5.Q8_0.gguf "search_query: cats" --raw
./run.sh embedcheck bge-small-en-v1.5-q8_0.gguf                    # against llama-embedding
```

| option | what it does |
|---|---|
| `--pooling none\|mean\|cls\|last` | instead of the file's pooling (`none`: a vector a token) |
| `--embd-normalize N` | `-1` none, `0` max-abs over 32760, `1` taxicab, `2` Euclidean (default), `p` the p-norm |
| `--raw` | each vector whole on one line, seven decimals (llama-embedding's `--embd-output-format raw`) |
| `--ids "1 2 3"` | embed these token ids instead of a text |
| `--exact` | exact products: no rounding of their inputs to the weights' formats (below) |
| `--gpu` | the whole pass on the GPU, in half precision (below) |
| `--gpu-layers exact` | the products on the GPU, the same bits as the CPU (below) |

Each line of TEXT is embedded on its own (llama-embedding's default separator); with more
than one, the lines show the first 16 numbers. The ids of each text go to standard error.
Texts are sorted by length and packed into groups of about 128 tokens, a group a core
(`src/llm/encf.ail`), so 100 texts in one call take far less time than 100 calls; the last
few groups are dealt out evenly, or split over all cores when there are too few texts for
that. Each text attends only within itself, at its own positions, so its vector does not
depend on the others. A text of more tokens than the file's `context_length` is refused.
`--exact` and `--gpu-layers` keep the older layer by layer path (`src/llm/enc.ail`), as does
a matrix the fast one has no kernel for.
Architectures: `qwen3` and `qwen2` files run as encoders (Qwen3-Embedding: causal, last
token), `bert` (MiniLM, BGE), `nomic-bert`, `jina-bert-v2` (ALiBi, GeGLU), `modern-bert`
(alternating local windows, its own rotation base for them), `t5encoder` and
`gemma-embedding` (`src/llm/enc.ail`: one encoder with the norms after or before each block,
LayerNorm or RMSNorm, learned positions, rotation, ALiBi or relative buckets, by the file's
architecture and metadata). A `t5` file is refused, as llama-embedding refuses it. A
`t5encoder` file's tokens attend both ways, as in T5 (llama-embedding runs it causally
unless the file says `attention.causal = false`; [ARCHITECTURES.md](ARCHITECTURES.md)).
`./run.sh embedcheck MODEL.gguf [TEXT]...` checks each text's ids against `llama-tokenize`
and each vector against `llama-embedding`'s (cosine at least 0.9999), with
`LLAMA_EMBEDDING` and `LLAMA_TOKENIZE` naming llama.cpp's programs.

llama.cpp rounds each product's inputs to its weights' format on the CPU (Q8_0 blocks for
Q8_0 and the 4- and 5-bit formats, Q8_K for the K-quants, half precision for F16) and
looks GELU up in a half-precision table; `embed` rounds to 8 bits by default too, with this
program's own `--act 8` rounding, and `--exact` keeps the products exact.
For a quantized file that rounding alone moves the vector by 1e-4 to 5e-4 in cosine (a Q8_0
file's vectors are as near its F16 file's as llama.cpp's own: nomic 0.99799 and 0.99800), and
llama-embedding's own vectors move as much between its flash-attention settings, so
the graph is checked exactly on the file's weights: `llama-quantize --allow-requantize
IN OUT F32` writes them out as F32 for llama.cpp, and `LLAMA_MODEL=OUT
EMBED_FLAGS=--exact ./run.sh embedcheck IN` compares (cosine 0.9999999 to 1.0 on every
model checked; [ARCHITECTURES.md](ARCHITECTURES.md)). embedcheck runs llama-embedding
with flash attention off (`LLAMA_FA=on` turns it on: it sums the values in half
precision) and until two runs print the same vectors (its log thread can lose them).

`--gpu` (also of `rerank`; `serve` takes `--gpu-token auto`) runs the whole pass on the GPU, CUDA, Vulkan or Metal
(`src/llm/enc_card.ail`): the word table, every layer, the pooling and the projections, with one upload of token ids and one
read of the vectors. The weights are in half precision whatever the file's format, so they take two bytes each. Texts go in
runs of up to 4,096 tokens. At load two made-up texts are compared with the CPU's exact vectors, a token and a text at a
time, and the line on standard error gives the lowest cosine; under 0.999, or without a fit device, the CPU embeds.

`--gpu-layers exact` runs the encoder's products on the GPU (`src/llm/genc.ail`, AIL's own
kernels, so Metal, Vulkan and CUDA alike; `AIL_GPU=vulkan` picks Vulkan where both are): each
Q8_0 or Q4_0 matrix goes to the device once at load (mapped from the file with no copy on
Metal), and a product of all the tokens of a layer is one `run_all`: the integer block kernel
of std.gpu.quant over the CPU's packing of the inputs (three digit planes a token, five tokens
to a job of 16 lanes, so the weights are read once for five tokens), and `fold` of
std.gpu.decode, which adds each row's blocks in order in binary64 with the CPU's expression.
The vectors are the CPU's bit for bit, in both rounding modes; one product is compared with the
CPU's at load, and the products stay on the CPU if it differs or there is no device. The norms,
attention and activations stay on the CPU, which packs each product's inputs, so a layer is
four round trips (q, k and v; the output projection; gate and up; down). Matrices of other
formats (F16, F32, the K-quants) stay on the CPU, and the load line counts them: an F16 file
(all-MiniLM-L6-v2 F16) runs wholly on the CPU, as AIL's std.gpu has no exact F16 product yet.
A batch is one upload of every token's packed inputs and one output buffer, the jobs binding
them at offsets; on Vulkan, whose built-in kernels ignore those offsets at this AIL
(kksimp/ail#2471), each chunk of five tokens has buffers of its own instead
(`AIL_LLM_GPU_OFFS=1` takes the offsets there, for an AIL with the fix).

### Reranking (`rerank`)

`rerank` scores each line of a text as an answer to a query, best first, with a cross-encoder
(`bge-reranker`, Jina's and ModernBERT's rerankers, Qwen3-Reranker): the score, the line's
number from 0 and the line. The numbers are those of llama.cpp's rank pooling: the query and
the document as one text, joined as llama-server joins them (or by the file's own `rerank`
template), one token's state through the file's classification head.

```sh
./run.sh rerank bge-reranker-v2-m3-Q8_0.gguf "what is a panda?" "hi
The giant panda is a bear species endemic to China."
```

`serve` answers both over HTTP and standard input: [Serve](#serve).

## Decision models (`decide`)

`decide` answers a request of llama.cpp's `/v1/systemone` API with a decision model
(GGUF `{arch}.decision.type` `clef` or `vllm-decision2`; architectures `clef`, `clef-omni`, `clef2`, `vllm-decision2`) and prints the response JSON: for each question
its choice, score or `noul` probability, with the probabilities of the options and a
confidence, as llama-server gives them. No text is generated: the file's `systemone`
template lays out the state and every question in one prompt, each question and option a
span tokenized alone, one pass reads it from an empty cache, and the head
(`src/llm/decide.ail`) scores the options. A choice's options go in the order of their keys,
a `noul` has "true" before "false", a score has 2 to 10 levels. The file's
`{arch}.decision.temperature.*` keys set the softmax temperature where it has them.
Images, audio and video in the request are refused: not supported yet.

vLLM Decision 2 takes a prompt and a pass a question (the same template machinery), reads
each option's last token and the question's, keeps a choice's options in the request's
order, puts a `noul`'s "false" first unless its criteria name "true" first, accepts only
texts, objects and arrays as the state, instructions and descriptions, adds the file's
`{arch}.decision.score_bias.N.L` offsets to a score question of N levels, and gives the
normalized entropy as the confidence.

The label kinds are text models trained to answer with an option's label
(`src/llm/decide_lab.ail`): `openjev`, `granite-switch`, `nimble`, `pplx-decider`, `vllm-d3`,
`lev`, `h2o-lightning`, `lfm2-d1` and `kev`, on whatever architecture the file names. Each
question is a prompt and a pass of its own, and an option's score is the logit of its label
after it. `lev` asks a choice twice, with the options in both orders, and rates a `noul` from
0 to 8; `kev` compares hidden states through the file's `cls.output` instead of reading a
label. The kinds llama.cpp has and this does not: `laya`, `lfm2-d1-omni`, `lfm3-d1`,
`lfm3-d1-omni`, `nvidia-nemotron-decision` and `openbmb-minicpm-ocr-jev`.

```sh
./run.sh decide Clef-Flash-Q4_K_M.gguf request.json            # {"model":...,"answers":{...},"usage":{...}}
./run.sh decide Clef-Flash-Q4_K_M.gguf request.json --act 8
./run.sh decide Clef-Flash-Q4_K_M.gguf request.json --kv f64      # the exact cache
```

A request is `{"state": TEXT_OR_JSON, "questions": {ID: {"type": "choice"|"score"|"noul",
"instructions": ..., "criteria": ...}}}`. `AIL_LLM_DECIDE_IDS=1` prints the prompt's ids
and `AIL_LLM_DECIDE_SCORES=1` the raw option scores on stderr. Measured (cloud x86, 4
threads, Clef-Flash 9B Q4_K_M): 381 tokens in 114 s, 75 s with `--act 8` (llama-server 8 s);
the probabilities match llama-server's to within 0.0008 either way. `decide` uses the
attention cache of text models (`--kv f16` by default, as llama-server; `--kv f64` exact,
`--kv i8`; `serve` takes the same). Its attention read each block's keys and values
through a copy of the block until 2026-12-13: a 726-token request took 206 s with `--act 8`,
75 s since (148 s exact; llama.cpp built for AVX2 alone: 400 tokens at 23 tok/s). On that
request the largest difference from llama-server's probabilities is 0.013 with `--act 8`
(0.009 with `--kv f64`), 0.017 exact (either cache), at the same speed. Half of what is left
is the file's Q8_0 matrices, which still go through `gk_rows`.

`serve` keeps a decision model loaded and answers request after request
(`src/serve/serve_decide.ail`): with `--http ADDR` as llama-server does, `POST /v1/systemone`
with the same body and answer (other paths are 404); over standard input one request a
line, the answer line adding the request's `id` and `ms_total`, or `{"id", "error"}`.
`--act 8` and `--hello` work as for text models; the answers are those of `decide`. A label
model writes text too, so `serve` loads it as a text model and `--http` answers
`/v1/completions` and `/v1/systemone` (on the CPU: not with `--gpu-token`); vLLM D3, whose
attention is not causal, answers `/v1/systemone` only.

```sh
./run.sh serve Clef-Flash-Q4_K_M.gguf --http 127.0.0.1:8080
curl -s -X POST --data-binary @request.json http://127.0.0.1:8080/v1/systemone
```

## Diffusion models (`diffuse`)

`diffuse` writes text with a diffusion language model (Dream, LLaDA, LLaDA-MoE, RND1: GGUF
`attention.causal` false) as llama.cpp's `llama-diffusion-cli` does
(`src/llm/diffuse.ail`). The prompt, rendered as one chat turn by the file's template and
tokenized with the model's BOS and EOS added (a BOS the template writes stays, as there),
is followed by the file's mask token (`tokenizer.ggml.mask_token_id`) up to `-ub`
positions. Each step runs the whole text through the model at once, every token attending
to every position, samples a token for each masked position through llama.cpp's chain
(top-k, top-p, temperature, then the draw), and unmasks those the schedule asks for, by the
algorithm's confidence. A position's logits are its own, or those of the position before it
where the file's `diffusion.shift_logits` is true (the default; LLaDA's files say false).

```sh
./run.sh diffuse Dream-v0-Instruct-7B-Q4_K_M.gguf "Write a poem about the sea." --diffusion-eps 0.001 --seed 1
./run.sh diffuse LLaDA-8B-Instruct-Q4_K_M.gguf "What is 7 * 8?" --diffusion-block-length 32 --seed 1
```

| option | what it does |
|---|---|
| `--diffusion-steps N` | steps (128) |
| `--diffusion-eps F` | the timestep schedule (Dream): step `s` of `S` unmasks `1 - t(s+1)/t(s)` of what is left, `t(s) = 1 - s/S (1 - F)`, the last step all |
| `--diffusion-block-length N` | the block schedule (LLaDA): blocks of N positions after the prompt, each unmasked over steps/blocks steps, the same number each (`-ub` a multiple of N, the steps of the blocks) |
| `--diffusion-algorithm 0-4` | which positions a step unmasks: 0 at random, each with the step's share; 1 lowest entropy; 2 largest margin of the top two; 3 a random confidence; 4 the sampled token's probability (default) |
| `--diffusion-add-gumbel-noise F` | Gumbel noise on the logits (llama.cpp adds it to the first position's row only) |
| `--temp F`, `--top-k N`, `--top-p F` | the sampler (0.8, 40, 0.95; `--temp 0` leaves the temperature out) |
| `--seed N` | the draws, `std::mt19937`'s (default: from the clock) |
| `-ub N` | the text's length, prompt and masks (512) |
| `--system TEXT`, `--no-chat` | a system turn; the prompt as given, no template |
| `--kv f16\|f64` | keys and values in half precision (default, as llama.cpp's flash attention takes them) or whole |
| `--act 8` | 8-bit activations, as for text |
| `--gpu-token hyb\|off` | the model's passes on the GPU (`src/llm/ghyb_diff.ail`; default off); the sampling stays on the CPU. Why a model isn't taken is on standard error |
| `--ids` | every position's ids on standard error |

One of `--diffusion-eps` and `--diffusion-block-length` is needed, as in llama.cpp. The
sampler keeps llama.cpp's single-precision numbers (its softmax, top-p sums and
temperature) and its draws (two 32-bit numbers to a double, one to a float), so with the
same seed and logits within its rounding the text is llama.cpp's
([ARCHITECTURES.md](ARCHITECTURES.md), "Diffusion language models"). A pass is the whole
text, so a step costs a prompt pass of `-ub` tokens and each masked position's head.

## Speech recognition (`whisper`)

`whisper` transcribes a WAV file with an encoder-decoder speech recognizer of the Whisper
family, read from an MLX directory (`config.json`, `weights.safetensors` in half precision),
with the byte-pair vocabulary `multilingual.tiktoken` beside it (or `--vocab FILE`; the file
ships in the reference's and mlx-whisper's packages, `assets/multilingual.tiktoken`). It is
the reference's long-form `transcribe` (`src/media/whisper_run.ail`): 30-second windows of
the log-mel spectrogram, each chained to the next by the timestamps the decoder writes, the
text so far as the prompt, greedy decoding with the reference's logit filters (no blank start,
no speaker tags or music signs, the timestamp rules), and the fallback to temperatures 0.2 to
1.0 when a window's text compresses too well or its average log probability is
under -1. With `--words` each word gets its times from the cross-attention of the model's
alignment heads (`alignment_heads` in the weights): softmax over the window's frames,
standardized, median-filtered, averaged, then dynamic time warping, as the reference does.

```sh
./run.sh whisper MODEL_DIR song.wav --words --hallucination-silence 2.0
./run.sh whisper MODEL_DIR talk.wav --json > talk.json
```

| option | what it does |
|---|---|
| `--words` | word timestamps (and the reference's word-based seeking) |
| `--json` | the text and every segment with its tokens, times and words `[word, start, end, probability]` |
| `--language L` | the language token (`en` default) |
| `--task translate` | the translate task token |
| `--hallucination-silence S` | skip silences over `S` seconds around a segment whose words look hallucinated (needs `--words`) |
| `--no-speech-threshold P` | skip a window whose no-speech probability is over `P` and whose log probability is under -1 (off by default) |
| `--logprob-threshold L`, `--compression-threshold R` | a window's text whose mean log probability is under `L` (-1) or whose compression ratio is over `R` (2.4) is decoded again at the next temperature |
| `--temperature T`, `--no-fallback` | one temperature, or no fallback |
| `--best-of N` | samples for each fallback temperature, the likeliest kept (1, as `transcribe` in the reference and mlx-whisper; their command lines take 5; each sample is one more decode of the window) |
| `--no-condition` | no previous text as the prompt (`condition_on_previous_text=False`) |
| `--seed N` | the draws of the fallback's sampling |
| `--gpu` | the audio encoder and the decoder on the GPU (below) |
| `--verbose` | each segment on standard error as it is made |

The input is a RIFF/WAVE file: 16-bit, 24-bit or 32-bit PCM or 32-bit float, channels
averaged; at 16 kHz the samples are the reference's exactly (16-bit), other rates are
resampled with ffmpeg's default filter (the samples are within one 16-bit step of `ffmpeg -ar 16000`).
Every product is computed in single precision (`scores32_f16` over the half-precision
weights); the encoder's attention reads its keys and values in half precision, in one fused
pass a head (scores, online softmax and weighted values in single precision, `attend_f16`),
about 4x faster than scoring and mixing in two passes; `AIL_LLM_WHISPER_ATT=f32` keeps them
in single precision. The reference's numbers are those of PyTorch in single precision on the
CPU; at temperature 0 the words match it on the test recordings and the word times are the
same or within 40 ms. Where a window falls back to sampling, the draws differ from PyTorch's,
so that window's text (and the windows it prompts) can differ, as between any two runners.
`AIL_LLM_WHISPER_PROF=1` prints the encoder's and the decoder's stage times. Each product
takes its tokens in chunks of about 320 KiB in single precision (`AIL_LLM_WHISPER_TOKB`
bytes; 64 tokens for rows of 1,280, 16 for the MLP's second product), so they stay in a
512 KiB second-level cache: on a 5900X the 180 s recording went from 72.0 to 65.8 s
(second MLP product 1.9-2.2 to 1.1-1.3 s a window), level on a 2 MiB-cache Xeon.
`AIL_LLM_WHISPER_TOKS` sets the count outright.
The encoder keeps each token's numbers in a list of its own, so the bias, GELU, residual
add, layer norm and attention join after each product run in the parallel tasks, a token
at a time, rather than as copies of all 1,500 tokens on one thread (the same numbers;
`AIL_LLM_WHISPER_FLAT=1` keeps the earlier form). A decode pass of a few tokens splits each
product's rows evenly over the threads, two parts a thread (`AIL_LLM_WHISPER_DPARTS` a
thread), and runs the self-attention's heads as tasks of their own over the cache as it is.
On a machine with two threads a core, the encoder (and the cross keys and values) runs on every
logical core and the decoder goes back to one thread a core; each thread's heads block for the
products is then half the second level of the cache over the threads of a core (`AIL_S32_HEADS`,
when not set: 128 KiB on Zen 3). On a 5900X a window encoded in 4.06-4.12 s instead of 4.78-4.91,
the same numbers. `AIL_LLM_WHISPER_SMT=0` (or `AIL_THREADS`) keeps one pool for both.
`AIL_LLM_WHISPER_READ=1` reads the weights into memory instead of mapping the file (slower
to load; a test of whether mapped pages slow the decoder's streaming of the weights).

`--gpu` ([src/media/whisper_gpu.ail](../src/media/whisper_gpu.ail)) runs the encoder and the
decoder ([src/media/whisper_gpu_dec.ail](../src/media/whisper_gpu_dec.ail)) on the
system's GPU through `std.gpu` (Metal, Vulkan or CUDA): the activations stay on the device from
the mel frames to the encoder's output and the decoder's cross keys and values, one command buffer
a block. The products read the file's half-precision weights where they lie (on Metal the file's
own pages, no copy). Where a device cannot run those kernels (a Vulkan device without SIMD
groups of 32 or 64 lanes), or with `AIL_LLM_WHISPER_GPU_W=f32`, the weights are widened to
single precision at load, twice their size in the file (2.5 GB for 32 layers of 1,280).
`AIL_LLM_WHISPER_GPU_W=half` reads them where they lie and also rounds the activations a product
reads to half precision. `AIL_LLM_WHISPER_GPU_W=split`, for an NVIDIA card's tensor cores, takes each
activation as two halves, 22 of single precision's 24 bits, and is faster there. Sums are
single precision in the GPU's order, so the numbers are not the CPU encoder's bits. A window the
GPU fails runs on the CPU, with a line on standard error. `AIL_LLM_WHISPER_GPU_CHECK=1` also
runs the CPU encoder on every window and prints how far apart they are. The attention
reads its keys and values in half precision (a flash attention) on Metal and wherever the
half-precision products run; `AIL_LLM_WHISPER_GPU_ATT=f32` takes the single-precision one. On an
NVIDIA card it runs on the tensor cores ([src/media/whisper_gpu_attn.ail](../src/media/whisper_gpu_attn.ail)): 1.5 ms
a layer on an RTX 3070 instead of 2.3 (CUDA) and 5.1 (Vulkan); `AIL_LLM_WHISPER_GPU_ATT=flash` leaves them out. `AIL_LLM_WHISPER_PROF=1` prints the time the weights took. On an M2 a
window encodes in 2.0-2.1 s (10-14 s on the CPU), and a 10.4 s clip with word times takes 2.8 s
in all, 8.3 s with mlx-whisper (both with the decoder still on the CPU).

The decoder on the GPU takes a token of up to six decodes of a window in one pass. A pass spends
its time reading the weights once, so when the text at temperature 0 fails the thresholds, the
five other temperatures run side by side and the first in order that passes is kept, as soon as
those before it have failed. The samples of `--best-of` run side by side too. Each decode has
random numbers of its own (from the seed, the window, the temperature and the sample), on the CPU
as well, so the order they run in does not matter. The word times' pass runs there too. A window
whose decoder fails on the GPU is decoded on the CPU, with a line on standard error.
`AIL_LLM_WHISPER_GPU_DEC=0` keeps the decoder on the CPU, and that is the default where the
half-precision products cannot run: the single-precision product works through 128 tokens however
few there are (`=1` runs it anyway). `AIL_LLM_WHISPER_GPU_ENC=0` keeps the encoder on the CPU.

On Metal a step also checks guesses of the next tokens. Where a decode's last tokens (two or more, a time
counting as any other time) were already in this window's text, in the window before or in an
earlier try at this window, the tokens that followed there go into the same pass, as many as matched and at
most 7. Those the decode picks itself save a step each, the rest are dropped, so the text is
the one a token a step gives. It pays where a chorus or a loop repeats and
does nothing for plain speech. `AIL_LLM_WHISPER_DRAFT=N` allows at most N guesses, 0 none, and turns them on elsewhere.
The GPU there does not wait for the CPU between steps either: it picks the likeliest token itself and
starts on it while the CPU applies Whisper's rules to the same numbers; where the CPU picks another, that pass
is run again. On an M2 the two take 90 s of a song from 14.6 to 11.8 s, with the same words and times. `AIL_LLM_WHISPER_AHEAD=0` turns this off, `=1` turns it on elsewhere.
`AIL_LLM_WHISPER_GPU_MUL=R,TMxTN` runs the products of the encoder and of a step with several tokens on
Metal kernels of their own ([src/media/whisper_gpu_mul.ail](../src/media/whisper_gpu_mul.ail)) in place of
`std.gpu.dense`'s, in the shapes given (`2,32x32`: 2 rows
a threadgroup for a few tokens, tiles of 32 tokens by 32 rows for a window), and `=2,32x32p` also puts the
encoder's matrices in the order its tiles read them, a second copy of them in memory (1.2 GB for 32 layers of 1,280).
On an M2 a matrix product for 2 to 4 tokens takes about as long as for one.

Greedy decoding takes one token a step through `decode_tok1`
([src/media/whisper_dec.ail](../src/media/whisper_dec.ail)): each decoder layer's matrices,
biases and norms are looked up once at load, query, key and value run as one parallel region,
and the parts of a product are put end to end with no region of their own. The logit
filter's log-sum-exp over the vocabulary is the one the step's log-probability uses, and its
exponentials run in tasks and are summed in order, so a step makes one pass over the 51,866
logits instead of two on one thread. The same numbers; `AIL_LLM_WHISPER_TOK1=0` runs the
general `decode_toks`. Eva's PC (Ryzen 9 5900X, WSL2, 12 threads), 180 s of speech, 672
tokens, encoder output cached: decode 8.22-8.30 s before, 7.79-7.84 s after (12.3 -> 11.6
ms a token; whisper.cpp at 24 threads, greedy: 9.0-9.3), identical JSON.

Word times (`--words`) weigh each alignment head's cross-attention as a task of its own and
take the median of each 7-frame window by sorting it in place, with no list for each of the
token-by-frame numbers; the heads are still added in head order, so the numbers are the same.
Eva's PC, 180 s of speech: word times 1.88-1.96 s before, 0.84-0.85 s after (the run 10.9-11.1
s to 10.0-10.3 s, encoder output cached), identical JSON.

## Drafts

`--draft "ids"` (server: `"draft": "TEXT"` or `"draft_ids"`) gives a guess at the output:
the code an edit will mostly keep, a previous answer. Without one, the next few tokens are
drafted from repeats: the tokens that followed the last earlier occurrence of the most
recent ones. This is on by default; `--no-lookup` (server: `"lookup": false`) turns it off
(`--lookup` is still accepted). Drafted tokens are fed as one block and the model's own choices are read
from it; the first that differs from the draft throws the rest of the block away. Because a
token in a block gets the same bits as a token alone, the output is the output of plain
decoding, greedy or sampled with a seed (`./run.sh samebits` checks it), so a draft can
only change the time. On the synthetic 1.5B-shaped model (4 cloud cores, under load), 100
tokens with a right draft took 12.6 s against 30.9 s, and 25.2 s with a draft right for
the first half. A block has a fixed cost of several steps today, so a caller's draft goes
in blocks of 32 tokens and up, while a draft from repeats rides in the lanes of one pass
over the weights: the chosen token and up to 4 drafted ones (15 with `--act 8`, 31 for a
mixture of experts there), with one
head pass for all of them ([src/llm/spec.ail](../src/llm/spec.ail)). With half-precision
scales (or a bf16 file's copies, above) such a pass folds every matrix's sums in AIL's
`rows_u4i8` for all its tokens in one call (the expressions and order of the fold it
replaces, so the same bits; bf16 scales without copies keep the fold in `scale_rows`), and greedy decoding takes the pass's picks from one one-lane head pass
(`heads_pick`) instead of every token's logits.

Repeats are found through an index of every 3 tokens of the prompt and output, and of
reference text that is drafted from but never fed, so it costs no prompt time:
`--draft-file FILE` (repeatable; server: `--draft-file` at start and `"draft_files": [PATH..]`
in a request, over HTTP only where the server was started with `--allow-draft-files`), such as the project's other files or the file before an edit. After a draft
is chosen whole the next one follows the same place; when the model leaves it for a token
or two (a rename, an inserted word) drafting finds the place again a few tokens on and
learns what the model wrote instead, so later drafts from there carry the new name.
`ail-llm replay MODEL_DIR PROMPT --out "IDS" [--draft-file FILE]... [--trace]` replays
drafting over the ids of a plain run without the model: passes, drafted and chosen tokens,
and an estimate of the passes' cost (`--no-resync`: drafting as before the index).
`AIL_LLM_PASS_COSTS=2:138,4:215,8:345,16:590` weighs a machine's own costs, as a run's
`pass costs:` line gives them, in place of the table's.

How much of a guess from repeats to feed is an expected gain: draft `d` tokens when
`(1 + p + ... + p^d)` beats the cost of a pass of `1 + d` tokens in steps by 15% (less is
within the error of the chances, and plain prose then loses nothing), where `p` comes
from the match length (a match of 16 tokens is a copy) and the record of recent guesses,
drafted or not, and the costs are timed on the machine as it runs, from the passes fed
(a table is only the prior; the costs are cached by model, mode and threads; a size not
timed twice in the run, or not for 64 passes, is weighed 15% cheaper, so a size read too
dear is fed and timed again; with `--act 8` cached costs are trusted from the start, a
reading of one size moves those that share its lanes, 5 to 8, 9 to 16 and 17 to 32, and
stderr shows the largest of each; every 64th likely guess left out for dear passes is fed
too).
`AIL_LLM_TIME_PASSES=new` starts from the table, `0` also keeps no cache, `bench` times
every size up front. Drafts from shorter matches may lose at most 2% of the tokens chosen
and two steps, net, over a generation. `./run.sh draftbench MODEL_DIR [N] [--reps R] [--act 8]` runs 14 editor
prompts both ways, checks the ids are identical and prints tok/s, drafted and chosen tokens
and a load-independent estimate; stderr's `pass sizes:` and `pass costs:` lines show the
passes fed and the costs in use (`k:cost/passes timed in this run`, `t` where still the
table's). `AIL_LLM_PASS_SCALE=150` (testing only) makes multi-token passes 1.5x dearer.

`./run.sh defaultbench MODEL.gguf [N] [--reps R] [--llama DIR] [-- --act 8]` measures decode as
it runs by default (drafts on) on four fixed texts (`tools/draftbench/default/`: an edit of
code, new code, a chat answer, a summary; the chat template written out, so both programs
read the same ids) against `--no-lookup`, llama.cpp's `llama-completion` and its lookup
example `llama-lookup` (`--llama` is llama.cpp's `build/bin`; it runs with `--no-repack
-ngl 0`, `LLAMA_REPACK=1` and `LLAMA_NGL` change that). Greedy, R runs each interleaved,
the best decode tok/s counts; the drafted and plain runs must give the same ids. Cloud x86
(4 cores, AVX512-VNNI), `--act 8`, 128 tokens, 2026-12-18:

| model | ail-llm default | `--no-lookup` | llama.cpp | `llama-lookup` |
|---|---|---|---|---|
| 1.5B Q4_K_M | 30.0-31.6 | 28.9-30.2 | 19.2-20.4 | 19.8-22.9 |
| 1.5B Q8_0 | 23.5-25.8 | 23.6-24.6 | 13.9-14.6 | 14.7-20.8 |
| 1B Q4_K_M | 39.0-46.6 | 39.6-40.2 | 23.8-25.4 | 24.8-29.0 |

(Older than drafts of 15 and 31 tokens.) Drafts add up to 16% (new code) and lose at most
3% (chat). That box is compute-bound at decode (llama.cpp: 6.2, 11.0 and 20.7 tok/s at 1, 2 and 4 threads), so a drafted token
costs its share of the kernels' integer work: a pass of 2 tokens costs 1.56 steps, 4
tokens 2.2-2.3, 5 to 8 about 3.2 (the kernels' lanes come in 4, 8 and 16), against
llama.cpp's own batches of 2, 4 and 8 at 1.25, 1.84 and 2.74 of its slower step. Running a
pass's packing and output split with fewer parallel regions changed nothing. In the exact
mode a pass of 2 costs 2 to 3 steps (Q4_K_M) and 4.5 (Q8_0, whose three planes have no
multi-token kernel), so the timed costs keep drafts to long copies there. A history of
earlier outputs as reference text, replayed over the 18 draftbench and defaultbench prompts
with the other 17 outputs, came out level (-4% to +10% a prompt), so it is not kept.

`python3 tools/draftbench/taskbench.py BIN MODEL.gguf --template chatml --server LLAMA_SERVER -- --act 8`
compares the default task by task (edits, summaries with quotes, JSON from a table, prose as
the control; `tools/draftbench/tasks/`) with `--no-lookup` and with `llama-server`'s n-gram
settings; `--base OLD_BIN` adds an older build.

Drafts also come from the output's form ([src/llm/forms.ail](../src/llm/forms.ail)), with
the same policy and a record and loss budget of their own, and only with drafts on
(`--no-lookup` turns every source but a caller's `--draft` off):

- **Skeleton repeats**: a line is cut into fixed tokens (punctuation, spaces, the newline)
  and runs of word tokens. The line being written is matched to the most recent earlier
  line of its shape so far (the one whose line before matches the line before it best:
  in records that span lines, the line after the same field), and its next tokens are
  drafted up to the first run of words that the line of that shape before it does not
  repeat: list items, table rows, JSON records with other values. In a run of words the
  guess that the run ends there is its own class (`hole`), right less often.
- **Indentation**: after a newline, the leading whitespace tokens of an earlier line of
  the expected width: the previous line's, changed as it changed last after a line ending
  in the same punctuation or starting with the same token.
- **A declared format**: `--draft-template TEXT` (server: `"draft_template"`) is the
  expected output with holes `{?}`; `--draft-schema FILE` (server: `"response_format":
  {"type": "json_schema", "json_schema": {"schema": ..}}`) a JSON schema, whose keys are
  drafted in order as the output reaches them (whitespace skipped; a top-level array's
  item keys repeat). The format is never enforced: the sampler is not constrained.

The guess that promises the most tokens a step is fed, but a guess from repeats that is
fed keeps its place; the others are followed as the model chooses, for their records.
`drafts:` on stderr and `replay`'s `by class:` give chosen/drafted tokens per class.
`python3 tools/draftbench/replay.py BIN MODEL_DIR DIR [--base OLD_BIN]` replays saved plain
runs (`draftbench.py --save DIR`) with no model; `AIL_LLM_FORMS=0` (testing only) turns
the form's guesses off.

## A helper model drafts, an opt-in mode (`--helper MODEL_DIR`)

Off unless asked for. `--helper MODEL_DIR` loads a second, smaller model with the main
model's tokenizer (the same vocabulary size) and lets it draft ahead of the main model
([src/llm/helper.ail](../src/llm/helper.ail)): up to `--helper-k` tokens (default 8),
stopping before a token whose probability under the helper is below `--helper-p` (default
0.5). The main model feeds the draft in one multi-token pass and keeps the tokens it
chooses itself, as it does for drafts from repeats, so the output ids are those of plain
decoding (`./run.sh samebits` checks it). `--helper-act 8|exact` sets the helper's
activations (default 8: it is not the judge).

**Placement.** The helper runs only on a unit the main model does not use. In order:

- the Apple Neural Engine ([src/llm/ne.ail](../src/llm/ne.ail), through AIL's
  `std.neural`): the helper's layers as Core ML models written once into
  `~/.cache/ail-llm/` (4-bit weights refitted to one table of sixteen values for each 16
  rows, the form the engine runs as it is; `AIL_LLM_NE_FORM=exact` keeps the file's own
  tables, which ran 2.5 times slower), up to 1,024 positions. `AIL_LLM_HELPER_NE=0` skips
  it; `AIL_LLM_NE_CHECK=1` counts how often it gives the CPU helper's token;
- a separate GPU (no engine yet);
- spare CPU cores: those AIL's pool may use minus the main model's workers
  (`--threads N`).

The engine's models load in about 0.2 s once the system has compiled them; the first
load after they are written, or after a restart, compiled for 11 s on the M2 and slowed
the main model's decode all that time. With none of these units, stderr says so in one line and decoding goes on without a helper, which is then
not loaded. `--helper-force` runs it on the main model's cores anyway (tests).

**Self-check.** Over each window of 48 output tokens the time is set against passes
without the helper; under a gain of 5% it is switched off for the next 192 tokens and
drafts nothing meanwhile, twice as long each time it loses again (up to 6,144). A window
ends early once it has lost a quarter of a window's tokens of time, so a slow helper costs
about 12 tokens' time, not 48. In `serve` the windows and the rests span requests. A
helper in turn with the main model reads a prompt only when the answer may be long enough
to win that time back, and stays out while other requests are live.

**What it measured** (M2, a 1.5B main model with a 0.5B helper, CPU decode, 100 tokens,
the wait for the helper's first token taken off): the helper on the Neural Engine takes
about 10 ms a token and gives the CPU helper's token at 77% of positions; decode was 34 to
46 tok/s against 45 to 51 plain, so it does not pay there: a pass of several tokens on
the CPU costs nearly as much as the tokens one by one. On spare or efficiency cores it
lost more. It is kept for machines where the main model is much slower than the helper
and a several-token pass is cheap. `AIL_LLM_HELPER_WAIT=MS` makes the generation wait for
the helper's first token (timing).

**An EAGLE-3 head.** `--helper FILE.gguf` also takes an EAGLE-3 draft head
(`general.architecture` `eagle3`, as llama.cpp's converter writes it with
`--target-model-dir`; [src/llm/eagle3.ail](../src/llm/eagle3.ail)). It is one decoder
layer that reads the main model's hidden states at the three layers in
`eagle3.target_layers`, so it needs no second model: the main model keeps those layers'
outputs while it decodes (only when such a head is loaded; otherwise nothing is kept), the
head turns them into its own input with `fc`, and drafts greedily from there, each
drafted position's state becoming the next one's input. Its small vocabulary maps to the
main model's ids through `d2t`. It runs in turn with the main model on the same cores
(there is no spare unit for it to own), CPU decode only: `--gpu-layers` refuses it. The
drafts go through the usual checked pass, so output stays exactly the main model's alone,
and the self-check above switches it off when it does not pay. `AIL_LLM_E3_TRACE=1` prints
each proposal on stderr.

Measured (cloud x86, 4 threads, Qwen3-0.6B Q4_K_M with a published EAGLE-3 head for it,
converted to F16, greedy, 128 tokens): output the same as plain decoding; with the
self-check held off (`AIL_LLM_HELPER_ALWAYS=1`, tests only) 54 of 55 drafted tokens were
chosen, and where the two runs had the same tokens the head's drafts were llama.cpp's
`draft-eagle3` ones (`AIL_LLM_E3_TRACE=1` against its `-lv 5` log); but a step of the head took about 13 ms and a pass of several tokens costs about
as much as the tokens one by one there, so the self-check turns it off and decode stays at
plain speed.

**A DFlash draft.** `--helper FILE.gguf` takes a DFlash draft too (`general.architecture`
`dflash`, from llama.cpp's converter with `--target-model-dir`;
[src/llm/dflash.ail](../src/llm/dflash.ail)). It reads the main model's hidden states
the same way (at the layers in `dflash.target_layers`) and turns each position's into a
key and value for every one of its layers, so its cache follows the main model's. To
draft it runs one block: the last token and `--helper-k` mask tokens
(`tokenizer.ggml.mask_token_id`, at most `dflash.block_size` - 1), all through its layers
at once, attending to the cache and to the whole block, and each mask position's output
gives a drafted token (through the draft's output matrix, or the main model's when it
borrows it, as it borrows the embedding). The plain DFlash graph on its base backbone
runs; DSpark, DFlash2, LiliCorr, sliding-window and the DeepSeek and Mistral backbones
are refused with a line saying so.

Measured (cloud x86, 4 threads, Qwen3-4B Q4_K_M with a published DFlash draft for it,
converted, Q8_0): output the same as plain decoding. On a tiny random pair (all F32, one
with grouped heads) every drafted block of 15 equals llama.cpp's `draft-dflash` block (22
of 22); on the real pair, where the two runs had the same tokens, 89% of drafted
positions and 12 of 13 first positions are llama.cpp's, the rest near ties of a draft
that is unsure (0.36 against 0.33). A block costs about 0.9 s there (5 layers for 16
positions and the head for 15), as much as 6 of the main model's tokens, and the draft
reads raw text badly, so the self-check turns it off: 64 tokens with `--chat` took 16.8 s
against 10.3 s plain, the cost of one window.

**A Gemma 4 assistant.** `--helper FILE.gguf` takes Gemma 4's assistant too
(`general.architecture` `gemma4-assistant`, from llama.cpp's converter;
[src/llm/g4assist.ail](../src/llm/g4assist.ail)), for a Gemma 4 main model. It keeps no
cache: its layers' queries attend over the main model's keys and values (those its last
window and global layers read), and each step reads a token with a hidden state, the
first the main model's last one after its final norm, the next the one the step before
gave, all at the next position, as llama.cpp's `draft-mtp` runs it.

The assistant's logits cover the whole vocabulary, 262,144 rows of its embedding a
drafted token. Google's assistants also carry an ordered embedding (Hugging Face's
`use_ordered_embeddings`: 2048 centroids, and the tokens of each cluster), which llama.cpp's
converter leaves out. `tools/g4a_centroids.py ASSISTANT.gguf HF_DIR OUT.gguf` adds it as
`masked_embd_centroids.weight` and `masked_embd_ordering` (llama.cpp still loads the file),
and the assistant then scores the centroids and gives logits only to the tokens of the best
32 clusters, as Hugging Face's `Gemma4AssistantMaskedEmbedder` does; at load it copies its
embedding's rows in cluster order, so the chosen clusters are one product. A drafted token's
head went from 7 ms to 0.9 ms (cloud x86, 4 threads, Q8_0 assistant), the drafts and their
acceptance unchanged on the prompt measured (37 of 43 chosen), the output that of plain
decoding.

Measured (cloud x86, 4 threads, Gemma 4 E2B Q4_K_M with Google's E2B assistant,
converted to F32, greedy): output the same as plain decoding; with the self-check held
off, 35 of 45 drafted tokens were chosen, and the drafts equal llama.cpp's at 17 of the
20 prefixes both drafted after (51 of 60 tokens). Gemma 4's passes read each matrix once
for all their tokens (`g4_steps`, the same bits as a token at a time), but its products are
bound by arithmetic here, not reading: with `--act 8` a pass of 5 costs about 3.9 steps, so
a draft still does not pay and the self-check turns it off (64 tokens: 12.1 tok/s with the
assistant against 15.8 plain). llama.cpp gains with it on this box (19.3 tok/s against
13.1 plain). Prompts gain: 145 tokens with `--act 8` 16.4 tok/s a token at a time, 33.1 in
passes (cloud x86, 4 threads); without `--act 8` the passes gain nothing on this box.

**The model's own multi-token prediction blocks.** `--helper mtp` drafts with the blocks
that Qwen 3.5 and 3.6 (`qwen35`, `qwen35moe`) and GLM 4.5 and later (`glm4`, `glm4moe`)
files keep after their layers (`nextn_predict_layers`; [src/llm/mtp.ail](../src/llm/mtp.ail)),
which the main pass leaves out, as llama.cpp's `--spec-type draft-mtp` runs them. Files
that keep the blocks in a sidecar (llama.cpp's `mtp-MODEL.gguf`, as ggml-org publishes
Qwen 3.5 4B and Qwen 3.6) take `--helper mtp-MODEL.gguf`. At position P the block reads
token P and the main model's last hidden state at P - 1 after its final norm, each
RMS-normed, joined, through `eh_proj`, then its one layer with a cache of its own and its
norm; its state gives the logits through the head, and the next drafted position reads it.
It runs in turn with the main model (CPU decode). A draft scores the head's first 32,768
rows (`MTP_ROWS`; BPE vocabularies keep their frequent tokens first) and the prefix's
tokens past them, or the whole head while more than about one in six of the last tokens
was new to both (Chinese, say); `--helper-head N` sets the rows. A proposal ends when the
chance that all of it is chosen falls under 60% (`MTP_ALL`). The drafts go through the usual
checked pass and the self-check, so output is the main model's alone.

What decides whether it pays is the check: a pass of 3 tokens has to cost well under the
2 to 2.5 tokens it brings. Three things keep it cheap for Qwen 3.5. A refused draft goes back
to the state the pass started from (`GdnState.un`), not to a copy up to 31 positions back.
Between the products each value head's work over the pass is one task (`gdn_run32`), written
into lists of the pass before. And with an AIL whose `rows_q8_0_s` has the kernels for 2 to 7
tokens (`rt.vec_rows4q8t_*`, x86-64), a Q8_0 product of 2 tokens costs about 1.7 of one
token's instead of 4. Compare plain and drafted runs with `tools/draftbench/mtp/mtpbench.py`.
Where a pass costs more than it brings, the self-check turns the blocks off.

## Language models on an NVIDIA card

On CUDA and on Vulkan `--gpu-token stdh` and `stdf` run a GGUF model on a plan of their own (`src/llm/gnv.ail`, kernels in
`src/llm/gnv_msl.ail`) where it takes the model, else on `std.gpu.token`'s. The load turns the matrices on the card into rows
of four, up to 8 greedy tokens are made in one run without the host, and a prompt is read on the tensor cores in passes of up
to 1,536 tokens.

- It takes models with RMSNorm and a gated feed-forward (Llama, Mistral, Qwen 2 and 3, SmolLM, Gemma 2 and 3 with their windows,
  later norms and soft caps, OLMo 2, Granite, MiniCPM, Hunyuan), those with LayerNorms and plain feed-forwards, also both sublayers of one
  input (GPT-2, GPT-NeoX, StarCoder 2, Falcon, StableLM 2), and matrices in Q2_K to Q6_K, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS, MXFP4, F16 and BF16.
  Q4_0, IQ4_NL and IQ4_XS stay at 4.5 bits a weight on the card.
  With experts too (`src/llm/gnv_moe.ail`): Granite 3.1's, OLMoE's, Qwen 3's, with a shared expert where the file has one, also
  one with a gate (Qwen 2 MoE), and gpt-oss's with its sinks. It does not take groups of experts, experts with a norm after them, ALiBi, heads that
  are no multiple of 32 numbers wide (Phi 2), IQ1 to IQ3 or MLX directories. `AIL_LLM_NV=1` says why a model is not taken, `AIL_LLM_NV=0` turns the plan off.
- The cache starts with room for 4,096 positions (`AIL_LLM_GPU_START`) and grows with the text, up to what `--gpu-ctx`'s
  default allows. Where the card has no memory left the generation goes on on the CPU.
- The numbers are not the CPU's bits; the greedy tokens were the CPU's on the checked prompts.
- For measuring: `AIL_LLM_NV_TIME=1` prints the time of each run, `=2` also that of each kind of job in a prompt's passes;
  `AIL_LLM_NV_PASS` is the longest pass, `AIL_LLM_NV_HALF` the columns summed in half precision before they join the full sums
  (0: none), `AIL_LLM_NV_SPLIT` the least width of a matrix's column pieces in short passes (0: none), `AIL_LLM_NV_ASG`, `_AH`,
  `_AK` and `_QG` the attention's threadgroups, `AIL_LLM_NV_WARM=0` leaves out the first runs at the load.
- `embed --gpu` and rerankers make their attention in the same tiles on a card with tensor cores; `AIL_LLM_ENC_CARD=threads` makes it a
  thread a query instead, `=tiles` takes the tiles without tensor cores too.

## Recurrent and hybrid models on the GPU

`--gpu-token hyb` (`stdf` and `stdh` mean the same for these models) runs whole tokens and prompts of up to 256 tokens a pass
on the GPU (`src/llm/ghyb.ail`, `src/llm/ghyb_rwkv.ail`, `src/llm/ghyb_rwkv6.ail`): Mamba, Falcon Mamba, Mamba-2, Granite 4.0 H, Falcon-H1, LFM2,
Nemotron-H, RWKV 6, RWKV 7 and ARWKV 7, and the latent attention of DeepSeek 2 and 3, GigaChat 3 and MiniCPM3 (`src/llm/ghyb_mla.ail`), LFM3, Spark-X 2.5, Nanbeige's repeated layers and K2-Horizon's dense files, with experts too (`src/llm/ghyb_moe.ail`: Granite 4.0 H, LFM2, DeepSeek), ZAYA1 (`src/llm/ghyb_zaya.ail`), and GGUF files of Qwen 3.5, Qwen 3.5 MoE and Qwen3-Next (`src/llm/ghyb_gdn.ail`: gated delta nets, gated attention, the shared expert's gate). It also runs decoders that only an option keeps
from `stdh`'s own plan (`src/llm/ghyb_attx.ail`, `src/llm/ghyb_opts.ail`): a sink a head, capped scores, windows in chunks, ALiBi, head counts a
layer, clamped queries, keys and values, norms of them after the rotation or with a head's own weights, biased and weightless LayerNorms, ReLU and
GELU MLPs. So Hunyuan, Maincoder, OLMo, OpenELM, MPT, DeciLM, Chameleon, DBRX, Ling 2, Flint, Laguna, MiMo 2, Muse Glimmer and SenseNova U1
run there, and so do mixtures whose experts are of their own kind (`src/llm/ghyb_moe.ail`): with a bias on the router's logits, a limit on the
gate, experts without a gate, in a latent width or in chunks, each scaled, or beside a dense MLP (Grok 2, Arctic, Llama 4, Cohere 2 MoE, Phi 3.5
MoE, GroveMoE, Maion-Coder, Step 3.5, Nemotron-H with experts). Qwen 4 runs there too (`src/llm/ghyb_q4x.ail`): its residual
streams, the attention over the blocks that each token picks, and the n-gram layer; the usual IQ4_XS files have no product on a Mac's GPU yet and
stay on the CPU. Inkling 2 runs there as well (`src/llm/ghyb_ink.ail`), looped or not: its attention over depth, its convolutions of keys, values and
outputs, its bias by distance and the messages between the passes of a loop. These run there as well:

- attention over the positions or blocks that an indexer picks (`src/llm/ghyb_dsa.ail`, `src/llm/ghyb_mm3.ail`): DeepSeek 3.2, GLM 5, Mistral
  Large 4, dots.llm3, Hy 4, Mallard, MiniMax-M3 and Maxwell; over compressed positions (`src/llm/ghyb_ds4.ail`): DeepSeek 4 and 4.1;
  ERNIE 5.5 (`src/llm/ghyb_ern.ail`), which has both;
- residual streams with maps (`src/llm/ghyb_mhc.ail`): Xing 4, GLM 5.3 Flash and Hy4-Flash with its n-gram memory (`src/llm/ghyb_engram.ail`);
- delta attention (`src/llm/ghyb_gdn.ail`): Kimi Linear, Ling 3, Kimi K3 and K3.1 with their mixes over depth (`src/llm/ghyb_k3.ail`), Raon-1 and
  Raon-1 nano (`src/llm/ghyb_raon.ail`), NemoChonk (`src/llm/ghyb_nemo.ail`) and Quokka; MiniMax-Text-01's decaying sums (`src/llm/ghyb_mm01.ail`);
- layers that repeat (`src/llm/ghyb_loop.ail`): HRM-Text and SenseNova Loop;
- layers whose residual or norms are of their own kind (`src/llm/ghyb_res.ail`): Ergo, Muse Spark, Beam, Ricursive, Talkie, BitNet and
  PLaMo 3; PLaMo 2's mixers, Jamba, Quark (`src/llm/ghyb_quark.ail`) and Granite Switch's adapters by token (`src/llm/ghyb_gsw.ail`);
- Olala's Mamba-3 layers and its attention over turned states (`src/llm/ghyb_ola.ail`); Metis 1.6, whose passes each have their own caches and
  which looks its earlier passes up in a memory (`src/llm/ghyb_met.ail`).

What a layer has follows from the file. The recurrent states are in single precision and read and
written once a pass, the keys and values in half (in single in Inkling 2's looped form, whose passes add half's errors up, and the keys that an indexer scores).
Kinds with an indexer or a mix over depth (DeepSeek 3.2, GLM 5, Hy 4, MiniMax-M3, Kimi K3) keep keys, values and the latent's matrices in single
where 8,192 positions of them fit in 1 GiB or an eighth of the file (`src/llm/ghyb_kv.ail`; `AIL_LLM_HYB_KV=f16` or `f32` chooses); the cache grows as with `--gpu-token q35`, and `--prefix-file` and kept starts
work the same way. Its numbers are not the CPU's bits; its greedy tokens were the CPU's on the checked prompts (see
[ARCHITECTURES.md](ARCHITECTURES.md#on-the-gpu-the-recurrent-layers)). K2-Horizon's files with routed values, RWKV 6 in a Qwen 2 model (`rwkv6qwen2`) and
biased matrices beside recurrent layers stay on the CPU, which says why. It needs SIMD groups of 32 lanes and heads
of 32, 64, 128 or 256 numbers.

`tools/gpu_kinds.sh` makes a small file of random weights for each of these kinds and compares the GPU's text with the exact CPU mode's.

`AIL_LLM_HYB_PROF=1` prints each stage's time a pass, each job run alone, `=2` what each stage costs the whole run (its tokens are then not right), `AIL_LLM_HYB_PASS=N` sets the tokens of a pass, `AIL_LLM_HYB_TILES=0` makes
a prompt's products one token at a time, and `AIL_LLM_HYB_STACK=1` copies the matrices that read the same input into one.
`AIL_LLM_HYB_ATTP="HEADS PARTS"` sets how a written token's attention is spread: the query heads a threadgroup and the parts of the
positions (1 to 32); `AIL_LLM_HYB_ATTP=0` gives each key head one threadgroup, as with eight key heads or more on
Metal. On CUDA and Vulkan one query head is a threadgroup and the parts are as many as fill a card of 46 processors, 8 at most.
A group of lanes takes four positions at a time there; `AIL_LLM_HYB_ATTB=1` makes it one.
On Metal the next token's step is encoded while this one runs (`src/llm/gahead.ail`), on CUDA and Vulkan the list of a step's jobs
is made once for all positions; `AIL_LLM_HYB_AHEAD=0` turns both off. `AIL_LLM_OWN_TIME=1` prints how long each step's launches and the
wait for the card take there.
On CUDA and Vulkan a step has fewer jobs than elsewhere (`src/llm/gkprod_lean.ail`): a product adds to the residual itself and the one
after it norms its own input; an attention makes its own query, key and value from their product
(`src/llm/ghyb_attq.ail`); `AIL_LLM_NV_LEAN=0` turns both off. Where a step needs nothing but its token, up to 8 greedy tokens are made
in one run, each step taking its embedding row from the packed table on the card; `AIL_LLM_OWN_STEPS=1` makes one a run.
On CUDA and Vulkan these plans, Gemma 4's and Dory's pack their matrices and multiply as the plan for NVIDIA cards does
(`src/llm/gkprod_nv.ail`), gate, up and the activation in one product; the routed experts stay in the file's blocks. Hybrid kinds and
Gemma 4 also make a pass's attention in that plan's tiles (`src/llm/gnv_attw.ail` for heads of 512 numbers), a token's in parts on all
of the card, a delta net's pass with kernels of its own (`src/llm/gnv_gdn.ail`), and take up to 1,024 tokens a pass there, not 256. The card unpacks a pass's rows of the embedding table
and of Gemma 4's per-layer table (`src/llm/gkrows.ail`), where they are in Q4_K, Q5_K, Q6_K or Q8_0.
`AIL_LLM_NV_TILES=0` turns the attention's tiles off, `AIL_LLM_NV=0` all of it. With `AIL_LLM_NV_FOLD=1` the product after
a token's attention adds the attention's parts itself (off until it is timed).

## Gemma 4 on the GPU

`--gpu-token gem` (`stdf` and `stdh` mean the same for these models) runs whole tokens and prompts of up to 256 tokens a pass on
the GPU (`src/llm/ggem.ail`): Gemma 4's decoders, the mixture of experts (26B A4B) among them, with their window and global layers, per-layer inputs and the
layers that read an earlier layer's keys and values. Of a prompt only the last token goes through those last layers, as on the
CPU. Gemma 3n (`src/llm/ggem3n.ail`) runs on the same plan, with its four streams, LAuReL and activation sparsity. The table of
per-layer embeddings stays in the file and is read a row a token by the CPU. Cache, `--prefix-file` and kept
starts are `--gpu-token hyb`'s. Its numbers are not the CPU's bits; its greedy tokens were the CPU's on the checked prompts (see
[ARCHITECTURES.md](ARCHITECTURES.md#on-the-gpu-gemma-4)). It
needs SIMD groups of 32 lanes. `AIL_LLM_GEM_PROF`, `_PASS`, `_TILES`, `_STACK` and `_AHEAD` are the `AIL_LLM_HYB_` switches above.

## Loop counts (Dory 2.0)

A Dory 2.0 file (`dory2`) runs its middle layers up to 4 times over for each token. More loops cost
time and give better answers; the model's authors advise 2 to start with, 1 for speed and 4 for hard
or agentic work. The published files say 4, which is what runs when nothing else is asked.

- `--loops N`: the count, from 1 to the most the file allows (`loop_conditioning.max_loops`), on the
  command line and for `serve`, where it is the count of requests that name none.
- `"num_loops": N` in a request of `serve` (also inside `"vllm_xargs"`, where vLLM reads it): this
  request's count. Requests of different counts run at the same time and share passes; each gives the
  tokens it gives alone. A kept prompt serves only requests of its own count. `--hello` says `loops`
  and `max_loops`.
- `--loop-kv last_loop`: the loops of an attention layer share one cache, which keeps the last loop's
  keys and values, so a longer text takes no more memory at 4 loops than at 1 there; `per_loop` keeps
  one each. The default is the file's. The answers of the two differ a little. In `last_loop` a
  prompt's tokens see each other's keys of their own loop and those of an earlier pass of the last
  loop, as in llama.cpp and vLLM, so where a prompt is split (a kept start, slices beside other
  requests, `--stepwise`) can change the numbers slightly; `per_loop` has no such dependence.
- `--helper loop` (or `loop:N`): the model drafts with 1 (or `N`) loops and checks the drafts at the
  request's count, vLLM's `loop_draft`. The output is the same, as with any helper; it reads the
  prompt twice, and rests when it does not pay. Requests of no more loops than it drafts with run
  without it.

Prefix and memo files belong to one count and cache mode.

`--gpu-token dory` runs whole tokens and prompts of up to 256 tokens a pass on the GPU
(`src/llm/gdory.ail`), at any count of loops and in both cache modes. `stdf` and `stdh` mean the same
for this model. The weights are on the device once, whatever the count; the recurrent states and the
caches are in half precision, one set for each loop. Its numbers are not the CPU's bits: the greedy
tokens were the CPU's on the checked prompts. In `serve`, requests go one after another, each with its
own `num_loops`; kept starts, `--prefix-file` and `--prefix-dir` work as with `--gpu-token q35`, each
for one count and cache mode. It needs SIMD groups of 32 lanes, an adapter rank that is whole blocks
of its format, and matrices without biases but for `state_update`; otherwise the CPU decodes and
says so. `--gpu-layers exact` runs the products alone on the GPU, to the CPU's bits, and
`--gpu-head exact` the output head. `--helper loop`, `--kv i8` and `--act 8` are the CPU's.

The Q6_K file on 4 threads of a cloud x86 box, a prompt of 363 tokens, then 24 tokens (two runs each,
`--act 8 --no-lookup`; llama.cpp's branch at 98738892, CPU build):

| loops | prompt tok/s | llama.cpp | generation tok/s | llama.cpp |
|---|---|---|---|---|
| 1 | 65.6-67.7 | 59.8-59.9 | 11.1-12.0 | 6.5-6.7 |
| 2 | 44.1-44.7 | 39.2-40.1 | 7.8 | 4.4-4.5 |
| 4 | 26.2-27.0 | 24.9 | 5.2-5.3 | 2.9 |

The same file with `--gpu-token dory` on an M2 with 8 GB, a prompt of 467 tokens, then 64 tokens
(`--no-lookup --gpu-ctx 1024`, 2026-12-31, the file in memory from an earlier run, medians of three
runs; llama.cpp's branch at 98738892 with Metal, the same day):

| loops | load | first token after | prompt tok/s | llama.cpp | generation tok/s | llama.cpp | peak footprint |
|---|---|---|---|---|---|---|---|
| 1 | 0.8 s | 2.7 s | 242 | 252 | 25.8 | 24.7 | 0.35 GB |
| 2 | 1.0 s | 3.9 s | 167 | 173 | 17.7 | 17.2 | 0.40 GB |
| 4 | 1.4 s | 7.8 s | 106 | 107 | 11.0 | 10.7 | 0.53 GB |

The footprint leaves out the file's own pages, which stay mapped: up to 3.6 GB were resident. With
less memory free than that the file is read from disk again and again, and a token takes seconds. A
part was read again in these runs too, most at 4 loops.
On macOS a model file in one piece stays in the system's file cache after a run on the GPU, so the
next start does not read it again; the system takes that memory back when other programs need it.
`AIL_LLM_DORY_STACK=1` copies the matrices that read the same input together: 1 to 3% faster
generation for 0.9 GB more memory and 2 to 3 s of load.

## The checker gate, an opt-in mode (`--gate`)

Off unless asked for. With `--gate` each finished line of generated AIL is checked by
`ail check --json` on the program so far, closed with `todo` holes. A certain fix from the
checker is spliced in (the KV cache cut back to the first changed token, the corrected text
fed as forced tokens); otherwise the token where the error starts is banned at its position
and decoding goes on from there. At most 3 repairs a line and 6 bans a generation. Without
`--chat` the prompt's text is the start of the program; with it the output alone is.

```sh
./run.sh MODEL_DIR "$(cat part.ail)" --gate -n 200 --stop-block
tools/gate/run.sh MODEL_DIR     # 20 tasks: the gate against a re-prompt (docs/GATE.md)
```

`serve --gate` runs every greedy request this way (a request's `"gate": false` turns it
off; a sampling request runs without it) and sends the output as one piece before the
`done` line; the chat window's *Checker gate* option uses it.

Greedy on the CPU decode path only: sampling flags are refused; drafts, memos and the helper
are dropped with one line; `--gpu-token` runs without the gate and says so. The output is
printed whole at the end (a repair may change an earlier line), then `gate:` lines on
standard error. With no error the tokens are plain greedy decoding's. The `ail` it runs is
`AIL_LLM_AIL`, else `AIL`, else the pinned `.ail-src/ail` that `./run.sh` clones, else `ail`
on the `PATH`. Details and the measurement (4 of 20 outputs check clean plainly, 15 of 20
gated, on a model not trained on AIL, measured 2026-11-29 on the first version):
[GATE.md](GATE.md).

## Checker-guided decoding, an opt-in mode (`--check-guided`)

Off unless asked for. With `--check-guided` each pick inside AIL code is masked to the
tokens whose text keeps the program viable: some text after it can still make a program the
grammar accepts. The judge is level 1 of the compiler's own guide (kksimp/ail ADR 1472,
`compiler/guide`: the compiler's lexer and the checked grammar), so it is sound: text that can
still become a program that checks is never ruled out. Names and types are not judged.

```sh
./run.sh MODEL_DIR "Write an AIL program that prints the first 15 Fibonacci numbers." --chat --check-guided -n 300
./run.sh MODEL_DIR "$(cat part.ail)" --check-guided -n 200 --stop-block   # continue an AIL file
tools/guide/run.sh MODEL_DIR    # 10 AIL-writing prompts: `ail check` pass rate and tok/s, plain against guided
```

- **What is code.** Without `--chat` the output continues the prompt's text (with `--ids`,
  its tokens' text) as one AIL file. With `--chat` only the answer's fenced code blocks are
  code (a block opens at a line that starts with three backquotes, with any tag, and closes at
  the next); the prose around them is free. `--guide-all` takes the whole answer as AIL.
- **The mask.** The pick is the largest logit among the legal tokens (ties to the lower id, as
  greedy has it). A token is judged on its whole text, so one that spans several lexemes or
  ends inside one (`(x`, `pri`) is judged right. The model's own greedy pick is asked first
  (the cheap one-lane head); only when the guide refuses it are the full head's logits read, in
  logit order, after a filter on the first byte that is not a blank. An end of generation is
  legal only where the program may end; in a chat block, so is the closing fence. A backquote,
  `$`, `;`, `\` or a non-letter outside ASCII is refused outside strings and comments (the guide
  itself answers "anything may follow" where the lexer cannot read the line). When the text
  is already broken (the prompt's own code, say) nothing is masked.
- **Forced runs.** When the guide says only one text can come next (`n` after `for x i`), its
  tokens are appended without a head and fed with the pick in one pass, a draft always
  accepted. `--guide-no-force` turns it off.
- **Head rows.** When the filter leaves at most 2048 tokens (`AIL_LLM_GUIDE_ROWS=N` sets it),
  only their rows of the head are computed, by the greedy pick's exact kernel (the MLX 4-bit
  and the GGUF heads the pick handles; not with `--act 8`, `--full-head` or a GPU head).
  `--guide-no-rows` turns it off.
- Greedy on the CPU decode path only, like `--gate` (sampling is refused; drafts, memos and the
  helper are dropped with one line; `--gpu-token` runs unguided and says so). `--gate` and
  `--check-guided` are two modes: give one. The output streams as usual, then `guide:` lines
  on standard error: picks in code and how each was made (the model's pick legal, head rows,
  masked, nothing legal), forced tokens, and the guide's calls and time.
- `serve --check-guided` runs every greedy request this way, streamed (a request's
  `"guided": false` turns it off, `"guide_all": true` guides a chat's whole answer). Over
  standard input only, as `--gate`. `ail-llm gate MODEL_DIR FILE.ail guided` runs the gate's
  20 tasks guided (tools/gate).
- **Building.** The guide comes from the pinned AIL source: `./run.sh` copies its level-1
  files (`guide.ail`, `chart.ail`, `grammar.ail`, `grammar_text.ail`) into `build/guide-lite`
  as a package of its own, with the `load` cache taken out (src/ail.pkg names it). Linking the
  whole `ailc.guide` does not build natively yet: it pulls in the compiler's `mir`, whose
  enum variants `Atomic` and `Mutex` the native build takes for the std constructors
  `Atomic(v)` and `Mutex(v)` that ail-llm and std.neural call (kksimp/ail issue to file).

Measured 2026-12-12 (cloud container, 4 shared cores under a load average near 20 from other
jobs, so times are only comparable arm against arm; the public 4-bit MLX 1.5B coder model, not
trained on AIL; a pass rate is `ail check` with no error on the answer's first code block):

| set | plain greedy | `--check-guided` | outputs the mask changed |
|---|---|---|---|
| tools/guide: 10 chat prompts, 300 tokens at most | 4 of 10 check clean | 4 of 10 | 3 (`[int]` and `struct Point(x int, y int)` refused; each then failed on a later checker error) |
| tools/gate: 20 continuations, 120 tokens (`ail-llm gate ... plain` / `guided`) | 4 of 20 | 5 of 20 | 3 (`!x` and `\|\|` refused; one output went from 1 error to 3) |

- **Cost.** 0.24 ms of guide calls a token on the chat set (209 ms for 862 tokens) and 0.49 on
  the continuations (341 ms for 693), one `follow` and one `viable` call a token where the
  model's pick is legal (it was in 1,520 of 1,528 picks in code); 0.06 to 0.13% of decode
  time. Building the guide's grammar and the token table: 50 to 180 ms before the first token.
  tok/s with and without the mode are the same within the box's noise (2.47 against 2.42 and
  2.73 on the chat set; 2.58 against 2.60 on the continuations).
- **Forced runs** fired 0 times in 1,555 generated tokens: the guide forces the rest of a word or a lone
  symbol, and the model's BPE token already holds it (` in`, not `i` then `n`).
- **Head rows** never ran: after nearly every token of code a name, `.`, `(` or a number is
  legal, so the filter keeps tens of thousands of tokens; the sets were never under 2,048 (the
  first-byte buckets of `.` alone hold 6,141 tokens). With the limit raised to 40,000 (one chat prompt), the 3 picks that fit averaged 24,348 rows, and
  `exact_rows` took 205 ms against 44 ms for the one-lane greedy pick of the whole head.
- **What it cannot catch.** Every remaining error is the checker's, not the grammar's: names
  (`xs.len()`, `int?.is_none`), `mut`, types, and forms the grammar file accepts that the
  parser refuses (`else if`, `f"..."`, `x in xs`). Level 1 of the guide judges syntax only, so
  on this model the mask mostly leaves greedy decoding's output alone; the checker's levels
  (`check_prefix`, `names`, `expected`) are what would move the pass rate, and they need the
  whole `ailc.guide` (blocked natively, above).

## Memo files

`--memo FILE` keeps a file of greedy continuations: for each token prefix a run has seen,
the token that followed it (16 bytes a token, appended after each run). Greedy output is a
function of the weights, the modes that change the numbers (`--kv`, `--act`) and the prefix
ids, and AIL gives every machine the same bits, so the file's header pins the weights'
SHA-256 and the modes and the file serves any run, on any machine, with the same ones. A
run reads the tokens the file knows after its prompt (also when the prompt is an earlier
prompt plus part of its output) and uses them as a draft: the model checks each one, so a
stale or damaged file costs time, never output. `--memo-trust` emits them instead, with no
model work at all; past the file's end the prompt and those tokens are fed in blocks and
generation goes on. Greedy only: with sampling the file is not used. The server takes
`--memo FILE` or `--memo-trust FILE` at startup ([src/llm/memo.ail](../src/llm/memo.ail)).
On the 1.5B coder model (edit prompt, 225 tokens, 4 shared cloud cores): a second run of
60 tokens took 2 model passes as a draft instead of 59, and none trusted (the prompt is not
fed either); 120 tokens over a memo of the first 60 drafted those 60 and decoded the rest;
the ids were those of plain decoding every time.
The cross-machine claim rests on `./run.sh samebits` giving the same hashes on x86-64 and
ARM64.

## Serve

`serve` keeps the model, tokenizer and KV cache loaded for an editor that sends nearly the
same prompt on every keystroke. Each request keeps the longest common prefix of token ids
with what the cache holds, cuts the cache back to it and feeds only the rest, so a typed
character costs one or two tokens instead of the whole prompt. Up to six new tokens go
through the one-token path, which is faster for so few than a block. The engine also keeps
up to 32 earlier caches (four where recurrent states are kept on the GPU), so that many
chats go on without reading their history again. Together they hold at most 4,096 positions
or a sixteenth of the machine's memory, whichever is more (28 KiB a position in half
precision, 112 KiB with `--kv f64`, for a 28-layer model with two 128-wide KV heads), and at
most an eighth of it (at least 256 MiB) in recurrent states. `AIL_LLM_MEM_MB` gives the
memory to go by where a container has less than the machine. They are saved whenever a request would throw away 32
positions or more, so an undo after a mid-prompt edit, or a request from another file,
reuses its old prefix. Greedy output is a function of the ids before it, so the engine
also remembers its last greedy answer: a request that is the same prompt plus some of that
answer (the user typed what was suggested) gets the rest from memory, with no model work
until the answer runs out. The cache is kept in blocks of 16 positions, and caches share the
full blocks of the prefix they have in common, so a saved cache costs only the positions
after the point where it differs. Greedy output is identical to a fresh run (`./run.sh trace`
checks it).
A hybrid model (gated delta nets) also keeps copies of its recurrent state with each cache, about 0.5 GB with a 4B
model: beside the active cache these may take an eighth of the machine's memory, at least 1 GiB, and the newest is
always kept.

With `--http`, the engine works ahead between requests (`--ahead N`, 64 tokens by default,
`--ahead 0` off). It keeps decoding the last greedy answer past its end, and it prefetches
the likely next request, prompt plus shown completion encoded again ("accept"), into a cache
of its own with the first tokens after it. A request that asks for more, or that accepts and
completes again, then gets those tokens with no model work. The work goes one pass at a time
(one token, or three of the accepted text); a task accepts the connections and the engine
looks for a waiting request after every pass, so a request waits at most one pass.
Everything computed ahead is what the request would compute itself (`tools/ahead.py` checks
it and times it). Over standard input `--ahead` is accepted but does nothing.

`--http` decodes concurrent requests together. Between passes the engine takes every request
waiting and feeds its prompt (the first one takes the active cache with the prefix logic and
the memo; the others get a sealed copy of the saved or live cache that shares the most with
their prompt; while others are live, prompts are fed between their passes, 64 ids for each
live request in all: 64 of the prompt that came first and the rest of the shortest, so that
short prompts are answered before the last long one is read; a beginning that several waiting
prompts share is read once; each prompt's first token is sent as soon as its last id is read, before
the next prompt or pass), then runs one pass over the weights for all live requests (`steps_streams`:
up to 5 tokens exact, 16 with `--act 8`, each request on its own cache and with its own
seeded sampler). Spare token slots of a pass go to drafts from repeats, one at a time to the
request whose next drafted token is likeliest to be chosen, while that raises the tokens a
pass is expected to give for its cost. A request alone is decoded exactly as before (the same
passes and drafts), work ahead runs only when no request is live, and every answer is token
for token the one the request gets alone (`./run.sh samebits` checks it; `tools/share.py`
measures K clients, solo against shared).

With `"stream": true` the answer comes as Server-Sent Events, in the OpenAI form: a `data:`
line with the next piece of `choices[0].text` after each pass, a last one with
`finish_reason`, `ids` and `usage`, then `data: [DONE]`. Where a damaged model file gives no usable
scores, the answer is an error with status 500 (in a stream that is already open, an event with
`error`, then `data: [DONE]`) and the server goes on. A request whose client leaves is
stopped at the next piece, and a client that reads nothing for 2 seconds while its socket is
full is dropped. A client that reads slowly or not at all holds up nobody else: what a stream
has past its first 16 KB (some 80 tokens), and every other answer longer than that, a task of
its own writes, which looks for new text every 15 ms.

One JSON object per line on standard input:

```json
{"id": 1, "prompt": "fn fib(n int) int", "max_tokens": 32, "stop": ["\n\n"], "stop_line": false}
```

`"ids": [..]` may replace `"prompt"`. The answer is a line `{"id": 1, "token": "..."}` per
piece of text as it is generated, then `{"id": 1, "done": true, "text", "ids", "finish",
"prompt_tokens", "reused_tokens", "ms_first", "ms_total"}`, or `{"id": 1, "error": "..."}`.
`finish` is `eos`, `stop`, `length` or `cancelled`; a model file so damaged that it gives no usable
scores is answered with `error` (a one-shot command says so and ends with exit code 1). The stop rules are those of the command
line: `stop` strings, `stop_line` and `stop_block`. Decoding is greedy unless the request
names `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty` or `seed`; the others then
come from `generation_config.json`; `"sample": true` samples with those defaults alone (the
command line's `--sample`). `"stepwise": true` feeds the prompt one token at a time (the same
cache and logits; the default is the server's `--stepwise`), and `"helper": false` keeps the
`--helper` model out of the request.

OpenAI's and llama.cpp's sampling members work too, and each makes the request sample unless
`temperature` is 0: `presence_penalty` and `frequency_penalty` come off a token's logit once and
once a use, over the last `repeat_last_n` tokens (64; 20 with `"sample_order": "mlx"`; -1 for
all), and `logit_bias` adds to the logits of the tokens it names, by id or by text (`{"id": bias}`
or `[[id or text, bias], ..]`, `false` bans one). `"ignore_eos": true` goes on to `max_tokens`. A
member that is null counts as not named.

`"logprobs": N` (chat: `"logprobs": true, "top_logprobs": N`) gives each output token's
`{"id", "token", "bytes", "logprob"}` and those of the N likeliest in `choices[0].logprobs.content`,
of the model's own probabilities (before bias, penalties and temperature); a stream has them in the
event of the text they made. Such a request computes every logit, on the CPU, and drafts as others
do.

With `--http ADDR` the same engine answers
`POST /v1/completions` (the same members, `prompt` text or token ids) with
`{"choices": [{"text", "ids", "finish_reason"}], "usage": {..}}`, whole.
A request whose body is larger than 4 MiB is answered with status 413 before it is parsed;
`--max-body MIB` (1 to 16) sets another limit, for embedding, decision and T5 models too.

`POST /v1/chat/completions` takes OpenAI's chat request (`messages`, `tools`, `max_tokens` or
`max_completion_tokens`, 4096 without either, and the members above) and answers with the message
taken apart: `content`, the model's thoughts in `reasoning_content`, and `tool_calls`, with
`finish_reason` `tool_calls`. How a model writes its calls and thoughts is learned from its chat
template, by rendering a turn whose parts are known (`src/llm/calls.ail`), so a new model needs no
code. A call of a tool the request doesn't have stays in `content`. With `"stream": true` thoughts
and content come as `chat.completion.chunk` events while they are written, held back only where a
marker may have begun, and each call whole at the end (`--gpu-token` sends all of it at the end).
`tool_choice` may be `auto`, `none`, `required` (the answer must call a tool), a function or
`allowed_tools`; `"parallel_tool_calls": false` allows a forced answer one call only. Send the
message back in `messages` with the tool's result (`{"role": "tool", "tool_call_id", "content"}`) for the next
turn.

An answer can be bound to a form, and then every token follows it (`src/llm/grammar.ail`):

| Member | The output is |
|---|---|
| `"response_format": {"type": "json_object"}` | a JSON object |
| `"response_format": {"type": "json_schema", "json_schema": {"schema": {..}}}` | JSON of that schema (`src/llm/schema.ail`): objects with their keys in the schema's order, arrays and tuples, `enum`, `const`, `anyOf`, `oneOf`, `allOf`, `$ref` in the same document, the lengths of strings and arrays, the bounds of integers, `pattern`, and the formats `date`, `time`, `date-time` and `uuid` |
| `"json_schema": {..}` | the same, llama-server's name for it |
| `"grammar": "root ::= .."` | what a GBNF grammar allows (llama.cpp's notation, without its rules on token ids) |
| `"tool_choice": "required"` | a call of one of the `tools`, its arguments of the tool's schema, in the markers of the model's own chat template |

In a chat the model may think first, and the form binds what comes after the thought; `grammar`
binds the whole text. The model picks as always and picks again only when the form refuses the
token, so a bound answer decodes about as fast as a free one, with drafts, sampling and shared
passes. An answer cut off by `max_tokens` is not whole JSON. What a schema says beyond the list
above (the bounds of a `number`, `multipleOf`, `uniqueItems`, a `pattern` with a look-ahead) is not
enforced, as in llama.cpp. A grammar, a schema or the tools a call is asked of may have 256 KiB of
text.

These routes answer as llama.cpp's server does (`tools/apicheck.py BIN LLAMA_SERVER MODEL.gguf`
compares the two), all but the last at once, also while a prompt is being read:

| Route | Answer |
|---|---|
| `GET /health` | `{"status": "ok"}` once the model is loaded |
| `GET /v1/models` | the model's name, with its vocabulary, context and width in `meta` |
| `POST /tokenize` | `{"tokens": [..]}` of `content` (a text, or a list of texts and token ids). `"add_special": true` adds the tokens the model's prompts start and end with, `"parse_special": false` takes a control token's text as plain text, `"with_pieces": true` gives `{"id", "piece"}`, the piece as bytes when they are not whole characters |
| `POST /detokenize` | `{"content": ".."}` of `tokens` |
| `POST /apply-template` | `{"prompt": ".."}`, the text a chat request's `messages` and `tools` make |

An embedding model or a reranker gets a server of its own (`src/serve/serve_embed.ail`), with
llama-server's routes, answers and errors:

| route | request | answer |
|---|---|---|
| `POST /v1/embeddings` | `input`: a text, token ids, or a list of either; `encoding_format`: `float` or `base64` | `data[].embedding`, `usage` |
| `POST /embedding`, `/embeddings` | `input` or `content`, `embd_normalize` | `[{index, embedding: [[..]]}]` |
| `POST /v1/rerank`, `/v1/reranking`, `/rerank`, `/reranking` | `query`, `documents` (or `texts`), `top_n` | `results[].index`, `relevance_score`, best first |
| `GET /health`, `GET /v1/models`, `POST /tokenize`, `/detokenize` | as above | as above |

The texts of all waiting requests go through the model together, up to 16,384 tokens a pass.
One request may ask for 4,194,304 tokens and for vectors of 33,554,432 numbers together (32,768
vectors of 1,024); a larger one gets status 400 and has to come in parts.
Over standard input a line is the body of `/v1/embeddings` (or `/v1/rerank` for a reranker)
with an `id`, and its answer is `{"id", "answer"}`. Of the flags below it takes `--http`,
`--hello`, `--act exact` (exact products, as `embed --exact`) and `--gpu-token auto` (as `embed --gpu`).

The server takes the command line's model flags, at startup, for every request:

```
ail-llm serve MODEL_DIR [--http ADDR [--max-body MIB]] [--prefix FILE]... [--kv f64|i8] [--act 8|16|exact]
    [--q6 fast] [--bf16-fold kernel|ail] [--full-head] [--stepwise]
    [--loops N] [--loop-kv per_loop|last_loop] [--gate | --check-guided]
    [--gpu-head exact|greedy|exact-msl|greedy-msl|f32] [--gpu-layers exact] [--gpu-moe exact]
    [--gpu-token auto|off|f32|f32-fused|f32-plain|std|std1|stdf|stdh|q35|dory [--gpu-ctx N] [--prefix-dir DIR]]
    [--memo FILE | --memo-trust FILE] [--draft-file FILE]... [--allow-draft-files] [--ahead N]
    [--helper MODEL_DIR|mtp [--helper-k K] [--helper-p P] [--helper-threads N]
        [--helper-act 8|exact] [--helper-head N] [--threads N] [--helper-force]]
    [--hello] [--cancel-file PATH]
```

- `--act 16`, `--bf16-fold kernel|ail` and `--full-head` set up the model as on the command
  line (the same tokens).
- `--gpu-head greedy` (or `greedy-msl`) computes only the largest logit, so it serves the
  requests that are greedy with no repeat penalty; while a request that samples or has a
  penalty is live, the head runs on the CPU (the same tokens for the greedy ones).
- `--stepwise` is the default of each request's `"stepwise"`.
- `--helper MODEL_DIR` and the flags after it place the helper by the command line's rule
  (Neural Engine first, then spare CPU cores, never the main model's cores unless
  `--helper-force`; stderr says where, or that there is no spare unit and no helper). The
  helper loads once and lives as long as the server; a request drafts from it while it
  decodes alone (over standard input, always; with `--http`, shared passes draft from
  repeats only), and the output is that of plain decoding. The `--hello` line says
  `"helper": true` when one was placed.
- Over standard input, the line `{"listen": "127.0.0.1:8080"}` also opens the HTTP server, on the same loaded model, and
  `{"listen": ""}` closes it. Each is answered by `{"listening": ADDR}`, with an empty ADDR and `"why"` when the address
  can't be used. Lines and HTTP requests then decode together, as several HTTP requests do; what runs one at a time
  (`--gpu-token`, a gated or guided line) waits for the others to end. On a loopback address, requests from web pages of other
  sites (`Origin`, `Host`) get status 403. The chat window's *Let other apps use it* is this.

## The music renderer (`ace-synth`)

`ace-synth` renders a song the way acestep.cpp's `ace-synth` does, with the same command
line, request JSON, progress lines and WAV files, so the music engine can run it in place
of that program (`src/media/afront_synth.ail`). It chains the text and condition encoders
(`ace-front`), the DiT (`ace-dit`, its sampler `adit_generate`) and the VAE decoder, one
model in memory at a time; source and reference audio go through the VAE encoder.

```sh
./run.sh ace-synth --models MODELS --request song.json --vae-chunk 256 --vae-overlap 32
./run.sh ace-synth --models MODELS --request cover.json --src-audio in.wav --ref-audio timbre.wav
```

Each request `NAME.json` writes `NAME0.wav` (and `NAME1.wav`... for `synth_batch_size`)
beside it. Tasks: `text2music` (with or without `audio_codes`), `cover` (source latents
through the FSQ tokenizer and back), `cover-nofsq`, `repaint` (with outpainting),
`lego` (with a region), `extract` and `complete`; `audio_cover_strength` below 1 switches to
the silence context at that step, `cover_noise_strength` starts the schedule part way, and
`repainting_start`/`end` keep the source outside the region (latents and samples).
Models are picked from `--models` by each file's `general.architecture`, as acestep.cpp does.

A run of several tracks (several requests, or a request's `synth_batch_size` seeds) does the text side of every request
first, then every track's DiT steps, then every track's audio, so the DiT is loaded once and a request's text side is
made once for all its seeds. The source and the reference audio are encoded once a run, and only once where both are the
same audio, as when a piece of a song is made again in its own sound. Each file has the bytes of a run of its own.
The files are written once every track's latents are made.

| option | what it does |
|---|---|
| `--request R.json...` | one or more requests |
| `--src-audio WAV` | source audio (cover, repaint, lego...): PCM 16/24 bit or float, any rate (resampled to 48 kHz) |
| `--ref-audio WAV` | reference audio for the timbre |
| `--vae-chunk N`, `--vae-overlap N` | the VAE's tiles in latent frames (1024, 64) |
| `--device CPU\|MTL0` | anything but CPU puts the DiT's products on the GPU (`ace-dit --gpu`); where no GPU can be opened, or it lacks the kernels, a line on standard error says so and the song is made on the CPU |
| `--parts` | each window of audio written as the VAE decodes it, so it can be played before the song is finished (below) |
| `--dump DIR` | acestep.cpp's dumps: `noise.bin`, `context.bin`, `enc_hidden.bin`, `dit_output.bin` |
| `--act f32\|8` | the text side's products (encoders, detokenizer): `f32`, the default, in single precision, near what acestep.cpp's Metal build does; `8` rounds their inputs to 8 bits as its CPU build does. The DiT is not changed by it: 8-bit activations on the CPU, single precision on the GPU. `--exact`, the old name of `f32`, is still accepted |
| `--predict-steps` | part of a long schedule's steps predicted instead of run: see the music DiT's option below. Off by default; it changes the song slightly |

With `--parts`, `NAME0.part0.wav`, `NAME0.part1.wav`... are written beside the request while the
VAE decodes, and each has a line on standard error once the file is whole:

```
[Part] 0 start=0 samples=245760 gain=1.000000 ms=21043 path=NAME0.part0.wav
[Parts] final gain 0.997719
```

`start` and `samples` are in frames at 48 kHz; the parts follow each other with no overlap and cover
the song. The first part is about 5 s of audio. With several tracks in a run the parts come after the DiT has made
every track's latents. `NAME0.wav` is the same bytes as without `--parts`. Its
level is set from the whole song, which the early parts can't know: each part has the gain of the audio
decoded so far, never above 1 and never above the part before. A part times `final gain / gain` has the
finished file's level (within one 16-bit step, where nothing clips). Lines and files come once a
request and batch entry; a song the GPU fails on is decoded again on the CPU and writes its parts again.

`--no-fa`, `--no-batch-cfg`, `--clamp-fp16` and `--adapters` are accepted and ignored. Not
yet: MP3 output (`output_format` must be `wav16`, `wav24` or `wav32`), adapters, solvers
other than Euler, and DCW; a request that asks for one fails with a message.

Against acestep.cpp on the CPU (4 x86-64 cores, same seed): the noise is bit-identical; a 10 s
song's latents are within 20 dB and its audio 16.7 dB; cover, repaint and lego, given
acestep.cpp's own source latents, 20-26 dB latents and 17-20 dB audio. Over a 3 min song
acestep.cpp's own AVX-512 and AVX2 builds differ by 4.5 dB in the audio, ail-llm from either
by 4.4 dB (diffusion amplifies rounding). Speed, 4 threads, turbo, 8 steps, 150 or 900 codes:

| song | ail-llm | acestep.cpp | acestep.cpp AVX2 |
|---|---|---|---|
| 30 s: total | 101 s | 180 s | 204 s |
| 30 s: DiT, VAE decode | 54 s, 41 s | 89 s, 79 s | 93 s, 99 s |
| 30 s: peak RSS | 2.54 GB | 3.26 GB | 3.26 GB |
| 3 min: total | 572 s | 960 s | 976 s |
| 3 min: DiT, VAE decode | 362 s, 200 s | 517 s, 423 s | 495 s, 463 s |
| 3 min: peak RSS | 2.80 GB | 3.26 GB | 3.26 GB |

That table is from `--act 8`, the default until 2026-12-22. On the Mac (M2, `--device MTL0`, turbo,
8 steps, one run each, 2026-12-22) the two modes against acestep.cpp's Metal build, SNR of its dumps:

| song | mode | text encoder, condition encoder, detokenizer | whole song | `enc_hidden` | `context` | `dit_output` |
|---|---|---|---|---|---|---|
| 30 s | `--act 8` | 1.46 s, 2.79 s, 0.80 s | 25.5 s | 30.4 dB | 56.4 dB | 17.7 dB |
| 30 s | `--act f32` | 1.53 s, 2.74 s, 0.87 s | 25.5 s | 59.1 dB | 94.1 dB | 39.3 dB |
| 3 min | `--act 8` | 1.34 s, 2.74 s, 2.64 s | 90.9 s | 30.4 dB | 56.7 dB | 15.3 dB |
| 3 min | `--act f32` | 1.46 s, 2.79 s, 3.34 s | 91.6 s | 59.2 dB | 94.2 dB | 32.2 dB |

`dit_output` is the song's latents before the VAE; the WAV files were not compared.

The peak is the DiT stage: its mapped 2.5 GB file plus the activations of one block (its MLP
in chunks of 512 tokens). The text side runs in a call of its own, so its models and
tokenizer tables are garbage before the DiT loads (`AFRONT_MEM=1` prints the live heap at
both points: 132 MB after the text side, 42 MB once the DiT is loaded).

With `--device MTL0` one task reads the models' files from end to end, in the order the song uses them, while
the text encoder computes, and a small GPU job takes the DiT's pages over before the first step
([src/media/ace_dit_warm.ail](../src/media/ace_dit_warm.ail)). A Mac with 8 GB does not keep the 3 GB from
one song to the next, so without it the condition encoder and the first step wait for the disk page by page.
M2, medians of 5 runs each: a 30 s song 15.4 -> 13.0 s, first step 2.1-2.4 -> 0.53-0.55 s, same bytes, peak memory 1.69 GB. `AIL_ACE_GPU_WARM=off` turns it off.

The text, lyric and timbre encoders and the detokenizer can run on the GPU too, each stack whole
([src/llm/enc_gpu.ail](../src/llm/enc_gpu.ail)): `AIL_ACE_ENC_GPU=on` with `--device MTL0`. It is off by default, because on
a Mac with 8 GB they pushed other programs into swap (0.4 to 1.1 GB for a 30 s song; two whole songs with the encoders on the CPU added none).
`ace-front --device MTL0` runs them alone. Products are in single
precision. `--act 8`, a GPU without the kernels or a failed run leaves them on the CPU, with a note.
`AIL_ACE_ENC_GPU` takes words: `on` (all), `text` (the encoders), `detok` (the detokenizer), `off` (the CPU, also for `ace-front`), `x` (products with half-precision inputs), `plain` (attention with
keys and values in single precision), `prof` (each stack's time).

## The music DiT (`ace-dit`)

`ace-dit` runs the music engine's 2B diffusion transformer, the flow-matching model that
turns a song's conditions into audio latents (`src/media/ace_dit.ail`), from a Q8_0 GGUF
file as acestep.cpp reads it (turbo: 8 steps, shift 3; SFT and base: more steps with
classifier-free guidance). For now its inputs are acestep.cpp's own dumps (`ace-synth
--dump DIR`): `enc_hidden.bin` (the text and lyric encoder's states), `context.bin` (the
source latents and mask, 128 channels a frame) and `noise.bin`. It writes each step's
`dit_stepN_vt.bin` and `dit_stepN_xt.bin` and the result `dit_x0.bin` in the same format,
so the two compare file by file.

```sh
./run.sh ace-dit DIT-turbo-Q8_0.gguf dump out                                    # turbo, 8 steps
./run.sh ace-dit DIT-sft-Q8_0.gguf dump out --steps 50 --shift 1 --guidance 7    # SFT with guidance
```

| option | what it does |
|---|---|
| `--steps N` | sampler steps (8) |
| `--shift S` | the schedule: `t' = S t / (1 + (S - 1) t)`, `t = 1 - i/N` in single precision (3) |
| `--guidance G` | over 1, a second pass with the null condition and acestep.cpp's APG guidance (momentum -0.75, norm 2.5, in double) |
| `--seed N` | noise from Philox4x32-10 and Box-Muller rounded to bf16, as acestep.cpp draws it, in place of `noise.bin` |
| `--noise-only` | write that noise and stop |
| `--cover-steps N` | cover mode's switch: from step N on, the context `context_switch.bin` (and the encoder states `enc_switch.bin` where the dump has it) in place of the cover ones, the null pass unchanged (`AditSwitch`) |
| `--exact` | activations in single precision (default: 8-bit, as acestep.cpp's Q8_0 products quantize them): 30 s turbo result within 40.9 dB of the f32 forward (8-bit and acestep.cpp: 15.8 dB), about 4x slower |
| `--gpu` | a step's passes on the GPU from the latents to the velocity (`src/media/ace_dit_gfull.ail`: matrices mapped from the file, f32 activations); the timestep embeddings (made once a song), the guidance and the sampler stay on the CPU. Where those kernels don't build, the layers' Q8_0 products alone (`ace_dit_gpu.ail`). `AIL_ACE_GPU_SPLIT=1` prints each step's time before, in and after the GPU's work. `AIL_ACE_GPU_COOP="mm attn"` takes the products and the attention on an NVIDIA card's tensor cores, which no GPU has run yet |
| `--predict-steps` | of a schedule of 20 steps or more, run the model for the first third of the steps, then for fewer and fewer (25 of 50), and take the others' velocities from the last two runs (`src/media/ace_dit_predict.ail`); see below |

**Predicted steps.** With guidance 7 and 50 steps, 25 runs of the model in place of 50. Between runs the velocity follows
the line through the last two; the part guidance multiplies follows its own line less far. After each run the steps
predicted before it are taken again with velocities between the two runs, which costs no run. How far the final latents
are from the same song with every step run, computed with a PyTorch forward of the same weights (bf16 products; 30 s
songs, some from three different starting noises):

| song | predicted steps |
|---|---|
| pop | 31.0, 28.3, 29.3 dB |
| rap | 32.1, 27.3, 30.9 dB |
| ambient piano | 33.6, 35.3, 32.7 dB |
| jazz trio, string quartet | 32.6, 34.1 dB |
| house, reggae | 31.3, 33.9 dB |
| country, metal | 25.9, 22.8 dB |
| punk rock, 60 s | 32.4 dB |
| country, 3 min | 30.4 dB |
| covers: folk from pop, metal from rap (with a switch halfway) | 32.2, 28.3 dB |
| repaints: 10 s of pop, 10 s of ambient piano | 22.2, 21.2 dB |

A list of 22 runs that left out more of the early steps averaged 25.9 dB on the 20 shorter songs, 16.5 on the worst. A list
that follows each song's own prediction errors did about as well as this one for the same number of runs (29.0 dB, 22.1 on the worst; this one 29.9 and 21.2).

For scale: changing the starting noise by one part in a thousand moves the rap song to 26.7 dB and the ambient one to
37.6; single precision in place of bf16 products moves the pop song to 15.2. Fewer steps in place of predicted ones make
another song: 25 steps are 4.8 dB from 50. So does predicting from the start: every second null-condition pass left out
from the first step on gives 4.7 dB.

A step is 24 layers: AdaLN from the timestep, self-attention (rope, 16 query heads over 8
key heads, every other layer a window of 128 frames either side), cross-attention to the
encoder states (their keys and values computed once a run), and a SwiGLU MLP. With
guidance the null condition is one vector repeated, so its cross-attention output is the
same for every frame and is computed once a layer. `AIL_ACE_PROF=1` prints each step's
time by stage.

Against a single-precision NumPy forward of the same weights on a 30 s song (turbo, seed
42) the first step's velocity is within 23.2 dB (acestep.cpp's 25.2 dB) and the result
within 15.8 dB, the same as acestep.cpp's (diffusion amplifies each step's rounding). SFT
with guidance 7, 10 steps: first step 31.4 dB (acestep.cpp 31.5), result 15.7 dB (20.1).
Speed on 4 x86-64 cores (the cloud box; AIL's kernels use AVX2 and VEX VNNI), acestep.cpp's
DiT at 4 threads built as is (AVX-512) and limited to AVX2:

| run | ail-llm | acestep.cpp | acestep.cpp AVX2 |
|---|---|---|---|
| 30 s, turbo, 8 steps | 47-52 s | 62.7 s | 69.3 s |
| 30 s, SFT, 10 steps, guidance 7 | 101 s | 202.5 s | 169.7 s |
| 3 min, turbo, 8 steps | 307 s | 487.2 s | 445.4 s |

Each block of a layer (self-attention, cross-attention, MLP) is a function of its own and the MLP
runs 512 tokens at a time, so only one block's lists are alive: a 3 min song peaks at 2.8 GB of
resident memory (the mapped file included; acestep.cpp's whole run 3.26 GB). Attention takes up to 32 tokens of one kv head at once, so each block of keys and values is
widened once for all their rows (the same numbers as one token at a time).

## Source separation (`demucs`)

`demucs` splits a song into four stems (drums, bass, other, vocals) with the hybrid
transformer splitter the music engine uses, read from its safetensors file: the PyTorch
package's (half precision, read in place: `955717e8.safetensors` from Hugging Face's
`adefossez/HTDemucs`, which the package itself downloads) or the MLX separator's own
(`~/.cache/demucs-mlx/htdemucs.safetensors`, the same numbers in single precision with
other names and layouts, turned into the first form on load; `src/media/demucs.ail`). A 4096-point STFT branch (real and
imaginary parts as channels) and a waveform branch each run four encoder layers, a
cross-domain transformer (five layers a branch, the middle two attending across) joins
them, and four decoder layers each give the spectrogram (inverse STFT) and the waveform
parts of each stem. The separation is the reference separators' (`apply_model` of the
PyTorch package and of its MLX port, as the engine runs it: one shift, overlap 0.25,
seed 0): the mix is shifted by a random offset of up to half a second (Python's
`random.Random(seed).randint`, so the same offset), cut into 7.8 s segments that overlap by
a quarter, and the segments are cross-faded with a triangular weight.

```sh
./run.sh demucs MODEL.safetensors song.wav -o stems          # stems/drums.wav ... stems/vocals.wav
./run.sh demucs MODEL.safetensors song.wav --f32 --raw all.f32 --verbose
```

| option | what it does |
|---|---|
| `-o DIR` | where the four WAV files go (`separated`) |
| `--f32` | 32-bit float WAV files (default 16-bit); either way each stem is divided by `max(1.01 peak, 1)` first, the reference's `rescale` |
| `--raw FILE` | also every stem's samples unscaled as little-endian `f32`, stem then channel |
| `--shifts N` | random shifts averaged (1); 0 takes none |
| `--seed S` | the shifts' seed (0) |
| `--overlap F` | segment overlap (0.25) |
| `--verbose` | each segment's time on standard error; `DM_PROF=1` times each layer |
| `--gpu` | the network on the GPU (below); where there is none, a message and the CPU |

The input is a WAV file (16, 24 or 32-bit integers or 32/64-bit float; mono is taken as
two equal channels). Another rate than 44.1 kHz (the engine renders 48 kHz) is resampled to
44.1 kHz with the windowed-sinc resampler the PyTorch package uses (julius `resample_frac`:
24 zero crossings, roll-off 0.945); the stems are written at 44.1 kHz, as both reference
separators write them. On a 48 kHz copy of the 20 s song the stems are within 5.9e-6 of
PyTorch's (julius-resampled input, SNR 104-131 dB). The MLX separator resamples with the
Mac's own converter instead, so its stems from 48 kHz input differ by that resampler's error. The products run in single precision (`scores32_f16`, the
weights' halves widened exactly), norms and the rest in double. Against the PyTorch
package in `float32` on a synthetic 20 s song (one shift, seed 0) every stem is within
2.7e-6 (SNR 100-131 dB); each layer's output is within ~1e-6 of PyTorch's.
Speed on 4 x86-64 cores (cloud, 2026-12-19), 20 s of audio, one shift:

| | time |
|---|---|
| ail-llm | 16.5 s |
| PyTorch, AVX2 only (as on the PC) | 10.4-10.6 s |
| PyTorch as is (AVX-512) | 7.9-8.3 s |

Each product runs through `dm_mm` (src/media/demucs_ops.ail), one kernel call per 128
positions; each task keeps its own buffers; the residual branches' narrow 1x1 products run
on rows padded to 16 numbers. The rest of the gap is mostly attention (`softmax_rows` in
double, about 40% of a transformer layer): with AIL's single-precision attention kernel
(`attend_f32`, pending in AIL) the same song takes 13.7-14.1 s.
On the 3 min song: ail-llm 141 s, PyTorch AVX2 only 81 s, as is 64 s.
On the PC (Ryzen 9 5900X, WSL2) at 12 threads: 20 s in 8.9 s against PyTorch's 5.9 s, the 3 min
song in 67 s against 40 s. Each segment adds its weighted share straight into the stems (kept
in single precision, as the reference keeps them), the transposed convolutions walk their input
step by step instead of holding the whole product, the MLX file's mapping is released once it is
converted and the input file's bytes die after decoding: on 4 cloud cores the 3 min song peaks at
1.39 GB with PyTorch's file (it was 3.0 GB, then 2.2 GB) and the 20 s song at 0.93 GB (1.31 GB). GELU and the gates' sigmoids run as plain passes the
compiler vectorizes. About a third of the CPU time is the product kernel itself; attention's
`softmax_rows` and its narrow (64-number) products are the largest part left.

### On the GPU (`--gpu`)

With `--gpu` (`src/media/demucs_gpu.ail`) every layer runs on the device; the STFT, its
inverse and the input normalizations stay on the CPU. A segment is always 7.8 s, so the
whole forward pass is built once at load as one list of jobs over fixed buffers, and each
segment writes its two inputs, runs that list in one submission and reads its two outputs.
The inputs and outputs are there twice: while the device runs a segment, the CPU makes the
next one's input, puts it in line and turns the one before's output into samples (one
complex FFT for both channels, the spectrograms turned frame by frame on the device).

On Metal most products run over packed weights (`src/media/demucs_gpu_pack.ail`): each threadgroup is one
SIMD group that makes 32 positions by 32 rows, its inputs and weights straight from the device, with no
threadgroup memory. The weights are packed once at load. A product ends in what follows it where that needs
no pass of its own: GELU, a gated unit, the scaled sum onto the residual. Keys and values are written in the
fragments the attention reads, so it has no threadgroup memory either. A residual branch's widening
product, 8 times as many numbers as it is made from and twice its layer's, is made twice and never stored: once for the mean and
deviation of each line, once for the norm, gate and scaled sum onto the layer.

The other products (few filters, or channels that are no multiple of 8) are `dmg_mm` (`src/media/demucs_gpu_simd.ail`): 8 x 8
SIMD-group fragments over a tile of 64 keys by 64, 32 or 16 heads, the shape of MLX's
`BlockMMA`, with a 2-D key, so the strided, dilated and 3x3 convolutions read their taps with
zero padding straight from channels-last activations and the transposed convolutions are
products over two input steps whose heads are the four output phases. Attention is `dmg_fl`,
MLX's block walk with an online softmax, so no scores are stored. A device without SIMD-group
matrices (Vulkan) runs one plain kernel for both, `dmg_conv`, with a softmax between
attention's two products. The norms, GLU, the residual branches' norm + GLU + scale, layer
norm and the adds are plain kernels, four numbers a thread where the channels allow. The
weights are the file's halves, activations f32; values that die inside a layer share buffers
by role. A segment that fails on the device runs on the CPU.

- `AIL_DEMUCS_GPU` takes words, to compare. For the packed kernels: `loose` (none of them), `nocv` (not the
  convolutions), `wide` (the residual branches' widest layer stored, as below), `fl` (not the attention), `kv16` (keys and values in half precision), `hid16` (the
  feed-forward step's inner numbers in half precision), `winN` (that step `N` tokens at a time), `trN` and `nbN` (the
  attention's rows of 8 a SIMD group, 1 to 4, and its fragments of 8 positions a block, 2 or 4; 2 of each unless given), `panN` (the
  products' strips of 32 rows a pass over all positions, 4 unless given, 0 all).
  For the others: `plain` (the kernels without SIMD groups), `half`
  (the products' keys rounded to halves in the tile), `pf` (a step's loads ahead of the
  step before's products), `ftr1` (attention's rows a SIMD group: 8, not 16), `fbk16`, `fbk64`
  (its positions a block, not 32; `fbk64` is too big for an M2). On an M2 (four rounds, 180 s) `pf ftr1`,
  the default until 2026-12-22, takes a median of 10.7 s, the default now 9.8 s, `fbk16 ftr1` 9.7 s.
- The activations share as few device buffers as their lifetimes allow: 265 MB a segment in place of
  658 MB, the same output bytes (on an M2 the peak memory footprint falls from 1.93 to 1.53 GB).
- `DM_PROF=1` prints the load's parts, each segment's times (input, device, wait, output) and the
  stems' writing, `DM_PROF=kernels` also the device time of one segment by kernel, each job run alone.
- `tools/media/demucs_gpu_sim.sh` and `tools/media/demucs_pack_sim.sh` run the Metal kernels as C++ against a
  double-precision reference on any host, for every shape of product the network has.

Against the CPU path on Mesa's lavapipe (a CPU Vulkan driver, `AIL_GPU=vulkan`: the plain
kernels), 10 s of a song (two segments): every stem within 1.1e-6 (SNR 120-130 dB; a
near-silent stem 79 dB at 7.3e-8). On an M2 (2026-12-22, quiet) a 3 min clip takes
9.8 s with `--gpu` (median of four), against 33.5 s before these Metal kernels and the overlap and 62 s on
the CPU; no 16-bit sample differs from the CPU's by more than one step.

`DM_GPU_TIME=1` prints a line a segment on standard error: the STFT with its write, the waveform
input, its write, the wait for the device and the device's own time (Metal only), reading the
outputs and the inverse STFT, in microseconds. The CPU works while the device runs, so the wait can
be the shorter. `DM_GPU_TIME=2` also runs each segment's jobs one kind at a time first and prints the
device time of each kind and product shape: read shares from it, not the total.

The CPU's products read an `f32` copy of the weights in panels (`dm_panel`, about 250 MB). It is
built only when the CPU runs the network: without `--gpu`, or at the first segment the GPU failed.

## Dereverberation (`dereverb`)

`dereverb` takes the room reverberation out of a voice recording with the band-split
RoFormer the music engine's vocal polish uses, read straight from its half-precision ONNX
file (`src/media/dereverb.ail`; the protobuf is parsed in AIL, `src/media/small_audio_ops.ail`).
The graph's own weights and tables are found by walking its nodes: 63 frequency bands of a
2048-point STFT (hop 512), each mapped to 128 numbers, 16 blocks that each attend across
time and then across the bands (8 heads of 16, rotary positions, gated output, GELU
feed-forward), a final norm, and a mask per band that multiplies the input spectrum.

```sh
./run.sh dereverb MODEL.onnx voice.wav dry.wav [--gpu]
```

The audio is processed as the engine does (`neural_dereverb`): each channel padded by 4.35 s
(reflect), cut into 8.7 s pieces every 4.35 s, the pieces cross-faded over 0.87 s and
averaged. The input must be 44.1 kHz (the model's rate); the output is a 32-bit float WAV.
A silent piece is copied, and a second channel equal to the first takes the first's result.
`AIL_DR_PROF=1` times each stage of a piece. A task takes a band's 751 frames (or 8 frames'
63 bands) through a whole block, so its features stay in one core's cache: products over the
weights as singles in panels of 16 rows (`mm32_panels`), attention over the whole sequence
(`attend_full_f32`).

Against onnxruntime on the same spectrum a piece's network output is at 113 dB SNR. End to
end against the engine (onnxruntime, NumPy STFT) on a 14.8 s reverberant voice, 29 dB SNR,
max error 0.0033: onnxruntime itself moves by 26 dB when its input STFT changes by one
rounding, so this is the model's sensitivity, not a mismatch.
Speed on 4 x86-64 cores (AVX-512, a shared cloud machine, 2026-12-22), a 6 s voice of
4 pieces, whole runs, four pairs one after the other: 17.3-19.5 s and 0.6 GB, against
21.8-30.7 s and 2.2 GB for the engine on onnxruntime. Most of what is left is the dense
product kernel, which works in 256-bit registers.

`--gpu` (`src/media/dereverb_gpu.ail`) runs the network on the GPU, from each band's columns of
the spectrum to each band's mask; the STFT, the mask and the inverse STFT stay on the CPU, and
without a GPU that takes the kernels (or when it fails) the CPU path runs, with a line on standard
error. On Metal the products take the file's half-precision weights, packed ahead into the order the
SIMD groups read them (`src/media/packed_gpu.ail`; `AIL_AUDIO_GPU=dense`: `std.gpu.dense`, not packed); elsewhere,
or with `AIL_AUDIO_GPU=plain`, they are `std.gpu.conv`'s plain product in single precision. The sums
are in the GPU's order: on Mesa's lavapipe (a CPU Vulkan driver) a 6 s voice comes out at 110 dB
SNR against the CPU path. On an 8 GB M2 (2026-12-24, medians of three rounds in turn) a 20 s voice takes 9.8 s with
`--gpu` against 27.1 s on the CPU (`dense` 10.6 s, `plain` 13.5 s), with a peak footprint of 907 against 603 MB, and
comes out at 139 dB against the CPU path.

## Voice conversion (`seedvc`)

`seedvc` sings or speaks a source clip in the voice of a reference clip with the 44.1 kHz,
pitch-conditioned flow-matching voice converter the music engine uses (`src/media/seedvc*.ail`).
Its five networks are read from one single-precision safetensors file that
`seedvc weights` writes once from the PyTorch checkpoints, read without PyTorch
(`src/media/torchfile.ail`, as `pt2st`):

```sh
./run.sh seedvc weights seedvc.safetensors --dit DIT.pth --speaker SPEAKER.bin \
    --vocoder GENERATOR.pt --pitch PITCH.pt --content CONTENT_DIR
./run.sh seedvc convert seedvc.safetensors source.wav reference.wav out.wav [--steps 30] [--shift 0] [--seed 0] [--gpu]
./run.sh seedvc run seedvc.safetensors jobs.json [--gpu]   # the engine's worker (vc_run.py's jobs file)
./run.sh seedvc sim seedvc.safetensors reference.wav a.wav [b.wav ...]   # voice match (vc_sim.py): {"sims": [...]}
./run.sh seedvc train seedvc.safetensors job.json [--gpu]   # fine-tuning on one voice (vc_train.py's job file)
```

`DIT.pth` is the converter's checkpoint (`net.cfm`, `net.length_regulator`; a fine-tuned one
converts the same way), `SPEAKER.bin` the speaker encoder, `GENERATOR.pt` the 44.1 kHz
vocoder, `PITCH.pt` the pitch tracker and `CONTENT_DIR` the content encoder's transformers
directory. Names get the prefixes `dit.`, `lr.`, `spk.`, `voc.`, `pitch.` and `content.`,
weight-norm pairs are folded into `weight`, and integer buffers are left out. The file is
byte for byte the one `tools/media/seedvc_convert.py` (the PyTorch reference, kept for
checking) writes, except the folded weight-norm weights: their norm is summed in double
precision, so they can differ from PyTorch's by 2 units in the last place. On 58 M numbers
it takes 0.3 s; the Python converter 2.5 s. The conversion is the reference's `inference.py` as the engine's worker runs it
(pitch conditioning on, automatic pitch matching off, cfg 0.7, 30 steps): both clips at
44.1 kHz (the reference cut to 25 s), resampled to 16 kHz as torchaudio does; content
features (a 12-layer speech encoder over the 30 s log-mel window), the reference's speaker
vector (Kaldi filter banks, a 2-D convolutional front, densely connected context-aware
layers), the pitch of both (a U-shaped network, a bidirectional GRU, local-average decoding,
threshold 0.03), `--shift` semitones on the source's voiced frames, the length regulator,
then the diffusion transformer (17 layers, U-shaped skips, time-conditioned RMS norms) in
windows of at most 30 s with the reference's mels as the prompt (16 frames of cross-fade
between windows), and the vocoder (anti-aliased Snake-beta) in pieces of 96 frames with 12
frames of context each side, as the worker vocodes. `run` reads the worker's `jobs.json`
(`ref`, `steps`, `shift`, `chunks`), writes `OUT_DIR/vc_SRC_REF_1.0_STEPS_0.7.wav` (32-bit
float) per chunk and prints `{"event": "chunk", "done": k, "of": n}` after each. Every chunk goes
through one network before the next is loaded, and the reference is read once, so a song in
many chunks loads each network once; the first event comes after all of that. The zeros a chunk ends
with (the engine pads each to 12 s) are not converted but for a quarter of a second: the
output has zeros there. The shorter clip changes the sounding part a little (log-mel correlation 0.994
over a 3 min vocal, other phases); `SV_TRIM=0` converts the zeros too. The noise
is ail-llm's own (seeded; `--seed`, chunk `k` uses seed `k` in `run`), so a conversion is
not the reference's sample for sample, only the same model under other noise.

Against PyTorch `float32` on the CPU (10 s source, 10 s reference) with the same noise:

| stage | SNR | max error |
|---|---|---|
| resample to 16 kHz | 112 dB | 5.0e-6 |
| vocoder mels | 115-118 dB | 1.2e-3 |
| content features | 111-114 dB | 7.8e-4 |
| speaker vector | 106 dB | 1.1e-5 |
| pitch (same voiced frames) | 136-138 dB | 2.2e-4 Hz |
| length regulator | 132 dB | 2.1e-7 |
| one estimator pass (first velocity) | 123 dB | 2.4e-4 |
| 30 diffusion steps (mels) | 127 dB | 1.2e-4 |
| vocoder (waveform) | 97 dB | 3.1e-4 |

`sim` is the music engine's voice match (the vocal polish watchdog's `vc_sim.py`): each clip at 44.1 kHz,
resampled to 16 kHz as the converter resamples (`vc_sim.py` loads at 16 kHz with librosa, so the numbers can differ
in the last digits), through the speaker encoder above, and the cosine of each vector with the reference's, -1..1.

Fine-tuning on one voice (`src/media/seedvc_train.ail`; the engine's `vc_train.py` over the reference's `train.py`)
learns only the top 5 transformer layers and the head (the transformer's
final norm and `final_mlp`), with the flow-matching L1 loss outside the prompt, the gradient norm clipped at 10 and
AdamW (rate 1e-5, betas 0.9 and 0.98, eps 1e-6, weight decay 0.01, the rate times 0.999996 a step). The gradients are
written by hand for that part (adaptive RMS norms, rotary attention, SwiGLU, the U-shaped skip's merge, the head);
the frozen layers run forward only. `seedvc gradcheck WEIGHTS DUMPDIR` runs steps on the inputs
`tools/media/seedvc_train_ref.py` dumps from PyTorch (random weights of the real shapes; nothing downloaded): on 160
and 517 frames, with and without the condition dropout, the loss agrees to 7 digits, the velocity to 126 dB, every
gradient of the 72 trainable tensors to 124 dB or better, and after each AdamW step no weight is more than 0.001 of
a step from PyTorch's. One step of a 6 s clip (517 frames) takes 0.7-0.9 s forward, 0.5-0.6 s backward and 0.08 s for
the update on 4 cloud cores (2026-12-22; PyTorch with AVX-512 there 0.44-0.51, 0.26-0.32 and 0.10 s). The trainable
tensors, their gradients and AdamW's moments stay in the panels the products read, 48 frames go through a layer's steps
in one task, and a weight's gradient comes out of the product in the panels' order.

`ail-llm seedvc train WEIGHTS JOB.json` is the whole run (`src/media/seedvc_fit.ail`), with the engine's job file:
`{"data": DIR, "out": DIR, "steps": 600, "train_layers": 5}` (and `"seed"`). Every `.wav` under `data` of 1 to 30 s
is a clip (others print the reference's "too short or too long, skipping"); each is read once for its mels, content
features, pitch and speaker style. Steps go through the clips in a fresh shuffled order each pass, as the reference's
loader does at batch 1, each with a random prompt (`floor(rand * (frames - 1))` frames, none one time in ten), noise
at a uniform time and class dropout one time in ten. It prints the reference's `epoch E, step S, loss: L` every 10
steps (the loss smoothed by 0.99) and `{"event": "trained", "model": ...}` at the end, and writes
`OUT/ft_model.ail.safetensors`: WEIGHTS with the trained tensors replaced and the training's `ov.` tensors left out,
which `seedvc run` and `convert` take in place of WEIGHTS. What the model learns to undo is the reference's "other voice" copy of
each clip (`S_alt`): every step, the clip at 22.05 kHz goes through OpenVoice V2's tone-color converter
(`src/media/seedvc_ov.ail`) from its own speaker vector to a random one of Seed-VC's table, back to 44.1 kHz and
16 kHz, and through the content encoder. The converter and the table come into WEIGHTS with `seedvc weights ...
--openvoice converter/checkpoint.pth --se-db se_db.pt` (`ov.`, `ov.se_db`); without them `S_alt` is the clip's own
content and the last line says `"alt": false`. `seedvc ovcheck WEIGHTS DUMPDIR` compares the converter with
`tools/media/seedvc_ov_ref.py`'s PyTorch dumps (random weights of the real shapes): spectrogram 136 dB, speaker vector
141 dB, posterior 124 dB, flow 144 dB, audio 128 dB. A task takes a stretch of about 40 frames through the whole
decoder, and what a clip gives every conversion (the posterior's statistics, its speaker vector) is computed once. A
conversion of 2.5 s of audio takes 0.75-0.95 s on the 4 cloud cores, PyTorch 0.6 s (AVX-512; AIL's products are AVX2).

A whole step of a 6 s clip takes 4.5 s there (10.5 s before 2026-12-22): 1.7 s for the other voice's sound, 1.4 s for
the content encoder, which always runs a whole 30 s window, and 1.3 s for the trainer. The training loads no vocoder,
packs the diffusion transformer once, lets the pitch tracker go after the clips are read and keeps the content
encoder's packed weights between steps: a run peaks at 3.9 GB (4.7 GB before). `SV_PROF=1` prints each step's parts.

With the real weights and 12 clips of 5 to 29 s (one LibriSpeech speaker, 10.9 s on average; 2026-12-23, the same 4
cores) a step takes 7.8 s on average: 2.9 s for the other voice's sound, 1.6 s for its content, 1.5 s forward, 1.5 s
backward. `tools/media/seedvc_step_ref.py` times the reference's step in PyTorch on the same clips with the real
weights, all but the tone-color converter: 4.0 s (the speech encoder twice, 0.9 s each, since the reference reads the
clip's own content, pitch and speaker style again every step; pitch 0.4 s; forward 0.9 s; backward 0.6 s; the update
0.1 s). A product alone is close: `mm32_conv` over 1,600 tokens of 768 by 2,048 rows runs at 205-230 GMAC/s on the
four cores, PyTorch's at 240-270.

`ail-llm seedvc train WEIGHTS JOB.json --gpu` (or `"gpu": true` in the job) runs two parts on the system's GPU, as the
reference trains on it: the speech encoder (`seedvc_content_gpu.ail`, up once for the run: the clips' own content
and every step's other voice) and the estimator's frozen layers (`SvGpu.low`: the layers below the trainable ones
in one pass, their last state and the skips the trainable layers take read back). The tone-color converter, the
trainable layers, their gradients and the update stay on the CPU. A device that cannot run them, or a pass that fails
(`SV_GPU_FAIL=content`, `SV_GPU_FAIL=dit` to try it), goes back to the CPU with a line on stderr; the last line says
`"gpu": true` when either part ran there. The device's sums are f32 in its own order, over half-precision weights where
its products read those, so the losses are not the CPU run's bits. On Mesa's lavapipe (single precision, real
weights, one 5 s clip, 11 steps) the smoothed loss is 0.43428455 against the CPU's 0.43428460, and no trained weight
ends more than 1.5e-5 from the CPU run's (the largest move in 11 steps is 1.1e-4). `SV_GPU_CHECK=1` prints how far
each window's content is from the CPU's (114-116 dB there). Not timed on a real GPU yet.
`tools/media/seedvc_random.py` writes random checkpoints of every part at the real
shapes for testing where the real ones are not at hand.

`ail-llm seedvc check|front|content|spk|pitch|voc WEIGHTS DUMPDIR` compare each stage with
a reference's raw `f32` dumps. Attention (diffusion transformer and content encoder) runs
AIL's `attend_f32`: single-precision keys and values in one pass, as fast as half precision.
Queries are turned straight into the order attention reads them
in, keys straight into their blocks. `SV_PROF=1` times the vocoder's parts, the estimator's parts each step and the pitch tracker's
levels;
`seedvc prof WEIGHTS [TOKENS]` and `seedvc profconv WEIGHTS` time single layers.

The estimator runs both halves of the guidance (with and without the prompt) through each
product at once, and runs each layer as three rounds of tasks over chunks of frames (about
`SV_TOKS` frames, never across the halves; `SV_CH=N` sets the chunks per half): the skip,
norm, query-key-value product, turns and key blocks of a chunk; its attention over every
block of its half; then its output product, norm and feed-forward network. The tasks carry
plain structs of weights (`SvLayer`, `SvEnds`), not the model, so they scale with the threads.
3 steps on 4 cloud cores took 18.5 s against 23.3 s before, 30 steps 130 dB.

The estimator's weights are packed once at load in panels of sixteen rows and its products
run on AIL's register-blocked `mm32_panels` (`src/media/seedvc_pan.ail`); the feed-forward
network's two input products share one pack of the tokens. The file's own pages are let go
after packing. On a Ryzen 9 5900X (WSL2, 12 threads, 2026-12-20, separate packs) 30 steps
took 65.2-65.7 s, PyTorch 69.0 s; the first velocity was at 120 dB and the mels at 125 dB
against PyTorch's.

The content encoder takes all its clips (the source's windows and the reference) through a
block together, in the same three rounds of chunk tasks, with each block's weights packed in
panels once, just before it runs, and let go after. The pitch tracker keeps an image as strips
of whole rows (`src/media/seedvc_img.ail`): a task gathers a strip's 3x3 taps column by column,
so neighbouring pixels share them, and multiplies, adds the bias, applies ReLU and adds the
residual before it hands the strip back; no step joins the image.

With `--gpu` (`convert`, `run` and `check`; `src/media/seedvc_gpu.ail`) the diffusion network
runs on the device: both guidance halves in one batch, one command buffer a layer, and only the
mels, the norms' scales and the velocity cross between the CPU and the GPU at each step. The
norms and SwiGLU are `std.gpu.dit`'s. On Metal the products are those of `src/media/packed_gpu.ail` over
weights rounded to half precision and rearranged on the device (240 MB). On an M2 a pass over a 10 s clip
takes 508 ms with them and 704 ms with `std.gpu.dense`'s (`SV_GPU_PACK=0`), with the same output
(2026-12-22). `SV_GPU_HALF=1` takes `std.gpu.dense`'s with inputs in half precision too;
elsewhere, or with `SV_GPU_W=f32`, they are `std.gpu.conv`'s over single-precision ones (480 MB).
Two of the packed products end in what follows them: the queries, keys and values are turned and written in the
fragments the attention reads, and the gated unit is multiplied out. The attention is then one SIMD group a threadgroup that
reads everything from the device. `SV_GPU_FUSE` changes this: `0` for none of it, or words, `att glu t2 b2` unless given
(`att` the attention, `glu` the gated unit, `tN` and `bN` the attention's rows of 8 queries, 1 to 4, and fragments of 8 positions a
block, 2 or 4; `xh`, `qh` and `vh` half precision for the products' inputs, the queries, and the keys and values in
the attention). On a quiet M2 (2026-12-24, three pairs in turn) a pass over a 10 s clip takes 466 ms, 507 with `0`; the diffusion of a
whole conversion 14.4 s and 15.6 s; the footprint is 1.24 and 1.31 GB; the waveforms are 56.7 dB apart, and with `glu` alone the same.
Without `att` the attention on Metal is `std.gpu`'s flash attention over half-precision keys and values;
`SV_GPU_ATT=f32` takes the single-precision one, which other devices always use (`SV_GPU_FUSE=0 SV_GPU_ATT=f32` on Metal). `convert` and
`run` put the vocoder (below), the content encoder, the pitch tracker and the length regulator on
the same device. `SV_PROF=gpu` runs the last pass again with each job alone and prints the
device time of each kind of job. A window
whose diffusion fails on the device is done on the CPU, with a line on stderr. On Mesa's lavapipe
(a CPU Vulkan driver, `AIL_GPU=vulkan`), which takes the single-precision products and attention,
one estimator pass of 1,722 frames is 119.3 dB from PyTorch's (the CPU path 119.6 dB).

The content encoder on the GPU (`src/media/seedvc_content_gpu.ail`) is `whisper --gpu`'s encoder
over the converter's weights, rounded to half precision on the device where the products read
that. It goes up for its stage and is let go before the diffusion. Its weights and the
diffusion's are read from the file by four tasks (`SV_READ=0`: through the file's mapping). `SV_GPU_CHECK=1` prints how
far its features are from the CPU's (on lavapipe, in single precision, 110-116 dB), and
`SV_GPU_FAIL=content` fails it, to try the way back to the CPU. On an M2 its stage takes
1.7-1.8 s for a 10 s clip and a 10 s reference, against 3.4-4.5 s on the CPU (three runs each, in
turn): 0.48 s for the two clips and about 1.25 s to bring the weights up. Its features are
73-74 dB from the CPU's there, and the whole conversion is 43.1 dB from the CPU path's.

The pitch tracker's convolutions (`src/media/seedvc_pitch_gpu.ail`) and the length regulator
(`src/media/seedvc_reg_gpu.ail`) run there too, each up for its stage only, on `std.gpu.conv`'s
2-D product over half-precision weights; on a device without that product (its SIMD-group
operations of 32 lanes) they stay on the CPU, with a line on stderr. The tracker's GRU, a frame at a time, is the CPU's. While the
device runs the content encoder the CPU makes the mels and the speaker vector, so those take no time of
their own. With the real weights on lavapipe the saliences are 64-66 dB from the CPU's, the same frames are voiced and the pitch is
within 0.04%; the regulator is 79 dB from the CPU's. `SV_GPU_CHECK=1` prints these, and
`SV_GPU_FAIL=pitch` or `=regulator` fails one.

A whole conversion on a quiet Mac M2 (2026-12-22, 10 s clip, 10 s reference, 30 steps, two runs
each; the waveform against the CPU path's):

| | diffusion | whole conversion | peak memory (footprint) | waveform |
|---|---|---|---|---|
| `--gpu` | 21.4-21.6 s | 33.0-34.3 s | 1.40 GB | 42.9 dB |
| `--gpu`, `SV_GPU_HALF=1` | 21.2 s | 33.2-33.8 s | 1.40 GB | 30.7 dB |
| `--gpu`, `SV_GPU_W=f32` | 36.6-36.9 s | 49.6-50.2 s | 1.65 GB | 50.7 dB |
| CPU | 134.6-139.7 s | 157-165 s | 2.9 GB | |

With the packed products and the encoder, the pitch tracker and the length regulator on the GPU
(2026-12-23, quiet, medians of three runs): 24.0 s a conversion (34.2 s the build before), diffusion 15.5 s,
vocoder 5.4 s, content 1.0 s, loading 1.1 s, pitch 0.7 s, 1.32 GB. `run` on a 180 s vocal in 19
pieces: 401-415 s (642 s before), 1.65 GB (1.46 GB before).

The table is from before all of that. The rest of the 33-34 s was the
vocoder (5.5 s), the content encoder (3.3-3.7 s, now 1.7-1.8 s), loading
(1.0-1.9 s) and the pitch tracker (1.0-1.2 s). PyTorch on the same
clip is in [BENCHMARKS.md](BENCHMARKS.md).

The vocoder runs all the pieces of a clip in one pass (`sv_vocode`, `src/media/seedvc_vocb.ail`).
Each convolution is cut into parts of about 49,152 numbers (`SV_VTK`, at least three parts a
thread) across every piece at once, so the narrow late stages keep every thread busy too, and a
part's activation (2x upsample, Snake-beta, downsample, in vector lanes), taps, product and
bias or residual adds run in one task. Everything from the mels to the samples is in single precision, as
in PyTorch. `SV_VOC_OLD=1` runs the pieces one at a time through the old path, in doubles.

Convolutions with 16 output channels or more (all but the last one) run on AIL's register-blocked
product `mm32_conv` (`src/media/seedvc_vocn.ail`), the upsampling ones too. Their weights are packed at load in panels
of 16 rows. A product reads an output token's taps where they are in the activation, so no taps are
gathered. On Eva's PC (Ryzen 9 5900X, WSL2, 2026-12-20,
10 s clip, both builds with a 2,048 MB heap goal, branch 40c9b5c, 94.0 dB against PyTorch):

| vocoder, 10 s clip | ail-llm | before (main 98abbd1) | PyTorch AVX2 |
|---|---|---|---|
| 96-frame pieces, t12 | 8.7-9.0 s | 12.7 s | 11.5-11.9 s |
| 96-frame pieces, t24 | 8.8-9.1 s | 14.8 s | 10.1-10.7 s |
| whole window, t12 | 7.4 s | 10.6-10.7 s | 21.8-22.6 s |
| whole window, t24 | 7.3-7.4 s | 12.2-12.3 s | 23.6-23.8 s |

Against main 6809751, whose AIL is newer, the gain on 4 noisy cloud cores is smaller (2026-12-22, same
goal, medians of 3): pieces 29.7 against 31.9 s, whole window 25.3 against 26.7 s.

More settings, for timing only:

| setting | what it does | default |
|---|---|---|
| `SV_VTK` | numbers in a part | 49,152 (the PC: 24,576-49,152 best, 12,288 3x slower) |
| `SV_VBATCH` | pieces in one pass | 0, all of them |
| `SV_KEEP_MB` | megabytes of free pages the heap keeps while the vocoder runs (`gc.reserve`) | 1.2 a frame, at most 1,024 |

Each step makes new lists, and the collector used to give their pages back to the system: 5.65 million page
faults for a 10 s clip on Eva's PC (0.9 million with a 2,048 MB heap goal, a setting the kept pages replace). 12 threads beat
24 by 14-15% in every setting on the PC (Ryzen 9 5900X, WSL2), PC job 4 at 4b7099b (100.7 dB
whole, 100.4 dB pieces against PyTorch `float32`):

| vocoder, 10 s clip, t12 | ail-llm, 2,048 MB heap goal | heap automatic | PyTorch AVX2 |
|---|---|---|---|
| 96-frame pieces (the worker's) | 15.0-15.3 s | 17.65 s | 11.5-12.4 s |
| whole window | 12.66-12.68 s | 14.72 s | 21.9-22.3 s |

`--gpu` on `convert` and `run` puts the vocoder on the GPU too (`src/media/seedvc_voc_gpu.ail`:
Metal, Vulkan or CUDA through AIL's `std.gpu`); without it nothing changes. Each convolution, the
upsampling ones included, is one job of a windowed product. On Metal that is `av_pk`
([pconv_gpu.ail](../src/media/pconv_gpu.ail)) over weights packed once at load. `SV_GPU_SLICE=6000000` runs each of
the six stages in windows of its rows whose layers take about that many bytes: the same samples, 1-20% slower on an M2, with a
sixth less memory. `SV_GPU_MM` changes the product: `packed` and
a tile in 8 x 8 fragments (`packed 4x4`; 3 of rows by 6 of channels otherwise) or `half` for weights rounded to half precision
(59 dB from PyTorch instead of 95; half their memory), `mm` for the music VAE encoder's kernel
([acevae_gpu_simd.ail](../src/media/acevae_gpu_simd.ail)) in tiles of 64 rows by 64, 48 or 24 channels, `96` for that with
96-channel tiles, `conv` for AIL's `std.gpu.conv`, which other devices run (`SV_GPU_TILE=64` picks its
64 x 64 tiles). An NVIDIA card with cooperative matrices runs the music VAE's tensor-core kernel
([acevae_gpu_coop.ail](../src/media/acevae_gpu_coop.ail)) in tiles of 16 to 128 channels over weights in half precision, which
is what those cores take; there `SV_GPU_MM` is `96` for no tile past 96 channels, `half` for half-precision activations as
well, or `conv`. A small kernel does the anti-aliased activation. Four tasks read the weights from the file (on CUDA and
Vulkan one of them copies to the device, `q35_put_cuts`) and the device puts them in the product's order; the CPU's copy is not loaded,
and one set of buffers serves every piece and goes back at the end. Where there is no GPU, or a
job fails, a line on stderr says so and the CPU does it. `ail-llm seedvc voc WEIGHTS DUMPDIR --gpu` runs both and compares them
(`SV_FRAMES=N` takes the first N frames, `SV_PROF=gpu` runs each job alone and prints its time, `SV_GPU_ONLY=1` leaves the CPU out; `SV_GPU_FAIL=1` fails the last piece and `SV_GPU_FAIL=diffusion` the last diffusion step, to try the way back to the CPU). A whole conversion is 92 dB against the CPU vocoder's; the layers take 32 MB for the pieces, 214 MB for a whole 10 s clip. `convert --gpu`
gives the vocoder pieces of 384 frames (`SV_GPU_PIECE`, 100 MB of layers) in place of the engine's 96: less context is
worked out twice, and the seams are fewer (in PyTorch, 96-frame pieces are 51 dB from the clip vocoded whole, 288 are 58
and 432 are 64).

| vocoder, 10 s clip, Apple M2 (10 GPU cores) | `av_pk` | `av_mm` | `std.gpu.conv` |
|---|---|---|---|
| the clip whole | 1.27 s | 2.24 s | 4.14 s |
| in 96-frame pieces | 1.59 s | 2.89 s | 5.34 s |
| peak of the process | 889 MB | 821 MB | about 800 MB |

(Medians of 3; 94.6 dB from PyTorch. Inside `convert --gpu` it took 2.55 s with `av_mm`; `av_pk` has not been timed there.)

On an RTX 3070 (CUDA under WSL2, 2027-01-01, quiet card, medians of 4 runs; accuracy against PyTorch `float32` on the CPU):

| vocoder, 10 s clip | whole | in 96-frame pieces | accuracy |
|---|---|---|---|
| tensor cores (the default) | 0.30 s | 0.40 s | 59.1 dB |
| `SV_GPU_MM=half` | 0.25 s | 0.36 s | 40.5 dB |
| `SV_GPU_MM=conv` | 0.76 s | 1.21 s | 95.4 dB |
| PyTorch on the card | 0.74 s | not run | 40.3 dB |

The vocoder on a quiet Mac M2 (2026-12-22, 10 s clip; the GPU column at a69483f4 with today's tiles, medians of 3 runs; the others at 25b95f41; the CPU column is from before the packed-panel products of PR 546; accuracy against PyTorch `float32` on the CPU):

| vocoder, 10 s clip | ail-llm `--gpu` | ail-llm, CPU | PyTorch on the GPU (MPS) |
|---|---|---|---|
| 96-frame pieces (the worker's) | 5.33 s, 94.8 dB | 18.4 s, 93.5 dB | 9.96-10.03 s, 94.5 dB |
| whole window | 4.14 s, 94.9 dB | 14.7 s, 93.3 dB | not run (the engine's pieces are there for a limit of MPS) |
| peak memory (footprint) | about 880 MB | 1,749 MB | 2,806 MB |

The vocoder alone on 4 x86-64 cores (cloud Xeon, 2026-12-20, 10 s clip, all on one box):

| vocoder | ail-llm | before (main 7bccbd6) | PyTorch AVX2 only |
|---|---|---|---|
| 96-frame pieces (the worker's) | 37-41 s | 48 s | 43 s |
| whole window | 31-33 s | 40-44 s | 63-65 s |

Accuracy is unchanged: 102 dB whole and 103 dB in pieces against PyTorch `float32`.

Speed on 4 x86-64 cores (cloud, 2026-12-19), 10 s source and 10 s reference:

| stage | ail-llm | before (PR 481) | PyTorch AVX2 only | PyTorch as is (AVX-512) |
|---|---|---|---|---|
| 30 diffusion steps | 193 s (2026-12-20; 317 s on 2026-12-19) | 303 s (half-precision attention) | 172 s | 105 s |
| vocoder, 96-frame pieces (the worker's) | 52 s | 52 s | | 18.7 s |
| vocoder, whole window | 37-43 s | 37-43 s | 35 s | 30-37 s |
| pitch, both clips | 2.9-3.3 s | 7.6-8.1 s | 1.0 s | 0.7 s |
| content, both clips | 6.2-6.6 s | 8.0 s | 3.4 s | 1.9 s |

The content encoder's GELU runs fused into the product before it, as a branch-free fit of the
error function (vector lanes; `.erf()` runs a lane at a time): 45 to 6 ms a layer, content
12-14% faster, 112.3 dB. `SV_PROF=1` also times the content encoder's parts.

The pitch tracker packs its convolution weights once at load, with each batch norm folded
into the convolution before it (scaled weights and a bias; ReLU and the residual sum applied in
the product's task, no separate passes), splits each level's pixels over all threads, runs
narrow layers (32 channels or fewer) four pixels at a time from a zero-padded copy of the image,
and its upsampling convolutions as four phases of a 2x2 patch. Saliences 126.4 dB against
PyTorch f32, F0 136-138 dB, no voicing differences.
| speaker vector | 0.7-0.9 s | 0.8 s | 0.15 s | 0.12 s |

Products are cut into whole rounds of equal token chunks, one a thread (`sv_plan`): 85 to
103 GMAC/s on 1,300 tokens (PyTorch AVX2: 115). An estimator pass at 1,722 tokens spends, a layer,
about 74 ms in attention, 171 ms in products and 45 ms in norms, rotary turns and SwiGLU;
PyTorch with AVX2 does the whole pass in 2.9 s, ail-llm in 5.0 s. The vocoder's convolutions
run at 9-70 GMAC/s (narrow stages are slowest). Closing the rest is AIL kernel work
(a fused f32 product, cheaper narrow convolutions).

## PyTorch checkpoints (`pt2st`)

`pt2st` turns a PyTorch checkpoint (`torch.save`: `pytorch_model.bin`, `.pt`, `.pth`, `.th`)
into a safetensors file, in AIL (`src/media/torchfile.ail`), so the models that ship only as
pickles need no Python. The file is a zip archive (entries stored) of a pickle and the raw
storages, or, when saved before PyTorch 1.6 or with `_use_new_zipfile_serialization=False`,
the legacy form (five pickles, then the storages one after another); both read. the pickle runs on a small machine that knows dicts, lists, tuples, numbers,
strings, `collections.OrderedDict` and torch's tensor rebuild calls. Any other class becomes
an opaque object (its tensors are not kept) and nothing is imported or called, so an untrusted
file can't run code. Tensors in nested dicts get dotted names (`net.cfm.x.weight`); a view is
written in row-major order.

```sh
./run.sh pt2st IN.pt OUT.safetensors [--select NAME] [--f32] [--ints]
./run.sh pt2st IN.pt --list
```

| option | what it does |
|---|---|
| `--select NAME` | only the tensors under `NAME.` (a dotted prefix), with it taken off their names |
| `--f32` | every float tensor as F32 (F16, BF16 and F64 widened or rounded) |
| `--ints` | integer and bool tensors too (left out by default) |
| `--list` | each tensor's name, dtype and shape |

Without options the output is `tools/pt_to_safetensors.py`'s byte for byte (float tensors,
names sorted, dtypes kept): checked on the CLAP model's `pytorch_model.bin` (534 tensors,
0.6 s), and every tensor of the voice converter's DiT `.pth` (nested `net`), the speaker
encoder's `.bin` and the pitch tracker's F16 `.pt` equal to `torch.load`'s, also with `--f32`.
A legacy-form file gives the same tensors as the zip form of the same object (checked with
views, F16, BF16, F64, a scalar and a `Parameter`). Storage views of other storages (PyTorch
before 0.4) are refused with a message. `pt_read(d)` gives the tensors' byte ranges
in a mapped file for a loader that wants to read a checkpoint in place.

## Sound tags (`clap`)

`clap` describes a song with the contrastive audio-text model the music engine's tagger
uses (`clap_tags.py`; `src/media/clap.ail`): a Swin transformer over a log-mel image of the
audio (HTSAT) and a RoBERTa text encoder, each followed by a two-layer projection. The weights
are read in place from a single-precision safetensors file in the model's folder, made once
from its PyTorch file by `pt2st` (below; no Python); the tokenizer is the folder's `tokenizer.json`.

```sh
./run.sh pt2st MODEL_DIR/pytorch_model.bin MODEL_DIR/model.safetensors   # once
./run.sh clap MODEL_DIR song.wav [--prompts prompts.json] [--gpu]
```

It prints the engine's JSON line: up to three 10 s clips (at 20, 45 and 70 % of a song longer
than 30 s, else the first 10 s, repeated to fill 10 s), each scored against the
descriptions ("a song with ..."; the engine's 84 by default, or the caller's with `--prompts
FILE`: `{"tags": [...], "effects": {"description": "effect", ...}}`, effects also as
`[description, effect]` pairs), the mean cosine of each turned into a z-score; `tags` are the
sound descriptions with z above 1 among the top ten (eight at most), `effects` the production
effects above 1 (six at most), `scores` the top twenty, rounded to two places. The input must
be a 48 kHz WAV (the model's rate; channels are averaged). Timings go to standard error;
`AIL_CLAP_PROF=1` times each stage, `AIL_CLAP_DUMP=DIR` writes the features, embeddings and
scores.

The features are the feature extractor's (Hann window of 1,024, hop 480, 64 Slaney mel bands
from 50 Hz to 14 kHz, power in dB, the complex spectrum rounded to singles first as NumPy's
`complex64` keeps it); the products run in single precision (`scores32_f32` on the weights in
place), norms, softmax and GELU in double. Against the PyTorch model in `float32` on two test
songs every one of the 84 scores is within 7.4e-7 and the printed JSON is the same.

Speed on 4 x86-64 cores (AVX-512), three clips: the whole run 2.3-2.5 s, PyTorch's process
6.2-7.6 s. The text side (84 descriptions, one batch of 637 tokens) takes 0.80 s, PyTorch 0.89 s
(1.3 s limited to AVX2); the audio side 1.2 s, PyTorch 0.49-0.64 s (0.62-0.76 s with AVX2),
where the gap is the thin products of the first stages (128 and 256 inputs a token). Peak
memory 0.97 GB, PyTorch 1.25 GB.

`--gpu` (`src/media/clap_gpu.ail`) runs both encoders on the GPU; the features, the embeddings and
the two projection heads stay on the CPU, and it falls back to the CPU path as `dereverb --gpu` does.
Metal takes the products in half precision, packed as for `dereverb --gpu`; elsewhere and with `AIL_AUDIO_GPU=plain`
in single. On lavapipe (single precision) every score is within 7e-7 of the CPU path's and the JSON
is the same on two test songs. On an M2 in half precision the tags and effects are the CPU path's on two clips and no
score moves by more than 0.01; after a warm-up a 25 s clip takes 0.29 s and a 75 s clip 0.36 s (`dense` 0.30 and 0.38 s).

## Word alignment (`fa-serve`)

`fa-serve` is the music engine's fine word aligner (`engine/fa.py`; `src/media/w2v.ail`,
`src/media/w2v_align.ail`): wav2vec2 base fine-tuned on 960 h of LibriSpeech for English
letters, torchaudio's `WAV2VEC2_ASR_BASE_960H` (MIT). Its weights are the same numbers as
[facebook/wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h)'s
`model.safetensors`, read in place (360 MB of singles, no conversion); torchaudio's head
keeps rows 0 and 4-31 of that file's 32 (the blank, `|`, 26 letters and `'`).

```sh
./run.sh fa-serve model.safetensors vocals.wav
```

It reads the vocal as `fa.load_vocals` does (channels averaged, torchaudio's resample to
16 kHz) and prints `{"ready": true, "total": SECONDS}`. Each line on standard input,
`{"ws": S, "we": E, "words": ["LETTERS", ...]}`, is answered with
`{"placed": [[k, start, end, ctc], ...]}`: the window's audio through the model, the CTC
forced alignment of the words' letters joined by `|` (torchaudio's `forced_align`, a
Viterbi pass kept in singles with its tie order), the letter spans (`merge_tokens`), and
for each word its first letter's start, its last letter's end and the mean probability of
its letters, rounded to 3 places as Python rounds. Lyric Studio runs it for `studio words`.

A window is cut to the song (`0` to `total`). Nothing is placed (`{"placed": []}`) in one under 0.3 s, with no
letters, with a letter outside A-Z and `'`, or with fewer frames (one every 20 ms) than its letters need. A line that
is not a request, a window over 120 s and a window the model fails are answered with an `"error"` beside the empty
`placed`, and the next line is read as usual.

Checked against torchaudio on the engine's test take (195 s, 62 line windows, 752 words;
`tools/w2v/ref.py` writes the reference, then `fa-serve MODEL VOCALS --check REF.jsonl`
compares): every start and end the same, 749 of the 752 ctc values the same and 3 off by
0.001 (the model's sums in another order). Through Lyric Studio's whole fine
pass (`studio words fine`, 806 words with ad-libs) every time matches `fa.py` and 3 ctc
values differ in the third place. The convolutions, products and attention run in single
precision; the sums of the norms, GELU and the softmax are taken in double.

On the CPU every number between two steps is a single, and every product is one `mm32_conv`
(type.bytes.103) that reads its input where it lies. The convolutions are the same product: a
window's taps are one row of it, so no window is copied out. The weights are packed once at load
into panels of 16 rows, a few at a time, and their file pages given back (`fs.drop`), so they are
in memory once; a layer's queries, keys and values are one product. A task takes up to 48 rows by
256 outputs, and the steps write into a few lists in turn, so none is cleared for each step. The first convolution's group norm is over
time, so its blocks of 256 frames are made again for each pass of the norm instead of keeping the
whole output, and the last pass takes a block straight through the second convolution. Attention
is one fused pass a head (`attend_full_f32`). GELU uses a rational erf in vector lanes (Eigen's
single-precision erf in doubles, within 5e-8).

On a processor with AVX-512 the product has its own kernel, with the same bits; `AIL_AVX512=0`
turns it off. `AIL_W2V_PROF=1` times each stage. The collector runs at half the live bytes, with
128 MB or more between two runs; `AIL_GC_GOAL_MB` or `AIL_GC_GROWTH` in the environment replace
that. `--check` also prints the largest ctc difference: every word time is the same as
torchaudio's on a speech take (427 of 427) and a sung carol (265 of 265), and ctc values stay
within the reference's 0.001 rounding.

`--gpu` ([src/media/w2v_gpu.ail](../src/media/w2v_gpu.ail)) runs the whole model on the system's GPU
through `std.gpu` (Metal, Vulkan or CUDA), from the 16 kHz samples to the letters' scores; the softmax and
the alignment stay on the CPU. Where no GPU can be opened, a line on standard error says so and the CPU does it all. The first convolution's output is never held whole, since its
norm is over the window: one kernel makes and sums it, and one norms it. On Metal the products and the convolutions
but the first run on the packed kernels of [src/media/packed_gpu.ail](../src/media/packed_gpu.ail)
(`AIL_W2V_GPU=nopack`: on those of [src/media/demucs_gpu_simd.ail](../src/media/demucs_gpu_simd.ail), as the
attention does), with the weights in half precision (the scores move by about 0.001 at root mean square) and everything else in single. On another
device, with `AIL_W2V_GPU=plain`, or where those kernels do not compile, `std.gpu`'s plain ones run with the
file's own singles. The CPU's panels are not made. A window the GPU fails runs on the CPU, with a line on
standard error, and so do all after it: the GPU is not asked again, and the CPU's model is loaded once.
`AIL_W2V_GPU=fail3` fails the third window to test that. `AIL_W2V_PROF=1` prints the load, `AIL_W2V_PROF=gpu` runs each job alone and prints where a
window's time goes. `AIL_W2V_GPU=pf` issues a step's loads ahead (slower on an M2).

M2, medians of 3, against PyTorch 2.10 on its CPU (before `pf` was turned off and the products were packed: the
alignment now takes 1.38 and 1.08 s, medians of 5):

| clip | `--gpu`: align, whole run, peak memory | PyTorch |
|---|---|---|
| 180 s of speech | 2.32 s, 2.88 s, 674 MB | 3.85 s, 4.91 s, 1361 MB |
| 139 s carol | 1.73 s, 2.20 s, 612 MB | 3.07 s, 4.10 s, 1646 MB |

Every word time is PyTorch's but one, a word whose end is a toss-up (its score is 0.0) and moves on the CPU too.

## The music VAE (`ace vae`)

`ace vae decode` turns the music model's latents (64 numbers a frame, 25 frames a second) into
48 kHz stereo audio with the music engine's audio VAE (an Oobleck autoencoder, read from its GGUF
file: `decoder.*`, BF16; `src/media/acevae.ail`). conv1 (64 to 2048 channels), five blocks (a snake,
a transposed conv up by 10, 6, 4, 4 and 2, then three residual units of snake, dilated conv k 7,
snake and conv k 1), a snake and conv2 (to 2 channels). The weight norm is folded in at load.

```sh
./run.sh ace vae decode VAE.gguf song.vae song.wav --chunk 256 --overlap 32 --format wav32
```

| option | what it does |
|---|---|
| `--chunk N` | latent frames a window decodes (1024, acestep.cpp's default; the engine passes 256) |
| `--overlap N` | frames of context a side, decoded and cut (64; the engine passes 32) |
| `--format wav16\|wav32` | 16-bit WAV normalised as acestep.cpp's (the 99.999th percentile of the absolute values to 1.0, then clipped), or the raw output as 32-bit float (default wav16) |
| `--gpu` | decode on the system's GPU (Metal on macOS, CUDA or Vulkan elsewhere); see below. `ace vae encode` takes it too |

The input is acestep.cpp's latent file (`neural-codec --encode`, `.vae`: flat `[T, 64]` little-endian
`f32`), and the windows are acestep.cpp's tiled decode (each keeps `chunk - 2 overlap` frames; a song
of at most `chunk` frames is one window). An output sample reads at most 12 frames a side, so the
context is capped at 16 frames (12 for the encoder, whose latents read at most 8): the output is bit
for bit the same as with any longer context, or as the whole song in one window, with less work (a 40 s
song at `--chunk 256 --overlap 32`: 49.3 to 41.1 s). `AIL_VAE_TIME=1` prints each layer's time.
Segments are sized so that about 64 Ki samples are in flight whatever the thread count (`AIL_VAE_SEG`
and, for the encoder, `AIL_VAE_ESEG` override it; 12 threads: decode peak 1676 to 1401 MB), and the
decoder collects garbage at 25% growth over the live bytes (`AIL_VAE_GC_GROWTH`, 0 for automatic).

Every conv is one call of `scores32_f32` (single-precision fused dots, ~200 GFLOP/s on 4 x86-64
cores): the weights are the heads, one per output channel in key order, and the keys are K snake'd
rows side by side, so key `t` starts one row after key `t - 1`. A dilated conv first sorts a block's
rows by their residue modulo the dilation, so its taps are adjacent rows; a transposed conv by
stride `s` is `s` two-tap convs (one per output phase). From the third block on, each task takes a
segment of the output audio and runs the rest of the decoder for it alone (the segment plus the
convs' reach a side, worked out backwards), so no 128-channel activation of a whole window is held.

Against an f32 reference (numpy, the same tiling) on a 10.24 s window: max abs error 4.0e-6, SNR
119 dB; acestep.cpp's CPU build is at 3.7e-3 and 61 dB (its conv rounds the activations to half
precision). One 256-frame window on 4 x86-64 cores (AVX-512 cloud box; AIL uses AVX2): decode
8.7-10.8 s, peak RSS 1.27 GB; acestep.cpp 17.4-20.3 s, 1.95 GB (as built, and AVX2-only).

With `--gpu` (`src/media/acevae_gpu.ail`) every conv is one job of AIL's `std.gpu.conv` (spec
std.gpu.66), a windowed f32 product that applies the snake as it reads the activations and adds the bias
and residual as it writes, so there is no im2col copy and no separate elementwise pass. A transposed conv is
one job whose heads are its phases. A window runs as one batch of 37 jobs: its activations stay on the
device from the latents to the audio, each layer a buffer with 32 zero rows a side that every dilation
reads as its padding. Weights go from the file straight to the device: each conv is read a few output
channels a task on every core, its weight norm folded in f64 and rounded to f32, and copied to the device a
batch of tasks at a time, so the host holds a few MB of weights at once (4-core box, lavapipe: load 2.6 to
0.9 s, peak 1.66 to 0.78 GB, the same output bits; RTX 3070: load 0.8 s). The context is still capped at the reach,
so a window can be longer than `--chunk` with the same output: windows are at least `AIL_VAE_GPU_CHUNK`
frames (512; a 512-frame window holds about 1.5 GB of activations). Against the CPU path, on Mesa's
lavapipe (a CPU Vulkan driver), a 1.6 s window and a 4 s song in 48-frame windows: 114 dB SNR, max abs
error 5.6e-6.

On an RTX 3070 (CUDA, Linux under WSL2) with AIL's 128 x 128 conv tiles (kksimp/ail#2838), 180 s of audio
decodes in 5.48 s (acestep.cpp's CUDA build: 5.84 s for the whole run, load included; our CPU path on 12 cores:
64 s), 106 dB from the CPU path.

On Metal the product is `av_pk` (`src/media/pconv_gpu.ail`): 8 x 8 SIMD-group fragments, 32 keys by 32 heads a
SIMD group, over weights packed once at load, with no threadgroup memory. A conv writes the snake of its sums, so each is
computed once (`src/media/acevae_gpu_pk.ail`). And a block runs in windows of its rows whose layers take about 8 MB each
(`AIL_VAE_GPU_SLICE` sets the bytes, 0 for whole layers) and stay in the GPU's cache; only a block's output is ever whole. A
window makes 39 rows a side more than it keeps, the reach of the block's convs, so the audio is the same to the bit.
The encoder does the same: a window starts at the conv that makes a block's rows and ends at the snake its downsampler reads,
and of the last conv's 128 heads only the 64 of the mean are computed.
`tools/media/pconv_gpu_sim.sh` checks the kernels as C++ against double precision on any host.

With `AIL_VAE_GPU_MM` set to a tile the product is `av_mm`
(`src/media/acevae_gpu_simd.ail`): the same jobs over whole layers, 32 keys by 128 heads a tile (64 by 16 for the last conv).
With either the weights stay the file's own BF16 numbers, half the device memory
(162 instead of 322 MB), and the weight norm's scale is a factor beside them: of a head's sum, or for a transposed conv
of the input channel, so nothing is rounded. `AIL_VAE_GPU_MM` takes another tile (`64x64`, `64x128`, `32x64`; with `pf` a
step's loads are issued early, 15-32% slower there) or `conv` for `std.gpu.conv`. `tools/media/avae_gpu_sim.sh` checks the kernel as C++
against double precision on any host.

| Apple M2, 10 GPU cores | `av_pk` | `av_mm` | `std.gpu.conv` |
|---|---|---|---|
| decode 30 s | 1.72 s, 655 MB | 3.66 s, 1,212 MB | 5.23 s, 1,371 MB |
| decode 180 s | 10.5 s, 778 MB | 22.1 s, 1,285 MB | 31.6 s, 1,451 MB |
| encode 30 s | 1.75 s, 790 MB | 3.76 s, 965 MB | 5.38 s, 1,119 MB |
| encode 180 s | 10.4 s, 910 MB | 22.6 s, 1,071 MB | not timed |

The CPU encodes 30 s in 28.3 s.
(The middle run of 3, 180 s the mean of 2; the last column on another day. Weights loaded before; peak is the whole process.)
`av_pk`'s audio is 118 dB and its latents 98 dB from `av_mm`'s, whose audio is 112 dB from
`std.gpu.conv`'s, the encoder's latents 93 dB from the CPU's.

On an NVIDIA card whose driver has cooperative matrices it is `av_coop` (`src/media/acevae_gpu_coop.ail`): the same jobs
and weights in 16 x 16 products on the card's tensor cores (CUDA's `mma.sync`), 64 keys by 128 heads a tile. Those cores
take half-precision numbers and add in f32, so an activation goes in as two halves (its rounded value and what that lost, 22
of its 24 bits) and costs two products. `AIL_VAE_GPU_MM=half` leaves the second one out, `128x128` is a larger tile and
`conv` is `std.gpu.conv`.

A song of 180 s on an RTX 3070 (CUDA under WSL2, 2027-01-01, quiet card, medians; accuracy against `conv`):

| music VAE, 180 s | decode | encode | accuracy, decode and encode |
|---|---|---|---|
| tensor cores (the default) | 3.57 s, 591 MB | 3.26 s, 805 MB | 82.3, 80.5 dB |
| `AIL_VAE_GPU_MM=half` | 3.20 s | 2.91 s | 58.5, 40.8 dB |
| `AIL_VAE_GPU_MM=conv` | 6.32 s | 5.94 s | the reference |
| acestep.cpp | 5.99 s, 520 MB | 5.45 s, 702 MB | 43.5, 36.6 dB |

10 s of audio decodes in 0.62 s (acestep.cpp 1.49 s) and encodes in 0.59 s (1.34 s). The memory is the process's, on the host.

On the same latents acestep.cpp's output is 58 dB from an f32 reference on
the CPU and about 43 dB on CUDA (half-precision convs); ours is 116 dB.

`ace vae encode` is the other way: a 48 kHz WAV (16, 24 or 32-bit; mono is doubled) to latents, the
mean (the first 64 of conv2's 128 channels) as a `.vae` file, tiled as `neural-codec --encode` (windows
of `chunk * 1920` samples, `overlap * 1920` of context a side; `src/media/acevae_enc.ail`). conv1 (2 to
128), five blocks (three residual units at the block's input width, snake, a conv of `2 s` taps by stride
`s` = 2, 4, 4, 6, 10), snake and conv2 (k 3). A strided conv is again one `scores32_f32` call: its keys
are `2 s` rows side by side that start `s` rows apart. The first three blocks run per segment of the
third block's output (512 rows, `AIL_VAE_ESEG`), each task from the audio it needs.

```sh
./run.sh ace vae encode VAE.gguf song.wav song.vae --chunk 256 --overlap 32
```

On the same box, 10.24 s of audio: encode 10.5 s, 1.42-1.45 GB peak; acestep.cpp 17.5-18.4 s, 1.77 GB
(as built, and AVX2-only). Against an f32 reference: max abs error 3.9e-5, SNR 105 dB; acestep.cpp's
latents are at 25 dB (the same f32 reference with the convs' inputs and weights rounded to half
precision gives the same 25 dB).

With `--gpu` (`src/media/acevae_gpu_enc.ail`) the encoder runs on the system's GPU with the decoder's products, layers
and weights, in windows of at least `AIL_VAE_GPU_ECHUNK` frames (512; 256 on Metal, about 0.5 GB of activations). `ace-synth
--device MTL0` uses it for the source of a cover or repaint and for a reference recording.

## Text to image (`flux`)

`flux` paints a picture from a prompt with the 4-step image model the music engine uses for
cover art, read from the reference runner's 4-bit MLX folder (`text_encoder/`,
`transformer/`, `vae/`, `tokenizer/`; `src/media/flux*.ail`). The prompt goes in the text
model's chat form (thinking off), padded to 512 tokens; the hidden states after layers 9, 18
and 27 of the text encoder are the transformer's text input. The transformer (5 double-stream
and 20 single-stream blocks) runs as a flow-matching Euler sampler (the reference's shifted
schedule, no guidance), and the VAE decoder turns the latents into the picture. The starting
noise is MLX's own for the seed (threefry bits, its `erfinv`, rounded to bfloat16), so a seed
gives the reference runner's picture.

```sh
./run.sh flux MODEL_DIR "a red fox sitting in snow, album cover" --seed 7 -o cover.png
./run.sh flux MODEL_DIR "PROMPT" --width 1024 --height 768 --steps 4 --verbose
```

| option | what it does |
|---|---|
| `-o FILE` | the PNG file (`image.png`) |
| `--seed N` | the noise's seed (0) |
| `--size N` | a square picture N wide (1024); `--width W --height H` for others, multiples of 16 |
| `--steps N` | sampler steps (4, the model's) |
| `--text-tokens N` | pad the prompt to N tokens and no fewer than it needs, in steps of 32 (512, the reference's): less work a step, another picture |
| `--verbose` | each stage's time |
| `--gpu` | every stage on the GPU (below); where no GPU can be opened, a line on standard error says so and the CPU does them |

On the CPU the 4-bit matrices are repacked once at load as Q4_0 blocks (MLX's `s * q + b` is
`s * (q - 8) + (b + 8 * s)`; the second part is a product of the inputs' group sums), so the
products run on AIL's Q4_0 kernels. The transformer's inputs are 8-bit a block of 32; the text
encoder's are 16-bit (two digit planes): with 8-bit inputs its padding tokens, which the
transformer also reads, lose too much (`AIL_FLUX_PLANES=3` takes 24 bits). Each stage's
weights are freed before the next loads and the file pages read for the copies are given
back, so only one stage's matrices are in memory at a time.

Against a `float32` PyTorch reference on the same dequantized weights (256x256, seed 7): the
text encoder's taps 60-90 dB SNR, one transformer step 36.5 dB, the VAE 41 dB, the whole
picture 31.9 dB 8-bit PSNR. Speed on 4 x86-64 cores at 256x256: 111 s (text encoder 23 s,
four steps 82 s, VAE 5 s), peak 3.1 GB; PyTorch with bfloat16 weights limited to AVX2 480 s
(text encoder 56 s, four steps 420 s, VAE 3 s), and 23 s with the box's AMX units.

`--gpu` (`src/media/flux_gk.ail` and the `flux_*gpu.ail` files) runs every stage on the GPU, on Metal with 4-bit matrices
unpacked once a product in the transformer, std.gpu's MLX-shaped product (`gemm_x`) in the other stages, and flash attention, each stage's weights there only while it runs. The text encoder
uses a layer once, so two sets of buffers take turns: one is filled from the file while the other computes. The
transformer's first step loads each block while the ones before it compute. With a `GemmX` shape the transformer runs its MLPs 512 tokens at a time (packed: all at once); the VAE runs its convolutions (Winograd F(4x4, 3x3), as `esrgan --gpu`) in
strips, so at 1024x1024 the buffers beside the weights stay near half a gigabyte for the transformer and 1.2 GB for
the VAE. On an NVIDIA card's tensor cores the transformer unpacks each 4-bit matrix once a product and takes all tokens at
once, with about 0.1 GB more of buffers. Where no GPU can be opened, or a stage fails on it, a line on standard error says so and the CPU makes the
picture. A task reads the model's files ahead of the stages (`AIL_FLUX_AHEAD=off`: none). Where a file keeps its
matrices on 16 bytes Metal reads the file's own pages; where not, they are copied once.

| variable | what it does |
|---|---|
| `AIL_FLUX_GEMM` | the transformer's 4-bit product: on Metal `packed` with the kilobytes of a panel's tokens, `h` for half fragments (`packed 4096 h`, the default there): `src/media/flux_packed.ail`, which unpacks a matrix once a product; or a shape of std.gpu's `GemmX` (`64 64 32 hmma nopf`, which the text encoder and the VAE take); `u4f` for the older one; on tensor cores `32` for tiles of 32 tokens, not 64 |
| `AIL_FLUX_ATT=half` | on tensor cores, the attention's queries and weights rounded to half precision: faster, less exact |
| `AIL_WINO_MUL` | the convolutions' product here and in `esrgan --gpu`: `plain`, or a SIMD-group tile (on Metal `64 64 16` here and `64 32 16` in the upscaler by default; `src/media/wino_simd.ail`); an NVIDIA card takes tensor cores unless it is `plain` |
| `AIL_FLUX_GPU_PLAIN=1` | plain kernels for the products and the attention, as on a device without 32-lane SIMD groups; slow, for checking (`whole`: with the transformer's work in the order of the tensor cores) |
| `AIL_FLUX_PROF=1` | the VAE's memory; `gpu`: what each kind of kernel took on the device, run one at a time |

## Picture upscaling (`esrgan`)

`esrgan` makes a picture 4 times larger with Real-ESRGAN (`realesrgan-x4plus`, BSD-3-Clause), the
step the music engine runs after the image model for full-size covers. It reads the ncnn model files
that the reference program `realesrgan-ncnn-vulkan` ships (`models/realesrgan-x4plus.param` and
`.bin`) and runs their graph (`src/media/esrgan.ail`): 3x3 convolutions with their fused LeakyReLU,
channel concatenations (never copied: a convolution reads the parts as it builds its rows), scaled
sums, and nearest-neighbour doubling. Each convolution row is one `scores32_f32` product over the
three input rows woven pixel by pixel. The picture goes through in tiles (`--tile`, 200 pixels)
with a margin of 10 pixels mirrored past the picture's border, as the reference does, so the
tiles join with no seam.

```sh
build/ail-llm esrgan path/to/models/realesrgan-x4plus cover.png cover4x.png --verbose
build/ail-llm esrgan path/to/models/realesrgan-x4plus cover.png cover4x.png --gpu
```

`--gpu` (`src/media/esrgan_gpu.ail`) runs the whole network on the GPU, from the picture's bytes to the large
picture's: the 3x3 convolutions are Winograd F(4x4, 3x3) in halves with f32 products, and each feature map of a
dense block is transformed once for all the convolutions that read it. It runs RRDBNet x4 models (the `x4plus` files)
and says so for any other. A 1024x1024 picture takes 0.53 GB on the device. `AIL_ESRGAN_GPU_F32=1` keeps every number in
f32 (twice the memory), to compare. `AIL_ESRGAN_PROF=gpu` runs a job at a time and says what each kernel took. `--stored` writes the PNG uncompressed: a 4096x4096 picture takes seconds to
compress, which is wasted when the caller reads it back and deletes it.

Against the reference program on the CPU's Vulkan (lavapipe, `-t 64`) on its 220x220 sample:
52.7 dB PSNR, 73% of the numbers the same and 98% within 1 (the reference stores half-precision
numbers on the GPU; the largest difference is 11). Speed on 4 x86-64 cores: 46 s for that picture
(lavapipe 156 s), so a 1024x1024 cover takes minutes on the CPU. `--gpu` on lavapipe: the same
52.6 dB against the reference, 109 s for that picture at the reference's 64-pixel tiles; against the CPU path every
number within 2 of 255 in halves and equal in f32 but for a few 1 apart (48x40 sample, one tile).

## What a build can do (`features`)

`ail-llm features` prints one name a line, for a program that runs whichever `ail-llm` it finds and must know
before it picks options. A name keeps its meaning. Builds from before this command print nothing on standard output
and exit with 2, so "the name is not there" is the safe answer for them too.

| name | meaning |
|---|---|
| `ace-synth-gpu` | `ace-synth --device MTL0` runs the whole step and the decoder on the GPU and gives its buffers back (#498: a 30 s and a 180 s Draft both peaked at 1.7 GB on an M2). Earlier builds take `--device MTL0` too, but a 30 s Draft peaked at 12 GB |
| `ace-synth-parts` | `ace-synth --parts` writes each decoded window as it is made, with a `[Part]` line for each |
| `clap-gpu` | `clap --gpu` |
| `demucs-gpu` | `demucs --gpu` |
| `dereverb-gpu` | `dereverb --gpu` |
| `esrgan-gpu` | `esrgan --gpu` |
| `esrgan-stored` | `esrgan --stored` |
| `fa-serve-gpu` | `fa-serve --gpu` |
| `flux-gpu` | `flux --gpu` runs the text encoder and the VAE on the GPU too, not only the transformer |
| `q35-greedy` | `--gpu-token q35` answers a greedy request (`--temp 0`, the default) in `--chat` and `serve`. Earlier builds answer token 0 (`!!!!`) every time; sampled requests (`--temp` above 0) and `ail-llm q35` were right |
| `q35-prefix-file` | `--prefix-file` with `--gpu-token q35`, to keep a prompt's start between runs |
| `q35-serve-starts` | `serve --gpu-token q35` goes on from where two prompts part, and keeps the starts of several kinds |
| `seedvc-gpu` | `seedvc run --gpu` |
| `serve-prefix-dir` | `serve --gpu-token q35 --prefix-dir DIR`, to keep the starts of prompts between runs of `serve` |
| `serve-think-prefill` | `serve`: `"think": false` and `"prefill": "TEXT"` with `"messages"` |
| `dory-gpu` | `--gpu-token dory`: Dory 2.0 on the GPU, at a request's count of loops |
| `hyb-gpu` | `--gpu-token hyb`: recurrent and hybrid models, latent attention, output gates, repeated layers and grouped norms whole on the GPU |
| `gem-gpu` | `--gpu-token gem`: Gemma 4 whole on the GPU |
| `loop-count` | `--loops`, `--loop-kv`, `--helper loop` and a request's `num_loops` (Dory 2.0) |
| `serve-grammar` | `serve`: `response_format`, `json_schema`, `grammar`, and `tool_choice` `required` or a function |
| `serve-logprobs` | `serve`: `logprobs`, `top_logprobs`, `frequency_penalty`, `logit_bias`, `repeat_last_n` and `ignore_eos` |
| `serve-tokenize` | `serve --http`: `/health`, `/v1/models`, `/tokenize`, `/detokenize` and `/apply-template` |
| `chat-completions` | `serve --http`: `POST /v1/chat/completions`, with thoughts and tool calls taken out of the answer |
| `chat-tools` | `--messages` and `serve`: `tools`, `tool_calls` and `chat_template_kwargs` in chat prompts |
| `whisper-gpu` | `whisper --gpu`: the audio encoder and decoder on the GPU |

## Checking the audio and picture commands (`tools/media/accept/accept.sh`)

`tools/media/accept/accept.sh` runs `demucs`, `clap`, `pt2st`, `dereverb`, `whisper`, `fa-serve`, `ace-lm`, `ace-synth`, `seedvc`,
`flux`, `esrgan` and a lyric assistant's `--chat` with the arguments Lyric Studio gives them, on the real models, and compares each
output with the reference program's (PyTorch, onnxruntime, ncnn, acestep.cpp, mlx-lm). It is for Linux and sets itself up: about
35 GB of models and packages in `WORK` (default `~/ail-llm-accept`), fetched only for the commands asked for.

| option | meaning |
|---|---|
| `--only demucs,clap` | only these commands |
| `--edge` | odd inputs instead: silence, mono, other rates and sample formats, 50 ms, one sample, empty, clipped, damaged and compressed files. Where the reference takes the input, the outputs are compared; where it does not, the command must fail with a message and no output |
| `--long` | ten minutes of input |
| `--quick` | short inputs, 3 to 11 s |
| `--gpu` | each command three times: on the CPU, on the GPU (against the reference, and against the CPU's output), and with a GPU that cannot be opened, where the CPU has to do the work and standard error has to say so, or the command stops with a message and runs again without `--gpu` as Lyric Studio does. The lyric assistant also runs as `serve`: pieces over standard input, and `"stream": true` over HTTP |

The references' answers stay in `WORK/ref`, so a second run only runs `ail-llm`. `WORK/results.jsonl` keeps every result. Song
planner codes are sampled, so only their count, the prompt's ids and the first code's scores are compared.

`tools/media/accept/accept-mac.sh` is `--gpu` for a Mac: short inputs (`SIZES="quick main"`: then the main cases), Metal against
the CPU path only, so no reference program is installed. It uses the models it finds on the internal disk, skips the other
commands, copies and deletes no model, and stops with under 10 GB free or with Discord open. On Linux without a GPU,
`VK_ICD_FILENAMES` naming Mesa's lavapipe runs the plain kernels; the SIMD-group and half-precision ones need a real GPU.

## Making a release

`ail-llm --version` prints `VERSION` of src/main.ail. There is one download for each system.

1. `tools/release/engines.sh` builds the program of Windows x64, Linux x64 and macOS arm64 from one commit, into
   `build/engines`.
2. On each system, `tools/release/app.sh ENGINE` (`app.ps1` on Windows, `sign-macos.sh` for a signed Mac app) makes the
   download around it in `build/release`: the window, the program and the licences, and on Windows and Linux
   [INSTALL.md](INSTALL.md) as the guide.
3. There, `tools/release/smoke.sh ARCHIVE MODEL.gguf` (`smoke.ps1`) unpacks it and tries the program in it: a greedy answer
   twice and the HTTP server.
4. `sha256sum ail-llm-* > SHA256SUMS` over the three. Nothing here publishes.

## Layout

The main files. Every source file says in its first lines what it is for; the chat window's (`src/chat`) are listed in
[CHAT.md](CHAT.md#how-it-fits-together).

```
src/main.ail           command line
src/serve/serve.ail    the serve subcommand: JSON lines and /v1/completions
src/serve/serve_open.ail the HTTP server opened beside standard input (`{"listen": ADDR}`)
src/serve/serve_chat.ail /v1/chat/completions
src/serve/serve_shape.ail response_format, grammar and tool_choice of a request
src/serve/serve_api.ail /health, /v1/models, /tokenize, /detokenize and /apply-template
src/serve/serve_t5.ail `serve` for a T5 file: completions, no cache
src/serve/serve_decide.ail `serve` for a decision model: `POST /v1/systemone`
src/llm/st.ail         safetensors header
src/media/esrgan.ail   `ail-llm esrgan`: Real-ESRGAN x4 from ncnn's model files, in tiles
src/media/esrgan_gpu.ail  the same network on the GPU (`--gpu`)
src/media/wino_simd.ail  its product on Metal's SIMD-group matrices, also the image decoder's (`AIL_WINO_MUL`)
src/media/flux_packed.ail  the transformer's products on Metal over unpacked matrices
src/media/flux_coop.ail  the same product and `flux --gpu`'s attention on NVIDIA's tensor cores
src/media/whisper.ail  the speech recognizer: weights, audio encoder, decoder with cross-attention
src/media/whisper_run.ail  `ail-llm whisper`: long-form transcription, logit filters, fallback, word timestamps
src/media/whisper_text.ail its byte-pair vocabulary, special tokens, words
src/media/whisper_ops.ail  products over half-precision rows, layer norm, GELU, attention, log-mel, WAV input
src/media/whisper_gpu.ail  the audio encoder on the GPU (`whisper --gpu`)
src/media/whisper_gpu_dec.ail  the decoder on the GPU: up to six decodes of a window a pass, the word times' pass
src/media/whisper_gpu_mul.ail  the two's matrix products on Metal (tools/media/whisper_mul_sim.sh checks them as C++)
src/media/whisper_dec.ail  the decoder's one-token step: weights looked up once, q/k/v in one region
src/llm/gguf.ail       GGUF header: metadata and the tensor table (`ail-llm gguf FILE` prints them)
src/llm/gguf_model.ail a model from a GGUF file: config from the metadata, layers, norms
src/llm/mlxg.ail       an MLX directory read as a GGUF file (Qwen 3.5): metadata from config.json, GGUF names, matrices in place
src/llm/gmoe.ail       the mixtures' experts on the GPU (`--gpu-moe exact`): block kernels, folds, a pass's tokens batched
src/llm/gq.ail         GGUF formats: Q4_0, Q8_0 and Q2_K to Q6_K rows read in place; one token or a block
src/llm/quant.ail      bf16 table, 4- and 8-bit quantized matrix-vector and matrix kernels
src/llm/mlx_gemma.ail  Gemma 3's configuration from an MLX directory
src/llm/wide8.ail      8-bit MLX matrices read as 4-bit ones of twice the columns
src/llm/model.ail      config, loading, the decoder and its KV cache
src/llm/ssm.ail        state-space layers (Mamba, Mamba 2 and the hybrids): convolution, selective scan, the recurrent state in the cache
src/llm/lfm.ail        LFM2's short convolutions (`lfm2`, `lfm2moe`) and their state beside the KV cache
src/llm/gdn.ail        Qwen3-Next's and Qwen 3.5's gated delta net and gated attention (`qwen3next`, `qwen35`), Kimi Linear's delta attention (`kimi-linear`), the state and its rewind
src/llm/grec.ail       the recurrent layers' convolutions, scans, delta rule and wkv on the GPU, their states kept there (`--gpu-layers exact`)
src/llm/gemma3n.ail    Gemma 3n: AltUp streams, LAuReL, per-layer inputs, sparsity, shared KV (`gemma3n`)
src/llm/gemma4.ail     Gemma 4's dense decoders: heads of two widths, per-layer inputs, shared KV (`gemma4`; also Domyn-Edge)
src/llm/limite.ail     Limite: value embeddings, exclusive self attention, MUDD connections (`limite`)
src/llm/quark.ail      Quark: value residuals, short convolutions beside the window attention (`quark`)
src/llm/folded.ail     Hadamard-folded weights (`prism.hadamard.*`): the inputs' turn before each product
src/llm/trellis.ail    the trellis formats of Gyro files (TQ2_T, TQK6 to TQP7), their codebook in `trellis_table.ail`
src/llm/trellis_k.ail  their products for `--act 8`
src/llm/ptq1s.ail      PTQ1_S, the ternary type of Pack of Pups' experts, and PTQ1_0 tables read in place
src/llm/fq4.ail        FQ4_G256, the 4-bit type of Betelgeuse's Muse Glimmer file
src/llm/forktypes.ail  type numbers with several meanings, told apart by the tensors' sizes
src/llm/stq.ail        STQ1_0, the ternary type of AngelSlim's Hy4 files, its products by `rows_tq2_0`
src/llm/i2s.ail        I2_S, bitnet.cpp's ternary type, and its BitNet files (`bitnet-b1.58`, `bitnet-25`)
src/llm/hyv4.ail       Hy4 preview files under the name `hyv4`: the header renamed to `hy_v4`
src/llm/snloop.ail     SenseNova Loop: Qwen 3.5's layers, some run twice, with residual streams (`sensenova_loop`)
src/llm/rnano.ail      Raon-1 nano: per-layer inputs and its folded files (`raon1nano`), beside g5n.ail
src/llm/relay.ail      Matilda Quokka: Qwen 3.5's layers with an affine map between two of them (`quokka`)
src/llm/mallard.ail    Obit Mallard: Qwen 3.5 with attention from compressed latents and an indexer (`mallard`)
src/llm/olala.ail      Olala: Mamba-3 and tensor-product attention over states of one length (`olala`)
src/llm/ds41_config.ail DeepSeek V4.1 files with the keys of config.json and Engram's tables in 8-bit floats
src/llm/ergo_logits.ail Ergo files that keep the logits of their residual scales: the header renamed, the scales made from them
src/llm/mistral5.ail   NemoChonk files under the name `mistral5`: the header renamed to `nemochonk`, merges from the token order
src/llm/ernie5.ail     ERNIE 5.5 Flash: DeepSeek V4's streams and compressed attention beside picked latent attention (`ernie5_5`)
src/llm/maxwell.ail    Maxwell V1 Flash: MiniMax M3's block-sparse attention in DeepSeek V4's streams (`maxwell-moe`)
src/llm/nemo.ail       NemoChonk: three residual streams, delta-net layers of three updates a token, picked attention (`nemochonk`)
src/llm/gdory.ail      Dory 2.0's whole-token GPU plan (`--gpu-token dory`)
src/llm/gnv.ail        the whole-token plan for NVIDIA cards on CUDA and Vulkan (`--gpu-token stdh`); its kernels in gnv_msl.ail
src/llm/ghyb.ail       the whole-token GPU plan of recurrent and hybrid models (`--gpu-token hyb`); RWKV in ghyb_rwkv.ail and ghyb_rwkv6.ail, latent attention in ghyb_mla.ail, experts in ghyb_moe.ail, delta nets in ghyb_gdn.ail, other attention kinds in ghyb_attx.ail, a token's attention over the whole chip in ghyb_attp.ail, biases, norms and activations in ghyb_opts.ail
src/llm/ggem.ail       the whole-token GPU plan of Gemma 4 (`--gpu-token gem`)
src/llm/gkprod.ail     the matrix products of gdory.ail's, ghyb.ail's and ggem.ail's plans, in the file's GGUF blocks
src/llm/gkprod_nv.ail  the same products on CUDA and Vulkan, with the packed matrices and kernels of gnv.ail
src/llm/gkrows.ail     the rows of a pass's tokens in an embedding table, unpacked on the card (CUDA, Vulkan)
src/llm/gahead.ail     the next token's step of ghyb.ail's and ggem.ail's plans encoded while one runs (Metal)
src/llm/gown.ail       what gq35.ail's, gdory.ail's, ghyb.ail's and ggem.ail's plans have in common: states, caches, prompts' starts
src/llm/dory2.ail      Dory 2.0: Gated DeltaProducts, attention and MLPs, the middle layers looped under a condition (`dory2`)
src/llm/hrm.ail        HRM-Text: a low and a high stack run in cycles, a cache slot a pass (`hrm_text`)
src/llm/zaya.ail       ZAYA1: convolved attention, delayed values, one expert by an MLP router (`zaya1`)
src/llm/prefill.ail    the prompt in blocks of tokens through each layer together
src/llm/krun.ail       long prompt runs of MLX 4-bit recurrent and hybrid models
src/llm/kblock.ail     prompt blocks of the 8-bit mode on the pass kernels; `ail-llm prefill` stage timer
src/llm/engine.ail     resident engine: KV prefix reuse across requests, saved caches
src/llm/ahead.ail      work ahead while idle: continue the last answer, prefetch the accepted one
src/llm/kv8.ail        the 8-bit KV cache (`--kv i8`): writing, attention by integer dots, its tests
src/llm/kvfile.ail     prefix caches in files: save, load, the weights' SHA-256
src/llm/kvstate.ail    the recurrent state in prefix files (format 2): state-space, RWKV, short convolutions, gated delta nets
src/llm/spec.ail       drafts: guessed tokens fed as a block, kept while the model agrees
src/llm/memo.ail       memo files: greedy continuations by a chain hash of the prefix, any machine
src/llm/tok.ail        tokenizer: special tokens cut out, byte-level BPE (pre-tokenizer, merges)
src/llm/pre.ail        pre-tokenizers: llama.cpp's by name, a tokenizer.json's steps
src/llm/rx.ail         the regex engine the pre-tokenizers run on
src/llm/ucat.ail       Unicode categories, white space and lowercase (tables in ucat_data.ail)
src/llm/tok_spm.ail    SentencePiece (by score), unigram (Viterbi) and BPE over characters
src/llm/tok_wpm.ail    WordPiece (GGUF `bert`)
src/llm/tok_plamo.ail  PLaMo 2 and 3's tokenizer (Viterbi by scores, byte fallback)
src/llm/enc.ail        encoders: BERT, Nomic, Jina v2, ModernBERT, T5's encoder, EmbeddingGemma
src/llm/decide.ail     `ail-llm decide`: decision models (Clef's joint head, vLLM Decision 2's, the `/v1/systemone` request and answer)
src/llm/decide_lab.ail label decision models: a prompt a question, the logit of each option's label (OpenJev, Lev, Kev and others)
src/llm/embed.ail      `ail-llm embed`: pooling, dense projections, normalization
src/llm/enc_card.ail   the encoders' whole pass on the GPU (`embed --gpu`), in half precision
src/llm/t5_card.ail    T5's decoder on the GPU (`--gpu-token`), a token a run
src/llm/t5.ail         T5's decoder with cross-attention, greedy generation
src/llm/enc_gpu.ail    the song encoders' stacks whole on the GPU (`ace-synth --device MTL0`)
src/llm/genc.ail       the encoders' and T5's products on the GPU (`--gpu-layers exact`), the CPU's bits
src/llm/tok_json.ail   reads vocab, merges and added tokens from tokenizer.json
src/llm/tok_table.ail  the tokenizer as one flat table, cached on disk and mapped
src/llm/sample.ail     the sampling chain and its seeded random generator
src/llm/stop.ail       stop rules on the generated text
src/llm/chat.ail       chat templates: messages, tools and calls as each template takes them
src/llm/calls.ail      an answer taken apart: thoughts, content and tool calls, in the form learned from the chat template
src/llm/grammar.ail    GBNF grammars followed a byte at a time, which bind an output (`GenOpts.grammar`)
src/llm/schema.ail     JSON schemas and regular expressions as grammars
src/llm/forced.ail     the grammar of a whole chat answer: a tool call, or JSON after a thought
src/llm/generate.ail   the generation loop that the command line and the server share
src/llm/gate.ail       the checker gate (`--gate`): each finished AIL line checked, an error spliced or banned, the cache kept
src/llm/gate_cmd.ail   `ail-llm gate` and `ail-llm closure`: one gated completion against a re-prompt, the survey of false errors
src/media/ace_dit.ail  `ail-llm ace-dit`: the music DiT, its sampler, guidance and noise
src/media/seedvc_gpu.ail `seedvc --gpu`: the voice converter's diffusion network on the GPU
src/media/seedvc_content_gpu.ail its speech encoder there, on whisper_gpu.ail's
src/media/pconv_gpu.ail Metal's convolutions over packed weights, and the windows of a stage (`tools/media/pconv_gpu_sim.sh` checks them)
src/media/packed_gpu.ail Metal's products over packed half-precision weights (`tools/media/packed_gpu_sim.sh` checks them)
src/media/seedvc_pitch_gpu.ail its pitch tracker's convolutions there
src/media/seedvc_reg_gpu.ail its length regulator there
src/media/ace_dit_gpu.ail the DiT's Q8_0 products on the GPU (`--gpu`)
src/media/demucs.ail   `ail-llm demucs`: the source splitter, its segments and shifts
src/media/demucs_ops.ail the splitter's pieces: WAV, safetensors, FFT, products, convolutions, norms
src/media/torchfile.ail `ail-llm pt2st`: PyTorch checkpoints (zip or legacy form) read in AIL, written as safetensors
src/media/demucs_gpu.ail `demucs --gpu`: the splitter's network on the GPU, one list of jobs a segment
src/media/demucs_gpu_simd.ail its Metal kernels: products and attention over SIMD groups (`tools/media/demucs_gpu_sim.sh` checks them)
src/media/demucs_gpu_pack.ail its Metal kernels over packed weights, and their attention (`tools/media/demucs_pack_sim.sh` checks them)
src/llm/media.ail      products for the media models: GGUF weights by name, 8-bit token-batched matmuls
src/llm/guided.ail     checker-guided decoding (`--check-guided`): picks masked by the compiler's guide, forced runs, head rows
src/ail.pkg            the root package's manifest: the guide's package (build/guide-lite, which run.sh copies from .ail-src)
tools/ref/ref.py       NumPy reference forward pass (test oracle only)
tools/ref/gguf_ref.py  the same on a GGUF file: Q4_0, Q8_0, Q4_K, Q6_K, F32 and F16 tensors dequantized
tools/ref/t5_ref.py    the same for an encoder-decoder (T5)
tools/ref/ssm_ref.py   the reference's state-space layers: ggml's ssm_conv and ssm_scan in float64
tools/embedcheck.py    `embed` against llama-embedding: ids and cosine similarity
tools/make_8bit.py     an 8-bit test model from a 4-bit one, quantized as MLX does
tools/check.sh         checks tokens and generations against the reference
tools/trace.py         keystroke trace: serve against fresh runs, timings and equality
tools/trace-prompt.txt the trace's fixed prompt text
tools/ahead.py         work ahead over --http: paced sessions, off against on, equality
tools/share.py         concurrent requests over --http: K clients, solo against shared, tok/s, latency, equality
tools/servecheck.py    serve under load: 3 clients against one-shot runs, memory mappings left behind
tools/apicheck.py      serve against llama.cpp's server: the same requests to both, equal answers
tools/modecheck.py     how far an opt-in mode moves tokens and logits from the default, and the speeds
tools/kvcheck.py       `--kv i8` against f16: exactness, tokens, long prompts' memory and speed
tools/samebits.py      same-bits test: logits and tokens of a tiny built-in model, hashed (samebits.expect)
tools/synth_model.py   a random model with the 1.5B coder model's shapes, for timing without a download
tools/ceiling/         C reference kernels (measurement only): what the hardware does, for notes/gaps.md
notes/gaps.md          profile and the list of what ail-llm needs from AIL, with the issues filed
docs/EDGE.md           ideas where AIL's design gives ail-llm an edge, ranked, with their status
docs/GATE.md           the checker gate: use, what it does, measured against a re-prompt, limits
tools/gate/            the gate's 20 tasks, run.sh and summary.py
tools/guide/           checker-guided decoding measured: 10 AIL-writing prompts, plain against guided (run.sh, measure.py)
docs/RESEARCH.md       research round: any format in one kernel, memory, exact shortcuts, GPU plan, order of work
docs/QUALITY.md        what each format and mode costs in quality, beside llama.cpp, and how to repeat it
docs/USAGE.md          this file
docs/INSTALL.md        the guide that comes with the downloads
docs/CHAT.md           the chat window
docs/ARCHITECTURES.md  which model families run, and how each was checked
docs/BENCHMARKS.md     the measured tables: machine, models, commands
docs/REFERENCE.md      every timed run: machine, commit, AIL commit, prompt, current against reference
```
