# ail-llm: roadmap

> **History.** This is a working document of November 2026, kept as it was written. Much of it has been built or overtaken
> since. What ail-llm does today is in the [README](../README.md) and [USAGE.md](USAGE.md); measured speeds are in
> [BENCHMARKS.md](BENCHMARKS.md).

Date: 2026-11-28. Status: proposal from the planning lane; nothing here is built yet.

Goal: run our coder model in pure AIL as far as it can go, then reach the breadth of
features that runners like llama.cpp offer, written only in AIL. No C shims, no
platform math libraries, no hand-written GPU shaders. GPU support comes from the AIL
compiler (kksimp/ail#1599). Exactness against a reference stays the rule for every change.

## 0. Where we are

About 680 lines: `src/main.ail` (greedy CLI, `--chat` with one hard-coded template,
`tokenize`), `src/llm/st.ail` (safetensors header), `quant.ail` (MLX affine 4/8-bit
matvec, integer two-lane 4-bit kernel), `model.ail` (one architecture, the Qwen2 decoder,
one token per step, a growing `List[float]` KV cache), `tok.ail` (byte-level BPE from
`tokenizer.json`, one pre-tokenizer). `tools/check.sh` compares token ids and greedy
tokens with `tools/ref/ref.py` (NumPy) and needs a real model directory.

Facts that shape the plan:

- `fs.map` gives a zero-copy `bytes` view; `d.u16_le`, `i64_le`, `f32_le` and friends read
  it. That is enough for GGUF.
- `par for` and `[f(x) par for x in xs]` are the threads. `par` loses below roughly 0.5 M
  multiply-adds per loop (lane C note 7).
- `net.serve` answers a whole `Response` at once (std.net.11). It has no streamed
  response, so server-sent events need our own HTTP/1.1 writer over raw TCP
  (`net.listen`), or an upstream feature. See lane L14.
- Scalar kernels reach about 2.9 GMAC/s per core (4-bit, integer two-lane). Register
  spills, missing unrolling and stepped-index bounds checks (#1598) cap anything wider.
- The `gguf` PyPI package (0.19) installs here. Verified: it quantizes and dequantizes
  F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1; it only dequantizes the K formats
  (Q2_K to Q6_K) and the IQ formats (`quantize` raises `NotImplementedError`).

## 1. Feature inventory

Mark: **v0.1** must-have, **later**, **skip**. "Today" is what ail-llm has now.

| llama.cpp feature | Mark | Today |
|---|---|---|
| GGUF v2/v3 reader (metadata, tensor table, alignment, mmap) | v0.1 | none |
| GGUF split files (`-00001-of-0000N`) | later | the parts are mapped as one view; `ail-llm join` makes one file of them |
| MLX safetensors directory (not in llama.cpp; ours) | v0.1 | yes |
| F32, F16, BF16 tensors | v0.1 | BF16 scales only |
| Q8_0, Q4_0 | v0.1 | none |
| Q4_K, Q5_K, Q6_K (the `_K_M`/`_K_S` mixes) | v0.1 | none |
| Q4_1, Q5_0, Q5_1, Q3_K, Q2_K | later | none |
| IQ formats, TQ1/TQ2 | skip for now | none |
| Architectures: llama/mistral, qwen2, qwen3 | v0.1 | qwen2 (MLX names) |
| Architectures: gemma (2, 3), phi (3, 4) | v0.1 | none |
| Other text decoders (deepseek, mixture-of-experts, mamba, rwkv) | later | none |
| Encoders, embeddings models, rerankers | later | none |
| Vision and audio (mtmd), TTS | skip for now | none |
| Tokenizer: BPE (`gpt2`) with pre-tokenizer variants | v0.1 | one variant |
| Tokenizer: SentencePiece (`llama`), byte fallback | v0.1 | none |
| Tokenizer: Unigram (`t5`), WordPiece, RWKV | skip | none |
| Special tokens, BOS/EOS rules, `--special`, detokenize with partial UTF-8 | v0.1 | partial |
| Sampling chain: temperature, top-k, top-p, min-p, repeat/frequency/presence penalties, seed, logit bias | v0.1 | all but frequency/presence penalties and logit bias |
| Samplers: typical, top-n-sigma, XTC, DRY, mirostat 1/2, dynatemp | later | none |
| Grammars (GBNF), JSON schema to grammar | v0.1 (GBNF), later (lazy grammars) | none |
| KV cache with sequences, remove/shift, context shift | v0.1 | append only |
| Batch decode (many positions per call), prefill | v0.1 | one token per call |
| Parallel sequences in one batch (`-np`) | later | none |
| Chat templates: built-in formats chosen from `tokenizer.chat_template` | v0.1 | ChatML family |
| Full Jinja templates, tool calls, reasoning formats | later | none |
| `llama-cli`: prompt, file, `-n`, `-c`, `-s`, sampling flags, conversation mode, reverse prompt | v0.1 | `-n`, `--chat` |
| `llama-server`: `/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`, streaming, `/tokenize`, `/detokenize`, `/completion` | v0.1 | none |
| Server: slots, `cache_prompt`, `/props`, `/slots`, `/metrics`, API key | later (prefix reuse is L19) | none |
| Server: `/v1/embeddings`, `/rerank`, `/infill`, web UI | later | none |
| `llama-bench` (prompt and generation speed, table/JSON output) | v0.1 | stderr timings |
| `llama-perplexity` | v0.1 | none |
| `llama-tokenize` | v0.1 | yes |
| `llama-quantize`: F32/F16 to Q8_0, Q4_0 | v0.1 | none |
| `llama-quantize`: K formats, imatrix | later | none |
| Convert MLX directory to GGUF (our `convert`) | later | none |
| Session/state save and load (`--prompt-cache`) | later | none |
| LoRA adapters (GGUF adapters, scale), control vectors | later | none |
| Speculative decoding (draft model), lookup decoding | later | none |
| Threads (`-t`), mmap; mlock, NUMA | v0.1 (mmap, all cores), later (`-t`), skip (NUMA) | mmap, `par` |
| GPU offload (`-ngl`) | later, blocked on #1599 | none |
| Model download (`-hf`) | skip | none |
| `libllama` C API | skip; the AIL `engine` module is the API | none |

v0.1 in one sentence: a GGUF or MLX model of the four families, in F32/F16/BF16, Q8_0,
Q4_0 or a K mix, runs through `cli`, `server`, `bench`, `perplexity` and `tokenize` with
llama.cpp's flag names, on Linux and macOS CPUs, and every piece has a test that needs no
downloaded model.

## 2. Architecture

One AIL module per directory under `src/`. A file has one owner lane. Shared files are
written once by lane L0, with every dispatch line and stub already in place, so no later
lane edits a file it does not own.

```
src/main.ail            subcommand dispatch only (L0, then frozen)
src/fmt/                file formats -> ModelFile
  types.ail             Kind, Meta, TensorRef, ModelFile            (L0)
  gguf.ail              GGUF reader                                 (L1)
  st.ail, mlx.ail       safetensors, MLX directory -> ModelFile     (L0)
  gguf_write.ail        GGUF writer                                 (L16)
src/kern/               weights as linear maps
  lin.ail               Lin, the dispatch on Kind                   (L0)
  vec.ail               dot, axpy, rms norm, softmax, activations   (L0)
  mlx.ail               affine 4/8-bit (today's kernels)            (L0)
  plain.ail             F32, F16, BF16                              (L3)
  q8_0.ail q4_0.ail q4_1.ail q5_0.ail q5_1.ail                      (L3)
  qk.ail q4_k.ail q5_k.ail q6_k.ail (q3_k, q2_k later)              (L4)
src/arch/               the decoder
  spec.ail              ArchSpec, Weights                           (L0)
  graph.ail             the one decoder, driven by ArchSpec         (L8)
  llama.ail qwen.ail    ArchSpec and tensor names per family        (L8)
  gemma.ail phi.ail                                                 (L9)
src/tok/
  vocab.ail             Vocab from GGUF metadata or tokenizer.json  (L5)
  bpe.ail pre.ail       BPE and its pre-tokenizer variants          (L5)
  spm.ail               SentencePiece                               (L6)
  detok.ail             ids to bytes, UTF-8 holding for streams     (L5)
src/sample/
  chain.ail             Sampler, Chain                              (L7)
  basic.ail penalties.ail extra.ail                                 (L7)
  gbnf.ail schema.ail   grammar parser/matcher, JSON schema         (L13)
src/chat/template.ail   chat formats                                (L11)
src/engine/
  kv.ail ctx.ail        KV cache, Context, decode                   (L10)
  state.ail             save/load                                   (L10)
  lora.ail draft.ail    adapters, speculative decoding              (L17)
  resident.ail          prefix reuse, snapshots                     (L19)
src/server/             http.ail (SSE), openai.ail, slots.ail       (L14)
src/cmd/                cli.ail (L12), server.ail (L14), bench.ail
                        perplexity.ail tokenize.ail (L15),
                        quantize.ail convert.ail (L16)
tools/ref/              Python oracles and fixture generators       (L2)
tools/test.sh           runs every suite; prints only failures      (L0)
```

### Interfaces (the contracts L0 freezes)

Signatures are the plan; L0 may adjust spelling to what `ail check` accepts, then they
change only through a pull request that names every lane affected.

```ail
# fmt
pub enum Kind { F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Mlx4, Mlx8 }
pub enum Meta { Int(int), Num(float), Text(str), Flag(bool), Ints(List[int]), Nums(List[float]), Texts(List[str]) }
pub struct TensorRef { name str, kind Kind, shape List[int], off int, nbytes int, aux List[int] }
pub struct ModelFile { d bytes, meta Map[str, Meta], tensors Map[str, TensorRef] }
pub fn open(path str) ModelFile ! Fail          # a .gguf file or an MLX directory
```

Both loaders give GGUF names: metadata keys (`general.architecture`,
`llama.block_count`, `tokenizer.ggml.tokens`) and tensor names (`blk.0.attn_q.weight`).
The MLX loader translates `config.json`, `tokenizer.json` and its tensor names; `aux`
holds what a format needs beyond `off` (MLX: scales and biases offsets, group size). The
rest of the program never learns which file format it read.

```ail
# kern
pub struct Lin { kind Kind, rows int, cols int, off int, aux List[int] }
pub fn lin(f ModelFile, name str) Lin ! Fail
pub fn matvec(d bytes, m Lin, x List[float]) List[float]            # rows outputs
pub fn matmat(d bytes, m Lin, xs List[float], n int) List[float]    # n inputs of cols; prefill
pub fn row(d bytes, m Lin, r int) List[float]                       # dequantized row r
pub fn rows_dot(d bytes, m Lin, rs List[int], x List[float]) List[float]   # chosen rows only
```

A format file provides exactly two functions, `dot_FMT(d bytes, at int, x List[float],
n int) float` (one row against x) and `dequant_FMT(d bytes, at int, n int) List[float]`.
`lin.ail` loops rows under `par` and dispatches on `Kind`; the default `matmat` and
`rows_dot` call `dot_FMT`. A format may later add its own fast `matvec_FMT`; that is one
dispatch line, queued through L18.

```ail
# arch
pub struct ArchSpec {
    dim int, n_layers int, n_heads int, n_kv int, head_dim int, ffn int, vocab int, ctx int,
    eps float, rope_theta float, act Act,            # Silu or GeluTanh
    qkv_bias bool, qk_norm bool, fused_qkv bool, fused_gate_up bool,
    post_norms bool, embed_scale float, attn_softcap float, final_softcap float,
    window int, window_every int, tied_head bool }
pub fn load(f ModelFile) Model ! Fail               # picks the family by general.architecture
pub fn forward(m Model, mut kv Kv, seq int, toks List[int], pos0 int, want Want) List[float]
```

One decoder serves all four families; a family file only fills `ArchSpec` and the tensor
name table. `Want` is `Last`, `All` (perplexity) or `Rows(List[int])` (restricted head).
New families that fit the flags cost one file; one that does not adds a flag in `spec.ail`
through L8's owner.

```ail
# tok
pub fn load(f ModelFile) Tokenizer ! Fail
pub fn encode(t Tokenizer, s str, add_special bool, parse_special bool) List[int]
pub fn piece(t Tokenizer, id int) bytes
pub struct Detok { held bytes }                      # mut d.push(t, id) str: whole UTF-8 only

# sample
pub struct Cand { id int, logit float }
pub trait Sampler { fn apply(mut self, mut c List[Cand]); fn accept(mut self, id int) }
pub fn chain(p Params, t Tokenizer) Chain ! Fail     # llama.cpp's default order
pub fn pick(mut ch Chain, logits List[float]) int

# engine
pub fn new(m Model, t Tokenizer, p Params) Context
pub fn decode(mut c Context, b Batch) ! Fail         # Batch: tokens, positions, seq ids, logits flags
pub fn logits(c Context, i int) List[float]
pub fn seq_rm(mut c Context, seq int, p0 int, p1 int); seq_shift; seq_cp
pub fn generate(mut c Context, prompt List[int], p GenParams, on_token fn(str) bool) Stats
```

`cmd/` and `server/` use only `engine`, `tok`, `sample` and `chat`. They never touch
`kern` or `arch`.

### Numbers

- Dequantized weights are bit-exact f32 values as the `gguf` package computes them.
- Activations stay `float` (f64) with a fixed summation order (per row, left to right;
  integer kernels sum exactly inside a group), as now. The NumPy reference follows the
  same rule, so greedy tokens are identical, not merely close.
- llama.cpp itself sums in f32 in SIMD order, so bit equality with it is impossible for
  any second implementation. Against llama.cpp we promise the same top token on the
  owner's check prompts and logits within a stated tolerance, measured on his machines.
- A move to f32 activations (speed, cache size) is one deliberate change in L18 that
  changes the runner and the reference in the same pull request.

## 3. Testing that keeps exactness

No test needs a downloaded model. `tools/test.sh` builds fixtures into `build/fixtures/`
(never committed) with a venv holding `numpy`, `gguf`, `tokenizers`, `sentencepiece`,
then runs each suite and prints only failures. Each lane adds one suite file under
`tests/` and one line in `tools/test-suites.txt`.

1. **Dequant, per format** (`tools/ref/quant_ref.py`). For formats the package can
   quantize: random f32 rows through `gguf.quants.quantize`. For K formats: random block
   bytes with finite f16 scale fields (any such block is valid). Expected values from
   `gguf.quants.dequantize`, written as hex f32. AIL's `dequant_FMT` must match every
   bit. Cases include all-zero blocks, extreme scales, and row lengths of one block and
   of many.
2. **Dot, per format.** `dot_FMT(row, x)` equals the f64 left-to-right sum over the
   dequantized row, exactly when the kernel is the plain one, and within 1 ulp-scaled
   bound for an integer kernel, with the bound written in the test.
3. **GGUF reader.** Files written by `gguf.GGUFWriter` with every metadata type, arrays,
   odd alignments, v2 and v3; the reader's dump must equal `gguf.GGUFReader`'s. Truncated
   and corrupt files must fail with a message, never trap.
4. **Tiny models** (`tools/ref/gen_tiny.py`). Seeded random weights, 2 layers, dim 64
   (dim 256 for the K, IQ and TQ formats, whose rows are a multiple of 256 weights),
   vocab 300 to 600, one per family and per option that changes the graph (tied head,
   qkv bias, qk norm, fused qkv, soft cap, sliding window, post norms), each written in
   F32, Q8_0, Q4_0 and, by random valid blocks, the K formats; also as an MLX directory.
   The generator rejects a seed when the top-two logit margin of any checked step is
   under 1e-3, so greedy tokens cannot flip on rounding.
5. **Forward, per family** (`tools/ref/ref.py`, generalised to read `ModelFile`-shaped
   input through the `gguf` package). Greedy ids identical for 16 steps on three
   prompts; final logits within 1e-9 relative. Batch decode must equal token-by-token
   decode exactly.
6. **Tokenizers.** BPE: a tokenizer trained locally with `tokenizers` on repository
   text, per pre-tokenizer variant; ids must equal the package's on a corpus of hard
   strings (mixed scripts, emoji, long whitespace, digits, special tokens inside text,
   invalid UTF-8). SentencePiece: a model trained locally with `sentencepiece`, the same
   corpus, ids equal; round trip decode equal.
7. **Samplers.** Each sampler against a small NumPy model of llama.cpp's definition on
   fixed logits; seeded draws use our own documented generator, so the Python twin
   reproduces them. Grammar: accept/reject tables for GBNF texts, and a generated
   sample must parse under the grammar.
8. **Server.** A scripted client (`curl` in the suite) against a tiny model: response
   JSON shapes checked field by field against recorded OpenAI-style examples; the
   streamed deltas concatenated must equal the non-streamed text for the same seed.
9. **Real models, owner's machines only.** `tools/check.sh MODEL` stays, extended to
   GGUF, and gains a comparison with a llama.cpp binary when one is on the path (top
   token, perplexity within 0.5 percent). This is the release gate, not the lane gate.

## 4. Lanes

Each lane works on a short-lived branch and merges by pull request. "Done when" is a
suite in `tools/test.sh` that passes with the existing suites and `tools/check.sh`
still at "all match". None of waves 0 to 3 is blocked on a compiler issue: they are
correctness work on scalar kernels. #1596 (FFI stack arguments) blocks nothing now that
C libraries are out of scope.

### Wave 0 (alone, short)

**L0 Skeleton and contracts.** Splits the current code into the directories above
without changing behaviour: `fmt/types.ail`, `fmt/st.ail`, `fmt/mlx.ail` (MLX names to
GGUF names), `kern/lin.ail`, `kern/vec.ail`, `kern/mlx.ail`, `arch/spec.ail`,
`main.ail` with every subcommand dispatched to a stub in `src/cmd/`, every `Kind`
dispatched to a stub `dot_`/`dequant_` that fails with "format not built yet",
`tools/test.sh`, `tools/test-suites.txt`, and README/AGENTS updates. Provides every
interface in section 2. Done when `tools/check.sh` is unchanged on the current model
and `ail check` passes on all stubs.

### Wave 1 (parallel after L0)

**L1 GGUF reader.** Owns `fmt/gguf.ail`. Consumes `types.ail`; provides `open` for
`.gguf`: header, all metadata types, tensor table, alignment, bounds checks on every
offset. Done when test 3 passes, including the corrupt-file cases.

**L2 Oracles and fixtures.** Owns `tools/ref/` (Python only). Provides `gen_tiny.py`,
`quant_ref.py`, the generalised `ref.py`, tokenizer trainers, and the fixture layout
other lanes read. Lands first in the wave with the llama family; adds one family or
format per later request. Done when `tools/test.sh --fixtures` builds everything in
under a minute and `ref.py` on the MLX tiny model agrees with today's runner.

**L3 Plain and simple block kernels.** Owns `kern/plain.ail`, `q8_0.ail`, `q4_0.ail`,
`q4_1.ail`, `q5_0.ail`, `q5_1.ail`. Provides `dot_` and `dequant_` for each. Done when
tests 1 and 2 pass for F32, F16, BF16, Q8_0, Q4_0 (the other three may follow in the
same lane).

**L4 K kernels.** Owns `kern/qk.ail` (6-bit scale unpacking, shared), `q4_k.ail`,
`q5_k.ail`, `q6_k.ail`. Done when tests 1 and 2 pass for the three formats on random
valid blocks. Q3_K and Q2_K are a follow-up in the same files.

**L5 Vocabulary and BPE.** Owns `tok/vocab.ail`, `bpe.ail`, `pre.ail`, `detok.ail`.
Moves today's `tok.ail` behind `tok.load`; reads tokens, merges, token types and
`tokenizer.ggml.pre` from metadata; adds the pre-tokenizer variants the four families
use; special-token parsing; BOS/EOS rules. Done when test 6 (BPE half) passes per
variant.

**L6 SentencePiece.** Owns `tok/spm.ail`. Score-driven merges as llama.cpp does them,
space prefix, byte fallback, unknown token, control tokens. Consumes `vocab.ail`
(L5 lands its struct first; L6 starts against the L0 stub). Done when test 6 (SPM
half) passes.

**L7 Sampling chain.** Owns `sample/chain.ail`, `basic.ail`, `penalties.ail`,
`extra.ail`. Consumes only `List[float]` logits and `tok.piece`. Provides the v0.1
samplers, llama.cpp's default chain order and flag names, a seeded generator; then
the later samplers in `extra.ail`. Done when test 7 (sampler half) passes.

**L8 Decoder, llama and qwen families.** Owns `arch/graph.ail`, `llama.ail`,
`qwen.ail`. Rewrites today's `model.ail` as the `ArchSpec`-driven decoder with
`forward` over many positions. Consumes `kern` and `ModelFile`; works on the MLX path
until L1 and L3 merge. Done when test 5 passes for llama, qwen2 and qwen3 tiny models
in F32 and MLX, and `tools/check.sh` still matches.

### Wave 2

**L9 Gemma and phi families.** Owns `arch/gemma.ail`, `phi.ail`. Needs L8's decoder;
may ask L8's owner for a flag. Covers embedding scale, GELU, soft caps, sliding
windows, post norms, fused qkv and gate/up. Done when test 5 passes for each option.

**L10 Engine.** Owns `engine/kv.ail`, `ctx.ail`, `state.ail`. Consumes `arch.forward`,
`tok`, `sample`. Provides `Context`, `Batch`, `decode`, sequence operations, context
shift, `generate`, and state save/load. Done when batch decode equals stepwise decode
on every tiny model, a shift that recomputes the kept part (or restores it from a prefix
cache) equals a fresh run on the shifted context, and a saved state resumes to identical
tokens. (A shift that keeps the old keys and values cannot equal a recomputed context:
they were computed while the dropped tokens were visible. See [RESEARCH.md](RESEARCH.md).)

**L11 Chat templates.** Owns `chat/template.ail`. Recognises the common formats from
`tokenizer.chat_template` text (as llama.cpp's built-in list does) and formats
messages; `--chat-template NAME` overrides. Done when each format's output equals a
recorded expected string. A Jinja subset interpreter is the follow-up in this lane.

**L12 CLI.** Owns `cmd/cli.ail`. Consumes `engine`, `chat`, `sample`. llama-cli flag
names, prompt from argument or file, conversation mode on a terminal, reverse prompts,
timing line as llama.cpp prints it. Done when a script of flag cases passes on a tiny
model and unknown flags fail with usage.

**L13 Grammars.** Owns `sample/gbnf.ail`, `schema.ail`. Provides a `Sampler` that masks
candidates by a GBNF grammar, and JSON schema to GBNF. Consumes `tok.piece`. Done when
test 7 (grammar half) passes.

### Wave 3

**L14 Server.** Owns `src/server/`, `cmd/server.ail`. Non-streamed endpoints on
`net.serve`; streamed ones through its own HTTP/1.1 chunked writer on `net.listen`
(and files an AIL issue asking for a streamed `respond`; switch when it lands). One
worker task owns the `Context`; requests queue. Done when test 8 passes.

**L15 Bench, perplexity, tokenize.** Owns `cmd/bench.ail`, `perplexity.ail`,
`tokenize.ail`. llama-bench's table and JSON columns; perplexity over a text file with
`Want.All`. Done when perplexity on a tiny model equals the reference to 1e-9 and
bench output parses.

**L16 GGUF writer and quantize.** Owns `fmt/gguf_write.ail`, `cmd/quantize.ail`,
`cmd/convert.ail`. Writes GGUF that `gguf.GGUFReader` reads back equal; quantizes
F32/F16 to Q8_0 and Q4_0 bit-identical to `gguf.quants.quantize`. K quantization and
MLX-to-GGUF conversion follow; K output can only be gated by round-trip error here and
by comparison with llama.cpp on the owner's machines. Done when the two exact formats
match byte for byte.

**L17 Adapters and draft models.** Owns `engine/lora.ail`, `draft.ail`. LoRA from a
GGUF adapter applied as a low-rank term beside each `Lin` (no merged copy), with scale;
speculative decoding with a second `Context`. Done when a tiny adapter's output equals
the reference with merged weights within 1e-9, and speculative output equals plain
greedy output exactly.

### Wave 4 (speed and the editor ideas)

**L18 Fast kernels. Blocked on #1598 for most of its gain.** Owns the optional
`matvec_FMT` entries and `kern/pack.ail`. Carries the integer two-lane packing kernel
from 4-bit to 8-bit (MLX 8-bit and Q8_0), then to the K formats; multi-row forms once
the allocator stops spilling; f32 activations with the reference changed alongside.
Each kernel must pass tests 1, 2 and 5 unchanged and show a bench gain. What is not
blocked today: the single-row 8-bit two-lane kernel.

**L19 Resident engine for editors.** Owns `engine/resident.ail`, later
`src/server/slots.ail` hooks. A process that keeps the model mapped and serves many
requests: token-prefix KV reuse (keep the longest common prefix, `seq_rm` the rest;
this is also llama-server's `cache_prompt`); an f32 KV cache with cheap snapshots and
restore for branching completions; early stopping (stop rules on tokens, text,
grammar completion and a confidence floor); a restricted-vocabulary head through
`Want.Rows` and `rows_dot`, so only allowed tokens' logits are computed; and
checker-verified suggestions, where candidates are run through `ail check` and only
passing ones are returned. Done when prefix reuse and snapshots give tokens identical
to a cold run, the restricted head equals the full head on the allowed rows, and a
suggestion test shows only checked candidates returned.

**G GPU offload. Blocked on #1599.** Not a lane until the compiler can run `par` loops
and tensors on the GPU. Then it is a change inside `kern/lin.ail` and `arch/graph.ail`
only, behind `-ngl`, with the same tests.

## 5. Order and risks

- L0 is the only serial step. Keep it to moves and stubs so wave 1 starts quickly.
- Speed is the open risk, not correctness. Scalar K kernels will be several times
  slower than llama.cpp's SIMD until #1598 lands; v0.1 states this, and `bench`
  reports it plainly.
- The server's streaming depends on writing HTTP ourselves; budget for it in L14.
- Thread count control (`-t`) needs a runtime knob for `par`; ask upstream when L12
  needs it.
- Jinja templates and K quantization are the two "later" items most likely to be asked
  for early; both have a home (L11, L16).
