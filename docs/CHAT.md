# The chat window

`./run.sh chat` opens a chat window for local models. It is written in AIL on
`std.app`: the window is one canvas drawn by the program, and AIL's own app
host (SwiftUI on macOS, GTK on Linux, Windows Forms on Windows: `.\run.ps1 chat`) puts it on screen. The first run builds
the host. Nothing goes over the network: the window starts this build's
`serve` with the chosen model and streams its answers. Other programs on the
computer can use that same engine when you let them ([below](#other-programs)).

The [releases](https://github.com/kksimp/Ail-LLM/releases) have it as the app ail-llm (called AIL Chat in 0.1.0), with the engine
inside ([INSTALL.md](INSTALL.md)); `tools/release/app.sh` and `app.ps1` make it. There, code blocks are checked and run
when `ail` is on the PATH, and the accel engine, which is built from a checkout, isn't available.

## What it has

- **Chats** on the left, kept in `~/.ail-llm-chat/chats/` as JSON. Right-click
  one to delete it. The search box filters them by title.
- **Models**: the chip at the top switches models; *Manage models…* opens the
  models sheet, where *Add an MLX model folder…* and *Add a GGUF file…* open
  the system's file dialog. Files stay where they are. On adding, the window
  reads the model's family, parameter count and weight form with
  `ail-llm info` (the header only, no load) and says at once when this build
  cannot chat with it: an architecture it does not run yet, T5 (command line
  only for now) or an embedding model (`ail-llm embed`). The sheet shows those facts, the size, the
  speeds measured on this computer and the model's own options, which can be set there without loading it;
  *Use this model* starts loading it.
- **Answers** stream as they are written, with Markdown, code blocks and
  their colors. Under each answer: time to the first token, tokens, tok/s and
  the mode. Copy and Retry sit beside them. Esc or the stop button stops an
  answer (the engine stays loaded).
- **Thoughts** of a model that thinks first are folded into one line above its answer: *Thinking…* with the
  time while they are written, *Thought for 8 s* after. A click unfolds them and folds them again. Copy
  and the code buttons take the answer alone, and earlier thoughts go back to the model only where its chat
  template asks for them. They are told apart by the tags the model writes (`<think>` and its relatives,
  src/chat/think.ail); where the chat template opens the tag itself, as Dory 2.0's does, the window learns
  that from `ail-llm template` when a model is added. A model that ends without an answer after its thoughts
  has them unfolded.
- **AIL code blocks** get *Check* (`ail check`), *Run* (`ail run`, 20 s at
  most) and, when a check fails, *Fix it*, which sends the diagnostics back to
  the model and asks for the corrected program.
- **The engine panel** (the icon at the top right) shows decode and prompt
  speed, the engine's resident memory, the context used and the speed of the
  last answers.

## Other programs

*Let other apps use it*, in the engine panel, opens an HTTP server on the engine the window talks to, at
`http://127.0.0.1:8080/v1`: the OpenAI API of `serve --http` ([USAGE](USAGE.md)). The model is loaded once. The switch is off
at first; once on it stays on, and the window then loads its model when it starts. Turning it on or off does not
restart the engine. *Advanced* has the port, and Simple shows it too when the port is taken.

- Only programs on this computer reach it. Requests from a web page of another site are refused.
- On the CPU, the window's answer and the programs' are written at the same time. On the GPU (`--gpu-token`), and with the
  checker gate or the checker-guided mode, the engine writes one at a time and the window goes first.
- It ends with the window. For a server that stays, run `ail-llm serve MODEL --http 127.0.0.1:8080`.

## Simple and Advanced

The switch sits under the box you type in and at the top of the engine panel
(⌘. or Ctrl+. flips it).

Options belong to the model: each keeps its own values, in `~/.ail-llm-chat/settings.json`, and switching
models switches them. The panel shows those of the model in use, the models sheet those of the model picked
there. (Values set before options were per model went to every model on the list then.)

- **Simple** runs every option at its default: the fastest settings for the
  model whose answers are as good ([USAGE](USAGE.md#what-runs-when-you-name-no-mode)): on a Mac the GPU for
  most models, otherwise the CPU, with 8-bit activations for GGUF files; a half-precision KV
  cache; drafts from repeats; and the model's own sampling from its
  `generation_config.json`. A model that runs its layers in loops (Dory 2.0) has one option here too:
  *Loops*, from 1 to the most its file allows, for the next question on. Its answers name the count.
- In **Advanced**, *GPU token* and *Activations* start at `auto`, which is that same pick; `off` and `exact` give
  the exact CPU mode.
- **Advanced** lists every option of ail-llm the model has, grouped as Loops (only for a model with loops), Device, AIL code,
  Drafts, Helper model, Sampling, Output, Caches and Tuning (the engine's `AIL_LLM_*`
  environment switches from docs/USAGE.md, set on the engine it starts). Engine options are `serve` flags:
  when they differ from the running engine a *Restart the engine* button
  appears. Request options (sampling, stop rules, drafts, max tokens, system
  prompt, thinking, the answer's form) apply to the next question. *Reset this model's options* returns to the
  defaults. *Engine variables*, last in Tuning, takes any other `AIL_LLM_*` variable of docs/USAGE.md.
  `serve`'s `--ahead` and `--allow-draft-files` only matter over HTTP and are not listed. Switching back to Simple keeps the values for later. Each group
  folds from its header, which counts the options set in it; Tuning starts
  folded.
- *Engine build: accel* starts the GPU build of the engine
  (`./run.sh --accel`: Metal on macOS, CUDA or Vulkan on Linux and Windows),
  building `build/ail-llm-accel` the first time (a few minutes; the status
  line says so). It shows only where that build exists or can be made: in a window started from a checkout. *GPU head*, *GPU layers* and *GPU experts* (`--gpu-moe exact`) run on CUDA and Vulkan too; the
  other GPU options are Metal's and show only on a Mac.
- *Checker gate* (AIL code) starts the engine with `serve --gate`: each greedy
  answer is checked line by line with `ail check` and repaired
  ([USAGE](USAGE.md#the-checker-gate-an-opt-in-mode---gate)), on the CPU, and
  shown whole when it ends. It suits questions that ask for code only. It shows only where there is an `ail`
  command. *Checker-guided* (`--check-guided`) keeps the code blocks to AIL's grammar as they are written;
  the engine runs one of the two.

## How it fits together

| file | what it does |
|---|---|
| `src/chat_main.ail` | the program: starts the worker tasks and the window |
| `src/chat/app.ail` | the state and how each event changes it; headless tests |
| `src/chat/view.ail`, `panel.ail`, `draw.ail` | drawing: rail, conversation, composer, panel, sheet |
| `src/chat/layout.ail` | Markdown and code layout with widths the host measures |
| `src/chat/think.ail` | a model's thoughts and its answer, told apart |
| `src/chat/engine.ail` | `serve` as a child process; `ail check` and `ail run` jobs |
| `src/chat/share.ail` | *Let other apps use it*: the switch, its address and port |
| `src/chat/opts.ail` | every option: label, group, flag or request member |
| `src/chat/store.ail` | models, settings and chats on disk |

The window talks to `serve` over its standard input and output
(docs/USAGE.md, Serve): `"messages"` carries the conversation and the model's
chat template renders it, `--hello` says when the model is loaded, and
`--cancel-file` stops an answer. The line `{"listen": "127.0.0.1:8080"}` opens the server for other programs
(src/serve/serve_open.ail).

`ail test src/chat_main.ail` runs the window's logic with no window.

The Dock and taskbar icon is `assets/chat-icon-512.png` (`chat-icon-256.png` on Windows),
passed to the host as `AIL_APP_ICON`; set that variable to use another PNG.

`./run.sh chat-shots [DIR]` writes the window's demo states (`welcome`, `chat`,
`streaming`, `advanced`, `models`, `loops`, `settings`, `thinking`, `thoughts`, `shared`; src/chat/demo.ail) to `DIR/STATE.png`
(default `build/shots`) with no model, through the host's `AIL_APP_SHOT`.
`AIL_LLM_CHAT_DEMO=STATE ./run.sh chat` opens one of them as a window.
