# ail-llm: getting started

ail-llm runs language models on your own computer. It needs no Python and no toolkit, and it is written entirely in
[AIL](https://github.com/kksimp/ail). There is one download for each system, with all of it inside: a chat window, a server
for other programs, and the command line.

(Release 0.1.0 had two downloads, AIL Chat and ail-llm:
[its guide](https://github.com/kksimp/Ail-LLM/blob/v0.1.0/docs/INSTALL.md). This page is for the releases after it.)

## What it needs

| system | needs |
|---|---|
| Windows x64 | Windows 10 or 11, a processor with AVX2 (Intel from 2013, AMD from 2015) |
| Linux x64 | a processor with AVX2 (Intel from 2013, AMD from 2015) |
| macOS arm64 | macOS 13 or later on a Mac with Apple silicon (M1 or later) |

The GPU is optional: Metal on a Mac; CUDA (an NVIDIA driver) or Vulkan on Windows and Linux, still experimental. A model needs about its
file's size in free memory.

## Install it

Take the file for your system from the [releases page](https://github.com/kksimp/Ail-LLM/releases) and unpack it.

- **macOS:** move *ail-llm* to Applications and open it.
- **Windows:** right-click the zip, *Extract All*, then double-click *Install.cmd*, which puts it in the Start menu
  (*Remove.cmd* takes it out). It is not signed, so Windows may say it protected your PC: choose *More info*, then *Run
  anyway*.
- **Linux:** run `./install.sh` in the unpacked folder (`./install.sh --remove` takes it out). The window needs GTK 3, which
  most desktops have.

Then choose *GGUF file...* and pick a model. Chats and settings stay on your computer, in `.ail-llm-chat` in your home
folder. The *Run* and *Check* buttons on AIL code show when [AIL](https://github.com/kksimp/ail) is installed.

**If you have AIL Chat 0.1.0**, this is the same app under its new name, and it finds your chats, models and settings. On
Windows and Linux it takes the old one's place. On a Mac, move *AIL Chat* from Applications to the Trash yourself.

## Let other programs use the model

Turn on *Let other apps use it* in the panel on the right. Programs on this computer that speak the OpenAI API then find the
model you chat with at `http://127.0.0.1:8080/v1`, for as long as the window is open; *Copy* copies that address. The model is
in memory once, for the window and for them. Other computers and web pages can't reach it. *Advanced* has the port.

## The command line

The same program runs in a terminal.

- **Windows:** after *Install.cmd*, `ail-llm` works in every new terminal. Without installing, it is
  `app\files\engine\ail-llm.exe` in the unpacked folder.
- **Linux:** after `./install.sh`, `ail-llm` is in `~/.local/bin`. Without installing, it is `./ail-llm` in the unpacked folder.
  That one needs no GTK and no screen, so it also suits a server you reach over SSH.
- **macOS:** it is inside the app. This makes it the command `ail-llm`:

  ```sh
  sudo mkdir -p /usr/local/bin
  sudo ln -sf /Applications/ail-llm.app/Contents/Resources/files/engine/ail-llm /usr/local/bin/ail-llm
  ```

`ail-llm --version` says whether it is there.

`SHA256SUMS` on the releases page holds each download's checksum (`sha256sum`, `shasum -a 256` or `Get-FileHash`).

## Get a model

The download comes without a model. It reads GGUF files, the format llama.cpp uses, and MLX model directories. A small one to
begin with is `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` (1.1 GB) from
[Qwen's page on Hugging Face](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF).

## Use it from the command line

```sh
ail-llm model.gguf "Write a haiku about rain" --chat                        # the fastest settings for the model
ail-llm model.gguf "Write a haiku about rain" --chat --gpu-token off --act exact    # the CPU's exact mode, slower
ail-llm model.gguf "Write a haiku about rain" --chat --gpu-token stdh       # on the GPU of a Windows or Linux computer
ail-llm serve model.gguf --http 127.0.0.1:8080                              # a server for other programs
ail-llm info model.gguf                                                     # whether this build runs a model
```

`serve` needs no window and runs until you stop it.
It answers `/v1/chat/completions` and `/v1/completions`, so programs that speak the OpenAI API can use it at
`http://127.0.0.1:8080/v1`. Keep it on `127.0.0.1` unless you want other computers to reach it.

`-n 500` sets how many tokens an answer may have. On a Mac most models run on the GPU; on
Windows and Linux they run on the CPU unless you ask for the GPU, which is experimental there.

## More

- [Every command and option](https://github.com/kksimp/Ail-LLM/blob/main/docs/USAGE.md); its `./run.sh` lines are for
  a source checkout, and `ail-llm` takes the same arguments
- [Which models run](https://github.com/kksimp/Ail-LLM/blob/main/docs/ARCHITECTURES.md)
- [Measured speeds](https://github.com/kksimp/Ail-LLM/blob/main/docs/BENCHMARKS.md)
- [Report a problem](https://github.com/kksimp/Ail-LLM/issues), with the output of `ail-llm --version`

## Licence

AGPL-3.0 (`LICENSE`); the source of each release is under its tag on GitHub. `THIRD-PARTY.md` and `licenses/` name the
work of others in it.
