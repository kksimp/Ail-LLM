# ail-llm: getting started

ail-llm runs language models on your own computer. It needs no Python and no toolkit, and it is written entirely in
[AIL](https://github.com/kksimp/ail). There are two downloads for each system:

- **AIL Chat** (`ail-chat-...`): a chat window, with the engine inside. Begin here.
- **ail-llm** (`ail-llm-...`): the engine alone, for the command line and as a server for other programs.

## What it needs

| system | needs |
|---|---|
| Windows x64 | Windows 10 or 11, a processor with AVX2 (Intel from 2013, AMD from 2015) |
| Linux x64 | a processor with AVX2 (Intel from 2013, AMD from 2015) |
| macOS arm64 | macOS 13 or later on a Mac with Apple silicon (M1 or later) |

The GPU is optional: Metal on a Mac; CUDA (an NVIDIA driver) or Vulkan on Windows and Linux, still experimental. A model needs about its
file's size in free memory.

## AIL Chat

Take the file for your system from the [releases page](https://github.com/kksimp/Ail-LLM/releases) and unpack it.

- **macOS:** move *AIL Chat* to Applications and open it.
- **Windows:** right-click the zip, *Extract All*, then double-click *Install.cmd*, which puts it in the Start menu
  (*Remove.cmd* takes it out). It is not signed, so Windows may say it protected your PC: choose *More info*, then *Run
  anyway*.
- **Linux:** run `./install.sh` in the unpacked folder (`./install.sh --remove` takes it out). It needs GTK 3, which most
  desktops have.

Then choose *GGUF file...* and pick a model. Chats and settings stay on your computer, in `.ail-llm-chat` in your home
folder. The *Run* and *Check* buttons on AIL code show when [AIL](https://github.com/kksimp/ail) is installed.

## ail-llm on the command line

**Windows.** Extract the zip and open PowerShell in that folder:

```powershell
.\ail-llm.exe --version
```

**Linux.**

```sh
tar -xzf ail-llm-*-linux-x64.tar.gz && cd ail-llm-*-linux-x64
./ail-llm --version
```

**macOS.**

```sh
tar -xzf ail-llm-*-macos-arm64.tar.gz && cd ail-llm-*-macos-arm64
./ail-llm --version
```

`SHA256SUMS` on the releases page holds each download's checksum (`sha256sum`, `shasum -a 256` or `Get-FileHash`).

## Get a model

Neither download comes with a model. They read GGUF files, the format llama.cpp uses, and MLX model directories. A small one to
begin with is `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` (1.1 GB) from
[Qwen's page on Hugging Face](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF).

## Use it from the command line

On Windows write `.\ail-llm.exe` in place of `./ail-llm`.

```sh
./ail-llm model.gguf "Write a haiku about rain" --chat                      # the fastest settings for the model
./ail-llm model.gguf "Write a haiku about rain" --chat --gpu-token off --act exact  # the CPU's exact mode, slower
./ail-llm model.gguf "Write a haiku about rain" --chat --gpu-token stdh     # on the GPU of a Windows or Linux computer
./ail-llm serve model.gguf --http 127.0.0.1:8080                            # a server for other programs
./ail-llm info model.gguf                                                   # whether this build runs a model
```

The server answers `/v1/chat/completions` and `/v1/completions`, so programs that speak the OpenAI API can use it at
`http://127.0.0.1:8080/v1`. Keep it on `127.0.0.1` unless you want other computers to reach it.

`-n 500` sets how many tokens an answer may have. On a Mac most models run on the GPU; on
Windows and Linux they run on the CPU unless you ask for the GPU, which is experimental there.

## More

- [Every command and option](https://github.com/kksimp/Ail-LLM/blob/main/docs/USAGE.md); its `./run.sh` lines are for
  a source checkout, and `./ail-llm` takes the same arguments
- [Which models run](https://github.com/kksimp/Ail-LLM/blob/main/docs/ARCHITECTURES.md)
- [Measured speeds](https://github.com/kksimp/Ail-LLM/blob/main/docs/BENCHMARKS.md)
- [Report a problem](https://github.com/kksimp/Ail-LLM/issues), with the output of `./ail-llm --version`

## Licence

AGPL-3.0 (`LICENSE`); the source of each release is under its tag on GitHub. `THIRD-PARTY.md` and `licenses/` name the
work of others in it.
