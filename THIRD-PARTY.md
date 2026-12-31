# Work of others in ail-llm

ail-llm is AGPL-3.0 ([LICENSE](LICENSE)). The parts below are ports, data or
descriptions of formats from other projects, rewritten in AIL and used under their licences. Models are not part
of ail-llm and have licences of their own.

| project | what ail-llm has from it | licence |
|---|---|---|
| [AIL](https://github.com/kksimp/ail) | the runtime and standard library built into the program; its own third parties are in its [NOTICE](https://github.com/kksimp/ail/blob/main/NOTICE) (`licenses/AIL-NOTICE.txt` in a release) | Apache-2.0 with a Runtime Library Exception |
| [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp) | the I-quant codebooks, the layouts of the quantized formats, the splitters of its tokenizers, the graphs of model architectures | MIT, Copyright (c) 2023-2026 The ggml authors |
| [PrismML's llama.cpp](https://github.com/PrismML-Eng/llama.cpp) | the layout of PQ2_0 | MIT, Copyright (c) 2023-2026 The ggml authors |
| [agentionai's llama.cpp](https://gitlab.com/agentionai-group/llama.cpp) | the layouts and the codebook of the trellis formats | MIT, Copyright (c) 2023-2026 The ggml authors |
| [MLX](https://github.com/ml-explore/mlx) | the shape of some Metal kernels (matrix products, attention) | MIT, Copyright © 2023 Apple Inc. |
| [acestep.cpp](https://github.com/ServeurpersoCom/acestep.cpp) | the music planner and renderer | MIT, Copyright (c) 2023-2026 The acestep.cpp authors |
| [Seed-VC](https://github.com/Plachtaa/seed-vc) | the voice converter and its training | GPL-3.0 |
| [Demucs](https://github.com/facebookresearch/demucs) | the source splitter | MIT, Copyright (c) Meta Platforms, Inc. and affiliates |
| [Whisper](https://github.com/openai/whisper) | the speech recognizer | MIT, Copyright (c) 2022 OpenAI |
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | the steps of the picture upscaler, which reads its model files (not included) | BSD-3-Clause, Copyright (c) 2021, Xintao Wang |
| Tencent's Hy4 files (AngelSlim) | the layout of STQ1_0 | Apache-2.0, Copyright (C) 2026 Tencent |
| [Pack of Pups' GGUF files](https://huggingface.co/DogukanUrker/Pack-of-Pups-PTQ1_S-GGUF) | the layout of PTQ1_S | Apache-2.0 |

GPL-3.0 code may be combined with AGPL-3.0 code (section 13 of both licences). The text of Apache-2.0 is in
`licenses/AIL-LICENSE.txt` of a release and at <https://www.apache.org/licenses/LICENSE-2.0>, and that of GPL-3.0 at
<https://www.gnu.org/licenses/gpl-3.0.txt>.

## MIT License

For each project above marked MIT, with its copyright line:

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## BSD 3-Clause License (Real-ESRGAN)

Copyright (c) 2021, Xintao Wang. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
