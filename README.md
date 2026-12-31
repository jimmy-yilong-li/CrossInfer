<h1 align="center">CrossInfer</h1>

<p align="center">
  <strong>A lightweight runtime for efficient inference across CPUs, GPUs and NPUs</strong><br>
  The GPU can take the next video frame while the CPU continues an answer from the same stream.
</p>

<p align="center">
  <a href="https://github.com/jimmy-yilong-li/CrossInfer/releases/download/v0.2.2rc15/crossinfer_runtime-0.2.2rc15-cp312-cp312-macosx_14_0_arm64.whl"><img src="https://img.shields.io/badge/Download_Mac_wheel-0.2.2rc15-007D77" alt="Download Mac wheel 0.2.2rc15"></a>
  <a href="AMD/README.md"><img src="https://img.shields.io/badge/AMD_Linux-0.1.0rc1-B31B1B" alt="AMD Linux 0.1.0rc1"></a>
</p>

<p align="center">
  <a href="#-quick-start"><img src="https://img.shields.io/badge/Apple-M4%20Max-111111?logo=apple&logoColor=white" alt="Apple M4 Max"></a>
  <a href="#amd-ryzen-ai-max-388"><img src="https://img.shields.io/badge/AMD-Ryzen%20AI%20Max%2B%20388-B31B1B" alt="AMD Ryzen AI Max+ 388"></a>
  <a href="#%EF%B8%8F-platforms-and-models"><img src="https://img.shields.io/badge/Rockchip-RK3588-0E7490" alt="Rockchip RK3588"></a>
  <a href="#%EF%B8%8F-platforms-and-models"><img src="https://img.shields.io/badge/Qualcomm-QCS6490-3253DC?logo=qualcomm&logoColor=white" alt="Qualcomm QCS6490"></a>
</p>

<p align="center">
  <a href="#-results-at-a-glance"><img src="assets/comparison.png" width="100%" alt="On M4 Max, p95 time to first token fell from 3.56 s to 0.86 s. On RK3588, context reuse reduced time to first token from 1,482 ms to 319 ms. See results for baselines."></a>
</p>

<p align="center">
  <a href="#-news">News</a> ·
  <a href="#-quick-start"><strong>Quick Start</strong></a> ·
  <a href="python/README.md">Mac guide</a> ·
  <a href="AMD/README.md">AMD Linux</a> ·
  <a href="#crossinfer-desktop">Desktop preview</a> ·
  <a href="#highlights">Highlights</a> ·
  <a href="#-results-at-a-glance">Video benchmarks</a> ·
  <a href="#%EF%B8%8F-platforms-and-models">Platforms</a>
</p>

## 🔥 News

- **[2026-12-31]** **[CrossInfer 0.2.2rc15 for Apple Silicon](https://github.com/jimmy-yilong-li/CrossInfer/releases/download/v0.2.2rc15/crossinfer_runtime-0.2.2rc15-cp312-cp312-macosx_14_0_arm64.whl)** · Qwen3.5-4B served eight clients at **355.73 tokens/s**, **52.9% above llama.cpp** on the same M4 Max. SDEP keeps Inkling streaming across CPU and GPU. Both HTTP modes support [required and named tool calls](python/README.md#choose-a-tool).
- **[2026-12-30]** **[Mac development build · SDEP](#heterogeneous-inference-on-apple-silicon)** · On M4 Max, the longest pause in an Inkling-2-Mini reply fell from **336 ms to 27 ms** while the GPU read a second prompt. Total time to complete both requests fell **14.6%** vs. Metal alone.
- **[2026-12-25]** 🚀 **[Mac runtime · rc14 preview](#qwen35-4b-on-apple-silicon)** · On M4 Max, Qwen3.5-4B delivered **364.38 tokens/s** across eight streams, **56.6% more than llama.cpp**. On [1,027-token prompts](python/README.md#one-request), the first text arrived in **492 ms**, **45.3% sooner than with MLX-LM**.
- **[2026-12-23]** [**Mac runtime · rc13**](https://github.com/jimmy-yilong-li/CrossInfer/releases/download/v0.2.2rc13/crossinfer_runtime-0.2.2rc13-cp312-cp312-macosx_14_0_arm64.whl) · All four Qwen3.5 sizes support [tool calling](python/README.md#tool-calling) on Apple Silicon. [Installation and models](python/README.md#install)
- **[2026-12-21]** [CrossInfer for AMD Ryzen AI · 0.1.0rc1](https://github.com/jimmy-yilong-li/CrossInfer/releases/tag/amd-v0.1.0rc1) brings local text chat to Python on Linux. The **2.49 MB wheel** includes the runtime and Python library for the Radeon 8060S. [Install](AMD/README.md#install) · [See the desktop preview](#crossinfer-desktop)
- **[2026-12-19]** [AMD Ryzen AI Max+ 388](#amd-ryzen-ai-max-388) · With a 1,024-token prompt, Qwen3.5-4B produced its first token in **409 ms** on CrossInfer vs. **729 ms** on llama.cpp Vulkan.
- **[2026-11]** 🚀 **27B and counting.** On Qwen3.6-27B and Qwen3.8-27B, SDEP increased request throughput by **up to 17.5%** and reduced mean time to first token by **up to 22.8%** vs. **Full Metal**.

<details>
<summary>Earlier news</summary>

- **[2026-12-22]** 🚀 **Mac research build 0.2.2rc7.** On M4 Max, [Qwen3.5-9B](#qwen35-9b-vs-llamacpp-and-mlx) returned its first text **15.8% sooner than llama.cpp** and **21.6% sooner than MLX**. [Nanbeige4.3-3B](#nanbeige43-3b-on-apple-silicon) reached **266.3 tokens/s** across eight clients sharing a cached prompt.
- **[2026-12-21]** 🛠️ **In development for Mac · One tool call at a time.** With `parallel_tool_calls` disabled, Qwen3.5-4B can request a lookup, take your app’s result and then request the next lookup. We verified this with both regular and streamed replies.
- **[2026-12-21]** 🚀 [Mac runtime 0.2.2rc6](https://github.com/jimmy-yilong-li/CrossInfer/releases/tag/v0.2.2rc6) adds **Qwen3.5-4B tool calling** for regular and streamed replies. On M4 Max, **eight concurrent requests** reached **291.39 tokens/s** in aggregate. [Install](#-quick-start) · [Try a tool](python/README.md#tool-calling)
- **[2026-12-20]** 🛠️ **End-to-end serving and tool calling on Mac.** Stream replies from Inkling, Gemma and Qwen through the OpenAI-compatible [Chat Completions API](python/README.md#serve-a-local-application). With Inkling-2-Mini, your app can [run a local function](python/README.md#tool-calling) and return the result for the model’s final answer.
- **[2026-12-19]** 🚀 [CrossInfer 0.2.2rc5 for Apple Silicon](https://github.com/jimmy-yilong-li/CrossInfer/releases/tag/v0.2.2rc5) ships in a **2.80 MB wheel**. On M4 Max, a one-token reply after editing a 2,000-token Inkling-2-Mini prompt took **24.9% less time** than in rc4 (**92.37 → 69.39 ms**). [Install](#-quick-start) · [Highlights](#highlights)
- **[2026-12-19]** [Mac runtime 0.2.2rc4](https://github.com/jimmy-yilong-li/CrossInfer/releases/tag/v0.2.2rc4) reduced the download size by **10.9%** compared with rc3.
- **[2026-12-07]** CrossInfer added CIX package support for Inkling-2-Mini and SDEP v3 live batching for concurrent answers.
- **[2026-11-29]** The Apple Silicon development build ran the 26.4B Inkling-2-Mini model on a 64 GB M4 Max, generating about **50 tokens/s** for one answer after a 32,768-token prefix.
- **[2026-10]** ⚡ **Sub-second first tokens on live video.** On Apple M4 Max, SDEP cut p95 time to first token from **3.56 s to 0.86 s** versus GPU-only execution with context reuse on the same Qwen2.5-VL-3B stream.

</details>

## 🚀 Quick Start

**[Download CrossInfer 0.2.2rc15 for Apple Silicon (.whl)](https://github.com/jimmy-yilong-li/CrossInfer/releases/download/v0.2.2rc15/crossinfer_runtime-0.2.2rc15-cp312-cp312-macosx_14_0_arm64.whl)** · [Release notes](https://github.com/jimmy-yilong-li/CrossInfer/releases/tag/v0.2.2rc15) · [SHA-256](https://github.com/jimmy-yilong-li/CrossInfer/releases/download/v0.2.2rc15/SHA256SUMS) · [Mac guide](python/README.md#install)

On **Apple Silicon**, use **macOS 14+** and **arm64 CPython 3.12**. The **3.77 MB** wheel ships separately from model weights. Set `MODEL` to your local `.cix` file or `.cimp` directory.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: "https://github.com/jimmy-yilong-li/CrossInfer/releases/download/v0.2.2rc15/crossinfer_runtime-0.2.2rc15-cp312-cp312-macosx_14_0_arm64.whl#sha256=b56084d56fe4ace34aa2fc9f7049152d58f3811afc7de8998190a1b7b2399414"
export MODEL="$HOME/Models/model.cix"
crossinfer chat --pkg "$MODEL" --temperature 0
```

Type `/quit` to exit chat. To serve concurrent requests, run this command in the same environment.

```sh
crossinfer serve --pkg "$MODEL" --host 127.0.0.1 --port 8080 --model-id local --sdep
```

[Send a message](python/README.md#send-a-message) · [Call a tool](python/README.md#tool-calling) · [Send an image](python/README.md#send-an-image) · [Monitor workloads](python/README.md#monitor-work) · [Runtime architecture](#-runtime-architecture)

**AMD Ryzen AI Max+ 388 · Linux 0.1.0rc1** · [Release](https://github.com/jimmy-yilong-li/CrossInfer/releases/tag/amd-v0.1.0rc1) · [Installation guide](AMD/README.md#install) · [Python example](AMD/README.md#ask-a-question)

Use CPython 3.12 on x86-64 Linux with ROCm 7 and a compatible local `.cix` model. After installing the wheel, import `Model` from `crossinfer_amd` to chat directly from Python.

## 📈 Progress

**Apple Silicon** · With [rc15](#-quick-start), Inkling-2-Mini can finish a short reply on the CPU while the GPU reads a second prompt. [See the two-client results](#heterogeneous-inference-on-apple-silicon).

| [Mac runtime](python/README.md) | Supported models and features |
| --- | --- |
| Local chat and HTTP streaming | Inkling-2-Mini, Gemma 3 4B IT, Gemma 4 E2B / E4B IT, Qwen3.5 0.8B / 2B / 4B / 9B and Nanbeige4.3-3B |
| [Tool calling](python/README.md#tool-calling) | Inkling-2-Mini and compatible Qwen3.5 and Nanbeige packages. [Require a call or select a function](python/README.md#choose-a-tool). |
| [Concurrent serving](python/README.md#serve-concurrent-requests) | Serve [sampled and greedy requests](python/README.md#sampling-and-stop-strings) together with `--sdep`. Enable `--sdep-cache` only for trusted clients. |
| [Accelerator workload](python/README.md#monitor-work) | `crossinfer workload --watch` or `GET /v1/workload` |

**AMD Ryzen AI** · The [Python preview](AMD/README.md) returns complete text replies. The development build also supports streaming HTTP responses and runs Qwen3.5, Gemma 3 and Inkling-2-Mini on the Ryzen AI Max+ 388.

## Highlights

### Heterogeneous inference on Apple Silicon

**Mac Studio M4 Max · [rc15](#-quick-start)**

As a second client submitted a document, the CPU picked up the first client’s Inkling reply. Across three trials, the median longest pause in that stream was **23.05 ms**.

**December 30 development build · Metal vs. SDEP**

An Inkling-2-Mini reply was already streaming when a second client sent a 612-token synthetic prompt. SDEP let the CPU finish the reply while the GPU read the new prompt. Both answers matched the Metal-only run.

| Inkling-2-Mini · two clients | Metal only | SDEP · CPU + GPU | Time saved |
| --- | ---: | ---: | ---: |
| Longest pause between text updates | 335.70 ms | **27.35 ms** | **91.9%** |
| Time left to finish the first reply | 620.15 ms | **137.55 ms** | **77.8%** |
| Time to answer the second request | 585.85 ms | **505.90 ms** | **13.6%** |
| Elapsed time to finish both requests | 780.85 ms | **666.55 ms** | **14.6%** |

In a separate development test on **Qwen3.5-9B**, the GPU and Neural Engine processed a 479-token prompt together. A warm one-token HTTP reply took **385.85 ms** versus **418.05 ms** on Metal alone, a **7.7%** reduction. This configuration is outside the rc15 wheel. [Mac measurements and test conditions](python/README.md#heterogeneous-serving)

### Qwen3.5-4B on Apple Silicon

**Eight concurrent HTTP requests · Mac Studio M4 Max · 59 input and 32 output tokens per request**

The [rc15 wheel](#-quick-start) finished all eight replies in **720 ms**, compared with **1.10 s** for llama.cpp. It delivered **72.1% more tokens per second than Ollama** and **2.92× the throughput of MLX-LM**.

| Server | Aggregate tokens/s ↑ | First text ↓ | All eight complete ↓ |
| --- | ---: | ---: | ---: |
| **CrossInfer 0.2.2rc15** | **355.73** | **195 ms** | **720 ms** |
| CrossInfer 0.2.2rc14 preview | 364.38 | 185 ms | 703 ms |
| [CrossInfer 0.2.2rc13](https://github.com/jimmy-yilong-li/CrossInfer/releases/tag/v0.2.2rc13) | 347.18 | 205 ms | 737 ms |
| CrossInfer 0.2.2rc6 | 291.39 | 240 ms | 879 ms |
| llama.cpp b13331 | 232.61 | 472 ms | 1,101 ms |
| Ollama 0.40.24 | 206.67 | 526 ms | 1,239 ms |
| MLX-LM 0.31.1 | 121.99 | 1,391 ms | 2,099 ms |

Medians on the same Mac. We ran rc15 on December 31, rc14 on December 25 and rc13 on December 23 (six runs each), and the other servers on December 21 (three runs each). Packages and settings differed. [Workload and measurements](python/README.md#eight-concurrent-requests)

**[Concurrent sampling](python/README.md#concurrent-sampling)** · In a separate story-writing test, eight clients generated **510.23 tokens/s** together, **3.88×** the throughput of the same rc14 build serving those requests one at a time.

### Qwen3.5-9B vs. llama.cpp and MLX

**Single HTTP request · Mac Studio M4 Max · 1,027 input and 64 output tokens**

CrossInfer returned the first text **15.7% sooner than llama.cpp** and **21.5% sooner than MLX**. The full reply took **16.5%** and **14.4%** less time, respectively.

| Server | First text ↓ | Full reply ↓ |
| --- | ---: | ---: |
| **CrossInfer 0.2.2rc12 · research** | **1,130.77 ms** | **1,854.83 ms** |
| llama.cpp b13331 | 1,341.75 ms | 2,220.28 ms |
| MLX-LM 0.31.1 | 1,441.12 ms | 2,165.93 ms |

Medians for uncached counting prompts on the same Mac. We used three prompts for rc12 on December 23 and six for llama.cpp and MLX on December 19. Each server used its own 4-bit package.

<details>
<summary>Earlier Qwen3.5-9B results</summary>

On December 22, rc7 returned first text in 1,129.85 ms and completed the reply in 1,914.15 ms. The December 19 development build took 1,232.82 ms and 2,031.17 ms, respectively.

</details>

### Nanbeige4.3-3B on Apple Silicon

**Eight concurrent requests · Mac Studio M4 Max · 2,048 cached input tokens · 64 output tokens per client**

| Weight file | Aggregate throughput ↑ | All eight complete ↓ |
| --- | ---: | ---: |
| 2.71 GiB | **266.3 tokens/s** | **1.92 s** |
| 4.48 GiB | 248.4 tokens/s | 2.06 s |

We timed three groups of eight clients per weight file after the rc7 server cached the counting prompt. The table shows medians. All 24 replies matched within each group of tests, though the two weight files produced different text.

### Inkling-2-Mini vs. [Splash 1.8.2](https://github.com/incoai/splash/releases/tag/1.8.2)

**Mac Studio · M4 Max · 40 GPU cores · 64 GB**

**Single-stream decoding · Mac runtime 0.2.2rc5**

CrossInfer used **11.1% less time per token** after a 512-token prompt and **12.1% less** after a 1,024-token prompt. It led in **all six paired runs**.

| Prompt tokens | CrossInfer rc5 | Splash 1.8.2 | Time saved per token |
| ---: | ---: | ---: | ---: |
| 512 | **16.63 ms** | 18.71 ms | **2.08 ms** |
| 1,024 | **17.02 ms** | 19.37 ms | **2.35 ms** |

Both engines used ordinary decoding with speculation off. Each result is the median of three 32-step runs. [Model settings and measurements](python/README.md#single-stream-decoding).

**Time to first token · December 19 development build.** CrossInfer returned the first token sooner in **40 of 40 paired runs** at the seven tested lengths from 480 through 1,536 tokens. At 2,016 tokens the medians were **0.4 ms apart**, with Splash faster in three of four runs.

<details>
<summary>First-token times by prompt length</summary>

| Prompt tokens | CrossInfer Native | Splash 1.8.2 | CrossInfer faster |
| ---: | ---: | ---: | ---: |
| 480 | **423.76 ms** | 446.04 ms | 6/6 |
| 512 | **445.17 ms** | 469.09 ms | 6/6 |
| 544 | **471.59 ms** | 504.52 ms | 6/6 |
| 640 | **553.92 ms** | 579.38 ms | 6/6 |
| 672 | **580.94 ms** | 621.52 ms | 6/6 |
| 1,024 | **887.38 ms** | 908.42 ms | 4/4 |
| 1,536 | **1,342.78 ms** | 1,354.51 ms | 6/6 |
| 2,016 | 1,778.63 ms | **1,778.22 ms** | 1/4 |

We ran each of 22 prompts twice, reversing the launch order. Both engines were warm and had no cached prompt. The first token matched in **44/44** pairs. Times are medians. CrossInfer used Q8 dense weights and BF16 KV cache. Splash used BF16 dense weights and INT8 KV cache.

In the earlier **rc4** first-token test, CrossInfer led in 34/34 pairs through 1,024 tokens. Splash led in 9/10 at 1,536 and 2,016 tokens. [Earlier rc3 results and test settings](python/README.md#inkling-2-mini).

</details>

### Inkling-2-Mini document edits

With `--sdep-cache`, CrossInfer reused **1,984 of 1,998 tokens** when the question changed. The rc5 server returned a one-token answer in **69.39 ms**. Repeating the revised request took **1.94 ms**. [See the HTTP comparison with rc4](python/README.md#revising-an-inkling-document-over-http).

### Gemma and Qwen vs. llama.cpp and Ollama

In a separate Mac Studio HTTP test with **CrossInfer 0.2.2rc2**, Gemma 4 E4B IT returned the first text after an edit in **40.85 ms**. Both CrossInfer and llama.cpp with `--swa-full` reused 992 of 1,014 tokens. With default cache settings, llama.cpp reused one token and Ollama reused none.

| Gemma 4 E4B IT · BF16 | 1,024 tokens | 2,696 tokens | Revised question | Generation |
| --- | ---: | ---: | ---: | ---: |
| CrossInfer | **396.69 ms** | **1,070.62 ms** | **40.85 ms** | 43.62 tok/s |
| llama.cpp b13331 | 421.06 ms | 1,089.96 ms | 421.49 ms | **44.81 tok/s** |
| llama.cpp b13331 with `--swa-full` | — | 1,072.84 ms | 47.70 ms | — |
| Ollama 0.40.24 | 434.44 ms | 1,101.84 ms | 434.04 ms | 43.73 tok/s |

**Qwen3.5-9B** generated **82.08 tok/s** on CrossInfer rc2 and **74.03 tok/s** on Ollama after a 1,027-token prompt. CrossInfer used MXFP4 and Ollama used Q4_K_M. [Mac benchmarks and version history](python/README.md#mac-studio-benchmarks) include the earlier Gemma and Qwen comparisons, short additions to a cached prompt and the Neural Engine experiments.

### AMD Ryzen AI Max+ 388

**Qwen3.5-4B vs. llama.cpp Vulkan** · Both engines ran on the same PC using its integrated Radeon 8060S GPU. With a 1,024-token prompt, CrossInfer cut time to first token by **43.9%** and time per subsequent token by **6.6%**.

| Prompt | CrossInfer first token | llama.cpp first token | CrossInfer decode | llama.cpp decode |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 58.2 ms | 88.3 ms | 14.75 ms/token | 15.70 ms/token |
| 1,024 | 409.1 ms | 729.2 ms | 14.60 ms/token | 15.63 ms/token |
| 2,304 | 941.6 ms | 1,652.6 ms | 15.24 ms/token | 15.86 ms/token |

Medians of four warm runs per engine on the same prompts, with 129 output tokens and top-k 32 sampling at temperature 0.6. CrossInfer used the AMD development build with HIP and compact weights. llama.cpp used Vulkan and Q4_K_M. The outputs differed.

### CrossInfer Desktop

Select a local model, start a conversation and see which accelerators are active. This preview shows **Qwen3.5-0.8B on a Radeon 8060S**. The desktop app is still in development and is separate from the [AMD Python download](AMD/README.md).

<p align="center">
  <a href="AMD/desktop.png"><img src="AMD/desktop.png" width="900" alt="CrossInfer Desktop showing the model library, a Qwen chat and live CPU, GPU and NPU activity on AMD Ryzen AI"></a>
</p>

## 🧩 Runtime Architecture

Inkling-2-Mini can continue a reply on the CPU or GPU using the same context. See [concurrent requests on Mac](#heterogeneous-inference-on-apple-silicon) and [live video](#video-pipeline).

```mermaid
flowchart TB
    cli["Terminal or Python app"] --> runtime
    client["HTTP client"] <--> server["Chat Completions"]
    server -->|"Single request"| runtime
    server -->|"Concurrent requests"| sdep["SDEP"]
    sdep --> runtime
    model["Local model package"] --> runtime["CrossInfer for Apple Silicon"]
    runtime --> gpu["GPU<br/>Inkling · Gemma 3 · Gemma 4 · Qwen3.5<br/>Nanbeige4.3-3B"]
    runtime --> cpu["CPU<br/>Inkling-2-Mini"]
    cpu <-->|"Shared context for Inkling"| gpu
    server -.-> monitor["Live workload · /v1/workload"]
```

[Local chat](python/README.md#chat-or-generate-once) · [HTTP serving](python/README.md#serve-a-local-application) · [Accelerator activity](python/README.md#monitor-work)

## 🏆 Results at a Glance

[Why CrossInfer](#-why-crossinfer) · [How it works](#%EF%B8%8F-how-crossinfer-works) · [More results](#-more-results)

- ⚡ **4.1× faster p95 time to first token** than GPU-only execution with context reuse. Every query on the 32-frame M4 Max video stream received its first token within one second.
- 🚀 **4.6× faster first token** for CPU answers on RK3588. Continuing from GPU context took 319 ms, compared with 1,482 ms to recompute the prefix.
- 📈 **2.48× the request throughput** and **70.8% lower mean time to first token** on M4 Max compared with the same engines running sequentially without context reuse.
- 🎯 **72.7% less time to complete a query** on RK3588 with a short queue. Waiting for CPU context reuse beat sending the query to the idle GPU.
- 🔀 **Up to 52% higher throughput** than GPU-only execution across 2–16 streams on RK3588. With four FastVLM-0.5B requests the gain over the best single engine was **37.2%**.
- 🧠 On Qwen3.5 0.8B–9B with 32-token answers, throughput rose **up to 72.4%** over the same pipeline with overlap disabled.
- On Qwen3.6-27B with 128-token answers, SDEP raised throughput from **0.15268 to 0.17946 requests/s** and cut mean time to first token from **24.03 s to 18.55 s**. The **Full Metal** baseline ran both vision and language on the M4 Max GPU. Both modes reused context across eight video frames and eight queued queries.
- 🥊 CrossInfer delivered **29.6% more throughput than GPU-only MLX** on 64-frame video and **up to 23% more than GPU-only MLX** on FastVLM-1.5B. On a single Qwen2.5-VL-3B request it used **23.6% less energy than llama.cpp**.
- ✅ **Exact outputs:** every answer matches its serial reference, token for token

## 💡 Why CrossInfer

Edge SoCs pack CPUs, GPUs and NPUs, yet today's multimodal LLM runtimes generate on a single engine and leave the rest idle. The blocker is state: the KV cache lives inside one backend, so every query is chained to the engine that built its history.

**CrossInfer breaks that chain.** It separates a stream's history from engine-specific KV state, so any engine can pick up a query, before or after prefill, while the stream keeps flowing. **State-Driven Execution Planning (SDEP)** then decides, live, which engine ingests, which prefills and which decodes.

## ⚙️ How CrossInfer Works

### Video pipeline

While one engine encodes incoming video frames, another can answer questions about earlier frames. For the installed Mac preview and its HTTP service, see [Runtime Architecture](#-runtime-architecture).

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Video frames flow from visual encoding into a shared context for CPU and GPU generation">
</p>

- 🧬 **Versioned context.** Each query binds a published context version *C<sub>t</sub>* and answers on a private branch, so new frames never disturb an answer in flight.
- 🔁 **Cross-engine state continuation.** Any engine reuses, imports or rebuilds the KV state of a published version: MNN contexts move from GPU to CPU on RK3588 and QCS6490, and ggml contexts move between CPU and Metal on Apple Silicon.
- ✂️ **Phase-level continuation.** Metal prefills a query and hands its KV state, positions and logits to the CPU, which starts decoding at once while Metal returns to ingestion.
- 🧭 **State-Driven Execution Planning.** SDEP picks each query's path by predicted completion time and sizes each engine's share of queries to the arrival rate.
- 🧩 **Zero-copy token interface.** The token buffer (TABM) hands visual tokens to every language engine through shared descriptors.

<table>
  <tr>
    <td width="50%"><img src="assets/mode_stateful_streaming.png" alt="Stateful Streaming Generation"></td>
    <td width="50%"><img src="assets/mode_concurrent_sequences.png" alt="Concurrent Sequence Generation"></td>
  </tr>
  <tr>
    <td align="center"><em><b>Stateful Streaming Generation.</b> The GPU prefills Q<sub>t</sub> and hands its answer branch to the CPU, which decodes while the GPU builds C<sub>t+1</sub>.</em></td>
    <td align="center"><em><b>Concurrent Sequence Generation.</b> CPU and GPU answer different queries over C<sub>t</sub>: one reuses it in place, the other imports it.</em></td>
  </tr>
</table>

## 📊 More Results

<p align="center">
  <img src="assets/sdep_mechanisms.png" width="80%" alt="SDEP mechanisms on Apple M4 Max">
</p>
<p align="center"><b>Live video on M4 Max.</b> Starting from GPU-only execution with context reuse, p95 time to first token falls from 3.56 s to 2.34 s, 1.21 s and finally 0.86 s. Under backlog, throughput climbs from 1.53 to 2.08 req/s.</p>

<p align="center">
  <img src="assets/speedup_overview.png" width="62%" alt="Stateful Streaming Generation speedup on three SoCs">
</p>
<p align="center"><b>Stateful Streaming Generation.</b> Throughput reached 2.48× on M4 Max and 1.57× on RK3588 versus sequential execution without context reuse. On QCS6490 it reached 1.24× versus sequential execution with context reuse.</p>

<p align="center">
  <img src="assets/m4max_single_request.png" width="62%" alt="Single request on Apple M4 Max">
</p>
<p align="center"><b>Faster than MLX and llama.cpp on a single request:</b> first token in 227 ms and up to 14.9% higher end-to-end throughput on Apple M4 Max.</p>

<table>
  <tr>
    <td width="50%" align="center"><img src="assets/two_modes_across_models.png" alt="Both modes across models and SoCs"></td>
    <td width="50%" align="center">
      <img src="assets/m4max_concurrent_streams.png" width="48%" alt="Apple M4 Max concurrent streams">
      <img src="assets/rk3588_concurrent_streams.png" width="48%" alt="RK3588 concurrent streams">
    </td>
  </tr>
  <tr>
    <td align="center"><b>Across models and SoCs:</b> both execution modes beat the best single engine by up to 37.2%.</td>
    <td align="center"><b>Concurrent streams.</b> Overlapping requests raised throughput by up to 29.1% on Apple M4 Max versus running without overlap. At eight streams, RK3588 gained 36.3% over GPU-only execution.</td>
  </tr>
</table>

<p align="center">
  <img src="assets/rk3588_sdep.png" width="60%" alt="SDEP on Rockchip RK3588">
</p>
<p align="center"><b>SDEP selected the faster engine in all nine RK3588 tests.</b> Compared with the best single engine with context reuse, SDEP served two live streams with 19.6% higher throughput and 34.9% lower mean time to first token.</p>

## 🖥️ Platforms and Models

The table lists the configurations used for the video benchmarks. See the [Mac guide](python/README.md) and [AMD Linux guide](AMD/README.md) for current downloads, and the [Ryzen AI Max+ 388 results](#amd-ryzen-ai-max-388) for AMD development benchmarks.

| Device (SoC) | Vision | Language engines | State continuation |
|---|---|---|---|
| Mac Studio (Apple M4 Max) | Core ML on the ANE, or MLX | ggml on CPU and Metal | ✅ CPU ↔ Metal contexts · ✅ Metal → CPU prefilled answers |
| Orange Pi 5 Ultra (Rockchip RK3588) | RKNN on the NPU | MNN on CPU and Mali-G610 | ✅ GPU → CPU KV import |
| Rubik Pi 3 (Qualcomm QCS6490) | ONNX Runtime QNN on the Hexagon NPU | MNN on CPU and Adreno 643 | ✅ GPU → CPU KV import |

<p align="center">
  <a href="https://huggingface.co/thinkingmachines/Inkling-2-Mini"><img src="https://img.shields.io/badge/Inkling-2--Mini-6D28D9" alt="Inkling-2-Mini model card"></a>
  <img src="https://img.shields.io/badge/Qwen-2.5--VL%20%7C%203.5%20%7C%203.6%20%7C%203.8-7C3AED" alt="Qwen">
  <img src="https://img.shields.io/badge/LLaVA-OneVision-DB2777" alt="LLaVA-OneVision">
  <img src="https://img.shields.io/badge/FastVLM-0.5B%20%7C%201.5B-F97316" alt="FastVLM">
</p>

**Other evaluated models:** Qwen2.5-VL-3B · Qwen3.5 0.8B–9B · Qwen3.6-27B · Qwen3.8-27B · LLaVA-OneVision 0.5B / 7B · FastVLM 0.5B / 1.5B

## 📦 What's Inside

- [AMD Linux guide](AMD/README.md) with the Python download, a chat example and a desktop preview.
- [Mac installation and user guide](python/README.md) with chat, streaming, tool calls, images and benchmarks.
- [Mac runtime 0.2.2rc15](https://github.com/jimmy-yilong-li/CrossInfer/releases/tag/v0.2.2rc15) for arm64 CPython 3.12. Bring your own compatible model package.
- [Video benchmarks](#-results-at-a-glance) on Apple, Rockchip and Qualcomm devices.

## 🙏 Acknowledgements

CrossInfer builds on [MNN](https://github.com/alibaba/MNN), [llama.cpp/ggml](https://github.com/ggml-org/llama.cpp), [MLX](https://github.com/ml-explore/mlx), [Core ML Tools](https://github.com/apple/coremltools), [RKNN Toolkit2](https://github.com/airockchip/rknn-toolkit2), and [ONNX Runtime](https://github.com/microsoft/onnxruntime) with the QNN execution provider, and evaluates on [OVO-Bench](https://github.com/JoeLeelyf/OVO-Bench) and [Video-MME](https://github.com/MME-Benchmarks/Video-MME).
