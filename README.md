<p align="center">
  <strong>⚡ CrossInfer vs. Splash 1.8.2 · Inkling-2-Mini on M4 Max</strong><br>
  <strong>8.2% and 9.6% less time per output token</strong> in two ordinary decoding tests with matched BF16 settings<br>
  <strong>Faster first token in 30/30 paired runs</strong> at 480–672 tokens with different precision settings<br>
  <sub>Mac development builds · <a href="python/README.md">Results by prompt length, including where Splash led →</a></sub>
</p>

<p align="center">
  <img src="assets/hero.png" width="100%" alt="CrossInfer: 4.1x faster tail first token, every first token under one second, 4.6x faster first token, 2.48x higher throughput">
</p>

<h1 align="center">CrossInfer</h1>

<h3 align="center">Shared Context, Separate Engines:<br>Stateful Streaming Inference for Multimodal LLMs on Edge SoCs</h3>

<p align="center">
  Yilong Li<sup>1</sup>,
  Chengpo Yan<sup>1</sup>,
  Yijing Zeng<sup>2</sup>,
  Hanlei Wu<sup>3</sup>,
  Mingjun Song<sup>1</sup>,
  Suman Banerjee<sup>1</sup>
</p>

<p align="center">
  <sup>1</sup>University of Wisconsin–Madison &nbsp;&nbsp;
  <sup>2</sup>Meta &nbsp;&nbsp;
  <sup>3</sup>Carnegie Mellon University
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.35309"><img src="https://img.shields.io/badge/arXiv-2610.35309-b31b1b.svg" alt="arXiv"></a>
  <a href="https://arxiv.org/pdf/2610.35309"><img src="https://img.shields.io/badge/Paper-PDF-blue.svg" alt="Paper PDF"></a>
  <a href="#-news"><img src="https://img.shields.io/badge/Scheduler-SDEP_v3-007D77" alt="SDEP v3 news"></a>
  <a href="#-citation"><img src="https://img.shields.io/badge/Cite-BibTeX-green.svg" alt="BibTeX"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Apple-M4%20Max-111111?logo=apple&logoColor=white" alt="Apple M4 Max">
  <img src="https://img.shields.io/badge/Rockchip-RK3588-0E7490" alt="Rockchip RK3588">
  <img src="https://img.shields.io/badge/Qualcomm-QCS6490-3253DC?logo=qualcomm&logoColor=white" alt="Qualcomm QCS6490">
</p>

<p align="center">
  <a href="https://huggingface.co/thinkingmachines/Inkling-2-Mini"><img src="https://img.shields.io/badge/Inkling-2--Mini-6D28D9" alt="Inkling-2-Mini model card"></a>
  <img src="https://img.shields.io/badge/Qwen-2.5--VL%20%7C%203.5%20%7C%203.6%20%7C%203.8-7C3AED" alt="Qwen">
  <img src="https://img.shields.io/badge/LLaVA-OneVision-DB2777" alt="LLaVA-OneVision">
  <img src="https://img.shields.io/badge/FastVLM-0.5B%20%7C%201.5B-F97316" alt="FastVLM">
</p>

<p align="center">
  <b>The GPU takes the next frame while the CPU keeps answering.</b><br>
  CrossInfer lets the two engines share a video stream’s history and continue each other’s work.
</p>

<p align="center">
  <a href="#-news"><b>Latest news</b></a> ·
  <a href="python/README.md">Mac runtime</a> ·
  <a href="#-results-at-a-glance">Paper results</a> ·
  <a href="#-why-crossinfer">Why CrossInfer</a> ·
  <a href="#%EF%B8%8F-how-crossinfer-works">How It Works</a> ·
  <a href="#-more-results">More Results</a> ·
  <a href="#%EF%B8%8F-platforms-and-models">Platforms</a> ·
  <a href="#-quick-start">Quick Start</a> ·
  <a href="#-citation">Citation</a>
</p>

## 🔥 News

**December 19, 2026 · [Mac runtime benchmarks](python/README.md) · M4 Max, 64 GB**

| Test | CrossInfer | Comparison |
| --- | ---: | --- |
| Gemma 4 E4B IT Mixed · add 22 tokens to a 992-token prefix | **43.02 ms** | 52.50 ms with the previous CrossInfer build |
| Qwen3.5-9B · generation after a 1,024-token prompt | **12.27 ms/token** | 12.67 ms/token with the previous CrossInfer build |
| Inkling-2-Mini · ordinary decoding after 512 tokens | **17.26 ms/token** | 18.81 ms/token with [Splash 1.8.2](https://github.com/incoai/splash/releases/tag/1.8.2) |
| Inkling-2-Mini · ordinary decoding after 1,024 tokens | **17.67 ms/token** | 19.54 ms/token with Splash |
| Gemma 4 E4B IT · first text after a document edit | **52.87 ms** | 420.82 ms with llama.cpp and 434.10 ms with Ollama at default cache settings |
| Qwen3.5-9B · processing 1,024 tokens | **1,012.34 ms** with GPU + Neural Engine | 1,128.57 ms with CrossInfer on the GPU alone |

**December 19 update.** Gemma 4 E4B IT Mixed took **18.1% less time** to process a 22-token addition. Qwen3.5-9B generated tokens faster in **20 of 20** paired measurements. Both comparisons use development builds on the same Mac. [Test conditions and other input lengths](python/README.md#december-19-update)

**Inkling-2-Mini.** Both engines decoded with BF16 dense weights, output head and KV cache, with speculation off. The continuations differed. A separate first-token test used different weight and cache precision. CrossInfer cut median latency by **2.6–5.0%** at the five shorter lengths. Splash led in all 14 pairs at 1,024–2,016 tokens.

**Gemma 4.** CrossInfer reused 992 of 1,014 tokens after the edit. With `--swa-full`, llama.cpp reused the same prefix and led at **46.80 ms**.

**Qwen3.5.** Enabling the Neural Engine reduced CrossInfer’s prompt processing time by **10.3%** at 1,024 tokens. [Full Mac results and test conditions →](python/README.md)

**December 7, 2026 · Native runtime progress**

| 📦 CIX packages | ⇄ SDEP v3 live batching | ⚡ Inkling-2-Mini cross-accelerator inference optimization |
| :--- | :--- | :--- |
| The runtime opens production-size Inkling-2-Mini from a **single-file CIX package** (v1.0 draft). Large weight and scale planes stay **file-backed**, and the released **NVFP4 and MXFP8 experts run without re-quantization**. | Concurrent answers now **share each Metal decode step**, and an answer can still move between Metal and the CPU at a token boundary. | Inkling-2-Mini inference is optimized for each accelerator on the Mac: **hand-written Metal kernels** on the GPU, **Arm NEON and Accelerate** on the CPU, and an optional **Core ML vision encoder on the Neural Engine**. The GPU and CPU engines read **one copy of the weights and KV** in unified memory. |

The native runtime is in private development and will be released in this repository once it is complete. The [runtime architecture](#-runtime-architecture) and [progress](#-progress) sections below describe it.

**November 29, 2026 · Apple Silicon development preview**

| 🧠 Inkling-2-Mini | ⇄ SDEP v3 |
| :--- | :--- |
| CrossInfer now runs Thinking Machines Lab’s **26.4B multimodal model** with a native Metal vision encoder and Metal or Arm CPU text generation. On a **64 GB M4 Max**, one answer decoded at **about 50 tokens/s** after a **32,768-token prefix**. | When a new frame arrives, Metal can hand a live answer to the CPU and start ingesting the frame. Once Metal is free, the answer can move back at a token boundary and join other answers in a GPU batch. |

The Inkling runtime and SDEP v3 are running in our development build. The Quick Start below builds the public paper implementation.

- **[2026-11]** 🚀 **27B and counting.** Qwen3.6-27B and Qwen3.8-27B run with **17.5% higher throughput** and **22.8% lower** mean time to first token.
- **[2026-10]** ⚡ **Sub-second first tokens on live video.** SDEP drops p95 time to first token on Apple M4 Max from **3.56 s to 0.86 s**.
- **[2026-10]** 📄 The paper is out on [arXiv](https://arxiv.org/abs/2610.35309).

## 🧩 Runtime Architecture

<p align="center">
  <img src="assets/runtime_architecture_v3.png" width="100%" alt="CrossInfer native runtime architecture. Entry points send queries to SDEP v3, which places each query on the Metal 3 engine, in a Metal batch or on the CPU engine. Vision runs on Metal or on an optional Neural Engine sidecar. Both engines read one paged KV pool in unified memory.">
</p>

SDEP v3 keeps a versioned stream context, so a new frame never changes the version an answer is reading. It places each query on Metal, in a Metal batch or on the CPU, lets concurrent answers share one Metal step, and moves answers between the engines at token boundaries. Both engines read the same weights and paged KV in unified memory, so a move shares the full KV instead of copying it. The diagram source is [`assets/runtime_architecture_v3.svg`](assets/runtime_architecture_v3.svg).

## 📈 Progress

| Area | Status | Scope |
| :--- | :--- | :--- |
| Native Metal and CPU engines | ✅ Done | Inkling-2-Mini text and vision · hand-written MSL kernels · Arm NEON + Accelerate |
| Model packages | ✅ Done | CIX (v1.0 draft, single file) and CIM1 (`.cimp`) · native NVFP4/MXFP8 experts |
| SDEP v3 scheduling | ✅ Done | Versioned stream context · token-boundary handoff in both directions · live batching |
| Serving correctness | ✅ Done | Transactional KV growth · one chat completion path · per-query failure isolation · CI on macOS and Linux |
| Neural Engine vision | 🚧 Partly done | Optional Core ML route with Metal fallback · next: bind each sidecar to its vision package, mask padded inputs |
| Load-time validation | ⏭️ Next | Check block scales on every package load path |
| Long-context and decode performance | ⏭️ Next | Profiling at 32K and faster decode |
| Serving and apps | ⏭️ Planned | A serving API and client apps on top of the runtime |

## 🏆 Results at a Glance

Highlights from the paper’s streaming and multi-engine experiments.

<p align="center">
  <img src="assets/comparison.png" width="100%" alt="CrossInfer versus baseline: 4.1x faster tail first token, 3.0x faster average first token, 4.6x faster first token after handoff, 2.48x throughput">
</p>

- ⚡ **4.1× faster** tail first token on live video, and **every first token arrives within one second**
- 🚀 **4.6× faster** first token by continuing from another engine's KV state
- 📈 **2.48×** request throughput and **70.8%** lower mean time to first token on Apple M4 Max
- 🎯 **72.7% faster** query completion with SDEP on Rockchip RK3588
- 🔀 **+52%** request throughput from concurrent sequences on RK3588, and up to **+37.2%** over the best single engine across models
- 🧠 **+72.4%** throughput across Qwen3.5 0.8B–9B, and **+17.5%** on 27B models
- 🥊 **29.6% faster than MLX** on 64-frame video, **23% more throughput than MLX** on FastVLM, and **23.6% less energy than llama.cpp**
- ✅ **Exact outputs:** every answer matches its serial reference, token for token

## 💡 Why CrossInfer

Edge SoCs pack CPUs, GPUs and NPUs, yet today's multimodal LLM runtimes generate on a single engine and leave the rest idle. The blocker is state: the KV cache lives inside one backend, so every query is chained to the engine that built its history.

**CrossInfer breaks that chain.** It separates a stream's history from engine-specific KV state, so any engine can pick up a query, before or after prefill, while the stream keeps flowing. **State-Driven Execution Planning (SDEP)** then decides, live, which engine ingests, which prefills and which decodes.

<details>
<summary><b>📝 Abstract</b></summary>
<br>

Edge SoCs combine CPUs, GPUs, and NPUs, yet runtimes for multimodal large language models (MLLMs) keep generation on one engine and leave others idle. Streaming workloads allow ingestion and answering to overlap, but backend-local KV state binds queries to the engine that built their history. Stage performance and co-running interference vary, so no single placement wins across SoCs and workloads. CrossInfer separates logical history from engine-specific KV state so any language engine can continue a stream. Stateful Streaming Generation overlaps ingestion and answering, while Concurrent Sequence Generation serves ready queries in parallel. Phase-level state continuation lets one engine prefill a query and another decode the answer, freeing the first to resume ingestion. State-Driven Execution Planning (SDEP) chooses paths by predicted completion time and sets each engine's share of queries using arrival rates and measured service times. Across M4 Max, RK3588, and QCS6490, CrossInfer beats the strongest single-engine baselines, even when they reuse context. On M4 Max, SDEP cuts live-stream p95 time to first token by 76%, with every first token within one second, and raises throughput under backlog by up to 35%. On two RK3588 streams, SDEP delivers 19.6% higher request throughput than the best single engine and 27.2% more than parallel engines without shared state. Stateful Streaming Generation reaches up to 2.48× serial throughput on the same engines. Every answer matches its serial reference.

</details>

## ⚙️ How CrossInfer Works

<p align="center">
  <img src="assets/overview.png" width="100%" alt="CrossInfer overview">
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
<p align="center"><b>Every SDEP mechanism stacks up.</b> On a live Apple M4 Max stream, p95 time to first token falls from 3.56 s to 2.34 s, 1.21 s and finally 0.86 s. Under backlog, throughput climbs from 1.53 to 2.08 req/s.</p>

<p align="center">
  <img src="assets/speedup_overview.png" width="62%" alt="Stateful Streaming Generation speedup on three SoCs">
</p>
<p align="center"><b>Stateful Streaming Generation everywhere:</b> 2.48× on Apple M4 Max, 1.57× on Rockchip RK3588 and 1.24× on Qualcomm QCS6490.</p>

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
    <td align="center"><b>More streams, more speed:</b> up to +29.1% on Apple M4 Max and +36.3% at eight streams on RK3588.</td>
  </tr>
</table>

<p align="center">
  <img src="assets/rk3588_sdep.png" width="60%" alt="SDEP on Rockchip RK3588">
</p>
<p align="center"><b>SDEP always picks the winner:</b> the faster engine in all nine RK3588 settings, 72.7% faster query completion, and 19.6% more throughput with 34.9% lower time to first token on two live streams.</p>

## 🖥️ Platforms and Models

| Device (SoC) | Vision | Language engines | State continuation |
|---|---|---|---|
| Apple M4 Max · Inkling development preview | Native Metal | Metal and Arm NEON CPU | SDEP v3 moves live answers in both directions |
| Mac Studio (Apple M4 Max) | Core ML on the ANE, or MLX | ggml on CPU and Metal | ✅ CPU ↔ Metal contexts · ✅ Metal → CPU prefilled answers |
| Orange Pi 5 Ultra (Rockchip RK3588) | RKNN on the NPU | MNN on CPU and Mali-G610 | ✅ GPU → CPU KV import |
| Rubik Pi 3 (Qualcomm QCS6490) | ONNX Runtime QNN on the Hexagon NPU | MNN on CPU and Adreno 643 | ✅ GPU → CPU KV import |

**Other evaluated models:** Qwen2.5-VL-3B · Qwen3.5 0.8B–9B · Qwen3.6-27B · Qwen3.8-27B · LLaVA-OneVision 0.5B / 7B · FastVLM 0.5B / 1.5B

## 🚀 Quick Start

Build the public Apple Silicon reference libraries with CMake and the Xcode command-line tools.

```bash
make -C crane
cmake -S tools/edgeflow_llm_runtime -B build/runtime -DGGML_NATIVE=ON -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple
cmake --build build/runtime --target edgeflow_llm edgeflow_coreml_surface -j 4
```

With the Mac Python dependencies installed, these model-free tests exercise context snapshots and the queue that passes visual features between engines.

```bash
python3 -m pytest -q tests/test_crossinfer_root_state.py tests/test_surface_session.py
```

## 📦 What's Inside

This repository provides a selected **reference implementation** of CrossInfer's runtime components. It is **not a complete reproduction package** for the paper.

| Public component | What to explore |
| --- | --- |
| [Apple language runtime](tools/edgeflow_llm_runtime/include/edgeflow_llm/edgeflow_llm.h) | The C interface for CPU and Metal sessions, KV state, and generation. |
| [Session bindings](src/edgeflow_split/crossinfer_session.py) | How Python code exports a context, forks a sequence, and continues generation. |
| [Core ML visual features](src/edgeflow_split/coreml_surface.py) | How the visual encoder hands its output to the language runtime through an IOSurface. |
| [Shared MNN state](RK3588/edgeflow_rk3588/runtime/tabm/retained_lane.py) | Retained inference state used by the Rockchip RK3588 and Qualcomm QCS6490 runtimes. |

<details>
<summary><b>🔬 How the Mac experiments were evaluated</b></summary>

The paper compares Metal-only execution with context reuse against SDEP placement, where Metal prefills a query and the CPU continues decoding. Both arms use the same frame history and Core ML visual backend. Independent serial runs supply phase timings and reference tokens. The evaluation warms the workload shapes, alternates the two configurations over three repeats, and records time to first token, completion latency and output agreement.

</details>

## 📚 Citation

If you find CrossInfer useful in your research, please cite:

```bibtex
@misc{li2026sharedcontext,
  title        = {Shared Context, Separate Engines: Stateful Streaming Inference for Multimodal LLMs on Edge {SoCs}},
  author       = {Li, Yilong and Yan, Chengpo and Zeng, Yijing and Wu, Hanlei and Song, Mingjun and Banerjee, Suman},
  year         = {2026},
  eprint       = {2610.35309},
  archivePrefix = {arXiv},
  url          = {https://arxiv.org/abs/2610.35309}
}
```

## 🙏 Acknowledgements

CrossInfer builds on [MNN](https://github.com/alibaba/MNN), [llama.cpp/ggml](https://github.com/ggml-org/llama.cpp), [MLX](https://github.com/ml-explore/mlx), [Core ML Tools](https://github.com/apple/coremltools), [RKNN Toolkit2](https://github.com/airockchip/rknn-toolkit2), and [ONNX Runtime](https://github.com/microsoft/onnxruntime) with the QNN execution provider, and evaluates on [OVO-Bench](https://github.com/JoeLeelyf/OVO-Bench) and [Video-MME](https://github.com/MME-Benchmarks/Video-MME).
