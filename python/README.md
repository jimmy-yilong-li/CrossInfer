# CrossInfer Mac Runtime

[Project home](../README.md) · [Inkling-2-Mini](#inkling-2-mini) · [Gemma 4 E4B IT](#gemma-4-e4b-it) · [Qwen3.5-9B](#qwen35-9b)

**Mac Studio · M4 Max · 40 GPU cores · 64 GB · December 16–19, 2026**

These results come from development builds. The [public quick start](../README.md#-quick-start) covers the paper’s reference implementation. This update contains benchmark results only.

| Workload | Result on this Mac |
| --- | --- |
| Generate text with Inkling-2-Mini | **8.2% and 9.6% less time per token** than Splash 1.8.2 on two prompts with matching BF16 settings |
| Start an Inkling-2-Mini answer | **30 of 30** comparisons favored CrossInfer at 480–672 tokens. All **14** at 1,024–2,016 tokens favored Splash. |
| Revise a Gemma 4 E4B IT question | **52.87 ms** to first text after reusing 992 tokens |
| Process a Qwen3.5-9B prompt | **7.5–10.4% less time** with the Neural Engine enabled compared with CrossInfer on the GPU alone |

## December 19 update

We compared two CrossInfer development builds on the same GPU. Each timing pair used the same model file and synthetic input tokens. The measurements below exclude model loading and HTTP transport.

### Adding text to a cached prompt

We started each request with 992 tokens already processed. For Gemma 4 E4B IT Mixed, processing the next 22 tokens took **9.48 ms less**. Adding 31 tokens saved **30.46 ms**. Each cell is the median of four paired runs with alternating order.

| Model | Tokens added | Previous build | New build |
| --- | ---: | ---: | ---: |
| Gemma 4 E4B IT Mixed | 22 | 52.50 ms | **43.02 ms** |
| Gemma 4 E4B IT Mixed | 29 | 67.19 ms | **42.17 ms** |
| Gemma 4 E4B IT Mixed | 31 | 73.36 ms | **42.90 ms** |
| Gemma 4 E2B IT Mixed | 22 | 17.06 ms | **16.16 ms** |
| Gemma 4 E2B IT Mixed | 29 | 20.82 ms | **16.08 ms** |
| Gemma 4 E4B IT BF16 | 22 | 46.54 ms | 46.30 ms |
| Gemma 4 E4B IT BF16 | 29 | 59.09 ms | **48.64 ms** |

These timings cover only the added input. The end-to-end document edit below also includes serving and delivery of the first text. In a separate check on real text, the two builds chose the same most likely next token at all 320 tested positions across these three packages. That sample cannot establish general answer quality.

### Single-stream generation with Qwen3.5-9B

| Initial prompt | Previous build | New build | Pairs favoring the new build |
| ---: | ---: | ---: | ---: |
| 1,024 tokens | 12.67 ms/token | **12.27 ms/token** | 20/20 |
| 4,096 tokens | 13.20 ms/token | **12.63 ms/token** | 8/8 |

We timed 24 generated tokens per block after warm-up, alternated the run order and report the median time per token. Both builds used the same MXFP4 package on the GPU and generated the same token sequence. Prompt processing is measured separately below. We did not observe a consistent improvement in single-stream generation for Gemma 4.

## Inkling-2-Mini

### Single-stream decoding

CrossInfer spent **1.55 ms less per output token** on the shorter prompt and **1.87 ms less** on the longer one. Both engines used BF16 for the dense weights, output head and KV cache. These measurements replace an earlier comparison that used different weight precisions.

| Prompt tokens | CrossInfer | Splash 1.8.2 | Time saved per token |
| ---: | ---: | ---: | ---: |
| 512 | **17.26 ms/token** | 18.81 ms/token | **8.2%** |
| 1,024 | **17.67 ms/token** | 19.54 ms/token | **9.6%** |

Both engines used the same input token IDs and greedy decoding with speculation disabled. We rotated the run order and report the median of three warm runs of 32 generation steps, excluding prompt processing. The engines produced different continuations on both prompts, so the timings alone cannot establish equivalent answer quality.

### Time to first token

In a separate test, CrossInfer returned the first token sooner at each of the five shorter prompt lengths. Splash led at all three longer lengths. The engines returned the same first token in all 44 pairs.

| Prompt tokens | CrossInfer | Splash 1.8.2 | CrossInfer wins |
| ---: | ---: | ---: | ---: |
| 480 | **404.78 ms** | 425.67 ms | 6/6 |
| 512 | **429.04 ms** | 445.49 ms | 6/6 |
| 544 | **454.76 ms** | 478.47 ms | 6/6 |
| 640 | **530.88 ms** | 545.23 ms | 6/6 |
| 672 | **556.84 ms** | 584.11 ms | 6/6 |
| 1,024 | 851.31 ms | **843.40 ms** | 0/4 |
| 1,536 | 1,291.17 ms | **1,234.61 ms** | 0/6 |
| 2,016 | 1,742.12 ms | **1,608.92 ms** | 0/4 |

We ran 22 matched synthetic inputs twice, reversing engine order on the second pass. The table shows median latency at each length. Each run started without a cached prefix and timed a direct request through the first output token, excluding HTTP transport. CrossInfer used its optional fast mode for this test. Cancellation and speculative decoding were off.

**Precision differed in this test.** CrossInfer used Q8 dense weights and a BF16 KV cache. Splash used BF16 dense weights and an INT8 KV cache. The short-prompt advantage ranged from 2.6% to 5.0%. At 2,016 tokens, Splash returned the first token 133.20 ms sooner.

### December 18 update

The new default reduced CrossInfer’s processing time for a 512-token prompt by **24.2%** on this Mac. The previous build already offered similar performance with an optional setting. At 2,016 tokens, the new default took **4.2% less time** than that setting.

| Prompt tokens | Previous default | Previous optional setting | December 18 default |
| ---: | ---: | ---: | ---: |
| 512 | 567.20 ms | 430.22 ms | **430.14 ms** |
| 1,024 | — | 851.04 ms | **837.68 ms** |
| 1,536 | — | — | **1,265.17 ms** |
| 2,016 | — | 1,742.24 ms | **1,669.85 ms** |

These are standalone prompt-processing measurements. A dash marks an unmeasured configuration. We did not rerun Splash alongside these tests.

## Gemma 4 E4B IT

We gave each server a warehouse directory and a shipping log. We then removed the log and changed the question. CrossInfer reused **992 of the 1,014 tokens** in the revised prompt and returned the first text in **52.87 ms**.

| BF16 server | Original request, 2,696 tokens | Revised request, 1,014 tokens | Tokens reused on edit |
| --- | ---: | ---: | ---: |
| CrossInfer | 1,216.79 ms | **52.87 ms** | 992 |
| llama.cpp b13331, default | 1,089.54 ms | 420.82 ms | 1 |
| Ollama 0.40.22, default | 1,105.15 ms | 434.10 ms | 0 |
| llama.cpp b13331, `--swa-full` | **1,072.05 ms** | **46.80 ms** | 992 |

Cache settings explain why the ranking changed after the edit. With `--swa-full`, llama.cpp reused the same prefix as CrossInfer and answered **6.07 ms sooner**. Both default comparison servers were faster on the original request.

Each time is the median of six requests over local HTTP, measured through the first visible text. We rotated server order on the same Mac and excluded warm-ups. The messages, prompt lengths and answer text matched across servers.

## Qwen3.5-9B

Enabling the Apple Neural Engine alongside the GPU saved **116 ms** on a 1,024-token prompt. This comparison uses the same CrossInfer build and the same MXFP4 model on both sides.

| Prompt tokens | GPU only | GPU + Neural Engine | Time saved |
| ---: | ---: | ---: | ---: |
| 512 | 562.66 ms | **504.24 ms** | 10.4% |
| 1,024 | 1,128.57 ms | **1,012.34 ms** | 10.3% |
| 2,016 | 2,264.36 ms | **2,094.35 ms** | 7.5% |

We measured prompt processing alone. At each length we ran both settings and then repeated them in reverse order. Each cell is the mean of two runs. The Neural Engine option is experimental. In a separate check with the same text history at each step, the two settings selected the same most likely next token at **124 of 125** positions.
