# CrossInfer for Apple Silicon

[Project home](../README.md) · [Install](#install) · [Chat](#chat-or-generate-once) · [Serve](#serve-a-local-application) · [Tool calling](#tool-calling) · [Images](#send-an-image) · [Workload](#monitor-work) · [Benchmarks](#mac-studio-benchmarks)

CrossInfer is a lightweight runtime for inference across accelerators. On a Mac, you can serve concurrent requests, let a model call your tools and [see which accelerator handles the work](#monitor-work).

**[Download 0.2.2rc15 for Apple Silicon (.whl, 3.77 MB)](https://github.com/jimmy-yilong-li/CrossInfer/releases/download/v0.2.2rc15/crossinfer_runtime-0.2.2rc15-cp312-cp312-macosx_14_0_arm64.whl)** · [Release notes](https://github.com/jimmy-yilong-li/CrossInfer/releases/tag/v0.2.2rc15) · [SHA-256](https://github.com/jimmy-yilong-li/CrossInfer/releases/download/v0.2.2rc15/SHA256SUMS)

## New in rc15

With [SDEP](#serve-concurrent-requests), Inkling-2-Mini can finish a short reply on the CPU while the GPU reads another client’s document. Check [accelerator activity](#monitor-work) during a request.

| Task | What to do |
| --- | --- |
| [Choose a tool](#choose-a-tool) | Use `"required"` to request a call or select a function by name. Both JSON and streaming responses support these choices. |
| [Serve several clients](#sampling-and-stop-strings) | Run `--sdep` and let each client set its own temperature and stop strings. |
| [Ask about an image](#send-an-image) | Choose low detail for a quick Inkling preview or high detail for small text. |

## Supported models

| Model | Chat and HTTP streaming | Tool calling |
| --- | --- | --- |
| Inkling-2-Mini | GPU or CPU | Yes |
| Qwen3.5 0.8B, 2B, 4B and 9B | GPU | Yes, with a compatible package |
| Nanbeige4.3-3B | GPU | Yes, with a compatible package |
| Gemma 3 4B IT and Gemma 4 E2B / E4B IT | GPU | No |

## Install

Use **macOS 14 or later** and **arm64 CPython 3.12**. Supply your own compatible `.cix` file or `.cimp` directory. The wheel contains the runtime only.

Run these commands in a writable folder. The install command verifies the [published SHA-256 checksum](https://github.com/jimmy-yilong-li/CrossInfer/releases/download/v0.2.2rc15/SHA256SUMS).

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: "https://github.com/jimmy-yilong-li/CrossInfer/releases/download/v0.2.2rc15/crossinfer_runtime-0.2.2rc15-cp312-cp312-macosx_14_0_arm64.whl#sha256=b56084d56fe4ace34aa2fc9f7049152d58f3811afc7de8998190a1b7b2399414"
python -m pip check
crossinfer --help
```

To check your installed version, run the following command.

```sh
python -c 'from importlib.metadata import version; print(version("crossinfer-runtime"))'
```

If pip reports an unsupported wheel, run `python -c 'import platform, sys; print(platform.machine(), sys.version)'` and check for `arm64` and Python 3.12.

Upgrading a Python application from rc13? See the [SDK changes](https://github.com/jimmy-yilong-li/CrossInfer/releases/tag/v0.2.2rc15) before switching.

## Chat or generate once

Set `MODEL` to your package path. Type a question in the chat, `/reset` for a new conversation or `/quit` to exit.

```sh
export MODEL="$HOME/Models/qwen35-4b.cix"
crossinfer chat --pkg "$MODEL" --temperature 0
```

Run `crossinfer check-chat "$MODEL"` to check chat compatibility before starting a session.

For a single reply, use `generate`.

```sh
crossinfer generate --pkg "$MODEL" --prompt "Name the capital of France." --max-tokens 64 --temperature 0
```

## Serve a local application

The server exposes one model at a time through the OpenAI-compatible Chat Completions API. The examples use the loopback address so the server stays local to your Mac.

### Start the server

Use the activated environment from [Install](#install). Set `MODEL` to a Qwen3.5 or Inkling-2-Mini package for the [tool example](#tool-calling). Leave the server running in this terminal.

```sh
export MODEL="$HOME/Models/qwen35-4b.cix"
crossinfer serve --pkg "$MODEL" --host 127.0.0.1 --port 8080 --model-id local
```

Open a second terminal and check the server. The model list should include `local`, the name you set with `--model-id`.

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/models
```

### Send a message

```sh
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Name the capital of France."}],"temperature":0,"max_tokens":64}'
```

Read the reply in `choices[0].message.content`. For **streaming**, add `"stream": true` to the JSON body and use `curl -N` to display server-sent events as they arrive. For another turn, append the assistant's reply and the next user message to `messages`.

### Serve concurrent requests

State-Driven Execution Planning (SDEP) schedules requests across the available accelerators. Stop the first server with Control-C, then start it with `--sdep`. Send the [same request](#send-a-message) from two terminals. Each client can set its own sampling options.

```sh
crossinfer serve --pkg "$MODEL" --host 127.0.0.1 --port 8080 --model-id local --sdep
```

Use `--sdep-cache` in place of `--sdep` only when clients can share prompt data. [Watch accelerator activity](#monitor-work) while the requests run.

### Sampling and stop strings

Run this request on the [ordinary server](#start-the-server) or alongside greedy requests on the [concurrent server](#serve-concurrent-requests).

```sh
curl -fsSN http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local",
    "messages": [{"role": "user", "content": "Write three different names for a sailboat, one per line."}],
    "temperature": 0.7, "top_k": 40, "top_p": 0.92, "seed": 17,
    "stop": ["\n"], "stream": true, "max_tokens": 64, "reasoning_effort": "none"
  }'
```

This Qwen3.5 example stops at the first newline. The reply excludes the matched text. Remove `stop` to let the model continue past the first line. For a single JSON reply, set `stream` to `false`.

## Tool calling

**Your application runs the function.** The model requests it by name, supplies arguments and uses the result to answer the user. This example reads order status from a local dictionary.

| Model | First request | Package check |
| --- | --- | --- |
| Qwen3.5 0.8B, 2B, 4B and 9B | `reasoning_effort="none"` | Look for `x_crossinfer.tool_calling` in the model entry returned by `GET /v1/models`. |
| Inkling-2-Mini | `reasoning_effort="low"` | Use the same example below with `"low"` in place of `"none"` on the first request. |

### Look up an order

Keep the [server](#start-the-server) running. In another terminal, open the folder you used for [installation](#install) and install the OpenAI Python client.

```sh
source .venv/bin/activate
python -m pip install openai
```

Save the example as `order.py` and run `python order.py`. Both requests go to your Mac. The client uses `local` as a placeholder key.

```python
import json
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")

def get_order_status(order_id):
    orders = {"A123": "Shipped", "B456": "Processing"}
    if order_id not in orders:
        raise ValueError("Unknown order")
    return {"order_id": order_id, "order_status": orders[order_id]}

messages = [{"role": "user", "content": "Use the get_order_status tool to check order A123."}]
tools = [{
    "type": "function",
    "function": {
        "name": "get_order_status",
        "description": "Look up the current status of an order by ID.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    },
}]

first = client.chat.completions.create(
    model="local", messages=messages, tools=tools, tool_choice="auto",
    reasoning_effort="none", temperature=0, max_tokens=512,
).choices[0]

if first.finish_reason == "stop":
    print(first.message.content)
elif first.finish_reason == "tool_calls" and first.message.tool_calls:
    messages.append(first.message)
    for call in first.message.tool_calls:
        if call.function.name != "get_order_status":
            raise ValueError("Unknown tool")
        args = json.loads(call.function.arguments)
        result = get_order_status(**args)
        print(call.function.name, result)
        messages.append({
            "role": "tool",
            "tool_call_id": call.id,
            "content": json.dumps(result),
        })

    answer = client.chat.completions.create(
        model="local", messages=messages, tool_choice="none",
        temperature=0, max_tokens=128,
    )
    print(answer.choices[0].message.content)
else:
    raise RuntimeError(first.finish_reason)
```

The application returns the order ID and its status to the model. With the Qwen3.5-4B package, A123 should return **Shipped**. The exact wording can vary.

```text
get_order_status {'order_id': 'A123', 'order_status': 'Shipped'}
Order **A123** is currently **Shipped**.
```

Try changing the order ID in the question to `B456`. The reply should now report **Processing**.

### Choose a tool

In the [order example](#look-up-an-order), set `tool_choice` on the **first** request. After your app sends the result, keep `tool_choice="none"` on the second request so the model can answer in text.

| What the app needs | Value of `tool_choice` | Available in |
| --- | --- | --- |
| Let the model decide | `"auto"` | rc13 and later |
| Answer without calling a tool | `"none"` | rc13 and later |
| Call at least one declared tool | `"required"` | rc15 |
| Call only the order lookup function | `{"type":"function","function":{"name":"get_order_status"}}` | rc15 |

A named choice selects the function. To request a single call, also set `parallel_tool_calls=False` in Python. The name must match a function in `tools`. An undeclared name returns HTTP 400.

For required or named choices, wait for `finish_reason="tool_calls"` before running any function. If the model finishes without a valid set of calls, the server reports `invalid_tool_output` in the JSON response or as a stream error. A length limit returns `length` with no calls. In either case, discard the whole batch.

### Handle tool responses

- To request one action per turn, set `parallel_tool_calls=False` in the Python client or `"parallel_tool_calls": false` in JSON. Send the result with the original call ID before asking for another action.
- For `finish_reason="tool_calls"`, keep the assistant message and validate each function name and its arguments. Send one `role="tool"` message per call. Copy its `id` into `tool_call_id` so each result stays attached to the right request, even if the functions finish out of order.
- For streaming, collect the completed calls before executing them. If the response ends with `length`, discard the partial turn and retry with a larger `max_tokens` budget.

### Validate a tool request

For compatible Qwen3.5 and Nanbeige packages, check `data[0].x_crossinfer.tool_calling` in `GET /v1/models`. If it advertises `validation.path`, send the messages and tools to that path with `POST`. A response of `{"valid": true}` confirms the request format and tool history. Your application still needs to validate the arguments before running a function.

## Send an image

Use an Inkling-2-Mini package with vision support. Stop the text server and start the image server in the activated environment. Replace the model path with your own.

```sh
export MODEL="$HOME/Models/inkling2_mini_native.cimp"
crossinfer serve --pkg "$MODEL" --host 127.0.0.1 --port 8080 --model-id local --max-seq-len 8192 --sdep
```

In a second terminal, activate the same environment and [install the OpenAI Python client](#look-up-an-order). Save this example as `photo.py` and run `python photo.py photo.jpg` with a local JPEG.

```python
import base64
import sys
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
jpeg = base64.b64encode(Path(sys.argv[1]).read_bytes()).decode("ascii")
image = {"url": f"data:image/jpeg;base64,{jpeg}"}

reply = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": image},
        {"type": "text", "text": "Describe this image in one sentence."},
    ]}],
    temperature=0, max_tokens=96, reasoning_effort="none",
)
print(reply.choices[0].message.content)
```

For a [quicker response](#inkling-2-mini), add `image["detail"] = "low"` before the request. Set it to `"high"` or omit the option when fine detail matters. The setting belongs inside `image_url`.

## Monitor work

Open a second terminal to see how the [concurrent server](#serve-concurrent-requests) distributes work across accelerators. The display reports CrossInfer's workload on this server. Press Control-C to stop watching.

```sh
source .venv/bin/activate
crossinfer workload --port 8080 --watch
```

For Inkling, `cpu.incoming_handoffs` counts replies transferred to the CPU and `cpu.decode_steps` reports the work it completed.

For a single JSON sample, run `crossinfer workload --port 8080 --json` or `curl -fsS http://127.0.0.1:8080/v1/workload`. For example, `gpu.max_batch` reports the largest group of requests the GPU handled together. A Qwen text workload can run entirely on the GPU.

## Mac Studio benchmarks

**Apple M4 Max · 40 GPU cores · 64 GB**

On Mac Studio M4 Max, the [rc15 download](#install) reached **355.73 tokens/s** across eight Qwen3.5-4B streams. With one client and a 1,027-token prompt, first text arrived in **509 ms**.

[Heterogeneous serving](#heterogeneous-serving) · [Eight clients](#eight-concurrent-requests) · [One request](#one-request) · [Concurrent sampling](#concurrent-sampling) · [Inkling vs. Splash](#inkling-2-mini) · [Gemma vs. llama.cpp and Ollama](#gemma-4-e4b-it) · [Qwen vs. Ollama](#qwen35-9b) · [Earlier builds](#development-history)

### Heterogeneous serving

**rc15 · Inkling-2-Mini.** The CPU took over a streaming reply while the GPU read another client’s 612-token prompt. In three trials, the longest gaps between updates were 22.97, 23.05 and 23.81 ms. Both replies matched the text returned when each client ran alone.

**December 30 development build · Inkling-2-Mini.** One client streamed a 15-token answer. After the ninth text update, a second client submitted a 612-token synthetic prompt for a one-token reply. With SDEP, the CPU finished the first answer while the GPU read the new prompt. We alternated the two modes on the same Mac with prompt reuse off. Each cell is the median of four runs.

| Client observation | Metal only | SDEP · CPU + GPU |
| --- | ---: | ---: |
| Longest gap between text updates | 335.70 ms | **27.35 ms** |
| First reply, from the ninth update to completion | 620.15 ms | **137.55 ms** |
| Second reply, from submission to completion | 585.85 ms | **505.90 ms** |
| Both replies, from the first submission to the last completion | 780.85 ms | **666.55 ms** |

Both answers matched in all four pairs. In a separate [named tool](#choose-a-tool) test, the second client requested a lookup for slot `"001"`. Both modes preserved the leading zeros. In the final replay, the first stream finished **202 ms** after the ninth update with SDEP, compared with **636 ms** on Metal alone.

**Qwen3.5 · December 30 development build only.** The GPU and Neural Engine worked together on a 479-token prompt. The rc15 wheel runs these models on the GPU. Each request generated one token. The medians below cover six warm requests per configuration with the same model package and no prompt reuse. They include HTTP and tokenization.

| Model | Metal only | GPU + Neural Engine | Time saved |
| --- | ---: | ---: | ---: |
| Qwen3.5-2B | 90.95 ms | **85.30 ms** | **6.2%** |
| Qwen3.5-4B | 227.95 ms | **218.75 ms** | **4.0%** |
| Qwen3.5-9B | 418.05 ms | **385.85 ms** | **7.7%** |

These tests measure the effect of sharing work across accelerators on one Mac. The tables below compare released and preview builds with other inference engines.

### Eight concurrent requests

**Qwen3.5-4B · 59 input tokens and 32 output tokens per client.** With rc15, aggregate throughput was **52.9% above llama.cpp** and **72.1% above Ollama**.

| HTTP server | Aggregate tokens/s ↑ | First text ↓ | All eight complete ↓ |
| --- | ---: | ---: | ---: |
| **CrossInfer rc15** | **355.73** | **195.06 ms** | **719.66 ms** |
| CrossInfer rc14 preview | 364.38 | 185.36 ms | 702.61 ms |
| CrossInfer rc13 | 347.18 | 205.11 ms | 737.38 ms |
| CrossInfer rc6 | 291.39 | 239.98 ms | 878.56 ms |
| llama.cpp b13331 · Q4_K_M | 232.61 | 472.20 ms | 1,100.55 ms |
| Ollama 0.40.24 · Q4_K_M | 206.67 | 525.85 ms | 1,238.70 ms |
| MLX-LM 0.31.1 · 4-bit | 121.99 | 1,390.68 ms | 2,098.56 ms |

**How to read the table.** After a warmup, eight clients sent counting requests 2 ms apart. Throughput counts all 256 output tokens from the first request to the last completed stream. First text is the median time clients waited for a nonblank response.

We ran rc15 on December 31, rc14 on December 25 and rc13 on December 23, 2026, six times each. We ran rc6 and the other engines three times each on December 21. The table shows medians. CrossInfer used `--sdep` without shared prompt reuse. Packages and settings differed. Some replies separated numbers with commas, others with spaces.

### One request

**Qwen3.5-4B · 1,027 input tokens · 64 output tokens.** With rc15, clients waited **35.2% less for first text than with llama.cpp**, **37.2% less than with Ollama** and **43.3% less than with MLX-LM**.

| HTTP server | First text ↓ | Full reply ↓ |
| --- | ---: | ---: |
| **CrossInfer rc15** | **509.17 ms** | **978.70 ms** |
| CrossInfer rc14 preview | 491.60 ms | 948.19 ms |
| CrossInfer rc13 | 628.25 ms | 1,138.81 ms |
| llama.cpp b13331 | 785.15 ms | 1,362.80 ms |
| Ollama 0.40.24 | 810.68 ms | 1,410.34 ms |
| MLX-LM 0.31.1 | 898.08 ms | 1,348.75 ms |

Each row shows the median of six streamed requests on the same Mac without prompt reuse. We tested rc15 on December 31, rc14 on December 25, rc13 on December 23 and the other servers on December 21 with their respective packages. Both times start when the client sends the request. The medians include the first request in each set, which took 1.12 s for rc15 and 1.10 s for rc14 to return text.

### Concurrent sampling

**Qwen3.5-4B · eight simultaneous requests · 48 generated tokens each.** In a separate test, eight clients asked for different stories. The [rc14 preview](#sampling-and-stop-strings) lets each client choose its sampling settings and stop strings.

| rc14 serving mode | Aggregate tokens/s ↑ | All eight complete ↓ |
| --- | ---: | ---: |
| **Concurrent** | **510.23** | **753 ms** |
| One at a time | 131.52 | 2,920 ms |

Both modes used the same model and sampling settings, with no prompt reuse. We ran each twice in opposite order. The **3.88×** speedup compares the two modes on the story prompts. The counting test above uses shorter replies and greedy decoding.

### Inkling-2-Mini

**[Image detail](#send-an-image) in the rc14 preview.** On two synthetic 12 MP test images, Inkling returned a one-token reply in **352 ms** at low detail and **6.41 s** at high detail. Each image ran at both settings without prompt reuse. Low detail sacrifices fine features. We did not evaluate recognition accuracy.

#### Single-stream decoding

**CrossInfer rc5 led Splash 1.8.2 in six of six paired runs.** We alternated launch order and used the same two prompts on both engines. Both used BF16 dense weights, output head and KV cache with speculative decoding off. Each time is the median of three warm runs over the first 32 generation steps after prompt processing.

| Prompt tokens | CrossInfer 0.2.2rc5 Reference | Splash 1.8.2 original | Less time per token |
| ---: | ---: | ---: | ---: |
| 512 | **16.63 ms** | 18.71 ms | **11.1%** |
| 1,024 | **17.02 ms** | 19.37 ms | **12.1%** |

#### Revising an Inkling document over HTTP

After a 2,000-token request, we changed the question. CrossInfer reused **1,984 of 1,998 tokens** with `--sdep-cache` enabled. The first edit took **24.9% less time** than in rc4. Repeating the same request took **1.94 ms**.

| Request | Tokens reused | CrossInfer rc4 | CrossInfer rc5 |
| --- | ---: | ---: | ---: |
| Original document | 0 | 1,945.02 ms | **1,898.24 ms** |
| Revised question | 1,984 | 92.37 ms | **69.39 ms** |
| Identical repeat | 1,998 | 12.80 ms | **1.94 ms** |

These are local HTTP round trips for one-token answers on Inkling-2-Mini Native. We compared one rc5 run with the median of two earlier rc4 runs on the same Mac. The requests and replies matched across versions.

#### Earlier single-stream results

In the same two tests, rc4 used **16.89 and 16.97 ms per token** versus 18.88 and 19.66 ms for Splash 1.8.2. The following table covers rc3.

With speculation disabled, rc3 took **12.1% less time per token** after a 512-token prompt and **14.7% less** after a 1,024-token prompt. Both engines used BF16 dense weights, output head and KV cache.

| Prompt tokens | CrossInfer 0.2.2rc3 Reference | Splash 1.8.2 original | Time saved per token |
| ---: | ---: | ---: | ---: |
| 512 | **16.06 ms** | 18.27 ms | 2.21 ms |
| 1,024 | **16.34 ms** | 19.16 ms | 2.82 ms |

We used the same two prompts on both engines and alternated launch order. Each cell shows the median of three warm runs, each timed over 32 generation steps after prompt processing. These numbers cover ordinary decoding only. They do not establish equal answer quality or compare engines with different draft models.

#### Time to first token

CrossInfer led by **3.6–5.9%** across the five lengths from 480 to 672 tokens. At 1,024 tokens the gap narrowed to **5.47 ms**. Splash led by **32.48 ms** at 1,536 and **59.74 ms** at 2,016.

| Prompt tokens | CrossInfer 0.2.2rc3 Native | Splash 1.8.2 original | CrossInfer wins |
| ---: | ---: | ---: | ---: |
| 480 | **401.85 ms** | 427.06 ms | 6/6 |
| 512 | **429.14 ms** | 446.11 ms | 6/6 |
| 544 | **452.68 ms** | 478.07 ms | 6/6 |
| 640 | **526.29 ms** | 545.87 ms | 6/6 |
| 672 | **551.36 ms** | 584.94 ms | 6/6 |
| 1,024 | **839.76 ms** | 845.23 ms | 4/4 |
| 1,536 | 1,269.62 ms | **1,237.14 ms** | 0/6 |
| 2,016 | 1,671.69 ms | **1,611.95 ms** | 0/4 |

**These first-token tests used different precision.** CrossInfer used Q8 dense weights and a BF16 KV cache. Splash used BF16 dense weights and an INT8 KV cache. We ran the same 22 synthetic inputs twice on each engine and reversed the launch order on the second pass. Two of the original 24 inputs contained token IDs outside the shared vocabulary. The first token matched in all 44 pairs.

The table reports median time from a fresh request on a warm engine through the first output token. It excludes model loading and HTTP transport. No prefix was reused. Cancellation and speculative decoding were off.

#### Document edits with 0.2.2rc2 and 0.2.2rc3

With `--sdep-cache` enabled, CrossInfer reused **1,984 tokens** on the first revision of a 2,000-token document. Time to first token fell from **498.54 ms** in 0.2.2rc2 to **89.55 ms** in 0.2.2rc3. The initial request took 54.64 ms longer. These figures summarize two runs per configuration.

| Request | CrossInfer 0.2.2rc2 | CrossInfer 0.2.2rc3 | Splash 1.8.2 original |
| --- | ---: | ---: | ---: |
| Original document | 1,756.81 ms | 1,811.45 ms | **1,614.00 ms** |
| Revised question | 498.54 ms | 89.55 ms | **57.53 ms** |
| Same revision again | **10.22 ms** | 10.94 ms | 55.50 ms |

### Gemma 4 E4B IT

We measured the time to first visible text over local streaming HTTP. Each entry is the median of six warm requests with rotating server order. The follow-up adds 47 tokens to a 1,087-token history. The edit changes the question about a warehouse directory and removes a shipping log.

| BF16 server | 1,024 tokens | Follow-up | 2,696 tokens | Edit, 1,014 tokens | Generation |
| --- | ---: | ---: | ---: | ---: | ---: |
| CrossInfer 0.2.2rc2 | **396.69 ms** | **51.85 ms** | **1,070.62 ms** | **40.85 ms** | 43.62 tok/s |
| llama.cpp b13331 | 421.06 ms | 83.83 ms | 1,089.96 ms | 421.49 ms | **44.81 tok/s** |
| llama.cpp b13331, `--swa-full` | — | — | 1,072.84 ms | 47.70 ms | — |
| Ollama 0.40.24 | 434.44 ms | 74.61 ms | 1,101.84 ms | 434.04 ms | 43.73 tok/s |

CrossInfer and llama.cpp with `--swa-full` each reused 992 tokens on the edit. With default cache settings, llama.cpp reused one token and Ollama reused none. A dash marks an unmeasured scenario. Generation measures the 63 token intervals after the first text on the 1,024-token request.

### Qwen3.5-9B

| Server | Package | First text, 1,027 tokens | Generation |
| --- | --- | ---: | ---: |
| CrossInfer 0.2.2rc2 | MXFP4 | **1,124.87 ms** | **82.08 tok/s** |
| Ollama 0.40.24 | Q4_K_M | 1,236.71 ms | 74.03 tok/s |

The times are medians over six warm streaming requests. Both servers answered the test questions correctly. The packages use different quantization, so these measurements alone cannot establish equal quality.

## Development history

<details>
<summary>December 16–19 results for earlier development builds</summary>

The Neural Engine figures below describe an experimental build. The preceding tables identify the Mac wheel used for each test.

### December 19 update

We compared two CrossInfer development builds on the same GPU. Each timing pair used the same model file and synthetic input tokens. The measurements below exclude model loading and HTTP transport.

#### Adding text to a cached prompt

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

#### Single-stream generation with Qwen3.5-9B

| Initial prompt | Previous build | New build | Pairs favoring the new build |
| ---: | ---: | ---: | ---: |
| 1,024 tokens | 12.67 ms/token | **12.27 ms/token** | 20/20 |
| 4,096 tokens | 13.20 ms/token | **12.63 ms/token** | 8/8 |

We timed 24 generated tokens per block after warm-up, alternated the run order and report the median time per token. Both builds used the same MXFP4 package on the GPU and generated the same token sequence. Prompt processing is measured separately below. We did not observe a consistent improvement in single-stream generation for Gemma 4.

### Inkling-2-Mini

#### Single-stream decoding

CrossInfer spent **1.55 ms less per output token** on the shorter prompt and **1.87 ms less** on the longer one. Both engines used BF16 for the dense weights, output head and KV cache. These measurements replace an earlier comparison that used different weight precisions.

| Prompt tokens | CrossInfer | Splash 1.8.2 | Time saved per token |
| ---: | ---: | ---: | ---: |
| 512 | **17.26 ms/token** | 18.81 ms/token | **8.2%** |
| 1,024 | **17.67 ms/token** | 19.54 ms/token | **9.6%** |

Both engines used the same input token IDs and greedy decoding with speculation disabled. We rotated the run order and report the median of three warm runs of 32 generation steps, excluding prompt processing. The engines produced different continuations on both prompts, so the timings alone cannot establish equivalent answer quality.

#### Time to first token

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

#### December 18 update

The December 18 default reduced CrossInfer’s processing time for a 512-token prompt by **24.2%** on this Mac. The previous build already offered similar performance with an optional setting. At 2,016 tokens, the new default took **4.2% less time** than that setting.

| Prompt tokens | Previous default | Previous optional setting | December 18 default |
| ---: | ---: | ---: | ---: |
| 512 | 567.20 ms | 430.22 ms | **430.14 ms** |
| 1,024 | — | 851.04 ms | **837.68 ms** |
| 1,536 | — | — | **1,265.17 ms** |
| 2,016 | — | 1,742.24 ms | **1,669.85 ms** |

These are standalone prompt-processing measurements. A dash marks an unmeasured configuration. We did not rerun Splash alongside these tests.

### Gemma 4 E4B IT

We gave each server a warehouse directory and a shipping log. We then removed the log and changed the question. CrossInfer reused **992 of the 1,014 tokens** in the revised prompt and returned the first text in **52.87 ms**.

| BF16 server | Original request, 2,696 tokens | Revised request, 1,014 tokens | Tokens reused on edit |
| --- | ---: | ---: | ---: |
| CrossInfer | 1,216.79 ms | **52.87 ms** | 992 |
| llama.cpp b13331, default | 1,089.54 ms | 420.82 ms | 1 |
| Ollama 0.40.22, default | 1,105.15 ms | 434.10 ms | 0 |
| llama.cpp b13331, `--swa-full` | **1,072.05 ms** | **46.80 ms** | 992 |

Cache settings explain why the ranking changed after the edit. With `--swa-full`, llama.cpp reused the same prefix as CrossInfer and answered **6.07 ms sooner**. Both default comparison servers were faster on the original request.

Each time is the median of six requests over local HTTP, measured through the first visible text. We rotated server order on the same Mac and excluded warm-ups. The messages, prompt lengths and answer text matched across servers.

### Qwen3.5-9B

Enabling the Apple Neural Engine alongside the GPU saved **116 ms** on a 1,024-token prompt. This comparison uses the same CrossInfer build and the same MXFP4 model on both sides.

| Prompt tokens | GPU only | GPU + Neural Engine | Time saved |
| ---: | ---: | ---: | ---: |
| 512 | 562.66 ms | **504.24 ms** | 10.4% |
| 1,024 | 1,128.57 ms | **1,012.34 ms** | 10.3% |
| 2,016 | 2,264.36 ms | **2,094.35 ms** | 7.5% |

We measured prompt processing alone. At each length we ran both settings and then repeated them in reverse order. Each cell is the mean of two runs. The Neural Engine option is experimental. In a separate check with the same text history at each step, the two settings selected the same most likely next token at **124 of 125** positions.

</details>
