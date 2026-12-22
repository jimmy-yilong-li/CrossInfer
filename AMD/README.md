# CrossInfer for AMD Ryzen AI

[Download 0.1.0rc1](https://github.com/jimmy-yilong-li/CrossInfer/releases/tag/amd-v0.1.0rc1) · [Python example](#ask-a-question) · [Desktop preview](#crossinfer-desktop) · [Performance results](../README.md#amd-ryzen-ai-max-388)

Run local text chat in your Python application on a **Radeon 8060S**. One **2.49 MB wheel** includes the runtime and Python library. You supply a compatible model. No server is required.

## Requirements

| Component | Preview target |
| --- | --- |
| Hardware | AMD Ryzen AI Max+ 388 with Radeon 8060S |
| System | Ubuntu 24.04 on x86-64 with the AMD GPU driver and ROCm 7 |
| Python | CPython 3.12 |
| Model | A local text `.cix` file with its tokenizer and chat template |

We verified installation and import on Linux x86-64. Inference with this wheel on a physical Radeon 8060S still needs verification. The [benchmark results](../README.md#amd-ryzen-ai-max-388) come from the AMD development build.

## Install

Download the [wheel](https://github.com/jimmy-yilong-li/CrossInfer/releases/download/amd-v0.1.0rc1/crossinfer_amd-0.1.0rc1-cp312-cp312-linux_x86_64.whl) and [SHA256SUMS](https://github.com/jimmy-yilong-li/CrossInfer/releases/download/amd-v0.1.0rc1/SHA256SUMS) into the same directory. Open a terminal there and run the following commands.

```bash
sha256sum -c SHA256SUMS
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ./crossinfer_amd-0.1.0rc1-cp312-cp312-linux_x86_64.whl
python -c "import crossinfer_amd as ci; print(ci.__version__)"
```

The checksum should report `OK` and the last command should print `0.1.0rc1`.

## Ask a question

Replace `model.cix` with the path to your model. This example requests a complete reply.

```python
from crossinfer_amd import Model

with Model("model.cix", context=4096) as model:
    answer = model.chat(
        [{"role": "user", "content": "What is 13 + 29?"}],
        max_tokens=64,
        temperature=0,
        reasoning_effort="none",
    )
    print(answer["choices"][0]["message"]["content"])
```

Keep the model open between turns. Append the assistant’s reply and your next question to the message list, then pass the full history to `model.chat()`. Each model handles one request at a time. To interrupt a request, call `model.cancel()` from another thread and wait for the active call to finish before closing the model.

## CrossInfer Desktop

The desktop preview shows model selection, a Qwen3.5-0.8B conversation and live resource use. The GPU is running the model, the CPU is handling text, and the NPU is idle. The desktop app is still in development and is **not included in this release**.

![CrossInfer Desktop on AMD Ryzen AI with a model library, chat and live hardware usage](desktop.png)

[Back to CrossInfer](../README.md) · [Apple Silicon guide](../python/README.md)
