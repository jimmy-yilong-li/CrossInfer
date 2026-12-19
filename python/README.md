# CrossInfer for Apple Silicon

[Project home](../README.md) · [Mac runtime 0.2.2rc3](https://github.com/jimmy-yilong-li/CrossInfer/releases/tag/v0.2.2rc3)

Run a chat in Terminal or serve a local application over HTTP. This preview requires **macOS 14 or later** and **arm64 CPython 3.12**. Model weights are separate. You need a compatible CrossInfer model package, such as a Gemma 4 IT, Gemma 3 IT, Qwen3.5 or Inkling-2-Mini package.

## Install

Open Terminal in a writable folder. The last two commands check the installation.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: "https://github.com/jimmy-yilong-li/CrossInfer/releases/download/v0.2.2rc3/crossinfer_runtime-0.2.2rc3-cp312-cp312-macosx_14_0_arm64.whl#sha256=739c07f72b90e8cb72d1523872a6520991b6c75f2f5301d81777ead13caa52f7"
python -m pip check
crossinfer --help
```

If pip reports an unsupported wheel, run `python -c 'import platform, sys; print(platform.machine(), sys.version)'` and check for `arm64` and Python 3.12.

## Chat or generate once

Set `MODEL` to your local `.cix` file or `.cimp` directory. For example, to start a conversation, run the following commands and type a question. Use `/reset` for a new conversation and `/quit` to exit.

```sh
export MODEL="$HOME/Models/model.cix"
crossinfer chat --pkg "$MODEL" --temperature 0
```

For a single reply, use `generate`.

```sh
crossinfer generate --pkg "$MODEL" --prompt "Name the capital of France." --max-tokens 64 --temperature 0
```

## Serve a local application

Start the server in the same Terminal window. Leave it running while you make requests.

```sh
crossinfer serve --pkg "$MODEL" --host 127.0.0.1 --port 8080 --model-id local
```

In a second window, send a chat request. Set `"stream": true` in the request body to receive updates as the reply is generated.

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Name the capital of France."}],"temperature":0,"max_tokens":64}'
```

## Monitor work

From the same folder in the second window, activate the environment and watch the running server. Press Control-C to stop watching.

```sh
source .venv/bin/activate
crossinfer workload --port 8080 --watch
```

For a single JSON sample, use `crossinfer workload --port 8080 --json` or `curl -sS http://127.0.0.1:8080/v1/workload`.

For concurrent Inkling-2-Mini requests, restart the server with `--sdep` to see accelerator assignments. To reuse shared text, use `--sdep-cache` instead. Enable shared caching only when all clients may share their input text.
