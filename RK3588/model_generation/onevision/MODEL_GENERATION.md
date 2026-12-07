# OneVision-0.5B on RK3588

This recipe converts [LLaVA-OneVision-Qwen2-0.5B-OV](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf) for single-crop 384 x 384 inference. Start from the original HF checkpoint, not an already quantized model. Set `MODEL` to its local directory (including the tokenizer and safetensors) and `OUT` to a new output directory. Run the commands from this guide's directory. No weights are distributed here.

## 1. Extract the vision tower and projector

Use the legacy ONNX exporter. The host-side scripts were checked with PyTorch 2.4.0, Transformers 4.44.2, safetensors, NumPy and ONNX 1.16.2. The tensor names and shapes match HF revision `74dd0bf867a4cda7950c17663794267c60cf4b40`. The converter uses the SigLIP classes directly, not the full OneVision wrapper.

```sh
python export_siglip.py --model-dir "$MODEL" --out "$OUT"
```

`siglip_vision.onnx` (opset 17) takes normalized float32 NCHW pixels of shape `[1, 3, 384, 384]` and returns the selected hidden layer, `[1, 729, 1152]`. It does **not** contain the projector. The separate `projector.npz` contains both trained linear layers, biases and the image newline for the [FP32 CPU projector](../../edgeflow_rk3588/runtime/onevision_fixed384.py).

## 2. Compile FP16 RKNN

On a host supported by RKNN-Toolkit2 **2.3.2**:

```sh
python convert_rknn.py --onnx "$OUT/siglip_vision.onnx" --output "$OUT/siglip_fp16.rknn"
```

The only explicit `rknn.config` argument is `target_platform="rk3588"`. The build uses `do_quantization=False`: no INT8 dtype, algorithm or calibration set. We did not override `optimization_level`, `mean_values` or `std_values`. The host resizes to 384 x 384 with RGB bicubic interpolation and supplies `(pixel / 255 - 0.5) / 0.5`; do not normalize again in RKNN.

## 3. Check one crop on the board

Use RKNN-Toolkit-Lite2 and librknnrt **2.3.2** on RK3588, with NumPy, Pillow, PyTorch, Transformers and safetensors for the reference comparison. Make the HF checkpoint, generated RKNN file, scripts and a real image available on the board.

```sh
python check_vision.py --model-dir "$MODEL" --rknn "$OUT/siglip_fp16.rknn" \
    --image "$IMAGE" --cores all --runs 10
```

`--cores all` passes the SDK's `RKNNLite.NPU_CORE_ALL`, matching the integrated run. Use `--cores default` for the original standalone check, which called `init_runtime()` without a mask. The script reports first-call and warm inference times separately, then compares each patch feature with PyTorch. The clock covers the RKNN inference call only, not preprocessing, the CPU projector or language inference. Latency depends on what else is running on the SoC.

## 4. Export the language model for MNN

Extract the checkpoint's language component and tokenizer first:

```sh
python extract_language.py --model-dir "$MODEL" --out "$OUT/language"
```

With the MNN LLM export dependencies installed, set `MNN_SRC` to the MNN checkout and `MNNCONVERT` to its built MNNConvert binary. The recorded W8 export used:

```sh
python "$MNN_SRC/transformers/llm/export/llmexport.py" \
    --path "$OUT/language" --tokenizer_path "$OUT/language" \
    --dst_path "$OUT/lm_w8" --export mnn --mnnconvert "$MNNCONVERT" \
    --quant_bit 8 --quant_block 64 --lm_quant_bit 8 --lm_quant_block 64 \
    --act_bit 16 --embed_bit 16 --scale_bit 16
```

For a W4/block-64 variant, use the same float source, a separate output directory and `--quant_bit 4 --quant_block 64 --lm_quant_bit 4 --lm_quant_block 64` in place of the two W8 bit/block pairs. This is a conversion example, not a recovered command line for the historical W4 artifact. Weight precision is a property of the exported model, not of the lane: the eight-frame, fixed-128-token retained-context comparison used the **same W8 language weights** on CPU and OpenCL, an FP16 SigLIP tower on the NPU, and the FP32 projector on CPU.
