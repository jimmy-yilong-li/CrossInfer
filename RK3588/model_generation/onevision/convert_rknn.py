"""Compile the fixed-384 SigLIP ONNX tower for RK3588 without INT8 quantization."""

import argparse
from pathlib import Path


def check(status, step):
    if status != 0:
        raise RuntimeError(f"{step} failed with RKNN status {status}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    from rknn.api import RKNN

    model = RKNN(verbose=False)
    try:
        check(model.config(target_platform="rk3588"), "config")
        check(model.load_onnx(args.onnx, inputs=["pixel_values"],
                              input_size_list=[[1, 3, 384, 384]]), "load_onnx")
        check(model.build(do_quantization=False), "build")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        check(model.export_rknn(str(args.output)), "export_rknn")
    finally:
        model.release()


if __name__ == "__main__":
    main()
