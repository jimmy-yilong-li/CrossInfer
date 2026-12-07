"""Time one RKNN crop on RK3588 and compare its patch features to the PyTorch tower."""

import argparse
from pathlib import Path
from time import perf_counter


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--rknn", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--cores", choices=("all", "default"), default="all")
    args = ap.parse_args()
    if args.runs < 1:
        ap.error("--runs must be positive")

    import numpy as np
    import torch
    from PIL import Image
    from rknnlite.api import RKNNLite
    from export_siglip import load_tower

    with Image.open(args.image) as im:
        rgb = im.convert("RGB").resize((384, 384), Image.Resampling.BICUBIC)
    x = (np.asarray(rgb, dtype=np.float32) / 255.0 - 0.5) / 0.5
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
    rt = RKNNLite()
    try:
        if rt.load_rknn(args.rknn) != 0:
            raise RuntimeError("load_rknn failed")
        options = {"core_mask": RKNNLite.NPU_CORE_ALL} if args.cores == "all" else {}
        if rt.init_runtime(**options) != 0:
            raise RuntimeError("init_runtime failed")
        times = []
        for _ in range(args.runs + 1):
            start = perf_counter()
            result = rt.inference(inputs=[x], data_format="nchw")
            times.append(1000 * (perf_counter() - start))
            if result is None:
                raise RuntimeError("RKNN inference failed")
        actual = np.array(result[0], dtype=np.float32, copy=True)
    finally:
        rt.release()
    print(f"cores={args.cores} first_ms={times[0]:.1f} "
          f"warm_mean_ms={np.mean(times[1:]):.1f} warm_median_ms={np.median(times[1:]):.1f} "
          f"warm_runs={args.runs}")

    tower, layer = load_tower(args.model_dir)
    with torch.no_grad():
        ref = tower(torch.from_numpy(x), output_hidden_states=True).hidden_states[layer].numpy()
    if actual.shape != ref.shape or ref.shape != (1, 729, 1152):
        raise ValueError(f"unexpected feature shapes: RKNN {actual.shape}, PyTorch {ref.shape}")
    scale = np.linalg.norm(actual, axis=-1) * np.linalg.norm(ref, axis=-1)
    cos = (actual * ref).sum(axis=-1) / (scale + 1e-9)
    print(f"shape={actual.shape} token_cosine_mean={cos.mean():.5f} "
          f"token_cosine_min={cos.min():.5f} mean_abs_diff={np.abs(actual - ref).mean():.5f}")
    return 0 if cos.mean() >= 0.99 else 1


if __name__ == "__main__":
    raise SystemExit(main())
