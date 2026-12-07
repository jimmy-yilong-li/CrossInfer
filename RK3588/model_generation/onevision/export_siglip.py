"""Extract the fixed-crop OneVision SigLIP tower and its separate CPU projector."""

import argparse
import json
from pathlib import Path


def weights(model_dir, prefix):
    from safetensors import safe_open

    for shard in sorted(model_dir.glob("model*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as tensors:
            for key in tensors.keys():
                if key.startswith(prefix):
                    yield key[len(prefix):], tensors.get_tensor(key)


def load_tower(model_dir):
    from transformers import SiglipVisionConfig, SiglipVisionModel

    cfg = json.loads((model_dir / "config.json").read_text())
    tower = SiglipVisionModel(SiglipVisionConfig(**cfg["vision_config"])).eval()
    tower.load_state_dict(dict(weights(model_dir, "vision_tower.")))
    return tower, cfg.get("vision_feature_layer", -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import numpy as np
    import torch

    tower, layer = load_tower(args.model_dir)

    class Features(torch.nn.Module):
        def __init__(self, tower):
            super().__init__()
            self.tower = tower

        def forward(self, pixel_values):
            return self.tower(pixel_values, output_hidden_states=True).hidden_states[layer]

    projector = {
        key.replace(".", "_"): value.float().numpy()
        for key, value in weights(args.model_dir, "multi_modal_projector.")
    }
    newline = dict(weights(args.model_dir, "image_newline"))[""]
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "projector.npz", **projector, image_newline=newline.float().numpy())
    torch.manual_seed(0)
    pixels = torch.randn(1, 3, 384, 384) * 0.5
    with torch.no_grad():
        torch.onnx.export(
            Features(tower).eval(), pixels, str(args.out / "siglip_vision.onnx"),
            input_names=["pixel_values"], output_names=["vision_feats"],
            opset_version=17, do_constant_folding=True,
        )


if __name__ == "__main__":
    main()
