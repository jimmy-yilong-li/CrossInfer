"""Save the language component as a standalone Qwen2 checkpoint for MNN llmexport."""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    from export_siglip import weights

    config = json.loads((args.model_dir / "config.json").read_text())["text_config"]
    lm = Qwen2ForCausalLM(Qwen2Config.from_dict(config)).eval()
    missing, unexpected = lm.load_state_dict(dict(weights(args.model_dir, "language_model.")),
                                             strict=False)
    tied_head = lm.config.tie_word_embeddings and missing == ["lm_head.weight"]
    if unexpected or (missing and not tied_head):
        raise ValueError(f"language checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    if tied_head:
        lm.tie_weights()
    lm.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.model_dir).save_pretrained(args.out)


if __name__ == "__main__":
    main()
