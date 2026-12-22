"""Verify the whole exported processor, including special tokens and image expansion."""

import argparse
from pathlib import Path

from .data import require, use_encoder


def reference():
    use_encoder()
    import encode_full

    return encode_full.processor()


def check(model, expected=None):
    import torch
    from PIL import Image
    from transformers import AutoProcessor

    expected = expected if expected is not None else reference()
    actual = AutoProcessor.from_pretrained(model, local_files_only=True)
    require(expected.chat_template == actual.chat_template, "Chat template differs from SFT")
    a, b = expected.tokenizer, actual.tokenizer
    require(
        a.get_vocab() == b.get_vocab()
        and a.all_special_ids == b.all_special_ids
        and a.eos_token_id == b.eos_token_id
        and a.pad_token_id == b.pad_token_id,
        "Exported token IDs differ from SFT",
    )
    # Exercise the same multimodal call as encode_full.encode, without a model, data or network.
    text = (
        "<|im_start|>user\n预览 preview\n<|vision_start|><|image_pad|><|vision_end|>"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n"
    )
    kwargs = {
        "text": [text],
        "images": [Image.new("RGB", (320, 180), "navy")],
        "return_tensors": "pt",
        "add_special_tokens": False,
    }
    x, y = expected(**kwargs), actual(**kwargs)
    for key in ("input_ids", "image_grid_thw", "pixel_values"):
        require(torch.equal(x[key], y[key]), f"Processor mismatch in {key}")
    return actual


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    args = p.parse_args()
    proc = check(args.model)
    print(f"Processor OK, {len(proc.tokenizer)} tokens")


if __name__ == "__main__":
    main()
