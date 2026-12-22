"""Training-only forward pass. The saved architecture and tensor keys stay native Qwen."""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3_5ForConditionalGeneration as QwenBase

from .data import require


def masked_ce(hidden, labels, head, chunk_size=256):
    """Position t-1 predicts token t. Never construct [49152, vocab_size] logits."""
    require(labels.shape == hidden.shape[:2] and labels.size(0) == 1, "Expected one sequence")
    require(labels[0, 0].item() == -100, "No prediction before position zero")
    index = torch.where(labels[0, 1:] != -100)[0]
    require(index.numel() > 0, "Empty supervision")
    vectors = hidden[0].index_select(0, index)
    targets = labels[0].index_select(0, index + 1)

    def loss(x, y):
        return F.cross_entropy(head(x).float(), y, reduction="sum")

    parts = []
    for h, t in zip(vectors.split(chunk_size), targets.split(chunk_size), strict=True):
        # Checkpoint the projection too. Otherwise autograd would keep every chunk of logits.
        if torch.is_grad_enabled():
            parts.append(checkpoint(loss, h, t, use_reentrant=False))
        else:
            parts.append(loss(h, t))
    return torch.stack(parts).sum() / targets.numel()


class Qwen3_5ForConditionalGeneration(QwenBase):
    """Use only for SFT. Reload the exported weights with the standard inference class."""

    accepts_loss_kwargs = False

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        labels=None,
        pixel_values=None,
        image_grid_thw=None,
        mm_token_type_ids=None,
        **kwargs,
    ):
        require(labels is not None, "This training path requires assistant labels")
        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            use_cache=False,
            return_dict=True,
        )
        return {"loss": masked_ce(output.last_hidden_state, labels, self.lm_head)}


def training_model(base, *, zero2=False, cpu=False):
    # Native AMP uses FP32 master parameters. ZeRO-2 maintains its own optimizer masters.
    dtype = torch.bfloat16 if zero2 and not cpu else torch.float32
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        base, dtype=dtype, attn_implementation="sdpa", local_files_only=True
    )
    require(
        not getattr(model, "is_quantized", False)
        and not getattr(model.config, "quantization_config", None),
        "Quantized base is unsupported",
    )
    require(
        all(p.requires_grad for p in model.parameters()),
        "Full SFT requires every parameter trainable",
    )
    return model
