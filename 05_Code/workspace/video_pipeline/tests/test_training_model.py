"""No network or 9B weights. Exercise the actual SFT path on a tiny random Qwen."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

READY = all(
    importlib.util.find_spec(m) is not None for m in ("torch", "transformers", "accelerate")
)


@unittest.skipUnless(READY, "Requires the SFT environment")
class ModelTests(unittest.TestCase):
    def test_objective_and_gradients(self):
        import torch
        from motion1000.training.model import masked_ce

        torch.manual_seed(7)
        head = torch.nn.Linear(8, 13, bias=False)
        h = torch.randn(1, 11, 8, requires_grad=True)
        y = torch.tensor([[-100, -100, 2, 3, 5, -100, -100, 6, 1, -100, 2]])
        full = torch.nn.functional.cross_entropy(head(h[0, :-1]), y[0, 1:])
        actual = masked_ce(h, y, head, chunk_size=2)
        torch.testing.assert_close(actual, full)
        for a, b in zip(
            torch.autograd.grad(actual, (h, head.weight)),
            torch.autograd.grad(full, (h, head.weight)),
            strict=True,
        ):
            torch.testing.assert_close(a, b)
        with self.assertRaises(ValueError):
            masked_ce(h, torch.full_like(y, -100), head)

    def test_full_update_and_reload(self):
        import torch
        from motion1000.training.model import training_model
        from motion1000.training.sft import one, training_arguments
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration, Trainer

        config = Qwen3_5Config(
            text_config=dict(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=48,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=16,
                rope_parameters={
                    "rope_type": "default",
                    "mrope_section": [2, 3, 3],
                    "partial_rotary_factor": 1.0,
                },
                layer_types=["full_attention", "full_attention"],
            ),
            vision_config=dict(
                depth=1,
                hidden_size=32,
                num_heads=2,
                out_hidden_size=32,
                intermediate_size=48,
                num_position_embeddings=16,
                temporal_patch_size=1,
                patch_size=2,
                spatial_merge_size=2,
            ),
            image_token_id=116,
            vision_start_token_id=115,
            vision_end_token_id=117,
        )
        ids = torch.tensor([[1, 115, 116, 117, 3, 4, 5, 6]])
        x = dict(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            labels=torch.tensor([[-100, -100, -100, -100, 3, 4, -100, 6]]),
            image_grid_thw=torch.tensor([[1, 2, 2]]),
            pixel_values=torch.rand(4, 12),
            mm_token_type_ids=(ids == 116).int(),
        )
        torch.manual_seed(23)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            Qwen3_5ForConditionalGeneration(config).save_pretrained(base)
            args = SimpleNamespace(
                out=Path(tmp) / "full",
                epochs=1,
                max_steps=2,
                accum=2,
                seed=1217,
                save_steps=1,
                zero2=None,
            )
            settings = training_arguments(args, {"lr": 0.001, "probe": False}, cpu=True)
            settings.disable_tqdm = True
            model = training_model(base, cpu=True)
            trainable = [p for p in model.parameters() if p.requires_grad]
            initial = [p.detach().clone() for p in trainable]
            trainer = Trainer(
                model=model,
                args=settings,
                data_collator=one,
                train_dataset=[x, x],
                eval_dataset=[x],
            )
            trainer.model_accepts_loss_kwargs = False
            stats = trainer.train()
            self.assertEqual(stats.global_step, 2)
            changed = {
                name
                for a, (name, p) in zip(initial, model.named_parameters(), strict=True)
                if not torch.equal(a, p)
            }
            for part in ("visual.", "language_model.", "lm_head."):
                self.assertTrue(any(part in name for name in changed), part)
            saved = args.out / "model"
            trainer.save_model(saved)
            restored = training_model(saved, cpu=True)
            self.assertTrue((args.out / "checkpoint-1" / "trainer_state.json").is_file())
            model.eval()
            restored.eval()
            with torch.no_grad():
                torch.testing.assert_close(restored(**x)["loss"], model(**x)["loss"])
            native = Qwen3_5ForConditionalGeneration.from_pretrained(saved, local_files_only=True)
            with torch.no_grad():
                torch.testing.assert_close(native(**x).loss, model(**x)["loss"])


if __name__ == "__main__":
    unittest.main()
