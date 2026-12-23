"""Plan or train Single, Agent and repair SFT. A stage starts a fresh optimizer."""

import argparse
import json
import math
import os
from pathlib import Path

from .data import ARCHIVES, CONTEXT, digest, load, read, require, use_encoder, write
from .lineage import artifacts, source

RATES = {"single": 1e-5, "agent": 5e-6, "repair": 2e-6}


def one(rows):
    require(len(rows) == 1, "Use batch_size=1. MotionSFT already has a batch dimension.")
    return rows[0]


def datasets(args, parent):
    stream = "single" if args.stage == "single" else "agent"
    audit = read(args.data / "audit.json")
    require(audit["archives"] == ARCHIVES, "Wrong SFT snapshot")
    require(
        read(args.data / stream / "summary.json")[stream] == audit["checks"][stream],
        "Mismatched stream summary",
    )
    valid = load(args.data, stream, "validation")
    if args.stage == "repair":
        from ..singleturn.reader import MotionSFT
        from .mix import verify_selection

        require(args.repairs is not None, "Pass the replay-verified --repairs directory")
        facts = read(args.repairs / "mix.json")
        require(
            facts["parent"] == parent and facts["counts"]["student"] > 0,
            "Missing student repairs or wrong parent",
        )
        require(facts["receipt"] == digest(args.repairs / "verified.json"), "Repair data changed")
        verify_selection(args.data, args.repairs, facts)
        train = MotionSFT(args.repairs, "agent", "repair")
        require(len(train) == sum(facts["counts"].values()), "Repair counts changed")
    else:
        require(args.repairs is None, "Only stage 3 uses --repairs")
        train = load(args.data, stream)
    return train, valid


def plan(args):
    parent = source(args.stage, args.parent, args.max_steps > 0)
    train, val = datasets(args, parent)
    lr = args.lr if args.lr is not None else RATES[args.stage]
    require(0 < lr <= 1 and args.epochs >= 1 and args.accum >= 1, "Bad schedule")
    require(args.max_steps == -1 or args.max_steps > 0, "Use a positive step limit or omit it")
    require(not args.longest_only or args.max_steps > 0, "Use --longest-only with --max-steps")
    require(args.save_steps > 0, "Expected positive checkpoint interval")
    world = int(os.getenv("WORLD_SIZE", "1"))
    meta = {
        "archives": ARCHIVES,
        "stage": args.stage,
        "method": "full",
        "parent": parent,
        "seed": args.seed,
        "save_steps": args.save_steps,
        "longest_only": args.longest_only,
        "epochs": args.epochs,
        "lr": lr,
        "max_steps": args.max_steps,
        "probe": args.max_steps > 0,
        "context": CONTEXT,
        "batch": 1,
        "accum": args.accum,
        "world": world,
        "effective_batch": world * args.accum,
        "zero2": digest(args.zero2) if args.zero2 else None,
        "rows": len(train),
        "validation_rows": len(val),
        "targets": train.labels,
        "cot": train.reasoning,
        "peak": max(part[-1]["length"] for part in train.items),
        "train_sha256": digest(train.path),
        "validation_sha256": digest(val.path),
        "repair_mix": digest(args.repairs / "mix.json") if args.repairs else None,
    }
    require(0 < meta["cot"] < meta["targets"] and meta["peak"] <= CONTEXT, "Invalid CoT or length")
    return train, val, meta


def train_stage(args, train, valid, meta):
    import torch
    from transformers import Trainer, set_seed

    from .model import training_model

    require(torch.cuda.is_available(), "A CUDA device is required")
    torch.cuda.set_device(int(os.getenv("LOCAL_RANK", "0")))
    require(torch.cuda.is_bf16_supported(), "A BF16 CUDA device is required")
    require(
        meta["world"] > 1 or torch.cuda.device_count() == 1,
        "For multiple GPUs, use torchrun with one process per GPU",
    )
    use_encoder()
    import encode_full

    proc = encode_full.processor()
    settings = training_arguments(args, meta)
    out = args.out
    cfg = out / "run.json"
    if args.stage == "single":
        # Hash the actual shards once on rank zero. All ranks compare the same resume metadata.
        base = [artifacts(Path(os.environ["QWEN_BASE"])) if settings.process_index == 0 else None]
        if torch.distributed.is_initialized():
            torch.distributed.broadcast_object_list(base, src=0)
        meta["base_files"] = base[0]
    require(not (out / "complete.json").exists(), "Completed run. Choose a fresh output path.")
    if args.resume:
        require(
            args.resume.is_dir()
            and args.resume.resolve().parent == out.resolve()
            and args.resume.name.startswith("checkpoint-"),
            "Resume a checkpoint from this stage",
        )
        require(read(cfg) == meta, "Resume settings, data or parent changed")
    else:
        require(
            not cfg.exists() and not (out / "model").exists() and not any(out.glob("checkpoint-*")),
            "Use --resume or a new run directory",
        )
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    set_seed(args.seed)
    if settings.process_index == 0:
        write(cfg, meta)
    model = training_model(
        args.parent / "model" if args.parent else Path(os.environ["QWEN_BASE"]),
        zero2=bool(args.zero2),
    )
    if args.longest_only:
        i = max(range(len(train)), key=lambda n: train.items[n][-1]["length"])
        train = torch.utils.data.Subset(train, [i] * (args.max_steps * meta["effective_batch"]))
    trainer = Trainer(
        model=model,
        args=settings,
        train_dataset=train,
        eval_dataset=valid,
        data_collator=one,
    )
    # Each example contributes the mean over its own valid assistant tokens.
    trainer.model_accepts_loss_kwargs = False
    result = trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    require(
        result.global_step > 0 and math.isfinite(result.training_loss),
        "Training did not finish cleanly",
    )
    require(
        all(
            math.isfinite(e[k])
            for e in trainer.state.log_history
            for k in ("loss", "eval_loss", "grad_norm")
            if k in e
        ),
        "Nonfinite metrics",
    )
    trainer.save_model(str(out / "model"))
    trainer.accelerator.wait_for_everyone()
    if trainer.is_world_process_zero():
        save_processor(proc, out / "model")
        write(out / "history.json", trainer.state.log_history)
        write(
            out / "complete.json",
            {
                **meta,
                "steps": trainer.state.global_step,
                "metrics": result.metrics,
                "files": artifacts(out / "model"),
            },
        )


def save_processor(proc, dest):
    from .processor import check

    # Export the processor as a unit. Never mix a new tokenizer config with old JSON bytes.
    proc.save_pretrained(dest)
    check(dest, proc)


def training_arguments(args, meta, *, cpu=False):
    from transformers import TrainingArguments

    return TrainingArguments(
        output_dir=str(args.out),
        use_cpu=cpu,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        bf16=not cpu,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.accum,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=True,
        learning_rate=meta["lr"],
        weight_decay=0.01,
        warmup_steps=0 if meta["probe"] else 0.03,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        max_grad_norm=1.0,
        logging_nan_inf_filter=False,
        remove_unused_columns=False,
        label_names=["labels"],
        prediction_loss_only=True,
        eval_strategy="no" if meta["probe"] else "epoch",
        logging_steps=1,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        data_seed=args.seed,
        seed=args.seed,
        report_to="none",
        dataloader_num_workers=0,
        deepspeed=str(args.zero2) if args.zero2 else None,
    )


def main(argv=None):
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("single", "agent", "repair"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--parent", type=Path)
    p.add_argument("--repairs", type=Path)
    p.add_argument("--lr", type=float)
    p.add_argument("--seed", type=int, default=1217)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--save-steps", type=int, default=50)
    p.add_argument("--resume", type=Path)
    p.add_argument("--max-steps", type=int, default=-1, help="Mark the run as a short probe")
    p.add_argument(
        "--longest-only", action="store_true", help="Stress-test the longest row on every rank"
    )
    p.add_argument("--zero2", type=Path, help="DeepSpeed ZeRO-2 JSON for full fine-tuning")
    p.add_argument(
        "--run", action="store_true", help="Without this flag, print the verified plan only"
    )
    args = p.parse_args(argv)
    if args.zero2:
        z = read(args.zero2)
        require(
            z["zero_optimization"]["stage"] == 2 and z["bf16"]["enabled"] in (True, "auto"),
            "Expected BF16 ZeRO-2",
        )
    train, valid, meta = plan(args)
    if int(os.getenv("RANK", "0")) == 0:
        print(json.dumps(meta, indent=2), flush=True)
    if args.run:
        train_stage(args, train, valid, meta)


if __name__ == "__main__":
    main()
