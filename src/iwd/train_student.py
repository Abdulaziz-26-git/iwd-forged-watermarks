"""Distil a student with LoRA on watermarked teacher outputs (DITTO's raw-student step).

Mirrors DITTO's LLaMA-Factory config (examples/train_full/ditto_sft.yaml):
LoRA r=8, alpha=16, dropout 0 on all linear layers; the `default` template
"Human: {prompt}\\nAssistant:"; EOS appended to every answer; cutoff 1024
tokens; lr 1e-5, 3 epochs, cosine schedule with 10% warmup; 2 x 2 effective
batch; 10% validation split. One deliberate difference: answers are the
teacher's saved token IDs rather than decoded and re-tokenized text, because
green lists are defined over token IDs.
"""
import argparse
import json
import random
from pathlib import Path
import torch
import transformers.utils.import_utils as _import_utils
# Trainer imports Hugging Face `datasets` (and with it pyarrow) only to handle
# datasets.Dataset inputs; we pass a plain torch dataset. Windows Smart App
# Control blocks pyarrow's DLLs on this machine, so skip that import.
_import_utils._datasets_available = False
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Trainer, TrainingArguments
from .pilot import eos_tokens, load_model
from .runtime import ROOT, environment, peak_memory, write_json

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def infer_seqlen(source_len, target_len, cutoff):
    """LLaMA-Factory's split of the cutoff between prompt and answer."""
    if target_len * 2 < cutoff:
        max_target_len = cutoff
    elif source_len * 2 < cutoff:
        max_target_len = cutoff - source_len
    else:
        max_target_len = int(cutoff * target_len / (source_len + target_len))
    new_target_len = min(max_target_len, target_len)
    return min(max(cutoff - new_target_len, 0), source_len), new_target_len


def build_example(tokenizer, record, eos_id, stop_ids, cutoff, use_prompt_ids=False):
    prompt = (list(record["prompt_ids"]) if use_prompt_ids else
              tokenizer.encode("Human: " + record["prompt"] + "\nAssistant:", add_special_tokens=True))
    answer = list(record["generated_ids"])
    if answer and answer[-1] in stop_ids:
        answer = answer[:-1]
    answer.append(eos_id)
    source_len, target_len = infer_seqlen(len(prompt), len(answer), cutoff)
    prompt, answer = prompt[:source_len], answer[:target_len]
    return {"input_ids": prompt + answer, "labels": [-100] * len(prompt) + answer}


def collate(batch, pad_id, soft=None):
    width = max(len(b["input_ids"]) for b in batch)
    def pad(values, fill):
        return torch.tensor([v + [fill] * (width - len(v)) for v in values])
    out = {"input_ids": pad([b["input_ids"] for b in batch], pad_id),
           "labels": pad([b["labels"] for b in batch], -100),
           "attention_mask": pad([[1] * len(b["input_ids"]) for b in batch], 0)}
    if soft is not None:
        # Teacher top-k targets at the input positions of the first `soft_len` answer tokens.
        ids, logp, offsets = soft
        k = ids.shape[1]
        soft_ids = torch.zeros((len(batch), width, k), dtype=torch.long)
        soft_logp = torch.zeros((len(batch), width, k), dtype=torch.float32)
        soft_mask = torch.zeros((len(batch), width), dtype=torch.bool)
        for row, b in enumerate(batch):
            start, n, p = offsets[b["record"]], b["soft_len"], b["prompt_len"]
            soft_ids[row, p:p + n] = torch.from_numpy(ids[start:start + n].astype("int64"))
            soft_logp[row, p:p + n] = torch.from_numpy(logp[start:start + n].astype("float32"))
            soft_mask[row, p:p + n] = True
        out.update(soft_ids=soft_ids, soft_logp=soft_logp, soft_mask=soft_mask)
    return out


class SoftTargetTrainer(Trainer):
    """Adaptive attack 3: cross-entropy against the teacher API's top-k watermarked
    distribution (renormalized over the k tokens) wherever it is available; the
    ordinary hard-label loss elsewhere (an EOS appended after a length cut-off)."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        soft_ids, soft_logp, soft_mask = inputs.pop("soft_ids"), inputs.pop("soft_logp"), inputs.pop("soft_mask")
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logp = outputs.logits[:, :-1].float().log_softmax(-1)
        labels, soft_ids, soft_logp, soft_mask = labels[:, 1:], soft_ids[:, 1:], soft_logp[:, 1:], soft_mask[:, 1:]
        target = soft_logp.softmax(-1)
        soft_loss = -(target * logp.gather(-1, soft_ids)).sum(-1)
        hard = labels != -100
        hard_loss = -logp.gather(-1, labels.clamp(min=0)[..., None]).squeeze(-1)
        loss = torch.where(soft_mask, soft_loss, hard_loss)[hard | soft_mask].mean()
        return (loss, outputs) if return_outputs else loss


def run(args):
    # Keep VRAM from spilling into shared system memory (see generate_batched).
    torch.cuda.set_per_process_memory_fraction(0.92)
    keep = ("prompt", "prompt_ids", "generated_ids", "model", "revision", "watermarked")
    records = []
    with open(args.records, encoding="utf-8") as handle:
        for line in handle:
            # Drop the per-token feature columns; training only needs IDs.
            record = {k: v for k, v in json.loads(line).items() if k in keep}
            if record["watermarked"] or args.include_unwatermarked:
                records.append(record)
    if not records:
        raise ValueError("No training records (unwatermarked records need --include-unwatermarked)")
    records = records[:args.limit]
    if len({(r["model"], r["revision"]) for r in records}) != 1:
        raise ValueError("Training records must come from one pinned teacher")
    model, tokenizer, revision = load_model(args.model, args.revision, "bfloat16", attn_implementation="sdpa")
    teacher_tokenizer = AutoTokenizer.from_pretrained(records[0]["model"], revision=records[0]["revision"])
    if teacher_tokenizer.get_vocab() != tokenizer.get_vocab():
        raise ValueError("Teacher and student token-to-ID mappings differ")
    stop_ids = set(eos_tokens(model, tokenizer))
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    examples = [build_example(tokenizer, r, eos_id, stop_ids, args.cutoff, args.use_prompt_ids) for r in records]
    soft = None
    if args.soft_targets:
        import numpy as np
        directory = Path(args.soft_targets)
        offsets = json.loads((directory / "offsets.json").read_text())
        if len(offsets) - 1 < len(records):
            raise ValueError("Soft targets cover fewer records than the training set")
        soft = (np.load(directory / "ids.npy", mmap_mode="r"), np.load(directory / "logp.npy", mmap_mode="r"), offsets)
        for i, (example, record) in enumerate(zip(examples, records)):
            answer = sum(label != -100 for label in example["labels"])
            if offsets[i + 1] - offsets[i] != len(record["generated_ids"]):
                raise ValueError("Soft targets do not match the training records")
            example.update(record=i, prompt_len=len(example["labels"]) - answer,
                           soft_len=min(answer, len(record["generated_ids"])))
    order = list(range(len(examples)))
    random.Random(args.seed).shuffle(order)
    held = max(1, int(len(order) * args.val_size))
    validation = [examples[i] for i in order[:held]]
    train = [examples[i] for i in order[held:]]
    model.config.use_cache = False
    if args.full:
        # Adaptive attack: full fine-tune. fp32 master weights (bf16 updates of size lr * 1e-5 would
        # round away), bf16 autocast, Adafactor (factored second moments, so the optimizer state is
        # tiny) and gradient checkpointing: about 10 GB for the 1.2B student instead of ~20 GB with AdamW.
        model = model.float()
    else:
        model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.,
                                                 target_modules=TARGETS, task_type="CAUSAL_LM"))
    output = Path(args.output)
    training_args = TrainingArguments(
        output_dir=str(output / "checkpoints"), per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.accumulation, learning_rate=args.lr, num_train_epochs=args.epochs,
        lr_scheduler_type="cosine", warmup_ratio=0.1, bf16=True, logging_steps=10,
        save_steps=500, save_total_limit=2, eval_strategy="steps", eval_steps=500,
        # Eval batch 2: 8 x 1024 x 128k fp32 logits alone would be 4 GiB. (gradient_checkpointing
        # was meant to be on but sat inside this comment for the first students; leave it off for parity.)
        per_device_eval_batch_size=2,
        gradient_checkpointing=args.full, optim="adafactor" if args.full else "adamw_torch_fused",
        gradient_checkpointing_kwargs={"use_reentrant": False}, report_to=[], seed=args.seed,
        remove_unused_columns=False, dataloader_num_workers=0)
    trainer = (SoftTargetTrainer if soft else Trainer)(
        model=model, args=training_args, train_dataset=train, eval_dataset=validation,
        data_collator=lambda batch: collate(batch, pad_id, soft))
    checkpoints = sorted((output / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train(resume_from_checkpoint=str(checkpoints[-1]) if checkpoints else None)
    final_eval = trainer.evaluate()
    # A full fine-tune is saved as a whole bf16 model in the same directory name, so every
    # consumer takes it through the same --adapter option (see iwd.pilot.load_student).
    (model.to(torch.bfloat16) if args.full else model).save_pretrained(output / "adapter", safe_serialization=True)
    tokenizer.save_pretrained(output / "adapter")
    write_json(output / "report.json", {
        "kind": "raw_student_full_finetune" if args.full else
                "logprob_student_lora_distillation" if soft else "raw_student_lora_distillation",
        "optimizer": "adafactor" if args.full else "adamw_torch_fused",
        "soft_targets": args.soft_targets, "environment": environment(), "base_model": args.model,
        "base_revision": revision, "teacher_model": records[0]["model"], "teacher_revision": records[0]["revision"],
        "teacher_records": args.records, "train_examples": len(train), "validation_examples": len(validation),
        "lora": None if args.full else {"r": args.rank, "alpha": 2 * args.rank, "dropout": 0., "targets": TARGETS},
        "learning_rate": args.lr, "epochs": args.epochs, "batch_size": args.batch_size,
        "gradient_accumulation": args.accumulation, "cutoff": args.cutoff, "seed": args.seed,
        "template": "exact prompt_ids" if args.use_prompt_ids else "Human: {prompt}\\nAssistant:",
        "include_unwatermarked": args.include_unwatermarked, "train_metrics": result.metrics, "final_eval": final_eval,
        "log_history": trainer.state.log_history, **peak_memory()})
    print(json.dumps({"train": result.metrics, "eval": final_eval}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--cutoff", type=int, default=1024)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full", action="store_true", help="full fine-tune instead of LoRA (adaptive attack)")
    parser.add_argument("--soft-targets", help="teacher top-k log-probabilities (scripts/teacher_topk.py): logprob distillation")
    parser.add_argument("--include-unwatermarked", action="store_true",
                        help="train on records regardless of their watermark flag (CDG-KD reference and spoof students)")
    parser.add_argument("--use-prompt-ids", action="store_true",
                        help="use each record's exact prompt_ids instead of the Human/Assistant template "
                             "(the paraphrasing tier, whose prompts carry a system instruction)")
    run(parser.parse_args())
