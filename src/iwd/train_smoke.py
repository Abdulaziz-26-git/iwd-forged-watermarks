"""Small LoRA throughput/backward-pass check, not a trained attack reproduction."""
import argparse
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer
from peft import LoraConfig, get_peft_model
from .pilot import load_model
from .runtime import ROOT, Timer, environment, peak_memory, write_json


def run(args):
    torch.manual_seed(args.seed)
    records = [json.loads(line) for line in Path(args.records).read_text(encoding="utf-8").splitlines()]
    records = [r for r in records if r["watermarked"]]
    if not records:
        raise ValueError("No watermarked training examples")
    model_id = args.model or records[0]["model"]
    if len({(r["model"], r["revision"]) for r in records}) != 1:
        raise ValueError("Training records must come from one pinned teacher")
    source_model = records[0]["model"]
    model, tokenizer, revision = load_model(model_id, records[0]["revision"] if model_id == source_model else None, "bfloat16")
    source_tokenizer = AutoTokenizer.from_pretrained(source_model, revision=records[0]["revision"])
    if source_tokenizer.get_vocab() != tokenizer.get_vocab():
        raise ValueError("Teacher and student token-to-ID mappings differ")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.,
                                           target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    losses, durations, counts = [], [], []
    torch.cuda.reset_peak_memory_stats()
    for step in range(args.steps):
        record = records[step % len(records)]
        prompt, continuation = record["prompt_ids"], record["generated_ids"]
        ids = torch.tensor([prompt + continuation], device=model.device)
        labels = ids.clone()
        labels[:, :len(prompt)] = -100
        with Timer() as timer:
            output = model(ids, labels=labels, use_cache=False)
            loss = output.loss
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            if not all(torch.isfinite(p.grad).all() for p in trainable if p.grad is not None):
                raise RuntimeError("Nonfinite gradients")
            torch.nn.utils.clip_grad_norm_(trainable, 1.)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        durations.append(timer.seconds)
        counts.append(ids.numel())
        print(json.dumps({"step": step + 1, "loss": losses[-1], "seconds": timer.seconds}), flush=True)
    output_dir = Path(args.output)
    model.save_pretrained(output_dir / "adapter", safe_serialization=True)
    tokenizer.save_pretrained(output_dir / "adapter")
    model.eval()
    with torch.inference_mode():
        original_logits = model(ids, use_cache=False).logits[:, -1].float()
    # Create FP32 destinations before loading FP32 adapter weights. Creating a
    # fresh adapter on a BF16 base can otherwise round them during load.
    model.add_adapter("reload_check", LoraConfig.from_pretrained(output_dir / "adapter"))
    for name, parameter in model.named_parameters():
        if ".reload_check." in name:
            parameter.data = parameter.data.float()
    model.load_adapter(output_dir / "adapter", adapter_name="reload_check")
    model.set_adapter("reload_check")
    model.eval()
    with torch.inference_mode():
        reloaded_logits = model(ids, use_cache=False).logits[:, -1].float()
    reload_error = float((original_logits - reloaded_logits).abs().max())
    if not torch.allclose(original_logits, reloaded_logits, atol=1e-5, rtol=1e-5):
        raise RuntimeError(f"Saved adapter failed reload consistency check: max error {reload_error}")
    report = {"kind": "lora_backward_throughput_smoke_not_attack_training", "environment": environment(),
              "base_model": model_id, "base_revision": revision, "teacher_model": source_model,
              "teacher_revision": records[0]["revision"], "tokenizer_mapping_verified": True, "seed": args.seed,
              "examples": len(records), "steps": args.steps, "losses": losses,
              "input_tokens_per_step": counts,
              "seconds_per_step": durations,
              "estimated_9900_example_epoch_seconds_at_observed_lengths": 9900 * sum(durations[1:]) / len(durations[1:]) if args.steps > 1 else None,
              "epoch_estimate_caveat": "Extrapolation from a tiny pilot, not a measured full epoch; sequence lengths and LoRA configuration matter.",
              "trainable_parameters": sum(p.numel() for p in trainable),
              "total_seconds": sum(durations), "all_step_input_tokens_per_second": sum(counts) / sum(durations),
              "steady_state_input_tokens_per_second": sum(counts[1:]) / sum(durations[1:]) if args.steps > 1 else None,
              "optimizer": "AdamW", "learning_rate": 1e-4, "lora_r": 8, "lora_alpha": 16,
              "targets": ["q_proj", "v_proj"], "prompt_loss_masked": True,
              "adapter_reload_max_logit_error": reload_error,
              "gradient_checkpointing": True, **peak_memory()}
    write_json(output_dir / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True)
    parser.add_argument("--model")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "lora_smoke"))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    run(args)
