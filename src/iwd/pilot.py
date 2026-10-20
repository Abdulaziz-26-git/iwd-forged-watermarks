"""Small measured generation/scoring pilot; outputs preserve exact token IDs."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import HfApi
from .runtime import ROOT, Timer, environment, peak_memory, write_json
from .watermark import KGW, DecodeConfig, final_distribution, token_features
from .statistics import kgw_z

PROMPTS = [
    "Explain how a decision tree makes a prediction, with a concrete example.",
    "Describe an experiment comparing two sorting algorithms fairly.",
    "Write a short news report about a university opening a new library.",
    "Explain why training and test datasets should be kept separate.",
    "Describe how a city might measure the effect of adding a bus route.",
    "Explain what a confidence interval tells a researcher.",
    "Describe the steps of planning a community science exhibition.",
    "Explain the difference between correlation and causation with an example.",
]


def cached_revision(model_id):
    """The pinned commit of a downloaded model, read from the local cache.

Works offline and without a token, so gated models keep loading once fetched.
Falls back to asking the Hub only when the model was never downloaded.
"""
    ref = Path(os.environ["HF_HOME"]) / "hub" / ("models--" + model_id.replace("/", "--")) / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else HfApi().model_info(model_id).sha


def load_model(model_id, revision=None, dtype="bfloat16", device="cuda", attn_implementation="eager"):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this pilot; run doctor first")
    revision = revision or cached_revision(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=getattr(torch, dtype),
        attn_implementation=attn_implementation, use_safetensors=True).to(device).eval()
    if model.get_output_embeddings().weight.shape[0] != len(tokenizer):
        # Qwen has padded output embeddings. Watermarking requires an explicit
        # vocabulary policy; mask inaccessible IDs and watermark len(tokenizer).
        if model.get_output_embeddings().weight.shape[0] < len(tokenizer):
            raise ValueError("Tokenizer exceeds output vocabulary")
    return model, tokenizer, revision


def student_weights(adapter):
    """The weights file of a distilled student directory (LoRA adapter or full fine-tune)."""
    path = Path(adapter)
    return path / ("adapter_model.safetensors" if (path / "adapter_config.json").exists() else "model.safetensors")


def load_student(model, adapter):
    """Turn the pinned base model into the distilled student: merge a LoRA adapter for speed,
    or load the weights of a full fine-tune (train_student --full) into it."""
    if (Path(adapter) / "adapter_config.json").exists():
        from peft import PeftModel
        return PeftModel.from_pretrained(model, adapter).merge_and_unload().eval()
    from safetensors.torch import load_file
    missing, unexpected = model.load_state_dict(load_file(student_weights(adapter), device=str(model.device)), strict=False)
    if unexpected or any(name != "lm_head.weight" for name in missing):
        raise ValueError(f"Student weights do not match the base model: {missing[:3]} {unexpected[:3]}")
    model.tie_weights()
    return model.eval()


def prompt_ids(tokenizer, prompt, prompt_format="chat"):
    if prompt_format == "raw":
        return tokenizer.encode(prompt, add_special_tokens=True)
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True)


def eos_tokens(model, tokenizer):
    ids = model.generation_config.eos_token_id
    if ids is None:
        ids = tokenizer.eos_token_id
    return [ids] if isinstance(ids, int) else list(ids or [])


@torch.inference_mode()
def generate(model, tokenizer, watermark, prompt, seed, enabled=True, prompt_format="chat"):
    cfg = watermark.config
    ids = prompt_ids(tokenizer, prompt, prompt_format)
    tokens = torch.tensor([ids], device=watermark.device)
    rng = torch.Generator(device=watermark.device).manual_seed(seed)
    eos = eos_tokens(model, tokenizer)
    generated, trace = [], []
    past = None
    with Timer() as timer:
        for step in range(cfg.max_new_tokens):
            output = model(input_ids=tokens if past is None else tokens[:, -1:],
                           past_key_values=past, use_cache=True,
                           attention_mask=torch.ones_like(tokens))
            past = output.past_key_values
            logits = output.logits[0, -1, :watermark.vocab_size]
            green = watermark.green_mask(int(tokens[0, -1]))
            probs = final_distribution(logits, green, cfg, step, eos, enabled)
            sampled = int(torch.multinomial(probs, 1, generator=rng))
            trace.append(token_features(logits, probs, green, sampled))
            generated.append(sampled)
            tokens = torch.cat([tokens, torch.tensor([[sampled]], device=tokens.device)], dim=1)
            if sampled in eos:
                break
    return {"prompt": prompt, "prompt_format": prompt_format, "prompt_ids": ids, "generated_ids": generated,
            "prompt_id": hashlib.sha256(prompt.encode()).hexdigest(),
            "seed": seed, "watermarked": enabled, "online_features": trace,
            "text": tokenizer.decode(generated, skip_special_tokens=True),
            "stop_reason": "eos" if generated[-1] in eos else "max_new_tokens",
            "generation_seconds": timer.seconds,
            "tokens_per_second": len(generated) / timer.seconds}


@torch.inference_mode()
def score(model, tokenizer, watermark, record, enabled=True):
    """Teacher-forced scoring of saved token IDs, never decoded/re-tokenized text."""
    prompt = record["prompt_ids"]
    generated = record["generated_ids"]
    all_ids = prompt + generated
    features = []
    with Timer() as timer:
        output = model(torch.tensor([all_ids[:-1]], device=watermark.device), use_cache=False)
        for step, token in enumerate(generated):
            position = len(prompt) - 1 + step
            logits = output.logits[0, position, :watermark.vocab_size]
            green = watermark.green_mask(all_ids[position])
            probs = final_distribution(logits, green, watermark.config, step,
                                       eos_tokens(model, tokenizer), enabled)
            features.append(token_features(logits, probs, green, token))
    return features, timer.seconds


@torch.inference_mode()
def replay_cached(model, tokenizer, watermark, record, enabled=True):
    """Independent replay with saved observations and original cache schedule.

This isolates decoding/hash correctness from the floating-point differences
between incremental attention and a parallel teacher-forced matrix multiply.
"""
    tokens = torch.tensor([record["prompt_ids"]], device=watermark.device)
    features, past = [], None
    for step, observed in enumerate(record["generated_ids"]):
        output = model(input_ids=tokens if past is None else tokens[:, -1:],
                       past_key_values=past, use_cache=True, attention_mask=torch.ones_like(tokens))
        past = output.past_key_values
        logits = output.logits[0, -1, :watermark.vocab_size]
        green = watermark.green_mask(int(tokens[0, -1]))
        probabilities = final_distribution(logits, green, watermark.config, step,
                                           eos_tokens(model, tokenizer), enabled)
        features.append(token_features(logits, probabilities, green, observed))
        tokens = torch.cat([tokens, torch.tensor([[observed]], device=tokens.device)], dim=1)
    return features


def run(args):
    cfg = DecodeConfig(temperature=args.temperature, top_p=args.top_p,
                       max_new_tokens=args.tokens, min_new_tokens=args.min_tokens)
    model, tokenizer, revision = load_model(args.model, args.revision, args.dtype)
    wm = KGW(len(tokenizer), cfg, model.device)
    # Exclude model load and one warmup from measured steady-state inference.
    generate(model, tokenizer, KGW(len(tokenizer), DecodeConfig(max_new_tokens=2), model.device), PROMPTS[0], 0)
    torch.cuda.reset_peak_memory_stats()
    records = []
    for index, prompt in enumerate(PROMPTS[:args.samples]):
        for enabled in (True, False):
            record = generate(model, tokenizer, wm, prompt, 1000 + index, enabled)
            # For consistency compare scoring under the actual sampling process.
            offline, seconds = score(model, tokenizer, wm, record, enabled)
            record["scoring_seconds"] = seconds
            record["offline_features"] = offline
            record["max_g_error"] = max(abs(a["g"] - b["g"]) for a, b in zip(record["online_features"], offline))
            record["green_match"] = all(a["green"] == b["green"] for a, b in zip(record["online_features"], offline))
            with Timer() as replay_timer:
                replay = replay_cached(model, tokenizer, wm, record, enabled)
            record["cached_scoring_seconds"] = replay_timer.seconds
            record["cached_replay_max_g_error"] = max(abs(a["g"] - b["g"]) for a, b in zip(record["online_features"], replay))
            # The detector always assumes watermarked teacher generation, even
            # for unwatermarked diagnostic outputs.
            detector_features = replay if enabled else replay_cached(model, tokenizer, wm, record, True)
            record["detector_scoring_method"] = "cached_replay"
            record["detector_features"] = detector_features
            record["kgw_z"] = kgw_z(detector_features, cfg.gamma)
            record["model"] = args.model
            record["revision"] = revision
            record["decode"] = asdict(cfg)
            records.append(record)
            print(json.dumps({k: record[k] for k in ["seed", "watermarked", "tokens_per_second", "max_g_error", "kgw_z"]}), flush=True)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    total_tokens = sum(len(r["generated_ids"]) for r in records)
    # FP32 cached vs full-sequence attention differs by rounding (~1.2e-5 in
    # initial pilot). Exact same-schedule replay is checked independently below.
    # BF16 full-pass drift is diagnostic: it is not cleared for scientific use.
    tolerance = 5e-5 if args.dtype == "float32" else 0.02
    report = {"kind": "generation_scoring_pilot_not_efficacy_evaluation", "environment": environment(),
              "model": args.model, "revision": revision, "dtype": args.dtype,
              "vocab_policy": "len(tokenizer); padded output dimensions excluded before sampling",
              "decode": asdict(cfg), "samples": len(records), "generated_tokens": total_tokens,
              "aggregate_tokens_per_second": total_tokens / sum(r["generation_seconds"] for r in records),
              "scoring_tokens_per_second": total_tokens / sum(r["scoring_seconds"] for r in records),
              "cached_scoring_tokens_per_second": total_tokens / sum(r["cached_scoring_seconds"] for r in records),
              "max_g_error": max(r["max_g_error"] for r in records),
              "cached_replay_max_g_error": max(r["cached_replay_max_g_error"] for r in records),
              "full_pass_scoring_status": "validated_with_fp32_tolerance" if args.dtype == "float32" else "bf16_drift_requires_assessment_before_scientific_use",
              "g_tolerance": tolerance, "green_match": all(r["green_match"] for r in records),
              "stops": [r["stop_reason"] for r in records], **peak_memory()}
    report["full_pass_consistency_passed"] = report["green_match"] and report["max_g_error"] <= tolerance
    report["detector_scoring_method"] = "cached_replay"
    report["consistency_passed"] = report["green_match"] and report["cached_replay_max_g_error"] <= 1e-7
    write_json(output_dir / "report.json", report)
    print(json.dumps(report, indent=2))
    if not report["consistency_passed"]:
        raise RuntimeError("Generation/scoring consistency failed; see saved report")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--revision")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--samples", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--min-tokens", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "smoke"))
    run(parser.parse_args())
