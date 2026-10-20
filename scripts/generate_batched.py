"""Resumable batched watermarked (or unwatermarked) generation.

Each prompt's seed is `--seed` plus its position in the prompt file, so results
do not depend on batching or on where a run was resumed. Pending prompts are
batched by length to limit padding. The default policy is DITTO's teacher
decoding: temperature 0.6, top-k 50, top-p 0.9, 512 new tokens, and EOS
blocked until the prompt plus answer reaches 542 tokens.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import iwd  # noqa: F401  sets the local cache and offline mode before any Hugging Face import
import torch
from iwd.batched import generate_batch
from iwd.ditto import EWSBias
from iwd.pilot import load_model, load_student, prompt_ids, student_weights
from iwd.runtime import environment, peak_memory, write_json
from iwd.watermark import KGW, DecodeConfig

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--revision")
parser.add_argument("--prompts", default="artifacts/dolly_splits/train.jsonl")
parser.add_argument("--output", required=True)
parser.add_argument("--limit", type=int, required=True)
parser.add_argument("--batch-size", type=int, default=48)
parser.add_argument("--token-budget", type=int, default=40000,
                    help="cap on rows x (padded prompt + new tokens); 48 x ~830 fit in 16 GB")
parser.add_argument("--tokens", type=int, default=512)
parser.add_argument("--min-total-length", type=int, default=542)
parser.add_argument("--temperature", type=float, default=0.6)
parser.add_argument("--top-k", type=int, default=50)
parser.add_argument("--top-p", type=float, default=0.9)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--gamma", type=float, default=0.5, help="KGW green fraction (parameter study)")
parser.add_argument("--delta", type=float, default=3.0, help="KGW bias (parameter study)")
parser.add_argument("--no-watermark", action="store_true")
parser.add_argument("--prompt-format", choices=["raw", "chat"], default="raw")
parser.add_argument("--adapter", help="LoRA adapter directory of a distilled student")
parser.add_argument("--ews", help="DITTO extracted watermark signal (ews.json) to inject; implies --no-watermark")
parser.add_argument("--alpha", type=float, default=4.5, help="DITTO injection strength")
parser.add_argument("--static-cache", action="store_true", help="faster for long forced-length runs")
parser.add_argument("--entropy-threshold", type=float, help="adaptive attack: inject only where the generator's entropy >= this (nats)")
parser.add_argument("--ews-parts", choices=["both", "global", "local"], default="both")
parser.add_argument("--repetition-penalty", type=float,
                    help="adaptive attack on the learned detector: Hugging Face repetition penalty over generated tokens")
parser.add_argument("--no-repeat-ngram", type=int, help="adaptive attack: ban repeating any generated n-gram of this size")
args = parser.parse_args()
if args.ews:
    args.no_watermark = True
if args.limit < 1 or args.batch_size < 1:
    parser.error("limit and batch size must be positive")

# Windows can spill past VRAM into shared system memory and run very slowly;
# capping the allocator turns that into an explicit out-of-memory error.
torch.cuda.set_per_process_memory_fraction(0.92)
source = Path(args.prompts)
prompts = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()][:args.limit]
cfg = DecodeConfig(gamma=args.gamma, delta=args.delta, temperature=args.temperature, top_k=args.top_k,
                   top_p=args.top_p, max_new_tokens=args.tokens)
model, tokenizer, revision = load_model(args.model, args.revision, "bfloat16", attn_implementation="sdpa")
if args.adapter:
    # A distilled student: LoRA merged into the bf16 base, or a full fine-tune's weights.
    model = load_student(model, args.adapter)
wm = KGW(len(tokenizer), cfg, model.device, cache_size=1024)
bias = None
if args.ews:
    bias = EWSBias(json.loads(Path(args.ews).read_text()), args.alpha, model.device,
                   use_global=args.ews_parts != "local", use_local=args.ews_parts != "global", entropy_threshold=args.entropy_threshold,
                   vocab_size=wm.vocab_size)
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
manifest = {"model": args.model, "revision": revision, "decode": asdict(cfg), "seed": args.seed,
            "min_total_length": args.min_total_length, "watermarked": not args.no_watermark,
            "prompt_format": args.prompt_format, "dtype": "bfloat16", "attention": "sdpa",
            "prompt_file": str(source), "prompt_file_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
if args.adapter:
    weights = student_weights(args.adapter)
    manifest.update(adapter=args.adapter, adapter_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
if args.static_cache:
    manifest.update(cache="static")
if args.ews:
    manifest.update(ews=args.ews, ews_sha256=hashlib.sha256(Path(args.ews).read_bytes()).hexdigest(),
                    alpha=args.alpha, ews_parts=args.ews_parts)
    if args.entropy_threshold is not None:
        manifest.update(entropy_threshold=args.entropy_threshold)
# Added only when set, so earlier runs' manifests (and their resumption) are unchanged.
if args.repetition_penalty:
    manifest.update(repetition_penalty=args.repetition_penalty)
if args.no_repeat_ngram:
    manifest.update(no_repeat_ngram=args.no_repeat_ngram)
manifest_path = out / "manifest.json"
if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
    raise RuntimeError("Output directory contains a different generation configuration")
write_json(manifest_path, manifest)

record_path = out / "records.jsonl"
done = set()
if record_path.exists():
    # A truncated final line raises here instead of silently mixing data.
    done = {json.loads(line)["source_prompt_id"] for line in record_path.read_text(encoding="utf-8").splitlines()}
pending = [(index, p) for index, p in enumerate(prompts) if p["prompt_id"] not in done]
# Longest first, so an out-of-memory batch shows up at the start of a run.
lengths = {index: len(prompt_ids(tokenizer, p["prompt"], args.prompt_format)) for index, p in pending}
pending.sort(key=lambda item: -lengths[item[0]])
batches = []
for item in pending:
    # Rows are padded to the batch's first (longest) prompt.
    if batches and len(batches[-1]) < args.batch_size and \
            (len(batches[-1]) + 1) * (lengths[batches[-1][0][0]] + args.tokens) <= args.token_budget:
        batches[-1].append(item)
    else:
        batches.append([item])
print(json.dumps({"total": len(prompts), "done": len(done), "pending": len(pending), "batches": len(batches)}), flush=True)
torch.cuda.reset_peak_memory_stats()
completed = len(done)
with record_path.open("a", encoding="utf-8") as handle:
    for chunk in batches:
        records = generate_batch(model, tokenizer, wm, [p["prompt"] for _, p in chunk],
                                 [args.seed + index for index, _ in chunk], enabled=not args.no_watermark,
                                 prompt_format=args.prompt_format, min_total_length=args.min_total_length,
                                 logit_bias=bias, static_cache=args.static_cache,
                                 repetition_penalty=args.repetition_penalty, no_repeat_ngram=args.no_repeat_ngram)
        for (index, prompt), record in zip(chunk, records):
            record.update(model=args.model, revision=revision, decode=asdict(cfg),
                          source_prompt_id=prompt["prompt_id"], source_index=index)
            handle.write(json.dumps(record) + "\n")
        handle.flush()
        completed += len(chunk)
        print(json.dumps({"completed": completed, "of": len(prompts), "batch": len(chunk),
                          "tokens_per_second": round(records[0]["batch_tokens_per_second"], 1)}), flush=True)

records = [json.loads(line) for line in record_path.read_text(encoding="utf-8").splitlines()]
records.sort(key=lambda r: r["source_index"])
# Upstream DITTO extraction expects prompt/predict; exact token IDs remain canonical.
(out / "upstream.jsonl").write_text("".join(json.dumps({"prompt": r["prompt"], "predict": r["text"]}) + "\n"
                                            for r in records), encoding="utf-8")
write_json(out / "alpaca.json", [{"instruction": r["prompt"], "input": "", "output": r["text"]} for r in records])
write_json(out / "report.json", {"kind": "batched_generation", "model": args.model, "revision": revision,
           "examples": len(records), "tokens": sum(len(r["generated_ids"]) for r in records),
           "eos_stops": sum(r["stop_reason"] == "eos" for r in records),
           "mean_green_rate": sum(sum(r["online"]["green"]) for r in records) / sum(len(r["generated_ids"]) for r in records),
           "environment": environment(), **peak_memory(),
           "note": "Per-row min_total_length; Hugging Face applies min_length to the padded batch width"})
