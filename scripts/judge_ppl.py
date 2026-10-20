"""Stronger, independent quality judge for the attack trade-off: perplexity of each
generated continuation under Qwen2.5-7B-Instruct (4-bit NF4), conditioned on the prompt
text. A different model family from the Llama generators, so it does not favour
Llama's own phrasing the way the 3B teacher perplexity in quality.py can.

Texts are decoded with the generator's tokenizer and re-tokenized for the judge;
the first --tokens generated tokens of each record are judged.
"""
import argparse
import json
from pathlib import Path
import iwd  # noqa: F401  sets the local cache and offline mode before any Hugging Face import
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from iwd.runtime import environment, peak_memory, write_json

parser = argparse.ArgumentParser()
parser.add_argument("--sets", nargs="+", required=True, help="name=records_dir pairs")
parser.add_argument("--judge", default="Qwen/Qwen2.5-7B-Instruct")
parser.add_argument("--generator", default="meta-llama/Llama-3.2-1B-Instruct", help="tokenizer of the records")
parser.add_argument("--limit", type=int, default=500)
parser.add_argument("--tokens", type=int, default=1000)
parser.add_argument("--batch-size", type=int, default=4)
parser.add_argument("--output", required=True)
args = parser.parse_args()

torch.cuda.set_per_process_memory_fraction(0.92)
source = AutoTokenizer.from_pretrained(args.generator)
tokenizer = AutoTokenizer.from_pretrained(args.judge)
model = AutoModelForCausalLM.from_pretrained(
    args.judge, device_map="cuda", attn_implementation="sdpa",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_compute_dtype=torch.bfloat16)).eval()


@torch.no_grad()
def nll(pairs):
    """Mean negative log-likelihood of each continuation given its prompt (right padding)."""
    rows = []
    for prompt, text in pairs:
        p = tokenizer.encode(prompt, add_special_tokens=False)
        c = tokenizer.encode(text, add_special_tokens=False)
        rows.append((p + c, len(p)))
    width = max(len(ids) for ids, _ in rows)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    ids = torch.tensor([r + [pad] * (width - len(r)) for r, _ in rows], device="cuda")
    mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r, _ in rows], device="cuda")
    # The full-vocabulary logits of a whole batch do not fit; project only each continuation.
    hidden = model.model(input_ids=ids, attention_mask=mask).last_hidden_state
    out = []
    for i, (r, start) in enumerate(rows):
        logits = model.lm_head(hidden[i, start - 1:len(r) - 1]).float()
        out.append(torch.nn.functional.cross_entropy(logits, ids[i, start:len(r)]).item())
    return out


report = {"judge": args.judge, "quantization": "nf4 4-bit, bf16 compute", "tokens": args.tokens, "sets": {}}
for name, directory in (s.split("=", 1) for s in args.sets):
    lines = (Path(directory) / "records.jsonl").read_text(encoding="utf-8").splitlines()[:args.limit]
    pairs = []
    for line in lines:
        r = json.loads(line)
        pairs.append((r["prompt"], source.decode(r["generated_ids"][:args.tokens], skip_special_tokens=True)))
    pairs.sort(key=lambda p: len(p[0]) + len(p[1]))
    values = []
    for i in range(0, len(pairs), args.batch_size):
        values += nll(pairs[i:i + args.batch_size])
    ppl = np.exp(values)
    report["sets"][name] = {"n": len(values), "judge_ppl_median": float(np.median(ppl)),
                            "judge_ppl_mean_log": float(np.exp(np.mean(values))),
                            "judge_ppl_iqr": [float(np.percentile(ppl, 25)), float(np.percentile(ppl, 75))]}
    print(json.dumps({name: report["sets"][name]}), flush=True)
    write_json(Path(args.output) / "report.json", report)
report.update(environment=environment(), **peak_memory())
write_json(Path(args.output) / "report.json", report)
