"""DualGuard (Li et al., ACL 2026 Findings), ported for batched generation and IWD.

Faithful to third_party/dualguard/dualguard.py with the settings of its README
(delta = 0.1, alpha = 1.7, prefix_length = 12, watermark_prefix = 1,
scale_dimension = 300, cbert embeddings, the released model_cbert.pth):

* bias: the previous generated token is decoded and embedded with
  compositional-bert-large (CLS, max_length 4); the transform model maps it to a
  positive and a negative 300-d head; tanh(1e3 (v - mean v)) is spread over the
  vocabulary by a secret random map; logits become logits * (1 + delta * bias).
  At the first step the context is the empty string, as in the original.
* head: every 12 generated tokens the full generated context is embedded and
  the negative head is used if 1 - cos(pos, neg) >= alpha.
* detection: the mean bias value of the observed tokens.

Because watermark_prefix = 1, the bias for a previous token never changes, so
it is precomputed once for the whole vocabulary (plus the empty context) and
saved; generation and scoring read the same table. Decoding pipeline, as for KGW
and SynthID: bias -> temperature -> EOS suppression -> top-k -> top-p -> softmax.

IWD features per token: green = s(x_t), the observed bias value in [-1, 1];
g = E_q[s] and var = Var_q[s] under the provider's exact distribution.
"""
import hashlib
import random
from pathlib import Path
import torch
from transformers import AutoModel, AutoTokenizer, StaticCache
from .batched import final_distribution_batch
from .pilot import eos_tokens, prompt_ids
from .runtime import ROOT, Timer

EMBEDDER = "perceptiveshawty/compositional-bert-large-uncased"
TRANSFORM = ROOT / "third_party" / "dualguard" / "model" / "model_cbert.pth"
FEATURES = ("green", "g", "residual", "var", "entropy", "teacher_logp", "head")


class TransformModel(torch.nn.Module):
    """Architecture of third_party/dualguard/model.py (4 layers, 1024 -> 500 -> 300)."""

    def __init__(self, input_dim=1024, hidden_dim=500, output_dim=300, num_layers=4):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Linear(input_dim, hidden_dim)] +
                                          [_Residual(hidden_dim) for _ in range(num_layers - 2)])
        self.pos_layer = torch.nn.Linear(hidden_dim, output_dim)
        self.neg_layer = torch.nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.pos_layer(x), self.neg_layer(x)


class _Residual(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = torch.nn.Linear(dim, dim)

    def forward(self, x):
        return torch.relu(self.fc(x)) + x


def scale(v):
    return torch.tanh(1e3 * (v - v.mean(-1, keepdim=True)))


class DualGuard:
    def __init__(self, tokenizer, device, table_path, delta=0.1, alpha=1.7, prefix_length=12, mapping_seed=42,
                 scale_dimension=300):
        self.device = torch.device(device)
        self.tokenizer = tokenizer
        self.delta, self.alpha, self.prefix_length = delta, alpha, prefix_length
        self.vocab = len(tokenizer)
        rng = random.Random(mapping_seed)
        self.mapping = torch.tensor([rng.randint(0, scale_dimension - 1) for _ in range(self.vocab)], device=self.device)
        from .pilot import cached_revision
        self.embed_tokenizer = AutoTokenizer.from_pretrained(EMBEDDER, revision=cached_revision(EMBEDDER))
        self.embedder = AutoModel.from_pretrained(EMBEDDER, revision=cached_revision(EMBEDDER)).to(self.device).eval()
        self.transform = TransformModel().to(self.device).eval()
        self.transform.load_state_dict(torch.load(TRANSFORM, map_location=self.device))
        table_path = Path(table_path)
        if not table_path.exists():
            self._build_table(table_path)
        table = torch.load(table_path, map_location=self.device)
        self.table = table["scaled"].float()      # [2, V + 1, 300]: head 0 = positive, 1 = negative; row V = ""

    @torch.inference_mode()
    def _embed_short(self, texts):
        enc = self.embed_tokenizer(texts, padding="max_length", truncation=True, max_length=4,
                                   return_tensors="pt").to(self.device)
        return self.embedder(**enc)[0][:, 0, :]

    @torch.inference_mode()
    def _build_table(self, path):
        texts = [self.tokenizer.decode([v], skip_special_tokens=True) for v in range(self.vocab)] + [""]
        pos, neg = [], []
        for i in range(0, len(texts), 1024):
            p, n = self.transform(self._embed_short(texts[i:i + 1024]))
            pos.append(scale(p))
            neg.append(scale(n))
        scaled = torch.stack([torch.cat(pos), torch.cat(neg)])
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"scaled": scaled.half().cpu(), "embedder": EMBEDDER, "transform": str(TRANSFORM)}, path)

    @torch.inference_mode()
    def heads(self, generated_lists):
        """Negative head (1) if 1 - cos(pos, neg) >= alpha for the decoded context, else positive (0)."""
        texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in generated_lists]
        enc = self.embed_tokenizer(texts, padding=True, truncation=True, max_length=512,
                                   return_tensors="pt").to(self.device)
        pos, neg = self.transform(self.embedder(**enc)[0][:, 0, :])
        diff = 1 - torch.nn.functional.cosine_similarity(pos, neg, dim=-1)
        return (diff >= self.alpha).long()

    def bias(self, previous_index, head):
        """previous_index [B] (vocab id, or V for the empty context), head [B] -> bias [B, V]."""
        return self.table[head, previous_index][:, self.mapping]


def distribution(logits, bias, delta, cfg, suppress, eos, enabled=True):
    scores = logits.float() * (1 + delta * bias) if enabled else logits.float()
    return final_distribution_batch(scores, torch.zeros_like(scores, dtype=torch.bool), cfg, suppress, eos,
                                    watermark=False)


def features(raw_logits, probs, bias, observed, head):
    logp = raw_logits.float().log_softmax(-1)
    entropy = -(logp.exp() * logp).sum(-1)
    expected = (probs * bias).sum(-1)
    variance = (probs * bias ** 2).sum(-1) - expected ** 2
    observed_s = bias.gather(1, observed[:, None]).squeeze(1)
    return {"green": observed_s, "g": expected, "residual": observed_s - expected, "var": variance.clamp_min(0),
            "entropy": entropy, "teacher_logp": logp.gather(1, observed[:, None]).squeeze(1), "head": head.float()}


@torch.inference_mode()
def generate_batch(model, tokenizer, dualguard, cfg, prompts, seeds, enabled=True, prompt_format="raw",
                   min_total_length=0):
    device = dualguard.device
    eos = eos_tokens(model, tokenizer)
    vocab = dualguard.vocab
    ids = [prompt_ids(tokenizer, p, prompt_format) for p in prompts]
    width = max(map(len, ids))
    tokens = torch.zeros((len(ids), width), dtype=torch.long, device=device)
    mask = torch.zeros_like(tokens)
    for row, prompt in enumerate(ids):
        tokens[row, width - len(prompt):] = torch.tensor(prompt, device=device)
        mask[row, width - len(prompt):] = 1
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    blocked = [max(cfg.min_new_tokens, min_total_length - len(p)) for p in ids]
    rngs = [torch.Generator(device=device).manual_seed(s) for s in seeds]
    generated = [[] for _ in ids]
    columns = [{name: [] for name in FEATURES} for _ in ids]
    head = torch.zeros(len(ids), dtype=torch.long, device=device)
    active = list(range(len(ids)))
    with Timer() as timer:
        cache = StaticCache(config=model.config, max_batch_size=len(ids), max_cache_len=width + cfg.max_new_tokens,
                            device=device, dtype=model.dtype)
        mask = torch.cat([mask, torch.zeros((len(ids), cfg.max_new_tokens), dtype=mask.dtype, device=device)], 1)
        output = model(input_ids=tokens, attention_mask=mask[:, :width], position_ids=positions,
                       past_key_values=cache, use_cache=True, logits_to_keep=1,
                       cache_position=torch.arange(width, device=device))
        positions = positions[:, -1]
        for step in range(cfg.max_new_tokens):
            index = torch.tensor(active, device=device)
            logits = output.logits[:, -1, :vocab][index] if len(active) < len(ids) else output.logits[:, -1, :vocab]
            if step % dualguard.prefix_length == 0:
                head[index] = dualguard.heads([generated[r] for r in active])
            previous = torch.tensor([generated[r][-1] if generated[r] else vocab for r in active], device=device)
            b = dualguard.bias(previous, head[index])
            suppress = torch.tensor([step < blocked[r] for r in active], device=device)
            probs = distribution(logits, b, dualguard.delta, cfg, suppress, eos, enabled)
            sampled = torch.cat([torch.multinomial(probs[j], 1, generator=rngs[r]) for j, r in enumerate(active)])
            feats = {k: v.tolist() for k, v in features(logits, probs, b, sampled, head[index]).items()}
            sampled_list = sampled.tolist()
            for j, r in enumerate(active):
                generated[r].append(sampled_list[j])
                for name in FEATURES:
                    columns[r][name].append(feats[name][j])
            keep = [j for j, t in enumerate(sampled_list) if t not in eos]
            if not keep or step == cfg.max_new_tokens - 1:
                break
            if len(keep) < len(active):
                sampled = sampled[torch.tensor(keep, device=device)]
                active = [active[j] for j in keep]
            feed = torch.full((len(ids),), eos[0] if eos else 0, dtype=torch.long, device=device)
            feed[torch.tensor(active, device=device)] = sampled
            mask[:, width + step] = 1
            positions = positions + 1
            output = model(input_ids=feed[:, None], attention_mask=mask[:, :width + step + 1],
                           position_ids=positions[:, None], past_key_values=cache, use_cache=True,
                           cache_position=torch.tensor([width + step], device=device))
    total = sum(map(len, generated))
    return [{"prompt": prompt, "prompt_format": prompt_format, "prompt_ids": ids[row], "generated_ids": generated[row],
             "prompt_id": hashlib.sha256(prompt.encode()).hexdigest(), "seed": seeds[row], "watermarked": enabled,
             "watermark": "dualguard", "min_new_tokens": blocked[row], "online": columns[row],
             "text": tokenizer.decode(generated[row], skip_special_tokens=True),
             "stop_reason": "eos" if generated[row][-1] in eos else "max_new_tokens",
             "batch_size": len(ids), "batch_seconds": timer.seconds, "batch_tokens_per_second": total / timer.seconds}
            for row, prompt in enumerate(prompts)]


@torch.inference_mode()
def score_batch(model, tokenizer, dualguard, cfg, records, enabled=True, chunk=256):
    """Teacher-forced DualGuard IWD features; heads are recomputed from the text exactly as in generation.

    Positions are independent once the hidden states and heads are known, so each
    record is processed `chunk` positions at a time: a 1000-token record otherwise
    holds several [steps, vocab] float32 tensors at once, which ran out of memory
    beside the 3B teacher and the BERT embedder."""
    device = dualguard.device
    eos = eos_tokens(model, tokenizer)
    vocab = dualguard.vocab
    sequences = [r["prompt_ids"] + r["generated_ids"] for r in records]
    width = max(map(len, sequences)) - 1
    tokens = torch.zeros((len(sequences), width), dtype=torch.long, device=device)
    mask = torch.zeros_like(tokens)
    for row, sequence in enumerate(sequences):
        tokens[row, :len(sequence) - 1] = torch.tensor(sequence[:-1], device=device)
        mask[row, :len(sequence) - 1] = 1
    results = []
    with Timer() as timer:
        hidden = model.get_decoder()(input_ids=tokens, attention_mask=mask).last_hidden_state
        head_layer = model.get_output_embeddings()
        for row, record in enumerate(records):
            gen = record["generated_ids"]
            steps = len(gen)
            start = len(record["prompt_ids"]) - 1
            checkpoints = list(range(0, steps, dualguard.prefix_length))
            flags = torch.cat([dualguard.heads([gen[:c] for c in checkpoints[i:i + 32]])
                               for i in range(0, len(checkpoints), 32)])
            head = flags.repeat_interleave(dualguard.prefix_length)[:steps]
            previous = torch.tensor([vocab] + gen[:-1], device=device)
            suppress = torch.arange(steps, device=device) < record.get("min_new_tokens", 0)
            observed = torch.tensor(gen, device=device)
            columns = {}
            for lo in range(0, steps, chunk):
                hi = min(lo + chunk, steps)
                logits = head_layer(hidden[row, start + lo:start + hi])[:, :vocab]
                b = dualguard.bias(previous[lo:hi], head[lo:hi])
                probs = distribution(logits, b, dualguard.delta, cfg, suppress[lo:hi], eos, enabled)
                for k, v in features(logits, probs, b, observed[lo:hi], head[lo:hi]).items():
                    columns.setdefault(k, []).extend(v.tolist())
                del logits, b, probs
            results.append(columns)
    return results, timer.seconds
