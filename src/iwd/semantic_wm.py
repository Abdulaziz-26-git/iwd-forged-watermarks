"""The contrastive (semantic) watermark of An et al. (COLM 2025), Baseline 4, ported.

Faithful to third_party/contrastive_watermark/watermarking/ (watermark_end2end.py,
generation_1step_end2end.py, utils.py, models_cl.py) with the defaults of its
generation script:

* setting: the watermarked model *paraphrases* a source text (system prompt
  SYS_PROMPT, chat template); the green list is a property of the source text.
* green list: the source text is embedded by the contrastively trained
  RoBERTa (Shiyu-Lab/roberta-base-watermark-embed: CLS -> dense -> 768->384 map);
  the 384 signs are spread over the vocabulary by random.seed(66) mapping.
* bias: logits * (1 + delta * green), delta_0 = 0.2 while at most 20 tokens have
  been generated, afterwards delta = 0.5 only where GPT-2-large's next-token
  entropy on the generated text is >= alpha = 2.0.
* decoding: no temperature, top-p 0.9, no top-k, 200-300 new tokens.
* detection: the candidate text is embedded itself; score = fraction of green
  tokens among the first 21 tokens and every later token whose GPT-2-large
  entropy is >= alpha.

IWD features use the green list the provider actually sampled with (from the
source text in the prompt): g_t = sum_v q(v) green(v), y_t = green(x_t).
"""
import hashlib
import random
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, RobertaForSequenceClassification, StaticCache
from transformers.models.roberta.modeling_roberta import RobertaClassificationHead
from .batched import final_distribution_batch
from .pilot import cached_revision, eos_tokens
from .runtime import Timer

EMBEDDER = "Shiyu-Lab/roberta-base-watermark-embed"
EMBEDDER_REVISION = "8c38f91556cd1d82747a552fb5a06d024d147b95"
MEASURE = "openai-community/gpt2-large"
SYS_PROMPT = '''Paraphrase the following text while preserving its original meaning. Ensure that the output meets the following criteria:

1. **Preserves Meaning** â€“ The paraphrase should convey the same core idea without omitting or distorting information.
2. **Fluency and Grammar** â€“ The paraphrase must be natural, grammatically correct, and well-structured.
3. **Appropriate Length** â€“ Maintain a similar length unless a slight adjustment improves clarity.
4. **Consistency with Context** â€“ Retain the original tone and formality (e.g., academic, casual, professional).
5. **Minimal Redundancy** â€“ Avoid unnecessary repetition while keeping essential details.
6. **Retains Nuances** â€“ Preserve connotations, implied meanings, and idiomatic expressions where appropriate.

Just provide the paraphrased version of the text, without any introductory or concluding phrases.
'''
FEATURES = ("green", "g", "residual", "entropy", "teacher_logp", "gated", "measure_entropy")


class _Head(RobertaClassificationHead):
    """models_cl.RobertaClassificationHeadForEmbedding: CLS -> dropout -> dense."""

    def forward(self, features, **kwargs):
        return self.dense(self.dropout(features[:, 0, :]))


class _Residual(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Linear(dim, dim)

    def forward(self, x):
        return torch.relu(self.fc(x)) + x


class _SemanticModel(nn.Module):
    def __init__(self, num_layers=2, input_dim=768, hidden_dim=512, output_dim=384):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(input_dim, hidden_dim)] + [_Residual(hidden_dim) for _ in range(num_layers)]
                                    + [nn.Linear(hidden_dim, output_dim)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class RobertaForCL(RobertaForSequenceClassification):
    """Inference-only re-declaration of models_cl.RobertaForCL (sent_emb path)."""
    _keys_to_ignore_on_load_missing = [r"position_ids"]

    def __init__(self, config):
        super().__init__(config)
        self.classifier = _Head(config)
        self.map = _SemanticModel(input_dim=768)
        self.post_init()

    def embed(self, **inputs):
        hidden = self.roberta(**inputs, return_dict=True).last_hidden_state
        return self.map(self.classifier(hidden))


class SemanticWatermark:
    def __init__(self, vocab_size, device, delta_0=0.2, delta=0.5, alpha=2.0, measure_threshold=20, seed=66):
        self.device = torch.device(device)
        self.delta_0, self.delta, self.alpha, self.measure_threshold = delta_0, delta, alpha, measure_threshold
        rng = random.Random(seed)
        self.mapping = torch.tensor([rng.randint(0, 383) for _ in range(vocab_size)], device=self.device)
        self.embed_tokenizer = AutoTokenizer.from_pretrained(EMBEDDER, revision=EMBEDDER_REVISION)
        self.embedder = RobertaForCL.from_pretrained(EMBEDDER, revision=EMBEDDER_REVISION).to(self.device).eval()
        self.measure_tokenizer = AutoTokenizer.from_pretrained(MEASURE, revision=cached_revision(MEASURE))
        self.measure_tokenizer.pad_token = self.measure_tokenizer.eos_token
        self.measure = AutoModelForCausalLM.from_pretrained(MEASURE, revision=cached_revision(MEASURE)).to(self.device).eval()

    @torch.inference_mode()
    def green_lists(self, texts):
        """[B, V] bool: the vocabulary positions whose mapped embedding sign is positive."""
        enc = self.embed_tokenizer(texts, return_tensors="pt", truncation=True, max_length=512, padding=True).to(self.device)
        signs = self.embedder.embed(**enc) > 0
        return signs[:, self.mapping]

    @torch.inference_mode()
    def measure_entropy(self, texts, chunk=32):
        """Next-token entropy of GPT-2-large after each text (empty text -> +inf, i.e. always gated in).

        Batched with left padding; explicit position ids keep each row identical to
        the original unbatched call, and only the last position goes through the head."""
        out = torch.full((len(texts),), float("inf"), device=self.device)
        idx = [i for i, t in enumerate(texts) if t]
        self.measure_tokenizer.padding_side = "left"
        for start in range(0, len(idx), chunk):
            part = idx[start:start + chunk]
            enc = self.measure_tokenizer([texts[i] for i in part], return_tensors="pt", padding=True, truncation=True,
                                         max_length=1024, add_special_tokens=False).to(self.device)
            positions = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
            hidden = self.measure.transformer(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                              position_ids=positions).last_hidden_state[:, -1]
            p = self.measure.lm_head(hidden).float().softmax(-1)
            out[torch.tensor(part, device=self.device)] = -(p * torch.log(p.clamp_min(1e-30))).sum(-1)
        return out

    def step_delta(self, generated_count, entropy):
        """delta for each row: delta_0 early, delta (or 0) afterwards, as in _watermarking."""
        early = torch.tensor([n <= self.measure_threshold for n in generated_count], device=self.device)
        late = torch.where(entropy >= self.alpha, torch.tensor(self.delta, device=self.device), torch.tensor(0.0, device=self.device))
        return torch.where(early, torch.tensor(self.delta_0, device=self.device), late)


def paraphrase_prompt_ids(tokenizer, source_text):
    messages = [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": source_text}]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)


def distribution(logits, green, delta, cfg, suppress, eos, enabled=True):
    scores = logits.float() * (1 + delta[:, None] * green.float()) if enabled else logits.float()
    return final_distribution_batch(scores, torch.zeros_like(scores, dtype=torch.bool), cfg, suppress, eos, watermark=False)


@torch.inference_mode()
def generate_batch(model, tokenizer, wm, cfg, sources, seeds, enabled=True, min_new_tokens=200, logit_bias=None):
    """Batched paraphrase generation with the semantic watermark (or with a DITTO bias and no watermark)."""
    device = wm.device
    eos = eos_tokens(model, tokenizer)
    vocab = len(tokenizer)
    ids = [paraphrase_prompt_ids(tokenizer, s) for s in sources]
    green = wm.green_lists(sources)[:, :vocab]
    width = max(map(len, ids))
    tokens = torch.zeros((len(ids), width), dtype=torch.long, device=device)
    mask = torch.zeros_like(tokens)
    for row, prompt in enumerate(ids):
        tokens[row, width - len(prompt):] = torch.tensor(prompt, device=device)
        mask[row, width - len(prompt):] = 1
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    rngs = [torch.Generator(device=device).manual_seed(s) for s in seeds]
    generated = [[] for _ in ids]
    columns = [{name: [] for name in FEATURES} for _ in ids]
    active = list(range(len(ids)))
    previous = tokens[:, -1]
    with Timer() as timer:
        cache = StaticCache(config=model.config, max_batch_size=len(ids), max_cache_len=width + cfg.max_new_tokens,
                            device=device, dtype=model.dtype)
        mask = torch.cat([mask, torch.zeros((len(ids), cfg.max_new_tokens), dtype=mask.dtype, device=device)], 1)
        output = model(input_ids=tokens, attention_mask=mask[:, :width], position_ids=positions, past_key_values=cache,
                       use_cache=True, logits_to_keep=1, cache_position=torch.arange(width, device=device))
        positions = positions[:, -1]
        for step in range(cfg.max_new_tokens):
            index = torch.tensor(active, device=device)
            logits = output.logits[:, -1, :vocab][index] if len(active) < len(ids) else output.logits[:, -1, :vocab]
            if logit_bias is not None:
                logits = logits.float() + logit_bias(previous.tolist(), logits)
            counts = [len(generated[r]) for r in active]
            need = [j for j, n in enumerate(counts) if n > wm.measure_threshold]
            ent = torch.full((len(active),), float("inf"), device=device)
            if need:
                ent[torch.tensor(need, device=device)] = wm.measure_entropy(
                    [tokenizer.decode(generated[active[j]]) for j in need])
            delta = wm.step_delta(counts, ent)
            suppress = torch.tensor([step < min_new_tokens for _ in active], device=device)
            probs = distribution(logits, green[index], delta, cfg, suppress, eos, enabled)
            sampled = torch.cat([torch.multinomial(probs[j], 1, generator=rngs[r]) for j, r in enumerate(active)])
            raw_logp = logits.float().log_softmax(-1)
            g_rows = green[index]
            feats = {"green": g_rows.gather(1, sampled[:, None]).squeeze(1).float(),
                     "g": (probs * g_rows.float()).sum(-1),
                     "entropy": -(raw_logp.exp() * raw_logp).sum(-1),
                     "teacher_logp": raw_logp.gather(1, sampled[:, None]).squeeze(1),
                     "gated": (delta > 0).float(), "measure_entropy": ent.clamp(max=1e9)}
            feats["residual"] = feats["green"] - feats["g"]
            feats = {k: v.tolist() for k, v in feats.items()}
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
            previous = sampled
    total = sum(map(len, generated))
    return [{"prompt": sources[row], "prompt_format": "paraphrase_chat", "prompt_ids": ids[row],
             "generated_ids": generated[row], "prompt_id": hashlib.sha256(sources[row].encode()).hexdigest(),
             "seed": seeds[row], "watermarked": enabled, "watermark": "contrastive", "min_new_tokens": min_new_tokens,
             "online": columns[row], "text": tokenizer.decode(generated[row], skip_special_tokens=True),
             "stop_reason": "eos" if generated[row][-1] in eos else "max_new_tokens",
             "batch_size": len(ids), "batch_seconds": timer.seconds, "batch_tokens_per_second": total / timer.seconds}
            for row in range(len(ids))]


@torch.inference_mode()
def detect(tokenizer, wm, records):
    """The scheme's own detector: candidate embedding, gated green fraction, as a z-score."""
    out = []
    for r in records:
        gen = r["generated_ids"]
        text = tokenizer.decode(gen, skip_special_tokens=True)
        green = wm.green_lists([text])[0, :len(tokenizer)]
        counted = list(range(min(len(gen), wm.measure_threshold + 1)))
        later = list(range(wm.measure_threshold + 1, len(gen)))
        if later:
            ent = wm.measure_entropy([tokenizer.decode(gen[:i]) for i in later])
            counted += [i for i, e in zip(later, ent.tolist()) if e >= wm.alpha]
        y = green[torch.tensor([gen[i] for i in counted], device=wm.device)].float()
        n = len(counted)
        out.append({"score": float(y.mean()), "z": float((y.sum() - 0.5 * n) / (0.25 * n) ** 0.5) if n else float("-inf"),
                    "counted": n})
    return out
