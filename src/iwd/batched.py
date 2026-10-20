"""Batched KGW generation and teacher-forced scoring.

Every row keeps its own sampling RNG, EOS policy and exact token IDs, so a
prompt's output does not depend on the other prompts in its batch except
through floating-point differences in the batched forward pass. Generation
records the exact online features; scoring recomputes them from saved IDs.
"""
import hashlib
import torch
from transformers import DynamicCache, StaticCache
from .pilot import eos_tokens, prompt_ids
from .runtime import Timer

FEATURES = ("green", "g", "residual", "entropy", "teacher_logp")


def final_distribution_batch(logits, green, cfg, suppress_eos, eos_ids=(), watermark=True):
    """Row-wise equivalent of watermark.final_distribution.

logits and green are [B, V]; suppress_eos is a [B] bool tensor. The order is
the same: bias -> temperature -> EOS suppression -> top-k -> top-p -> softmax.
"""
    scores = logits.float().clone()
    if scores.ndim != 2 or scores.shape != green.shape:
        raise ValueError("Expected [batch, vocabulary] logits and green masks")
    if watermark:
        scores += cfg.delta * green
    scores /= cfg.temperature
    if eos_ids:
        eos = list(eos_ids)
        scores[:, eos] = scores[:, eos].masked_fill(suppress_eos[:, None], -torch.inf)
    if cfg.top_k:
        cutoff = torch.topk(scores, min(cfg.top_k, scores.shape[-1]), dim=-1).values[:, -1:]
        scores = scores.masked_fill(scores < cutoff, -torch.inf)
    if cfg.top_p < 1:
        sorted_scores, indices = torch.sort(scores, descending=True, dim=-1)
        cumulative = sorted_scores.softmax(-1).cumsum(-1)
        remove = cumulative > cfg.top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        scores = scores.masked_fill(torch.zeros_like(remove).scatter(1, indices, remove), -torch.inf)
    return scores.softmax(-1)


def token_features_batch(raw_logits, probabilities, green, observed):
    """Row-wise equivalent of watermark.token_features, returned as [B] tensors."""
    logp = raw_logits.float().log_softmax(-1)
    entropy = -(logp.exp() * logp).sum(-1)
    g = probabilities.masked_fill(~green, 0).sum(-1).clamp(0, 1)
    y = green.gather(1, observed[:, None]).squeeze(1).float()
    return {"green": y.long(), "g": g, "residual": y - g, "entropy": entropy,
            "teacher_logp": logp.gather(1, observed[:, None]).squeeze(1)}


def green_masks(watermark, previous_tokens):
    return torch.stack([watermark.green_mask(t) for t in previous_tokens])


def min_new_tokens(cfg, prompt_length, min_total_length=0):
    """EOS is blocked for this many steps. min_total_length counts prompt tokens,
    like Hugging Face `min_length`, but per row rather than per padded batch."""
    return max(cfg.min_new_tokens, min_total_length - prompt_length)


@torch.inference_mode()
def generate_batch(model, tokenizer, watermark, prompts, seeds, enabled=True,
                   prompt_format="raw", min_total_length=0, logit_bias=None, static_cache=False,
                   token_ids=None, repetition_penalty=None, no_repeat_ngram=None):
    """logit_bias, if given, maps the active rows' previous tokens to a [B, V]
    bias added to the raw logits (DITTO's injection); features use the biased logits.

static_cache preallocates the KV cache for prompt + max_new_tokens and keeps
finished rows in the batch (fed a dummy token, outputs ignored). About 3x faster
for long forced-length generations; the dynamic cache wins when rows stop early.

token_ids, if given, are the exact context IDs per row and replace tokenizing
`prompts`; continuing saved generations this way never decodes and retokenizes.

repetition_penalty and no_repeat_ngram are attacker-side decoding options (an
adaptive attack on the learned detector's repetition feature), applied after
logit_bias. The penalty is Hugging Face's, over the tokens this row has generated;
no_repeat_ngram bans any token that would repeat an n-gram of the generated text."""
    cfg = watermark.config
    device = watermark.device
    eos = eos_tokens(model, tokenizer)
    if token_ids is not None and len(token_ids) != len(prompts):
        raise ValueError("token_ids must give one context per prompt")
    ids = ([list(row) for row in token_ids] if token_ids is not None
           else [prompt_ids(tokenizer, prompt, prompt_format) for prompt in prompts])
    width = max(map(len, ids))
    tokens = torch.zeros((len(ids), width), dtype=torch.long, device=device)
    mask = torch.zeros_like(tokens)
    for row, prompt in enumerate(ids):
        tokens[row, width - len(prompt):] = torch.tensor(prompt, device=device)
        mask[row, width - len(prompt):] = 1
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    blocked = [min_new_tokens(cfg, len(prompt), min_total_length) for prompt in ids]
    rngs = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    generated = [[] for _ in ids]
    columns = [{name: [] for name in FEATURES} for _ in ids]
    active = list(range(len(ids)))
    previous = tokens[:, -1]
    seen = (torch.zeros((len(ids), watermark.vocab_size), dtype=torch.bool, device=device)
            if repetition_penalty else None)
    banned = [{} for _ in ids] if no_repeat_ngram else None
    with Timer() as timer:
        if static_cache:
            cache = StaticCache(config=model.config, max_batch_size=len(ids), max_cache_len=width + cfg.max_new_tokens,
                                device=device, dtype=model.dtype)
            mask = torch.cat([mask, torch.zeros((len(ids), cfg.max_new_tokens), dtype=mask.dtype, device=device)], 1)
            output = model(input_ids=tokens, attention_mask=mask[:, :width], position_ids=positions,
                           past_key_values=cache, use_cache=True, logits_to_keep=1,
                           cache_position=torch.arange(width, device=device))
        else:
            cache = DynamicCache()
            output = model(input_ids=tokens, attention_mask=mask, position_ids=positions,
                           past_key_values=cache, use_cache=True, logits_to_keep=1)
        positions = positions[:, -1]
        for step in range(cfg.max_new_tokens):
            logits = output.logits[:, -1, :watermark.vocab_size]
            if static_cache and len(active) < len(ids):
                logits = logits[torch.tensor(active, device=device)]
            if logit_bias is not None:
                logits = logits.float() + logit_bias(previous.tolist(), logits)
            if repetition_penalty:
                hit = seen[torch.tensor(active, device=device)]
                logits = logits.float()
                logits = torch.where(hit, torch.where(logits > 0, logits / repetition_penalty,
                                                      logits * repetition_penalty), logits)
            if no_repeat_ngram:
                logits = logits.float().clone()
                for j, row in enumerate(active):
                    history = generated[row]
                    if len(history) >= no_repeat_ngram - 1:
                        ban = banned[row].get(tuple(history[len(history) - no_repeat_ngram + 1:]))
                        if ban:
                            logits[j, list(ban)] = -torch.inf
            green = green_masks(watermark, previous.tolist())
            suppress = torch.tensor([step < blocked[row] for row in active], device=device)
            probs = final_distribution_batch(logits, green, cfg, suppress, eos, enabled)
            sampled = torch.cat([torch.multinomial(probs[j], 1, generator=rngs[row])
                                 for j, row in enumerate(active)])
            features = {name: value.tolist() for name, value in
                        token_features_batch(logits, probs, green, sampled).items()}
            sampled_list = sampled.tolist()
            for j, row in enumerate(active):
                generated[row].append(sampled_list[j])
                for name in FEATURES:
                    columns[row][name].append(features[name][j])
                if seen is not None:
                    seen[row, sampled_list[j]] = True
                if banned is not None and len(generated[row]) >= no_repeat_ngram:
                    gram = generated[row][-no_repeat_ngram:]
                    banned[row].setdefault(tuple(gram[:-1]), set()).add(gram[-1])
            keep = [j for j, token in enumerate(sampled_list) if token not in eos]
            if not keep or step == cfg.max_new_tokens - 1:
                break
            if static_cache:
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
                continue
            if len(keep) < len(active):
                index = torch.tensor(keep, device=device)
                cache.batch_select_indices(index)
                mask, positions, sampled = mask[index], positions[index], sampled[index]
                active = [active[j] for j in keep]
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
            positions = positions + 1
            output = model(input_ids=sampled[:, None], attention_mask=mask,
                           position_ids=positions[:, None], past_key_values=cache, use_cache=True)
            previous = sampled
    total = sum(map(len, generated))
    return [{"prompt": prompt, "prompt_format": prompt_format, "prompt_ids": ids[row],
             "generated_ids": generated[row], "prompt_id": hashlib.sha256(prompt.encode()).hexdigest(),
             "seed": seeds[row], "watermarked": enabled, "min_new_tokens": blocked[row],
             "online": columns[row], "text": tokenizer.decode(generated[row], skip_special_tokens=True),
             "stop_reason": "eos" if generated[row][-1] in eos else "max_new_tokens",
             "batch_size": len(ids), "batch_seconds": timer.seconds,
             "batch_tokens_per_second": total / timer.seconds}
            for row, prompt in enumerate(prompts)]


@torch.inference_mode()
def score_batch(model, tokenizer, watermark, records, enabled=True):
    """Teacher-forced features for saved token IDs in one padded forward pass.

The EOS policy of each record is reapplied from its saved `min_new_tokens`
(0 when absent). Only generated positions go through the output head.
"""
    cfg = watermark.config
    device = watermark.device
    eos = eos_tokens(model, tokenizer)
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
        head = model.get_output_embeddings()
        for row, record in enumerate(records):
            start = len(record["prompt_ids"]) - 1
            steps = len(record["generated_ids"])
            logits = head(hidden[row, start:start + steps])[:, :watermark.vocab_size]
            green = green_masks(watermark, sequences[row][start:start + steps])
            suppress = torch.arange(steps, device=device) < record.get("min_new_tokens", 0)
            observed = torch.tensor(record["generated_ids"], device=device)
            probs = final_distribution_batch(logits, green, cfg, suppress, eos, enabled)
            features = token_features_batch(logits, probs, green, observed)
            results.append({name: value.tolist() for name, value in features.items()})
    return results, timer.seconds
