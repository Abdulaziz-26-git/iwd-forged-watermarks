"""SynthID-Text (tournament sampling) and its IWD features.

Configuration follows the DITTO repository's config/SynthID.json: bigram hash
(one-token context), 30 tournament layers with the listed keys, a 65,536-entry
sampling table seeded with 2, distortionary mode with two leaves per match, and
no context-repetition masking. The hash is the same linear congruential
accumulation as DITTO's SynthIDUtils.accumulate_hash. Like the KGW permutation,
the sampling table comes from a device RNG, so generation and detection must
use the same device (CUDA here).

Decoding pipeline, applied identically in generation and scoring:
  raw logits -> temperature -> EOS suppression -> top-k -> top-p -> softmax
  -> tournament over the remaining support -> sample.

IWD for SynthID. Each token's SynthID score is the mean of its 30 g-values,
y_t = mean_l g_l(x_t). The provider knows the exact post-tournament distribution
q_t, so it can compute E_q[y] and Var_q[y] exactly over the support. Genuine
text has E[y_t - E_q[y]] = 0 at every position, which is the same test as for
KGW with y in place of the green indicator and Var_q[y] in place of g(1-g).
"""
import hashlib
import torch
from transformers import StaticCache
from .batched import final_distribution_batch
from .pilot import eos_tokens, prompt_ids
from .runtime import Timer

KEYS = [654, 400, 836, 123, 340, 443, 597, 160, 57, 29, 590, 639, 13, 715, 468,
        990, 966, 226, 324, 585, 118, 504, 421, 521, 129, 669, 732, 225, 90, 960]
MULTIPLIER, INCREMENT = 6364136223846793005, 1
FEATURES = ("green", "g", "residual", "var", "entropy", "teacher_logp", "in_support")


def accumulate(current, data):
    """DITTO's accumulate_hash for one data column, wrapping int64 arithmetic."""
    return (current + data) * MULTIPLIER + INCREMENT


class SynthID:
    def __init__(self, device, keys=KEYS, table_size=65536, table_seed=2, leaves=2):
        self.device = torch.device(device)
        self.keys = torch.tensor(keys, dtype=torch.long, device=self.device)
        self.depth, self.table_size, self.leaves = len(keys), table_size, leaves
        rng = torch.Generator(device=self.device)
        rng.manual_seed(table_seed)
        self.table = torch.randint(0, 2, (table_size,), generator=rng, device=self.device)

    def g_values(self, previous, candidates):
        """previous [B], candidates [B, K] -> g-values [B, K, depth] in {0, 1}."""
        h = accumulate(torch.ones_like(previous), previous)          # context hash, [B]
        h = accumulate(h[:, None], candidates)                        # [B, K]
        h = accumulate(h[:, :, None], self.keys[None, None, :])       # [B, K, depth]
        return self.table[torch.remainder(h, self.table_size)]

    def tournament(self, probs, g):
        """Exact output distribution of the distortionary tournament.

        probs [B, K] over the support, g [B, K, depth]. Per layer, a token with
        g = 1 wins its match unless every one of its `leaves` opponents also has
        g = 1; this is DITTO's update_scores_distortionary in closed form.
        """
        g = g.float()
        for layer in range(self.depth):
            gl = g[:, :, layer]
            # Rounding can push the green mass a hair above 1, which would make
            # (1 - mass) negative and some probabilities negative.
            mass = (gl * probs).sum(-1, keepdim=True).clamp(1e-12, 1.0)
            in_g = (1 - (1 - mass) ** self.leaves) / mass
            not_g = (1 - mass) ** (self.leaves - 1)
            probs = (probs * torch.where(gl == 1, in_g, not_g)).clamp_min(0)
        return probs / probs.sum(-1, keepdim=True)


def support_and_distribution(logits, cfg, suppress, eos, synthid, previous, watermark=True):
    """Pre-watermark distribution truncated to its support, then the tournament.

    Returns support indices [B, K], the watermarked distribution q over them
    [B, K] and their g-values [B, K, depth]. K = top_k (top-p zeroes the rest).
    """
    base = final_distribution_batch(logits, torch.zeros_like(logits, dtype=torch.bool), cfg, suppress, eos,
                                    watermark=False)
    probs, support = torch.topk(base, cfg.top_k, dim=-1)
    g = synthid.g_values(previous, support)
    q = synthid.tournament(probs, g) if watermark else probs / probs.sum(-1, keepdim=True)
    return support, q, g


def token_features(raw_logits, support, q, g, observed, synthid, previous):
    """Per-row IWD features for the observed tokens."""
    logp = raw_logits.float().log_softmax(-1)
    entropy = -(logp.exp() * logp).sum(-1)
    mean_g = g.float().mean(-1)                                          # [B, K]
    expected = (q * mean_g).sum(-1)
    variance = (q * mean_g ** 2).sum(-1) - expected ** 2
    observed_g = synthid.g_values(previous, observed[:, None])[:, 0].float().mean(-1)
    in_support = (support == observed[:, None]).any(-1)
    return {"green": observed_g, "g": expected, "residual": observed_g - expected,
            "var": variance.clamp_min(0), "entropy": entropy,
            "teacher_logp": logp.gather(1, observed[:, None]).squeeze(1), "in_support": in_support.float()}


@torch.inference_mode()
def generate_batch(model, tokenizer, synthid, cfg, prompts, seeds, enabled=True, prompt_format="raw",
                   min_total_length=0, logit_bias=None, token_ids=None):
    """SynthID counterpart of iwd.batched.generate_batch (static KV cache only)."""
    device = synthid.device
    eos = eos_tokens(model, tokenizer)
    vocab = len(tokenizer)
    ids = ([list(r) for r in token_ids] if token_ids is not None
           else [prompt_ids(tokenizer, p, prompt_format) for p in prompts])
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
    active = list(range(len(ids)))
    previous = tokens[:, -1]
    with Timer() as timer:
        cache = StaticCache(config=model.config, max_batch_size=len(ids), max_cache_len=width + cfg.max_new_tokens,
                            device=device, dtype=model.dtype)
        mask = torch.cat([mask, torch.zeros((len(ids), cfg.max_new_tokens), dtype=mask.dtype, device=device)], 1)
        output = model(input_ids=tokens, attention_mask=mask[:, :width], position_ids=positions,
                       past_key_values=cache, use_cache=True, logits_to_keep=1,
                       cache_position=torch.arange(width, device=device))
        positions = positions[:, -1]
        for step in range(cfg.max_new_tokens):
            logits = output.logits[:, -1, :vocab]
            if len(active) < len(ids):
                logits = logits[torch.tensor(active, device=device)]
            if logit_bias is not None:
                logits = logits.float() + logit_bias(previous.tolist(), logits)
            suppress = torch.tensor([step < blocked[row] for row in active], device=device)
            support, q, g = support_and_distribution(logits, cfg, suppress, eos, synthid, previous, enabled)
            picks = torch.cat([torch.multinomial(q[j], 1, generator=rngs[row]) for j, row in enumerate(active)])
            sampled = support.gather(1, picks[:, None]).squeeze(1)
            feats = {k: v.tolist() for k, v in token_features(logits, support, q, g, sampled, synthid, previous).items()}
            sampled_list = sampled.tolist()
            for j, row in enumerate(active):
                generated[row].append(sampled_list[j])
                for name in FEATURES:
                    columns[row][name].append(feats[name][j])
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
    return [{"prompt": prompt, "prompt_format": prompt_format, "prompt_ids": ids[row],
             "generated_ids": generated[row], "prompt_id": hashlib.sha256(prompt.encode()).hexdigest(),
             "seed": seeds[row], "watermarked": enabled, "watermark": "synthid", "min_new_tokens": blocked[row],
             "online": columns[row], "text": tokenizer.decode(generated[row], skip_special_tokens=True),
             "stop_reason": "eos" if generated[row][-1] in eos else "max_new_tokens",
             "batch_size": len(ids), "batch_seconds": timer.seconds, "batch_tokens_per_second": total / timer.seconds}
            for row, prompt in enumerate(prompts)]


@torch.inference_mode()
def score_batch(model, tokenizer, synthid, cfg, records, enabled=True):
    """Teacher-forced SynthID IWD features for saved token IDs, one padded forward pass."""
    device = synthid.device
    eos = eos_tokens(model, tokenizer)
    vocab = len(tokenizer)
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
            logits = head(hidden[row, start:start + steps])[:, :vocab]
            previous = torch.tensor(sequences[row][start:start + steps], device=device)
            suppress = torch.arange(steps, device=device) < record.get("min_new_tokens", 0)
            observed = torch.tensor(record["generated_ids"], device=device)
            support, q, g = support_and_distribution(logits, cfg, suppress, eos, synthid, previous, enabled)
            feats = token_features(logits, support, q, g, observed, synthid, previous)
            results.append({k: v.tolist() for k, v in feats.items()})
    return results, timer.seconds
