"""DITTO watermark extraction (EWS) and injection, ported from third_party/ditto.

Extraction compares the next-token distributions of the original student M_O and
the distilled student M_S on the teacher's answers (first 200 tokens, no prompt):

- d0 (calculate_global.py): over all positions, 0.5 * min(2, after / before) for
  every token whose average probability went up, else 0.
- d1 (calculate_local.py): for each one-token prefix more frequent than 5e-5,
  up to 1000 random occurrences; among the top 50 tokens of M_S's average
  next-token distribution, 0.5 * min(2, after / before) where it went up.
- w1 (calculate_w.py): 1 / (log f / log f_max) ** 0.3 per prefix.

Injection (watermark/spoofing): logits += alpha * (d0 + w1[prev] * d1[prev]).

Deliberate differences from the released code:
- One right-padded forward pass per answer with correct positions. Upstream
  left-pads each context without position_ids, which shifts positions.
- No two-token part: upstream looks it up under the key "([a, b],)" but stores
  it under "(a, b)", so it never fires in the released code.
- Generated token IDs are used directly instead of decode-then-encode (same
  tokenizer for teacher and student here).
"""
import math
import random
from collections import Counter
import torch

CONTEXT = 200


def answer_sequences(records, eos_ids):
    """The teacher's generated IDs without the stop tokens."""
    stop = set(eos_ids)
    return [[t for t in r["generated_ids"] if t not in stop] for r in records]


def prefix_frequencies(sequences):
    """One-token prefix frequencies, dropping each answer's last token like upstream."""
    counts = Counter(t for seq in sequences for t in seq[:-1])
    total = sum(counts.values())
    return {token: count / total for token, count in counts.items()}


def prefix_weights(frequencies, threshold=5e-5, alpha=0.3):
    kept = {t: f for t, f in frequencies.items() if f > threshold}
    f_max = max(kept.values())
    weights = {}
    for token, f in kept.items():
        try:
            weights[token] = 1 / pow(math.log(f) / math.log(f_max), alpha)
        except (ValueError, ZeroDivisionError):  # upstream skips the single most frequent prefix
            continue
    return weights


def sample_occurrences(sequences, prefixes, cap=1000, seed=0):
    """Map each prefix to at most `cap` (sequence, position) pairs within the first 200 tokens."""
    wanted = set(prefixes)
    found = {t: [] for t in prefixes}
    for s, seq in enumerate(sequences):
        for i, token in enumerate(seq[:CONTEXT]):
            if token in wanted:
                found[token].append((s, i))
    rng = random.Random(seed)
    for token, places in found.items():
        if len(places) > cap:
            found[token] = rng.sample(places, cap)
    return found


@torch.inference_mode()
def accumulate(model, sequences, rows, num_rows, vocab_size, batch_size=8):
    """Sum next-token probabilities over all positions (global) and over the
    selected positions into per-prefix rows (local).

    rows[s] is a list of (position, row) pairs for sequence s.
    """
    device = model.device
    total = torch.zeros(vocab_size, device=device)
    local = torch.zeros((num_rows, vocab_size), device=device)
    order = sorted(range(len(sequences)), key=lambda s: -min(len(sequences[s]), CONTEXT))
    for start in range(0, len(order), batch_size):
        batch = [s for s in order[start:start + batch_size] if sequences[s]]
        if not batch:
            continue
        width = min(len(sequences[batch[0]]), CONTEXT)
        tokens = torch.zeros((len(batch), width), dtype=torch.long, device=device)
        mask = torch.zeros_like(tokens)
        for j, s in enumerate(batch):
            seq = sequences[s][:CONTEXT]
            tokens[j, :len(seq)] = torch.tensor(seq, device=device)
            mask[j, :len(seq)] = 1
        probs = model(input_ids=tokens, attention_mask=mask).logits[..., :vocab_size].float().softmax(-1)
        total += (probs * mask[..., None]).sum((0, 1))
        picks = [(j, p, r) for j, s in enumerate(batch) for p, r in rows.get(s, [])]
        if picks:
            j, p, r = (torch.tensor(x, device=device) for x in zip(*picks))
            local.index_add_(0, r, probs[j, p])
    return total, local


def extract(before, after, sequences, threshold=5e-5, cap=1000, top_k=50, seed=0, batch_size=8):
    """Returns the EWS as plain Python: d0 (dense list), d1 and w1 keyed by prefix token."""
    vocab_size = before.config.vocab_size
    frequencies = prefix_frequencies(sequences)
    weights = prefix_weights(frequencies, threshold)
    prefixes = sorted(t for t, f in frequencies.items() if f > threshold)
    occurrences = sample_occurrences(sequences, prefixes, cap, seed)
    prefixes = [t for t in prefixes if occurrences[t]]
    index = {t: k for k, t in enumerate(prefixes)}
    rows = {}
    for token in prefixes:
        for s, p in occurrences[token]:
            rows.setdefault(s, []).append((p, index[token]))
    total_before, local_before = accumulate(before, sequences, rows, len(prefixes), vocab_size, batch_size)
    total_after, local_after = accumulate(after, sequences, rows, len(prefixes), vocab_size, batch_size)
    positions = sum(min(len(seq), CONTEXT) for seq in sequences)
    avg_before, avg_after = total_before / positions, total_after / positions
    ratio = (avg_after / avg_before).clamp(max=2.0) * 0.5
    d0 = torch.where(avg_after > avg_before, ratio, torch.zeros_like(ratio))
    d0 = torch.where((avg_before == 0) & (avg_after > 0), torch.ones_like(d0), d0)
    counts = torch.tensor([len(occurrences[t]) for t in prefixes], device=local_after.device)[:, None]
    local_before, local_after = local_before / counts, local_after.to(local_before.device) / counts
    top_values, top_ids = local_after.topk(top_k, dim=-1)
    base_values = local_before.gather(1, top_ids)
    d1 = {}
    for k, token in enumerate(prefixes):
        up = top_values[k] > base_values[k]
        times = top_values[k][up] / (base_values[k][up] + 1e-9)
        d1[token] = dict(zip(top_ids[k][up].tolist(), (0.5 * times.clamp(max=2.0)).tolist()))
    return {"d0": d0.tolist(), "d1": d1, "w1": {t: weights[t] for t in prefixes if t in weights},
            "frequencies": {t: frequencies[t] for t in prefixes},
            "settings": {"threshold": threshold, "cap": cap, "top_k": top_k, "seed": seed,
                         "context": CONTEXT, "positions": positions, "prefixes": len(prefixes)}}


class EWSBias:
    """Callable for generate_batch: previous tokens -> [B, V] additive logit bias."""

    def __init__(self, ews, alpha, device, use_global=True, use_local=True, entropy_threshold=None, vocab_size=None):
        """entropy_threshold (adaptive attack): inject only at steps where the
        generator's own next-token entropy is at least this many nats, imitating
        a real watermark, which can only move the distribution where it is uncertain.
        vocab_size: width of the logits the bias is added to, when it differs from the
        EWS (extracted over the model's padded output, e.g. Qwen2.5 151936, while
        generation uses the tokenizer's 151665); the bias is cut or zero-padded to it."""
        self.alpha = alpha
        self.entropy_threshold = entropy_threshold
        self.vocab_size = vocab_size or len(ews["d0"])
        width = min(self.vocab_size, len(ews["d0"]))
        self.global_bias = None
        if use_global:
            self.global_bias = torch.zeros(self.vocab_size, device=device)
            self.global_bias[:width] = torch.tensor(ews["d0"][:width], device=device) * alpha
        self.local = {}
        if use_local:
            for token, scores in ews["d1"].items():
                weight = ews["w1"].get(token, ews["w1"].get(str(token)))
                if weight is None or not scores:
                    continue  # upstream raises KeyError here; it cannot occur for prefixes above the threshold
                kept = [(int(i), v) for i, v in scores.items() if int(i) < self.vocab_size]
                if not kept:
                    continue
                ids = torch.tensor([i for i, _ in kept], device=device)
                values = torch.tensor([v for _, v in kept], device=device) * alpha * weight
                self.local[int(token)] = (ids, values)

    def __call__(self, previous_tokens, logits=None):
        device = self.global_bias.device if self.global_bias is not None else next(iter(self.local.values()))[0].device
        bias = torch.zeros((len(previous_tokens), self.vocab_size), device=device)
        if self.global_bias is not None:
            bias += self.global_bias
        for row, token in enumerate(previous_tokens):
            entry = self.local.get(token)
            if entry is not None:
                bias[row, entry[0]] += entry[1]
        if self.entropy_threshold is not None:
            logp = logits.float().log_softmax(-1)
            entropy = -(logp.exp() * logp).sum(-1)
            bias *= (entropy >= self.entropy_threshold).float()[:, None]
        return bias
