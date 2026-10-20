"""One-token KGW matching DITTO/MarkLLM's time/left seed construction.

The RNG device is part of the watermark definition. CPU and CUDA permutations
must never be interchanged. This implements the documented one-token setting,
not the differently seeded `lefthash` variant in the ETH baseline repository.
"""
from dataclasses import dataclass
from collections import OrderedDict
import torch


@dataclass(frozen=True)
class DecodeConfig:
    gamma: float = 0.5
    delta: float = 3.0
    hash_key: int = 15485863
    temperature: float = 0.7
    top_p: float = 1.0
    top_k: int = 0
    min_new_tokens: int = 0
    max_new_tokens: int = 200

    def __post_init__(self):
        if not 0 < self.gamma < 1 or self.temperature <= 0:
            raise ValueError("gamma must be in (0,1), temperature must be positive")
        if not 0 < self.top_p <= 1 or self.top_k < 0:
            raise ValueError("invalid sampling support")
        if not 0 <= self.min_new_tokens <= self.max_new_tokens or self.max_new_tokens < 1:
            raise ValueError("invalid generation lengths")


class KGW:
    def __init__(self, vocab_size, config, device, cache_size=128):
        self.vocab_size = vocab_size
        self.config = config
        self.device = torch.device(device)
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(config.hash_key)
        self.prf = torch.randperm(vocab_size, device=self.device, generator=self.rng)
        self.cache = OrderedDict()
        self.cache_size = cache_size

    def green_mask(self, previous_token):
        previous_token = int(previous_token)
        if previous_token in self.cache:
            self.cache.move_to_end(previous_token)
            return self.cache[previous_token]
        seed = (self.config.hash_key * int(self.prf[previous_token % self.vocab_size])) % self.vocab_size
        self.rng.manual_seed(seed)
        permutation = torch.randperm(self.vocab_size, generator=self.rng, device=self.device)
        mask = torch.zeros(self.vocab_size, dtype=torch.bool, device=self.device)
        mask[permutation[:int(self.vocab_size * self.config.gamma)]] = True
        if self.cache_size:
            self.cache[previous_token] = mask
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return mask


def final_distribution(logits, green, cfg, step, eos_ids=(), watermark=True):
    """Bias -> temperature -> EOS suppression -> top-k -> top-p -> softmax.

Both generation and offline scoring call this explicit pipeline. Logits are
processed in float32 even for bf16 models. Only generated tokens are scored.
"""
    scores = logits.float().clone()
    if scores.ndim != 1 or scores.numel() != green.numel():
        raise ValueError("Expected one vocabulary-sized logit vector")
    if watermark:
        scores[green] += cfg.delta
    scores /= cfg.temperature
    if step < cfg.min_new_tokens and eos_ids:
        scores[list(eos_ids)] = -torch.inf
    if cfg.top_k:
        cutoff = torch.topk(scores, min(cfg.top_k, scores.numel())).values[-1]
        scores[scores < cutoff] = -torch.inf
    if cfg.top_p < 1:
        sorted_scores, indices = torch.sort(scores, descending=True)
        cumulative = sorted_scores.softmax(-1).cumsum(-1)
        remove = cumulative > cfg.top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        scores[indices[remove]] = -torch.inf
    return scores.softmax(-1)


def token_features(raw_logits, probabilities, green, observed):
    logp = raw_logits.float().log_softmax(-1)
    entropy = -(logp.exp() * logp).sum()
    g = probabilities[green].sum().clamp(0, 1)
    y = green[int(observed)].float()
    return {"green": int(y), "g": float(g), "residual": float(y - g),
            "entropy": float(entropy), "teacher_logp": float(logp[int(observed)])}
