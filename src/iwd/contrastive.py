"""CDG-KD* spoofing data generation (Yi et al., 2025, arXiv:2504.17480), our port.

The paper has no public code. This follows its Eq. (4) and the probability-based
constraint of Eq. (6), which is the variant it uses by default for spoofing
("CDG-KD*"; the discriminator-based gate is omitted):

  P(x) = softmax[(1 + beta) log P_s(x) - beta log P_a(x)]   restricted to
  valid = {x : P_s(x) >= lambda * max_w P_s(w)}

P_s is the student distilled from the watermarked teacher (it carries the
inherited watermark) and P_a a reference model with a weaker watermark. The
paper builds P_a from paraphrased (Dipper) teacher text; we distil it from
unwatermarked teacher answers to the same prompts, the limit of a perfect
paraphraser, which can only strengthen the contrast. Table A.1 of the paper sets
beta = 1.0 and lambda = 0.1 for KGW with a one-token context. Sampling uses
temperature 0.7 on the contrastive logits, the attacker temperature used for
DITTO throughout this project.
"""
import hashlib
import torch
from transformers import StaticCache
from .pilot import eos_tokens, prompt_ids
from .runtime import Timer


def contrastive_logits(student_logits, reference_logits, beta, plausibility):
    ls = student_logits.float().log_softmax(-1)
    la = reference_logits.float().log_softmax(-1)
    scores = (1 + beta) * ls - beta * la
    keep = ls >= ls.max(-1, keepdim=True).values + torch.log(torch.tensor(plausibility, device=ls.device))
    return scores.masked_fill(~keep, -torch.inf)


@torch.inference_mode()
def generate_batch(student, reference, tokenizer, prompts, seeds, beta=1.0, plausibility=0.1, temperature=0.7,
                   max_new_tokens=512, min_total_length=0, prompt_format="raw", watermark=None):
    """Batched contrastive sampling with one static KV cache per model.

    `watermark` (a KGW object), if given, records the KGW colour of each sampled
    token for monitoring only; it does not influence sampling."""
    device = student.device
    eos = eos_tokens(student, tokenizer)
    vocab = len(tokenizer)
    ids = [prompt_ids(tokenizer, p, prompt_format) for p in prompts]
    width = max(map(len, ids))
    tokens = torch.zeros((len(ids), width), dtype=torch.long, device=device)
    mask = torch.zeros_like(tokens)
    for row, prompt in enumerate(ids):
        tokens[row, width - len(prompt):] = torch.tensor(prompt, device=device)
        mask[row, width - len(prompt):] = 1
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    blocked = [max(0, min_total_length - len(p)) for p in ids]
    rngs = [torch.Generator(device=device).manual_seed(s) for s in seeds]
    generated = [[] for _ in ids]
    greens = [[] for _ in ids]
    active = list(range(len(ids)))
    previous = tokens[:, -1]
    with Timer() as timer:
        caches = [StaticCache(config=m.config, max_batch_size=len(ids), max_cache_len=width + max_new_tokens,
                              device=device, dtype=m.dtype) for m in (student, reference)]
        mask = torch.cat([mask, torch.zeros((len(ids), max_new_tokens), dtype=mask.dtype, device=device)], 1)
        outputs = [m(input_ids=tokens, attention_mask=mask[:, :width], position_ids=positions, past_key_values=c,
                     use_cache=True, logits_to_keep=1, cache_position=torch.arange(width, device=device))
                   for m, c in zip((student, reference), caches)]
        positions = positions[:, -1]
        for step in range(max_new_tokens):
            ls, la = (o.logits[:, -1, :vocab] for o in outputs)
            if len(active) < len(ids):
                index = torch.tensor(active, device=device)
                ls, la = ls[index], la[index]
            scores = contrastive_logits(ls, la, beta, plausibility) / temperature
            if eos:
                for j, row in enumerate(active):
                    if step < blocked[row]:
                        scores[j, list(eos)] = -torch.inf
                        if not torch.isfinite(scores[j]).any():
                            # EOS was the only plausible token and is blocked: apply the
                            # constraint among non-EOS tokens instead, as a min-length
                            # processor running first would. Rows with another plausible
                            # token are unchanged, so resumed runs stay consistent.
                            s = ls[j:j + 1].clone()
                            s[:, list(eos)] = -torch.inf
                            scores[j] = contrastive_logits(s, la[j:j + 1], beta, plausibility)[0] / temperature
            probs = scores.softmax(-1)
            sampled = torch.cat([torch.multinomial(probs[j], 1, generator=rngs[row]) for j, row in enumerate(active)])
            sampled_list = sampled.tolist()
            prev_list = previous.tolist()
            for j, row in enumerate(active):
                generated[row].append(sampled_list[j])
                if watermark is not None:
                    greens[row].append(int(watermark.green_mask(prev_list[j])[sampled_list[j]]))
            keep = [j for j, t in enumerate(sampled_list) if t not in eos]
            if not keep or step == max_new_tokens - 1:
                break
            if len(keep) < len(active):
                sampled = sampled[torch.tensor(keep, device=device)]
                active = [active[j] for j in keep]
            feed = torch.full((len(ids),), eos[0] if eos else 0, dtype=torch.long, device=device)
            feed[torch.tensor(active, device=device)] = sampled
            mask[:, width + step] = 1
            positions = positions + 1
            outputs = [m(input_ids=feed[:, None], attention_mask=mask[:, :width + step + 1],
                         position_ids=positions[:, None], past_key_values=c, use_cache=True,
                         cache_position=torch.tensor([width + step], device=device))
                       for m, c in zip((student, reference), caches)]
            previous = sampled
    total = sum(map(len, generated))
    return [{"prompt": prompt, "prompt_format": prompt_format, "prompt_ids": ids[row], "generated_ids": generated[row],
             "prompt_id": hashlib.sha256(prompt.encode()).hexdigest(), "seed": seeds[row], "watermarked": False,
             "min_new_tokens": blocked[row], "online": {"green": greens[row]},
             "text": tokenizer.decode(generated[row], skip_special_tokens=True),
             "stop_reason": "eos" if generated[row][-1] in eos else "max_new_tokens",
             "batch_size": len(ids), "batch_seconds": timer.seconds, "batch_tokens_per_second": total / timer.seconds}
            for row, prompt in enumerate(prompts)]
