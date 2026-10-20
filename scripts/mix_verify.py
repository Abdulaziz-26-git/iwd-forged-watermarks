"""Check that each spliced document really is genuine tokens then forged tokens."""
import json
import sys
from pathlib import Path

c4, mix = Path(sys.argv[1]), Path(sys.argv[2])


def load(path):
    return {r["source_prompt_id"]: r
            for r in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())}


genuine = load(c4 / "teacher_wm_test" / "records.jsonl")
forged = load(c4 / "ditto_test" / "records.jsonl")

for directory in sorted(p for p in mix.iterdir() if p.is_dir()):
    records = load(directory / "records.jsonl")
    manifest = json.loads((directory / "manifest.json").read_text())
    share = manifest["forged_share"]
    problems, from_genuine, from_forged, ambiguous = [], 0, 0, 0
    for prompt_id, record in records.items():
        g, f = genuine[prompt_id]["generated_ids"], forged[prompt_id]["generated_ids"]
        ids = record["generated_ids"]
        if len(ids) != 1000:
            problems.append(f"{prompt_id}: length {len(ids)}")
            continue
        if record["prompt_ids"] != genuine[prompt_id]["prompt_ids"]:
            problems.append(f"{prompt_id}: prompt ids changed")
        for position, token in enumerate(ids):
            matches_genuine, matches_forged = token == g[position], token == f[position]
            if matches_genuine and matches_forged:
                ambiguous += 1          # the two generators happened to agree here
            elif matches_genuine:
                from_genuine += 1
            elif matches_forged:
                from_forged += 1
            else:
                problems.append(f"{prompt_id}@{position}: token from neither source")
    total = from_genuine + from_forged + ambiguous
    # Every token must come from one of the two sources, at the same position.
    measured = from_forged / total if total else 0
    print(f"{directory.name:20s} share={share:<5} records={len(records)}"
          f" tokens={total}  unambiguously forged={measured:.3f}"
          f"  agreed={ambiguous / total:.3f}  problems={len(problems)}")
    for problem in problems[:3]:
        print(f"    {problem}")
