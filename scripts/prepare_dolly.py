import hashlib
import json
from iwd.runtime import ROOT, write_json
from iwd.data import split_dolly

source = ROOT / "third_party" / "ditto" / "datasets" / "dolly_cw.jsonl"
payload = source.read_bytes()
rows = [json.loads(line) for line in payload.decode("utf-8").splitlines()]
splits = split_dolly(rows)
out = ROOT / "artifacts" / "dolly_splits"
out.mkdir(parents=True, exist_ok=True)
for name, records in splits.items():
    (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
report = {"source": str(source.relative_to(ROOT)), "source_sha256": hashlib.sha256(payload).hexdigest(),
          "source_rows": len(rows), "unique_prompts": sum(map(len, splits.values())),
          "seed": 42, "counts": {name: len(r) for name, r in splits.items()},
          "split_policy": "deduplicate normalized prompts before seeded shuffle; 9900 training + 100 test from 10k selected prompts",
          "human_answers_used_as_targets": False,
          "scope": "local reproducible split; does not claim authors' exact held-out indices"}
write_json(ROOT / "reports" / "dolly_split.json", report)
print(json.dumps(report, indent=2))

