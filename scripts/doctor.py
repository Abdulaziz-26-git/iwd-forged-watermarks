import json
import torch
from iwd.runtime import ROOT, environment, write_json
from huggingface_hub import HfApi, get_token

report = environment()
if torch.cuda.is_available():
    x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    y = x @ x.T
    torch.cuda.synchronize()
    report["bf16_matmul_passed"] = bool(torch.isfinite(y).all())
    del x, y
report["hf_token_present"] = bool(get_token())
report["model_access"] = {}
for model in ("meta-llama/Llama-3.2-3B-Instruct", "meta-llama/Llama-3.2-1B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"):
    try:
        HfApi().auth_check(repo_id=model)
        report["model_access"][model] = "available"
    except Exception as exc:
        # Never print authorization headers, tokens or credential-bearing URLs.
        report["model_access"][model] = type(exc).__name__
write_json(ROOT / "reports" / "environment.json", report)
print(json.dumps(report, indent=2))

