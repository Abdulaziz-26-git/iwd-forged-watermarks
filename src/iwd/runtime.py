import json
import platform
import subprocess
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def environment():
    import transformers
    import peft
    result = {"python": platform.python_version(), "platform": platform.platform(),
              "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
              "transformers": transformers.__version__, "peft": peft.__version__,
              "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        result.update(gpu=props.name, gpu_memory_gib=props.total_memory / 2**30,
                      capability=list(torch.cuda.get_device_capability(0)),
                      compiled_architectures=torch.cuda.get_arch_list())
    try:
        result["driver"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return result


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def peak_memory():
    return {"peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30} if torch.cuda.is_available() else {}


class Timer:
    def __enter__(self):
        sync()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *_):
        sync()
        self.seconds = time.perf_counter() - self.start

