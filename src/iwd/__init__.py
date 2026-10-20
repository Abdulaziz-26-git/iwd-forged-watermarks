"""Research implementation; pilot results are not evidence of detector efficacy."""
import os
from pathlib import Path

# Keep large caches local to the project, without changing global user settings.
_root = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(_root / "cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Models are pinned and cached locally; never depend on the Hub or a token at
# run time. Set HF_HUB_OFFLINE=0 explicitly to download something new.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
