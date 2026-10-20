"""Download immutable upstream snapshots; record hashes and preserve licenses.

Does not install or execute upstream projects. Each must be adapted and validated
before use. Archive members are constrained to their extraction directory.
"""
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile
import requests
from iwd.runtime import ROOT, write_json

SOURCES = {
    "ditto": ("hsannn/ditto", "b35314747efc4dab59cda6ed6d9cc7fbf6535d71"),
    "markllm": ("THU-BPM/MarkLLM", "0a4fe8c642b31b8a8c4993615b1c70a0c300d918"),
    "spoofing_detection": ("eth-sri/watermark-spoofing-detection", "ac7d9859cf53f32ff9e1ff30685fca9944d057f4"),
    # Baselines 4 and 5 of the CS8001 proposal. Neither repository has a license file:
    # run and cite only, never redistribute (third_party/ is git-ignored).
    "contrastive_watermark": ("UCSB-NLP-Chang/contrastive-watermark", "6de93c246e73ec9ebf5e4b33ca3b23548c884d8c"),
    "dualguard": ("hlee-top/DualGuard", "aad008ba799371ec854168e8b193b99e666b68b8"),
}

manifest = {}
for name, (repo, sha) in SOURCES.items():
    destination = ROOT / "third_party" / name
    marker = destination / ".iwd_revision"
    if marker.exists() and marker.read_text().strip() == sha:
        print(f"Already pinned: {name}", flush=True)
        manifest[name] = {"repo": repo, "revision": sha, "local": str(destination.relative_to(ROOT))}
        continue
    url = f"https://api.github.com/repos/{repo}/zipball/{sha}"
    print(f"Fetching {repo}@{sha}", flush=True)
    response = requests.get(url, headers={"User-Agent": "IWD-research-pilot"}, timeout=(15, 120))
    response.raise_for_status()
    payload = response.content
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for member in archive.infolist():
            parts = PurePosixPath(member.filename).parts[1:]
            if not parts:
                continue
            if any(p in ("..", ".") or ":" in p or "\\" in p for p in parts):
                raise ValueError("Unsafe archive member")
            target = destination.joinpath(*parts).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError("Archive escapes destination")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(member))
    marker.write_text(sha)
    manifest[name] = {"repo": repo, "revision": sha, "archive_sha256": hashlib.sha256(payload).hexdigest(),
                      "local": str(destination.relative_to(ROOT))}
    write_json(ROOT / "reports" / "upstream.json", manifest)
    print(f"Ready: {name}", flush=True)
write_json(ROOT / "reports" / "upstream.json", manifest)

