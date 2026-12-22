"""Fetch the official model files into the workspace."""
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parent

for model in ("Qwen3-ASR-0.6B", "Qwen3.5-0.8B"):
    repo = f"Qwen/{model}"
    destination = ROOT / "models" / model
    revision_file = destination / "revision.txt"
    if revision_file.exists() and (destination / "config.json").exists() and any(destination.glob("*.safetensors")):
        print(f"Already installed: {repo}", flush=True)
        continue
    revision = revision_file.read_text().strip() if revision_file.exists() else HfApi().model_info(repo).sha
    snapshot_download(
        repo_id=repo,
        revision=revision,
        local_dir=destination,
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt", "LICENSE"],
        max_workers=2,
    )
    revision_file.write_text(revision + "\n", encoding="ascii")
    print(f"Ready: {repo} at {revision}", flush=True)
