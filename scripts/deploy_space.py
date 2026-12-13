"""Create/update the Hugging Face Space and sync LLM keys into its secrets (run by the deploy workflow)."""
import os
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

token, space = os.getenv("HF_TOKEN"), os.getenv("HF_SPACE")
if not token or not space:
    print("HF_TOKEN or HF_SPACE not set: skipping deploy")
    sys.exit(0)

api = HfApi(token=token)
# Note: since late 2026 Hugging Face only hosts Docker Spaces on free CPU for PRO accounts (HTTP 402 otherwise).
api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
for key in ("GEMINI_API_KEY", "GROQ_API_KEY", "NVIDIA_API_KEY"):
    if os.getenv(key):
        api.add_space_secret(space, key, os.environ[key])

FRONT = "---\ntitle: ShopSense\nemoji: 🛒\ncolorFrom: blue\ncolorTo: green\nsdk: docker\napp_port: 7860\npinned: false\n---\n\n"
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    for item in ("Dockerfile", ".dockerignore", "requirements.txt", "shopsense"):
        src = Path(item)
        (shutil.copytree if src.is_dir() else shutil.copy)(src, root / item)
    (root / "data").mkdir()
    for item in ("catalog.jsonl.gz", "extracted.jsonl.gz", "groups.json", "index", "price_history"):
        src = Path("data") / item
        (shutil.copytree if src.is_dir() else shutil.copy)(src, root / "data" / item)
    (root / "README.md").write_text(FRONT + Path("README.md").read_text())
    api.upload_folder(repo_id=space, repo_type="space", folder_path=tmp,
                      commit_message=f"deploy {os.getenv('GITHUB_SHA', 'local')[:7]}",
                      delete_patterns=["shopsense/**", "data/**"],
                      ignore_patterns=["**/__pycache__/**"])
print(f"deployed: https://huggingface.co/spaces/{space}")
