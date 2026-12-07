r"""Create or update the Hugging Face Space for Catalog Copilot.

This is the "normal URL" deployment: a named Space at
`https://huggingface.co/spaces/<user>/catalog-copilot`, served directly at
`https://<user>-catalog-copilot.hf.space`.

Authentication is deliberately out of band. Run `hf auth login` (or set
`HF_TOKEN`) first; this script never asks for or prints a token.

    .\.venv\Scripts\python.exe scripts\deploy_space.py --dry-run
    .\.venv\Scripts\python.exe scripts\deploy_space.py --repo catalog-copilot

The Space gets:
  - a generated README with the Gradio metadata Hugging Face needs;
  - the root app.py, requirements.txt and the catalog_copilot package;
  - data/reference/products.json and data/raw/images (the offline fallback);
  - GEMINI_API_KEY as a secret, read from the local .env or environment.

It does not upload data/processed, data/index, caches, tests or the virtualenv.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

SPACE_README = """---
title: Catalog Copilot
emoji: 🛍️
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.0.0
app_file: app.py
pinned: false
short_description: Multimodal catalogue search and a tool-calling agent
---

# Catalog Copilot

A 103-product catalogue with semantic search, a tool-calling agent, a LangGraph
router and four tools behind MCP.

- **Search** works without a key (hashing embeddings).
- **Agent** needs `GEMINI_API_KEY`, set as a Space secret.

Source and evaluation report:
<https://github.com/MomchilTodorov/catalog-copilot>
"""

IGNORE = shutil.ignore_patterns(
    "__pycache__",
    "*.pyc",
    ".pytest_cache",
    "*.log",
)


def stage(destination: Path) -> list[Path]:
    """Copy only what the Space needs at runtime."""
    (destination / "catalog_copilot").mkdir(parents=True)
    shutil.copytree(
        ROOT / "catalog_copilot",
        destination / "catalog_copilot",
        dirs_exist_ok=True,
        ignore=IGNORE,
    )
    shutil.copy2(ROOT / "app.py", destination / "app.py")
    shutil.copy2(ROOT / "requirements.txt", destination / "requirements.txt")
    (destination / "README.md").write_text(SPACE_README, encoding="utf-8")

    data = destination / "data"
    (data / "reference").mkdir(parents=True)
    shutil.copy2(ROOT / "data/reference/products.json", data / "reference/products.json")
    (data / "raw").mkdir(parents=True)
    shutil.copytree(
        ROOT / "data/raw/images",
        data / "raw/images",
        dirs_exist_ok=True,
        ignore=IGNORE,
    )
    return sorted(path for path in destination.rglob("*") if path.is_file())


def configure_space(api, repo_id: str, *, set_secret: bool) -> None:
    api.add_space_variable(repo_id, "CATALOG_PROVIDER", "gemini")
    api.add_space_variable(repo_id, "CATALOG_LLM_MODEL", "gemini-3.5-flash-lite")
    api.add_space_variable(repo_id, "CATALOG_OFFLINE", "0")
    if set_secret:
        key = os.getenv("GEMINI_API_KEY") or os.getenv("CATALOG_API_KEY")
        if not key:
            print("warning: no GEMINI_API_KEY in env/.env; Agent tab stays disabled")
        else:
            api.add_space_secret(repo_id, "GEMINI_API_KEY", key)
            print("set secret: GEMINI_API_KEY")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="catalog-copilot", help="Space repository name")
    parser.add_argument("--dry-run", action="store_true", help="Stage files and stop")
    parser.add_argument("--no-secret", action="store_true", help="Do not set GEMINI_API_KEY")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")

    with tempfile.TemporaryDirectory() as tmp:
        destination = Path(tmp)
        files = stage(destination)
        size = sum(path.stat().st_size for path in files)
        print(f"staged {len(files)} files, {size / 1_000_000:.1f} MB")
        for path in files[:8]:
            print(f"  {path.relative_to(destination)}")
        if len(files) > 8:
            print(f"  ... and {len(files) - 8} more")

        if args.dry_run:
            return 0

        try:
            from huggingface_hub import HfApi, whoami
        except ImportError:
            print("huggingface_hub is not installed: pip install huggingface_hub")
            return 2

        try:
            user = whoami()["name"]
        except Exception as exc:  # no token, expired token, no network
            print(f"not authenticated with Hugging Face: {type(exc).__name__}")
            print("\nRun this first, then rerun the script:")
            print(r"  .\.venv\Scripts\hf.exe auth login")
            print("or set HF_TOKEN in the environment (never paste it into chat).")
            return 2

        repo_id = f"{user}/{args.repo}"
        api = HfApi()
        url = api.create_repo(
            repo_id,
            repo_type="space",
            space_sdk="gradio",
            private=args.private,
            exist_ok=True,
        )
        print(f"Space: {url}")

        api.upload_folder(
            folder_path=destination,
            repo_id=repo_id,
            repo_type="space",
            commit_message="Deploy Catalog Copilot from the local repository",
        )
        configure_space(api, repo_id, set_secret=not args.no_secret)

        print(f"\nSpace page: https://huggingface.co/spaces/{repo_id}")
        print(f"App URL:    https://{user.lower()}-{args.repo}.hf.space")
        print("\nThe first build takes a minute or two. If the Agent tab is disabled,")
        print("check the GEMINI_API_KEY secret in the Space settings.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
