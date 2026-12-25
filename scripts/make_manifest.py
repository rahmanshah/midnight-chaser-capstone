"""Writes file_manifest.json: a SHA-256 fingerprint of every repo file, so scripts/verify_files.py can tell which files
in the Databricks Git folder are missing or out of date. Run from anywhere:  python3 scripts/make_manifest.py"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "screenshots", ".databricks"}
SKIP_FILES = {"file_manifest.json", ".gitkeep", ".DS_Store"}
GITHUB_ONLY = (".github/",)  # hidden folder: cannot be uploaded in Databricks, paste it on GitHub instead


def normalize(data):
    """Bytes to compare: Windows line endings made Unix, and the environment header that Databricks adds to a notebook
    when you open or run it removed. The header is only removed when it holds no `dependencies` (our own headers do)."""
    text = data.replace(b"\r\n", b"\n").decode("utf-8", errors="replace")
    start = "# Databricks notebook source\n# /// script\n"
    if text.startswith(start):
        end = text.find("\n# ///\n", len(start) - 1)
        block = text[len(start):end] if end != -1 else ""
        if end != -1 and "environment_version" in block and "dependencies" not in block:
            text = "# Databricks notebook source\n" + text[end + len("\n# ///\n"):]
    return text.encode("utf-8")


def fingerprint(path):
    return hashlib.sha256(normalize(path.read_bytes())).hexdigest()


def build(root=ROOT):
    files, github_only = {}, {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if not p.is_file() or p.suffix == ".pyc" or p.name in SKIP_FILES or set(p.relative_to(root).parts[:-1]) & SKIP_DIRS:
            continue
        (github_only if rel.startswith(GITHUB_ONLY) else files)[rel] = fingerprint(p)
    return {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": files, "github_only": github_only}


if __name__ == "__main__":
    manifest = build()
    (ROOT / "file_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"{len(manifest['files'])} files + {len(manifest['github_only'])} GitHub-only files written to file_manifest.json")
