"""Checks this Git folder against file_manifest.json and lists what is missing or out of date.

Run in the Databricks Web Terminal (Git folder panel -> Web Terminal), from the Git folder root:
    python3 scripts/verify_files.py
Needs only Python. Exit code 1 if anything is missing or different.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USUALLY_EDITED_BY_DATABRICKS = set()  # the environment header Databricks adds is ignored by fingerprint(), so nothing needs excusing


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


def check(root, manifest):
    missing, different = [], []
    for rel, expected in manifest["files"].items():
        p = root / rel
        if not p.is_file():
            missing.append(rel)
        elif fingerprint(p) != expected:
            different.append(rel)
    return missing, different


def main():
    manifest_path = ROOT / "file_manifest.json"
    if not manifest_path.exists():
        print("file_manifest.json not found in", ROOT, "- upload it to the Git folder root first.")
        return 2
    manifest = json.loads(manifest_path.read_text())
    missing, different = check(ROOT, manifest)
    total = len(manifest["files"])
    print(f"Manifest made {manifest['generated_utc']} UTC, {total} files.\n")
    for rel in missing:
        print(f"MISSING    {rel}")
    for rel in different:
        note = "  (Databricks edits this one itself: usually fine)" if rel in USUALLY_EDITED_BY_DATABRICKS else "  (older or edited copy: upload the latest)"
        print(f"DIFFERENT  {rel}{note}")
    print(f"\n{total - len(missing) - len(different)} of {total} files are up to date.")
    if manifest["github_only"]:
        print("\nPaste these on GitHub (hidden folders cannot be uploaded in Databricks), then check them there:")
        for rel in manifest["github_only"]:
            print("  ", rel)
    real_problems = missing or [d for d in different if d not in USUALLY_EDITED_BY_DATABRICKS]
    print("\nAll good." if not real_problems else "\nUpload the files listed above, then run this again.")
    return 1 if real_problems else 0


if __name__ == "__main__":
    sys.exit(main())
