"""The upload checker must notice missing, edited and Windows-line-ending files, and must not flag identical ones."""
import importlib.util
import json
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_verify_finds_missing_different_and_ignores_line_endings(tmp_path):
    make, verify = load("make_manifest"), load("verify_files")
    src = tmp_path / "src"
    (src / "notebooks").mkdir(parents=True)
    (src / ".github" / "workflows").mkdir(parents=True)
    (src / "__pycache__").mkdir()
    (src / "a.py").write_text("print(1)\nprint(2)\n")
    (src / "notebooks" / "b.py").write_text("x = 1\n")
    (src / "gone.py").write_text("later\n")
    (src / ".github" / "workflows" / "t.yml").write_text("name: t\n")
    (src / "__pycache__" / "junk.pyc").write_bytes(b"\x00")
    manifest = make.build(src)
    assert set(manifest["files"]) == {"a.py", "notebooks/b.py", "gone.py"}
    assert list(manifest["github_only"]) == [".github/workflows/t.yml"]

    copy = tmp_path / "databricks"
    (copy / "notebooks").mkdir(parents=True)
    (copy / "a.py").write_bytes(b"print(1)\r\nprint(2)\r\n")      # same file saved with Windows line endings
    (copy / "notebooks" / "b.py").write_text("x = 2\n")             # edited
    missing, different = verify.check(copy, json.loads(json.dumps(manifest)))
    assert missing == ["gone.py"] and different == ["notebooks/b.py"]


def test_environment_header_added_by_databricks_is_ignored_but_real_edits_are_not(tmp_path):
    make, verify = load("make_manifest"), load("verify_files")
    mine = b"# Databricks notebook source\n# MAGIC %md\n# MAGIC hello\n\n# COMMAND ----------\nx = 1\n"
    header = b"# Databricks notebook source\n# /// script\n# [tool.databricks.environment]\n# environment_version = \"6\"\n# ///\n"
    theirs = header + mine.split(b"\n", 1)[1]
    with_deps = (b"# Databricks notebook source\n# /// script\n# [tool.databricks.environment]\n# environment_version = \"2\"\n"
                 b"# dependencies = [\n#   \"pg8000\",\n# ]\n# ///\n") + mine.split(b"\n", 1)[1]
    for mod in (make, verify):
        assert mod.normalize(mine) == mod.normalize(theirs) == mod.normalize(theirs.replace(b"\n", b"\r\n"))
        assert mod.normalize(with_deps) != mod.normalize(mine)            # our own header (has dependencies) is kept, so edits to it show
        assert mod.normalize(theirs.replace(b"x = 1", b"x = 2")) != mod.normalize(mine)   # a real change still shows
    assert make.normalize(theirs) == verify.normalize(theirs)
