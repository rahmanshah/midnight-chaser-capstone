"""Every notebook must at least be valid Python (cells are separated by '# COMMAND ----------' comments)."""
import ast
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.py"))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_is_valid_python(path):
    src = path.read_text()
    assert src.startswith("# Databricks notebook source")
    ast.parse(src)


def test_all_five_notebooks_are_present():
    assert [p.name[:2] for p in NOTEBOOKS] == ["01", "02", "03", "04", "05"]
