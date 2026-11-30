import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, ROOT)


@pytest.fixture(autouse=True)
def project_root(monkeypatch):
    """Run every test from the project root, where the datasets and models live."""
    monkeypatch.chdir(ROOT)
