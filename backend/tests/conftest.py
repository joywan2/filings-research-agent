from pathlib import Path

import pytest

from app.retrieval.factory import FIXTURE_RAW_DIR


@pytest.fixture
def fixture_dir() -> Path:
    return FIXTURE_RAW_DIR


@pytest.fixture
def acme_2024_html(fixture_dir) -> str:
    return (fixture_dir / "ACME" / "2024.html").read_text()
