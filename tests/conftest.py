"""Keep local server credentials and model providers out of tests."""

import os

import pytest


@pytest.fixture(scope="session", autouse=True)
def isolated_environment():
    with pytest.MonkeyPatch.context() as patch:
        for name in tuple(os.environ):
            if name.startswith("RAG_"):
                patch.delenv(name)
        yield
