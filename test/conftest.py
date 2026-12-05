"""Keep unconfigured runtime components inside each test's deployment root."""

import pytest
from optimus.paths import DEFAULT_PATHS, managed_layout


@pytest.fixture(autouse=True)
def isolated_runtime_paths(tmp_path, monkeypatch):
    for section, values in managed_layout(tmp_path / "runtime").items():
        monkeypatch.setitem(DEFAULT_PATHS, section, values)
