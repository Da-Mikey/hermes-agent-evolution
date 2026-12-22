"""Home credential files (~/.netrc, ~/.pgpass, …) are never delivered as media.

Backport of upstream 00a2a374317: the media-delivery denylist named credential DIRS under
$HOME but not the single-file credential stores there.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agent import file_safety
from gateway.platforms.base import BasePlatformAdapter


@pytest.mark.parametrize("basename", file_safety.HOME_CREDENTIAL_FILES)
def test_media_skips_home_credentials(tmp_path, monkeypatch, basename):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr("gateway.media_policy.media_delivery_strict", lambda: False)
    project = tmp_path / "project"
    project.mkdir()
    for directory in (tmp_path, project):
        (directory / basename).write_text("fixture")

    media, _ = BasePlatformAdapter.extract_media(
        f"MEDIA:{tmp_path / basename}\nMEDIA:{project / basename}\n"
    )
    assert [Path(path) for path, _ in media] == [(project / basename).resolve()]
