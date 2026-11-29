"""Every pin site for the MCP client must agree (#474).

The MCP client SDK is pinned in four places: the ``dev``, ``mcp`` and ``computer-use``
extras in ``pyproject.toml`` and ``LAZY_DEPS["tool.computer_use"]`` in
``tools/lazy_deps.py``. They resolve independently, so a partial bump leaves a path
that can reinstate the version the advisory covers — and ``pyproject.toml`` has no way
to express "these four are one version".

Five published GHSA ranges cover ``mcp 2.0.0`` (all patched at or below 2.3.0), so
anything below 2.3.0 here regresses the same finding.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from packaging.version import Version

from tools.lazy_deps import LAZY_DEPS

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = REPO_ROOT / "pyproject.toml"
_MCP_FLOOR = Version("2.3.0")
_EXTRAS = ("dev", "mcp", "computer-use")


def _pins(requirements):
    """{distribution: version} for the exact name==version pins in a requirement list."""
    out = {}
    for req in requirements:
        name, sep, version = req.partition("==")
        if sep and ";" not in version:
            out[name] = version
    return out


@pytest.fixture(scope="module")
def sites():
    extras = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    found = {f"pyproject[{extra}]": _pins(extras[extra]) for extra in _EXTRAS}
    found["lazy_deps[tool.computer_use]"] = _pins(LAZY_DEPS["tool.computer_use"])
    return found


def test_mcp_pin_is_identical_at_every_site(sites):
    versions = {site: pins["mcp"] for site, pins in sites.items() if "mcp" in pins}
    assert len(versions) == len(sites), f"a pin site lost its mcp pin: {sites}"
    assert len(set(versions.values())) == 1, f"mcp pins disagree: {versions}"


def test_mcp_pin_is_at_or_above_the_advisory_floor(sites):
    for site, pins in sites.items():
        assert Version(pins["mcp"]) >= _MCP_FLOOR, f"{site} pins mcp {pins['mcp']}"


def test_httpx2_pin_is_identical_at_every_site(sites):
    """mcp 2.3.0 requires httpx2>=2.10.0, so the coupled pin moves with it."""
    versions = {site: pins["httpx2"] for site, pins in sites.items() if "httpx2" in pins}
    assert len(versions) == len(sites), f"a pin site lost its httpx2 pin: {sites}"
    assert len(set(versions.values())) == 1, f"httpx2 pins disagree: {versions}"
