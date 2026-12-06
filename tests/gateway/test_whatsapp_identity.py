"""Tests for gateway.whatsapp_identity alias resolution path."""

import json

from gateway.whatsapp_identity import expand_whatsapp_aliases
from hermes_constants import pin_process_hermes_home


def test_aliases_resolve_on_modern_platforms_layout(tmp_path, monkeypatch):
    tmp_home = tmp_path / "hermes-home"
    mapping_dir = tmp_home / "platforms" / "whatsapp" / "session"
    mapping_dir.mkdir(parents=True, exist_ok=True)
    (mapping_dir / "lid-mapping-999999999999999.json").write_text(
        json.dumps("15551234567@s.whatsapp.net"),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(tmp_home))

    assert expand_whatsapp_aliases("999999999999999@lid") == {
        "999999999999999",
        "15551234567",
    }


def test_routed_profile_resolves_a_lid_from_the_bridge_launch_home(tmp_path, monkeypatch):
    """A routed profile's scope holds no ``lid-mapping-*`` files: the bridge writes them under
    the gateway's LAUNCH home. Resolving only the scoped dir left an allowlisted sender reading
    as a stranger and getting the pairing prompt (#135139)."""
    launch_home = tmp_path / "launch-home"
    launch_dir = launch_home / "platforms" / "whatsapp" / "session"
    launch_dir.mkdir(parents=True, exist_ok=True)
    (launch_dir / "lid-mapping-999999999999999.json").write_text(
        json.dumps("15551234567@s.whatsapp.net"),
        encoding="utf-8",
    )

    profile_home = tmp_path / "profiles" / "hestia"
    profile_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(profile_home))

    pin_process_hermes_home(launch_home)
    try:
        assert expand_whatsapp_aliases("999999999999999@lid") == {
            "999999999999999",
            "15551234567",
        }
    finally:
        pin_process_hermes_home(None)


def test_single_profile_install_is_unchanged_by_the_launch_home_probe(tmp_path, monkeypatch):
    """With no routing pin, scoped and launch dirs are the same, so the probe must not double-read
    or alter the result."""
    home = tmp_path / "hermes-home"
    mapping_dir = home / "platforms" / "whatsapp" / "session"
    mapping_dir.mkdir(parents=True, exist_ok=True)
    (mapping_dir / "lid-mapping-999999999999999.json").write_text(
        json.dumps("15551234567@s.whatsapp.net"),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    pin_process_hermes_home(None)

    assert expand_whatsapp_aliases("999999999999999@lid") == {
        "999999999999999",
        "15551234567",
    }
