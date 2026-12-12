"""Cross-origin redirects must drop the credential on every relay/A2A HTTP path.

Backport of upstream ``61b57a7ee04`` (v1.0.1 window): the relay connector POSTs,
the relay media upload/download and the A2A peer client all sent a bearer through
raw ``urllib.request.urlopen``, whose default redirect handler copies
``Authorization`` onto whatever host a 3xx names. A connector or peer that
redirects — or is itself controlled, or sits behind a hijacked DNS answer — got
the gateway's relay bearer.

These tests are end-to-end against two real loopback origins, so they assert the
wire behaviour rather than the presence of an import: the same-origin control
proves the credential is still delivered where it belongs, which is what makes a
green cross-origin assertion meaningful.
"""

from __future__ import annotations

import http.server
import threading
from typing import Dict, List

import pytest

BEARER = "SECRET-RELAY-BEARER-DO-NOT-FORWARD"


def _make_handler(state: Dict[str, object]):
    """One handler class per server, so each keeps its own record and redirect."""

    class _Recorder(http.server.BaseHTTPRequestHandler):
        def _handle(self) -> None:
            cast_seen: List[str] = state["seen"]  # type: ignore[assignment]
            cast_seen.append(self.headers.get("Authorization", ""))
            redirect_to = str(state["redirect_to"] or "")
            if redirect_to and int(state["redirects_left"]) > 0:  # type: ignore[arg-type]
                state["redirects_left"] = int(state["redirects_left"]) - 1  # type: ignore[arg-type]
                self.send_response(302)
                self.send_header("Location", redirect_to)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body: bytes = state["body"]  # type: ignore[assignment]
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = _handle
        do_POST = _handle

        def log_message(self, *_args) -> None:  # keep pytest output clean
            return

    return _Recorder


class _Server:
    def __init__(self) -> None:
        self.state: Dict[str, object] = {"seen": [], "redirect_to": "", "redirects_left": 0, "body": b'{"id": "m1"}'}
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self.state))
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_Server":
        self.thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def seen(self) -> List[str]:
        return self.state["seen"]  # type: ignore[return-value]

    def redirect_to(self, url: str, *, times: int = 1) -> None:
        self.state["redirect_to"] = url
        self.state["redirects_left"] = times

    def respond_with(self, body: bytes) -> None:
        self.state["body"] = body


@pytest.fixture
def origins():
    """(first origin, redirect target) — same host, different ports = different origins."""
    with _Server() as first, _Server() as second:
        yield first, second


# ─────────────────────────── relay connector POST ───────────────────────────


def test_json_post_drops_bearer_on_cross_origin_redirect(origins):
    from gateway.relay import _json_post

    first, second = origins
    first.redirect_to(f"{second.url}/relay/policy")
    _json_post(f"{first.url}/relay/policy", BEARER, {"tenant": "t1"}, timeout=5.0)

    assert len(first.seen) == 1 and len(second.seen) == 1, (first.seen, second.seen)
    assert first.seen[0] == f"Bearer {BEARER}"
    assert second.seen[0] == "", "relay bearer was forwarded across origins"


def test_json_post_keeps_bearer_on_same_origin_redirect(origins):
    """Control: the sanitizer must strip credentials cross-origin only."""
    from gateway.relay import _json_post

    first, _second = origins
    first.redirect_to(f"{first.url}/relay/policy?retry=1")
    _json_post(f"{first.url}/relay/policy", BEARER, {"tenant": "t1"}, timeout=5.0)

    assert len(first.seen) == 2, first.seen
    assert all(h == f"Bearer {BEARER}" for h in first.seen), first.seen


# ────────────────────────────── relay media ────────────────────────────────


@pytest.mark.asyncio
async def test_media_download_drops_bearer_on_cross_origin_redirect(origins):
    from gateway.relay.media import RelayMediaClient

    first, second = origins
    first.redirect_to(f"{second.url}/relay/media/stolen")
    first.respond_with(b"\x89PNG")
    second.respond_with(b"\x89PNG")

    client = RelayMediaClient(first.url, "gw1", "sec")
    assert client.is_relay_media_url(f"{first.url}/relay/media/aa11") is True
    await client.download(f"{first.url}/relay/media/aa11")

    assert len(first.seen) == 1 and len(second.seen) == 1, (first.seen, second.seen)
    assert first.seen[0].startswith("Bearer "), "re-host download lost its bearer"
    assert second.seen[0] == "", "relay media bearer was forwarded across origins"


@pytest.mark.asyncio
async def test_media_upload_drops_bearer_on_cross_origin_redirect(origins, tmp_path):
    from gateway.relay.media import RelayMediaClient

    first, second = origins
    first.redirect_to(f"{second.url}/relay/media")
    second.respond_with(b'{"id": "abc123"}')

    payload = tmp_path / "note.txt"
    payload.write_bytes(b"hello")

    client = RelayMediaClient(first.url, "gw1", "sec")
    await client.upload(str(payload), mime="text/plain")

    assert len(first.seen) == 1 and len(second.seen) == 1, (first.seen, second.seen)
    assert first.seen[0].startswith("Bearer ")
    assert second.seen[0] == "", "relay media bearer was forwarded across origins"


# ──────────────────────────────── A2A peer ─────────────────────────────────


def test_a2a_http_json_drops_bearer_on_cross_origin_redirect(origins):
    from plugins.platforms.a2a.tools import _http_json

    first, second = origins
    first.redirect_to(f"{second.url}/.well-known/agent.json")
    second.respond_with(b'{"name": "peer"}')

    headers = {"Authorization": f"Bearer {BEARER}", "Accept": "application/json"}
    _http_json(f"{first.url}/.well-known/agent.json", headers, 5, "GET")

    assert len(first.seen) == 1 and len(second.seen) == 1, (first.seen, second.seen)
    assert first.seen[0] == f"Bearer {BEARER}"
    assert second.seen[0] == "", "A2A peer bearer was forwarded across origins"
