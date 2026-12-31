"""The sandbox RPC token check refuses what it cannot read, and never raises.

Backport of upstream 4497c687fec. Upstream's own test files for this module are not in our
tree, so this is a local spec covering the same cases.
"""

import json

from tools.code_execution_rpc import _rpc_token_ok

TOKEN = "test-rpc-token"


def test_correct_token_is_accepted():
    assert _rpc_token_ok({"token": TOKEN, "tool": "terminal", "args": {}}, TOKEN)


def test_empty_server_token_fails_closed():
    assert not _rpc_token_ok({"token": ""}, "")
    assert not _rpc_token_ok({"token": TOKEN}, "")


def test_requests_that_are_not_objects_are_refused_without_raising():
    for request in ([1], 5, None, "terminal", True):
        assert _rpc_token_ok(request, TOKEN) is False


def test_unencodable_or_non_text_tokens_are_refused_without_raising():
    # a lone surrogate has no UTF-8 encoding; a list is not text
    raw = json.loads('{"token": "\\ud800", "tool": "terminal", "args": {}}')
    assert _rpc_token_ok(raw, TOKEN) is False
    assert _rpc_token_ok({"token": [TOKEN]}, TOKEN) is False
