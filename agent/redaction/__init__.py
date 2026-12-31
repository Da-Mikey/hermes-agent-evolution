"""Redaction topic modules that outgrew ``agent/redact.py``.

``agent/redact.py`` stays the public entry point (``redact_sensitive_text`` and friends).

- ``array_params``: masks ``token[]=v`` query parameters in the strict URL pass.

Import the topic module directly; this package re-exports nothing.
"""

__all__: list[str] = []
