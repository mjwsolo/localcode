"""Trust the certificates this Mac trusts.

Python checks servers against its own list, so behind a company proxy that inspects traffic every download
failed although IT had installed the proxy's certificate in the Keychain. truststore asks macOS instead.
"""
from __future__ import annotations

import logging


def use_system_certificates() -> bool:
    """For the whole process: our downloads and the Hugging Face library. False when it stays on Python's list."""
    try:
        import truststore
        truststore.inject_into_ssl()
        return True
    except Exception as exc:  # noqa: BLE001 - public certificates still work without it
        logging.getLogger("localcode").warning("system certificates are not used: %s", type(exc).__name__)
        return False
