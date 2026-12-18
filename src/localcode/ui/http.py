"""Local service requests never go through an inherited network proxy."""
from __future__ import annotations

import urllib.request
from urllib.parse import urlsplit


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is never followed: urllib would resend the control token or
    server key to wherever the Location header points. The 3xx surfaces as an
    HTTPError instead."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def local_urlopen(request, *, timeout=1):
    url = request.full_url if isinstance(request, urllib.request.Request) else request
    if urlsplit(url).hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Local service requests require a loopback address")
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect).open(request, timeout=timeout)


def health_phase(port: int, timeout: float = 1.0) -> str | None:
    """llama-server's /health: "ok" when it serves, "loading" while it answers
    503 (still reading the model), None when nothing answers yet."""
    import urllib.error
    try:
        with local_urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout) as r:
            return "ok" if r.status == 200 else None
    except urllib.error.HTTPError as error:
        return "loading" if error.code == 503 else None
    except Exception:  # noqa: BLE001
        return None


def bypass_local_proxies(env: dict[str, str]) -> None:
    entries = []
    for name in ("NO_PROXY", "no_proxy"):
        entries.extend(part.strip() for part in env.get(name, "").split(",") if part.strip())
    value = ",".join(dict.fromkeys([*entries, "127.0.0.1", "localhost", "::1"]))
    env["NO_PROXY"] = env["no_proxy"] = value
