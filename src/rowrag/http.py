"""Tiny JSON-over-HTTP helpers built on urllib (no third-party dependency).

Corporate networks
* urllib honours HTTP_PROXY / HTTPS_PROXY, but loopback addresses (a local Ollama) always bypass the
  proxy: sending local model traffic through a corporate proxy never works and leaks prompts.
* Some TLS-inspecting proxies present a CA certificate that Python 3.13+ rejects under its strict X.509
  profile ("Basic Constraints of CA cert not marked critical"). The proper fix is
  ``SSL_CERT_FILE=<your corporate CA bundle>``; as a fallback ``ROWRAG_TLS_RELAX_STRICT=1`` keeps chain
  and hostname verification but drops only the strict profile.
"""
from __future__ import annotations

import ipaddress
import json
import os
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from functools import lru_cache
from typing import Iterator

USER_AGENT = "rowrag/0.1 (+https://github.com/)"


@lru_cache(maxsize=2)
def _context(relax_strict: bool) -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    if relax_strict:
        ctx.verify_flags &= ~ssl.VERIFY_X509_STRICT
    return ctx


def ssl_context() -> ssl.SSLContext:
    return _context(os.environ.get("ROWRAG_TLS_RELAX_STRICT", "").strip().lower() in ("1", "true", "yes"))


def _is_loopback(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def open_url(req: urllib.request.Request, timeout: float):
    """urlopen with our TLS context; loopback targets go direct, everything else follows the proxy settings."""
    handlers: list = [urllib.request.HTTPSHandler(context=ssl_context())]
    if _is_loopback(req.full_url):
        handlers.insert(0, urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers).open(req, timeout=timeout)


class HttpError(RuntimeError):
    def __init__(self, status: int, url: str, body: str = "") -> None:
        super().__init__(f"HTTP {status} for {url}: {body[:300]}")
        self.status, self.url, self.body = status, url, body


class BackendError(RuntimeError):
    """A model server could not be reached or rejected the request."""


def explain_ollama(exc: HttpError, host: str, model: str) -> str:
    """Turn a transport error into the command that fixes it."""
    if exc.status == 0:
        return f"Cannot reach Ollama at {host}. Start it with `ollama serve` or set OLLAMA_HOST. ({exc})"
    if exc.status == 404:
        return f"Ollama does not have the model {model!r}. Run: ollama pull {model}"
    return str(exc)


def _hint(exc: Exception) -> str:
    text = str(exc)
    if _is_tls_failure(exc):
        text += (" -- behind a TLS-inspecting proxy? Point SSL_CERT_FILE at your corporate CA bundle, "
                 "or set ROWRAG_TLS_RELAX_STRICT=1")
    return text


def _is_tls_failure(exc: Exception) -> bool:
    return isinstance(exc, ssl.SSLError) or isinstance(getattr(exc, "reason", None), ssl.SSLError)


def post_json(url: str, payload: dict, *, headers: dict | None = None,
              timeout: float = 120.0, retries: int = 2) -> dict:
    data = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "User-Agent": USER_AGENT, **(headers or {})}
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
            with open_url(req, timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise HttpError(exc.code, url, body) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if attempt < retries and not _is_tls_failure(exc):
                time.sleep(1.5 * (attempt + 1))
                continue
            raise HttpError(0, url, _hint(exc)) from None
    raise HttpError(0, url, "retries exhausted")


def post_lines(url: str, payload: dict, *, headers: dict | None = None, timeout: float = 600.0) -> Iterator[str]:
    """POST and yield the response body line by line (NDJSON / server-sent events)."""
    data = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "User-Agent": USER_AGENT, **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
    try:
        with open_url(req, timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if line:
                    yield line
    except urllib.error.HTTPError as exc:
        raise HttpError(exc.code, url, exc.read().decode("utf-8", "replace")) from None
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise HttpError(0, url, _hint(exc)) from None


def default_fetch(url: str, headers: dict | None = None, timeout: float = 60.0) -> tuple[int, bytes, dict]:
    """GET returning (status, body, response headers) without raising on 4xx/5xx."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    try:
        with open_url(req, timeout) as resp:
            return resp.status, resp.read(), dict(resp.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), dict(exc.headers or {})
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise HttpError(0, url, _hint(exc)) from None
