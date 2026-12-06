"""Shared TLS context for outbound HTTP clients.

httpx builds a new SSL context, and reloads the CA bundle, for every client it
creates. The service opens several short-lived clients per request (most of
them answered from the cache), so loading the bundle once and sharing it
removes about a second of latency per request on a loaded machine without
changing what is verified.
"""
from __future__ import annotations

import ssl
from functools import lru_cache

import certifi


@lru_cache(maxsize=1)
def shared_ssl_context() -> ssl.SSLContext:
    return ssl.create_default_context(cafile=certifi.where())
