"""Shared test isolation.

Every test starts with a fresh default LayerStore, the process environment it started with, and no
outbound network access. Loopback connections stay allowed because some tests start a local server.
"""

from __future__ import annotations

import ipaddress
import os
import socket

import pytest

# Subprocess based tests (python -m humboldt_geoai...) must import the checkout even without an install.
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [_SRC, os.environ.get("PYTHONPATH")]))

from humboldt_geoai import geocode
from humboldt_geoai import layer_store
from humboldt_geoai import tool_common

_LOOPBACK_NAMES = {"localhost", "::1"}


def _is_loopback(host: object) -> bool:
    if isinstance(host, bytes):
        host = host.decode("ascii", "ignore")
    if not isinstance(host, str):
        return False
    if host in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def _isolate_global_state(monkeypatch):
    """Reset process-wide singletons and restore os.environ after each test."""
    saved_env = dict(os.environ)
    monkeypatch.setattr(layer_store, "_DEFAULT_STORE", None)
    geocode.clear_geocode_cache()
    monkeypatch.setitem(tool_common._PATH_POLICY, "opt_out", False)
    try:
        yield
    finally:
        geocode.clear_geocode_cache()
        os.environ.clear()
        os.environ.update(saved_env)
        layer_store._DEFAULT_STORE = None


@pytest.fixture(autouse=True)
def _block_outbound_network(monkeypatch):
    """Fail fast if a test tries to reach a non-loopback host instead of mocking the call."""
    real_connect = socket.socket.connect
    real_getaddrinfo = socket.getaddrinfo

    def guarded_connect(self, address, *args, **kwargs):
        if isinstance(address, tuple) and address and not _is_loopback(address[0]):
            raise RuntimeError(f"Test attempted outbound network access to {address[0]!r}; mock the call instead.")
        return real_connect(self, address, *args, **kwargs)

    def guarded_getaddrinfo(host, *args, **kwargs):
        if host is not None and not _is_loopback(host):
            raise RuntimeError(f"Test attempted DNS lookup for {host!r}; mock the call instead.")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    yield
