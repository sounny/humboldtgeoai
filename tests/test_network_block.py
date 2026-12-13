"""The autouse guard in conftest.py must stop tests from reaching non-loopback hosts."""

import socket
import urllib.request

import pytest


def test_outbound_dns_lookup_is_blocked():
    with pytest.raises(RuntimeError, match="outbound|DNS lookup"):
        socket.getaddrinfo("example.com", 80)


def test_outbound_http_request_is_blocked():
    with pytest.raises((RuntimeError, OSError)):
        urllib.request.urlopen("http://example.com", timeout=1)


def test_loopback_connections_stay_allowed():
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            client.connect(listener.getsockname())
        finally:
            client.close()
    finally:
        listener.close()
