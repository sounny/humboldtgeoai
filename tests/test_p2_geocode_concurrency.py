"""Concurrent geocoding: one shared 1 req/s limiter, ordered output, per-item errors."""

from __future__ import annotations

import threading

import pytest

from humboldt_geoai import geocode


class FakeClock:
    """Frozen clock that records every requested sleep instead of waiting."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []
        self._lock = threading.Lock()

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self.sleeps.append(seconds)


@pytest.fixture
def clock(monkeypatch):
    fake = FakeClock()
    limiter = geocode.RateLimiter(1.0, clock=fake.monotonic, sleep=fake.sleep)
    monkeypatch.setattr(geocode, "_NOMINATIM_LIMITER", limiter)
    return fake


@pytest.fixture
def provider(monkeypatch):
    """Replace the network call with a deterministic fake and count its invocations."""
    calls: list[str] = []
    lock = threading.Lock()

    def fake_search(query, *, timeout=5.0, bounding_box=None, language="en"):
        with lock:
            calls.append(query)
        if query.startswith("boom"):
            return geocode.GeocodeResult(None, None, None, error="TimeoutError: upstream timed out")
        if query.startswith("nowhere"):
            return geocode.GeocodeResult(None, None, None)
        return geocode.GeocodeResult(f"{query} (matched)", float(len(query)), -float(len(query)))

    monkeypatch.setattr(geocode, "_nominatim_search", fake_search)
    return calls


def _body_rows(table: str) -> list[list[str]]:
    return [[c.strip() for c in line.strip("|").split("|")] for line in table.splitlines()[2:]]


def test_rate_limiter_spaces_slots_by_interval():
    fake = FakeClock()
    limiter = geocode.RateLimiter(1.0, clock=fake.monotonic, sleep=fake.sleep)
    for _ in range(4):
        limiter.acquire()
    assert fake.sleeps == [1.0, 2.0, 3.0]


def test_rate_limiter_does_not_wait_after_idle_period():
    fake = FakeClock()
    limiter = geocode.RateLimiter(1.0, clock=fake.monotonic, sleep=fake.sleep)
    limiter.acquire()
    fake.now = 10.0
    limiter.acquire()
    assert fake.sleeps == []


def test_concurrent_geocoding_preserves_input_order(clock, provider):
    names = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"]
    table = geocode.geocode_locations("; ".join(names), max_workers=4)
    assert [row[0] for row in _body_rows(table)] == names


def test_concurrent_geocoding_goes_through_one_shared_limiter(clock, provider):
    names = [f"place{i}" for i in range(6)]
    geocode.geocode_locations("\n".join(names), max_workers=6)
    assert sorted(provider) == sorted(names)
    # Six distinct network lookups must occupy six consecutive one-second slots.
    assert sorted(clock.sleeps) == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_cache_hits_do_not_consume_rate_limit_slots(clock, provider):
    geocode.geocode_locations("alpha; bravo", max_workers=2)
    slots_after_first = len(clock.sleeps)
    calls_after_first = len(provider)
    second = geocode.geocode_locations("bravo; alpha; alpha", max_workers=3)
    assert len(provider) == calls_after_first
    assert len(clock.sleeps) == slots_after_first
    assert [row[0] for row in _body_rows(second)] == ["bravo", "alpha", "alpha"]


def test_duplicate_inputs_are_looked_up_once(clock, provider):
    geocode.geocode_locations("alpha; alpha; alpha", max_workers=3)
    assert provider == ["alpha"]


def test_per_item_errors_do_not_abort_other_rows_or_invent_coordinates(clock, provider):
    table = geocode.geocode_locations("alpha; boom one; nowhere land; bravo", max_workers=4)
    rows = _body_rows(table)
    assert [r[0] for r in rows] == ["alpha", "boom one", "nowhere land", "bravo"]
    assert rows[0][2] == "5.000000"
    assert rows[1][1].startswith("Error: TimeoutError")
    assert rows[1][2:] == ["", ""]
    assert rows[2][1:] == ["Not found", "", ""]
    assert rows[3][2] == "5.000000"


def test_errors_are_not_cached(clock, provider):
    geocode.geocode_locations("boom one", max_workers=1)
    geocode.geocode_locations("boom one", max_workers=1)
    assert provider == ["boom one", "boom one"]


def test_unexpected_worker_exception_becomes_item_error(clock, monkeypatch):
    def explode(query, **_kwargs):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(geocode, "_nominatim_search", explode)
    table = geocode.geocode_locations("alpha; bravo", max_workers=2)
    rows = _body_rows(table)
    assert all(row[1].startswith("Error: ") and row[2:] == ["", ""] for row in rows)


def test_get_coordinates_tuple_contract_is_unchanged(clock, provider):
    assert geocode.get_coordinates("alpha") == ("alpha (matched)", 5.0, -5.0)
    assert geocode.get_coordinates("boom one") == (None, None, None)
    assert geocode.get_coordinates("   ") == (None, None, None)


def test_max_workers_must_be_positive(clock, provider):
    table = geocode.geocode_locations("alpha", max_workers=0)
    assert _body_rows(table)[0][0] == "alpha"
