from datetime import UTC, datetime, timedelta

import pytest

from niveshak.data.router import CircuitBreaker, NoData, Provider, Router


def make_router(store, ttl=24, failures=2):
    return Router(store, CircuitBreaker(store, failures=failures, cooldown_min=15), {"prices": ttl})


def boom():
    raise ConnectionError("down")


def test_falls_back_to_next_provider_and_records_warning(store):
    env = make_router(store).fetch("prices", "TCS", [Provider("a", boom), Provider("b", lambda: [1, 2])])
    assert env.data == [1, 2] and env.source == "b"
    assert any("a: failed" in w for w in env.warnings)


def test_fresh_cache_short_circuits_providers(store):
    r = make_router(store)
    r.fetch("prices", "TCS", [Provider("a", lambda: [1])])
    env = r.fetch("prices", "TCS", [Provider("a", boom)])
    assert env.data == [1] and env.source == "a (cache)" and not env.stale


def test_stale_cache_served_when_all_providers_fail(store):
    r = make_router(store, ttl=0)
    r.fetch("prices", "TCS", [Provider("a", lambda: [1])])
    env = r.fetch("prices", "TCS", [Provider("a", boom)])
    assert env.data == [1] and env.stale and "stale cache" in env.source


def test_unavailable_returns_none_not_exception(store):
    env = make_router(store).fetch("prices", "X", [Provider("a", boom)])
    assert env.data is None and not env.ok


def test_breaker_opens_after_failures_and_skips(store):
    r = make_router(store, ttl=0, failures=2)
    for _ in range(2):
        r.fetch("prices", "X", [Provider("a", boom)])
    calls = []
    env = r.fetch("prices", "X", [Provider("a", lambda: calls.append(1) or [1])])
    assert calls == [] and "circuit open" in env.warnings[0]


def test_breaker_resets_after_cooldown(store):
    breaker = CircuitBreaker(store, failures=1, cooldown_min=15)
    breaker.failure("a", "err")
    assert breaker.is_open("a")
    store.save_health("a", open_until=datetime.now(UTC) - timedelta(minutes=1))
    assert not breaker.is_open("a")


def test_empty_result_is_nodata_and_does_not_trip_breaker(store):
    r = make_router(store, failures=1)
    env = r.fetch("prices", "X", [Provider("a", lambda: []), Provider("b", lambda: [5])])
    assert env.data == [5]
    assert store.health("a")["consecutive_failures"] == 0


def test_validator_rejection_counts_as_failure(store):
    def reject(_):
        raise ValueError("too short")

    env = make_router(store).fetch("prices", "X", [Provider("a", lambda: [1])], validate=reject)
    assert env.data is None and "too short" in env.warnings[0]


def test_nodata_exception_skips_provider(store):
    def nodata():
        raise NoData("nothing")

    env = make_router(store).fetch("prices", "X", [Provider("a", nodata), Provider("b", lambda: {"k": 1})])
    assert env.data == {"k": 1}


@pytest.mark.parametrize("bad", [None, {}, ""])
def test_none_like_results_fall_through(store, bad):
    env = make_router(store).fetch("prices", "X", [Provider("a", lambda: bad), Provider("b", lambda: [1])])
    assert env.source == "b"


def test_safe_cache_codec_roundtrips_and_rejects_pickle(store):
    from datetime import date

    import pandas as pd

    from niveshak.data.cache import cache_table, safe_cache_key
    from niveshak.data.http import validate_public_url
    from niveshak.models import NewsItem

    df = pd.DataFrame({"Close": [100.5, float("nan")]}, index=pd.DatetimeIndex(["2026-01-01", "2026-01-02"]))
    payload = {
        "df": df,
        "series": pd.Series([1.0, 2.0], index=[date(2026, 1, 1), date(2026, 1, 2)]),
        "items": [NewsItem(title="Order win", url="https://nseindia.com/x.pdf")],
        "as_of": date(2026, 1, 2),
    }
    store.put("test:complex", "test", "unit", payload, date(2026, 1, 2))
    got = store.get("test:complex")
    assert got is not None and isinstance(got.data["df"].index, pd.DatetimeIndex)
    assert got.data["items"][0].title == "Order win" and got.data["as_of"] == date(2026, 1, 2)

    # Legacy pickled blobs are rejected safely as cache misses (never unpickled).
    with store.engine.begin() as c:
        c.execute(cache_table.update().where(cache_table.c.key == "test:complex").values(payload=b"\x80\x04\x95legacy"))
    assert store.get("test:complex") is None

    long_key = safe_cache_key("transcript", "https://example.com/" + "a" * 300)
    assert len(long_key) <= 255
    for bad_url in ("-", "javascript:alert(1)", "http://127.0.0.1/secret", "http://169.254.169.254/latest"):
        with pytest.raises(ValueError):
            validate_public_url(bad_url)

    # pd.NaT and pd.NA inside DataFrames/dicts must round-trip cleanly as None (never trigger permanent cache-miss loop).
    df_nat = pd.DataFrame({"sym": ["A", "B"], "dt": [date(2026, 1, 1), pd.NaT], "x": [1, pd.NA]})
    store.put("test:nat", "test", "unit", df_nat, date(2026, 1, 2))
    got_nat = store.get("test:nat")
    assert got_nat is not None and got_nat.data["dt"].iloc[0] == date(2026, 1, 1) and got_nat.data["dt"].iloc[1] is None

    # SSRF redirect guard: public URL redirecting to 127.0.0.1 must be blocked before fetching the redirect target.
    from niveshak.data.http import HttpClient

    class _RedirResp:
        status_code = 302
        headers = {"Location": "http://127.0.0.1/admin"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    cli = HttpClient()
    cli.session.get = lambda u, **kw: _RedirResp()
    with pytest.raises(ValueError, match="non-public"):
        cli.get_bytes_limited("https://93.184.216.34/file.pdf")


def test_http_client_shared_429_cooldown_pauses_same_host_only(monkeypatch):
    import niveshak.data.http as http_mod

    slept: list[float] = []
    now = [100.0]
    monkeypatch.setattr(http_mod.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(http_mod.time, "sleep", lambda s: (slept.append(s), now.__setitem__(0, now[0] + s)))
    monkeypatch.setattr(http_mod.random, "uniform", lambda a, b: 0.25)

    class _Resp:
        def __init__(self, code, headers=None):
            self.status_code = code
            self.headers = headers or {}

    cli = http_mod.HttpClient(min_interval_s={"www.screener.in": 3.0})
    cli._note_429("www.screener.in", _Resp(429, {"Retry-After": "12"}))
    # Unrelated host is NOT blocked by Screener's 429 cooldown
    cli._throttle("www.nseindia.com")
    assert slept == []
    # Next request to Screener waits out the shared 12 + 0.25s cooldown
    cli._throttle("www.screener.in")
    assert slept == [pytest.approx(12.25)]
    # Subsequent request to Screener respects min_interval + jitter (3.0 + 0.25s)
    cli._throttle("www.screener.in")
    assert slept[-1] == pytest.approx(3.25)


def test_strict_news_falls_through_a_wrong_company_answer_and_is_cached_apart(store, monkeypatch):
    from niveshak.data.providers import news
    from niveshak.data.service import DataService
    from niveshak.models import NewsItem

    monkeypatch.setattr(news, "bing", lambda *_: [NewsItem(title="Bank of India reports fraud")])
    monkeypatch.setattr(news, "et_markets", lambda *_: [NewsItem(title="Bank of Maharashtra hit by cyber attack")])
    ds = DataService(store=store)
    loose = ds.news("Bank of Maharashtra", "MAHABANK")  # unchanged behaviour, used by the Trading Kernel
    strict = ds.news("Bank of Maharashtra", "MAHABANK", strict=True)
    assert [i.title for i in loose.data] == ["Bank of India reports fraud"]
    assert [i.title for i in strict.data] == ["Bank of Maharashtra hit by cyber attack"]
    assert ds.news("Bank of Maharashtra", "MAHABANK").data[0].title == "Bank of India reports fraud"
