"""Unit tests for MegaBullBroker and SimBroker (fully offline via httpx.MockTransport)."""

from __future__ import annotations

from datetime import date

import httpx
import pytest

from niveshak.broker import (
    MEGABULL_HOST,
    AuthExpiredError,
    BrokerTimeoutError,
    BrokerValidationError,
    InstrumentAmbiguousError,
    InstrumentNotFoundError,
    MarketClosedError,
    MegaBullBroker,
    OrderRequest,
    SimBroker,
    api_key_fingerprint,
)


def _mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_megabull_host_fixed_and_api_key_header_only():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"] = str(req.url)
        seen["headers"] = dict(req.headers)
        return httpx.Response(200, json={
            "virtualMoney": 500000.0,
            "virtualMoneyBlocked": 0.0,
            "virtualMoneyLeft": 500000,
            "brokerage": 20,
            "premiumType": "FREE",
            "emailId": "user@example.com",
        })

    b = MegaBullBroker("test-secret-key", client=_mock_client(handler))
    acc = b.account()
    assert seen["url"] == f"{MEGABULL_HOST}/api/user/my"
    assert seen["headers"].get("api-key") == "test-secret-key"
    assert "authorization" not in {k.lower() for k in seen["headers"]}
    assert acc.available_cash == 500000.0
    assert acc.brokerage_per_order == 20.0
    assert api_key_fingerprint("test-secret-key") == b.key_fingerprint
    assert "test-secret-key" not in b.key_fingerprint


def test_megabull_401_raises_auth_expired():
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"status": "UNAUTHORIZED", "message": ["Invalid or expired API key"]})

    b = MegaBullBroker("expired-key", client=_mock_client(handler))
    with pytest.raises(AuthExpiredError):
        b.account()


def test_megabull_market_closed_400_raises_market_closed_error():
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"status": "BAD_REQUEST", "message": ["Market Closed!"]})

    b = MegaBullBroker("k", client=_mock_client(handler))
    with pytest.raises(MarketClosedError):
        b.place_order(OrderRequest(symbol="RELIANCE", instrument_token="738561", side="BUY", qty=1))


def test_megabull_post_timeout_never_retries():
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timed out waiting for response")

    b = MegaBullBroker("k", client=_mock_client(handler))
    with pytest.raises(BrokerTimeoutError):
        b.place_order(OrderRequest(symbol="TCS", instrument_token="2953217", side="BUY", qty=2))
    assert calls == 1


def test_megabull_order_response_parses_execution_type_not_mirrored_order_type():
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "id": 1042,
            "instrumentToken": "738561",
            "instrumentName": "RELIANCE",
            "executionType": "MKT",
            "qty": 5,
            "type": "BUY",
            "duration": "CNC",
            "orderType": "BUY",  # MegaBull mirrors side here!
            "price": 1280.5,
            "status": "COMPLETE",
            "createdTimestamp": "2026-12-28T09:30:12+05:30",
            "modifiedTimestamp": "2026-12-28T09:30:12+05:30",
        })

    b = MegaBullBroker("k", client=_mock_client(handler))
    order = b.place_order(OrderRequest(symbol="RELIANCE", instrument_token="738561", side="BUY", qty=5))
    assert order.order_id == 1042
    assert order.execution_type == "MKT"
    assert order.side == "BUY"
    assert order.status == "COMPLETE"
    assert order.price == 1280.5


def test_megabull_holdings_filters_zero_qty_closed_today_by_default():
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[
            {"instrumentToken": "1", "instrumentName": "RELIANCE", "qty": 10, "type": "LONG", "priceAvg": 1200.0, "pl": 0.0},
            {"instrumentToken": "2", "instrumentName": "TCS", "qty": 0, "type": "NEUTRAL", "priceAvg": 0.0, "pl": 450.0},
        ])

    b = MegaBullBroker("k", client=_mock_client(handler))
    open_h = b.holdings()
    assert len(open_h) == 1
    assert open_h[0].symbol == "RELIANCE"
    all_h = b.holdings(include_closed_today=True)
    assert len(all_h) == 2


def test_megabull_instruments_csv_disambiguates_and_rejects_ambiguous():
    csv_body = (
        "tradingSymbol,instrumentName,instrumentToken\n"
        "RELIANCE,RELIANCE INDUSTRIES,738561\n"
        "RELIANCE26DECFUT,RELIANCE DEC FUT,999001\n"
        "BHEL-EQ,BHEL,112129\n"
        "DUP,DUP NSE,1001\n"
        "DUP,DUP OTHER,1002\n"
    )

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/marketwatch/instruments":
            return httpx.Response(200, json={"downloadUrl": "https://megabull-open.s3.us-east-1.amazonaws.com/Instrument.csv"})
        return httpx.Response(200, text=csv_body)

    b = MegaBullBroker("k", client=_mock_client(handler))
    assert b.resolve_symbol("RELIANCE").token == "738561"
    assert b.resolve_symbol("BHEL").token == "112129"
    with pytest.raises(InstrumentAmbiguousError):
        b.resolve_symbol("DUP")
    with pytest.raises(InstrumentNotFoundError):
        b.resolve_symbol("UNKNOWNXYZ")


def test_megabull_bulk_cancel_and_day_report():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/order/bulk/cancel":
            return httpx.Response(200, json=[
                {"id": 101, "status": "SUCCESS", "instrumentName": "TCS", "msg": None},
                {"id": 102, "status": "FAILED", "instrumentName": None, "msg": "not pending"},
            ])
        if req.url.path.startswith("/api/report/monthly/day/"):
            return httpx.Response(200, json=[{
                "id": 55, "duration": "CNC", "instrumentName": "TCS",
                "qty": 3, "avgBuyPrice": 3500.0, "avgSellPrice": 3600.0, "pl": 300.0,
            }])
        return httpx.Response(404)

    b = MegaBullBroker("k", client=_mock_client(handler))
    cancels = b.cancel_orders([101, 102])
    assert [c.status for c in cancels] == ["SUCCESS", "FAILED"]
    rep = b.day_report(date(2026, 12, 28))
    assert len(rep) == 1 and rep[0].realized_pl == 300.0


def test_sim_broker_buy_sell_cash_and_no_shorting():
    prices = {"RELIANCE": 1000.0, "TCS": 4000.0}
    sim = SimBroker(initial_cash=50_000.0, brokerage_per_order=20.0, price_fn=prices.get)
    spec = sim.resolve_symbol("RELIANCE")
    o1 = sim.place_order(OrderRequest(symbol="RELIANCE", instrument_token=spec.token, side="BUY", qty=10))
    assert o1.status == "COMPLETE" and o1.price == 1000.0
    assert sim.account().total_cash == 39_980.0
    assert sim.holdings()[0].qty == 10

    prices["RELIANCE"] = 1100.0
    o2 = sim.place_order(OrderRequest(symbol="RELIANCE", instrument_token=spec.token, side="SELL", qty=10))
    assert o2.price == 1100.0
    assert sim.holdings() == []
    assert sim.account().total_cash == 50_960.0  # +1000 gain - 40 brokerage

    with pytest.raises(BrokerValidationError):
        sim.place_order(OrderRequest(symbol="RELIANCE", instrument_token=spec.token, side="SELL", qty=1))


def test_megabull_holdings_lazily_loads_token_map_to_avoid_reconcile_freeze():
    csv_body = "tradingSymbol,instrumentName,instrumentToken\nRELIANCE,RELIANCE INDUSTRIES LTD,738561\n"

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/holding/my":
            return httpx.Response(200, json=[{
                "instrumentToken": "738561",
                "instrumentName": "RELIANCE INDUSTRIES LTD",
                "qty": 5, "type": "LONG", "priceAvg": 1300.0, "avgBuyPrice": 1300.0, "pl": 0.0,
            }])
        if req.url.path == "/api/marketwatch/instruments":
            return httpx.Response(200, json={"downloadUrl": "https://megabull-open.s3.us-east-1.amazonaws.com/Instrument.csv"})
        return httpx.Response(200, text=csv_body)

    # Fresh broker calling holdings() BEFORE instruments() must still resolve symbol == "RELIANCE"
    b = MegaBullBroker("k", client=_mock_client(handler))
    hs = b.holdings()
    assert len(hs) == 1
    assert hs[0].symbol == "RELIANCE"
