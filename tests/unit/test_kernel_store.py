"""Unit tests for multi-book BookStore, reconciliation, locks, and idempotent Trader."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from niveshak.broker import (
    AuthExpiredError,
    BrokerOrder,
    BrokerTimeoutError,
    OrderRequest,
    SimBroker,
)
from niveshak.data.cache import Store
from niveshak.kernel.store import BookStore, KernelLockError, kernel_lock
from niveshak.kernel.trader import IST, Trader


def _make_store(tmp_path: Path) -> BookStore:
    st = Store(f"sqlite:///{tmp_path / 'kernel_test.db'}")
    return BookStore(st)


def _mkt_time(d: date = date(2026, 12, 28), hour: int = 9, minute: int = 35) -> datetime:
    return datetime(d.year, d.month, d.day, hour, minute, tzinfo=IST)


def test_fifo_lots_tax_and_multi_book_isolation(tmp_path: Path):
    bs = _make_store(tmp_path)
    bs.ensure_book("niveshak_swarm", kind="megabull", initial_capital=500_000.0)
    bs.ensure_book("rules_only", kind="sim", initial_capital=500_000.0)

    bs.record_buy_fill(
        "niveshak_swarm", symbol="TCS", industry="IT", qty=5,
        fill_price=3000.0, fill_date=date(2025, 1, 10), stop_price=2700.0, brokerage_rs=20.0,
    )
    bs.record_buy_fill(
        "niveshak_swarm", symbol="TCS", industry="IT", qty=5,
        fill_price=3200.0, fill_date=date(2026, 6, 1), stop_price=2900.0, brokerage_rs=20.0,
    )
    # Trailing stop only moves up
    bs.update_trailing_stop("niveshak_swarm", "TCS", 2800.0)
    lots = bs.open_lots("niveshak_swarm", "TCS")
    assert lots[0]["stop_price"] == 2800.0
    assert lots[1]["stop_price"] == 2900.0  # did NOT drop from 2900 -> 2800

    # Sell 7 shares on 2026-12-28: consumes 5 LTCG lot + 2 STCG lot FIFO
    realized = bs.record_sell_fill(
        "niveshak_swarm", symbol="TCS", qty=7,
        fill_price=4000.0, fill_date=date(2026, 12, 28), brokerage_rs=20.0,
    )
    assert len(realized) == 2
    assert realized[0]["qty"] == 5 and realized[0]["is_ltcg"] is True and realized[0]["gross_gain"] == 5000.0
    assert realized[1]["qty"] == 2 and realized[1]["is_ltcg"] is False and realized[1]["gross_gain"] == 1600.0
    assert bs.open_qty_map("niveshak_swarm") == {"TCS": 3}
    assert bs.open_qty_map("rules_only") == {}
    assert bs.get_book("rules_only")["cash"] == 500_000.0


def test_reconcile_freezes_split_mismatch_and_accept_broker_recovers(tmp_path: Path):
    bs = _make_store(tmp_path)
    bs.ensure_book("niveshak_swarm", kind="megabull", initial_capital=500_000.0)
    bs.record_buy_fill(
        "niveshak_swarm", symbol="BHEL", industry="Capital Goods", qty=10,
        fill_price=500.0, fill_date=date(2026, 10, 1), stop_price=400.0, brokerage_rs=20.0,
    )
    # Broker reflects a 1:2 stock split (20 shares @ Rs 250)
    sim = SimBroker(initial_cash=494_980.0, existing_holdings={"BHEL": (20, 250.0)}, price_fn={"BHEL": 260.0}.get)
    rep = bs.reconcile_book("niveshak_swarm", sim)
    assert not rep.ok
    assert rep.newly_frozen == ["BHEL"]
    assert "BHEL" in bs.frozen_symbols("niveshak_swarm")

    bs.accept_broker_symbol("niveshak_swarm", "BHEL", sim, today=date(2026, 12, 28))
    assert "BHEL" not in bs.frozen_symbols("niveshak_swarm")
    lots = bs.open_lots("niveshak_swarm", "BHEL")
    assert len(lots) == 1 and lots[0]["remaining_qty"] == 20
    assert lots[0]["stop_price"] == 200.0  # scaled proportionally 400 * (10 / 20)
    assert bs.reconcile_book("niveshak_swarm", sim).ok


def test_api_key_age_warning_and_flock_lock(tmp_path: Path):
    bs = _make_store(tmp_path)
    age, warn = bs.track_api_key_age("fp1", today=date(2026, 12, 1))
    assert (age, warn) == (0, False)
    age, warn = bs.track_api_key_age("fp1", today=date(2026, 12, 26))
    assert (age, warn) == (25, True)
    # Rotated key resets age
    age, warn = bs.track_api_key_age("fp2", today=date(2026, 12, 27))
    assert (age, warn) == (0, False)

    lock_file = tmp_path / "kernel.lock"
    with kernel_lock(lock_file):
        with pytest.raises(KernelLockError):
            with kernel_lock(lock_file):
                pass


def test_trader_sells_before_buys_idempotent_rerun_and_cash_reclip(tmp_path: Path):
    bs = _make_store(tmp_path)
    bs.ensure_book("b1", kind="sim", initial_capital=100_000.0)
    bs.record_buy_fill(
        "b1", symbol="OLD", industry="Metals", qty=50,
        fill_price=1600.0, fill_date=date(2026, 10, 1), stop_price=1400.0, brokerage_rs=20.0,
    )
    # Local cash is now Rs 19,980; selling OLD @ Rs 1,500 (lower than decision 1600) frees Rs 74,980 -> total Rs 94,960
    prices = {"OLD": 1500.0, "NEW": 1000.0, "GAPPED": 1050.0}
    sim = SimBroker(initial_cash=19_980.0, brokerage_per_order=20.0, price_fn=prices.get, existing_holdings={"OLD": (50, 1600.0)})
    day = date(2026, 12, 28)

    # Queue BUY before SELL in DB order to verify Trader forces SELL first!
    bs.create_intent(
        "b1", target_session_date=day, symbol="NEW", instrument_token="SIM:NEW", industry="IT",
        side="BUY", action="BUY", qty=98, decision_price=1000.0, stop_price=900.0,
    )
    bs.create_intent(
        "b1", target_session_date=day, symbol="GAPPED", instrument_token="SIM:GAPPED", industry="IT",
        side="BUY", action="BUY", qty=10, decision_price=1000.0, stop_price=900.0,
    )
    bs.create_intent(
        "b1", target_session_date=day, symbol="OLD", instrument_token="SIM:OLD", industry="Metals",
        side="SELL", action="EXIT", qty=50, decision_price=1600.0,
    )

    trader = Trader(bs, sim, swarm_cfg={"max_gap_pct": 3.0, "min_position_pct": 3.0})
    s1 = trader.execute_book("b1", now_ist=_mkt_time(day))
    assert s1.filled_sells == 1
    assert s1.filled_buys == 1
    assert s1.skipped_buys == 1  # GAPPED was +5% > 3%
    # Cash after sell: 94,960 -> clipped NEW from 98 down to 94 shares!
    assert bs.open_qty_map("b1") == {"NEW": 94}

    # Rerun must place ZERO duplicate orders
    s2 = trader.execute_book("b1", now_ist=_mkt_time(day, 11, 0))
    assert s2.filled_sells == 0 and s2.filled_buys == 0
    assert bs.open_qty_map("b1") == {"NEW": 94}


def test_trader_timeout_recovery_when_broker_accepted_order(tmp_path: Path):
    bs = _make_store(tmp_path)
    bs.ensure_book("b1", kind="megabull", initial_capital=100_000.0)
    day = date(2026, 12, 28)

    class TimeoutAfterAcceptBroker(SimBroker):
        def __init__(self):
            super().__init__(initial_cash=100_000.0, price_fn={"TCS": 4000.0}.get)
            self.post_calls = 0

        def place_order(self, req: OrderRequest) -> BrokerOrder:
            self.post_calls += 1
            super().place_order(req)  # broker actually accepted & filled!
            raise BrokerTimeoutError("simulated network timeout after server commit")

    brk = TimeoutAfterAcceptBroker()
    bs.create_intent(
        "b1", target_session_date=day, symbol="TCS", instrument_token="SIM:TCS", industry="IT",
        side="BUY", action="BUY", qty=5, decision_price=4000.0, stop_price=3600.0,
    )
    trader = Trader(bs, brk, swarm_cfg={"max_gap_pct": 3.0})
    res = trader.execute_book("b1", now_ist=_mkt_time(day))
    assert brk.post_calls == 1
    assert res.filled_buys == 1 and res.recovered == 1 and res.unknown == 0
    assert bs.open_qty_map("b1") == {"TCS": 5}
    assert not bs.frozen_symbols("b1")


def test_trader_ambiguous_timeout_freezes_and_next_day_delta_recovers(tmp_path: Path):
    bs = _make_store(tmp_path)
    bs.ensure_book("b1", kind="megabull", initial_capital=100_000.0)
    day1 = date(2026, 12, 28)
    day2 = date(2026, 12, 29)

    class DropTimeoutBroker(SimBroker):
        def __init__(self):
            super().__init__(initial_cash=100_000.0, price_fn={"INFY": 1500.0}.get)

        def place_order(self, req: OrderRequest) -> BrokerOrder:
            raise BrokerTimeoutError("lost connection")

    brk = DropTimeoutBroker()
    iid = bs.create_intent(
        "b1", target_session_date=day1, symbol="INFY", instrument_token="SIM:INFY", industry="IT",
        side="BUY", action="BUY", qty=10, decision_price=1500.0, stop_price=1350.0,
    )
    trader = Trader(bs, brk, swarm_cfg={"max_gap_pct": 3.0})
    res1 = trader.execute_book("b1", now_ist=_mkt_time(day1))
    assert res1.unknown == 1
    assert "INFY" in bs.frozen_symbols("b1")
    assert bs.get_intent(iid)["status"] == "UNKNOWN"

    # Simulate next day: /api/order/my is empty, but broker holding shows 10 shares @ 1505
    bs.update_intent(iid, submitted_at=datetime(2026, 12, 28, 4, 5, tzinfo=UTC))
    brk._holdings["INFY"] = [10.0, 1505.0, 0.0]
    res2 = trader.execute_book("b1", now_ist=_mkt_time(day2))
    assert res2.recovered == 1 and res2.unknown == 0
    assert bs.open_qty_map("b1") == {"INFY": 10}
    assert "INFY" not in bs.frozen_symbols("b1")


def test_trader_guards_window_holiday_market_closed_401_stale_and_drawdown_pause(tmp_path: Path):
    bs = _make_store(tmp_path)
    bs.ensure_book("b1", kind="sim", initial_capital=100_000.0)
    bs.record_buy_fill(
        "b1", symbol="HOLD1", industry="IT", qty=10,
        fill_price=1000.0, fill_date=date(2026, 11, 1), stop_price=900.0, brokerage_rs=20.0,
    )
    day = date(2026, 12, 28)
    sim = SimBroker(
        initial_cash=89_980.0, price_fn={"HOLD1": 1000.0, "BUY1": 1000.0}.get,
        existing_holdings={"HOLD1": (10, 1000.0)},
    )
    trader = Trader(bs, sim, swarm_cfg={"max_gap_pct": 3.0})

    # Outside window
    assert "outside NSE" in (trader.execute_book("b1", now_ist=_mkt_time(day, 16, 0)).skipped_reason or "")
    # Holiday
    assert "holiday" in (trader.execute_book("b1", now_ist=_mkt_time(day), holidays={day}).skipped_reason or "")

    # Stale intent expires cleanly
    stale_id = bs.create_intent(
        "b1", target_session_date=day - timedelta(days=2), symbol="BUY1", instrument_token="SIM:BUY1",
        industry="IT", side="BUY", action="BUY", qty=5, decision_price=1000.0,
    )
    # Market closed reverts PLANNED intent cleanly (not UNKNOWN)
    cur_id = bs.create_intent(
        "b1", target_session_date=day, symbol="HOLD1", instrument_token="SIM:HOLD1",
        industry="IT", side="SELL", action="EXIT", qty=10, decision_price=1000.0,
    )
    sim.market_open = False
    mc = trader.execute_book("b1", now_ist=_mkt_time(day))
    assert mc.market_closed is True and mc.expired_stale == 1
    assert bs.get_intent(stale_id)["status"] == "EXPIRED"
    assert bs.get_intent(cur_id)["status"] == "PLANNED"

    # Drawdown pause still allows SELL exits while skipping BUYs
    sim.market_open = True
    bs.set_book_status("b1", "paused_drawdown", "test pause")
    buy_id = bs.create_intent(
        "b1", target_session_date=day, symbol="BUY1", instrument_token="SIM:BUY1",
        industry="IT", side="BUY", action="BUY", qty=5, decision_price=1000.0,
    )
    res = trader.execute_book("b1", now_ist=_mkt_time(day))
    assert res.filled_sells == 1 and res.filled_buys == 0 and res.skipped_buys == 1
    assert bs.get_intent(buy_id)["status"] == "SKIPPED"

    # 401 halts the book
    class AuthFailBroker(SimBroker):
        def account(self):
            raise AuthExpiredError("expired")

    bs.set_book_status("b1", "active")
    res401 = Trader(bs, AuthFailBroker()).execute_book("b1", now_ist=_mkt_time(day))
    assert res401.auth_expired is True
    assert bs.get_book("b1")["status"] == "halted"


def test_trader_5xx_recovery_cancelled_failed_cheaper_ltp_multislot_and_dryrun(tmp_path: Path):
    from niveshak.broker import BrokerError

    bs = _make_store(tmp_path)
    bs.ensure_book("b1", kind="megabull", initial_capital=500_000.0)
    day = date(2026, 12, 28)

    class FlakyBroker(SimBroker):
        def __init__(self):
            px_map = {"ERR502": 1000.0, "CANC": 1000.0, "FAIL": 1000.0, "CHEAP": 99.0}
            super().__init__(initial_cash=500_000.0, price_fn=px_map.get)

        def place_order(self, req: OrderRequest) -> BrokerOrder:
            if req.symbol == "ERR502":
                raise BrokerError("MegaBull 502 Bad Gateway")
            if req.symbol == "CANC":
                self._orders.append(BrokerOrder(
                    order_id=901, instrument_token=req.instrument_token, symbol="CANC",
                    side="BUY", duration="CNC", execution_type="MKT", qty=req.qty, price=1000.0,
                    status="CANCELLED", created_at=datetime.now(UTC),
                ))
                raise BrokerTimeoutError("timeout before cancel response")
            if req.symbol == "FAIL":
                self._orders.append(BrokerOrder(
                    order_id=902, instrument_token=req.instrument_token, symbol="FAIL",
                    side="BUY", duration="CNC", execution_type="MKT", qty=req.qty, price=1000.0,
                    status="FAILED", msg="margin error", created_at=datetime.now(UTC),
                ))
                raise BrokerTimeoutError("timeout before fail response")
            return super().place_order(req)

    brk = FlakyBroker()
    # CHEAP: 150 sh @ 100 decision (Rs 15,000 = 3.0% of 5L) opens 1% cheaper at Rs 99 (Rs 14,850 < 15,000) -> MUST FILL!
    id_502 = bs.create_intent(
        "b1", target_session_date=day, symbol="ERR502", instrument_token="SIM:ERR502",
        industry="IT", side="BUY", action="BUY", qty=20, decision_price=1000.0,
    )
    id_canc = bs.create_intent(
        "b1", target_session_date=day, symbol="CANC", instrument_token="SIM:CANC",
        industry="IT", side="BUY", action="BUY", qty=20, decision_price=1000.0,
    )
    id_fail = bs.create_intent(
        "b1", target_session_date=day, symbol="FAIL", instrument_token="SIM:FAIL",
        industry="IT", side="BUY", action="BUY", qty=20, decision_price=1000.0,
    )
    id_cheap = bs.create_intent(
        "b1", target_session_date=day, symbol="CHEAP", instrument_token="SIM:CHEAP",
        industry="IT", side="BUY", action="BUY", qty=150, decision_price=100.0,
    )

    trader = Trader(bs, brk, swarm_cfg={"max_gap_pct": 3.0, "min_position_pct": 3.0, "max_buys_per_day": 1})
    res = trader.execute_book("b1", now_ist=_mkt_time(day))
    # 502 did NOT crash the loop; CANC & FAIL did NOT count as filled; CHEAP filled!
    assert bs.get_intent(id_502)["status"] == "UNKNOWN"
    assert "ERR502" in bs.frozen_symbols("b1")
    assert bs.get_intent(id_canc)["status"] == "CANCELLED"
    assert bs.get_intent(id_fail)["status"] == "REJECTED"
    assert bs.get_intent(id_cheap)["status"] == "COMPLETE"
    assert res.filled_buys == 1
    assert res.unknown == 1

    # Next retry slot (11:00) must respect max_buys_per_day=1 already reached at 09:35!
    id_extra = bs.create_intent(
        "b1", target_session_date=day, symbol="CHEAP2", instrument_token="SIM:CHEAP2",
        industry="IT", side="BUY", action="BUY", qty=10, decision_price=100.0,
    )
    res2 = trader.execute_book("b1", now_ist=_mkt_time(day, 11, 0))
    assert res2.filled_buys == 0 and res2.skipped_buys == 1
    assert bs.get_intent(id_extra)["status"] == "SKIPPED"

    # accept_broker_symbol(..., sync_cash=True) aligns cash for unrecorded fills
    brk.cash = 470_000.0
    out_sync = bs.accept_broker_symbol("b1", "ERR502", brk, today=day, sync_cash=True)
    assert out_sync["cash_synced"] is True
    assert bs.get_book("b1")["cash"] == 470_000.0

    # dry_run=True credits projected sell proceeds into available cash for buys
    bs.ensure_book("b2", kind="sim", initial_capital=100_000.0)
    bs.record_buy_fill(
        "b2", symbol="HOLD", industry="IT", qty=95,
        fill_price=1000.0, fill_date=date(2026, 10, 1), stop_price=900.0, brokerage_rs=0.0,
    )
    sim2 = SimBroker(
        initial_cash=5_000.0, price_fn={"HOLD": 1000.0, "NEXT": 1000.0}.get, existing_holdings={"HOLD": (95, 1000.0)}
    )
    bs.create_intent(
        "b2", target_session_date=day, symbol="HOLD", instrument_token="SIM:HOLD",
        industry="IT", side="SELL", action="EXIT", qty=95, decision_price=1000.0,
    )
    bs.create_intent(
        "b2", target_session_date=day, symbol="NEXT", instrument_token="SIM:NEXT",
        industry="IT", side="BUY", action="BUY", qty=50, decision_price=1000.0,
    )
    dry_res = Trader(bs, sim2, swarm_cfg={"max_gap_pct": 3.0, "min_position_pct": 3.0}).execute_book(
        "b2", now_ist=_mkt_time(day), dry_run=True
    )
    assert dry_res.filled_sells == 1 and dry_res.filled_buys == 1
