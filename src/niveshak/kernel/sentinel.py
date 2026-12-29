# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Daily Sentinel: trailing stops (up-only), governance vetoes, and corporate-action split/bonus freeze guard."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date, datetime, timedelta

import pandas as pd
from pydantic import BaseModel, Field

from niveshak.analytics import macro as macro_mod
from niveshak.kernel.risk import OrderProposal
from niveshak.kernel.store import BookStore
from niveshak.models import InvestmentMemo, NewsItem, Rating

_SPLIT_BONUS_RE = re.compile(r"\b(?:split|sub[- ]?division|bonus|demerger|consolidation)\b", re.IGNORECASE)


class SentinelReport(BaseModel):
    book_id: str
    as_of: date
    exits: list[OrderProposal] = Field(default_factory=list)
    frozen_corp_actions: list[str] = Field(default_factory=list)
    trailed_stops: list[str] = Field(default_factory=list)
    alerts: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _parse_ex_date(raw) -> date | None:
    if isinstance(raw, date) and not isinstance(raw, datetime):
        return raw
    if not raw:
        return None
    s = str(raw).strip()
    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d %b %Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def _has_recent_split_or_bonus(actions: list[dict] | None, today: date) -> str | None:
    for act in actions or []:
        text = " ".join(str(act.get(k) or "") for k in ("subject", "purpose", "action", "kind", "detail"))
        if not _SPLIT_BONUS_RE.search(text):
            continue
        ex_d = _parse_ex_date(act.get("ex_date") or act.get("exDate") or act.get("date"))
        if ex_d is None:
            continue
        if (today - timedelta(days=3)) <= ex_d <= (today + timedelta(days=1)):
            return f"{text.strip()[:90]} (ex-date {ex_d})"
    return None


class Sentinel:
    """Evaluates daily exit conditions without ever letting missing data or unadjusted splits cause a false sell."""

    def __init__(
        self, book_store: BookStore, kernel_cfg: dict | None = None, *, swarm_cfg: dict | None = None
    ):
        self.bs = book_store
        self.cfg = kernel_cfg if kernel_cfg is not None else (swarm_cfg or {})

    def check_book(
        self,
        book_id: str,
        *,
        today: date,
        prices_map: dict[str, pd.DataFrame],
        memos_map: dict[str, InvestmentMemo] | None = None,
        fallback_stops: dict[str, float] | None = None,
        announcements_fn: Callable[[str], list[NewsItem]] | None = None,
        corp_actions_fn: Callable[[str], list[dict]] | None = None,
        stale_symbols: set[str] | None = None,
        dry_run: bool = False,
    ) -> SentinelReport:
        rep = SentinelReport(book_id=book_id, as_of=today)
        memos_map = memos_map or {}
        fallback_stops = fallback_stops or {}
        stale_symbols = stale_symbols or set()
        frozen = self.bs.frozen_symbols(book_id)

        midweek_alert_pct = float(self.cfg.get("midweek_stop_alert_pct", 5.0))
        midweek_exit_pct = self.cfg.get("midweek_stop_exit_pct")  # None by default per Step 1 backtest!
        ann_lookback = int(self.cfg.get("announcement_lookback_days", 3))

        lots_by_sym: dict[str, list[dict]] = {}
        for lt in self.bs.open_lots(book_id):
            lots_by_sym.setdefault(lt["symbol"], []).append(lt)

        for sym, lots in sorted(lots_by_sym.items()):
            tot_qty = sum(int(lt["remaining_qty"]) for lt in lots)
            if tot_qty <= 0:
                continue
            ind = lots[0]["industry"]
            if sym in frozen:
                rep.warnings.append(f"{sym}: already frozen ({frozen[sym]['reason']}); Sentinel skipped")
                continue

            # 1. Corporate-action split/bonus guard BEFORE stop checks so an unadjusted split never fires a fake stop.
            actions = corp_actions_fn(sym) if corp_actions_fn else []
            ca_hit = _has_recent_split_or_bonus(actions, today)
            if ca_hit:
                msg = f"corporate action split/bonus detected: {ca_hit} — frozen pending reconciliation"
                if not dry_run:
                    self.bs.freeze_symbol(book_id, sym, msg)
                rep.frozen_corp_actions.append(sym)
                rep.alerts.append(f"FREEZE {sym}: {msg}")
                continue

            df = prices_map.get(sym)
            memo = memos_map.get(sym)

            # 2. Governance veto check (AVOID memo OR fresh adverse NSE announcement).
            gov_reason = None
            if memo and memo.rating == Rating.AVOID:
                gov_reason = f"governance veto: latest memo ({memo.as_of}) rated AVOID"
            elif announcements_fn is not None:
                cutoff = datetime.combine(today - timedelta(days=ann_lookback), datetime.min.time())
                for item in announcements_fn(sym) or []:
                    if item.published and item.published < cutoff:
                        continue
                    _imp, veto = macro_mod.classify_event(item.title)
                    if veto:
                        gov_reason = f"governance veto NSE filing: {item.title[:100]}"
                        break

            last_close = (
                float(df["Close"].iloc[-1])
                if isinstance(df, pd.DataFrame) and not df.empty and pd.notna(df["Close"].iloc[-1])
                else None
            )
            if gov_reason:
                px = last_close or float(lots[-1]["buy_price"])
                rep.exits.append(OrderProposal(
                    symbol=sym, industry=ind, side="SELL", action="EXIT",
                    qty=tot_qty, decision_price=px, reason=gov_reason,
                ))
                rep.alerts.append(f"EXIT {sym}: {gov_reason}")
                continue

            # 3. Missing/stale price must NEVER update stops or cause a stop exit.
            if df is None or df.empty or last_close is None or sym in stale_symbols:
                rep.warnings.append(f"{sym}: fresh price unavailable; stop check skipped (no exit)")
                continue

            bar_date = df.index[-1].date()
            # Guard against unannounced sudden >45% single-bar drop (possible unrecorded split/bad bar)
            if len(df) >= 2:
                prev_close = float(df["Close"].iloc[-2])
                if prev_close > 0 and (last_close / prev_close - 1.0) <= -0.45:
                    msg = (
                        f"anomalous single-bar drop {(last_close / prev_close - 1.0) * 100:.1f}% "
                        f"({prev_close:,.2f} -> {last_close:,.2f}) — frozen to guard against unadjusted split/bad data"
                    )
                    if not dry_run:
                        self.bs.freeze_symbol(book_id, sym, msg)
                    rep.frozen_corp_actions.append(sym)
                    rep.alerts.append(f"FREEZE {sym}: {msg}")
                    continue

            # 4. Trail stop upward ONLY after fresh, non-split, non-anomalous price bar is verified.
            cand_stop = (
                float(memo.invalidation_price)
                if (memo and memo.invalidation_price)
                else (float(fallback_stops[sym]) if fallback_stops.get(sym) else None)
            )
            if cand_stop is not None and cand_stop > 0:
                prev_stops = [float(lt["stop_price"]) for lt in lots if lt.get("stop_price") is not None]
                prev_max = max(prev_stops) if prev_stops else 0.0
                new_stop = round(cand_stop, 2)
                if any(new_stop > float(lt.get("stop_price") or 0.0) for lt in lots):
                    if not dry_run:
                        self.bs.update_trailing_stop(book_id, sym, new_stop)
                        lots = self.bs.open_lots(book_id, sym)
                    else:
                        lots = [
                            {**lt, "stop_price": max(float(lt.get("stop_price") or 0.0), new_stop)}
                            for lt in lots
                        ]
                    if new_stop > prev_max and prev_max > 0:
                        rep.trailed_stops.append(f"{sym} ({prev_max:,.2f} -> {new_stop:,.2f})")

            stops = [float(lt["stop_price"]) for lt in lots if lt.get("stop_price") is not None]
            stop_px = max(stops) if stops else None
            if stop_px is None and len(df) >= 200:
                stop_px = round(float(df["Close"].rolling(200).mean().iloc[-1]), 2)
            if not stop_px or stop_px <= 0:
                continue

            gap_pct = (last_close / stop_px - 1.0) * 100.0
            is_week_end = (bar_date.weekday() == 4) or (
                today.weekday() >= 4 and bar_date.isocalendar()[:2] == today.isocalendar()[:2]
            )
            if last_close < stop_px and is_week_end:
                why = f"weekly close Rs {last_close:,.2f} < stop Rs {stop_px:,.2f} ({gap_pct:+.1f}%)"
                rep.exits.append(OrderProposal(
                    symbol=sym, industry=ind, side="SELL", action="EXIT",
                    qty=tot_qty, decision_price=last_close, reason=why,
                ))
                rep.alerts.append(f"EXIT {sym}: {why}")
            elif midweek_exit_pct is not None and gap_pct <= -float(midweek_exit_pct):
                why = f"midweek close Rs {last_close:,.2f} <= -{float(midweek_exit_pct):g}% below stop Rs {stop_px:,.2f}"
                rep.exits.append(OrderProposal(
                    symbol=sym, industry=ind, side="SELL", action="EXIT",
                    qty=tot_qty, decision_price=last_close, reason=why,
                ))
                rep.alerts.append(f"EXIT {sym}: {why}")
            elif gap_pct <= -midweek_alert_pct:
                rep.alerts.append(
                    f"ALERT {sym}: midweek close Rs {last_close:,.2f} is {gap_pct:+.1f}% below stop "
                    f"Rs {stop_px:,.2f} (alert-only; awaiting weekly close)"
                )

        return rep
