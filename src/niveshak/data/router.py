# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Cache-first fallback router with per-provider circuit breakers and stale-on-error."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd

from niveshak.data.cache import Store, safe_cache_key
from niveshak.models import DataEnvelope

log = logging.getLogger(__name__)


class NoData(Exception):
    """Provider answered but has nothing for this key (not a provider fault; breaker untouched)."""


@dataclass
class Provider:
    name: str
    fetch: Callable[[], Any]
    as_of: Callable[[Any], date | None] | None = None


def is_empty(data: Any) -> bool:
    if data is None:
        return True
    if isinstance(data, (pd.DataFrame, pd.Series)):
        return data.empty
    if isinstance(data, (list, dict, tuple, str)):
        return len(data) == 0
    return False


class CircuitBreaker:
    def __init__(self, store: Store, failures: int = 3, cooldown_min: float = 15):
        self.store = store
        self.failures = failures
        self.cooldown = timedelta(minutes=cooldown_min)

    def is_open(self, provider: str) -> bool:
        until = self.store.health(provider).get("open_until")
        return bool(until and until > datetime.now(UTC))

    def success(self, provider: str) -> None:
        self.store.save_health(provider, consecutive_failures=0, open_until=None, last_ok=datetime.now(UTC))

    def failure(self, provider: str, error: str) -> None:
        self.store.record_failure(provider, error, self.failures, self.cooldown)


class Router:
    def __init__(self, store: Store, breaker: CircuitBreaker, ttl_hours: dict[str, float]):
        self.store = store
        self.breaker = breaker
        self.ttl_hours = ttl_hours

    def fetch(
        self,
        dataset: str,
        key: str,
        providers: list[Provider],
        validate: Callable[[Any], list[str]] | None = None,
        refresh: bool = False,
    ) -> DataEnvelope:
        """Return fresh cache, else first provider that succeeds, else stale cache, else empty envelope.

        ``validate`` returns soft warnings, or raises ValueError to reject the data (counts as failure).
        """
        cache_key = safe_cache_key(dataset, key)
        cached = self.store.get(cache_key)
        ttl = timedelta(hours=self.ttl_hours.get(dataset, 24))
        if cached and not refresh and cached.age() < ttl:
            return DataEnvelope(
                dataset=dataset,
                source=f"{cached.source} (cache)",
                data=cached.data,
                fetched_at=cached.fetched_at,
                as_of=cached.as_of,
            )

        warnings: list[str] = []
        for p in providers:
            if self.breaker.is_open(p.name):
                warnings.append(f"{p.name}: skipped (circuit open)")
                continue
            try:
                data = p.fetch()
                if is_empty(data):
                    raise NoData("empty result")
                extra = validate(data) if validate else []
            except NoData as e:
                warnings.append(f"{p.name}: no data ({e})")
                continue
            except Exception as e:  # noqa: BLE001 - any provider failure must not crash the pipeline
                log.warning("provider %s failed for %s: %s", p.name, cache_key, e)
                self.breaker.failure(p.name, f"{type(e).__name__}: {e}")
                warnings.append(f"{p.name}: failed ({type(e).__name__}: {str(e)[:120]})")
                continue
            self.breaker.success(p.name)
            as_of = p.as_of(data) if p.as_of else None
            self.store.put(cache_key, dataset, p.name, data, as_of)
            return DataEnvelope(dataset=dataset, source=p.name, data=data, as_of=as_of, warnings=warnings + extra)

        if cached:
            warnings.append(f"all providers failed; using cached data from {cached.fetched_at:%Y-%m-%d %H:%M} UTC")
            return DataEnvelope(
                dataset=dataset,
                source=f"{cached.source} (stale cache)",
                data=cached.data,
                fetched_at=cached.fetched_at,
                as_of=cached.as_of,
                stale=True,
                warnings=warnings,
            )
        return DataEnvelope(dataset=dataset, data=None, warnings=warnings or ["no providers configured"])
