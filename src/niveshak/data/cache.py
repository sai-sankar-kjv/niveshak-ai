# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Persistent cache + provider-health store (SQLAlchemy Core: SQLite default, PostgreSQL via DATABASE_URL).

Uses a safe JSON+typed-tag codec (no pickle) with SQLite WAL mode and serialized atomic upserts."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import zlib
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import (
    Column,
    Date,
    DateTime,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    event,
    insert,
    select,
    update,
)

from niveshak.models import NewsItem

metadata = MetaData()

cache_table = Table(
    "cache",
    metadata,
    Column("key", String(255), primary_key=True),
    Column("dataset", String(64), index=True),
    Column("source", String(128)),
    Column("payload", LargeBinary),  # compressed safe JSON (never pickle)
    Column("as_of", Date, nullable=True),
    Column("fetched_at", DateTime(timezone=True)),
)

health_table = Table(
    "provider_health",
    metadata,
    Column("provider", String(64), primary_key=True),
    Column("consecutive_failures", Integer, default=0),
    Column("open_until", DateTime(timezone=True), nullable=True),
    Column("last_error", Text, nullable=True),
    Column("last_ok", DateTime(timezone=True), nullable=True),
    Column("last_failure", DateTime(timezone=True), nullable=True),
)

_MAGIC = b"NVJ1:"


def safe_cache_key(dataset: str, key: str) -> str:
    """Keep cache keys within VARCHAR(255) on PostgreSQL while staying human-readable for short keys."""
    full = f"{dataset}:{key}"
    if len(full) <= 240:
        return full
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return f"{dataset}:sha256:{digest}"


def _encode_index(idx: pd.Index) -> dict:
    if isinstance(idx, pd.DatetimeIndex):
        return {"kind": "datetime", "name": idx.name, "values": [None if pd.isna(ts) else ts.isoformat() for ts in idx]}
    vals = list(idx)
    if (
        vals
        and all(v is None or (isinstance(v, date) and not isinstance(v, datetime)) for v in vals)
        and any(v is not None for v in vals)
    ):
        return {"kind": "date", "name": idx.name, "values": [None if v is None else v.isoformat() for v in vals]}
    return {"kind": "plain", "name": idx.name, "values": [_encode_obj(v) for v in vals]}


def _decode_index(d: dict) -> pd.Index:
    kind, name, vals = d["kind"], d.get("name"), d["values"]
    if kind == "datetime":
        return pd.DatetimeIndex(pd.to_datetime(vals), name=name)
    if kind == "date":
        return pd.Index([None if v is None else date.fromisoformat(v) for v in vals], name=name)
    return pd.Index([_decode_obj(v) for v in vals], name=name)


def _encode_obj(obj: Any) -> Any:
    if obj is None or obj is pd.NaT or obj is pd.NA:
        return None
    if isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, (np.floating,)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return None if pd.isna(obj) else {"__nv__": "timestamp", "v": obj.isoformat()}
    if isinstance(obj, datetime):
        return {"__nv__": "datetime", "v": obj.isoformat()}
    if isinstance(obj, date):
        return {"__nv__": "date", "v": obj.isoformat()}
    if isinstance(obj, NewsItem):
        return {"__nv__": "news_item", "v": obj.model_dump(mode="json")}
    if isinstance(obj, pd.DataFrame):
        return {
            "__nv__": "dataframe",
            "index": _encode_index(obj.index),
            "columns": [_encode_obj(c) for c in obj.columns],
            "dtypes": {str(c): str(dt) for c, dt in obj.dtypes.items()},
            "data": [[_encode_obj(v) for v in row] for row in obj.itertuples(index=False, name=None)],
        }
    if isinstance(obj, pd.Series):
        return {
            "__nv__": "series",
            "index": _encode_index(obj.index),
            "name": obj.name,
            "dtype": str(obj.dtype),
            "data": [_encode_obj(v) for v in obj.tolist()],
        }
    if isinstance(obj, tuple):
        return {"__nv__": "tuple", "v": [_encode_obj(x) for x in obj]}
    if isinstance(obj, list):
        return [_encode_obj(x) for x in obj]
    if isinstance(obj, dict):
        if all(isinstance(k, str) and k != "__nv__" for k in obj):
            return {k: _encode_obj(v) for k, v in obj.items()}
        return {"__nv__": "dict", "v": [[_encode_obj(k), _encode_obj(v)] for k, v in obj.items()]}
    raise TypeError(f"unsupported cache type: {type(obj).__name__}")


def _decode_obj(obj: Any) -> Any:
    if isinstance(obj, list):
        return [_decode_obj(x) for x in obj]
    if not isinstance(obj, dict):
        return obj
    tag = obj.get("__nv__")
    if tag is None:
        return {k: _decode_obj(v) for k, v in obj.items()}
    if tag == "timestamp":
        return pd.Timestamp(obj["v"])
    if tag == "datetime":
        return datetime.fromisoformat(obj["v"])
    if tag == "date":
        return date.fromisoformat(obj["v"])
    if tag == "news_item":
        return NewsItem.model_validate(obj["v"])
    if tag == "tuple":
        return tuple(_decode_obj(x) for x in obj["v"])
    if tag == "dict":
        return {_decode_obj(k): _decode_obj(v) for k, v in obj["v"]}
    if tag == "series":
        idx = _decode_index(obj["index"])
        vals = [_decode_obj(v) for v in obj["data"]]
        dt = obj.get("dtype")
        if dt and dt.startswith(("float", "int")) and any(v is None for v in vals):
            return pd.Series(vals, index=idx, name=obj.get("name"), dtype="float64")
        return pd.Series(vals, index=idx, name=obj.get("name"))
    if tag == "dataframe":
        idx = _decode_index(obj["index"])
        cols = [_decode_obj(c) for c in obj["columns"]]
        rows = [[_decode_obj(v) for v in row] for row in obj["data"]]
        df = pd.DataFrame(rows, index=idx, columns=cols)
        dtypes = obj.get("dtypes") or {}
        for c in cols:
            dt = dtypes.get(str(c), "")
            if dt.startswith(("float", "int")) and not df.empty:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        return df
    return obj


def serialize_payload(data: Any) -> bytes:
    raw = json.dumps(_encode_obj(data), separators=(",", ":"), allow_nan=False).encode("utf-8")
    return _MAGIC + zlib.compress(raw, level=6)


def deserialize_payload(blob: bytes) -> Any:
    if not blob or not blob.startswith(_MAGIC):
        return None
    raw = zlib.decompress(blob[len(_MAGIC) :]).decode("utf-8")
    return _decode_obj(json.loads(raw))


def _aware(dt: datetime | None) -> datetime | None:
    if dt is not None and dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt


@dataclass
class CacheEntry:
    key: str
    dataset: str
    source: str
    data: Any
    as_of: date | None
    fetched_at: datetime

    def age(self) -> timedelta:
        return datetime.now(UTC) - self.fetched_at


class Store:
    def __init__(self, url: str):
        self._lock = threading.RLock()
        connect_args = {"timeout": 30, "check_same_thread": False} if url.startswith("sqlite") else {}
        self.engine = create_engine(url, connect_args=connect_args)
        if url.startswith("sqlite"):
            @event.listens_for(self.engine, "connect")
            def _sqlite_pragmas(dbapi_conn, _conn_record):
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA synchronous=NORMAL")
                cur.execute("PRAGMA busy_timeout=30000")
                cur.close()
        metadata.create_all(self.engine)

    # ---- cache ----
    def get(self, key: str) -> CacheEntry | None:
        with self.engine.connect() as c:
            row = c.execute(select(cache_table).where(cache_table.c.key == key)).mappings().first()
        if not row:
            return None
        try:
            data = deserialize_payload(row["payload"])
        except Exception:
            return None
        if data is None:
            return None
        return CacheEntry(row["key"], row["dataset"], row["source"], data, row["as_of"], _aware(row["fetched_at"]))

    def put(self, key: str, dataset: str, source: str, data: Any, as_of: date | None = None) -> None:
        blob = serialize_payload(data)
        now = datetime.now(UTC)
        values = {"dataset": dataset, "source": source, "payload": blob, "as_of": as_of, "fetched_at": now}
        with self._lock, self.engine.begin() as c:
            res = c.execute(update(cache_table).where(cache_table.c.key == key).values(**values))
            if res.rowcount == 0:
                c.execute(insert(cache_table).values(key=key, **values))

    def clear(self, dataset: str | None = None) -> None:
        with self._lock, self.engine.begin() as c:
            stmt = delete(cache_table)
            if dataset:
                stmt = stmt.where(cache_table.c.dataset == dataset)
            c.execute(stmt)

    # ---- provider health ----
    def health(self, provider: str) -> dict:
        with self.engine.connect() as c:
            row = c.execute(select(health_table).where(health_table.c.provider == provider)).mappings().first()
        if not row:
            return {"provider": provider, "consecutive_failures": 0, "open_until": None}
        d = dict(row)
        for k in ("open_until", "last_ok", "last_failure"):
            d[k] = _aware(d[k])
        return d

    def all_health(self) -> list[dict]:
        """All provider rows; an elapsed cooldown reports ``open_until=None``, matching ``CircuitBreaker.is_open``."""
        with self.engine.connect() as c:
            rows = c.execute(select(health_table).order_by(health_table.c.provider)).mappings().all()
        now = datetime.now(UTC)
        return [
            {**r, "open_until": r["open_until"] if r["open_until"] and _aware(r["open_until"]) > now else None}
            for r in rows
        ]

    def save_health(self, provider: str, **values: Any) -> None:
        with self._lock, self.engine.begin() as c:
            row = c.execute(select(health_table).where(health_table.c.provider == provider)).mappings().first()
            if row:
                merged = dict(row)
                merged.update(values)
                merged.pop("provider", None)
                c.execute(update(health_table).where(health_table.c.provider == provider).values(**merged))
            else:
                vals = {"provider": provider, "consecutive_failures": 0, **values}
                c.execute(insert(health_table).values(**vals))

    def record_failure(self, provider: str, error: str, threshold: int, cooldown: timedelta) -> None:
        """Atomic failure increment + breaker open check across concurrent worker threads."""
        now = datetime.now(UTC)
        with self._lock, self.engine.begin() as c:
            row = c.execute(select(health_table).where(health_table.c.provider == provider)).mappings().first()
            n = ((row["consecutive_failures"] or 0) if row else 0) + 1
            open_until = now + cooldown if n >= threshold else None
            vals = {
                "consecutive_failures": n,
                "open_until": open_until,
                "last_error": error[:500],
                "last_failure": now,
            }
            if row:
                c.execute(update(health_table).where(health_table.c.provider == provider).values(**vals))
            else:
                c.execute(insert(health_table).values(provider=provider, **vals))
