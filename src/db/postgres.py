"""PostgreSQL BookingRepository adapter with separate seed-file fallback.

All sample data lives outside `src/` in `data/seed_bookings.sql` (for PostgreSQL)
and `data/seed_bookings.json` (for zero-dependency local demo & tests).
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.domain.models import BookingSnapshot, FareType, ServiceType
from src.mcp.server import BookingRepository

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEED_JSON = ROOT / "data" / "seed_bookings.json"

_BOOKING_SELECT_SQL = """
SELECT
    b.booking_id,
    b.pnr,
    b.user_id,
    b.service_type,
    b.fare_type,
    b.supplier_name,
    b.total_paid_toman,
    EXTRACT(EPOCH FROM (b.scheduled_at - NOW())) / 3600.0 AS hours_until_departure,
    b.status,
    COALESCE(d.involuntary, FALSE) AS involuntary_disruption,
    COALESCE(d.delay_minutes, 0) AS delay_minutes,
    EXISTS (
        SELECT 1 FROM payment_transactions pt
        WHERE pt.booking_id = b.booking_id AND pt.status = 'duplicate_suspected'
    ) AS duplicate_charge_detected,
    EXISTS (
        SELECT 1 FROM payment_transactions pt
        WHERE pt.booking_id = b.booking_id
          AND pt.tx_type = 'refund_to_wallet'
          AND pt.status = 'settled'
    ) AS wallet_refund_settled,
    CASE
        WHEN EXISTS (
            SELECT 1 FROM payment_transactions pt
            WHERE pt.booking_id = b.booking_id AND pt.tx_type = 'wallet_to_bank_other_card'
        ) THEN FALSE
        WHEN EXISTS (
            SELECT 1 FROM payment_transactions pt
            WHERE pt.booking_id = b.booking_id AND pt.tx_type = 'wallet_to_bank_same_card'
        ) THEN TRUE
        ELSE NULL
    END AS payout_to_same_card
FROM bookings b
LEFT JOIN LATERAL (
    SELECT involuntary, delay_minutes
    FROM disruption_events de
    WHERE de.reference_code = b.booking_id OR de.reference_code = b.pnr
    ORDER BY de.reported_at DESC
    LIMIT 1
) d ON TRUE
"""


def _row_to_snapshot(row: Tuple[Any, ...]) -> BookingSnapshot:
    (
        booking_id,
        pnr,
        user_id,
        service_type,
        fare_type,
        supplier_name,
        total_paid_toman,
        hours_until_departure,
        status,
        involuntary_disruption,
        delay_minutes,
        duplicate_charge_detected,
        wallet_refund_settled,
        payout_to_same_card,
    ) = row
    return BookingSnapshot(
        booking_id=str(booking_id),
        pnr=str(pnr) if pnr is not None else None,
        user_id=str(user_id) if user_id is not None else None,
        service_type=ServiceType(str(service_type)),
        fare_type=FareType(str(fare_type)),
        supplier_name=str(supplier_name),
        total_paid_toman=int(total_paid_toman),
        hours_until_departure=round(float(hours_until_departure), 2),
        status=str(status),
        involuntary_disruption=bool(involuntary_disruption),
        delay_minutes=int(delay_minutes or 0),
        duplicate_charge_detected=bool(duplicate_charge_detected),
        wallet_refund_settled=bool(wallet_refund_settled),
        payout_to_same_card=None if payout_to_same_card is None else bool(payout_to_same_card),
    )


def _default_pg_connect(dsn: str) -> Any:
    """Connect to PostgreSQL using psycopg (v3) or psycopg2 if installed."""
    try:
        import psycopg  # type: ignore

        return psycopg.connect(dsn)
    except ImportError:
        pass
    try:
        import psycopg2  # type: ignore

        return psycopg2.connect(dsn)
    except ImportError as exc:
        raise RuntimeError(
            "PostgreSQL driver missing: install `psycopg[binary]` or `psycopg2-binary`."
        ) from exc


class PostgresBookingRepository:
    """Live PostgreSQL implementation matching `BookingRepository`'s lookup interface."""

    def __init__(
        self,
        dsn: str,
        connect_fn: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.dsn = dsn
        self._connect = connect_fn or _default_pg_connect

    def _query(self, sql: str, params: Tuple[Any, ...]) -> List[Tuple[Any, ...]]:
        conn = self._connect(self.dsn)
        try:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                return list(cur.fetchall())
        finally:
            conn.close()

    def find(self, booking_id_or_pnr: str) -> Optional[BookingSnapshot]:
        key = (booking_id_or_pnr or "").strip().upper()
        if not key:
            return None
        rows = self._query(
            _BOOKING_SELECT_SQL + " WHERE UPPER(b.booking_id) = %s OR UPPER(b.pnr) = %s LIMIT 1",
            (key, key),
        )
        return _row_to_snapshot(rows[0]) if rows else None

    def list_by_user_id(self, user_id: str) -> List[BookingSnapshot]:
        uid = (user_id or "").strip().upper()
        if not uid:
            return []
        rows = self._query(
            _BOOKING_SELECT_SQL + " WHERE UPPER(b.user_id) = %s ORDER BY b.scheduled_at DESC",
            (uid,),
        )
        return [_row_to_snapshot(r) for r in rows]

    def find_latest_by_user_id(self, user_id: str) -> Optional[BookingSnapshot]:
        bookings = self.list_by_user_id(user_id)
        return bookings[0] if bookings else None

    def list_users(self) -> List[str]:
        rows = self._query("SELECT DISTINCT user_id FROM bookings ORDER BY user_id ASC", ())
        return [str(r[0]) for r in rows]


def load_seed_catalog(seed_path: Optional[Path] = None) -> Tuple[List[Dict[str, Any]], List[BookingSnapshot]]:
    """Load demo users and bookings from the separate JSON data file (`data/seed_bookings.json`)."""
    path = Path(seed_path) if seed_path else DEFAULT_SEED_JSON
    if not path.exists():
        return [], []
    raw = json.loads(path.read_text(encoding="utf-8"))
    users = list(raw.get("users") or [])
    bookings: List[BookingSnapshot] = []
    for item in raw.get("bookings") or []:
        bookings.append(
            BookingSnapshot(
                booking_id=item["booking_id"],
                pnr=item.get("pnr"),
                user_id=item.get("user_id"),
                service_type=ServiceType(item["service_type"]),
                fare_type=FareType(item["fare_type"]),
                supplier_name=item["supplier_name"],
                total_paid_toman=int(item["total_paid_toman"]),
                hours_until_departure=float(item["hours_until_departure"]),
                status=item["status"],
                involuntary_disruption=bool(item.get("involuntary_disruption", False)),
                delay_minutes=int(item.get("delay_minutes", 0)),
                duplicate_charge_detected=bool(item.get("duplicate_charge_detected", False)),
                wallet_refund_settled=bool(item.get("wallet_refund_settled", False)),
                payout_to_same_card=item.get("payout_to_same_card"),
            )
        )
    return users, bookings


def create_booking_repository(
    database_url: Optional[str] = None,
    seed_path: Optional[Path] = None,
) -> Tuple[Any, str]:
    """Return `(repo, backend_name)`: live PostgreSQL when available, else separate JSON seed repo."""
    dsn = (database_url if database_url is not None else os.environ.get("DATABASE_URL", "")).strip()
    if dsn:
        try:
            pg_repo = PostgresBookingRepository(dsn)
            # Smoke-test connectivity once on startup so we fail over cleanly in local dev
            pg_repo.list_users()
            return pg_repo, "postgres"
        except Exception:
            pass

    _, bookings = load_seed_catalog(seed_path)
    return BookingRepository(bookings), "json_seed"
