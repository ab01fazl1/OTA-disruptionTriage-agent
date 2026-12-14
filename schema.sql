-- SnappTrip Disruption & Refund Triage Agent
-- Target database: PostgreSQL 16 + pgvector
-- All monetary amounts are stored in Iranian Toman (BIGINT) to avoid float rounding errors.

CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Core bookings across flights, hotels, trains, and buses
CREATE TABLE IF NOT EXISTS bookings (
    booking_id          TEXT PRIMARY KEY,          -- e.g. 'ST-FL-90412'
    pnr                 TEXT,                      -- Airline PNR or hotel voucher code
    user_id             TEXT NOT NULL,
    service_type        TEXT NOT NULL CHECK (service_type IN ('flight', 'hotel', 'train', 'bus')),
    fare_type           TEXT NOT NULL CHECK (fare_type IN ('system', 'charter', 'non_refundable', 'flexible')),
    supplier_name       TEXT NOT NULL,             -- e.g. 'Mahan Air', 'Iran Air', 'Hotel Darvishi Mashhad'
    origin              TEXT,
    destination         TEXT,
    scheduled_at        TIMESTAMPTZ NOT NULL,      -- Departure or check-in timestamp
    booked_at           TIMESTAMPTZ NOT NULL,
    total_paid_toman    BIGINT NOT NULL CHECK (total_paid_toman >= 0),
    passenger_count     INTEGER NOT NULL DEFAULT 1 CHECK (passenger_count >= 1),
    status              TEXT NOT NULL CHECK (status IN (
                            'confirmed', 'issued_failed', 'cancelled_by_user',
                            'cancelled_by_supplier', 'overbooked', 'completed'
                        )),
    payment_card_last4  TEXT,                      -- Last 4 digits of original payment card
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_bookings_pnr ON bookings (pnr);
CREATE INDEX IF NOT EXISTS idx_bookings_user ON bookings (user_id);
CREATE INDEX IF NOT EXISTS idx_bookings_scheduled ON bookings (scheduled_at);

-- 2. Deterministic cancellation & penalty brackets (source of truth for Phase 2 Policy Engine)
CREATE TABLE IF NOT EXISTS fare_rules (
    rule_id                 SERIAL PRIMARY KEY,
    service_type            TEXT NOT NULL CHECK (service_type IN ('flight', 'hotel', 'train', 'bus')),
    fare_type               TEXT NOT NULL CHECK (fare_type IN ('system', 'charter', 'non_refundable', 'flexible')),
    supplier_name           TEXT NOT NULL,         -- '*' for default fallback rule
    min_hours_before        INTEGER NOT NULL,      -- Inclusive lower bound
    max_hours_before        INTEGER,               -- Exclusive upper bound (NULL = infinity)
    penalty_percent         INTEGER NOT NULL CHECK (penalty_percent BETWEEN 0 AND 100),
    fixed_fee_toman         BIGINT NOT NULL DEFAULT 0 CHECK (fixed_fee_toman >= 0),
    involuntary_waive_fee   BOOLEAN NOT NULL DEFAULT TRUE,
    policy_version          TEXT NOT NULL DEFAULT '1405-v1'
);

CREATE INDEX IF NOT EXISTS idx_fare_rules_lookup
    ON fare_rules (service_type, fare_type, supplier_name);

-- 3. Live / shared disruption events (cached in Redis in Phase 5 for 10x spike absorption)
CREATE TABLE IF NOT EXISTS disruption_events (
    disruption_id       TEXT PRIMARY KEY,          -- e.g. 'DISP-20261214-W5-1024'
    service_type        TEXT NOT NULL CHECK (service_type IN ('flight', 'hotel', 'train', 'bus')),
    supplier_name       TEXT NOT NULL,
    reference_code      TEXT NOT NULL,             -- Flight number ('W5-1024') or hotel_id
    disruption_type     TEXT NOT NULL CHECK (disruption_type IN (
                            'airline_cancelled', 'weather_delay', 'schedule_change',
                            'hotel_overbooked', 'supplier_sync_error'
                        )),
    delay_minutes       INTEGER NOT NULL DEFAULT 0 CHECK (delay_minutes >= 0),
    involuntary         BOOLEAN NOT NULL DEFAULT TRUE,
    alternative_offered TEXT,
    reported_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_disruptions_ref ON disruption_events (reference_code, reported_at DESC);

-- 4. Wallet & Shaparak payment ledger (for double-charge & 24h/72h bank payout verification)
CREATE TABLE IF NOT EXISTS payment_transactions (
    tx_id               TEXT PRIMARY KEY,
    booking_id          TEXT REFERENCES bookings(booking_id),
    user_id             TEXT NOT NULL,
    tx_type             TEXT NOT NULL CHECK (tx_type IN (
                            'charge', 'refund_to_wallet', 'wallet_to_bank_same_card',
                            'wallet_to_bank_other_card'
                        )),
    amount_toman        BIGINT NOT NULL CHECK (amount_toman >= 0),
    status              TEXT NOT NULL CHECK (status IN ('settled', 'pending', 'failed', 'duplicate_suspected')),
    bank_rrn            TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_payments_booking ON payment_transactions (booking_id);
CREATE INDEX IF NOT EXISTS idx_payments_user ON payment_transactions (user_id, created_at DESC);

-- 5. Persian policy & FAQ documents for hybrid RAG (pgvector + full-text)
CREATE TABLE IF NOT EXISTS policy_docs (
    doc_id              TEXT PRIMARY KEY,
    title               TEXT NOT NULL,
    category            TEXT NOT NULL,             -- e.g. 'refund_wallet', 'charter_flight', 'hotel_overbooking'
    content_fa          TEXT NOT NULL,
    effective_from      DATE NOT NULL,
    embedding           vector(1024)               -- Sized for bge-m3; adjustable per embedder
);

-- 6. Incoming support tickets & full agent triage audit log
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id           TEXT PRIMARY KEY,
    user_id             TEXT NOT NULL,
    booking_id          TEXT REFERENCES bookings(booking_id),
    channel             TEXT NOT NULL CHECK (channel IN ('in_app_chat', 'phone_transcript', 'web_ticket')),
    message_text        TEXT NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS triage_runs (
    run_id                  TEXT PRIMARY KEY,
    ticket_id               TEXT NOT NULL REFERENCES tickets(ticket_id),
    action                  TEXT NOT NULL CHECK (action IN ('auto_reply', 'need_info', 'escalate')),
    failure_mode            TEXT NOT NULL,
    computed_refund_toman   BIGINT,                -- Always populated by Policy Engine when applicable
    penalty_percent         INTEGER,
    escalation_queue        TEXT,                  -- 'finance_reconciliation', 'ops_urgent', 'hotel_ops', NULL
    reply_fa                TEXT NOT NULL,
    guardrail_passed        BOOLEAN NOT NULL,
    model_name              TEXT NOT NULL,
    tokens_in               INTEGER NOT NULL DEFAULT 0,
    tokens_out              INTEGER NOT NULL DEFAULT 0,
    cost_usd                DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    latency_ms              INTEGER NOT NULL DEFAULT 0,
    trace_id                TEXT,                  -- Langfuse trace link
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_triage_runs_ticket ON triage_runs (ticket_id, created_at DESC);
