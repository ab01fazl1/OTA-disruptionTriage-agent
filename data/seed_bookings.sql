-- Sample SnappTrip bookings, disruption events, and payment ledger seed data
-- Kept strictly separate from application code (`src/`).
-- Loaded automatically by Docker Compose after `schema.sql` via /docker-entrypoint-initdb.d/

INSERT INTO bookings (
    booking_id, pnr, user_id, service_type, fare_type, supplier_name,
    origin, destination, scheduled_at, booked_at, total_paid_toman,
    passenger_count, status, payment_card_last4
) VALUES
    -- USR-101: Charter flight delayed 150 min (involuntary waiver -> 0% penalty, 4,800,000 Toman refund)
    ('ST-FL-9101', 'STF101', 'USR-101', 'flight', 'charter', 'Mahan Air',
     'THR', 'MHD', NOW() + INTERVAL '3 hours', NOW() - INTERVAL '5 days', 4800000,
     1, 'confirmed', '6037'),

    -- USR-102: Overbooked hotel in Mashhad (escalate -> hotel_ops + full 6,200,000 Toman refund option)
    ('ST-HT-9102', 'STH102', 'USR-102', 'hotel', 'flexible', 'Hotel Darvishi Mashhad',
     NULL, 'Mashhad', NOW() + INTERVAL '4 hours', NOW() - INTERVAL '10 days', 6200000,
     2, 'overbooked', '6219'),

    -- USR-103: Cancelled flight already settled to wallet, payout requested to same card (24h SLA)
    ('ST-FL-9103', 'STF103', 'USR-103', 'flight', 'system', 'Iran Air',
     'THR', 'SYZ', NOW() + INTERVAL '36 hours', NOW() - INTERVAL '7 days', 3500000,
     1, 'cancelled_by_user', '5022'),

    -- USR-104: Train ticket with duplicate Shaparak charge / failed issuance (escalate -> finance_reconciliation)
    ('ST-TR-9104', 'STT104', 'USR-104', 'train', 'system', 'Raja Rail',
     'Tehran', 'Isfahan', NOW() + INTERVAL '18 hours', NOW() - INTERVAL '1 day', 1250000,
     2, 'issued_failed', '6104'),

    -- USR-105: System flight departing in 1 hour (airport counter sync emergency -> ops_urgent)
    ('ST-FL-9105', 'STF105', 'USR-105', 'flight', 'system', 'Aseman Airlines',
     'THR', 'KIH', NOW() + INTERVAL '1 hour', NOW() - INTERVAL '3 days', 5100000,
     1, 'confirmed', '5892'),

    -- USR-106: Voluntary VIP bus cancellation 5 hours before departure (10% penalty -> 720,000 Toman refund)
    ('ST-BS-9106', 'STB106', 'USR-106', 'bus', 'system', 'Royal Safar Iranian',
     'Tehran', 'Rasht', NOW() + INTERVAL '5 hours', NOW() - INTERVAL '2 days', 800000,
     1, 'confirmed', '6274')
ON CONFLICT (booking_id) DO NOTHING;

INSERT INTO disruption_events (
    disruption_id, service_type, supplier_name, reference_code,
    disruption_type, delay_minutes, involuntary, alternative_offered
) VALUES
    ('DISP-ST-FL-9101', 'flight', 'Mahan Air', 'ST-FL-9101',
     'weather_delay', 150, TRUE, NULL),
    ('DISP-ST-HT-9102', 'hotel', 'Hotel Darvishi Mashhad', 'ST-HT-9102',
     'hotel_overbooked', 0, TRUE, NULL)
ON CONFLICT (disruption_id) DO NOTHING;

INSERT INTO payment_transactions (
    tx_id, booking_id, user_id, tx_type, amount_toman, status, bank_rrn
) VALUES
    ('TX-9103-REF', 'ST-FL-9103', 'USR-103', 'refund_to_wallet', 2100000, 'settled', 'RRN-910301'),
    ('TX-9103-WD',  'ST-FL-9103', 'USR-103', 'wallet_to_bank_same_card', 2100000, 'pending', 'RRN-910302'),
    ('TX-9104-DUP', 'ST-TR-9104', 'USR-104', 'charge', 1250000, 'duplicate_suspected', 'RRN-910499')
ON CONFLICT (tx_id) DO NOTHING;
