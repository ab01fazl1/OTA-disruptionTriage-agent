"""Locust load test simulating a 10x Mehrabad Airport fog / mass-disruption spike.

Run against local FastAPI server:
    uvicorn src.api.app:create_fastapi_app --factory --port 8000
    locust -f loadtest/locustfile.py --headless -u 50 -r 10 --run-time 60s --host "$API_BASE_URL"
"""
from __future__ import annotations

import random

from locust import HttpUser, between, task


class DisruptionSpikeUser(HttpUser):
    wait_time = between(0.2, 1.0)

    @task(7)
    def shared_flight_cancellation_burst(self) -> None:
        """70% of traffic during an airport closure hits the same cancelled flight & policy."""
        self.client.post(
            "/v1/tickets/triage",
            json={
                "message_text": "سلام پرواز STF100 با ماهان کنسل شده کل مبلغ برمیگرده؟",
                "booking_id_or_pnr": "STF100",
            },
            name="/v1/tickets/triage [disruption_burst]",
        )

    @task(2)
    def voluntary_penalty_inquiry(self) -> None:
        msg = random.choice([
            "بلیت STP201 برای فردا شبه چقدر برمیگرده؟",
            "bilit charter STP202 ro mikham cancel konam, cheghadr barmigarde?",
        ])
        self.client.post(
            "/v1/tickets/triage",
            json={"message_text": msg},
            name="/v1/tickets/triage [penalty_inquiry]",
        )

    @task(1)
    def health_check(self) -> None:
        self.client.get("/health", name="/health")
