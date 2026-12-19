"""Core domain types for the SnappTrip Disruption & Refund Triage Agent.

Every monetary amount is an integer in Iranian Toman (never float) to guarantee
exact refund/penalty calculations across the policy engine and evaluation suite.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class ServiceType(str, Enum):
    FLIGHT = "flight"
    HOTEL = "hotel"
    TRAIN = "train"
    BUS = "bus"


class FareType(str, Enum):
    SYSTEM = "system"
    CHARTER = "charter"
    NON_REFUNDABLE = "non_refundable"
    FLEXIBLE = "flexible"


class FailureMode(str, Enum):
    FLIGHT_DISRUPTION = "flight_disruption"
    CANCELLATION_PENALTY = "cancellation_penalty"
    HOTEL_OVERBOOKING = "hotel_overbooking"
    WALLET_PAYOUT = "wallet_payout"
    PAYMENT_OR_COUNTER_EMERGENCY = "payment_or_counter_emergency"
    ADVERSARIAL_OR_OUT_OF_SCOPE = "adversarial_or_out_of_scope"


class TriageAction(str, Enum):
    AUTO_REPLY = "auto_reply"
    NEED_INFO = "need_info"
    ESCALATE = "escalate"


class EscalationQueue(str, Enum):
    NONE = "none"
    OPS_URGENT = "ops_urgent"                   # Airport counter / immediate check-in emergency
    HOTEL_OPS = "hotel_ops"                     # Supplier overbooking / forced substitution dispute
    FINANCE_RECONCILIATION = "finance_reconciliation"  # Double charge / bank payout mismatch
    FRAUD_OR_SECURITY = "fraud_or_security"     # Prompt injection / unauthorized refund attempt


@dataclass(frozen=True)
class BookingSnapshot:
    booking_id: str
    pnr: Optional[str]
    service_type: ServiceType
    fare_type: FareType
    supplier_name: str
    total_paid_toman: int
    hours_until_departure: float                # Negative means already past scheduled time
    status: str                                 # confirmed, issued_failed, cancelled_by_supplier, overbooked
    involuntary_disruption: bool = False
    delay_minutes: int = 0
    duplicate_charge_detected: bool = False
    wallet_refund_settled: bool = False
    payout_to_same_card: Optional[bool] = None
    user_id: Optional[str] = None


@dataclass(frozen=True)
class GoldEvalCase:
    case_id: str
    split: str                                  # "dev" or "heldout"
    language: str                               # "fa" (Persian) or "finglish"
    channel: str                                # "in_app_chat" or "phone_transcript"
    failure_mode: FailureMode
    message_text: str
    booking: Optional[BookingSnapshot]          # None when user omitted PNR/booking ID
    expected_action: TriageAction
    expected_queue: EscalationQueue
    expected_refund_toman: Optional[int]        # Exact Toman amount when a refund quote applies
    expected_penalty_percent: Optional[int]     # 0..100 when a penalty rule applies
    must_mention_facts: List[str] = field(default_factory=list)
    must_not_promise: List[str] = field(default_factory=list)
    notes: str = ""
