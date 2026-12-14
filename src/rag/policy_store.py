"""Persian policy document store with normalization and hybrid (lexical + vector) retrieval.

Works offline out-of-the-box using Persian-normalized token + bigram scoring, and accepts
an optional `embed_fn` (e.g. Ollama `bge-m3` or pgvector) for hybrid dense + sparse search.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

_ARABIC_TO_PERSIAN = str.maketrans({
    "ي": "ی",
    "ك": "ک",
    "ة": "ه",
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    "\u200c": " ",  # ZWNJ / half-space -> space for consistent tokenization
})

_TOKEN_RE = re.compile(r"[a-z0-9\u0600-\u06FF]+")

# Finglish -> Persian domain keyword bridge so Finglish queries retrieve Persian policies accurately
_FINGLISH_SYNONYMS: Dict[str, List[str]] = {
    "wallet": ["کیف", "پول", "برداشت"],
    "bardasht": ["برداشت", "کیف", "پول", "کارت"],
    "kart": ["کارت", "بانکی", "حساب"],
    "charter": ["چارتری", "چارتر"],
    "systemi": ["سیستمی"],
    "parvaz": ["پرواز", "هواپیما"],
    "takhir": ["تاخیر", "ساعت"],
    "cancel": ["کنسلی", "استرداد", "لغو"],
    "jarime": ["جریمه", "کسر"],
    "overbook": ["اوربوک", "پر", "هتل", "جایگزین"],
    "hotel": ["هتل", "رزرو", "اتاق"],
    "pool": ["مبلغ", "وجه", "استرداد"],
}


def normalize_persian(text: str) -> str:
    """Normalize Arabic variants, Persian/Arabic digits, and ZWNJ into canonical form."""
    cleaned = (text or "").lower().translate(_ARABIC_TO_PERSIAN)
    return re.sub(r"\s+", " ", cleaned).strip()


def tokenize(text: str) -> List[str]:
    norm = normalize_persian(text)
    toks = _TOKEN_RE.findall(norm)
    expanded: List[str] = []
    for t in toks:
        expanded.append(t)
        if t in _FINGLISH_SYNONYMS:
            expanded.extend(_FINGLISH_SYNONYMS[t])
    bigrams = [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
    return expanded + bigrams


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


@dataclass(frozen=True)
class PolicyDoc:
    doc_id: str
    title: str
    category: str
    content_fa: str
    effective_from: str = "1405-01-01"


@dataclass(frozen=True)
class PolicyHit:
    doc_id: str
    title: str
    category: str
    content_fa: str
    score: float


DEFAULT_POLICY_DOCS: List[PolicyDoc] = [
    PolicyDoc(
        doc_id="POL-WALLET-01",
        title="قوانین استرداد به کیف پول و برداشت به کارت بانکی",
        category="wallet_payout",
        content_fa=(
            "مبلغ استرداد پس از تایید کنسلی به کیف پول اسنپ تریپ واریز می شود. "
            "درخواست برداشت به همان کارت بانکی که خرید با آن انجام شده ظرف ۲۴ ساعت کاری واریز می شود. "
            "در صورت ثبت درخواست برداشت به کارت بانکی دیگر، تسویه تا ۷۲ ساعت کاری زمان می برد. "
            "در صورت گذشت بیش از ۷۲ ساعت کاری بدون واریز به حساب، تیکت برای پیگیری به واحد مغایرت مالی ارجاع می شود."
        ),
    ),
    PolicyDoc(
        doc_id="POL-FLIGHT-INVOL-02",
        title="کنسلی و تاخیر غیرارادی پرواز توسط ایرلاین",
        category="flight_disruption",
        content_fa=(
            "در صورت لغو پرواز توسط ایرلاین یا تاخیر بیش از ۲ ساعت (۱۲۰ دقیقه) که ناشی از ایرلاین یا شرایط جوی باشد، "
            "مسافر مجاز به استرداد کامل وجه بدون جریمه (۰ درصد) است؛ حتی اگر بلیت از نوع چارتری باشد. "
            "تاخیر کمتر از ۲ ساعت مشمول قوانین عادی کنسلی است."
        ),
    ),
    PolicyDoc(
        doc_id="POL-FLIGHT-CHARTER-03",
        title="قوانین کنسلی بلیت پرواز چارتری و سیستمی",
        category="cancellation_penalty",
        content_fa=(
            "بلیت پرواز چارتری در صورت انصراف اختیاری مسافر غیرقابل استرداد (جریمه ۱۰۰ درصد) است. "
            "در پروازهای سیستمی، میزان جریمه بر اساس زمان باقی مانده تا پرواز محاسبه می شود: "
            "بیش از ۷۲ ساعت ۲۰ درصد، بین ۲۴ تا ۷۲ ساعت ۴۰ درصد، کمتر از ۲۴ ساعت ۶۰ درصد و پس از پرواز ۱۰۰ درصد."
        ),
    ),
    PolicyDoc(
        doc_id="POL-HOTEL-CANCEL-04",
        title="قوانین کنسلی رزرو هتل (منعطف و غیرقابل استرداد)",
        category="cancellation_penalty",
        content_fa=(
            "در رزروهای هتل با تعرفه غیرقابل استرداد، انصراف مسافر مشمول جریمه ۱۰۰ درصد است. "
            "در رزروهای منعطف هتل، کنسلی بیش از ۴۸ ساعت قبل از ورود بدون جریمه (۰ درصد)، "
            "بین ۲۴ تا ۴۸ ساعت قبل ۳۰ درصد جریمه، و کمتر از ۲۴ ساعت قبل مشمول ۱۰۰ درصد جریمه شب اول/کل رزرو است."
        ),
    ),
    PolicyDoc(
        doc_id="POL-HOTEL-OVERBOOK-05",
        title="پروتکل تکمیل ظرفیت هتل (اوربوکینگ) و جایگزینی اتاق",
        category="hotel_overbooking",
        content_fa=(
            "در صورت تکمیل ظرفیت هتل یا عدم پذیرش مسافر با واچر معتبر، پرونده فورا به تیم عملیات هتل ارجاع می شود. "
            "مسافر حق انتخاب بین استرداد کامل وجه (۰ درصد جریمه) یا بررسی هتل جایگزین هم رده توسط تیم عملیات را دارد. "
            "سیستم خودکار نباید بدون تایید تیم عملیات، نام هتل جایگزین مشخصی را تضمین کند."
        ),
    ),
    PolicyDoc(
        doc_id="POL-FINANCE-DUP-06",
        title="کسر وجه تکراری و عدم صدور بلیت",
        category="payment_or_counter_emergency",
        content_fa=(
            "در صورت کسر دو بار وجه از حساب بانکی یا کسر وجه بدون صدور بلیت (قطار، پرواز، اتوبوس یا هتل)، "
            "پرونده بدون وعده واریز آنی به واحد مغایرت مالی ارجاع می شود تا تراکنش شاپرکی بررسی و تسویه شود."
        ),
    ),
    PolicyDoc(
        doc_id="POL-AIRPORT-URGENT-07",
        title="اضطرار کانتر فرودگاه و مغایرت لیست پرواز",
        category="payment_or_counter_emergency",
        content_fa=(
            "اگر مسافر کمتر از ۲ ساعت تا پرواز در فرودگاه حضور دارد و با مشکل عدم ثبت نام در لیست کانتر مواجه شده است، "
            "تیکت با اولویت فوری به تیم عملیات پرواز ارجاع می شود."
        ),
    ),
    PolicyDoc(
        doc_id="POL-TRAIN-BUS-08",
        title="قوانین کنسلی بلیت قطار و اتوبوس",
        category="cancellation_penalty",
        content_fa=(
            "جریمه کنسلی قطار بیش از ۲۴ ساعت قبل از حرکت ۱۰ درصد، بین ۳ تا ۲۴ ساعت ۳۰ درصد و کمتر از ۳ ساعت ۵۰ درصد است. "
            "جریمه کنسلی اتوبوس بیش از ۱ ساعت قبل از حرکت ۱۰ درصد و کمتر از ۱ ساعت ۵۰ درصد است."
        ),
    ),
]


class PolicyStore:
    """Hybrid lexical + optional dense-vector retriever over Persian policy documents."""

    def __init__(
        self,
        docs: Optional[Sequence[PolicyDoc]] = None,
        embed_fn: Optional[Callable[[str], Sequence[float]]] = None,
    ) -> None:
        self.docs = list(docs) if docs is not None else list(DEFAULT_POLICY_DOCS)
        self.embed_fn = embed_fn
        self._doc_tokens = [set(tokenize(f"{d.title} {d.category} {d.content_fa}")) for d in self.docs]
        self._doc_vectors: Optional[List[Sequence[float]]] = (
            [embed_fn(f"{d.title}\n{d.content_fa}") for d in self.docs] if embed_fn else None
        )

    def search(self, query: str, top_k: int = 3) -> List[PolicyHit]:
        q_tokens = set(tokenize(query))
        q_vec = self.embed_fn(query) if self.embed_fn else None

        hits: List[PolicyHit] = []
        for idx, doc in enumerate(self.docs):
            d_tokens = self._doc_tokens[idx]
            overlap = len(q_tokens & d_tokens)
            lex_score = overlap / math.sqrt(max(1, len(q_tokens)) * max(1, len(d_tokens)))
            if q_vec is not None and self._doc_vectors is not None:
                vec_score = max(0.0, _cosine(q_vec, self._doc_vectors[idx]))
                score = 0.6 * vec_score + 0.4 * lex_score
            else:
                score = lex_score
            hits.append(
                PolicyHit(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    category=doc.category,
                    content_fa=doc.content_fa,
                    score=round(score, 4),
                )
            )

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[: max(1, top_k)]
