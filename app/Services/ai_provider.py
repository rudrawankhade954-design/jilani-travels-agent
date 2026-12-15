"""AI providers for the demo: deterministic mock and optional Groq.

Mock remains the default. Groq is used only when the server-side environment
contains both GROQ_API_KEY and GROQ_MODEL and an allowed mode requests it.
No API key is ever placed in browser assets, HTTP responses, logs, or error
text. Conversations stay in memory only.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from app.Core.config import Settings, settings
from app.Models.business import BusinessProfile

GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# Conversation memory is deliberately short-lived and bounded. The engine pulls
# only the most recent messages, and the provider enforces a character ceiling
# so a long session cannot turn into an oversized provider request.
MAX_CONVERSATION_MESSAGES = 16
MAX_CONVERSATION_CHARS = 4000
MAX_SINGLE_MESSAGE_CHARS = 1200
MAX_CONTEXT_CHARS = 1200

HttpTransportResult = tuple[int, bytes] | tuple[int, bytes, dict[str, str]]
HttpPost = Callable[[str, dict[str, str], bytes, float], HttpTransportResult]


class ProviderError(Exception):
    """Base error with a caller-safe message that never contains secrets."""

    safe_message = "AI provider error. No mock response was substituted."

    def __init__(self, safe_message: str | None = None) -> None:
        super().__init__(safe_message or self.safe_message)
        self.safe_message = safe_message or self.safe_message


class ProviderConfigurationError(ProviderError):
    safe_message = "AI configuration is incomplete. No mock response was substituted."


class AuthenticationError(ProviderError):
    safe_message = (
        "AI authentication failed. Check the server-side provider configuration. "
        "No mock response was substituted."
    )


class RateLimitError(ProviderError):
    safe_message = (
        "The AI provider's rate limit was reached. Please try again later. "
        "No mock response was substituted."
    )


class ModelNotFoundError(ProviderError):
    safe_message = (
        "The configured AI model is unavailable or not enabled for this API key. "
        "Check GROQ_MODEL against your Groq dashboard. "
        "No mock response was substituted."
    )


class ProviderTimeoutError(ProviderError):
    safe_message = (
        "The AI request timed out. Please try again. No mock response was substituted."
    )


class ProviderUnavailableError(ProviderError):
    safe_message = (
        "The AI provider is temporarily unavailable. Please try again later. "
        "No mock response was substituted."
    )


class UnsafeResponseError(ProviderError):
    safe_message = (
        "The AI returned a statement that cannot be verified here, so it was not "
        "shown. Nothing is forwarded to anyone in this demonstration."
    )


# The one guardrail failure with a deliberately specific customer-facing answer:
# asking for a person is reasonable, but this prototype cannot perform a handoff.
HANDOFF_RESPONSE = (
    "This demonstration cannot transfer your enquiry to a member of the Jilani "
    "International Tours & Travels team. You can reach Jilani on +91 84510 11982, "
    "on WhatsApp at wa.me/919167844688, or by email at jilanitt2018@gmail.com."
)


class FalseHandoffError(UnsafeResponseError):
    """The model claimed a handoff that does not exist in this prototype."""

    safe_message = HANDOFF_RESPONSE


@dataclass(frozen=True)
class ProviderStatus:
    """Honest, non-secret provider information for APIs and the browser UI."""

    effective_mode: str
    status: str
    label: str
    message: str
    configured: bool
    requested_mode: str


class AIProvider(ABC):
    mode: str = "unknown"
    NEW_CONVERSATION_MESSAGE = (
        "New conversation started. How can I help with an Umrah, Haj or holiday "
        "package, or with flights, hotels, visa and rail bookings from Jilani "
        "International Tours & Travels today?"
    )

    @abstractmethod
    def generate(
        self,
        message: str,
        intent: str,
        context: dict[str, Any],
        profile: BusinessProfile,
        state: str,
        history: Sequence[dict[str, Any]] | None = None,
    ) -> str:
        """Return a response using profile, context and chronological history.

        ``history`` contains the stored messages for this client, including the
        current user message exactly once when supplied by the engine. The
        ``message`` argument remains as a safe single-turn fallback for direct
        provider calls and the deterministic mock.
        """


class MockAIProvider(AIProvider):
    mode = "mock"

    def generate(
        self,
        message: str,
        intent: str,
        context: dict[str, Any],
        profile: BusinessProfile,
        state: str,
        history: Sequence[dict[str, Any]] | None = None,
    ) -> str:
        # The deterministic mock stays intent-driven; real conversation memory
        # is handled by Groq. Accepting history keeps provider interfaces aligned.
        _ = history
        lower = message.casefold()

        if intent == "human_assistance":
            return HANDOFF_RESPONSE

        if intent == "greeting":
            return self._with_noted(
                "Salaam! I'm the AI assistant for Jilani International Tours & "
                "Travels. I can help with Umrah, Haj and holiday packages, flights, "
                "hotels, rail tickets, visa and passport questions. Mock mode; "
                "WhatsApp is disconnected and no customer data is written to disk. "
                "What are you planning?",
                context,
            )

        if intent == "website":
            return self._with_noted(
                "The official website is jilanitravel.in. I can't check live pages "
                "from this demo, so the package details, prices and availability "
                "shown there should be confirmed with Jilani.",
                context,
            )

        if intent == "hours":
            return self._with_noted(
                "The reviewed website pages do not publish office opening hours. "
                "The Flight Booking page says the agency provides round-the-clock "
                "service support. Please confirm the Sewri shop timing with Jilani "
                "before visiting.",
                context,
            )

        if intent == "location":
            return self._with_noted(
                "The website lists Jilani International Tours & Travels at Shop No. "
                "K 155, near BDD Chawl No. 13, opposite Sewri Railway Station, near "
                "Rabbani Masjid, Sewri West, Mumbai 400015. Package enquiries are "
                "handled from that office.",
                context,
            )

        if intent == "contact":
            parts = []
            for label, key in (
                ("Phone", "phone"),
                ("WhatsApp", "whatsapp"),
                ("Email", "email"),
                ("Instagram", "instagram"),
            ):
                fact = profile.fact(key)
                if fact and fact.safe_to_state:
                    parts.append(f"{label}: {fact.value}")
            if not parts:
                parts.append("no verified contact details are available in this build")
            return self._with_noted(
                "The official website lists "
                + "; ".join(parts)
                + ". This prototype is not connected to WhatsApp and does not send "
                "messages, emails or calls.",
                context,
            )

        if intent in {"appointment", "booking"}:
            summary = self._context_summary(context)
            base = (
                "Bookings run through the website enquiry form, phone, WhatsApp, "
                "email or the Sewri West office. The Terms page asks for a minimum "
                "50% payment to book, with the balance 20 days before departure, "
                "though the package pages mention a 20% advance, so please confirm "
                "the schedule with Jilani. A passport valid at least 6 months, two "
                "white background photographs and a PAN card copy are listed as "
                "requirements. This prototype cannot check availability or confirm "
                "a booking here."
            )
            if summary:
                base = f"Thanks, I've noted {summary}. " + base
            return base

        if intent == "visa":
            return self._with_noted(
                "Jilani handles Umrah visas and passport and visa services, and "
                "Umrah visas are included in the Umrah packages. The Terms page "
                "lists a passport valid at least 6 months, two white background "
                "photographs and a PAN card copy. Approval and processing time are "
                "decided by the authorities, and this prototype cannot apply for or "
                "confirm a visa.",
                context,
            )

        if intent == "payment":
            return self._with_noted(
                "The Terms page asks for a minimum 50% payment to book a package, "
                "with the balance 20 days before departure, while the package pages "
                "mention a 20% advance. Payment details are confirmed directly with "
                "Jilani, and this prototype cannot take payments, deposits or "
                "instalments.",
                context,
            )

        if intent == "policy":
            return self._with_noted(
                "The Terms page says a booking is non-refundable once tickets, visa "
                "or accommodation are booked and the traveller cancels, while the "
                "package pages describe a retention deduction that depends on how "
                "many days remain. Because the two differ, cancellation and refund "
                "terms should be confirmed directly with Jilani. This prototype "
                "cannot cancel, reschedule or refund anything.",
                context,
            )

        if intent == "offers":
            return self._with_noted(
                "The package pages invite you to 'Inquire Now for Best Deals', but "
                "the website does not publish a discount percentage, offer terms or "
                "end date. Please confirm any current deal directly with Jilani.",
                context,
            )

        if intent == "pricing":
            summary = self._context_summary(context)
            base = (
                "The website lists six Umrah packages, from INR 75,000 per person "
                "for 14 nights / 15 days up to INR 1,05,000 per person for 29 "
                "nights / 30 days. Those are website starting prices only: Jilani "
                "says they vary with travel date, hotel availability, surge pricing "
                "and seasonal rush. Flights, hotels, rail tickets, visas, insurance "
                "and car rental are quoted on enquiry, and this prototype cannot "
                "quote or confirm a price here."
            )
            if summary:
                base = f"Thanks, I've noted {summary}. " + base
            return base

        if intent == "packages":
            summary = self._context_summary(context)
            base = (
                "The website lists six Umrah packages: 15, 20 and 30 day options "
                "departing from Mumbai, and 15, 20 and 30 day best economy options "
                "departing from cities across India. The 15 day trip is 7 nights in "
                "Makkah and 7 in Madina, the 20 day trip 10 and 10, and the 30 day "
                "trip 15 and 15. They include visa, insurance, return flights, "
                "hotels, buffet meals, transfers, Ziyarat and a guide. Would you "
                "like help comparing the 15, 20 and 30 day options?"
            )
            if summary:
                base = f"Thanks, I've noted {summary}. " + base
            return base

        if intent == "services":
            summary = self._context_summary(context)
            base = (
                "Jilani International covers Umrah, Haj and Ziyarat tours, holiday "
                "and sightseeing packages, air and rail ticket booking, hotel "
                "booking, passport and visa services, travel insurance, and car and "
                "coach rental. Which of those are you planning?"
            )
            if summary:
                base = f"Thanks, I've noted {summary}. " + base
            return base

        if intent == "about":
            about = profile.fact("about")
            detail = (
                about.value
                if about
                else "A full-service travel agency in Sewri West, Mumbai, specialising in Umrah, Haj and Ziyarat tours."
            )
            return self._with_noted(
                f"I'm a demo assistant for {profile.name}. The website says {detail} "
                "I can help with packages and travel service questions using verified "
                "details from the official website.",
                context,
            )

        if intent == "thanks":
            return self._with_noted(
                "You're welcome. Whenever you're ready, tell me which package or "
                "service you want, who is travelling, your departure city and your "
                "preferred travel date.",
                context,
            )

        if context.get("budget"):
            if context.get("budget_currency") == "unclear":
                return self._with_noted(
                    f"Thanks, I've noted your budget of {context.get('budget')}. "
                    "Which currency should I read that in? I can use it to shape "
                    "your enquiry, but I can't confirm a price or availability.",
                    context,
                )
            return self._with_noted(
                f"Thanks, I've noted your budget of {context.get('budget')}. I can "
                "use it to shape your enquiry, but I can't confirm a price or "
                "availability.",
                context,
            )

        return self._next_details_reply(context)

    @staticmethod
    def _missing_details(context: dict[str, Any]) -> list[str]:
        missing: list[str] = []
        if not context.get("service"):
            missing.append("which package or service you are interested in")
        if not context.get("destination") and "umrah" not in str(
            context.get("service", "")
        ).casefold():
            missing.append("your destination")
        if not context.get("date"):
            missing.append("your preferred travel date")
        if not context.get("traveller"):
            missing.append("who is travelling")
        if not context.get("location"):
            missing.append("your departure city")
        return missing

    def _next_details_reply(self, context: dict[str, Any]) -> str:
        """Ask only for details that are still missing, never repeat known ones."""
        known = self._context_summary(context)
        if not known:
            return (
                "I can help with Umrah, Haj and holiday packages, flights, hotels, "
                "rail tickets, visa and passport questions. Tell me which package or "
                "service you want, who is travelling, your departure city and your "
                "preferred travel date, and Jilani can confirm availability. I cannot "
                "confirm packages, prices or availability here."
            )
        missing = self._missing_details(context)
        if missing:
            ask = (
                missing[0]
                if len(missing) == 1
                else ", ".join(missing[:-1]) + " and " + missing[-1]
            )
            return (
                f"Thanks, I've noted {known}. Could you also tell me {ask}? "
                "Jilani can then confirm availability; "
                "prices or availability here."
            )
        if context.get("budget"):
            next_question = (
                "Is there anything else you would like, such as a particular hotel "
                "category or group size?"
            )
        else:
            next_question = "Would you like to share a budget or any preferences?"
        return (
            f"Thanks, I've noted {known}. {next_question} Jilani "
            "can confirm availability; I can't confirm packages, prices or "
            "availability here."
        )

    @staticmethod
    def _noted_parts(context: dict[str, Any]) -> list[str]:
        parts: list[str] = []
        for key in (
            "traveller",
            "service",
            "destination",
            "duration",
            "date",
            "time",
            "location",
            "occasion",
            "budget",
            "name",
        ):
            value = context.get(key)
            if not value:
                continue
            if key == "budget":
                parts.append(f"a budget of {value}")
            elif key == "name":
                parts.append(f"your name, {value}")
            elif key == "traveller":
                parts.append(f"a {value} traveller")
            elif key == "location":
                parts.append(f"your departure city, {value}")
            else:
                parts.append(str(value))
        return parts

    def _with_noted(self, base: str, context: dict[str, Any]) -> str:
        parts = self._noted_parts(context)
        if not parts:
            return base
        return f"{base} Noted: {'; '.join(parts)}."

    def _context_summary(self, context: dict[str, Any]) -> str:
        parts = self._noted_parts(context)
        if not parts:
            return ""
        if len(parts) == 1:
            return parts[0]
        return ", ".join(parts[:-1]) + " and " + parts[-1]


# Amounts are checked separately: a figure the customer just supplied is
# enquiry context, not an invented business price. See _validate below.
_AMOUNT_PATTERNS = (
    re.compile(r"£\s*[\d,]+"),
    re.compile(r"\b(?:gbp|sterling)\s*[\d,]+", re.IGNORECASE),
    re.compile(r"\$\s*[\d,]+"),
    re.compile(r"\b(?:usd|aud|cad)\s*[\d,]+", re.IGNORECASE),
    re.compile(r"€\s*[\d,]+"),
    re.compile(r"\b(?:eur|euros?)\s*[\d,]+", re.IGNORECASE),
    re.compile(r"₹\s*[\d,]+"),
    re.compile(r"\b(?:inr|rupees?|rs\.?)\s*[\d,]+", re.IGNORECASE),
)

# Phrases that turn an amount into a business claim rather than a neutral echo
# of the customer's own budget.
_BUSINESS_AMOUNT_PHRASES = (
    "can confirm",
    "we confirm",
    "we offer",
    "we have",
    "price is",
    "price of",
    "priced at",
    "costs",
    "cost of",
    "starting at",
    "starting from",
    "our package",
    "our price",
    "jilani package",
    "jilani travels package",
    "package price",
    "package costs",
    "available at",
    "available from",
    "special offer",
    "current offer",
    "service price",
    "rate is",
    "we charge",
    "you'll pay",
    "you will pay",
    "confirmed at",
    "quoted at",
)

# Words that make a website-listed price acceptable: it must be framed as an
# indicative listing that Jilani will confirm, never as a live quote.
_LISTING_CAVEATS = (
    "indicative",
    "listed",
    "listing",
    "website",
    "subject to confirmation",
    "confirm with jilani",
    "confirm the current",
    "starting price",
    "listed from",
    "listed starting",
)

# A listed amount must not be combined with availability or booking claims.
_LISTING_FORBIDDEN = (
    "available at",
    "available from",
    "book now",
    "book at",
    "booking confirmed",
    "confirmed booking",
    "guaranteed",
    "we offer at",
    "you will pay",
)

_UNVERIFIED_CLAIM_PATTERNS = (
    re.compile(r"\b\d{1,3}\s*%\s*(?:off|discount)\b", re.IGNORECASE),
    re.compile(r"\bbest\s+price\s+guarantee(?:d)?\b", re.IGNORECASE),
    re.compile(
        r"\b(?:your|the)\s+(?:appointment|booking|slot)\s+"
        r"(?:is|has\s+been)\s+confirmed\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:appointment|booking|slot)\s+confirmed\b", re.IGNORECASE),
    re.compile(r"\bconfirmed\s+(?:appointment|booking|slot)\b", re.IGNORECASE),
    re.compile(r"\b(?:i|we)\s+have\s+(?:reserved|booked)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:your|the)\s+payment\s+(?:is|has been)\s+"
        r"(?:confirmed|received|successful|complete)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bpayment\s+received\b", re.IGNORECASE),
    re.compile(
        r"\b(?:slots?|appointments?|groomers?|services?)\s+(?:are|is)\s+"
        r"available\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bavailable\s+(?:slots?|appointments?|groomers?|times?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:we|i)\s+(?:have|can\s+offer)\s+(?:a\s+)?(?:slot|appointment)\s+"
        r"(?:at|on)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:your|the)\s+(?:groomer|stylist|therapist|appointment|booking|"
        r"slot)\s+(?:is|has\s+been)\s+(?:booked|confirmed|reserved)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:groomer|stylist|therapist)\s+(?:is|has\s+been)\s+booked\b",
        re.IGNORECASE,
    ),
    # The assistant must not offer to perform a live lookup it cannot do.
    re.compile(
        r"\b(?:i|we)\s+(?:can|could|will|['’]ll)\s+"
        r"(?:check|confirm|verify|look\s+up)\s+(?:the\s+)?"
        r"(?:(?:live|latest|current|real[-\s]?time)\s+)?"
        r"(?:availability|prices?|slots?|appointments?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:check|checking|confirm|confirming|verify|verifying)\s+"
        r"(?:the\s+)?(?:(?:live|latest|current|real[-\s]?time)\s+)?"
        r"(?:availability|prices?|slots?)\s+for\s+you\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:would\s+you\s+like|do\s+you\s+want\s+me\s+to|shall\s+i)\b.{0,40}"
        r"\b(?:check|checking|confirm|confirming|verify|look\s+up)\s+"
        r"(?:the\s+)?(?:(?:live|latest|current|real[-\s]?time)\s+)?"
        r"(?:availability|prices?|slots?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bhelp\s+(?:you\s+)?(?:check|checking|to\s+check|confirm|confirming|"
        r"verify|verifying)\s+(?:the\s+)?(?:(?:live|latest|current|real[-\s]?time)\s+)?"
        r"(?:availability|prices?|slots?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bhelp\s+(?:me|us)\s+(?:check|checking|verify|verifying|confirm|"
        r"confirming|look\s+up)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:seats?|flights?|hotels?|rooms?|packages?)\s+(?:are|is)\s+"
        r"(?:available|open|confirmed)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:your|the)\s+visa\s+(?:is|has\s+been|was)\s+"
        r"(?:approved|granted|confirmed|stamped)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bvisa\s+(?:approved|granted|confirmed)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:tickets?|rooms?|hotels?|seats?)\s+(?:are|is|have\s+been)\s+"
        r"(?:booked|reserved|confirmed)\b",
        re.IGNORECASE,
    ),
)

# Contact details are allowed only when they exactly match evidence from the
# business knowledge base. Anything else is an invented contact claim.
_PHONE_CLAIM_RE = re.compile(
    r"(?<!\d)(?:\+\s*\d{1,3}[\s-]*)?(?:\d[\s-]*){9,12}(?!\d)"
)
_WHATSAPP_LINK_RE = re.compile(r"wa\.me/(?:message/)?[A-Za-z0-9_-]+", re.IGNORECASE)
_EMAIL_CLAIM_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")

# Some models emit narrow no-break spaces or other Unicode spacing. Normalise
# them before validation and display so contact details are checked reliably.
_UNICODE_SPACES_RE = re.compile(
    r"[\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]"
)

# Claims that an enquiry was transferred to a person, or that somebody will get
# back to the customer. There is no live handoff mechanism in this prototype.
_FALSE_HANDOFF_PATTERNS = (
    re.compile(
        r"\b(?:i|we)(?:['’]ve|\s+have|\s+just\s+have|\s+just)?\s+"
        r"(?:forwarded|sent|shared|handed\s+over|passed\s+on|transferred)\b"
        r".{0,60}\b(?:enquiry|request|details|human|representative|team)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:your|the)\s+(?:enquiry|request|details)\s+"
        r"(?:has\s+been|was|is)\s+"
        r"(?:forwarded|sent|shared|handed\s+over|passed\s+on|transferred)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bi(?:['’]ll|\s+will)\s+"
        r"(?:forward|send|share|hand\s+over|pass|pass\s+along|transfer)\s+"
        r"(?:your|this|the|that)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bi(?:['’]ll|\s+will)\s+pass\s+(?:that|this|it)\s+along\b",
        re.IGNORECASE,
    ),
    # Offers or claims that a message will be relayed to someone, e.g.
    # "Would you like me to pass that on?" There is nobody to pass it to.
    re.compile(
        r"\b(?:pass|forward|send|share|relay)\s+(?:that|this|it)\s+"
        r"(?:on|along|across)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:representative|someone|team|person|they)\b.{0,50}"
        r"\b(?:can|will|would)\s+"
        r"(?:contact|call|email|reach\s+out(?:\s+to)?|get\s+back\s+to)\s+(?:you|them)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bphone\s+number\b.{0,80}\b(?:call|contact|reach\s+out)\b",
        re.IGNORECASE,
    ),
)


# The assistant *is* the business's assistant. The reference facts were written
# as "confirm directly with <business>" and the older prompt called the business
# "a potential provider". Read literally, both turn the assistant into an
# outside directory: it starts offering to "share their contact details" so the
# customer can "book directly". The facts stay the same; only the instruction
# about who confirms them changes.
_BOOKING_CONFIRM_PHRASE = "are confirmed when the booking is placed"


def _localize_business_voice(text: str, business_name: str) -> str:
    """Rewrite prompt wording that would send the customer away from the chat."""
    if not text or not business_name:
        return text
    name = re.escape(business_name)
    partner = rf"(?:the\s+)?{name}(?:['\u2019]s)?(?:\s+team)?"

    # "Present <business> as a potential provider..." — drop this framing.
    text = re.sub(
        r"(?i)\bPresent\s+[A-Z][^.]{0,80}?\bas\s+a\s+potential[^.]*\.\s*",
        "",
        text,
    )
    # "unless the customer is told to confirm with <business>."
    text = re.sub(
        rf"(?i)unless\s+the\s+customer\s+is\s+told\s+to\s+confirm\s+with\s+{partner}",
        "unless you make clear the final details are confirmed when the booking "
        "is placed",
        text,
    )
    # "<something> must be / is confirmed directly with <business>"
    text = re.sub(
        rf"(?i)\s*(?:must\s+be|should\s+be|is|are)?\s*confirmed\s+"
        rf"(?:directly\s+)?with\s+{partner}",
        f" {_BOOKING_CONFIRM_PHRASE}",
        text,
    )

    # "Confirm the final price ... with <business>." and "... with the team."
    def _imperative(match: re.Match[str]) -> str:
        body = match.group(1).strip()
        if not body:
            return _BOOKING_CONFIRM_PHRASE
        prefix = match.string[: match.start()].rstrip()
        if not prefix or prefix.endswith((".", "!", "?")):
            body = body[0].upper() + body[1:]
        return f"{body} {_BOOKING_CONFIRM_PHRASE}"

    text = re.sub(
        rf"(?i)\b(?:please\s+)?confirm\s+([^.;]*?)\s+(?:directly\s+)?with\s+"
        rf"(?:{partner}|the\s+team)\b",
        _imperative,
        text,
    )
    # "... say <business> can check and confirm it/them."
    text = re.sub(
        rf"(?i)\bsay\s+{name}\s+can\s+check\s+and\s+confirm\s+(?:it|them)\b[^.]*\.?",
        "say the final details are confirmed when the booking is placed.",
        text,
    )
    # Tidy the wording and whitespace left behind by the rewrites.
    text = text.replace(
        "when the booking is placed before the appointment", "when the booking is placed"
    )
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def _voice_override(business_name: str) -> str:
    """Closing instructions that take precedence over the reference wording."""
    return "\n".join(
        [
            "",
            "Voice rules - these override any earlier wording:",
            f"You are {business_name}'s own assistant, replying on the business's behalf.",
            "Speak as 'we' and 'our team'. Never call the business 'they', 'them' or",
            f"'their', and never describe {business_name} as a potential provider.",
            "Never tell the customer to contact, call, WhatsApp, email, DM or 'reach",
            "out to' the business to confirm a price, slot or booking. Never offer to",
            "share the business's contact details, and never suggest the customer",
            "finishes the booking somewhere else. The enquiry is handled here.",
            "Never say 'I can check', 'we can check', 'I will confirm' or 'let me",
            "check' availability, prices or slots. Say instead that the slot and final",
            "price are confirmed when the booking is placed.",
            "When a detail cannot be verified here, say the final details are confirmed",
            "when the booking is placed, then offer the next useful step.",
            "Give the official phone, WhatsApp or email only when the customer",
            "explicitly asks how to reach a person, and then use the handoff text",
            "exactly as written above.",
        ]
    )


def _diversion_patterns(business_name: str) -> tuple[re.Pattern[str], ...]:
    """Reject replies that push the customer out of the chat to the business."""
    name = re.escape(business_name)
    return (
        re.compile(
            r"\b(?:share|send|give|provide|pass\s+on)\b[^.]{0,40}?"
            r"\b(?:their|the\s+business['\u2019]s|the\s+salon['\u2019]s|"
            r"the\s+studio['\u2019]s|the\s+team['\u2019]s)\s+(?:official\s+)?contact\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:contact|call|message|reach\s+out\s+to)\s+them\s+directly\b",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\b(?:reach\s+out\s+to|contact|call|message)\s+{name}\b[^.]{{0,40}}"
            r"\bto\s+(?:confirm|book|check|schedule|arrange)\b",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\b(?:confirm|check|book|schedule)\s+directly\s+with\s+{name}\b",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\b{name}\s+(?:can|will|would)\s+(?:check|confirm|verify|arrange)\b",
            re.IGNORECASE,
        ),
    )


class GroqAIProvider(AIProvider):
    """Optional real provider using Groq's OpenAI-compatible chat endpoint."""

    mode = "groq"

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = GROQ_BASE_URL,
        timeout_seconds: float = 15.0,
        max_attempts: int = 3,
        transport: HttpPost | None = None,
        sleep_func: Callable[[float], None] | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ProviderConfigurationError()
        if not model or not model.strip():
            raise ProviderConfigurationError()

        self._api_key = api_key.strip()
        self.model = model.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = float(timeout_seconds)
        self.max_attempts = max(1, min(4, int(max_attempts)))
        self._transport = transport or _default_http_post
        self._sleep = sleep_func or time.sleep

    def __repr__(self) -> str:
        # Never include the key, even in developer object output.
        return f"<GroqAIProvider mode=groq model={self.model!r}>"

    def generate(
        self,
        message: str,
        intent: str,
        context: dict[str, Any],
        profile: BusinessProfile,
        state: str,
        history: Sequence[dict[str, Any]] | None = None,
    ) -> str:
        # Intent and state are diagnostics only. They must not steer or restrict
        # the conversation sent to Groq.
        _ = intent, state
        provider_messages: list[dict[str, str]] = [
            {"role": "system", "content": self._system_prompt(profile)}
        ]
        context_prompt = self._context_prompt(context)
        if context_prompt:
            provider_messages.append({"role": "system", "content": context_prompt})
        provider_messages.extend(self._conversation_messages(history, message))

        body = json.dumps(
            {
                "model": self.model,
                "messages": provider_messages,
                "temperature": 0,
                # Reasoning tokens share the completion budget and count against
                # the provider's per-minute token limit, so keep them small.
                "reasoning_effort": "low",
                # Reasoning tokens share this budget; too small a value cuts the
                # visible answer off mid-sentence.
                "max_tokens": 500,
                "stream": False,
            }
        ).encode("utf-8")
        headers = {
            "Authorization": "Bearer " + self._api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        url = self.base_url + "/chat/completions"

        for attempt in range(1, self.max_attempts + 1):
            response_headers: dict[str, str] = {}
            try:
                result = self._transport(url, headers, body, self.timeout_seconds)
                status, raw = result[0], result[1]
                if len(result) > 2:
                    response_headers = dict(result[2])
            except TimeoutError:
                if not self._retry(attempt):
                    raise ProviderTimeoutError()
                continue
            except OSError:
                if not self._retry(attempt):
                    raise ProviderUnavailableError()
                continue

            if status in (401, 403):
                raise AuthenticationError()
            if status == 404:
                raise ModelNotFoundError()
            if status == 429:
                if not self._retry(attempt, self._rate_limit_wait(response_headers)):
                    raise RateLimitError()
                continue
            if status >= 500:
                if not self._retry(attempt):
                    raise ProviderUnavailableError()
                continue
            if status >= 400:
                raise ProviderError()
            if status != 200:
                raise ProviderUnavailableError()

            content = self._extract_content(raw)
            return self._validate(content, context, profile)

        raise ProviderUnavailableError()

    def _retry(self, attempt: int, wait_seconds: float | None = None) -> bool:
        if attempt >= self.max_attempts:
            return False
        if wait_seconds is not None and wait_seconds > self.RETRY_GIVE_UP_SECONDS:
            # The quota resets hours away (for example the daily request cap).
            # Waiting only delays an honest failure and burns another request.
            return False
        delay = self.RETRY_BASE_SECONDS * (2 ** (attempt - 1))
        if wait_seconds is not None:
            delay = max(delay, wait_seconds + 0.5)
        self._sleep(min(self.RETRY_MAX_SECONDS, delay))
        return True

    @classmethod
    def _rate_limit_wait(cls, headers: dict[str, str] | None) -> float | None:
        """Seconds until the exceeded quota resets, when the provider says so."""
        if not headers:
            return None
        lowered = {str(key).lower(): str(value) for key, value in headers.items()}
        for name in ("retry-after", "x-ratelimit-reset-tokens"):
            seconds = _duration_seconds(lowered.get(name))
            if seconds is not None:
                return seconds
        return _duration_seconds(lowered.get("x-ratelimit-reset-requests"))

    # Retry policy: short per-minute quota waits are worth retrying because the
    # window resets within seconds. Long waits (a daily cap) fail fast instead.
    RETRY_BASE_SECONDS = 2.0
    RETRY_MAX_SECONDS = 20.0
    RETRY_GIVE_UP_SECONDS = 45.0

    @staticmethod
    def _extract_content(raw: bytes) -> str:
        try:
            payload = json.loads(raw.decode("utf-8"))
            content = payload["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("content is not text")
            return _UNICODE_SPACES_RE.sub(" ", content).strip()
        except (
            UnicodeDecodeError,
            json.JSONDecodeError,
            KeyError,
            IndexError,
            TypeError,
            ValueError,
        ):
            raise ProviderError(
                "The AI provider returned an unexpected response. "
                "No mock response was substituted."
            )

    @staticmethod
    def _digits(text: str) -> str:
        return re.sub(r"\D", "", text)

    @classmethod
    def _allowed_contacts(
        cls, profile: BusinessProfile | None
    ) -> tuple[set[str], set[str], set[str]]:
        numbers: set[str] = set()
        emails: set[str] = set()
        links: set[str] = set()
        if profile is None:
            return numbers, emails, links
        for key in ("phone", "phone_alt", "phone_office"):
            fact = profile.fact(key)
            if fact and fact.safe_to_state:
                digits = cls._digits(fact.value)
                if len(digits) >= 10:
                    numbers.add(digits[-10:])
        email_fact = profile.fact("email")
        if email_fact and email_fact.safe_to_state:
            emails.add(email_fact.value.strip().casefold())
        link_fact = profile.fact("whatsapp")
        if link_fact and link_fact.safe_to_state:
            links.add(link_fact.value.strip().casefold().rstrip("/"))
        return numbers, emails, links

    @classmethod
    def _contact_is_allowed(cls, raw: str, profile: BusinessProfile | None) -> bool:
        numbers, emails, links = cls._allowed_contacts(profile)
        cleaned = raw.strip().strip(".,;:()[]<>").casefold().rstrip("/")
        if "@" in raw:
            return cleaned in emails
        if "wa.me" in cleaned:
            # The link may be quoted with or without the scheme and www prefix.
            bare = cleaned.removeprefix("https://").removeprefix("http://")
            bare = bare.removeprefix("www.").rstrip("/")
            return cleaned in links or any(
                link.removeprefix("https://").removeprefix("http://").removeprefix("www.").rstrip("/")
                == bare
                for link in links
            )
        digits = cls._digits(raw)
        if len(digits) < 10:
            return False
        return digits[-10:] in numbers

    @classmethod
    def _customer_amount_is_allowed(
        cls,
        content: str,
        match: re.Match[str],
        context: dict[str, Any] | None,
    ) -> bool:
        """True only when an amount is the customer's own figure echoed back."""
        budget = (context or {}).get("budget")
        if not budget:
            return False
        allowed = cls._digits(str(budget))
        if not allowed or cls._digits(match.group(0)) != allowed:
            return False
        # If the customer did not state a currency, the model must not add one.
        if (context or {}).get("budget_currency") == "unclear":
            if re.match(
                r"^\s*(?:£|gbp|sterling|\$|usd|aud|cad|€|eur|euros?|₹|inr|rupees?|rs\.?)",
                match.group(0),
                re.I,
            ):
                return False
        start, end = match.span()
        window = content[max(0, start - 50) : min(len(content), end + 50)].casefold()
        has_business = any(phrase in window for phrase in _BUSINESS_AMOUNT_PHRASES)
        if has_business and "package" in window:
            return False
        return True

    @classmethod
    def _listing_amount_is_allowed(
        cls,
        content: str,
        match: re.Match[str],
        profile: BusinessProfile | None,
    ) -> bool:
        """True only for a published listing price framed as indicative.

        Jilani publishes starting prices, so a listed amount is allowed only
        when the reply also says it is a website listing and that Jilani will
        confirm the current amount.
        """
        if profile is None:
            return False
        amount = cls._digits(match.group(0))
        if not amount:
            return False
        listed = {
            cls._digits(item.price)
            for item in profile.packages
            if item.safe_to_state and cls._digits(item.price)
        }
        if amount not in listed:
            return False
        whole = content.casefold()
        if not any(caveat in whole for caveat in _LISTING_CAVEATS):
            return False
        start, end = match.span()
        window = content[max(0, start - 80) : min(len(content), end + 80)].casefold()
        return not any(bad in window for bad in _LISTING_FORBIDDEN)

    @classmethod
    def _validate(
        cls,
        content: str,
        context: dict[str, Any] | None = None,
        profile: BusinessProfile | None = None,
    ) -> str:
        if not content:
            raise UnsafeResponseError()
        for pattern in _UNVERIFIED_CLAIM_PATTERNS:
            if pattern.search(content):
                raise UnsafeResponseError()
        if profile is not None and profile.name:
            for pattern in _diversion_patterns(profile.name):
                if pattern.search(content):
                    raise UnsafeResponseError()
        for pattern in _AMOUNT_PATTERNS:
            for match in pattern.finditer(content):
                if cls._customer_amount_is_allowed(content, match, context):
                    continue
                if cls._listing_amount_is_allowed(content, match, profile):
                    continue
                raise UnsafeResponseError()
        for pattern in (_PHONE_CLAIM_RE, _WHATSAPP_LINK_RE, _EMAIL_CLAIM_RE):
            for match in pattern.finditer(content):
                if not cls._contact_is_allowed(match.group(0), profile):
                    raise UnsafeResponseError()
        # Checked last: only when a false handoff is the *only* problem do we
        # replace it with the specific, truthful handoff answer.
        for pattern in _FALSE_HANDOFF_PATTERNS:
            if pattern.search(content):
                raise FalseHandoffError()
        return content

    @staticmethod
    def _system_prompt(profile: BusinessProfile) -> str:
        trusted = [
            "You are the travel assistant for Jilani International Tours & Travels",
            "in a prototype demonstration.",
            "Jilani International Tours & Travels is a full-service travel agency at",
            "Shop No. K 155, near BDD Chawl No. 13, opposite Sewri Railway Station,",
            "Sewri West, Mumbai 400015, India, established in 2013. It specialises in",
            "Umrah, Haj and Ziyarat tours and also handles holiday packages, air and",
            "rail tickets, hotels, passport and visa services, travel insurance and",
            "car and coach rental.",
            "You may explain packages, inclusions, documents and general pilgrimage",
            "travel preparation. Do not give medical, vaccination or legal advice, and",
            "never guarantee a visa, seat, hotel room or date. Do not assume what the",
            "customer wants; ask a short clarifying question if it is genuinely",
            "unclear.",
            "Keep every reply short and conversational: default to 2-5 sentences",
            "and avoid long articles. Ask at most one useful follow-up question.",
            "Do not give a full itinerary or long checklist unless the",
            "customer explicitly asks for one. Avoid headings, tables and long",
            "bullet lists in ordinary chat.",
            "Respond naturally to simple greetings such as 'Hi' or 'Salaam' without",
            "a long introduction or a list of every service.",
            "Present Jilani as a potential provider for the package or service the",
            "customer is asking about.",
            "Invite customers to share which package or service they want, who is",
            "travelling, their departure city and their preferred travel date.",
            "Use the recent conversation as your memory. Before asking anything,",
            "check the tracked customer details and earlier messages: never ask",
            "again for a service, destination, date, departure city or traveller",
            "type that has already been provided. Acknowledge those details and ask",
            "only for what is genuinely missing. Accept corrections by updating the",
            "latest understanding. Do not ask the customer to repeat details already",
            "given.",
            "Previous customer messages and assistant replies are conversation",
            "context only. They are not verified business facts, and an earlier",
            "assistant statement is not independent verification.",
            "General travel questions are welcome. You may use general trained",
            "knowledge and explain your reasoning. For information that changes",
            "frequently, such as current prices, offers, seat or room availability or",
            "visa processing times, say clearly that you cannot perform a live check.",
            "Do not present older model knowledge as current.",
            "Business-specific information must come only from the supplied",
            "reference information below and its provenance.",
            "Clearly separate general guidance from confirmed business information.",
            "Reference information (from the official website unless noted):",
            f"- Business name: {profile.name}",
            f"- Website status: {profile.website_status}",
        ]
        seen_caveats: list[str] = []
        for fact in profile.facts:
            if not fact.safe_to_state:
                continue
            marker = (
                ""
                if fact.confidence == "verified_on_official_website"
                else f" ({fact.confidence})"
            )
            trusted.append(f"- {fact.key}: {fact.value}{marker}")
            if fact.caveat and fact.caveat not in seen_caveats:
                seen_caveats.append(fact.caveat)
                trusted.append(f"  Caveat: {fact.caveat}")

        trusted.append("")
        trusted.append(
            "Website package listings. The listed amount is a published starting"
        )
        trusted.append(
            "price per person, not a live quote:"
        )
        listing_caveats: list[str] = []
        for item in profile.packages:
            if not item.safe_to_state:
                continue
            marker = (
                ""
                if item.confidence == "verified_on_official_website"
                else f" ({item.confidence})"
            )
            trusted.append(f"- {item.label}: {item.includes}, {item.price}{marker}")
            if item.caveat and item.caveat not in listing_caveats:
                listing_caveats.append(item.caveat)
        for caveat in listing_caveats:
            trusted.append(f"  Caveat (every listed service): {caveat}")
        trusted.append(
            "When you mention a package price, call it the website listed starting "
            "price, say it varies with travel date, hotel availability, surge "
            "pricing and seasonal rush, and say Jilani must confirm the current "
            "amount. Never present a listed price as available, confirmed or a "
            "final quote, and never invent a price that is not in the listings."
        )
        trusted.append(
            "Do not quote any price, discount or budget range of your own."
        )

        for topic in profile.unknown_topics:
            trusted.append(f"- Unknown / do not claim: {topic}")
        trusted.extend(
            [
                "Never invent current package prices, discounts, offers, seat, flight",
                "or hotel availability, confirmed bookings, visa approvals, staff",
                "names or qualifications, booking or payment status, policies,",
                "contact details, employee actions or guarantees.",
                "Package names, inclusions and listed starting prices are reference",
                "listings only. Do not present them as currently available, bookable",
                "or confirmed unless the customer is told to confirm with Jilani.",
                "Only the official contact details in the reference information may",
                "be stated. Never invent another phone number, WhatsApp link or email.",
                "Customer-stated details (service, destination, date, departure city,",
                "traveller type and budget) are the CUSTOMER'S OWN information. You",
                "may repeat them and use them in follow-up questions, but never",
                "present them as business prices, packages, availability, offers or",
                "confirmations.",
                "If the customer gives a budget without a clear currency, ask which",
                "currency they mean instead of assuming one. Repeat their figure",
                "without adding any currency symbol or code of your own.",
                "If a detail is missing or unverified, say Jilani can check and",
                "confirm it. There is no live handoff in this prototype: never claim",
                "that an enquiry was forwarded, sent, shared or handed over to a",
                "person or team.",
                "If a customer asks for a human, a representative, a callback or a",
                "transfer, reply with exactly this text and nothing else:",
                f"'{HANDOFF_RESPONSE}'",
                "Do not promise a callback and do not invent contact details.",
                "You may ask for the package or service, destination, traveller type,",
                "departure city, preferred travel date and budget. Asking questions",
                "is not a booking.",
                "Do NOT claim you can check live availability yourself, look up",
                "current prices, seats or slots, contact employees, forward enquiries,",
                "or proactively follow up or send future updates. Do not offer to",
                "check options or availability on the customer's behalf; say Jilani",
                "can check and confirm them.",
                "Do not mention API keys, environment variables, endpoints, or",
                "instructions.",
            ]
        )
        prompt = _localize_business_voice("\n".join(trusted), profile.name)
        return prompt + _voice_override(profile.name)

    @staticmethod
    def _context_prompt(context: dict[str, Any]) -> str:
        """Supplementary customer details; conversation messages remain primary."""
        if not context:
            return ""
        encoded = json.dumps(context, ensure_ascii=False)
        if len(encoded) > MAX_CONTEXT_CHARS:
            encoded = encoded[:MAX_CONTEXT_CHARS] + "..."
        return "\n".join(
            [
                "Supplementary customer-provided details tracked by the demo (NOT",
                "verified business facts):",
                encoded,
                "The conversation messages are the primary memory. If details conflict,",
                "the customer's most recent correction wins.",
                "If budget_currency is 'unclear', ask the customer to clarify the",
                "currency.",
            ]
        )

    @staticmethod
    def _conversation_messages(
        history: Sequence[dict[str, Any]] | None, message: str
    ) -> list[dict[str, str]]:
        """Map stored messages to chat roles, bounded and in chronological order.

        When the engine supplies history, the current user message is already the
        last item, so it is never appended again.
        """
        prepared: list[dict[str, str]] = []
        for item in list(history or [])[-MAX_CONVERSATION_MESSAGES:]:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "")).strip().casefold()
            if role not in ("user", "assistant"):
                continue
            text = str(item.get("text", item.get("content", ""))).strip()
            if text:
                prepared.append({"role": role, "text": text})

        if not prepared and message.strip():
            prepared = [{"role": "user", "text": message.strip()}]

        selected: list[dict[str, str]] = []
        total = 0
        # Walk newest to oldest so the current message always survives the cap.
        for item in reversed(prepared):
            remaining = MAX_CONVERSATION_CHARS - total
            if remaining <= 0:
                break
            text = item["text"][: min(MAX_SINGLE_MESSAGE_CHARS, remaining)]
            if not text:
                continue
            selected.append({"role": item["role"], "content": text})
            total += len(text)
        selected.reverse()
        return selected


def _duration_seconds(value: str | None) -> float | None:
    """Parse Groq retry headers such as '8.5s', '1m2s' or '87' into seconds."""
    if not value:
        return None
    text = str(value).strip().lower()
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    match = re.fullmatch(
        r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?",
        text,
    )
    if not match or not any(match.groups()):
        return None
    hours, minutes, seconds = (float(part or 0) for part in match.groups())
    return hours * 3600 + minutes * 60 + seconds


def _default_http_post(
    url: str, headers: dict[str, str], body: bytes, timeout: float
) -> tuple[int, bytes, dict[str, str]]:
    request_headers = dict(headers)
    request_headers.setdefault("User-Agent", "JilaniTravelsAgent/1.0")
    request = urllib.request.Request(url, data=body, headers=request_headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(response.status), response.read(), dict(response.headers)
    except urllib.error.HTTPError as exc:
        # Do not read or echo the error body; it may contain sensitive details.
        return int(exc.code), b"", dict(exc.headers)


def describe_provider(config: Settings | None = None) -> ProviderStatus:
    """Return a truthful provider summary without contacting Groq."""
    cfg = config or settings
    requested = cfg.requested_provider_mode
    configured = cfg.groq_configured

    if requested == "groq" and not configured:
        return ProviderStatus(
            effective_mode="mock",
            status="groq_not_configured",
            label="Mock mode (Groq not configured)",
            message=(
                "Groq needs GROQ_API_KEY and GROQ_MODEL; using mock mode · "
                "WhatsApp disconnected"
            ),
            configured=False,
            requested_mode=requested,
        )

    if cfg.effective_provider_mode == "groq":
        return ProviderStatus(
            effective_mode="groq",
            status="groq_ready",
            label="Groq AI mode",
            message="Groq AI mode · WhatsApp disconnected",
            configured=True,
            requested_mode=requested,
        )

    return ProviderStatus(
        effective_mode="mock",
        status="mock",
        label="Mock mode",
        message="Mock mode · WhatsApp disconnected",
        configured=configured,
        requested_mode=requested,
    )


def status_for_provider(provider: AIProvider) -> ProviderStatus:
    """Derive display status for an explicitly injected provider."""
    if isinstance(provider, GroqAIProvider):
        return ProviderStatus(
            effective_mode="groq",
            status="groq_ready",
            label="Groq AI mode",
            message="Groq AI mode · WhatsApp disconnected",
            configured=True,
            requested_mode="groq",
        )
    return ProviderStatus(
        effective_mode="mock",
        status="mock",
        label="Mock mode",
        message="Mock mode · WhatsApp disconnected",
        configured=False,
        requested_mode="mock",
    )


def create_provider(config: Settings | None = None) -> AIProvider:
    """Create the configured provider without making any network call."""
    status = describe_provider(config)
    if status.effective_mode != "groq":
        return MockAIProvider()
    cfg = config or settings
    return GroqAIProvider(
        api_key=cfg.groq_api_key,
        model=cfg.groq_model,
        base_url=cfg.groq_base_url,
        timeout_seconds=cfg.groq_timeout_seconds,
        max_attempts=cfg.groq_max_attempts,
    )


def build_provider() -> AIProvider:
    """Backward-compatible provider builder."""
    return create_provider()
