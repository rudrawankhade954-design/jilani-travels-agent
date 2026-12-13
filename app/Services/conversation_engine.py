"""Conversation engine: intent, context and provenance-safe replies."""

from __future__ import annotations

import re
from typing import Any

from app.Core.memory_store import InMemoryConversationStore
from app.Models.business import BusinessProfile
from app.Services.ai_provider import (
    MAX_CONVERSATION_MESSAGES,
    AIProvider,
    FalseHandoffError,
    ProviderError,
    ProviderStatus,
    UnsafeResponseError,
    create_provider,
    describe_provider,
    status_for_provider,
)
from app.Services.knowledge import load_knowledge

MONTHS = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)

WEEKDAYS = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)

# Service names as the website presents them. Ordered so longer or more
# specific phrases win before shorter ones.
SERVICES = (
    ("umrah package", "Umrah package"),
    ("umrah tour", "Umrah package"),
    ("umrah visa", "Umrah visa"),
    ("umrah", "Umrah package"),
    ("haj package", "Haj tour"),
    ("haj tour", "Haj tour"),
    ("haj", "Haj tour"),
    ("ziyarat tour", "Ziyarat tour"),
    ("ziyarat", "Ziyarat tour"),
    ("holiday package", "Holiday package"),
    ("holiday tour", "Holiday package"),
    ("sightseeing", "Sightseeing tour"),
    ("tour package", "Tour package"),
    ("air ticket", "Air ticket booking"),
    ("flight booking", "Air ticket booking"),
    ("flight", "Air ticket booking"),
    ("airline", "Air ticket booking"),
    ("railway ticket", "Railway ticket booking"),
    ("train ticket", "Railway ticket booking"),
    ("rail ticket", "Railway ticket booking"),
    ("train", "Railway ticket booking"),
    ("hotel booking", "Hotel booking"),
    ("hotel", "Hotel booking"),
    ("passport", "Passport service"),
    ("visa", "Visa service"),
    ("travel insurance", "Travel insurance"),
    ("insurance", "Travel insurance"),
    ("coach rental", "Car and coach rental"),
    ("car rental", "Car and coach rental"),
    ("cab", "Car and coach rental"),
    ("car", "Car and coach rental"),
    ("tour operator", "Tour operator services"),
)

# Traveller types are recorded as context only; the assistant never assumes
# who is travelling.
TRAVELLERS = (
    ("senior citizen", "senior citizen"),
    ("senior", "senior citizen"),
    ("elderly", "senior citizen"),
    ("family", "family"),
    ("group", "group"),
    ("couple", "couple"),
    ("honeymoon", "couple"),
    ("child", "child"),
    ("children", "child"),
    ("kid", "child"),
    ("infant", "infant"),
    ("baby", "infant"),
    ("pilgrim", "pilgrim"),
    ("pilgrims", "pilgrim"),
    ("zaireen", "pilgrim"),
    ("hajji", "pilgrim"),
    ("solo", "solo traveller"),
    ("myself", "solo traveller"),
    ("wife", "family"),
    ("husband", "family"),
    ("mother", "family"),
    ("father", "family"),
    ("parents", "family"),
)

# Departure cities are acknowledged so the assistant can tie the enquiry to the
# right package, without pretending to confirm flights.
AREAS = (
    ("mumbai", "Mumbai"),
    ("delhi", "Delhi"),
    ("new delhi", "Delhi"),
    ("ahmedabad", "Ahmedabad"),
    ("kolkata", "Kolkata"),
    ("chennai", "Chennai"),
    ("surat", "Surat"),
    ("hyderabad", "Hyderabad"),
    ("bengaluru", "Bengaluru"),
    ("bangalore", "Bengaluru"),
    ("bhopal", "Bhopal"),
    ("lucknow", "Lucknow"),
    ("jaipur", "Jaipur"),
    ("pune", "Pune"),
    ("kanpur", "Kanpur"),
    ("nagpur", "Nagpur"),
    ("patna", "Patna"),
    ("sewri", "Sewri"),
)

# Holy cities and destinations named on the website.
DESTINATIONS = (
    ("makkah", "Makkah"),
    ("mecca", "Makkah"),
    ("madinah", "Madina"),
    ("madina", "Madina"),
    ("medina", "Madina"),
    ("jeddah", "Jeddah"),
    ("saudi arabia", "Saudi Arabia"),
    ("karbala", "Karbala"),
    ("baghdad", "Baghdad"),
    ("iraq", "Iraq"),
)

WORD_NUMBERS = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}

# A request for a person is normal enquiry behaviour; the demo simply cannot
# perform a transfer. Detected before the generic "contact" intent.
HUMAN_ASSISTANCE_RE = re.compile(
    r"\b(?:human|real\s+person|representative|live\s+agent|advisor|adviser)\b"
    r"|\b(?:speak|talk)\s+(?:to|with)\s+(?:a\s+)?"
    r"(?:human|person|representative|agent|someone|advisor|adviser|manager|team)\b"
    r"|\b(?:call|contact|get\s+back\s+to)\s+me\b"
    r"|\bcallback\b",
    re.IGNORECASE,
)

# A pure greeting is handled as a greeting; "Hi, I want Umrah details" is not.
GREETING_ONLY_RE = re.compile(
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|salaam|salam|assalam)"
    r"(?:[\s,.!]*(?:there|sir|madam|alaikum|alaikum\s+warahmatullah))?[\s,.!]*$",
    re.IGNORECASE,
)

WEBSITE_RE = re.compile(
    r"\b(?:website|web\s*site|official\s+site|jilanitravel\.in|jilani)\b",
    re.IGNORECASE,
)
HOURS_RE = re.compile(
    r"\b(?:open|opening|closed|close|closing|hours|timings?|what\s+time\s+(?:do\s+you|are\s+you))\b",
    re.IGNORECASE,
)
CONTACT_RE = re.compile(
    r"\b(?:phone|telephone|contact|whatsapp|email|e-mail|number|instagram)\b|\bcall\b",
    re.IGNORECASE,
)
LOCATION_RE = re.compile(
    r"\b(?:address|located|location|where\s+are\s+you|your\s+(?:office|shop|place)|"
    r"sewri|directions|landmark|office)\b",
    re.IGNORECASE,
)
APPOINTMENT_RE = re.compile(
    r"\b(?:appointment|appointments|book|booking|booked|reserve|reservation|"
    r"seat|seats|slot|slots|schedule|availability|available\s+(?:date|seat|slot)|"
    r"departure|depart|travel\s+date|date\s+of\s+travel|enquir(?:y|e|ies)|"
    r"reserve\s+a\s+seat|group\s+booking|can\s+i\s+(?:book|join|travel))\b",
    re.IGNORECASE,
)
VISA_RE = re.compile(
    r"\b(?:visas?|passports?|documents?|photographs?|pan\s+card|"
    r"paperwork|checklist)\b",
    re.IGNORECASE,
)
PAYMENT_RE = re.compile(
    r"\b(?:pay|payment|payments|deposit|deposits|advance|instalment|installment|"
    r"balance|upi|gpay|google\s+pay|phonepe|card\s+payment|cash|online\s+payment)\b",
    re.IGNORECASE,
)
POLICY_RE = re.compile(
    r"\b(?:cancel|cancellation|reschedule|rescheduling|refund|refunds|terms|"
    r"conditions|policy|policies|amend|amendment)\b",
    re.IGNORECASE,
)
# Promotional language only. A plain "do you offer Umrah packages?" is a
# service question, not an offer enquiry.
OFFERS_RE = re.compile(
    r"\b(?:any\s+offers?|current\s+offers?|special\s+offers?|offer\s+(?:on|for)|"
    r"deal|deals|discount|discounts|promotion|promotions|coupon|coupons|"
    r"combo|combos|introductory)\b",
    re.IGNORECASE,
)
PRICING_RE = re.compile(
    r"\b(?:price|prices|pricing|cost|costs|charge|charges|rate|rates|fees?|"
    r"quote|quotes|how\s+much|kitna)\b",
    re.IGNORECASE,
)
PACKAGE_RE = re.compile(
    r"\b(?:package|packages|umrah|haj|ziyarat|tour|tours|holiday|holidays|"
    r"group|family|ramadan|ramzan|eid|itinerary|inclusions?|economy|days)\b",
    re.IGNORECASE,
)

# A budget is customer-provided information. Capture it without assuming a
# currency: an explicit symbol is recorded, otherwise the currency is "unclear".
BUDGET_RE = re.compile(
    r"(?:budget|around|under|within|upto|up\s+to|spend)\b"
    r"(?:\s+(?:of|is|about|around|approximately|roughly|near|at|under|within|"
    r"upto|up\s+to|less\s+than))?\s*"
    r"(?P<symbol>£|gbp|\$|usd|€|eur|₹|rs\.?|inr)?\s*"
    r"(?P<amount>\d{1,3}(?:,\d{1,3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(?P<suffix>k|thousand)?\b",
    re.IGNORECASE,
)

# An explicit currency figure stated by the customer is also their own
# information, even when they did not use the word "budget".
EXPLICIT_AMOUNT_RE = re.compile(
    r"(?P<symbol>£|gbp|\$|usd|€|eur|₹|rs\.?|inr)\s*"
    r"(?P<amount>\d{1,3}(?:,\d{1,3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(?P<suffix>k|thousand)?\b",
    re.IGNORECASE,
)

CLOCK_RE = re.compile(
    r"\b(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<period>am|pm)\b"
    r"|\b(?P<hour24>\d{1,2}):(?P<minute24>\d{2})\b",
    re.IGNORECASE,
)
PART_OF_DAY_RE = re.compile(
    r"\b(morning|afternoon|evening|noon|midday|night)\b", re.IGNORECASE
)

NAME_RE = re.compile(
    r"\b(?:my\s+name\s+is|name\s+is|this\s+is|i\s+am|i['’]m)\s+"
    r"(?P<name>[A-Z][A-Za-z'’-]{1,30}(?:\s+[A-Z][A-Za-z'’-]{1,30})?)\b"
)

OCCASIONS = (
    ("ramadan", "Ramadan"),
    ("ramzan", "Ramadan"),
    ("eid", "Eid"),
    ("haj season", "Haj season"),
    ("hajj season", "Haj season"),
    ("school holiday", "school holidays"),
    ("school holidays", "school holidays"),
    ("summer holiday", "summer holidays"),
    ("summer holidays", "summer holidays"),
    ("winter break", "winter holidays"),
    ("anniversary", "anniversary"),
    ("honeymoon", "honeymoon"),
    ("birthday", "birthday"),
    ("corporate", "corporate trip"),
    ("business trip", "business trip"),
    ("family trip", "family trip"),
    ("pilgrimage", "pilgrimage"),
)

_CURRENCY_SYMBOLS = {
    "£": "£",
    "gbp": "£",
    "$": "$",
    "usd": "$",
    "€": "€",
    "eur": "€",
    "₹": "₹",
    "rs": "₹",
    "inr": "₹",
}


def _currency_symbol(raw: str | None) -> str:
    if not raw:
        return ""
    return _CURRENCY_SYMBOLS.get(raw.strip().casefold().rstrip("."), "")


def _has_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(term in text for term in terms)


def _match_service(lower: str) -> str | None:
    found: list[tuple[int, str]] = []
    for term, label in SERVICES:
        match = re.search(rf"\b{re.escape(term)}s?\b", lower)
        if match:
            found.append((match.start(), label))
    if not found:
        return None
    ordered: list[str] = []
    for _position, label in sorted(found, key=lambda item: item[0]):
        if label not in ordered:
            ordered.append(label)
    return ", ".join(ordered)


def extract_context(message: str) -> dict[str, Any]:
    """Extract only explicitly stated details, never assumed ones."""
    lower = message.casefold()
    context: dict[str, Any] = {}

    service = _match_service(lower)
    if service:
        context["service"] = service

    traveller = next(
        (label for term, label in TRAVELLERS if re.search(rf"\b{term}\b", lower)), None
    )
    if traveller:
        context["traveller"] = traveller

    destination = next(
        (label for term, label in DESTINATIONS if re.search(rf"\b{term}\b", lower)), None
    )
    if destination:
        context["destination"] = destination

    dates: list[str] = []
    for weekday in WEEKDAYS:
        if re.search(rf"\b{weekday}\b", lower):
            dates.append(weekday.title())
    if re.search(r"\btoday\b", lower):
        dates.append("today")
    if re.search(r"\bday\s+after\s+tomorrow\b", lower):
        dates.append("day after tomorrow")
    elif re.search(r"\btomorrow\b", lower):
        dates.append("tomorrow")
    for month in MONTHS:
        if re.search(rf"\b{month}\b", lower):
            dates.append(month.title())
    numeric_date = re.search(
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?"
        r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
        r"nov(?:ember)?|dec(?:ember)?)\b",
        lower,
    )
    if numeric_date:
        dates.append(f"{numeric_date.group(1)} {numeric_date.group(2).title()}")
    relative = re.search(
        r"\b(?:this|next|coming)\s+(?:week|weekend|month|saturday|sunday)\b", lower
    )
    if relative:
        dates.append(relative.group(0))
    if re.search(r"\btonight\b", lower):
        dates.append("today")
    if dates:
        seen: list[str] = []
        for item in dates:
            if item not in seen:
                seen.append(item)
        context["date"] = ", ".join(seen)

    duration = re.search(
        r"\b(?P<days>\d{1,2})\s*(?:days?|nights?)\b", lower
    )
    if duration:
        context["duration"] = f"{duration.group('days')} days"

    clock = CLOCK_RE.search(message)
    if clock:
        if clock.group("hour"):
            value = f"{clock.group('hour')}"
            if clock.group("minute"):
                value += f":{clock.group('minute')}"
            value += clock.group("period").lower()
            context["time"] = value
        else:
            context["time"] = f"{clock.group('hour24')}:{clock.group('minute24')}"
    else:
        part = PART_OF_DAY_RE.search(lower)
        if part:
            context["time"] = part.group(0).lower()

    areas = [
        (lower.find(term), label)
        for term, label in AREAS
        if re.search(rf"\b{re.escape(term)}\b", lower)
    ]
    if areas:
        ordered_areas: list[str] = []
        # Prefer the longer specific label at the same spot.
        for _position, label in sorted(
            areas, key=lambda item: (item[0], -len(item[1]))
        ):
            if label not in ordered_areas:
                ordered_areas.append(label)
        # Drop a shorter area label contained inside a longer one.
        ordered_areas = [
            label
            for label in ordered_areas
            if not any(
                label != other and label.casefold() in other.casefold()
                for other in ordered_areas
            )
        ]
        context["location"] = ", ".join(ordered_areas)

    occasion = next((label for term, label in OCCASIONS if term in lower), None)
    if occasion:
        context["occasion"] = occasion

    budget = BUDGET_RE.search(message) or EXPLICIT_AMOUNT_RE.search(message)
    if budget:
        symbol = _currency_symbol(budget.group("symbol"))
        amount = budget.group("amount")
        suffix = (budget.group("suffix") or "").lower()
        # Keep the customer's figure exactly as stated; never assume a currency.
        context["budget"] = f"{symbol}{amount}{suffix}"
        context["budget_currency"] = symbol or "unclear"

    name = NAME_RE.search(message)
    if name:
        context["name"] = name.group("name").strip()

    return context


def merge_context(
    existing: dict[str, Any], incoming: dict[str, Any]
) -> dict[str, Any]:
    merged = dict(existing or {})
    for key, value in incoming.items():
        if value:
            merged[key] = value
    return merged


def detect_intent(message: str) -> str:
    lower = message.casefold().strip()

    # Only a greeting on its own is a greeting. A greeting plus a real question
    # should reach the substantive intent instead.
    if GREETING_ONLY_RE.match(lower):
        return "greeting"
    if WEBSITE_RE.search(message):
        return "website"
    if HUMAN_ASSISTANCE_RE.search(message):
        return "human_assistance"
    if POLICY_RE.search(message):
        return "policy"
    if PAYMENT_RE.search(message):
        return "payment"
    if VISA_RE.search(message):
        return "visa"
    if OFFERS_RE.search(message):
        return "offers"
    if HOURS_RE.search(message):
        return "hours"
    if CONTACT_RE.search(message):
        return "contact"
    if PRICING_RE.search(message):
        return "pricing"
    if APPOINTMENT_RE.search(message):
        return "appointment"
    if PACKAGE_RE.search(message):
        return "packages"
    if _match_service(lower) or _has_any(
        lower, ("service", "services", "do you do", "can you do", "offer", "arrange")
    ):
        return "services"
    if LOCATION_RE.search(message):
        return "location"
    if _has_any(
        lower, ("who are you", "what are you", "about jilani", "about the agency")
    ):
        return "about"
    if _has_any(lower, ("thank", "thanks", "shukriya")):
        return "thanks"
    return "unknown"


def next_state(current: str, intent: str) -> str:
    if intent in {"appointment", "packages", "offers", "pricing", "visa"}:
        return "collecting_details"
    if intent == "unknown":
        return current or "initial"
    return "enquiring"


class JilaniTravelsConversationEngine:
    """Handles one message for one browser client in temporary memory only.

    No database, file write, transcript, or backup is used in this demo.
    """

    def __init__(
        self,
        store: InMemoryConversationStore | None = None,
        provider: AIProvider | None = None,
        profile: BusinessProfile | None = None,
    ) -> None:
        self.store = store or InMemoryConversationStore()
        if provider is None:
            self.provider = create_provider()
            self.provider_status = describe_provider()
        else:
            self.provider = provider
            self.provider_status = status_for_provider(provider)
        self.profile = profile or load_knowledge()

    def handle(self, client_id: str, message: str, reset: bool = False) -> dict[str, Any]:
        if not client_id or not client_id.strip():
            raise ValueError("client_id is required")
        text = (message or "").strip()
        if not text:
            raise ValueError("message is required")

        if reset:
            self.start_new(client_id)

        conversation = self.store.get_conversation(client_id) or self.store.create_conversation(
            client_id
        )
        existing_context = conversation.get("context") or {}
        incoming_context = extract_context(text)
        merged_context = merge_context(existing_context, incoming_context)
        intent = detect_intent(text)

        # Short answers such as "next Friday" or "a 15 day package for two"
        # continue the enquiry instead of starting a generic question.
        if intent in {"services", "packages", "visa"} and any(
            incoming_context.get(key)
            for key in ("date", "time", "name", "occasion", "destination", "duration")
        ):
            intent = "appointment"
        if intent == "unknown" and any(
            incoming_context.get(key)
            for key in (
                "service",
                "date",
                "time",
                "location",
                "traveller",
                "occasion",
                "destination",
                "duration",
                "name",
            )
        ):
            intent = "appointment"

        state = next_state(conversation.get("state", "initial"), intent)

        self.store.add_message(client_id, "user", text)
        self.store.save_conversation(client_id, state, merged_context)

        # The current user message is already stored. Pass the stored window as-is:
        # the provider maps it to chat roles without appending it again.
        conversation_history = self.store.get_messages(
            client_id, limit=MAX_CONVERSATION_MESSAGES
        )

        error: str | None = None
        try:
            response = self.provider.generate(
                message=text,
                intent=intent,
                context=merged_context,
                profile=self.profile,
                state=state,
                history=conversation_history,
            )
            active_status = self.provider_status
        except FalseHandoffError as exc:
            # The model proposed a handoff this prototype cannot perform.
            response = exc.safe_message
            active_status = ProviderStatus(
                effective_mode=self.provider.mode,
                status="groq_guardrail",
                label="AI guardrail",
                message=response,
                configured=self.provider_status.configured,
                requested_mode=self.provider_status.requested_mode,
            )
        except UnsafeResponseError:
            # Provide a context-aware safe fallback instead of the internal
            # guardrail message. Keep the guardrail status for diagnostics.
            response = self._safe_fallback_response(
                message=text,
                intent=intent,
                context=merged_context,
                state=state,
            )
            active_status = ProviderStatus(
                effective_mode=self.provider.mode,
                status="groq_guardrail",
                label="AI guardrail",
                message=response,
                configured=self.provider_status.configured,
                requested_mode=self.provider_status.requested_mode,
            )
        except ProviderError as exc:
            # Never fall back to mock output and claim real AI is working.
            error = exc.safe_message
            response = error
            active_status = ProviderStatus(
                effective_mode=self.provider.mode,
                status="groq_error",
                label="AI provider error",
                message=error,
                configured=self.provider_status.configured,
                requested_mode=self.provider_status.requested_mode,
            )

        self.store.add_message(client_id, "assistant", response)

        result = {
            "client_id": client_id,
            "response": response,
            "state": state,
            "intent": intent,
            "context": merged_context,
            "provider_mode": self.provider.mode,
            "provider_status": active_status.status,
            "provider_label": active_status.label,
            "provider_message": active_status.message,
            "whatsapp_status": "disconnected",
        }
        if active_status.status == "groq_guardrail":
            result["guardrail"] = "unverified_claim"
        if error:
            result["error"] = error
        return result

    def _safe_fallback_response(
        self,
        message: str,
        intent: str,
        context: dict[str, Any],
        state: str,
    ) -> str:
        """Deterministic safe fallback when a Groq response fails validation."""
        _ = message, state
        budget = context.get("budget")
        budget_currency = context.get("budget_currency", "unclear")
        name = context.get("name")
        service = context.get("service")
        traveller = context.get("traveller")
        destination = context.get("destination")
        date = context.get("date")
        time = context.get("time")
        duration = context.get("duration")
        location = context.get("location")
        occasion = context.get("occasion")

        parts: list[str] = []
        if traveller:
            parts.append(f"a {traveller} traveller")
        if service:
            parts.append(f"{service}")
        if destination:
            parts.append(f"{destination}")
        if duration:
            parts.append(f"{duration}")
        if date:
            parts.append(f"{date}")
        if time:
            parts.append(f"{time}")
        if location:
            parts.append(f"departing from {location}")
        if occasion:
            parts.append(f"{occasion} occasion")

        if budget:
            if budget_currency == "unclear":
                base = "Thanks for sharing your budget. Which currency should I read that in?"
            else:
                base = f"Thanks! I've noted your budget of {budget}."
        elif parts:
            base = "Thanks for those details."
        else:
            base = "Thanks for your message."

        if name:
            base = f"Thanks, {name}. " + base.removeprefix("Thanks for those details. ").removeprefix("Thanks for your message. ")

        if parts:
            base += f" I've recorded: {', '.join(parts)}."

        base += (
            " I can use this to shape the enquiry, but I can't check availability, "
            "confirm a package, price or payment here."
        )

        if not (budget and budget_currency == "unclear"):
            missing = []
            if not service:
                missing.append("which package or service you want")
            if not destination and "umrah" not in (service or "").casefold():
                missing.append("your destination")
            if not date:
                missing.append("your preferred travel date")
            if not location:
                missing.append("your departure city")
            if missing:
                ask = missing[0] if len(missing) == 1 else ", ".join(missing[:-1]) + " and " + missing[-1]
                base += f" If you'd like, share {ask}."

        return base

    def start_new(self, client_id: str) -> dict[str, Any]:
        self.store.reset_conversation(client_id)
        self.store.create_conversation(client_id)
        greeting = self.provider.NEW_CONVERSATION_MESSAGE
        self.store.add_message(client_id, "assistant", greeting)
        return {
            "client_id": client_id,
            "status": "started",
            "state": "initial",
            "provider_mode": self.provider.mode,
            "provider_status": self.provider_status.status,
            "provider_label": self.provider_status.label,
            "provider_message": self.provider_status.message,
            "whatsapp_status": "disconnected",
        }

    def get_history(self, client_id: str) -> dict[str, Any]:
        conversation = self.store.get_conversation(client_id) or self.store.create_conversation(
            client_id
        )
        return {
            "client_id": client_id,
            "state": conversation.get("state", "initial"),
            "context": conversation.get("context") or {},
            "messages": self.store.get_messages(client_id),
            "provider_mode": self.provider.mode,
            "provider_status": self.provider_status.status,
            "provider_label": self.provider_status.label,
            "provider_message": self.provider_status.message,
            "whatsapp_status": "disconnected",
        }
