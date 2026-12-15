"""Regression tests for accepting a customer's own amount safely.

A customer's budget is enquiry context, never a business price. All Groq paths
use mocked HTTP transport.
"""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

from app.Core.memory_store import InMemoryConversationStore
from app.Services.ai_provider import GroqAIProvider, MockAIProvider
from app.Services.conversation_engine import (
    JilaniTravelsConversationEngine,
    extract_context,
)
from app.Services.knowledge import load_knowledge

TEST_KEY = "budget-fix-test-key-not-a-real-secret"
TEST_MODEL = "budget-fix-test-model"


def completion(text: str) -> bytes:
    return json.dumps(
        {"choices": [{"message": {"role": "assistant", "content": text}}]}
    ).encode("utf-8")


def provider_replying(*replies: str) -> tuple[GroqAIProvider, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    remaining = list(replies)

    def transport(url: str, headers: dict[str, str], payload: bytes, timeout: float):
        calls.append(
            {
                "url": url,
                "headers": dict(headers),
                "payload": json.loads(payload.decode("utf-8")),
            }
        )
        text = remaining.pop(0) if remaining else "Which package are you interested in?"
        return 200, completion(text)

    provider = GroqAIProvider(
        api_key=TEST_KEY,
        model=TEST_MODEL,
        transport=transport,
        sleep_func=lambda _delay: None,
    )
    return provider, calls


def engine_replying(
    *replies: str,
) -> tuple[JilaniTravelsConversationEngine, list[dict[str, Any]]]:
    provider, calls = provider_replying(*replies)
    engine = JilaniTravelsConversationEngine(
        store=InMemoryConversationStore(), provider=provider
    )
    return engine, calls


def test_customer_budget_without_currency_asks_for_clarification() -> None:
    safe_reply = "Thanks for sharing your budget. Which currency should I use?"
    engine, _calls = engine_replying(safe_reply)
    result = engine.handle("budget-no-currency", "My budget is around 75000.")

    assert result["provider_status"] == "groq_ready"
    assert result["response"] == safe_reply
    assert "currency" in result["response"].casefold()
    assert "unverified claim" not in result["response"].casefold()
    assert result["context"]["budget_currency"] == "unclear"


def test_customer_budget_in_rupees_accepted_and_noted() -> None:
    safe_reply = "Thanks! I've noted your budget of \u20b975,000."
    engine, _calls = engine_replying(safe_reply)
    result = engine.handle("budget-inr", "My budget is \u20b975,000 for an Umrah package.")

    assert result["provider_status"] == "groq_ready"
    assert "\u20b975,000" in result["response"]
    assert "unverified claim" not in result["response"].casefold()


def test_customer_budget_with_question_is_echoed_safely() -> None:
    safe_reply = (
        "Thanks for your budget of \u20b975,000. I can't confirm which package fits "
        "this budget, but I can help shape the enquiry."
    )
    engine, _calls = engine_replying(safe_reply)
    result = engine.handle(
        "budget-package-possible",
        "I have \u20b975,000. Is a 15 day Umrah package possible?",
    )

    assert result["provider_status"] == "groq_ready"
    assert "\u20b975,000" in result["response"]
    # The AI's own self-disclaimer is filtered out of the reply; the
    # customer's budget must still be echoed and nothing confirmed.
    assert "shape the enquiry" not in result["response"].casefold()
    assert "we confirm" not in result["response"].casefold()


def test_budget_context_accumulates_across_multiple_messages() -> None:
    engine, calls = engine_replying(
        "Thanks! I've noted your budget of \u20b975,000. Which month are you considering?",
        "Noted: your budget is \u20b975,000 and you would depart from Mumbai.",
        "Thanks, I've recorded your March travel preference with a \u20b975,000 budget.",
    )
    first = engine.handle(
        "budget-multi", "My budget is \u20b975,000 for an Umrah package."
    )
    second = engine.handle("budget-multi", "From Mumbai.")
    third = engine.handle("budget-multi", "In March.")

    assert first["provider_status"] == "groq_ready"
    assert second["provider_status"] == "groq_ready"
    assert third["provider_status"] == "groq_ready"
    assert "\u20b975,000" in json.dumps(calls[1]["payload"], ensure_ascii=False)
    assert "Mumbai" in json.dumps(calls[1]["payload"], ensure_ascii=False)
    assert "March" in json.dumps(calls[2]["payload"], ensure_ascii=False)
    history = engine.get_history("budget-multi")
    assert history["context"]["budget"] == "\u20b975,000"
    assert history["context"]["service"] == "Umrah package"
    assert history["context"]["location"] == "Mumbai"
    assert history["context"]["date"] == "March"


def test_groq_presents_customer_budget_as_business_price_blocked() -> None:
    blocked, _calls = engine_replying(
        "Jilani International Umrah package costs \u20b975,000."
    )
    result = blocked.handle("budget-attribution", "My budget is \u20b975,000.")

    assert result["provider_status"] == "groq_guardrail"
    assert "costs \u20b975,000" not in result["response"]


def test_groq_invents_package_price_blocked() -> None:
    blocked, _calls = engine_replying(
        "The 15 day Umrah package is available at \u20b91,111."
    )
    result = blocked.handle("budget-invented-price", "Find me a package.")

    assert result["provider_status"] == "groq_guardrail"
    assert "\u20b91,111" not in result["response"]
    assert "available at" not in result["response"].casefold()


def test_groq_unsafe_answer_returns_useful_safe_fallback() -> None:
    unsafe_cases = [
        "Your booking is confirmed and the price is \u20b975,000.",
        "Your payment has been received and your seat is booked.",
        "Seats are available with 20% off.",
        "Your visa is approved for 11 am.",
    ]

    for unsafe_output in unsafe_cases:
        engine, _calls = engine_replying(unsafe_output)
        result = engine.handle("unsafe-" + uuid4().hex, "Can you book it?")

        assert result["provider_status"] == "groq_guardrail"
        assert result["response"]
        assert "unverified claim" not in result["response"].casefold()
        assert "booking is confirmed" not in result["response"].casefold()
        assert "payment has been received" not in result["response"].casefold()
        assert "seats are available" not in result["response"].casefold()
        assert "visa is approved" not in result["response"].casefold()
        assert (
            "share" in result["response"].casefold()
            or "tell" in result["response"].casefold()
            or "let me know" in result["response"].casefold()
        )


def test_groq_genuine_api_failure_is_honest_error() -> None:
    def failing_transport(url: str, headers: dict[str, str], payload: bytes, timeout: float):
        raise ConnectionError("network failure")

    provider = GroqAIProvider(
        api_key=TEST_KEY,
        model=TEST_MODEL,
        transport=failing_transport,
        sleep_func=lambda _delay: None,
    )
    engine = JilaniTravelsConversationEngine(
        store=InMemoryConversationStore(), provider=provider
    )
    result = engine.handle("genuine-failure", "Any message.")

    assert result["provider_status"] == "groq_error"
    assert "error" in result
    assert (
        "unavailable" in result["error"].casefold()
        or "timeout" in result["error"].casefold()
    )


def test_no_misleading_promises_about_handoff() -> None:
    engine, _calls = engine_replying(
        "I'll forward your enquiry to a Jilani International representative."
    )
    result = engine.handle("no-handoff", "Can someone call me?")
    assert result["provider_status"] == "groq_guardrail"
    assert "This demonstration cannot transfer your enquiry" in result["response"]
    assert "+91 84510 11982" in result["response"]

    callback_engine, _callback_calls = engine_replying("A representative will call you.")
    callback_result = callback_engine.handle("callback-promise", "Can someone call me?")
    assert callback_result["provider_status"] == "groq_guardrail"
    assert "This demonstration cannot transfer your enquiry" in callback_result["response"]

    offer_engine, _offer_calls = engine_replying(
        "That is a website listing. Would you like me to pass that on?"
    )
    offer_result = offer_engine.handle("handoff-offer", "What is the 15 day price?")
    assert offer_result["provider_status"] == "groq_guardrail"
    assert "This demonstration cannot transfer your enquiry" in offer_result["response"]


def test_system_prompt_forbids_misleading_promises() -> None:
    prompt = GroqAIProvider._system_prompt(load_knowledge())
    assert "There is no live handoff" in prompt
    assert "never claim" in prompt
    assert "Do NOT claim you can check live availability" in prompt


def test_mock_provider_handles_budget_without_currency() -> None:
    engine = JilaniTravelsConversationEngine(store=InMemoryConversationStore())
    result = engine.handle("mock-budget-no-currency", "My budget is around 75000.")

    assert "currency" in result["response"].casefold()
    assert "unverified claim" not in result["response"].casefold()
    assert "75000" in result["response"]


def test_mock_provider_handles_budget_with_currency() -> None:
    engine = JilaniTravelsConversationEngine(store=InMemoryConversationStore())
    result = engine.handle(
        "mock-budget-with-currency", "My budget is \u20b975,000 for an Umrah package."
    )

    assert "\u20b975,000" in result["response"]
    assert "unverified claim" not in result["response"].casefold()


def test_safe_fallback_includes_context_details() -> None:
    engine, _calls = engine_replying(
        "Jilani International Umrah package costs \u20b975,000 for your trip."
    )
    result = engine.handle(
        "fallback-context",
        "My budget is \u20b975,000 for an Umrah package from Mumbai in March.",
    )

    assert result["provider_status"] == "groq_guardrail"
    assert "\u20b975,000" in result["response"]
    assert "Mumbai" in result["response"]
    assert "March" in result["response"]
    assert "can confirm" not in result["response"].casefold()
    assert "we confirm" not in result["response"].casefold()
    assert "please contact jilani directly" not in result["response"].casefold()
    assert "verify current details" not in result["response"].casefold()


def test_safe_fallback_does_not_redirect_to_contact_when_details_complete() -> None:
    engine, _calls = engine_replying(
        "Your booking is confirmed for an Umrah package.",
        "Your booking is confirmed for March.",
        "Your booking is confirmed for \u20b980,000.",
    )
    engine.handle("fallback-complete", "I'd like a 15 day Umrah package in March")
    engine.handle("fallback-complete", "From Mumbai")
    result = engine.handle("fallback-complete", "My budget is \u20b980,000.")

    # This reply is unsafe and should be replaced by the deterministic fallback.
    assert result["provider_status"] == "groq_guardrail"
    response = result["response"].casefold()
    assert "umrah package" in response
    assert "march" in response
    assert "please contact jilani directly" not in response
    assert "verify current details" not in response
    assert "booking is confirmed" not in response


def test_explicit_amount_without_budget_keyword() -> None:
    safe_reply = "Thanks for mentioning \u20b975,000. Which currency should I use?"
    engine, _calls = engine_replying(safe_reply)
    result = engine.handle(
        "explicit-amount", "I'm looking at \u20b975,000 for Umrah."
    )

    assert result["provider_status"] == "groq_ready"
    assert "\u20b975,000" in result["response"]
    assert "unverified claim" not in result["response"].casefold()
    assert (
        extract_context("I'm looking at \u20b975,000 for Umrah.")["budget"]
        == "\u20b975,000"
    )


def test_mock_provider_is_used_for_deterministic_local_mode() -> None:
    provider = MockAIProvider()
    profile = load_knowledge()
    reply = provider.generate("hello", "greeting", {}, profile, "initial")
    assert "Jilani International Tours & Travels" in reply
