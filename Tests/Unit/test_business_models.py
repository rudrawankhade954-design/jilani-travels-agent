from __future__ import annotations

from app.Services.knowledge import load_evidence_ledger, load_knowledge, load_sources


def test_profile_loads_verified_business_identity() -> None:
    profile = load_knowledge()

    assert profile.name == "Jilani International Tours & Travels"
    assert profile.website == "https://www.jilanitravel.in"
    assert "reviewed" in profile.website_status.casefold()

    location = profile.fact("location")
    assert location is not None
    assert "Sewri West" in location.value
    assert location.safe_to_state is True


def test_every_fact_has_provenance_and_a_source_date() -> None:
    profile = load_knowledge()

    assert profile.facts
    for fact in profile.facts:
        assert fact.key, "fact key missing"
        assert fact.value, fact.key
        assert fact.confidence, fact.key
        assert fact.source_url and fact.source_url.startswith(
            "https://www.jilanitravel.in"
        ), fact.key
        assert fact.source_date == "2026-12-13", fact.key
        assert isinstance(fact.safe_to_state, bool)


def test_contact_and_hours_facts_are_safe_to_state() -> None:
    profile = load_knowledge()

    for key in (
        "phone",
        "whatsapp",
        "location",
        "hours",
        "services",
        "booking",
        "pricing",
    ):
        fact = profile.fact(key)
        assert fact is not None, key
        assert fact.safe_to_state is True, key

    phone = profile.fact("phone")
    assert phone is not None
    assert "+91 84510 11982" in phone.value

    whatsapp = profile.fact("whatsapp")
    assert whatsapp is not None
    assert "wa.me/919167844688" in whatsapp.value


def test_services_cover_umrah_haj_flights_hotels_and_visa() -> None:
    profile = load_knowledge()

    services = profile.fact("services")
    umrah = profile.fact("umrah")
    haj = profile.fact("haj")
    flights = profile.fact("flights")
    hotels = profile.fact("hotels")
    visa = profile.fact("visa")
    for fact in (services, umrah, haj, flights, hotels, visa):
        assert fact is not None

    joined = " ".join(
        fact.value
        for fact in (services, umrah, haj, flights, hotels, visa)
    ).casefold()
    for term in ("umrah", "haj", "flight", "hotel", "visa", "ziyarat"):
        assert term in joined, term


def test_published_packages_are_provenance_labelled_and_caveated() -> None:
    profile = load_knowledge()

    assert len(profile.packages) >= 3
    for item in profile.packages:
        assert item.price
        assert item.source_url and item.source_url.startswith(
            "https://www.jilanitravel.in"
        )
        assert item.source_date == "2026-12-13"
        assert item.safe_to_state is True
        assert "confirm" in item.caveat.casefold()

    prices = " ".join(item.price for item in profile.packages)
    assert "75,000" in prices
    assert "1,05,000" in prices


def test_unknown_topics_cover_live_and_sensitive_claims() -> None:
    profile = load_knowledge()
    joined = " ".join(profile.unknown_topics).casefold()

    for term in (
        "price",
        "availability",
        "refund",
        "payment",
        "policy",
        "offers",
        "handoff",
    ):
        assert term in joined, term


def test_sources_are_official_and_dated() -> None:
    sources = load_sources()

    assert len(sources) >= 10
    assert all(
        source["source"].startswith("https://www.jilanitravel.in") for source in sources
    )
    assert all("2026-12-13" in source.get("fetched", "2026-12-13") for source in sources)


def test_evidence_ledger_has_official_sources_and_conservative_flags() -> None:
    ledger = load_evidence_ledger()

    assert ledger
    for entry in ledger:
        assert entry["source"].startswith("https://www.jilanitravel.in")
        assert entry["status"] == "verified"
        assert entry["safe_to_state"] is True
