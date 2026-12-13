# Jilani International Tours & Travels AI Assistant

An isolated, WhatsApp-style conversational agent for **Jilani International
Tours & Travels**, a full-service travel agency at Shop No. K 155, Near BDD
Chawl No. 13, Opposite Sewri Railway Station, Near Rabbani Masjid, Sewri West,
Mumbai, Maharashtra 400015. The agency was established in 2013 and specialises
in Umrah tour packages, Haj tours, Ziyarat tours and holiday packages.

This is a **prototype demonstration**. It is not connected to the brand's live
WhatsApp, booking, payment or reservation systems, and it cannot confirm prices,
seat or room availability, visa outcomes, bookings or payments.

## What it does

- Holds a natural, conversation-first chat with real conversation history.
- Answers general travel questions separately from verified business facts.
- Keeps replies short (normally 2-5 sentences, one follow-up question).
- Uses an in-memory conversation store only: no customer data is written to disk.
- Runs in deterministic mock mode until **Jilani-specific** Groq values are
  configured.
- Shows provenance for every business fact in `data/knowledge/`.

## Business facts

All business-specific claims come from `data/knowledge/business.json`, with
source URLs and access dates in `data/knowledge/sources.json` and
`data/knowledge/evidence_ledger.json`. The official website
(https://www.jilanitravel.in) was reviewed on 2026-12-13.

Key details:

- Office: Shop No. K 155, Near BDD Chawl No. 13, Opposite Sewri Railway
  Station, Near Rabbani Masjid, Sewri West, Mumbai 400015
- Phone: +91 84510 11982
- WhatsApp: +91 91678 44688 (https://wa.me/919167844688)
- Email: jilanitt2018@gmail.com
- Instagram: https://www.instagram.com/jilanitravel/
- Hours: the reviewed pages **do not publish office opening hours**; the Flight
  Booking page says the agency provides round-the-clock service support, so the
  exact office timing must be confirmed by phone or WhatsApp
- Services: Umrah packages, Haj tours, Ziyarat tours, holiday and sightseeing
  packages, air ticket booking, hotel booking, railway ticket booking, passport
  and visa services, travel insurance, car and coach rental, tour operator
  services
- Umrah packages: 15, 20 and 30 day options from Mumbai, plus 15, 20 and 30 day
  best-economy options departing from cities across India. Hotels are described
  as about 800 m from Haram in Makkah (with a free 24x7 shuttle) and about 300 m
  from Haram in Madina
- Inclusions: Umrah visa, travel insurance, return air tickets, hotel nights in
  Makkah and Madina, buffet breakfast, lunch and dinner, Jeddah airport and
  intercity transfers, Makkah and Madina Ziyarat, hotel laundry, tour guide and
  pilgrim support, an Umrah kit with 2 bags, and 5 litres of Zamzam water
- Listed starting prices: INR 75,000 per person for 14 nights / 15 days up to
  INR 1,05,000 per person for 29 nights / 30 days (website listing only; the
  pages themselves say prices vary with travel date, hotel availability, surge
  pricing and seasonal rush)
- Documents: passport valid at least 6 months, 2 white background photographs
  and a PAN card copy
- Payment: the Terms page asks for a minimum 50% to book with the balance 20
  days before departure, while the package pages show a 20% advance. The figures
  differ, so the exact schedule must be confirmed with Jilani
- Cancellation: the Terms page describes booked tickets, visa and accommodation
  as non-refundable, while the package pages describe a refund after a retention
  that varies with the days left before departure. Both must be confirmed
- Offers: package pages invite customers to "Inquire Now for Best Deals", but no
  discount percentage, terms or end date is published

The assistant must not invent any price, discount, offer, availability, visa
outcome, itinerary inclusion or policy, and must tell the customer that Jilani
confirms final pricing and availability directly.

## Safety rules

- No invented prices, discounts, offers, availability, inclusions, policies,
  contact details, booking statuses, visa outcomes or callbacks.
- A customer's own budget, dates and departure city are treated as enquiry
  context, never as a business price or confirmation.
- If no currency is stated, the assistant asks which currency instead of
  assuming one.
- No medical, vaccination or legal advice; health and document questions are
  referred to the traveller's doctor or the authorities.
- No false handoff: the assistant cannot forward an enquiry to a person.
- Provider errors are reported honestly; mock text is never substituted for a
  failed live AI response.
- Hours are quoted with a caveat and never presented as live status.

## Project layout

```
jilani-travels-agent/
  main.py                       FastAPI app, health check, static hosting
  app/
    API/chat.py                 HTTP and WebSocket chat endpoints
    API/whatsapp.py             Disabled WhatsApp integration stub
    Core/config.py              Settings and environment handling
    Core/memory_store.py        Bounded in-memory conversation store
    Models/business.py          Provenance-labelled knowledge models
    Services/ai_provider.py     Mock and optional Groq providers, guardrails
    Services/conversation_engine.py  Intent, context and reply orchestration
    Services/knowledge.py       Knowledge loaders
  data/knowledge/               Business facts, sources and evidence ledger
  static/                       Chat interface
  Tests/                        Unit and integration tests
  render.yaml                   Render Blueprint (autoDeploy: false)
```

## Run locally

```powershell
cd jilani-travels-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8022
```

`.env` keeps `AI_PROVIDER_MODE=auto`, so the Groq key is used whenever it is
present. To force deterministic offline replies for a demo, set
`$env:AI_PROVIDER_MODE = "mock"` in that terminal before starting the app.

Open http://127.0.0.1:8022. Localhost is only for development; deployment
targets Render directly.

### Check whether the AI is actually connected

- The chat header shows **AI connected** when Groq is active, or
  **Mock demo mode - AI not connected** when it is not.
- `GET /health` reports `ai_provider_mode`, `provider_status` and
  `groq_configured`.
- If you see mock mode in a deployment, the server is missing `GROQ_API_KEY` or
  `GROQ_MODEL`. Add them in the Render dashboard and redeploy. The app never
  pretends mock replies are AI output.

## Run the tests

```powershell
python -m pytest -q
```

Tests never call a real AI provider and never spend API credits.

## Provider configuration

The default `AI_PROVIDER_MODE=auto` uses Groq only when **both** `GROQ_API_KEY`
and `GROQ_MODEL` are set; otherwise it stays in deterministic mock mode.

The demo Groq key is stored in the local gitignored `.env` (and in the Render
dashboard), never in the repository. For a real client, use a separate API key.

## Render deployment

See `DEPLOY_RENDER.md`. The blueprint sets `autoDeploy: false`, so no release
happens without an explicit human action.

## Limitations

- No live WhatsApp connection.
- No booking, payment or provider API access.
- No persistent customer storage.
- Website content can change at any time and is not a live quote.
