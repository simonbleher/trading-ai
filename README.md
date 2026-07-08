# trading-ai

Multi-Agent Paper-Trading-System. Deterministische Python-Orchestrierung
mit klar abgegrenzten LLM-Knoten, XGBoost/LightGBM-Signalen und
verifizierbaren Worker-Outputs.

**Reines Paper-Trading.** Kein echtes Geld, kein Verkauf — privates
Projekt für persönlichen/familiären Gebrauch.

## Struktur

```
orchestrator/   Manager: Task-Queue, Worker-Dispatch, Decision-Mails an den CEO
workers/        Stateless Worker mit definiertem Contract (Input/Output-Schema)
core/           Portfolio, Broker-Simulator, Domänenmodelle
config/         Konfiguration
docs/           Architektur, ADRs, Worker-Contract-Vorlage
tests/          pytest-Suite
```

## Einstieg

- Projektregeln, Rollen und Workflow: [CLAUDE.md](CLAUDE.md)
- Architektur & Datenfluss: [docs/architecture.md](docs/architecture.md)
- Entscheidungen: [docs/decisions/](docs/decisions/)
- Worker-Contract-Vorlage: [docs/agents/worker-contract.md](docs/agents/worker-contract.md)

## Setup (lokal)

```bash
python -m venv .venv
.venv/Scripts/activate   # Windows
pip install -e ".[dev]"
cp .env.example .env     # und lokale Werte eintragen
pytest
```

## Status

Phase 1: Paper-Broker-Engine (`core/broker_sim.py`, `core/portfolio.py`)
— deterministische, long-only Order-Ausführung mit konfigurierbaren
Transaktionskosten. Siehe [docs/decisions/](docs/decisions/) für die
zugehörigen ADRs.
