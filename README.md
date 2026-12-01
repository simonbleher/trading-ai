# trading-ai

Ein Multi-Agent-Paper-Trading-Forschungssystem mit deterministischer
Python-Orchestrierung, verifizierbaren Worker-Contracts und zwei
vollständigen, ehrlichen Out-of-Sample-Backtests, die eine konkrete
Forschungsfrage sauber beantworten.

**Reines Paper-Trading.** Kein echtes Geld, kein Verkauf an Dritte —
privates Projekt für persönlichen/familiären Gebrauch (siehe
[ADR-0002](docs/decisions/ADR-0002-paper-trading-only.md)).

Eine interaktive Übersicht der Pipeline und der Ergebnisse steht auf
[simon-bleher.de](https://simon-bleher.de/#trading).

## Kurzfassung (90 Sekunden)

**Was es architektonisch ist:** Die Architektur ist bewusst als
deterministischer Python-Kontrollfluss entworfen — kein freier
Multi-Agent-Dialog, sondern ein Orchestrator, der stateless Worker mit
klar definiertem Input-/Output-Schema (pydantic) beauftragt, wobei
LLM-Calls nur an einzelnen, austauschbaren Knoten sitzen. Jeder
Worker-Output ist verifizierbar: eine Metrik, schema-validiertes JSON,
oder ein Testergebnis — nie ungeprüfter LLM-Freitext. Dieses
Orchestrierungs-Design (Trennung von Kontrollfluss und LLM-Aufruf,
erzwungene Schema-Contracts, Verifikation vor Aggregation) ist der
eigentliche Kern des Projekts; das Trading ist die Domäne, an der es
demonstriert wird (siehe
[ADR-0001](docs/decisions/ADR-0001-deterministic-orchestration.md),
[Worker-Contract](docs/agents/worker-contract.md)).

**Die wissenschaftliche Frage:** Tragen generische technische
Preis-/Volumen-Features (13 interpretierbare Indikatoren, keine
Blackbox) ein aus Kosten und Overfitting bereinigtes, robustes
Out-of-Sample-Handelssignal — getestet auf zwei fundamental
unterschiedliche Arten: absolute Richtungsvorhersage pro Einzeltitel
(Phase 5) und relatives Cross-Sektional-Ranking über einen Korb von
8 Titeln (Phase 6)?

**Die ehrliche Antwort: Nein.** Phase 5 schlägt die Zufalls-Baseline nur
bei 1 von 8 Symbolen, bei einer Overfitting-Lücke von ~27
Accuracy-Punkten. Phase 6 zeigt ein etwas stärkeres Klassifikationssignal
(58–59 % OOS-Accuracy vs. 52,7 % Zufalls-Baseline, Overfitting-Lücke auf
~13 Punkte reduziert) — aber im echten Portfolio-Backtest widersprechen
sich XGBoost (−33,1 %) und LightGBM (+6,4 %) im Vorzeichen, bei
identischen Features und identischem Trainingsverfahren. Beide Phasen
kommen unabhängig zum selben Schluss: **kein robustes,
modellunabhängiges Signal** in diesem Feature-/Datensatz. Details:
[docs/RESULTS.md](docs/RESULTS.md).

**Warum man diesen Zahlen trauen kann, statt sie zu raten:** jedes
Feature ist per Truncation-Test bewiesen look-ahead-sicher (`Feature(t)`
hängt nachweislich nur von `bars[0..t]` ab); jede Performance-Zahl
enthält Transaktionskosten (10 bps Kommission + 5 bps Slippage pro
Fill); jedes Modell wird gegen zwei Baselines (Immer-Long/Korb, Zufall)
verglichen, nie isoliert bewertet; und die Konsistenz zwischen zwei
unabhängig trainierten Modelltypen (XGBoost, LightGBM) dient als
eingebauter Rausch-Detektor — wenn sich die beiden im Vorzeichen des
Ergebnisses widersprechen (wie in Phase 6), ist das der stärkste
verfügbare Beweis, dass das Ergebnis überwiegend Rauschen ist, nicht ein
Modell "besser" als das andere.

## Architektur

Das System ist in drei Ebenen entworfen. Der Mensch (CEO) trifft
Richtungs- und Freigabeentscheidungen; ein Orchestrator-LLM zerlegt
Aufgaben und beauftragt Worker; Worker-LLMs führen eng umrissene,
verifizierbare Teilaufgaben aus. LLMs sind hier ein Werkzeug innerhalb
eines fest verdrahteten Kontrollflusses — nicht die Kontrolllogik selbst.

```
                    ┌─────────────────────────────┐
                    │             CEO             │
                    │  (Richtung / Freigabe-Urteil)│
                    └──────────────┬──────────────┘
                                   │ Decision-Mail
                                   │ (nur: Geld / Recht / Strategie)
                    ┌──────────────┴──────────────┐
                    │    Orchestrator / Manager    │
                    │  Task-Queue → Dispatch →      │
                    │  Aggregation & Verifikation   │
                    └──────────────┬──────────────┘
                                   │ beauftragt (Schema-Contracts)
      ┌──────────┬────────────────┼────────────────┬──────────────┐
      ▼          ▼                ▼                ▼              ▼
 ┌─────────┐┌───────────┐┌─────────────┐┌───────────────┐┌───────────────┐
 │  data_  ││ feature_  ││   model_    ││   backtest_   ││  llm_trader   │
 │pipeline ││engineering││  training   ││    runner     ││  (geplant,    │
 │(yfinance││(13 Feat., ││ (XGBoost /  ││(echte Order-  ││  A/B-Logging  │
 │ Lücken  ││ Look-ahead││ LightGBM,   ││ Sequenz statt ││  ML vs. LLM   │
 │sichtbar)││ getestet) ││Walk-Forward)││ Summenformel) ││   Pflicht)    │
 └────┬────┘└─────┬─────┘└──────┬──────┘└───────┬───────┘└───────┬───────┘
      │           │             │               │                │
      └───────────┴──────┬──────┴───────────────┴────────────────┘
                         │ validierte Outputs (Signal-Contract)
                         ▼
              ┌────────────────────────┐
              │     core/broker_sim     │
              │     core/portfolio      │
              │ (einzige Order-Ausführ-  │
              │  ungsstelle, Kosten      │
              │  eingepreist)            │
              └───────────┬────────────┘
                          │ Reports, Metriken (docs/reports/, docs/RESULTS.md)
                          ▼
              zurück an Orchestrator → ggf. Decision-Mail an CEO
```

Vollständiges Architektur-Dokument mit Layer-Beschreibung und
A/B-Logging-Prinzip: [docs/architecture.md](docs/architecture.md).

## Phasen-Historie

| Phase | Baustein | Kernergebnis |
|---|---|---|
| 0 | Gerüst, Doku, Contracts, CI | Fundament, keine Trading-Logik |
| 1 | `core/broker_sim.py`, `core/portfolio.py` | Deterministischer Paper-Broker, konfigurierbare Kosten (Default nicht null) |
| 2 | `workers/data_pipeline.py` + Adapter | yfinance-Ingestion, Datenlücken sichtbar statt still aufgefüllt |
| 3 | `workers/feature_engineering.py` | 13 look-ahead-sichere Features, kosten-basiertes neutrales Label |
| 4 | `workers/model_training.py` | Walk-Forward-Training, zwei Baselines, Overfitting-Lücke als Pflichtfeld |
| 5 | `workers/backtest_runner.py` | Erster echter OOS-Backtest — schlägt Zufall nur bei 1/8 Symbolen |
| 6 | `workers/cross_sectional_*.py` | Ranking-Ansatz — stärkeres Klassifikationssignal, aber Modell-Vorzeichen-Disagreement im echten Backtest |
| 7 (Vorschlag) | `workers/llm_trader.py` | LLM-Trader mit ML-vs-LLM-A/B-Logging gegen dieselbe Korb-Baseline |

Details je Phase: [.claude/CLAUDE.md](.claude/CLAUDE.md#aktueller-stand). Volle
Ergebnis-Synthese: [docs/RESULTS.md](docs/RESULTS.md). Alle
Architekturentscheidungen: [docs/decisions/](docs/decisions/) (10 ADRs,
Index: [docs/decisions/README.md](docs/decisions/README.md)).

## Setup

Voraussetzung: Python ≥ 3.11.

```bash
python -m venv .venv
.venv/Scripts/activate     # Windows; unter macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env       # lokale Werte eintragen (alle Felder optional für Tests/Backtests)
pytest
```

`.env` ist git-ignored und wird nur lokal befüllt — `.env.example`
enthält ausschließlich leere Platzhalter, nie echte Secrets. Die
Test-Suite (`pytest`) braucht keine der `.env`-Werte (kein Netzwerk,
keine API-Keys) — sie testet ausschließlich gegen lokale Fixtures und
bereits vorhandene Rohdaten.

### Die volle Pipeline selbst laufen lassen

Marktdaten (~2 Jahre 1h-Bars, 8 Symbole) liegen bereits unter
`data/raw/` (gitignored, aber via `data/raw/manifest.json`
nachvollziehbar). Ein erneuter Abruf ist für die Reports nicht nötig:

```bash
# Optional: Daten neu abrufen (braucht Internet, dauert einige Minuten)
python scripts/fetch_live_data.py

# Phase-5-Report reproduzieren (absolute Richtung, Einzeltitel)
python scripts/run_oos_report.py

# Phase-6-Report reproduzieren (cross-sektionales Ranking)
python scripts/run_phase6_report.py
```

Beide Report-Skripte schreiben ihre Rohdaten nach
`docs/reports/*.json` (gitignored, regenerierbar) — die committeten
`.md`-Reports sind direkt daraus abgeleitet, keine manuelle Schätzung.

## Struktur

```
orchestrator/   Manager: Task-Queue, Worker-Dispatch, Decision-Mails an den CEO
workers/        Stateless Worker mit definiertem Contract (Input-/Output-Schema)
core/           Portfolio, Broker-Simulator, Domänenmodelle
config/         Konfiguration
docs/           Architektur, ADRs, Worker-Contract-Vorlage, Ergebnis-Reports
scripts/        Reproduzierbare Pipeline-/Report-Läufe
tests/          pytest-Suite
```

## Weiterführende Dokumentation

- Projektregeln, Rollen, Git-/Phasen-Workflow: [.claude/CLAUDE.md](.claude/CLAUDE.md)
- Architektur & Datenfluss (vollständig): [docs/architecture.md](docs/architecture.md)
- Worker-Contract-Vorlage: [docs/agents/worker-contract.md](docs/agents/worker-contract.md)
- Alle Architekturentscheidungen (10 ADRs): [docs/decisions/](docs/decisions/)
- Ergebnis-Synthese Phase 5 vs. Phase 6: [docs/RESULTS.md](docs/RESULTS.md)
- Einzel-Reports: [Phase 5](docs/reports/phase-5-oos-backtest.md), [Phase 6](docs/reports/phase-6-cross-sectional-backtest.md)

## Limitations & Future Work

Offen benannt, nicht verschwiegen:

- **Long-only.** `core/broker_sim.py` unterstützt strukturell keinen
  Leerverkauf (Phase-1-Entscheidung). Cross-sektionales Momentum ist in
  der Literatur klassischerweise Long-Short — die hier getestete
  Long-only-Variante kann von der relativen Schwäche der untersten
  Symbole nicht profitieren, nur von der relativen Stärke der obersten
  (siehe ADR-0010, Abschnitt 5). Das macht ein negatives Ergebnis eher
  konservativ, unterschätzt aber einen möglichen "wahren" Edge des
  Rankings.
- **Kleines, US-lastiges Symbol-Universum.** Nur 8 Symbole (AAPL, MSFT,
  SPY, QQQ, NVDA, AMZN, GLD, TLT) — genug, um ein Ranking zu testen,
  aber zu wenig, um Diversifikations-/Sektor-Effekte statistisch robust
  zu trennen.
- **Kurze Historie, yfinance-limitiert.** ~2 Jahre 1h-Intraday-Daten ist
  die praktische Obergrenze der kostenlosen yfinance-API (siehe
  ADR-0004) — nicht genug, um seltene Marktregime (z. B. eine echte
  Baisse) im Test-Fenster abzudecken.
- **Keine Trading-Calendar-Bibliothek.** Lücken-Erkennung (Phase 2) und
  Tages-Resampling (Phase 6) unterscheiden nicht zwischen "Markt regulär
  geschlossen" und "Datenqualitätsproblem" (siehe ADR-0004, ADR-0009) —
  für die bisherigen Phasen ausreichend, aber ein bewusst
  zurückgestellter Punkt.
- **`llm_trader` ist noch ein Stub.** `workers/llm_trader.py` definiert
  den Contract (Output muss immer ML-Baseline **und**
  LLM-Entscheidung für A/B-Logging enthalten), hat aber noch keine
  Implementierung — das ist der vorgeschlagene nächste Baustein (siehe
  Phasen-Historie oben), nicht Teil dieses Ergebnisstands.
- **Kein Hyperparameter-Tuning.** Bewusst konservative,
  nicht-getunte Defaults (ADR-0006) — Tuning auf einer ohnehin knappen
  Out-of-sample-Fläche würde selbst zu Overfitting auf Phasenebene
  führen, nur eine Ebene höher.

## Lizenz

[MIT](LICENSE)
