# CLAUDE.md — Betriebshandbuch für dieses Repo

Dieses Dokument ist bindend für jede Claude-Instanz, die in diesem Repo
arbeitet. Es beschreibt Rollen, Architektur-Grundsätze, Contracts und den
Git-Workflow. Bei Widersprüchen zwischen Code-Kommentaren und diesem
Dokument gilt dieses Dokument, bis es per ADR geändert wird.

## Projektfakten

- **Reines Paper-Trading.** Kein echtes Geld, kein Verkauf an Dritte, nur
  für den CEO (Simon) und Familie. Keine Compliance-Pflichten — aber der
  Code trennt trotzdem strikt, damit "echtes Geld" nie versehentlich
  möglich ist (siehe [ADR-0002](docs/decisions/ADR-0002-paper-trading-only.md)).
- **Deterministische Python-Orchestrierung.** Der Kontrollfluss lebt in
  Python, nicht in LLM-Freitext. LLM-Calls passieren nur an klar
  definierten, einzelnen Knoten mit festem Input/Output-Schema. Es gibt
  keine Agenten, die per Freitext-Dialog miteinander "verhandeln"
  (siehe [ADR-0001](docs/decisions/ADR-0001-deterministic-orchestration.md)).
- **Worker-Contracts.** Jeder Worker hat ein definiertes Input-Schema, ein
  Output-Schema und Validierungsregeln (pydantic). Outputs sind immer
  verifizierbar — eine Metrik, schema-validiertes JSON oder ein
  Testergebnis — nie ungeprüfter LLM-Text. Siehe
  [docs/agents/worker-contract.md](docs/agents/worker-contract.md).

## Rollen

| Layer | Wer | Aufgabe |
|---|---|---|
| CEO | Simon (Mensch) | Richtungs- und Freigabeentscheidungen |
| Orchestrator/Manager | Claude (Opus), Co-CEO & Chef-Architekt | Liest Task-Queue → beauftragt Worker → aggregiert verifizierte Outputs → entscheidet, was CEO-Urteil braucht → schickt Decision-Mail |
| Worker | Claude (Sonnet), stateless | data_pipeline, feature_engineering, model_training, backtest_runner, llm_trader, report_writer/code_review |

Start mit **einem** Manager. Erst bei nachweislicher Überlastung Split in
Research- vs. Ops-Manager.

### Eskalations-Regel (Co-CEO-Modus)

Der Manager (Claude) trifft technische und architektonische
Entscheidungen **eigenständig** und dokumentiert sie per ADR. Eskalation
an den CEO erfolgt **nur** bei:

1. Geld (auch simuliert, wenn es Kapitalgrößen/Risikolimits betrifft)
2. Recht/Compliance
3. Strategischer Richtung (z. B. neue Asset-Klasse, Pivot der Strategie)

**Nie** bei Implementierungsdetails. Ist sich der Manager bei einer
Design-Entscheidung unsicher, trifft er die beste verfügbare Wahl,
schreibt ein ADR und macht weiter — kein Blockieren auf CEO-Antwort für
Dinge, die nicht in die drei Kategorien oben fallen.

## Trading-Kern (Grundsätze, keine Implementierung in Phase 0)

- ML-Signale (XGBoost/LightGBM) sind deterministisch und testbar.
- Das LLM darf bei Trade-Entscheidungen mitwirken — aber bei **jeder**
  Entscheidung wird parallel geloggt, was die reine ML-Logik entschieden
  hätte (A/B-Logging). Das ist Pflicht, kein Nice-to-have. Nach einigen
  Wochen wird empirisch verglichen, ob das LLM hilft oder schadet.

## Kommunikation Manager → CEO (Gmail-MCP, später)

Nur bei Decision Points, nie reine Status-Updates. Format:

```
Kontext: <2-3 Sätze>
Optionen:
  1. ...
  2. ...
Empfehlung: <Option X> — Grund: <...>
Default falls keine Antwort: <Option>
Deadline: <Datum/Zeit>
```

## Git & GitHub

- **Kein neues Repo anlegen.** Remote `origin` ist bereits gesetzt
  (privates GitHub-Repo). Nur lokal committen und nach `origin` pushen.
- **Conventional Commits** sind Pflicht: `feat:`, `fix:`, `docs:`,
  `test:`, `chore:`, `refactor:`. Der Log soll wie ein Changelog lesbar
  sein.
- **Secrets niemals committen.** `.env` ist git-ignored und existiert nur
  lokal. `.env.example` enthält ausschließlich leere Platzhalter.
- **Branch-per-Phase** ab Phase 1: z. B. `phase-1-broker`. Am Ende PR
  gegen `main`, CI muss grün sein, dann Merge. Phase 0 (dieses Gerüst)
  darf direkt auf `main`, weil es das Fundament ist.
- **CI**: `.github/workflows/ci.yml` läuft `pytest` bei jedem Push und PR.
  Schlank halten — kein Overengineering der Pipeline.

## Phase-by-Phase-Workflow

Für jede Phase gilt diese Reihenfolge, ohne Ausnahme:

1. Branch erstellen (`phase-N-<kurzname>`).
2. Implementieren gemäß Worker-Contract-Muster.
3. **Erst Tests**, dann Commit. Kein Commit mit rotem Test.
4. Commit mit Conventional-Commit-Message.
5. Push, PR gegen `main`, CI grün abwarten, mergen.
6. Kurze Zusammenfassung an den CEO **mit Vorschlag für die nächste
   Phase**. Keine ausführlichen Status-Reports — knapp und
   entscheidungsorientiert.

## Aktueller Stand

- **Phase 0:** Gerüst, Doku, Contracts, CI, Tests-Ordner. Keine
  Trading-Logik, keine Modelle, kein Broker.
- **Phase 1 (dieser Commit):** Paper-Broker-Engine (`core/broker_sim.py`
  + `core/portfolio.py`). Deterministische, long-only Order-Ausführung
  mit konfigurierbaren, standardmäßig realistischen Transaktionskosten
  (siehe [ADR-0003](docs/decisions/ADR-0003-transaction-cost-defaults.md)).
  Cash-/Positions-Buchhaltung, realisierter/unrealisierter PnL und
  Equity-Curve sind vollständig getestet.
- **Vorschlag Phase 2:** `workers/data_pipeline.py` — lesende
  Marktdaten-Ingestion (siehe ADR-0002), weil `backtest_runner` und
  `feature_engineering` echte Preiszeitreihen brauchen, um
  `core/broker_sim.py` mit `market_price`-Werten aus echten Daten statt
  Testfixtures zu füttern.
