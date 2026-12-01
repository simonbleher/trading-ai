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
- **Phase 1:** Paper-Broker-Engine (`core/broker_sim.py` +
  `core/portfolio.py`). Deterministische, long-only Order-Ausführung
  mit konfigurierbaren, standardmäßig realistischen Transaktionskosten
  (siehe [ADR-0003](docs/decisions/ADR-0003-transaction-cost-defaults.md)).
  Cash-/Positions-Buchhaltung, realisierter/unrealisierter PnL und
  Equity-Curve sind vollständig getestet.
- **Phase 2:** `workers/data_pipeline.py` + `workers/data_sources/` —
  lesende Marktdaten-Ingestion über ein Adapter-Interface
  (`YFinanceDataSource`), sichtbare statt stillschweigend gefüllte
  Datenlücken (siehe [ADR-0004](docs/decisions/ADR-0004-market-data-source-adapter.md)).
- **Phase 3:** `workers/feature_engineering.py` — 13 interpretierbare,
  look-ahead-sichere Features, binäres Klassifikations-Label mit
  kosten-basierter neutraler Zone (siehe
  [ADR-0005](docs/decisions/ADR-0005-feature-set-and-label-design.md)).
- **Phase 4:** `workers/model_training.py` — walk-forward-validiertes
  XGBoost/LightGBM-Training, zwei Baselines (Immer-Long, Zufall),
  Overfitting-Lücke als Pflichtfeld (siehe
  [ADR-0006](docs/decisions/ADR-0006-model-training-walk-forward-and-baselines.md)).
  Mechanik an synthetischen Daten verifiziert — echte
  Trading-Performance war zu diesem Zeitpunkt noch offen.
- **Phase 5 (dieser Commit):** `workers/backtest_runner.py` —
  verdrahtet `model_training`-Signale (`Signal`, neu in
  `core/models/domain.py`) gegen den echten `core.broker_sim`/
  `core.portfolio` (sequentielle Long-only-Ausführung, siehe
  [ADR-0007](docs/decisions/ADR-0007-backtest-runner-execution-model.md)).
  Erster echter OOS-Backtest auf ~2 Jahren realen 1h-Daten, 8 Symbole
  (AAPL, MSFT, SPY, QQQ, NVDA, AMZN, GLD, TLT) — vollständiger Report:
  [docs/reports/phase-5-oos-backtest.md](docs/reports/phase-5-oos-backtest.md).
  **Ehrliches Ergebnis:** das Modell schlägt die Zufalls-Baseline
  out-of-sample nur bei 1 von 8 Symbolen (TLT); die Overfitting-Lücke
  ist mit ~27 Accuracy-Punkten groß und über alle Symbole/Modelltypen
  konsistent. Aktuelles Feature-Set/Horizont/Modell liefert **kein**
  robustes, tragfähiges Handelssignal auf stündlichen Einzeltitel-/
  ETF-Daten.
- **Phase 6 (dieser Commit):** Ansatzwechsel von absoluter
  Richtungsvorhersage zu cross-sektionalem Ranking —
  `workers/cross_sectional_features.py` (Tages-Resampling, gemeinsamer
  Handelskalender über 8 Symbole, 13 Features inkl. 2 neuer
  Cross-Sektional-Features, Top-N-Ranking-Label statt absoluter
  Richtung, siehe [ADR-0009](docs/decisions/ADR-0009-cross-sectional-feature-and-label-design.md)),
  `workers/cross_sectional_model_training.py` (gepoolter Klassifikator
  über alle Symbole, datums-gruppierte Walk-Forward-Splits, Zufalls-
  Baseline mit realistischer Basisrate statt fixem p=0.5),
  `workers/cross_sectional_backtest_runner.py` (ein Portfolio für alle
  Symbole gleichzeitig, periodisches gleichgewichtetes Rebalancing,
  siehe [ADR-0010](docs/decisions/ADR-0010-cross-sectional-backtest-execution-model.md)).
  Zusätzlich: gleichgewichtete Positionsgrößen statt 100 %-Wiederanlage
  pro Trade (siehe [ADR-0008](docs/decisions/ADR-0008-equal-weight-position-sizing.md)),
  behebt den in Phase 5 dokumentierten Compounding-Risiko-Verzerrer.
  Vollständiger Report auf denselben ~2 Jahren realer 1h-Daten, 8
  Symbolen, resampled zu 500 gemeinsamen Handelstagen:
  [docs/reports/phase-6-cross-sectional-backtest.md](docs/reports/phase-6-cross-sectional-backtest.md).
  **Ehrliches Ergebnis:** kein robustes, modellunabhängiges
  Handelssignal — XGBoost und LightGBM widersprechen sich im Vorzeichen
  des echten Backtest-Ergebnisses (-33,1 % vs. +6,4 % über 18 Monate
  OOS), obwohl beide eine leicht höhere OOS-Klassifikations-Genauigkeit
  als Zufall zeigen (58–59 % vs. 52,7 %) und die Overfitting-Lücke
  kleiner ist als in Phase 5 (~13 statt ~27 Punkte). Ranking-Genauigkeit
  übersetzt sich nicht zuverlässig in Rendite; die Pro-Trade-Sharpe-Ratio
  ist bei allen gehandelten Varianten (beide Modelle und Zufall)
  negativ. Der Positionsgrößen-Fix wirkt wie beabsichtigt (Drawdowns
  16–34 % statt 47–75 % in Phase 5).
- **Vorschlag Phase 7:** zwei Phasen (absolute Richtung, cross-
  sektionales Ranking) ohne robustes, modellunabhängiges Signal auf
  generischen technischen Preis-/Volumen-Features — ein drittes Drehen
  an denselben Stellschrauben (anderer Horizont, anderes Top-N, weitere
  Modelltypen) wäre Meta-Overfitting auf Phasenebene. Empfehlung: die
  generische-technische-Signal-Suche auf diesem Datensatz als
  abgeschlossen behandeln und stattdessen den bereits vorgesehenen
  `llm_trader`-Baustein (mit verpflichtendem ML-vs-LLM-A/B-Logging,
  siehe Architektur-Dokument) angehen — verglichen gegen dieselbe
  ehrliche Baseline (gleichgewichteter Korb). Eine fundamental andere,
  orthogonale Datenquelle (Makro-/Fundamental-/Cross-Asset-Daten statt
  weiterer Preis-Transformationen) bleibt als spätere, größere Option
  vorgemerkt. Details siehe Empfehlungsabschnitt im Phase-6-Report.
