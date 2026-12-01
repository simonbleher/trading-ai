# Architecture Decision Records — Index

Alle Entscheidungen mit technischer Tragweite werden als ADR
dokumentiert (Format: [ADR-template.md](ADR-template.md)). Bei
Widersprüchen zwischen Code-Kommentaren und einer ADR gilt die ADR,
bis sie per neuer ADR ersetzt wird (siehe [.claude/CLAUDE.md](../../.claude/CLAUDE.md)).

Alle 10 ADRs unten haben Status **Accepted**, keine ist superseded oder
deprecated. Jede wurde vom Manager (Claude) als technische
Architekturentscheidung getroffen — keine erforderte CEO-Eskalation
(Geld/Recht/strategische Richtung, siehe Eskalations-Regel in
CLAUDE.md), da jede innerhalb eines bereits vom CEO vorgegebenen Rahmens
liegt.

| ADR | Titel | Phase | Kurzfassung |
|---|---|---|---|
| [0001](ADR-0001-deterministic-orchestration.md) | Deterministische Orchestrierung statt autonomer Agent-Konversation | 0 | Kontrollfluss lebt in Python, nicht in LLM-Freitext-Dialog zwischen Agenten. |
| [0002](ADR-0002-paper-trading-only.md) | Paper-Trading-only, echtes Geld strukturell ausgeschlossen | 0 | `core/broker_sim.py` ist der einzige Order-Ausführungspfad; es existiert kein Code-Pfad zu einem echten Broker. |
| [0003](ADR-0003-transaction-cost-defaults.md) | Default-Transaktionskosten im Broker-Simulator | 1 | Nicht-null Defaults (10 bps Kommission, 5 bps Slippage) statt kostenloser, künstlich optimistischer Ausführung. |
| [0004](ADR-0004-market-data-source-adapter.md) | Marktdaten-Quelle hinter Adapter-Interface | 2 | `DataSource`-Interface kapselt yfinance; Datenlücken werden als explizite `is_gap`-Bars sichtbar gemacht statt still aufgefüllt. |
| [0005](ADR-0005-feature-set-and-label-design.md) | Feature-Set und Label-Design für `feature_engineering` | 3 | 13 kausale Features, binäres Label mit kosten-basierter neutraler Zone (30 bps), Truncation-Test-Pflicht gegen Look-ahead. |
| [0006](ADR-0006-model-training-walk-forward-and-baselines.md) | Walk-Forward-Validierung, Baselines, Kosten-Accounting | 4 | `TimeSeriesSplit`-Walk-Forward, zwei Baselines (Immer-Long, Zufall), Overfitting-Lücke als Pflichtfeld. |
| [0007](ADR-0007-backtest-runner-execution-model.md) | `backtest_runner` — sequentielle Long-only-Ausführung | 5 | Modell-Signale laufen als echte Order-Sequenz durch `core.broker_sim`, nicht als vereinfachte Summenformel. |
| [0008](ADR-0008-equal-weight-position-sizing.md) | Gleichgewichtete Positionsgrößen statt 100%-Wiederanlage | 6 | Behebt das in Phase 5 dokumentierte Compounding-Ruin-Artefakt; Kapital wird vor jedem Rebalancing gleichmäßig auf die Auswahl verteilt. |
| [0009](ADR-0009-cross-sectional-feature-and-label-design.md) | Cross-sektionales Feature-/Label-Design | 6 | Tages-Resampling, gemeinsamer Handelskalender über 8 Symbole, Top-N-Ranking-Label statt absoluter Richtung. |
| [0010](ADR-0010-cross-sectional-backtest-execution-model.md) | Cross-sektionaler Backtest — periodisches Rebalancing | 6 | Ein Portfolio für alle Symbole gleichzeitig, periodisches gleichgewichtetes Rebalancing, Baselines laufen durch denselben Ausführungspfad. |

## Warum diese Reihenfolge auffällig lückenlos ist

Die ADRs sind chronologisch nach Phase nummeriert und jede baut explizit
auf mindestens einer vorherigen auf (z. B. referenziert ADR-0006 die
Kostenannahme aus ADR-0003, ADR-0009 den Truncation-Test aus ADR-0005).
Das ist beabsichtigt: jede Entscheidung ist im Kontext der zu diesem
Zeitpunkt bereits bestehenden Architektur getroffen, nicht isoliert.
