# Architektur

## Ziel

Ein Multi-Agent-System für Paper-Trading, dessen Kontrollfluss
vollständig in deterministischem Python liegt. LLMs werden als
austauschbare, geprüfte Funktionsbausteine an klar definierten Knoten
eingesetzt — nicht als autonome Agenten, die per Freitext miteinander
verhandeln. Jeder Worker-Output ist verifizierbar (Schema, Metrik oder
Testergebnis), bevor er weiterverwendet wird.

## Layer

1. **Mensch (Simon).** Trifft Richtungs- und Freigabeentscheidungen. Wird
   nur bei Geld, Recht/Compliance oder strategischer Richtung
   kontaktiert — nie bei Implementierungsdetails.
2. **Orchestrator/Manager (Claude Opus, Orchestrator-Rolle).** Einzelner
   Manager-Prozess. Liest die Task-Queue, beauftragt Worker mit klar
   umrissenen Aufgaben, validiert und aggregiert deren Outputs,
   entscheidet, was menschliches Urteil braucht, und verschickt ggf. eine
   Decision-Mail. Trifft alle technischen/architektonischen
   Entscheidungen selbst und dokumentiert sie per ADR.
3. **Worker (Claude Sonnet, stateless).** Jeder Worker bekommt einen
   Auftrag mit validiertem Input, führt eine einzelne, klar
   abgegrenzte Aufgabe aus und liefert validierten Output zurück.
   Worker haben kein Gedächtnis zwischen Aufträgen und sprechen nicht
   direkt miteinander — jede Kommunikation läuft über den Manager.
4. **Core / Broker-Sim.** Deterministische Simulation von Portfolio,
   Orders und Fills. Kein Netzwerk-Zugriff auf echte Broker-APIs für
   Order-Ausführung — nur Marktdaten-Ingestion ist erlaubt.

## Datenfluss (ASCII)

```
                          ┌─────────────────────┐
                          │       Mensch         │
                          │ (Richtung, Freigabe)  │
                          └──────────▲───────────┘
                                     │ Decision-Mail
                                     │ (nur bei Geld / Recht / Strategie)
                                     │
                          ┌──────────┴───────────┐
                          │   Orchestrator /       │
                          │   Manager (Opus)       │
                          │                        │
                          │  Task-Queue ──────────►│
                          │  Dispatch ─┐           │
                          │  Aggregation◄──────────┤ verifizierte
                          │  & Verifikation         │ Outputs
                          └─────┬──────────────────┘
                                │ beauftragt
        ┌───────────┬──────────┼───────────┬───────────────┐
        ▼           ▼          ▼           ▼               ▼
  ┌──────────┐┌───────────┐┌─────────┐┌────────────┐┌───────────────┐
  │  data_   ││ feature_  ││ model_  ││ backtest_  ││  llm_trader    │
  │ pipeline ││engineering││training ││  runner    ││ (+ ML-Signal-  │
  │          ││           ││(XGBoost/││            ││  Vergleich /   │
  │          ││           ││LightGBM)││            ││  A/B-Logging)  │
  └────┬─────┘└─────┬─────┘└────┬────┘└─────┬──────┘└───────┬───────┘
       │            │           │           │               │
       └────────────┴─────┬─────┴───────────┴───────────────┘
                           │ validierte Outputs
                           ▼
                  ┌─────────────────────┐
                  │   core/broker_sim    │
                  │   core/portfolio     │
                  │ (deterministische    │
                  │  Order-/Fill-Logik)  │
                  └──────────┬───────────┘
                             │ Ergebnisse, Metriken, Logs
                             ▼
                  ┌─────────────────────┐
                  │  report_writer /      │
                  │  code_review Worker   │
                  └──────────┬───────────┘
                             │ aggregiert
                             ▼
                   zurück an Orchestrator → ggf. Decision-Mail an den Menschen
```

## Worker-Contract-Prinzip

Jeder Worker ist eine reine Funktion im Sinne von: fester,
schema-validierter Input → fester, schema-validierter Output.
Details und pydantic-Vorlage: [docs/agents/worker-contract.md](agents/worker-contract.md).

## A/B-Logging (ML vs. LLM)

Sobald `llm_trader` existiert (spätere Phase), gilt zwingend: bei jeder
Trade-Entscheidung wird sowohl die reine ML-Entscheidung (aus
`model_training`/Backtest-Signal) als auch die LLM-beeinflusste
Entscheidung geloggt — unabhängig davon, welche tatsächlich ausgeführt
wird. Ohne dieses Logging darf `llm_trader` keine Order auslösen.

## Sicherheitsgrenze Paper vs. Real

`core/broker_sim.py` ist die einzige Stelle, die Orders "ausführt".
Es gibt in diesem Repo keinen Code-Pfad zu einem echten Broker. Siehe
[ADR-0002](decisions/ADR-0002-paper-trading-only.md).

## Phasenplan (grob, wird per ADR verfeinert)

- **Phase 0**: Gerüst, Doku, Contracts, CI.
- **Phase 1** (dieser Commit): Paper-Broker-Engine (`core/broker_sim.py`,
  `core/portfolio.py`) — Fundament für alles Weitere. Long-only,
  deterministisch, konfigurierbare Transaktionskosten (Default nicht
  null, siehe [ADR-0003](decisions/ADR-0003-transaction-cost-defaults.md)).
- **Phase 2+**: Data Pipeline, Feature Engineering, Model Training,
  Backtest Runner, LLM Trader mit A/B-Logging, Orchestrator/Decision-Mail
  via Gmail-MCP. Reihenfolge wird nach Phase 1 per ADR festgelegt.
