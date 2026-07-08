"""Worker: backtest_runner.

Contract (siehe docs/agents/worker-contract.md):
    Input-Schema (pydantic, spaeter): Modell-Referenz oder
        Signal-Quelle, Zeitraum, Startkapital, `core.broker_sim`-
        Konfiguration.
    Output-Schema (pydantic, spaeter): Backtest-Metriken (PnL, Sharpe
        Ratio, Max Drawdown, Anzahl Trades) + Trade-Log-Referenz.
    Validierung: Backtest-Zeitraum liegt nicht in der Zukunft, jede
        simulierte Order ging durch `core.broker_sim` (kein anderer
        Ausfuehrungspfad, siehe ADR-0002).

    Aufgabe: deterministische Simulation einer Trading-Strategie über
    historische Daten gegen den Paper-Broker.

Nicht Teil von Phase 0: konkrete Backtest-Logik/Implementierung.
"""


def run(payload):
    """Stateless Entry Point: validierter Input -> validierter Output."""
    raise NotImplementedError
