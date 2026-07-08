"""Worker: llm_trader.

Contract (siehe docs/agents/worker-contract.md):
    Input-Schema (pydantic, spaeter): aktuelles Marktumfeld/Features,
        reines ML-Signal (aus model_training/backtest_runner) als
        Vergleichsgrundlage, Portfolio-Kontext.
    Output-Schema (pydantic, spaeter): finale Trade-Entscheidung
        (z. B. long/short/hold, Groesse, Confidence) UND das reine
        ML-Signal, das ohne LLM-Einfluss gegolten haette.
    Validierung: Output enthaelt IMMER beide Werte (LLM-Entscheidung
        und ML-Baseline) fuer das A/B-Logging (siehe CLAUDE.md,
        docs/architecture.md). Keine Order-Ausloesung ohne dieses
        Logging.

    Aufgabe: LLM-gestuetzte Trade-Entscheidung an einem einzelnen,
    klar definierten Knoten (kein Freitext-Dialog, siehe ADR-0001).
    Jede Entscheidung wird parallel zur reinen ML-Logik geloggt, damit
    spaeter empirisch verglichen werden kann, ob das LLM hilft oder
    schadet.

Nicht Teil von Phase 0: konkrete LLM-Anbindung/Implementierung.
"""


def run(payload):
    """Stateless Entry Point: validierter Input -> validierter Output."""
    raise NotImplementedError
