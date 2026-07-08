"""Worker: feature_engineering.

Contract (siehe docs/agents/worker-contract.md):
    Input-Schema (pydantic, spaeter): Referenz auf validierte
        Marktdaten (Output von data_pipeline), Liste gewuenschter
        Feature-Definitionen.
    Output-Schema (pydantic, spaeter): Feature-Matrix-Referenz +
        Metadaten (Spaltennamen, NaN-Anteil, Zeitraum).
    Validierung: keine Look-ahead-Bias-Features (Feature-Fenster darf
        nicht in die Zukunft reichen), NaN-Anteil unter Schwellwert.

    Aufgabe: deterministische Transformation von Rohdaten in
    ML-Features fuer model_training. Rein funktional, kein LLM-Call
    noetig.

Nicht Teil von Phase 0: konkrete Feature-Definitionen/Implementierung.
"""


def run(payload):
    """Stateless Entry Point: validierter Input -> validierter Output."""
    raise NotImplementedError
